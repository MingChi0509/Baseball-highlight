"""End-to-end inference: video -> detected pitches (events) with play type and p(important).

Copied from hl/pipeline.py, hl/detector.py and hl/data.py with the inference logic unchanged.
Changes are limited to: CPU by default (no MPS auto-selection), checkpoint paths relative to the
package, the on-disk embeddings cache is optional (off by default), torch.load on CPU with
weights_only=True, and an optional `decode_audio` flag for videos without an audio track.

Stage 0  Decode the video once (6 fps, 224x224 + 16 kHz mono audio), sliding windows of 7 s every 3.5 s,
         frozen VideoMAE + AST embeddings per window                       (feature_extraction.py)
Stage 1  Dense pitch detector (model/detector.pt, xattn fusion + temporal transformer over 64
         consecutive windows ~3.7 min): p(window is centred on a pitch). Local peaks above the
         calibrated threshold (0.7), >= 12 s apart (1-D NMS) = events.
Stage 2  HighlightNet (model/best.pt, concat fusion, no temporal context, T=16 tokens = the event
         window + the window starting 7 s later) -> 7 play-type probabilities + p(important).
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from .feature_extraction import Extractor, resolve_device
from .model import HighlightNet, PLAY_CLASSES
from .preprocessing import WIN, HOP, SR, probe_duration, rms_bins, stream_windows

PKG_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("HL_MODEL_DIR", PKG_ROOT / "model"))
DET_CKPT = MODEL_DIR / "detector.pt"
CKPT = MODEL_DIR / "best.pt"


# ---------------------------------------------------------------- stage 0: embeddings
def extract_video(path, t0=0.0, t1=None, ex=None, cache_dir=None, batch=16, progress=None, decode_audio=True):
    """Returns (t [N] window starts in s, video [N,8,768] fp16, audio [N,8,768] fp16, rms [N,8]).

    cache_dir: optional folder for an .npz cache keyed on (abs path, file size, t0, t1). None = no cache.
    progress(i, n): optional callback with windows processed / expected.
    """
    path = str(path)
    cp = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        st = os.stat(path)
        key = hashlib.md5(f'{os.path.abspath(path)}|{st.st_size}|{t0}|{t1}|{decode_audio}'.encode()).hexdigest()[:12]
        cp = os.path.join(cache_dir, f'{key}.npz')
        if os.path.exists(cp):
            f = np.load(cp); return f['t'], f['video'], f['audio'], f['rms']
    ex = ex or Extractor()
    end = t1 or probe_duration(path) or 0.0
    total = max(1, int((end - t0 - WIN) / HOP) + 1)
    T, Vs, As, Rs, bf, ba = [], [], [], [], [], []
    def flush():
        Vs.append(ex.video(bf)); As.append(ex.audio(ba)); Rs.append(np.stack([rms_bins(x) for x in ba]))
        bf.clear(); ba.clear()
    for s, fr, a in stream_windows(path, t0, t1, decode_audio=decode_audio):
        T.append(s); bf.append(fr); ba.append(a if len(a) > SR // 2 else np.zeros(int(SR * WIN), np.float32))
        if len(bf) == batch:
            flush()
            if progress: progress(len(T), total)
    if bf: flush()
    if progress: progress(len(T), max(total, len(T)))
    if not T:  # video shorter than one 7 s window (or undecodable)
        z = np.zeros((0, 8, 768), np.float16)
        return np.zeros(0, np.float32), z, z.copy(), np.zeros((0, 8), np.float32)
    out = (np.array(T, np.float32), np.concatenate(Vs), np.concatenate(As), np.concatenate(Rs))
    if cp:
        np.savez(cp, t=out[0], video=out[1], audio=out[2], rms=out[3])
    return out


# ---------------------------------------------------------------- models
def load_model(path, dev=torch.device('cpu')):
    """Loads a HighlightNet checkpoint on `dev` (map_location='cpu' first, so CPU-only machines work)."""
    ck = torch.load(str(path), map_location='cpu', weights_only=True)
    T = ck['state']['pos_v'].shape[1] if 'pos_v' in ck['state'] else ck['state']['pos_a'].shape[1]
    m = HighlightNet(ck['fusion'], ck['temporal'], T=T, n_play=ck.get('n_play', len(PLAY_CLASSES))).to(dev).eval()
    m.load_state_dict(ck['state'])
    return m, ck


def find_events(p_act, t, thr=0.5, min_gap=10.0):
    """Local peaks of p(activity) above thr, at least min_gap seconds apart (1-D NMS)."""
    order = np.argsort(-p_act); keep = []
    for i in order:
        if p_act[i] < thr: break
        if all(abs(t[i] - t[j]) >= min_gap for j in keep):
            keep.append(i)
    return np.sort(np.array(keep, int))


@torch.inference_mode()
def score_game(model, v, a, t, L=64, stride=32):
    """Dense detector over the whole video: overlapping chunks of L windows, logits averaged."""
    n = len(t); P = torch.zeros(n, device=v.device); c = torch.zeros(n, device=v.device)
    starts = list(range(0, max(1, n - L + 1), stride))
    if starts[-1] + L < n: starts.append(n - L)
    tt = torch.as_tensor(t, device=v.device, dtype=torch.float32)
    for s in starts:
        e = min(n, s + L)
        lp, _ = model(v[None, s:e], a[None, s:e], (tt[s:e] - tt[s])[None])
        P[s:e] += lp[0, :, 0]; c[s:e] += 1
    return torch.sigmoid(P / c).cpu().numpy()


@torch.inference_mode()
def predict_game(model, v, a, t, L=16, stride=8):
    """Per-event logits for a whole sequence, averaging overlapping chunks."""
    n = len(t)
    P = torch.zeros(n, model.head_play.out_features, device=v.device)
    I = torch.zeros(n, device=v.device)
    c = torch.zeros(n, device=v.device)
    starts = list(range(0, max(1, n - L + 1), stride))
    if starts[-1] + L < n:
        starts.append(n - L)
    for s in starts:
        e = min(n, s + L)
        tt = t[s:e] - t[s]
        p, i = model(v[None, s:e], a[None, s:e], tt[None])
        P[s:e] += p[0]; I[s:e] += i[0]; c[s:e] += 1
    return P / c[:, None], I / c


class Models:
    """Everything loaded once: frozen backbones + detector + HighlightNet, all on one device."""
    def __init__(self, device="cpu", det_ckpt=DET_CKPT, ckpt=CKPT):
        self.dev = resolve_device(device)
        self.ex = Extractor(self.dev.type)
        self.det = load_model(det_ckpt, self.dev)
        self.model = load_model(ckpt, self.dev)
        self.thr = float(self.model[1]['thr'])        # calibrated on validation (max F1)
        self.det_thr = float(self.det[1]['thr'])


# ---------------------------------------------------------------- stages 1 + 2
@torch.inference_mode()
def detect(path, t0=0.0, t1=None, models=None, device="cpu", act_thr=None, progress=None,
           cache_dir=None, decode_audio=True):
    """Runs the full model on [t0, t1] of a video.

    Returns dict(events=[...], thr=calibrated p_important threshold, t=window starts, p_act=detector prob.)
    Each event: start, end (= start + 7 s, absolute seconds in the file), p_activity, p_important,
    plays {class: prob}, play [classes with prob >= 0.5, else the argmax].
    """
    models = models or Models(device)
    dev = models.dev
    t, V, A, R = extract_video(path, t0, t1, ex=models.ex, cache_dir=cache_dir, progress=progress,
                               decode_audio=decode_audio)
    det, dck = models.det
    model, ck = models.model
    if len(t) == 0:
        return dict(events=[], thr=float(ck['thr']), t=t, p_act=np.zeros(0, np.float32))
    v = torch.from_numpy(V.astype(np.float32)).to(dev); a = torch.from_numpy(A.astype(np.float32)).to(dev)
    if dck.get('kind') == 'dense':  # detector trained on dense windows of full games
        p_act = score_game(det, v, a, t)
        act_thr = act_thr or dck['thr']; gap = 12.0
    else:  # fallback: clip model, 1 - p(no activity)
        lp, _ = det(v[None], a[None], torch.zeros(1, len(t), device=dev))
        p_act = 1 - torch.sigmoid(lp[0]).cpu().numpy()[:, PLAY_CLASSES.index('no activity')]
        act_thr = act_thr or 0.5; gap = 10.0
    ev = find_events(p_act, t, act_thr, gap)
    if len(ev) == 0:
        return dict(events=[], thr=float(ck['thr']), t=t, p_act=p_act)
    ve, ae = v[ev], a[ev]
    if model.pos_v.shape[1] == 16:  # post-play variant: add the window that starts 7 s later
        post = np.minimum(ev + int(WIN / HOP), len(t) - 1)
        ve = torch.cat([ve, v[post]], 1); ae = torch.cat([ae, a[post]], 1)
    tt = torch.from_numpy(t[ev]).to(dev)
    lp, li = predict_game(model, ve, ae, tt)
    pp = torch.sigmoid(lp).cpu().numpy(); pi = torch.sigmoid(li).cpu().numpy()
    events = [dict(start=float(t[i]), end=float(t[i] + WIN), p_activity=float(p_act[i]), p_important=float(pi[k]),
                   plays={c: round(float(pp[k, j]), 3) for j, c in enumerate(PLAY_CLASSES)},
                   play=[c for j, c in enumerate(PLAY_CLASSES) if pp[k, j] >= 0.5] or [PLAY_CLASSES[int(pp[k].argmax())]])
              for k, i in enumerate(ev)]
    return dict(events=events, thr=float(ck['thr']), t=t, p_act=p_act)
