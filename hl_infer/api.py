"""High-level API: video path -> one importance score per second (+ labels, events, timings)."""
import os
import threading
import time

import torch

from .pipeline import Models, detect
from .preprocessing import has_audio_stream, probe_duration
from .scoring import events_to_seconds, n_seconds

_MODELS = {}
_LOCK = threading.Lock()

if os.environ.get("HL_NUM_THREADS"):
    torch.set_num_threads(int(os.environ["HL_NUM_THREADS"]))


def get_models(device="cpu"):
    """Loads the backbones + both checkpoints ONCE per device (thread-safe) and reuses them."""
    with _LOCK:
        key = str(device)
        if key not in _MODELS:
            _MODELS[key] = Models(device)
        return _MODELS[key]


def predict_video(video_path, seconds=None, has_audio=None, device="cpu", mode="andrew",
                  progress=None, cache_dir=None):
    """Runs the trained model on the first `seconds` of a video.

    video_path : str | pathlib.Path
    seconds    : analyse [0, seconds); None = whole video. Clamped to the container duration.
    has_audio  : False skips audio decoding (silence is fed to AST); None = auto-detect with ffmpeg.
                 Without audio the detector finds (almost) no pitches -> all-background scores (see README §10).
    device     : 'cpu' (default) | 'cuda' | 'mps' | 'auto'
    mode       : 'andrew' (z-score-like scale for Andrew's engine) | 'probability' (0..1)
    progress   : optional callback progress(stage: str, fraction: float in [0, 1])

    Returns dict(scores, labels, n_seconds, duration_s, analysed_s, threshold, mode, events, timing).
    len(scores) == len(labels) == floor(analysed_s): a trailing partial second is dropped.
    """
    video_path = str(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)
    prog = progress or (lambda stage, frac: None)
    tic = time.time()
    duration = probe_duration(video_path)
    if duration is None:
        raise ValueError(f"Could not read the duration of {video_path} (is it a video?)")
    analysed = min(duration, float(seconds)) if seconds else duration
    n = n_seconds(analysed)
    if has_audio is None:
        has_audio = has_audio_stream(video_path)

    prog("Loading model", 0.0)
    t_load = time.time()
    models = get_models(device)
    t_load = time.time() - t_load

    def on_windows(i, total):
        prog("Extracting video/audio embeddings", min(0.9, 0.9 * i / max(total, 1)))

    t_inf = time.time()
    res = detect(video_path, 0.0, float(n) if n < duration else None, models=models,
                 progress=on_windows, cache_dir=cache_dir, decode_audio=bool(has_audio))
    prog("Scoring seconds", 0.95)
    scores, labels = events_to_seconds(res["events"], n, res["thr"], 0.0, mode)
    t_inf = time.time() - t_inf
    prog("Done", 1.0)
    return dict(scores=scores, labels=labels, n_seconds=n, duration_s=duration, analysed_s=analysed,
                has_audio=bool(has_audio), threshold=res["thr"], detector_threshold=models.det_thr,
                mode=mode, device=str(models.dev), n_windows=int(len(res["t"])), events=res["events"],
                timing=dict(model_load_s=round(t_load, 2), inference_s=round(t_inf, 2),
                            total_s=round(time.time() - tic, 2)))


def predict_scores(video_path, mode="andrew", device="cpu", seconds=None):
    """Thin wrapper: list[float], one score per whole second of video (higher = more important)."""
    return predict_video(video_path, seconds=seconds, device=device, mode=mode)["scores"]
