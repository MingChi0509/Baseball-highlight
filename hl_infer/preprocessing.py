"""Video/audio preprocessing (copied from hl/pipeline.py + hl/features.py; logic unchanged).

The video is decoded ONCE with ffmpeg in streaming mode:
  * frames: 6 fps, scaled to height 224 and center-cropped to 224x224, RGB uint8
  * audio : mono, 16 kHz, float32
and cut into sliding windows of WIN = 7 s every HOP = 3.5 s. Each window yields
16 uniformly sampled frames [16,224,224,3] and its 7 s of audio.

Only the `ffmpeg` binary is required (no ffprobe). It is located, in order, via:
  1) the FFMPEG_BIN environment variable,
  2) `ffmpeg` on PATH (e.g. `apt-get install ffmpeg` in Docker),
  3) the optional `imageio-ffmpeg` pip package (bundled static binary).
"""
import os
import shutil
import subprocess

import numpy as np

WIN, HOP, FPS = 7.0, 3.5, 6   # window length (s), hop (s), decoding fps
SR = 16000                    # audio sample rate
NF = 16                       # frames per window fed to VideoMAE
SIZE = 224                    # frame side
T = 8                         # tokens per window and modality


def find_ffmpeg():
    exe = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("ffmpeg not found: install it (apt-get install ffmpeg / brew install ffmpeg), "
                           "set FFMPEG_BIN, or `pip install imageio-ffmpeg`.")


FFMPEG = find_ffmpeg()


def probe_duration(path):
    """Container duration in seconds, parsed from `ffmpeg -i` (no ffprobe needed)."""
    out = subprocess.run([FFMPEG, '-i', str(path)], capture_output=True, text=True).stderr
    for line in out.splitlines():
        if 'Duration:' in line:
            v = line.split('Duration:')[1].split(',')[0].strip()
            if v == 'N/A':
                return None
            h, m, s = v.split(':')
            return int(h) * 3600 + int(m) * 60 + float(s)
    return None


def has_audio_stream(path):
    """True if ffmpeg reports at least one audio stream."""
    out = subprocess.run([FFMPEG, '-i', str(path)], capture_output=True, text=True).stderr
    return any('Audio:' in line and 'Stream' in line for line in out.splitlines())


def rms_bins(a):
    b = np.array_split(a, T)
    return np.array([np.sqrt(np.mean(x ** 2) + 1e-12) for x in b], np.float32)


def stream_windows(path, t0=0.0, t1=None, decode_audio=True):
    """Yields (start_s, frames[16,224,224,3] uint8, audio float32) per 7 s window, reading the video once.

    decode_audio=False skips the audio decode (videos without an audio track); every window then
    gets an empty audio array, which extract_video() replaces by 7 s of silence exactly as the
    original pipeline does when the audio decode returns nothing.
    """
    path = str(path)
    dur = (t1 - t0) if t1 else None
    base = [FFMPEG, '-v', 'error', '-ss', f'{t0:.3f}', '-i', path] + (['-t', f'{dur:.3f}'] if dur else [])
    if decode_audio:
        audio = np.frombuffer(subprocess.run(base + ['-vn', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                                             capture_output=True).stdout, np.float32)
    else:
        audio = np.zeros(0, np.float32)
    p = subprocess.Popen(base + ['-an', '-vf', f'fps={FPS},scale=-2:{SIZE},crop={SIZE}:{SIZE}',
                                 '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE, bufsize=10**8)
    fsz = SIZE * SIZE * 3; wf, hf = int(WIN * FPS), int(HOP * FPS)
    buf, k = [], 0
    while True:
        raw = p.stdout.read(fsz)
        if len(raw) < fsz:
            break
        buf.append(np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 3))
        if len(buf) == wf:
            s = k * HOP
            fr = np.stack([buf[i] for i in np.linspace(0, wf - 1, NF).round().astype(int)])
            a = audio[int(s * SR): int((s + WIN) * SR)].copy()
            yield t0 + s, fr, a
            buf = buf[hf:]; k += 1
    p.stdout.close()
    p.wait()
