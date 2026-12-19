"""Drop-in replacement for Andrew's app/learned_adapter.py (contract of app/learned_adapter.py.example).

Contract implemented:
    score_seconds(video, seconds, has_audio, progress) -> (scores, labels)
      video     : pathlib.Path of the uploaded video
      seconds   : how many seconds to analyse from the start (whole game unless the user set a limit)
      has_audio : False if the file has no audio track. NOTE: our detector needs audio; without it no pitch is
                  found and every second is -1.0 (measured: 0 of 14 pitches on the demo clip). Consider
                  routing has_audio=False uploads to the app's own heuristic scorer.
      progress  : progress(stage: str, fraction: float 0..1), updates the UI
      scores    : one float per second, higher = more important  (len == floor(seconds))
      labels    : one short string per second                    (len == floor(seconds))

Scale: scores are on the z-score-like scale Andrew's engine expects (min_z = 0.8, excitement =
clip(score / 8 * 100, 0, 100)): background -1.0, our calibrated threshold -> 0.8, p_important = 1 -> 8.0,
with exactly one peak second per detected pitch at pitch_start + 5 s (= Andrew's PRE_ROLL_S).
See hl_infer/scoring.py for the exact, documented conversion.

Setup in Andrew's image:
  * copy the whole package folder somewhere in the image (e.g. /app/mateo_model) and this file to
    app/learned_adapter.py;
  * set HL_PACKAGE_DIR to the package folder if it is not found automatically (this file looks in
    HL_PACKAGE_DIR, then in its own parent folder, then for a sibling/ancestor folder named
    `Mateo_Highlights_Model_Integration` or `mateo_model`).
  * recommended in his engine for this model: POST_ROLL_S = 12 (our plays are judged on the 7 s pitch
    window + the 7 s after it).
"""
import os
import sys
from pathlib import Path


def _find_package():
    cands = []
    if os.environ.get("HL_PACKAGE_DIR"):
        cands.append(Path(os.environ["HL_PACKAGE_DIR"]))
    here = Path(__file__).resolve().parent
    cands.append(here.parent)
    for d in [here, *here.parents]:
        cands += [d / "Mateo_Highlights_Model_Integration", d / "mateo_model"]
    for c in cands:
        if (c / "hl_infer" / "__init__.py").is_file():
            return c
    raise ImportError("Mateo's model package not found: set HL_PACKAGE_DIR to the folder that contains hl_infer/")


_PKG = _find_package()
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from hl_infer import get_models, predict_video  # noqa: E402

DEVICE = os.environ.get("HL_DEVICE", "cpu")

# Load the frozen backbones + both checkpoints once, at import time, unless HL_LAZY_LOAD=1
# (then they load on the first call). ~1.3 GB of backbones are read from the HF cache.
if os.environ.get("HL_LAZY_LOAD", "0") != "1":
    get_models(DEVICE)


def score_seconds(video, seconds, has_audio, progress):
    progress = progress or (lambda stage, fraction: None)
    out = predict_video(Path(video), seconds=seconds, has_audio=has_audio, device=DEVICE,
                        mode="andrew", progress=progress)
    scores, labels = out["scores"], out["labels"]
    # If `seconds` is longer than the file, pad with background so len == floor(seconds) as the engine expects.
    if seconds:
        want = int(float(seconds))
        if len(scores) < want:
            pad = want - len(scores)
            scores = scores + [-1.0] * pad
            labels = labels + ["No play"] * pad
    return scores, labels
