"""Tests for the standalone package (CPU only).

    CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/

Synthetic videos are generated with ffmpeg (test pattern + sine tone) and run through the REAL model;
their scores are meaningless, the tests check shapes, finiteness, CPU and edge cases. Set HL_TEST_VIDEO
to a real game clip to also run the real-footage test (e.g. the 10-minute demo clip).
"""
import importlib
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hl_infer.preprocessing import FFMPEG, has_audio_stream, probe_duration  # noqa: E402
from hl_infer.scoring import events_to_seconds, p_to_z  # noqa: E402

THR = 0.6918124556541443


def make_video(path, seconds, audio=True):
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=30:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture(scope="session")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("vids")
    return dict(long=make_video(d / "a.mp4", 30.6), noaudio=make_video(d / "na.mp4", 25.4, audio=False),
                short=make_video(d / "s.mp4", 3.5))


# ------------------------------------------------------------------ pure scoring logic
def test_mapping_anchors():
    assert p_to_z(0.0, THR) == pytest.approx(-1.0)
    assert p_to_z(THR, THR) == pytest.approx(0.8)
    assert p_to_z(1.0, THR) == pytest.approx(8.0)
    ps = [i / 100 for i in range(101)]
    zs = [p_to_z(p, THR) for p in ps]
    assert all(b >= a for a, b in zip(zs, zs[1:]))  # monotonic


def test_events_to_seconds_peak_and_partial_second():
    ev = [dict(start=10.5, end=17.5, p_important=0.99, play=["hit", "in play"]),
          dict(start=40.0, end=47.0, p_important=0.10, play=["ball"])]
    s, l = events_to_seconds(ev, 50, THR, mode="andrew")
    assert len(s) == len(l) == 50
    assert max(range(50), key=lambda k: s[k]) == 15          # floor(10.5 + 5)
    assert s[15] > 0.8 and s[45] < 0.8 and s[0] == -1.0
    assert l[12].startswith("Key play") and l[41] == "Ball" and l[0] == "No play"
    p, _ = events_to_seconds(ev, 50, THR, mode="probability")
    assert p[10] == pytest.approx(0.99) and p[17] == pytest.approx(0.99) and p[18] == 0.0
    # peak beyond the end is clamped to the last second
    s2, _ = events_to_seconds([dict(start=8.0, end=15.0, p_important=0.9, play=["strike"])], 10, THR)
    assert s2[9] > 0.8


# ------------------------------------------------------------------ real model, synthetic videos
def test_cpu_only():
    import torch
    from hl_infer import get_models
    m = get_models("cpu")
    assert m.dev.type == "cpu" and not torch.cuda.is_available()
    assert next(m.model[0].parameters()).device.type == "cpu"


def test_one_score_per_whole_second(videos):
    from hl_infer import predict_video
    dur = probe_duration(str(videos["long"]))
    out = predict_video(videos["long"], device="cpu")
    assert out["n_seconds"] == math.floor(dur) == len(out["scores"]) == len(out["labels"])
    assert all(math.isfinite(x) for x in out["scores"])
    assert out["device"] == "cpu" and out["n_windows"] > 0


def test_seconds_limit(videos):
    from hl_infer import predict_scores
    s = predict_scores(str(videos["long"]), seconds=20.5)
    assert len(s) == 20


def test_no_audio_track(videos):
    from hl_infer import predict_video
    assert not has_audio_stream(str(videos["noaudio"]))
    out = predict_video(videos["noaudio"], device="cpu")      # auto-detects has_audio=False
    assert out["has_audio"] is False
    assert len(out["scores"]) == math.floor(probe_duration(str(videos["noaudio"])))
    assert all(math.isfinite(x) for x in out["scores"])


def test_shorter_than_one_window(videos):
    from hl_infer import predict_video
    out = predict_video(videos["short"], device="cpu")
    assert out["n_windows"] == 0 and out["events"] == []
    assert out["scores"] == [-1.0] * math.floor(probe_duration(str(videos["short"])))


def test_andrew_adapter_contract(videos, monkeypatch):
    monkeypatch.setenv("HL_PACKAGE_DIR", str(ROOT))
    sys.path.insert(0, str(ROOT / "integration"))
    la = importlib.import_module("learned_adapter")
    calls = []
    scores, labels = la.score_seconds(Path(videos["long"]), 30, True, lambda st, f: calls.append((st, f)))
    assert len(scores) == len(labels) == 30
    assert all(isinstance(x, float) for x in scores) and all(isinstance(x, str) and x for x in labels)
    assert calls and calls[-1][1] == 1.0 and all(0.0 <= f <= 1.0 for _, f in calls)
    s2, l2 = la.score_seconds(Path(videos["noaudio"]), 25, False, None)
    assert len(s2) == len(l2) == 25


@pytest.mark.skipif(not os.environ.get("HL_TEST_VIDEO"), reason="set HL_TEST_VIDEO to a real game clip")
def test_real_clip():
    from hl_infer import predict_video
    v = os.environ["HL_TEST_VIDEO"]
    out = predict_video(v, device="cpu", seconds=float(os.environ.get("HL_TEST_SECONDS", 0)) or None)
    assert len(out["scores"]) == math.floor(out["analysed_s"])
    assert len(out["events"]) > 0, "a real baseball clip should contain detected pitches"
