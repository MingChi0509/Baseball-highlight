"""Conversion of the model's event predictions into ONE score per second of video.

Our model does not natively output per-second scores: it outputs EVENTS (detected pitches, each a
7 s window [start, start+7)) with a probability p_important in [0, 1] and play-type probabilities.
This module turns them into a per-second array, deterministically and without inventing anything.

Number of seconds
-----------------
n = floor(analysed duration). The analysed duration is min(requested seconds, container duration).
A trailing partial second (e.g. the last 0.4 s of a 600.4 s file) is DROPPED, so a 600.4 s video gives
600 scores; second k covers [k, k+1). Videos shorter than one 7 s window give n scores at the
background value (no event can be detected).

mode="andrew"  (default; z-score-like scale expected by Andrew's highlight engine)
-------------
* Background (no detected pitch peaks in that second): -1.0
* Each event contributes ONE peak second: k = floor(start + 5). Andrew's engine cuts
  [peak - 5 s, peak + 7 s] (PRE_ROLL 5 / POST_ROLL 7), so the clip begins at the start of the pitch window.
* Peak value: a monotonic, piecewise-linear map of p = p_important anchored on our validation-calibrated
  threshold thr (0.6918, from model/best.pt):
      p <  thr : score = -1 + 1.8 * p / thr                 (p = 0 -> -1.0 = background,  p -> thr -> 0.8)
      p >= thr : score = 0.8 + 7.2 * (p - thr) / (1 - thr)  (p = thr -> 0.8 = Andrew's min_z,  p = 1 -> 8.0)
  so "selected by our calibrated threshold" == "score >= 0.8" in Andrew's engine, and p = 1 shows
  100 % excitement (score/8*100). If two events fall on the same second, the max is kept.
  (The low branch keeps low-probability pitches between background and the cut-off instead of below
  background, which a single straight line through (thr, 0.8) and (1, 8) would do.)

mode="probability"
------------------
* score[k] = max p_important over the events whose 7 s window [start, start+7) overlaps second k,
  0.0 where no event. Range [0, 1]; use this for generic consumers, NOT for Andrew's z-score engine.

Labels (one short string per second)
------------------------------------
Seconds covered by an event window get the event's play type; others get "No play".
Classes the model knows: ball, strike, swing, hit, foul, in play, no activity. They are summarised as
"Hit / in play", "Foul", "Strike / swing", "Ball", "No play". There is NO home-run / run-scored class:
"important" comes from a separate binary head and is shown as the prefix "Key play: " when p >= thr.
"""
import math

import numpy as np

BACKGROUND = -1.0
MIN_Z = 0.8      # Andrew's engine cut-off
MAX_Z = 8.0      # score that maps to 100 % excitement in Andrew's UI
PEAK_OFFSET = 5.0  # = Andrew's PRE_ROLL_S
NO_PLAY = "No play"


def p_to_z(p, thr):
    """Calibrated probability -> Andrew-scale score (see module docstring)."""
    p = float(min(max(p, 0.0), 1.0))
    if p < thr:
        return BACKGROUND + (MIN_Z - BACKGROUND) * p / thr
    return MIN_Z + (MAX_Z - MIN_Z) * (p - thr) / (1.0 - thr)


def play_label(event):
    play = set(event.get("play", []))
    if play & {"hit", "in play"}:
        return "Hit / in play"
    if "foul" in play:
        return "Foul"
    if play & {"strike", "swing"}:
        return "Strike / swing"
    if "ball" in play:
        return "Ball"
    return NO_PLAY


def n_seconds(duration):
    return max(0, int(math.floor(duration + 1e-6)))


def events_to_seconds(events, n, thr, t0=0.0, mode="andrew"):
    """events: output of pipeline.detect()['events'] (absolute times); n: number of whole seconds
    starting at t0. Returns (scores list[float] len n, labels list[str] len n)."""
    if mode not in ("andrew", "probability"):
        raise ValueError("mode must be 'andrew' or 'probability'")
    scores = np.full(n, BACKGROUND if mode == "andrew" else 0.0, np.float64)
    labels = [NO_PLAY] * n
    lab_p = np.full(n, -1.0)  # which event owns the label of each second (highest p wins)
    for e in events:
        s, en, p = e["start"] - t0, e["end"] - t0, float(e["p_important"])
        lab = play_label(e)
        if p >= thr and lab != NO_PLAY:
            lab = "Key play: " + lab
        elif p >= thr:
            lab = "Key play"
        k0, k1 = max(0, int(math.floor(s))), min(n, int(math.ceil(en)))
        for k in range(k0, k1):
            if p > lab_p[k]:
                lab_p[k] = p; labels[k] = lab
        if mode == "andrew":
            k = min(n - 1, max(0, int(math.floor(s + PEAK_OFFSET))))
            if n:
                scores[k] = max(scores[k], p_to_z(p, thr))
        else:
            if k1 > k0:
                scores[k0:k1] = np.maximum(scores[k0:k1], p)
    return [float(x) for x in scores], labels
