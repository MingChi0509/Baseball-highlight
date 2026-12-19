"""Mateo's baseball highlights model, standalone CPU inference package.

Public API:
    from hl_infer import predict_scores, predict_video
    scores = predict_scores("game.mp4")                 # list[float], one per whole second
    out = predict_video("game.mp4", seconds=600)        # dict with scores, labels, events, timings
"""
from .api import get_models, predict_scores, predict_video  # noqa: F401
