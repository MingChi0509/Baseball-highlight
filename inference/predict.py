"""Command-line inference on a single video.

    python inference/predict.py --video demo/sample_game.mp4 --output predictions.json --device cpu

Writes a JSON file with one score and one label per whole second, the detected events and timings.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description="Baseball highlights model: per-second importance scores")
    ap.add_argument("--video", required=True, help="path to a video file (mp4, mov, mkv, ...)")
    ap.add_argument("--output", default="predictions.json", help="output JSON path")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"])
    ap.add_argument("--seconds", type=float, default=None, help="analyse only the first N seconds")
    ap.add_argument("--mode", default="andrew", choices=["andrew", "probability"],
                    help="'andrew': z-score-like scale for Andrew's engine; 'probability': p_important 0..1")
    ap.add_argument("--no-audio", action="store_true", help="treat the video as having no audio track")
    ap.add_argument("--cache-dir", default=None, help="optional folder to cache embeddings (.npz)")
    args = ap.parse_args()

    if args.device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from hl_infer import predict_video

    def progress(stage, frac):
        print(f"\r[{frac * 100:5.1f}%] {stage:<40}", end="", file=sys.stderr, flush=True)

    out = predict_video(args.video, seconds=args.seconds, has_audio=False if args.no_audio else None,
                        device=args.device, mode=args.mode, progress=progress, cache_dir=args.cache_dir)
    print(file=sys.stderr)
    out = dict(video=os.path.basename(args.video), **out)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1)
    top = sorted(range(out["n_seconds"]), key=lambda k: -out["scores"][k])[:5]
    print(f"{out['n_seconds']} scores written to {args.output} | {len(out['events'])} pitches detected | "
          f"device {out['device']} | {out['timing']}")
    for k in top:
        print(f"  t={k // 60:02d}:{k % 60:02d}  score={out['scores'][k]:.2f}  {out['labels'][k]}")


if __name__ == "__main__":
    main()
