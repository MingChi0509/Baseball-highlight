"""Rebuilds the evaluation tables from the ORIGINAL result files produced by the training repo.

Inputs (copied verbatim from highlights_baseball/results/ into evaluation/source_results/):
  ablations.json       clip-level test metrics, 3 seeds per variant (scripts/06_ablations.py)
  ablations_post.json  same with the post-play window, T=16 (scripts/06b_post_context.py)
  detector.json        dense pitch detector, event-level P/R on the full test games (scripts/09_train_detector.py)
  end2end.json         full pipeline on the 2 full test games (scripts/08_eval_end2end.py)

Output: evaluation/evaluation_results.json (+ markdown tables on stdout). Nothing is recomputed from
videos here; re-running the original end-to-end evaluation needs the full test-game videos (~7 GB),
the MLB-YouTube annotations and data/clips.csv from the training repo (see evaluation_report.md).

    python evaluation/evaluate.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "source_results"
METRICS = ["play_mAP", "imp_AP", "imp_AUC", "imp_F1", "imp_P", "imp_R"]
DEPLOYED = "concat+post"  # model/best.pt (selected on validation play_mAP + important AP)


def summarise(runs):
    out = {"n_seeds": len(runs)}
    for m in METRICS:
        v = np.array([r[m] for r in runs], float)
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=0)), "per_seed": [float(x) for x in v]}
    out["imp_n_pos"] = int(runs[0]["imp_n_pos"]); out["imp_n"] = int(runs[0]["imp_n"])
    out["imp_thr_per_seed"] = [float(r["imp_thr"]) for r in runs]
    if "val_play_mAP" in runs[0]:
        out["val_play_mAP_per_seed"] = [float(r["val_play_mAP"]) for r in runs]
        out["val_imp_AP_per_seed"] = [float(r["val_imp_AP"]) for r in runs]
    out["play_AP_mean"] = {c: float(np.mean([r["play_AP"][c] for r in runs])) for c in runs[0]["play_AP"]}
    return out


def main():
    abl = json.load(open(SRC / "ablations.json"))
    abl.update(json.load(open(SRC / "ablations_post.json")))
    det = json.load(open(SRC / "detector.json"))
    e2e = json.load(open(SRC / "end2end.json"))

    clip = {k: summarise(v) for k, v in abl.items()}
    res = {
        "test_games": {
            "F2QVELDu_Y4": "MLB game_pk 526511, HOU at LAN, 2017 postseason (YouTube title: 'HOU AT LAN - October 25, 2017')",
            "M85wXPRYuZE": "MLB game_pk 526499, HOU at NYA, 2017 postseason (YouTube title: 'HOU AT NYA - October 17, 2017')",
        },
        "deployed_model": {"checkpoint": "model/best.pt", "variant": DEPLOYED,
                           "important_threshold_from_validation": 0.6918124556541443,
                           "selection": "best seed of the best variant by validation play_mAP + important AP"},
        "clip_level_test": clip,
        "detector_event_level_test": {
            vid: dict(det["test"][vid], threshold=det["thr"],
                      match_rule="event centre within 3.5 s of an annotated pitch-clip centre")
            for vid in det["test"]},
        "detector_val_F1": det.get("val_F1"),
        "end_to_end_test": e2e,
    }
    # pooled end-to-end over both games (counts are exact: weighted by n_important / n_segments)
    pooled = {}
    for mode in ("threshold", "top10", "top20"):
        ni = sum(e2e[g][mode]["n_important"] for g in e2e)
        rec = sum(e2e[g][mode]["recall_important"] * e2e[g][mode]["n_important"] for g in e2e) / ni
        ns = sum(e2e[g][mode]["n_segments"] for g in e2e)
        pooled[mode] = dict(n_important=ni, important_covered=round(rec * ni),
                            recall_important=rec, minutes=sum(e2e[g][mode]["minutes"] for g in e2e),
                            n_segments=ns)
    res["end_to_end_test_pooled"] = pooled
    json.dump(res, open(HERE / "evaluation_results.json", "w"), indent=1)

    print("## Clip-level test metrics (mean ± std over seeds; 906 labelled test clips, 14 important)\n")
    print("| variant | seeds | play mAP | important AP | AUC | F1 | precision | recall |")
    print("|---|---|---|---|---|---|---|---|")
    for k, s in clip.items():
        f = lambda m: f"{s[m]['mean']:.3f} ± {s[m]['std']:.3f}" if s["n_seeds"] > 1 else f"{s[m]['mean']:.3f}"
        name = f"**{k}** (deployed)" if k == DEPLOYED else k
        print(f"| {name} | {s['n_seeds']} | {f('play_mAP')} | {f('imp_AP')} | {f('imp_AUC')} | {f('imp_F1')} | {f('imp_P')} | {f('imp_R')} |")
    print("\n## Pitch detector (event level, full test games)\n")
    print("| game | precision | recall | detected | annotated |")
    print("|---|---|---|---|---|")
    for vid, d in det["test"].items():
        print(f"| {vid} | {d['precision']:.3f} | {d['recall']:.3f} | {d['n_events']} | {d['n_gt']} |")
    print("\n## End-to-end highlights (full test games)\n")
    print("| game | mode | segments | minutes | important covered | recall important | precision (important) | precision (hit or important) |")
    print("|---|---|---|---|---|---|---|---|")
    for vid, r in e2e.items():
        for mode in ("threshold", "top10", "top20"):
            m = r[mode]
            print(f"| {vid} | {mode} | {m['n_segments']} | {m['minutes']:.1f} | {round(m['recall_important'] * m['n_important'])}/{m['n_important']} "
                  f"| {m['recall_important']:.3f} | {m['precision_selected']:.3f} | {m['precision_selected_hit_or_important']:.3f} |")
    print("\nWrote", HERE / "evaluation_results.json")


if __name__ == "__main__":
    main()
