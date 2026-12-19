# Evaluation report: held-out test games

Every number here comes from the result files our training repo wrote (`evaluation/source_results/*.json`,
copied unchanged). `python evaluation/evaluate.py` rebuilds the tables and `evaluation_results.json`.
I did not retrain or re-evaluate anything for this package. The only new measurements are the CPU benchmark
and the demo-clip predictions, and those are reported separately in the README.

## 1. Data and split

| item | value |
|---|---|
| Source videos | MLB-YouTube dataset (Piergiovanni & Ryoo): full 2017 postseason broadcasts from YouTube, with pitch-level annotations |
| Games used | 10 full games, split **by game** (seed 29): 6 train / 2 validation / 2 test |
| **Test games** | `F2QVELDu_Y4`: MLB game_pk 526511, HOU at LAN (video title "HOU AT LAN - October 25, 2017"); `M85wXPRYuZE`: MLB game_pk 526499, HOU at NYA (video title "HOU AT NYA - October 17, 2017") |
| Validation games | `0qAHy8CBkyY`, `91YyEVUeO8I` (the detector threshold was tuned on `0qAHy8CBkyY` only, because `91YyEVUeO8I` decodes very slowly) |
| Test clips | 908 clips: 507 annotated pitch clips + 401 "negative" (no-activity) clips; 906 have an `important` label |
| Test positives (`important`) | **14 of 906 (1.5 %)**: 8 in F2QVELDu_Y4 and 6 in M85wXPRYuZE |

**Ground truth.**
* *Play type* (7 classes, multi-label: ball, strike, swing, hit, foul, in play, no activity) comes from the MLB-YouTube annotations.
* *Important* comes from Baseball Savant / Statcast play-by-play, aligned pitch-by-pitch to the annotated clips. A pitch counts as important if a run scored on it, it was a home run, or it moved the home team's win expectancy by |ΔWE| ≥ 0.05.
* *Pitch events* for the detector are the centres of the annotated pitch clips (`source == segmented`).

## 2. Clip-level test metrics (annotated clips, 3 training seeds)

Each model was trained with 3 seeds. The `important` threshold (for P/R/F1) is the one that maximised F1 on
**validation**, and it is applied unchanged to test. AP and AUC do not depend on a threshold.
Values are mean ± std over the 3 seeds (population std). The two baselines have one run each.

| variant | play mAP | important AP | important AUC | F1 | precision | recall |
|---|---|---|---|---|---|---|
| baseline: audio loudness | 0.263 | 0.060 | 0.821 | 0.118 | 0.070 | 0.357 |
| baseline: linear probe on embeddings | 0.821 | 0.407 | 0.941 | 0.327 | 0.229 | 0.571 |
| video only | 0.733 ± 0.014 | 0.161 ± 0.070 | 0.839 ± 0.086 | 0.241 ± 0.056 | 0.165 ± 0.036 | 0.452 ± 0.121 |
| video + temporal | 0.721 ± 0.042 | 0.239 ± 0.060 | 0.849 ± 0.075 | 0.194 ± 0.052 | 0.134 ± 0.048 | 0.452 ± 0.121 |
| audio only | 0.739 ± 0.021 | 0.314 ± 0.042 | 0.829 ± 0.041 | 0.273 ± 0.024 | 0.184 ± 0.028 | 0.571 ± 0.101 |
| audio + temporal | 0.761 ± 0.004 | 0.278 ± 0.016 | 0.860 ± 0.024 | 0.238 ± 0.005 | 0.179 ± 0.020 | 0.381 ± 0.089 |
| concat | 0.831 ± 0.014 | 0.475 ± 0.039 | 0.925 ± 0.017 | 0.300 ± 0.016 | 0.199 ± 0.017 | 0.619 ± 0.034 |
| concat + temporal | 0.829 ± 0.013 | 0.379 ± 0.063 | 0.906 ± 0.001 | 0.282 ± 0.023 | 0.192 ± 0.024 | 0.571 ± 0.117 |
| xattn | 0.845 ± 0.007 | 0.361 ± 0.069 | 0.937 ± 0.024 | 0.342 ± 0.087 | 0.237 ± 0.077 | 0.643 ± 0.058 |
| xattn + temporal | 0.844 ± 0.018 | 0.459 ± 0.040 | 0.908 ± 0.023 | 0.279 ± 0.010 | 0.177 ± 0.003 | 0.667 ± 0.089 |
| **concat + post (DEPLOYED, `model/best.pt`)** | **0.842 ± 0.005** | **0.437 ± 0.032** | **0.911 ± 0.019** | **0.400 ± 0.063** | **0.304 ± 0.086** | **0.643 ± 0.058** |
| xattn + post | 0.841 ± 0.016 | 0.521 ± 0.062 | 0.937 ± 0.033 | 0.324 ± 0.017 | 0.217 ± 0.015 | 0.643 ± 0.000 |
| concat + temporal + post | 0.849 ± 0.002 | 0.474 ± 0.026 | 0.890 ± 0.007 | 0.326 ± 0.038 | 0.219 ± 0.031 | 0.643 ± 0.058 |
| xattn + temporal + post | 0.833 ± 0.024 | 0.482 ± 0.059 | 0.922 ± 0.028 | 0.337 ± 0.024 | 0.235 ± 0.013 | 0.595 ± 0.067 |

The deployed checkpoint is the **seed-0 run of concat + post**. On test that single run scored play mAP 0.841,
important AP 0.392, AUC 0.908, P 0.273, R 0.643 (9 of 14), F1 0.383, at threshold 0.692.
We chose it on **validation** (play mAP + important AP = 1.604, the highest of all runs), not on test. Note that
xattn + post has a higher mean test AP (0.521), so picking on validation did not pick the best test model.

**Accuracy is not reported.** With 1.5 % positives, a model that never predicts "important" scores 98.5 %
accuracy, so the number says nothing. We use AP, AUC and P/R/F1 at a threshold fixed on validation instead.
With only 14 test positives, one more or one fewer hit moves recall by 0.07, so treat every
`important` metric as noisy.

## 3. Pitch detector, event level (full test games, continuous video)

`model/detector.pt` runs over every 7 s window of the full broadcast. Its threshold (0.7) was tuned on validation
(val event-F1 0.876). A detected event is correct if its centre is within 3.5 s of the centre of an annotated pitch clip.

| game | precision | recall | detected | annotated pitches |
|---|---|---|---|---|
| F2QVELDu_Y4 | 0.990 | 0.976 | 208 | 211 |
| M85wXPRYuZE | 0.960 | 0.970 | 299 | 296 |

## 4. End-to-end on the full test games (detector + highlight model, as deployed)

From `scripts/08_eval_end2end.py`. The selected events become segments [start − 2 s, end + 8 s], and overlapping segments are merged.
* *recall important*: fraction of the ground-truth important pitches whose centre falls inside a selected segment.
* *precision (important)*: fraction of the selected events that match an important pitch.
* *precision (hit or important)*: fraction of the selected events that match a pitch with a hit, a ball in play, or an important label.

| game | selection | segments | minutes | important covered | recall | precision (important) | precision (hit or important) |
|---|---|---|---|---|---|---|---|
| F2QVELDu_Y4 | calibrated threshold | 25 | 7.1 | 7/8 | 0.875 | 0.280 | 0.920 |
| F2QVELDu_Y4 | top 10 | 10 | 2.8 | 4/8 | 0.500 | 0.400 | 1.000 |
| F2QVELDu_Y4 | top 20 | 20 | 5.7 | 6/8 | 0.750 | 0.300 | 0.950 |
| M85wXPRYuZE | calibrated threshold | 16 | 4.5 | 4/6 | 0.667 | 0.250 | 0.875 |
| M85wXPRYuZE | top 10 | 10 | 2.8 | 2/6 | 0.333 | 0.200 | 0.900 |
| M85wXPRYuZE | top 20 | 20 | 5.7 | 4/6 | 0.667 | 0.200 | 0.900 |

Pooled over both games at the calibrated threshold, the selected segments cover **11 of 14 important plays (79 %)**
in **11.6 minutes of video**, out of 6.3 hours of broadcast (2 h 42 min + 3 h 35 min).

## 5. Interpretation

* Play-type recognition is solid (mAP ≈ 0.84). The pitch detector is close to perfect on continuous video (P/R ≈ 0.96–0.99).
* Ranking plays by importance is much better than chance (AUC ≈ 0.91; AP 0.44 against a 0.015 base rate), but it is not precise.
  About 3 in 4 selected events are not "important" by the Savant definition. Almost all of them (≈ 90 %) are still hits or balls in play,
  which is acceptable highlight material.
* Fusing audio and video beats either modality alone. The 7 s after the pitch helps the `important` head (crowd and commentator reaction).
  Longer temporal context added little.

## 6. Limitations and what is missing

* The test set is small: 2 games and 14 important plays. There are no confidence intervals beyond the seed std.
* The evaluation is not per-second. Andrew's engine consumes per-second scores, but our ground truth and metrics are per pitch.
  The per-second conversion (README §5) is deterministic, but nobody has evaluated it separately.
* **Sensitivity to window alignment (I measured this while building the package):** the 7 s windows start every 3.5 s from the first
  analysed second. Shifting that grid by 1.75–2 s can flip `p_important` for some plays. Examples on F2QVELDu_Y4:
  * The play at about 11:43 scores 0.999 on the full-game grid and 0.001 when analysis starts at 11:00.
  * The home run at about 16:08 stays high in every case (0.998 / 0.999 / 0.713).
  * Re-encoding also matters: the same play went from 0.46 on the original file to 0.85 on the re-encoded demo clip.
  
  All the metrics above use the grid that starts at second 0 of each full game.
* Re-running section 4 needs the full test videos (~7 GB), the MLB-YouTube annotations and `data/clips.csv` from the training repo.
  On a GPU laptop that takes several minutes per game, so it is not part of this package.
* **Audio is required (measured while building the package):** with audio removed from the 10-minute demo clip, the detector found 0 of 14 pitches.
