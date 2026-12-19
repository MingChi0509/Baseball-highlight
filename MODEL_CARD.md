# Model card: Baseball Highlights (HighlightNet + dense pitch detector)

## Overview
* **Task:** find the pitches in an MLB broadcast, classify each play, and score how important each one is. The result is one score per second of video.
* **Owner:** Mateo (university deep-learning project, December 2026).
* **Type:**
  * Two small transformer models that we **trained ourselves**.
  * They sit on top of two **frozen, pretrained** third-party encoders: VideoMAE-B and AST.
* **Not used:** heuristics as the final scorer (the loudness heuristic is only a baseline), external APIs at inference time, or any LLM.

## Components
| component | file | params | trained by us | details |
|---|---|---|---|---|
| Video encoder | HF `MCG-NJU/videomae-base-finetuned-kinetics` | ~86 M | no (frozen) | 16 frames 224² per 7 s window → 8 temporal tokens × 768 (spatial mean) |
| Audio encoder | HF `MIT/ast-finetuned-audioset-10-10-0.4593` | ~86 M | no (frozen) | 16 kHz log-mel → AST patches → 8 time bins × 768 (frequency mean) |
| Pitch detector | `model/detector.pt` | 4.75 M | **yes** | HighlightNet(fusion='xattn', temporal=True, n_play=1): bidirectional cross-attention audio↔video (2 blocks, d=256, 4 heads), then a 2-layer temporal transformer over 64 consecutive windows with sinusoidal time encoding. Peaks above thr 0.7, ≥ 12 s apart, become events |
| Highlight model | `model/best.pt` | 2.65 M | **yes** | HighlightNet(fusion='concat', temporal=False, T=16): one 2-layer transformer per modality over 16 tokens (8 from the pitch window + 8 from the window 7 s later), pooled, concatenated, then MLP. Heads: 7-way multi-label play type and binary `important`. Threshold 0.6918 (max F1 on validation) |

## Training data
* MLB-YouTube (Piergiovanni & Ryoo, 2018): annotated pitch clips and negative clips from 2017 MLB postseason YouTube broadcasts.
* 10 full games were used (time budget), **split by game**:
  * train: 6 games, 2,758 clips, 76 important;
  * validation: 2 games, 1,007 clips, 40 important;
  * test: 2 games, 908 clips, 14 important.
* `important` labels: Baseball Savant / Statcast play-by-play aligned pitch-by-pitch. A pitch counts if a run scored, it was a home run, or |Δ home win expectancy| ≥ 0.05.
  Two games with poor Savant alignment were excluded.
* Detector labels: a dense 7 s window is positive if its centre is within 1.75 s of an annotated pitch-clip centre.

## Training procedure
* Embeddings were pre-extracted once with the frozen encoders.
* **HighlightNet:**
  * Optimisation: AdamW (lr 3e-4, wd 0.05), one-cycle schedule, 1,500 steps, batches of 32 random sub-sequences of 16 clips.
  * Loss: BCE for play type plus BCE for important (pos_weight 10).
  * Regularisation: modality dropout 0.3 and Gaussian feature noise 0.1.
  * The checkpoint with the best validation (play mAP + important AP) was kept.
  * 12 variants (fusion × temporal × post-window) × 3 seeds were compared. The deployed `concat+post` seed 0 had the best validation score (1.604).
* **Detector:** AdamW (lr 3e-4), 1,500 steps, batches of 16 × 64-window sequences, BCE with pos_weight 3, modality dropout 0.2. The best step by validation window-AP was kept. The threshold was tuned on validation event-F1 (0.876).

## Evaluation (held-out test games F2QVELDu_Y4 and M85wXPRYuZE)
See `evaluation/evaluation_report.md` for the full tables. Deployed model, mean ± std over 3 seeds:
* play mAP 0.842 ± 0.005;
* important AP 0.437 ± 0.032, AUC 0.911 ± 0.019;
* at the validation threshold: P 0.304, R 0.643, F1 0.400.

Detector P/R: 0.990/0.976 and 0.960/0.970.
End to end at the calibrated threshold: 11 of 14 important plays covered in 11.6 min of video, and about 90 % of the selected events are hits or important.
Accuracy is not reported because the positive rate is 1.5 %.

## Intended use
* Ranking moments in full-length MLB TV broadcasts to build highlight reels. This is a course project and demo.
* Not for betting, officiating, player evaluation, or any decision with consequences.

## Limitations and risks
* Small test set: 14 important plays.
* Trained only on 2017 postseason broadcasts. Expect degradation on other broadcasters, eras, leagues, amateur video, or footage that is already edited.
* The `important` output is sensitive to the 3.5 s window phase and to re-encoding for some plays (examples in the README §10).
* No home-run class. Importance is a single binary notion defined by us.
* **The model needs audio.** With audio removed from the demo clip, the detector found 0 of 14 pitches, so every second gets the background score. Videos without an audio track are out of scope.
* The footage is MLB copyright. Neither the dataset videos nor the demo clip may be redistributed.

## Compute
* Training: Apple Silicon laptop (MPS).
* Inference: CPU-only is supported. Measured 0.149× real time on an Apple M5 CPU (fp32, 4 threads) with 2.83 GB peak RSS for a 10-minute video.
