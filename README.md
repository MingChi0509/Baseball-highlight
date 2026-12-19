# Mateo's Baseball Highlights Model: standalone CPU integration package

This package takes a baseball broadcast video and returns **one importance score per second**
(higher = more important), plus a short label per second and the list of detected pitches.
It contains our **trained** weights and a copy of our inference code. It needs neither our FastAPI app,
our Docker image, nor a GPU.

```
Mateo_Highlights_Model_Integration/
├── README.md                     this file
├── MODEL_CARD.md                 model card (data, training, metrics, limits)
├── requirements.txt              pinned Python deps (torch CPU wheel + transformers + numpy)
├── model/
│   ├── best.pt                   TRAINED highlight model (HighlightNet, concat fusion + post-play window), 10 MB
│   ├── detector.pt               TRAINED dense pitch detector (HighlightNet, xattn + temporal), 18 MB
│   └── config.json               architecture/threshold values read from the checkpoints
├── hl_infer/                     importable package (logic copied unchanged from our repo's hl/)
│   ├── model.py                  HighlightNet architecture
│   ├── preprocessing.py          ffmpeg decoding, 7 s windows every 3.5 s
│   ├── feature_extraction.py     frozen VideoMAE + AST embeddings
│   ├── pipeline.py               detector -> events -> play type + p(important)
│   ├── scoring.py                events -> per-second scores and labels (documented conversion)
│   └── api.py                    predict_video() / predict_scores()
├── inference/predict.py          command-line inference on one video
├── integration/
│   ├── learned_adapter.py        drop-in for Andrew's app/learned_adapter.py (score_seconds contract)
│   └── Dockerfile.snippet        lines to add to Andrew's Dockerfile
├── evaluation/
│   ├── evaluation_report.md      test-game metrics, methodology, interpretation
│   ├── evaluation_results.json   same numbers, machine-readable
│   ├── evaluate.py               rebuilds the tables from source_results/
│   └── source_results/           original result JSONs from our training runs (unchanged)
├── demo/sample_predictions.json  real model output for the 10-minute demo clip
├── tests/test_inference.py       pytest suite (CPU only)
├── benchmark_cpu.py              CPU benchmark script
└── benchmark_results_apple_m5_cpu.json   measured benchmark (see §7)
```

The demo video itself is **not** in the ZIP (see §9). It is delivered separately as
`Mateo_Highlights_demo_clip_F2QVELDu_Y4_11m-21m.mp4`. Put it at `demo/sample_game.mp4` to run the examples.

---

## 1. What the model does

For a broadcast of an MLB game the model:
1. finds every **pitch** in the continuous video,
2. classifies each pitch (ball, strike, swing, hit, foul, in play, no activity),
3. predicts **p(important)**: the probability that the pitch is a key moment (a run scored, a home run, or a big swing in win probability).

Those pitch events are then converted into the per-second score array that Andrew's app needs (§5).

## 2. Architecture and training (summary; details in MODEL_CARD.md)

| stage | what | trained by us? |
|---|---|---|
| 0. Embeddings | Video decoded once at 6 fps (224×224) and 16 kHz mono audio. Sliding windows of **7 s every 3.5 s**. Each window gives 8×768 **VideoMAE-B** tokens (Kinetics-400) and 8×768 **AST** tokens (AudioSet). | **No.** Frozen pretrained backbones from Hugging Face |
| 1. Pitch detector (`detector.pt`) | Cross-attention audio-video fusion, then a temporal transformer over 64 consecutive windows (~3.7 min). It outputs p(window is a pitch). Peaks above 0.7 that are ≥ 12 s apart become events. | **Yes**, 4.75 M params |
| 2. Highlight model (`best.pt`) | HighlightNet with *concat* (late) fusion. It looks at the pitch window **plus the window 7 s later** (crowd and commentator reaction). Outputs: 7 play-type probabilities and p(important). | **Yes**, 2.65 M params |

Training data: 6 full 2017 postseason games (MLB-YouTube dataset), 2,758 annotated clips.
The `important` labels come from Baseball Savant play-by-play. Validation used 2 games and testing used 2 held-out games.
We trained with AdamW and a one-cycle LR schedule for 1,500 steps and kept the best step on validation.
For the variant choice, we compared 12 variants × 3 seeds, plus two baselines.

## 3. Installation

Requirements: **Python 3.12** (also used with 3.14 in our repo), **ffmpeg** on PATH, no GPU.

```bash
# system dependency (Debian/Ubuntu, e.g. python:3.12-slim): apt-get install -y ffmpeg
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only wheel, no CUDA
pip install -r requirements.txt
```

* `ffmpeg` is the only system binary needed (ffprobe is not used). If it cannot be installed system-wide, run `pip install imageio-ffmpeg`
  or set `FFMPEG_BIN=/path/to/ffmpeg`.
* **First run downloads the two frozen backbones (~1.3 GB)** from the Hugging Face Hub into `~/.cache/huggingface`
  (or `$HF_HOME`). For an offline Docker image, download them at build time and set `HF_HUB_OFFLINE=1`
  (see `integration/Dockerfile.snippet`).
* Our two trained checkpoints are in `model/`. Override that folder with `HL_MODEL_DIR` if needed.

## 4. Running inference

### Command line
```bash
python inference/predict.py \
    --video demo/sample_game.mp4 \
    --output predictions.json \
    --device cpu
# options: --seconds 600 (analyse only the first N s), --mode probability, --no-audio, --cache-dir DIR
```
On the demo clip this prints:
```
600 scores written to predictions.json | 14 pitches detected | device cpu | {'model_load_s': 1.95, 'inference_s': 89.73, 'total_s': 91.72}
  t=05:13  score=7.95  Key play: Hit / in play
  t=01:50  score=4.49  Key play: Hit / in play
  ...
```
(05:13 in the clip is a real home run, 16:08 in the original game. It is the only `important` pitch in that clip according to Baseball Savant.)

### Python
```python
from hl_infer import predict_scores, predict_video, get_models

get_models("cpu")                                   # optional warm-up: loads backbones + checkpoints once
scores = predict_scores("demo/sample_game.mp4")     # list[float], len == 600 for a 600 s video
out = predict_video("game.mp4", seconds=1800, mode="andrew",
                    progress=lambda stage, frac: print(stage, frac))
out["scores"], out["labels"], out["events"], out["timing"]
```
Models are loaded **once per process** and reused on every call (thread-safe singleton).

## 5. Input and output formats

**Input:** any video file ffmpeg can read (mp4/mov/mkv/webm/...), any resolution or fps. Frames are resampled to 6 fps
and 224×224 (center crop). Audio is resampled to 16 kHz mono. Videos without audio do not crash (silence is fed to the audio branch), but **the model finds no pitches without audio** (see §10).

**Output** (`predict_video` / `predict.py` JSON):

| field | meaning |
|---|---|
| `scores` | list of floats, **one per whole second**: `scores[k]` covers `[k, k+1)` |
| `labels` | list of strings, one per second: `"Key play: Hit / in play"`, `"Hit / in play"`, `"Foul"`, `"Strike / swing"`, `"Ball"`, `"Key play"`, `"No play"` |
| `events` | detected pitches: `start`, `end` (= start + 7 s), `p_activity`, `p_important`, `plays` {class: prob}, `play` [classes ≥ 0.5] |
| `threshold` | calibrated p(important) threshold (0.6918, chosen on validation) |
| `n_seconds`, `duration_s`, `analysed_s`, `has_audio`, `device`, `n_windows`, `timing` | bookkeeping |

**How many scores:** `n = floor(analysed duration)`. **A trailing partial second is dropped.**
For example, 600.4 s gives 600 scores and 30.6 s gives 30. If `seconds` is given, the analysed duration is `min(seconds, file duration)`.
Andrew's adapter additionally pads with background up to `floor(seconds)` if `seconds` is longer than the file.

**From events to per-second scores.** Our model outputs pitch events, not per-second values, so `hl_infer/scoring.py` converts them:

* `mode="andrew"` (default, on the z-score-like scale Andrew's engine was designed for):
  * Seconds without a detected pitch peak get **-1.0**.
  * Each detected pitch puts **one peak** at second `floor(start + 5)`. Andrew's engine cuts `[peak-5, peak+7]`, so the clip starts exactly where the pitch window starts.
  * The peak value is a monotonic piecewise-linear map of p = p_important, anchored on our calibrated threshold thr = 0.6918:
    `p < thr → -1 + 1.8·p/thr` and `p ≥ thr → 0.8 + 7.2·(p − thr)/(1 − thr)`.
    So **thr ↦ 0.8** (Andrew's `min_z`) and **p = 1 ↦ 8.0** (100 % excitement in his UI).
    "Selected by our calibrated threshold" means exactly "score ≥ 0.8" in his engine.
  * If two pitches land on the same second, the higher value is kept.
* `mode="probability"`: `scores[k]` = the max p_important over the pitch windows that overlap second k, else 0.0. The range is [0, 1].
  Use it for generic consumers, **not** for Andrew's z-score engine. With his engine, raw probabilities would never pass min_z = 0.8 reliably, and excitement would sit at ≤ 12.5 %.

Labels: seconds covered by a pitch window get that pitch's play type, prefixed with "Key play: " if p ≥ thr.
All other seconds get "No play". **There is no home-run or run-scored class.** "Key play" comes from the binary `important` head.

## 6. Integrating into Andrew's application

Andrew's contract (from his `app/learned_adapter.py.example`, as it was described to me):

```
score_seconds(video, seconds, has_audio, progress) -> (scores, labels)
  video     : pathlib.Path
  seconds   : how many seconds to analyse from the start (whole game unless the user set a limit)
  has_audio : False if no audio track
  progress  : progress(stage: str, fraction 0..1), updates the UI
  scores    : one float per second, higher = more important
  labels    : one short string per second
```

`integration/learned_adapter.py` implements exactly this signature and returns `(list[float], list[str])` of length `floor(seconds)`.
Steps:
1. Copy this whole folder into his build context as `mateo_model/`.
2. Use `integration/learned_adapter.py` as his `app/learned_adapter.py`.
3. Add the lines from `integration/Dockerfile.snippet`: the torch CPU wheel, `requirements.txt`, the backbone pre-download, `HF_HUB_OFFLINE=1`,
   `HL_PACKAGE_DIR=/app/mateo_model`.

The adapter loads the models at import time, which costs about 2 s plus imports once the backbones are cached. Set `HL_LAZY_LOAD=1` to load them on the first request instead.

What his engine does with our scores, and the settings we recommend:
* It picks peaks greedily and stops once the score drops below **min_z = 0.8**, so our calibrated plays are exactly the ones it keeps (it always keeps the first pick).
* It enforces a **20 s minimum gap** between peaks. Our pitch events are ≥ 12 s apart, so two key pitches less than 20 s apart collapse into one clip.
* **Clip length: set `POST_ROLL_S = 12`** (keep `PRE_ROLL_S = 5`). Our model judges a play on the 7 s pitch window plus the 7 s after it.
  His default clips are 12 s long (5 + 7) and would cut the ball in flight and the reaction. With POST_ROLL_S = 12 the clip spans `[start, start + 17 s]`.
* Excitement = clip(score / 8 · 100, 0, 100). p = thr shows 10 %, p = 0.8 shows about 42 %, p = 0.9 shows about 71 %, p = 1 shows 100 %.

Things to confirm on his side:
* The example file was not available to me. I implemented the contract as it was described above.
  If his file differs (argument order, numpy arrays instead of lists, how `seconds` is rounded), the change is a few lines in `integration/learned_adapter.py`.
* Dependency pins:
  * His image is `python:3.12-slim` with `numpy==2.5.3`, and this package was tested with exactly Python 3.12.13 + numpy 2.5.3.
  * `transformers` pulls in `pydantic` (2.14.4 in my test venv) and `huggingface_hub`. These did not conflict in a clean venv, but I did not install them together with his `fastapi==0.168.1` pin. Run `pip check` after building his image.

## 7. CPU performance

**Measured** on 2026-12-17 with `benchmark_cpu.py` in a clean Python 3.12 venv:
* CUDA hidden, device = CPU, fp32, no embeddings cache, backbones already in the HF cache.
* Input: the 10-minute demo clip (real broadcast, 720p).

| metric | value |
|---|---|
| CPU | Apple M5 (arm64), 10 logical cores; torch used 4 threads; 16 GB RAM |
| Video duration | 600.0 s (170 windows, 14 pitches detected) |
| Model load (backbones + checkpoints, cached) | 1.85 s |
| Inference (decode + embeddings + detector + scoring) | **89.5 s** |
| Total | 91.3 s (wall clock under `/usr/bin/time`: 92.1 s) |
| Real-time factor | 0.149 (6.7× faster than real time), ~526 ms per 7 s window |
| Peak RAM (max RSS, `/usr/bin/time -l`) | **2.83 GB** (2,826,600,448 bytes) |

**Estimates** (linear extrapolation of the measured real-time factor, same machine; not measured):
* 10-minute video: **~90 s** (this one was measured directly).
* 3.6 h game: ~32 min of inference. RAM grows by roughly 0.8 GB, because the full audio track is held in memory (16 kHz float32).

**Andrew's GCP VM (estimate, not measured):** it is most likely x86 with fewer, slower cores than an M5.
Expect something like **2–4×** slower on a 4-vCPU VM, i.e. ~3–6 min per 10 minutes of video and about 1–2 h for a full game.
Run `python benchmark_cpu.py --video demo/sample_game.mp4` on the VM for the real number. Leave ≥ 4 GB RAM for the process.

Speed tips that do not change outputs:
* Set `HL_NUM_THREADS` to the number of physical cores.
* Process one video at a time, because the extractor uses all cores.
* Use the `seconds` limit for long games.
* Use `--cache-dir` to make repeat runs on the same file instant.

## 8. Evaluation results (2 held-out test games)

Full tables and methodology are in `evaluation/evaluation_report.md`. I did not invent or re-run anything.
Test games: **F2QVELDu_Y4** (HOU at LAN, game_pk 526511) and **M85wXPRYuZE** (HOU at NYA, game_pk 526499).

| metric (test) | deployed model (concat + post) |
|---|---|
| Play-type mAP (7 classes, clip level, 3 seeds) | 0.842 ± 0.005 |
| Important: AP / ROC-AUC (14 positives of 906 clips) | 0.437 ± 0.032 / 0.911 ± 0.019 |
| Important at validation threshold: precision / recall / F1 | 0.304 ± 0.086 / 0.643 ± 0.058 / 0.400 ± 0.063 |
| Pitch detector on full games: precision / recall | 0.990 / 0.976 (F2QVELDu_Y4), 0.960 / 0.970 (M85wXPRYuZE) |
| End to end, calibrated threshold: important plays covered | 7/8 in 7.1 min (F2QVELDu_Y4), 4/6 in 4.5 min (M85wXPRYuZE) |
| End to end: selected events that are hits or important | 0.92 and 0.875 |

Accuracy is not meaningful here: with 1.5 % positives, always answering "not important" already scores 98.5 %.

## 9. Demo clip

* File: `Mateo_Highlights_demo_clip_F2QVELDu_Y4_11m-21m.mp4`, delivered next to the ZIP, **not inside it**.
* Source: 0:11:00–0:21:00 of test game F2QVELDu_Y4, re-encoded to H.264 720p30 + AAC.
* Content: 14 annotated pitches, including a home run at 05:10 in the clip.

`demo/sample_predictions.json` holds the model's real output for this clip:
* both score modes, labels, and events;
* the annotated ground-truth pitches inside the clip, for comparison.

**Copyright: this is MLB broadcast footage from YouTube (via the MLB-YouTube research dataset). We are not authorised to redistribute it.**
**Use it for internal testing only.** Do not publish it, ship it in the app, or put it in a public repo or bucket.
For a public demo, use footage you have rights to.

## 10. Known limitations

* **Sensitivity to window alignment.** Windows start every 3.5 s from the first analysed second.
  * Shifting the start by ~2 s, or re-encoding the file, can change `p_important` a lot for some plays.
    Measured on F2QVELDu_Y4: the 11:43 play scores 0.999 on the full-game grid, 0.001 when analysis starts at 11:00, and 0.85 on the re-encoded clip.
    The home run stays at 0.71–0.999 in every case.
  * Expect run-to-run differences when users trim videos differently.
  * A possible fix: average 2 grid offsets (0 and 1.75 s). It would cost 2× compute and was not evaluated, so it is not enabled.
* Small test set: 2 games, 14 important plays. All `important` metrics are noisy.
* Trained only on 2017 MLB postseason broadcasts (TV angles, commentary in English). Other leagues, amateur footage, or replays and highlights reels are out of distribution.
* No home-run or score class. "Important" is one binary notion (run scored, HR, or |ΔWE| ≥ 0.05).
* The detector uses ~3.7 min of context. It works on shorter videos (tested down to 25 s), but was trained on full games.
  Videos under 7 s produce no windows, so every second gets the background score.
* **No audio track means no usable output (measured).** The code runs and returns the right number of scores, but the pitch detector depends on audio.
  On the 10-minute demo clip with audio disabled it detected **0 of 14 pitches** (max p_activity 0.01), so every second scores -1.0.
  Treat `has_audio=False` as "model not applicable", for example by falling back to Andrew's heuristic scorer for those uploads.
* CPU cost scales linearly with duration (~0.15× real time on an M5, slower on a cloud VM).

## 11. Troubleshooting

| symptom | fix |
|---|---|
| `RuntimeError: ffmpeg not found` | `apt-get install -y ffmpeg`, or `pip install imageio-ffmpeg`, or `export FFMPEG_BIN=/path/to/ffmpeg` |
| Hangs or fails downloading `MCG-NJU/...` / `MIT/ast-...` | needs internet on first run; pre-download in the image and set `HF_HUB_OFFLINE=1` |
| `OSError ... offline mode` | backbones not in `$HF_HOME`; run the pre-download step with the same `HF_HOME` |
| `ImportError: Mateo's model package not found` | set `HL_PACKAGE_DIR` to the folder containing `hl_infer/` |
| pip pulls a multi-GB CUDA torch | install torch first from `https://download.pytorch.org/whl/cpu` |
| Process killed (OOM) | give the container ≥ 4 GB RAM (peak 2.8 GB for 10 min, plus ~4 MB per minute of audio), or use `seconds` |
| Warnings `enable_nested_tensor is True...` / `mel filter has all zero values` | harmless, the original pipeline prints them too |
| All scores are -1.0 | no pitch detected: no audio track (the detector needs audio), not a baseball broadcast, video < 7 s, or broken video track |

Run the tests with `CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/`.
Add `HL_TEST_VIDEO=demo/sample_game.mp4` to include the real-clip test.

## 12. Technical summary (for the slides / ML Canvas)

> **Model.** A two-stage audio-visual deep-learning model for baseball broadcasts.
> * Frozen pretrained encoders: VideoMAE-B (video) and AST (audio). They produce 768-d tokens for every 7 s window (3.5 s hop).
> * A trained transformer pitch detector (cross-modal attention + 3.7 min temporal context) finds every pitch.
> * A trained late-fusion transformer (HighlightNet, 2.6 M params) classifies the play into 7 classes and predicts whether it is a key moment.
>   It also looks at the 7 s after the pitch to capture crowd and commentator reaction.
>
> **Data.** 10 full 2017 MLB postseason games (MLB-YouTube), split by game 6/2/2.
> Key-moment labels come from Baseball Savant: run scored, home run, or |ΔWin-Expectancy| ≥ 0.05.
>
> **Results on 2 held-out games.**
> * Pitch detection P/R ≈ 0.96–0.99.
> * Play-type mAP 0.84.
> * Key-moment ROC-AUC 0.91, AP 0.44 (base rate 1.5 %).
> * At the validation-calibrated threshold, the highlight reel covers 11 of 14 key plays (79 %) in 11.6 min of video out of 6.3 h, and about 90 % of selected plays are hits or key plays.
>
> **Deployment.**
> * Runs CPU-only: PyTorch CPU wheel, fp32, ffmpeg. About 6.7× faster than real time on an Apple M5 CPU (10-min video in 90 s, 2.8 GB RAM peak); a cloud VM is estimated at 2–4× slower.
> * Outputs one importance score per second, calibrated so that the model's validation threshold equals the app's z = 0.8 cut-off.
>
> **Limitations.** Requires an audio track, small test set (14 key plays), postseason TV broadcasts only, sensitivity to window alignment, no explicit home-run class.
