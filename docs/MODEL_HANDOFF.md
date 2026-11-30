# Handing over a sleep stage model to the web app

For: the model team (DNN, CNN, LSTM/Transformer). From: the Cloud Processing and
Application subsystem.

The team picks the best model by 3/26/27 (Planner task 21). The web app can run
**any** of the three if it is handed over as described here: one folder with two
files, `model.onnx` and `model.json`. A check script tells you in plain words
whether your folder fits, before anyone touches the app.

**Short version**

1. Train on the arrays our code makes (section 2), on the shared split of people.
2. Export to ONNX with inputs `x` and `side`, output `logits` (section 3).
3. Write `model.json` (section 4).
4. Run `python scripts/check_model.py <your folder> --score-on test` and send the
   folder plus the printed table (section 5).

---

## 1. What the app gives your model, and what it needs back

The app cuts a night into **5-second windows** and makes one spectrogram per
window. Your model gets the whole night's windows and returns one score per stage
for each window.

### Inputs

| Name | Shape (per-window models) | Shape (whole-night models) | What it is |
|---|---|---|---|
| `x` | `(windows, C, 12, 9)` | `(1, windows, C, 12, 9)` | Spectrograms, float32 |
| `side` | `(windows, 3)` or `(windows, 6)` | `(1, windows, 3)` or `(1, windows, 6)` | A few extra numbers per window, float32 |

- **`windows`** is the number of 5-second windows in the night. It changes from night
  to night, so the ONNX file must accept **any** number (a named dimension). An 8-hour
  night has 5,760 windows; plan for up to 12 hours (8,640).
- **`C`** is 1 or 3, set by `"version"` in model.json:
  - `"magnitude"`: 1 channel, the total size of the movement. **The current app model uses this.**
  - `"xyz"`: 3 channels, one per accelerometer axis.
- **12** frequency rows: 1, 2, 3 ... 12 Hz.
- **9** time steps inside the window: 1-second slices, every 0.5 seconds.
- The values are log10 movement strength, then scaled by `"norm"` in model.json.
  With `"common_floor"` (recommended, and what the current model uses), 0 means
  no movement above sensor noise and values run up to about 2.3.
- **Unusable windows** (gaps, broken readings) arrive as all zeros in `x`, with the
  `usable` number in `side` set to 0. The app ignores your answer for those windows,
  but your model must still return a row for them.

`side` holds, in this order:

| Column | Name | Meaning |
|---|---|---|
| 0 | `turn_within_window` | How much the wrist turned inside the window (log scale, 0 = none) |
| 1 | `turn_since_last_window` | How much it turned since the window before |
| 2 | `usable` | 1 if the window has good data, 0 if not |
| 3 to 5 | heart rate (only if `"use_heart_rate": true`) | Heart rate against the person's own night, its change, and 1 if heart rate was present |

You may ignore `side` inside your network, but the input must exist with this shape.

The gyroscope is **not** part of the model input today. The app processes it, but
no model reads it. If your model needs it, talk to Anna first.

### Output

| Name | Shape (per-window) | Shape (whole-night) | What it is |
|---|---|---|---|
| `logits` | `(windows, 4)` | `(1, windows, 4)` | One raw score per stage, float32 |

- Stage order is fixed: **0 Awake, 1 Light, 2 Deep, 3 REM** (`config.STAGES`).
  The expert labels `y` in our arrays use the same order.
- Give **raw scores** (before softmax). The app applies softmax itself, then smooths
  and calibrates the confidence. If your network already ends in softmax, export
  the layer before it.

### Per-window or whole-night?

Set by `"kind"` in model.json:

| kind | How the app feeds it | Fits |
|---|---|---|
| `"dnn"` | Windows in batches of up to 4,096, each window on its own | DNN |
| `"cnn"` | The same as `"dnn"` | CNN |
| `"sequence"` | The **whole night at once, in order**, with a batch size of 1 | LSTM, Transformer, CNN + LSTM |

**Transformer note:** full self-attention over 8,640 windows is a table of
8,640 x 8,640 numbers per head per layer: about 300 MB each in float32.
Streamlit's free server may give the app as little as 690 MB in total. Use
attention over a limited neighbourhood (for example ±10 minutes), or attend over
30-second groups instead of single windows, and check the memory (section 5).

## 2. Train on the same input the app makes

Do not rebuild the spectrograms yourself: small differences (a different filter,
window edge or scale) would mean the model sees different numbers in the app
than in training. Read them from our code instead.

Training arrays, already split by person:

```python
from sleepmon import experiments

sets = experiments.load_sets(version="magnitude", norm="common_floor")
for night in sets["train"]:
    night.x        # (windows, C, 12, 9)  the `x` input
    night.extra    # (windows, 3)         the `side` input (without heart rate)
    night.hr       # (windows, 3)         add these 3 columns for a heart rate model
    night.y        # (windows,)           expert stage 0..3, or -1 if none
    night.scored   # (windows,)           True where usable AND an expert stage exists
```

This needs the datasets downloaded and their features built (`docs/DATASETS.md`).
Train only on `night.scored` windows. For whole-night models, feed whole nights in
order and leave the unscored windows in the sequence, but out of the loss.

**Same people for everyone:** `splits/people_split.json` decides who is in train,
validation and test. Every model must use it, or the comparison is not fair.
Choose all settings on the **validation** people; use the **test** people once, at
the end.

If Khizer's preprocessing makes the training spectrograms instead, run one
recording through both his code and `sleepmon.pipeline.process_csv`, and check
that the arrays match before training on them.

## 3. Export to ONNX

From PyTorch (this is what `NeuralModel.export_onnx` in `sleepmon/models/neural.py`
does for our models):

```python
import torch

network.eval()
C, n_side = 1, 3                     # 3 channels for "xyz"; 6 side numbers with heart rate
# Per-window models (DNN, CNN):
x = torch.zeros(8, C, 12, 9)
side = torch.zeros(8, n_side)
moving = {"x": {0: "windows"}, "side": {0: "windows"}, "logits": {0: "windows"}}
# Whole-night models (LSTM, Transformer) use these three lines instead:
# x = torch.zeros(1, 8, C, 12, 9)
# side = torch.zeros(1, 8, n_side)
# moving = {"x": {1: "windows"}, "side": {1: "windows"}, "logits": {1: "windows"}}

torch.onnx.export(network, (x, side), "model.onnx",
                  input_names=["x", "side"], output_names=["logits"],
                  dynamic_axes=moving, dynamo=False)
```

- `network(x, side)` must take both inputs, in that order.
- `dynamic_axes` is what lets the file accept any night length. The check refuses a
  file without it.
- The app runs the file with **onnxruntime 1.32** on 2 ordinary processors (no GPU).
- Keep `model.onnx` well under 100 MB (GitHub refuses larger files). The current one is 0.5 MB.

## 4. Write model.json

Next to `model.onnx`. The numbers below are made up; fill in your own.

```json
{
  "kind": "sequence",
  "version": "magnitude",
  "norm": "common_floor",
  "use_heart_rate": false,
  "test_scores": {"accuracy": 0.51, "macro_f1": 0.47, "kappa": 0.30},
  "description": "A neural network (an LSTM followed by a Transformer reading the night in order) estimated the sleep stage of each window.",
  "label": "lstm-transformer-v3",
  "made_by": "Zeporah Jerome",
  "scored_on": "test"
}
```

| Field | Required? | Allowed values |
|---|---|---|
| `kind` | yes | `"dnn"`, `"cnn"`, `"sequence"` |
| `version` | yes | `"magnitude"` (C = 1) or `"xyz"` (C = 3) |
| `norm` | yes | `"common_floor"`, `"absolute"` or `"relative"` (the same one you trained with) |
| `use_heart_rate` | yes | `true` or `false` (`side` then has 6 or 3 columns) |
| `test_scores` | yes | `accuracy`, `macro_f1`, `kappa` on the **test** people, as printed by the check script. The page shows them to every user |
| `description` | no, but please | One sentence for the PDF report, in the style above. Without it the PDF uses a general sentence for your `kind` |
| `label`, `made_by`, `scored_on` | no | For the team's records |

## 5. Check it and send it

```bash
python scripts/check_model.py path/to/your_folder --score-on test
```

It checks the file names, shapes, stage count, any night length, and runs two
trial nights. Then it runs the made-up sample night through the whole app path
and scores the model on the shared test people with the same code as every other
model. A folder that does not fit gets a list of exactly what to change.

The first time, leave `test_scores` out of model.json: the script measures them
and prints the line to paste in. Run it once more afterwards; it ends with
"Ready for the app".

Output for the current app model:

```
  OK: kind sequence, input magnitude (1 channel(s) x 12 frequencies x 9 steps), scaling common_floor, heart rate no
  OK: the sample night ran (5088 windows). Stages: awake 35%, light 46%, deep 5%, REM 13%

            windows accuracy macro F1  kappa |  awake rec  light rec   deep rec    REM rec
ALL           31797    0.468    0.429  0.234 |       0.76       0.49       0.47       0.22
```

Send Anna the folder (both files) and the printed table. Do not send any recordings.

**Memory and speed:** the app must finish an 8-hour night in under 10 minutes
(F.9) on Streamlit's free server. The current model takes about 1 to 2 seconds on a
laptop. If yours takes more than about 30 seconds for the sample night on a laptop,
or noticeably slows the computer, tell Anna before the comparison.

## 6. Putting the chosen model into the app (Anna)

1. Copy the two files into `models/stage_model/`, replacing the old ones.
2. Re-make the confidence calibration and the healthy reference for the new model.
   Both depend on the model, so the old ones must not be reused:
   ```bash
   python scripts/tune_postprocess.py models/stage_model
   ```
   ```bash
   python scripts/build_reference.py models/stage_model
   ```
3. Run `python -m pytest` and the app, and update `docs/RESULTS.md` and the README numbers.

If `models/stage_model/` ever holds a model that does not fit, the app refuses to
start and names the problem, rather than showing wrong sleep stages.
