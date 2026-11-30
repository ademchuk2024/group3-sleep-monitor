"""
stage_runner.py - Runs a finished neural model inside the web app.

Training needs PyTorch, which is large (well over 1 GB installed). The web
app only needs to RUN the finished network, so the network is saved in the
ONNX format (NeuralModel.export_onnx) and run here with onnxruntime, which
is a small fraction of the size and is quick on an ordinary processor. That
keeps the app inside Streamlit Community Cloud's free limits.

A StageRunner answers exactly like the NeuralModel it was exported from
(tests/test_models.py checks this), so the scores measured in training are
the scores the app gets.

Any teammate's model can run here too, if it follows docs/MODEL_HANDOFF.md.
check_model_folder() checks that before the app uses a model, so a model
that does not fit is refused with a plain reason instead of giving wrong stages.
"""

import functools
import json
import os

import numpy as np
import onnxruntime

N_STAGES = 4
KINDS = ("dnn", "cnn", "sequence")       # how windows are fed in (see predict_proba)
VERSIONS = ("xyz", "magnitude")          # the same as pipeline.INPUT_VERSIONS
NORMS = ("absolute", "common_floor", "relative")   # the same as features.NORMS
CHANNELS = {"xyz": 3, "magnitude": 1}
SIDE_NUMBERS = 3                         # features.EXTRA_NAMES, plus 3 more with heart rate
SCORE_NAMES = ("accuracy", "macro_f1", "kappa")   # shown on the page and in the PDF


class ModelProblem(ValueError):
    """A model folder the app cannot use. The message lists every problem found."""


def softmax(logits):
    """Raw scores -> likelihoods that add up to 1 (done here, so models give raw scores)."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


@functools.lru_cache(maxsize=1)
def window_shape():
    """(frequencies, time steps) of one window's spectrogram, as the app makes it.

    Measured by running the app's own signal processing on one made-up minute,
    so it stays right if a setting in config.py changes.
    """
    from sleepmon import pipeline   # here, not at the top: the pipeline is only needed for this

    rate = 50.0
    t = np.arange(int(60 * rate)) / rate
    accel = np.random.default_rng(0).normal(0, 0.01, (len(t), 3))
    accel[:, 2] += 1.0
    spec = pipeline.process(t, accel).spec_mag
    return int(spec.shape[2]), int(spec.shape[3])


def _is_fixed(dim):
    """True if an ONNX dimension is a fixed number (not a named, any-size dimension)."""
    return isinstance(dim, int) and dim > 0


def check_model_folder(folder, need_scores=True):
    """Check that a model folder fits the app. Returns what model.json says.

    Raises ModelProblem listing everything that is wrong, so the person who
    made the model can fix it all at once. See docs/MODEL_HANDOFF.md.

    need_scores=False skips the "test_scores" check only. scripts/check_model.py
    uses it, because that script is how a teammate measures those scores.
    """
    onnx_path = os.path.join(folder, "model.onnx")
    json_path = os.path.join(folder, "model.json")
    missing = [os.path.basename(p) for p in (onnx_path, json_path) if not os.path.exists(p)]
    if missing:
        raise ModelProblem(f"The model folder {folder} is missing {' and '.join(missing)}.")

    problems = []
    try:
        with open(json_path) as f:
            about = json.load(f)
    except ValueError as e:
        raise ModelProblem(f"model.json is not valid JSON: {e}") from None

    # 1. model.json says how to feed the model.
    kind, version, norm = about.get("kind"), about.get("version"), about.get("norm")
    use_hr = about.get("use_heart_rate", False)
    if kind not in KINDS:
        problems.append(f'model.json "kind" must be one of {KINDS}, not {kind!r}.')
    if version not in VERSIONS:
        problems.append(f'model.json "version" must be one of {VERSIONS}, not {version!r}.')
    if norm not in NORMS:
        problems.append(f'model.json "norm" must be one of {NORMS}, not {norm!r}.')
    if not isinstance(use_hr, bool):
        problems.append(f'model.json "use_heart_rate" must be true or false, not {use_hr!r}.')
    scores = about.get("test_scores")
    if need_scores and (not isinstance(scores, dict)
                        or not all(isinstance(scores.get(k), (int, float)) for k in SCORE_NAMES)):
        problems.append('model.json "test_scores" must give "accuracy", "macro_f1" and "kappa" as numbers '
                        "(measured on the test people; the page shows them). "
                        "`python scripts/check_model.py <folder> --score-on test` prints them.")
    if "description" in about and not isinstance(about["description"], str):
        problems.append('model.json "description" must be one sentence of text.')
    if problems:
        raise ModelProblem("\n".join(problems))

    # 2. The ONNX file has the inputs and output the app sends and reads.
    try:
        session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    except Exception as e:   # onnxruntime raises several kinds of errors for a bad file
        raise ModelProblem(f"onnxruntime cannot open model.onnx: {e}") from None
    inputs = {i.name: i.shape for i in session.get_inputs()}
    outputs = {o.name: o.shape for o in session.get_outputs()}
    if set(inputs) != {"x", "side"}:
        problems.append(f'model.onnx must take exactly two inputs named "x" and "side", not {sorted(inputs)}.')
    if "logits" not in outputs:
        problems.append(f'model.onnx must give an output named "logits", not {sorted(outputs)}.')
    if problems:
        raise ModelProblem("\n".join(problems))

    # 3. The shapes match what the app makes.
    lead = 2 if kind == "sequence" else 1          # (1, windows, ...) or (windows, ...)
    lead_text = "(1, windows, " if kind == "sequence" else "(windows, "
    freqs, steps = window_shape()
    channels = CHANNELS[version]
    n_side = SIDE_NUMBERS * (2 if use_hr else 1)
    expect = {
        "x": (lead + 3, (channels, freqs, steps), f"{lead_text}{channels}, {freqs}, {steps})"),
        "side": (lead + 1, (n_side,), f"{lead_text}{n_side})"),
        "logits": (lead + 1, (N_STAGES,), f"{lead_text}{N_STAGES})"),
    }
    shapes = dict(inputs, logits=outputs["logits"])
    for name, (rank, tail, text) in expect.items():
        shape = shapes[name]
        fixed_tail = all(not _is_fixed(d) or d == want for d, want in zip(shape[lead:], tail))
        if len(shape) != rank or not fixed_tail:
            problems.append(f'"{name}" must be shaped {text} for kind "{kind}", version "{version}"'
                            f"{' with heart rate' if use_hr else ''}; the file says {tuple(shape)}.")
        elif _is_fixed(shape[lead - 1]):
            problems.append(f'"{name}" must accept any number of windows (a named dimension such as '
                            f'"windows"), but the file fixes it at {shape[lead - 1]}. '
                            "Export with dynamic_axes (see docs/MODEL_HANDOFF.md).")
    if problems:
        raise ModelProblem("\n".join(problems))

    # 4. A trial run on made-up input, with two different night lengths.
    for n_windows in (7, 31):
        size = (1, n_windows) if kind == "sequence" else (n_windows,)
        x = np.random.default_rng(n_windows).uniform(0, 2, size + (channels, freqs, steps)).astype(np.float32)
        side = np.zeros(size + (n_side,), dtype=np.float32)
        try:
            logits = session.run(["logits"], {"x": x, "side": side})[0]
        except Exception as e:
            raise ModelProblem(f"model.onnx failed on a trial night of {n_windows} windows: {e}") from None
        if logits.shape != size + (N_STAGES,):
            raise ModelProblem(f"On a trial night of {n_windows} windows, \"logits\" came back shaped "
                               f"{logits.shape}, not {size + (N_STAGES,)}.")
        if not np.isfinite(logits).all():
            raise ModelProblem("model.onnx gave NaN or infinite scores on a trial night.")
    return about


class StageRunner:
    """Loads model.onnx and gives the same predict_proba as the trained model.

    kind              "dnn", "cnn" or "sequence" (decides how windows are fed in)
    use_heart_rate    whether the network was trained with heart rate numbers
    """

    def __init__(self, onnx_path, kind, use_heart_rate=False, version="xyz", norm="common_floor"):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2            # Streamlit Community Cloud gives 2 processors
        self.session = onnxruntime.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
        self.kind = kind
        self.use_heart_rate = use_heart_rate
        self.version = version
        self.norm = norm

    @property
    def input_shape(self):
        """(channels, frequencies, time steps) of one window, read from the ONNX file.
        The same attribute NeuralModel has, so the tuning scripts can use either."""
        return tuple(next(i.shape for i in self.session.get_inputs() if i.name == "x")[-3:])

    @classmethod
    def from_folder(cls, folder, need_scores=True):
        """Check, then load model.onnx together with model.json, which says how it was trained.
        Raises ModelProblem if the folder does not fit the app."""
        about = check_model_folder(folder, need_scores=need_scores)
        return cls(os.path.join(folder, "model.onnx"), kind=about["kind"],
                   use_heart_rate=about.get("use_heart_rate", False),
                   version=about.get("version", "xyz"), norm=about.get("norm", "common_floor")), about

    def side_numbers(self, night):
        if self.use_heart_rate:
            return np.concatenate([night.extra, night.hr], axis=1).astype(np.float32)
        return night.extra.astype(np.float32)

    def predict_proba(self, night):
        """(windows, 4) stage likelihoods; NaN rows where a window is unusable."""
        out = np.full((len(night.x), N_STAGES), np.nan, dtype=np.float32)
        if not night.usable.any():
            return out
        x = night.x.astype(np.float32)
        side = self.side_numbers(night)
        if self.kind == "sequence":
            # The whole night at once, in order, as during training.
            logits = self.session.run(["logits"], {"x": x[None], "side": side[None]})[0][0]
            out[night.usable] = softmax(logits)[night.usable]
        else:
            rows = np.flatnonzero(night.usable)
            for begin in range(0, len(rows), 4096):
                pick = rows[begin:begin + 4096]
                logits = self.session.run(["logits"], {"x": x[pick], "side": side[pick]})[0]
                out[pick] = softmax(logits)
        return out
