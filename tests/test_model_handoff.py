"""
Tests for handing a teammate's model to the app (docs/MODEL_HANDOFF.md).

They build TINY made-up ONNX models with the `onnx` package: some that fit the
app, and some broken in one way each. A model that fits must run; every broken
one must be refused with a message that says what to fix. No real model,
dataset or PyTorch is needed. `onnx` comes with requirements-train.txt; without
it these tests are skipped.
"""

import json
import os

import numpy as np
import pytest

from sleepmon import report, stage_runner
from sleepmon.features import PreparedNight

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

FREQS, STEPS = stage_runner.window_shape()
REAL_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "stage_model")

GOOD_ABOUT = {"kind": "dnn", "version": "magnitude", "norm": "common_floor", "use_heart_rate": False,
              "test_scores": {"accuracy": 0.5, "macro_f1": 0.4, "kappa": 0.2}}


def write_model(folder, about=None, x_shape=None, side_shape=None, logits_shape=None,
                names=("x", "side", "logits"), n_out=4):
    """A made-up model: logits = side x W. It ignores x, which is fine for these checks.

    Shapes default to what the app expects for the kind in `about`.
    """
    about = dict(GOOD_ABOUT if about is None else about)
    sequence = about.get("kind") == "sequence"
    lead = [1, "windows"] if sequence else ["windows"]
    channels = 3 if about.get("version") == "xyz" else 1
    n_side = 6 if about.get("use_heart_rate") else 3
    x_shape = x_shape or lead + [channels, FREQS, STEPS]
    side_shape = side_shape or lead + [n_side]
    logits_shape = logits_shape or lead + [n_out]

    x_name, side_name, out_name = names
    n_in = side_shape[-1]          # the weights must match the side input the file declares
    weights = numpy_helper.from_array(np.linspace(-1, 1, n_in * n_out, dtype=np.float32).reshape(n_in, n_out), "W")
    graph = helper.make_graph(
        [helper.make_node("MatMul", [side_name, "W"], [out_name])], "tiny",
        [helper.make_tensor_value_info(x_name, TensorProto.FLOAT, x_shape),
         helper.make_tensor_value_info(side_name, TensorProto.FLOAT, side_shape)],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, logits_shape)], [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    os.makedirs(folder, exist_ok=True)
    onnx.save(model, os.path.join(folder, "model.onnx"))
    with open(os.path.join(folder, "model.json"), "w") as f:
        json.dump(about, f)
    return str(folder)


def refused(folder, **kwargs):
    """The ModelProblem message for a folder that must be refused."""
    with pytest.raises(stage_runner.ModelProblem) as caught:
        stage_runner.check_model_folder(folder, **kwargs)
    return str(caught.value)


def fake_night(n=20, channels=1, unusable=(3, 4)):
    usable = np.ones(n, dtype=bool)
    usable[list(unusable)] = False
    rng = np.random.default_rng(1)
    return PreparedNight(x=rng.uniform(0, 2, (n, channels, FREQS, STEPS)).astype(np.float32),
                         extra=rng.normal(size=(n, 3)).astype(np.float32), hr=np.zeros((n, 3), np.float32),
                         y=np.full(n, -1), usable=usable, scored=np.zeros(n, dtype=bool))


# --------------------------------------------------------------------------
# Models that fit
# --------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(os.path.join(REAL_MODEL, "model.onnx")), reason="no trained model")
def test_the_current_app_model_fits():
    about = stage_runner.check_model_folder(REAL_MODEL)
    assert about["kind"] in stage_runner.KINDS


@pytest.mark.parametrize("about", [
    GOOD_ABOUT,
    dict(GOOD_ABOUT, kind="cnn", version="xyz"),
    dict(GOOD_ABOUT, kind="sequence"),
    dict(GOOD_ABOUT, kind="sequence", version="xyz", use_heart_rate=True),
])
def test_a_model_that_follows_the_handoff_runs(tmp_path, about):
    folder = write_model(tmp_path / "m", about)
    runner, _ = stage_runner.StageRunner.from_folder(folder)
    night = fake_night(channels=3 if about["version"] == "xyz" else 1)
    proba = runner.predict_proba(night)
    assert proba.shape == (20, 4)
    assert np.allclose(proba[night.usable].sum(axis=1), 1.0)
    assert np.isnan(proba[~night.usable]).all()          # the app ignores unusable windows
    assert runner.input_shape[0] == (3 if about["version"] == "xyz" else 1)


def test_models_load_accepts_a_teammate_folder(tmp_path):
    from sleepmon import models
    runner = models.load(write_model(tmp_path / "m"))
    assert isinstance(runner, stage_runner.StageRunner)
    assert runner.input_shape == (1, FREQS, STEPS)       # what tune_postprocess.py reads


# --------------------------------------------------------------------------
# Models that must be refused, each with a reason
# --------------------------------------------------------------------------

def test_missing_files_are_named(tmp_path):
    folder = write_model(tmp_path / "m")
    os.remove(os.path.join(folder, "model.json"))
    assert "model.json" in refused(folder)


@pytest.mark.parametrize("change, words", [
    ({"kind": "transformer"}, '"kind"'),
    ({"version": "gyro"}, '"version"'),
    ({"norm": "zscore"}, '"norm"'),
    ({"use_heart_rate": "yes"}, '"use_heart_rate"'),
    ({"test_scores": {"accuracy": 0.5}}, '"test_scores"'),
])
def test_bad_model_json_is_explained(tmp_path, change, words):
    folder = write_model(tmp_path / "m", dict(GOOD_ABOUT, **change))
    assert words in refused(folder)


def test_missing_test_scores_are_allowed_while_measuring_them(tmp_path):
    about = {k: v for k, v in GOOD_ABOUT.items() if k != "test_scores"}
    folder = write_model(tmp_path / "m", about)
    assert '"test_scores"' in refused(folder)
    stage_runner.check_model_folder(folder, need_scores=False)      # what check_model.py does first


def test_wrong_names_are_explained(tmp_path):
    folder = write_model(tmp_path / "m", names=("input", "side", "logits"))
    assert '"x" and "side"' in refused(folder)
    folder = write_model(tmp_path / "n", names=("x", "side", "output"))
    assert '"logits"' in refused(folder)


def test_wrong_channel_count_is_explained(tmp_path):
    # A 3-channel network, but model.json says magnitude (1 channel).
    folder = write_model(tmp_path / "m", x_shape=["windows", 3, FREQS, STEPS])
    message = refused(folder)
    assert '"x" must be shaped (windows, 1, ' in message and "(windows, 3," in message.replace("'", "")


def test_three_stages_instead_of_four_is_explained(tmp_path):
    folder = write_model(tmp_path / "m", n_out=3)
    assert '"logits" must be shaped (windows, 4)' in refused(folder)


def test_heart_rate_needs_six_side_numbers(tmp_path):
    folder = write_model(tmp_path / "m", dict(GOOD_ABOUT, use_heart_rate=True), side_shape=["windows", 3])
    assert '"side" must be shaped (windows, 6)' in refused(folder)


def test_a_fixed_night_length_is_refused(tmp_path):
    folder = write_model(tmp_path / "m", x_shape=[8, 1, FREQS, STEPS], side_shape=[8, 3], logits_shape=[8, 4])
    assert "any number of windows" in refused(folder)


def test_a_per_window_model_labelled_as_sequence_is_refused(tmp_path):
    # Shapes of a DNN, but model.json says "sequence" (whole night at once).
    folder = write_model(tmp_path / "m", dict(GOOD_ABOUT, kind="sequence"),
                         x_shape=["windows", 1, FREQS, STEPS], side_shape=["windows", 3],
                         logits_shape=["windows", 4])
    assert '(1, windows, 1, ' in refused(folder)


def test_a_file_that_is_not_onnx_is_explained(tmp_path):
    folder = write_model(tmp_path / "m")
    with open(os.path.join(folder, "model.onnx"), "wb") as f:
        f.write(b"not a model")
    assert "cannot open model.onnx" in refused(folder)


# --------------------------------------------------------------------------
# The PDF describes whichever model is running
# --------------------------------------------------------------------------

def test_the_report_describes_the_model_from_model_json():
    assert "LSTM" in report.describe_model({"kind": "sequence", "description": "An LSTM did it."})
    assert "DNN" in report.describe_model({"kind": "dnn"})
    assert "CNN" in report.describe_model({"kind": "cnn"})
    assert "in order" in report.describe_model({"kind": "sequence"})
