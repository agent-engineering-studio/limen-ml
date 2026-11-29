"""Drift report, retraining trigger, flattening, and the rainfall network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from limen_ml import matrix, rainfall_cnn
from limen_ml.drift import DriftReport, RetrainingTrigger, make_report, worst
from limen_ml.folds import SpatialBlockGrid, fold_index, spatial_block_folds


def test_report_marks_alerts() -> None:
    r = make_report(
        reference=[0.0] * 50 + [1.0] * 50,
        candidate=[1.0] * 100,
        reference_probs=[0.1] * 10,
        candidate_probs=[0.4] * 10,
        psi_alert=0.2,
        ks_alert=0.3,
        pred_alert=0.2,
    )
    assert r.psi_alert and r.ks_alert and r.pred_alert and r.any_alert


def _r(psi: float, alert: bool = False) -> DriftReport:
    return DriftReport(psi, 0.0, 0.0, alert, False, False)


def test_worst_prefers_an_alert_then_the_highest_psi() -> None:
    assert worst({"a": _r(0.5), "b": _r(0.1, alert=True)})[0] == "b"
    assert worst({"a": _r(0.5), "b": _r(0.1)})[0] == "a"
    with pytest.raises(ValueError):
        worst({})


def test_trigger() -> None:
    quiet = _r(0.0)
    assert not RetrainingTrigger.from_inputs(
        drift=quiet, new_events_since_last_train=3
    ).should_retrain
    assert RetrainingTrigger.from_inputs(drift=quiet, new_events_since_last_train=60).should_retrain
    assert RetrainingTrigger.from_inputs(
        drift=_r(0.3, alert=True), new_events_since_last_train=0
    ).reason.startswith("PSI")
    ks = DriftReport(0.0, 0.5, 0.0, False, True, False)
    pred = DriftReport(0.0, 0.0, 0.5, False, False, True)
    assert RetrainingTrigger.from_inputs(drift=ks, new_events_since_last_train=0).reason.startswith(
        "KS"
    )
    assert RetrainingTrigger.from_inputs(
        drift=pred, new_events_since_last_train=0
    ).reason.startswith("prediction")


def test_flatten_keeps_only_numbers() -> None:
    assert matrix.flatten({"a": {"x": 1, "b": True, "s": "312"}, "n": 3}) == {"a.x": 1.0}


def test_grid_and_folds() -> None:
    assert SpatialBlockGrid(0.5).block_for(16.8, 41.1) == "33|82"
    with pytest.raises(ValueError):
        spatial_block_folds(["a"], 1)
    assert spatial_block_folds([], 3) == [[], [], []]
    np.testing.assert_array_equal(fold_index(["a", "b", "z"], [["a"], ["b"]]), [0, 1, 0])


def test_rainfall_model_without_a_model_is_neutral(tmp_path: Path) -> None:
    p = rainfall_cnn.RainfallProbability(tmp_path / "none.onnx")
    assert p.predict([1.0] * 10) == rainfall_cnn.NEUTRAL
    assert p.model_path == tmp_path / "none.onnx"
    assert p.sequence_length == 168


def test_pad_or_trim() -> None:
    assert rainfall_cnn.pad_or_trim([1.0, 2.0], length=4) == [0.0, 0.0, 1.0, 2.0]
    assert rainfall_cnn.pad_or_trim([1.0, 2.0, 3.0], length=2) == [2.0, 3.0]


def test_train_and_serve_the_network(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    rng = np.random.default_rng(0)
    x = rng.gamma(1.0, 1.0, size=(32, rainfall_cnn.SEQUENCE_LENGTH_HOURS))
    y = (x[:, -24:].sum(axis=1) > 24).astype(float)
    out = rainfall_cnn.train_rainfall_cnn(x, y, epochs=1, onnx_path=tmp_path / "m.onnx")
    assert out.onnx_path is not None and out.onnx_path.exists()
    p = rainfall_cnn.RainfallProbability(out.onnx_path).predict(list(x[0]))
    assert 0.0 <= p <= 1.0
    with pytest.raises(ValueError):
        rainfall_cnn.train_rainfall_cnn(np.zeros((2, 10)), np.zeros(2))


def test_a_failed_export_is_logged_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(model: object, dest: Path) -> Path:
        raise RuntimeError("no onnx")

    monkeypatch.setattr(rainfall_cnn, "export_onnx", broken)
    with caplog.at_level("WARNING", logger=rainfall_cnn.__name__):
        assert rainfall_cnn.try_export_onnx(object(), tmp_path / "m.onnx") is None
    assert "no onnx" in caplog.text


def test_training_survives_a_failed_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")

    def broken(model: object, dest: Path) -> Path:
        raise RuntimeError("no onnx")

    monkeypatch.setattr(rainfall_cnn, "export_onnx", broken)
    x = np.random.default_rng(0).gamma(1.0, 1.0, size=(8, rainfall_cnn.SEQUENCE_LENGTH_HOURS))
    out = rainfall_cnn.train_rainfall_cnn(x, np.zeros(8), epochs=1, onnx_path=tmp_path / "m.onnx")
    assert out.onnx_path is None and out.epochs == 1
