"""limen-ml against Limen's own code, frozen in ``tests/limen_reference.py``."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from limen_ml import drift, folds, matrix, metrics, train
from tests import limen_reference as ref


@dataclass(frozen=True)
class _Sample:
    features: dict[str, Any]
    label: int
    split_block: str


NAMES = ("static.slope", "static.twi", "rain.r24", "rain.r72", "insar.v")


def _missing(name: str) -> float:
    return math.nan if name.startswith("insar.") else 0.0


def _samples(seed: int, n: int = 240) -> list[_Sample]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        label = int(rng.random() < 0.2)
        r24 = rng.gammavariate(2, 10) + 25 * label
        feats: dict[str, Any] = {
            "static": {
                "slope": rng.uniform(0, 45) + 8 * label,
                "twi": rng.gauss(8, 2),
                "code": "312",
            },
            "rain": {"r24": r24, "r72": r24 * 1.8 + rng.gauss(0, 3)},
        }
        if rng.random() < 0.7:
            feats["insar"] = {"v": rng.gauss(-2 * label, 3)}
        out.append(_Sample(feats, label, f"{i % 12}|{(i // 12) % 3}"))
    return out


def _matrix(seed: int) -> matrix.TrainingMatrix:
    return matrix.to_matrix(_samples(seed), NAMES, missing=_missing)


@pytest.mark.parametrize("seed", range(20))
def test_matrix_sha_and_pruning_are_limens(seed: int) -> None:
    samples = _samples(seed)
    ours = matrix.to_matrix(samples, NAMES, missing=_missing)
    theirs = ref.to_matrix(samples, NAMES, _missing)
    np.testing.assert_array_equal(ours.X, theirs.X)
    np.testing.assert_array_equal(ours.y, theirs.y)
    assert ours.groups == theirs.groups
    assert matrix.matrix_sha(ours) == ref.matrix_sha(theirs)
    for threshold in (0.5, 0.9, 0.99):
        (a, da), (b, db) = (
            matrix.prune_collinear(ours, threshold=threshold),
            ref.prune_collinear(theirs, threshold=threshold),
        )
        assert a.feature_names == b.feature_names
        assert da == db


@pytest.mark.parametrize("seed", range(20))
def test_folds_are_limens(seed: int) -> None:
    rng = random.Random(seed)
    blocks = [f"{rng.randint(0, 30)}|{rng.randint(0, 30)}" for _ in range(rng.randint(0, 80))]
    k = rng.randint(2, 7)
    assert folds.spatial_block_folds(blocks, k, rng_seed=seed) == ref.spatial_block_folds(
        blocks, k, rng_seed=seed
    )
    assert folds.class_weight(np.array([0, 0, 0, 1])) == ref._class_weight(np.array([0, 0, 0, 1]))


@pytest.mark.parametrize("seed", range(3))
def test_cross_validation_is_limens(seed: int) -> None:
    m = _matrix(seed)
    f = folds.spatial_block_folds(list(m.groups), 4, rng_seed=seed)
    params = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 5, "n_estimators": 60}
    ours = train.cross_validate(m, f, params)
    auc, std, brier, oof, _ = ref._cv_eval(m, f, params)
    assert ours.auc_pr_mean == pytest.approx(auc, abs=1e-12)
    assert ours.auc_pr_std == pytest.approx(std, abs=1e-12)
    assert ours.brier_mean == pytest.approx(brier, abs=1e-12)
    np.testing.assert_allclose(ours.oof_prob, oof, atol=1e-12)


def test_objective_is_limens() -> None:
    import optuna

    m = _matrix(7)
    f = folds.spatial_block_folds(list(m.groups), 3, rng_seed=7)
    trial = optuna.trial.FixedTrial(
        {
            "learning_rate": 0.05,
            "num_leaves": 20,
            "min_data_in_leaf": 6,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "lambda_l1": 0.1,
            "lambda_l2": 0.2,
            "n_estimators": 100,
        }
    )
    assert train.objective(m, f)(trial) == pytest.approx(
        ref._objective_factory(m, f)(trial), abs=1e-12
    )


def test_algorithm_comparison_is_limens() -> None:
    m = _matrix(3)
    f = folds.spatial_block_folds(list(m.groups), 4, rng_seed=3)
    ours = train.compare_algorithms(m, f, seed=11)
    theirs = ref._compare_algorithms(m, f, seed=11)
    assert ours.keys() == theirs.keys()
    for name in ours:
        assert ours[name]["auc_pr"] == pytest.approx(theirs[name]["auc_pr"], abs=1e-9)
        assert ours[name]["brier"] == pytest.approx(theirs[name]["brier"], abs=1e-9)


def test_tune_fit_calibrate_and_explain() -> None:
    m = _matrix(5)
    f = folds.spatial_block_folds(list(m.groups), 3, rng_seed=5)
    best = train.tune(m, f, trials=3, seed=5)
    assert best == train.tune(m, f, trials=3, seed=5)
    cv = train.cross_validate(m, f, best)
    iso = train.fit_isotonic(cv.oof_prob, cv.y)
    calibrated = iso.transform(cv.oof_prob)
    assert ((calibrated >= 0) & (calibrated <= 1)).all()
    model = train.fit_final(m, best, seed=5)
    assert model.predict_proba(m.X).shape == (len(m.y), 2)
    assert train.shap_explainer(model) is not None
    assert set(metrics.conformal_quantiles(m.y, calibrated)) == {"q80", "q90", "q95"}


def test_too_few() -> None:
    assert train.too_few([0, 1] * 5)
    assert train.too_few([0] * 40)
    assert not train.too_few([0, 1] * 10)


@pytest.mark.parametrize("seed", range(50))
def test_drift_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    a = [rng.gauss(0, 1) for _ in range(rng.randint(0, 200))]
    b = [rng.gauss(rng.uniform(-1, 1), rng.uniform(0.5, 2)) for _ in range(rng.randint(0, 200))]
    if rng.random() < 0.3:
        b = list(a)
    assert drift.population_stability_index(a, b) == ref.population_stability_index(a, b)
    assert drift.ks_distance(a, b) == ref.ks_distance(a, b)
    assert drift.prediction_drift(a, b) == ref.prediction_drift(a, b)


def test_threshold_sweep() -> None:
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.7, 0.05, 0.6])
    for point in metrics.threshold_sweep(y, p):
        assert point["threshold"] == pytest.approx(
            float(np.quantile(p[y == 1], 1 - point["recall_target"]))
        )
        assert 0.0 <= point["far"] <= 1.0
    assert metrics.threshold_sweep(np.zeros(3), np.ones(3))[0] == {
        "recall_target": 0.5,
        "threshold": 1.0,
    }
