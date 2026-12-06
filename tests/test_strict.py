"""The strict metrics (#14): absent is not zero, and what is measured says on what."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from limen_ml import folds, metrics, train
from limen_ml.matrix import TrainingMatrix
from tests.test_parity import _matrix

PARAMS = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 5, "n_estimators": 40}


# --------------------------------------------------------------------------- inputs


@pytest.mark.parametrize(
    ("y", "p", "match"),
    [
        ([0, 2], [0.1, 0.2], "labels"),
        ([0, 1], [0.1, math.nan], "probability"),
        ([0, 1], [0.1, math.inf], "probability"),
        ([0, 1], [-0.01, 0.5], "probability"),
        ([0, 1], [0.5, 1.01], "probability"),
        ([0, 1], [0.5], "same length"),
    ],
)
def test_check_binary_refuses_what_is_not_a_label_or_a_probability(
    y: list[float], p: list[float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        metrics.check_binary(y, p)


# --------------------------------------------------------------------------- operating points


def test_two_events_at_ninety_percent_catch_both() -> None:
    y, p = [1, 1, 0], [0.2, 0.8, 0.1]
    legacy = metrics.threshold_sweep(y, p, recall_targets=(0.9,))[0]
    assert legacy["threshold"] == pytest.approx(0.26)  # interpolated: catches one of two
    [op] = metrics.operating_points(y, p, recall_targets=(0.9,))
    assert (op.threshold, op.hits, op.hit_rate, op.false_alarms) == (0.2, 2, 1.0, 0)
    assert (op.positives, op.negatives, op.specificity, op.far) == (2, 1, 1.0, 0.0)


def test_with_no_event_nothing_is_said_not_zero() -> None:
    [op] = metrics.operating_points([0, 0, 0], [0.1, 0.5, 0.9], recall_targets=(0.5,))
    assert op.threshold is None and op.hit_rate is None and op.far is None and op.tss is None
    assert (op.positives, op.negatives) == (0, 3)
    assert metrics.threshold_sweep([0, 0, 0], [0.1, 0.5, 0.9])[0]["threshold"] == 1.0


def test_with_no_negative_specificity_is_absent_not_zero() -> None:
    [op] = metrics.operating_points([1, 1], [0.4, 0.6], recall_targets=(1.0,))
    assert (op.hit_rate, op.far, op.specificity, op.tss) == (1.0, 0.0, None, None)
    legacy = metrics.threshold_sweep([1, 1], [0.4, 0.6], recall_targets=(1.0,))[0]
    assert legacy["specificity"] == 0.0  # the old reading


def test_recall_threshold_edges() -> None:
    assert metrics.recall_threshold([1, 0], [0.3, 0.9], 0.0) == math.inf
    assert metrics.recall_threshold([1, 1, 1], [0.3, 0.3, 0.9], 0.5) == 0.3
    with pytest.raises(ValueError, match="recall"):
        metrics.recall_threshold([1], [0.3], 1.5)


@pytest.mark.parametrize("seed", range(20))
def test_the_operating_point_always_reaches_its_target(seed: int) -> None:
    rng = np.random.default_rng(seed)
    y = (rng.random(200) < 0.1).astype(int)
    p = np.round(rng.random(200), 2)
    for op in metrics.operating_points(y, p, recall_targets=(0.3, 0.5, 0.7, 0.9)):
        if op.threshold is None:
            continue
        assert op.hit_rate is not None and op.hit_rate >= op.recall_target
        # the highest such threshold: the next distinct value above misses it
        above = p[(y == 1) & (p > op.threshold)]
        assert above.size / op.positives < op.recall_target


def test_recall_threshold_matches_limen_core_when_it_has_it() -> None:
    from limen_core import verification

    cutoff = getattr(verification, "recall_cutoff", None)
    if cutoff is None:
        pytest.skip("limen-core < 0.17")
    rnd = random.Random(3)
    for _ in range(50):
        y = [int(rnd.random() < 0.3) for _ in range(30)]
        p = [round(rnd.random(), 2) for _ in range(30)]
        for r in (0.0, 0.29, 0.5, 2 / 3, 0.9, 1.0):
            ours = metrics.recall_threshold(y, p, r)
            theirs = cutoff([bool(v) for v in y], p, r)
            assert ours == (None if theirs is None else theirs.threshold)


# --------------------------------------------------------------------------- Brier


def test_brier_is_valid_on_a_fold_with_no_event() -> None:
    assert metrics.brier([0, 0], [0.1, 0.3]) == pytest.approx(0.05)
    assert metrics.brier([], []) is None
    with pytest.raises(ValueError):
        metrics.brier([0], [1.5])


# --------------------------------------------------------------------------- conformal


def test_conformal_rank_is_exact_and_infinite_when_too_few() -> None:
    y = np.zeros(9, dtype=int)
    p = np.arange(1, 10) / 10  # scores 0.1 .. 0.9
    b80, b90 = metrics.conformal_bands(y, p, alphas=(0.2, 0.1))
    assert (b80.q, b80.n) == (0.8, 9)  # ceil(10 * 0.8) = 8th smallest
    assert b90.q == 0.9  # ceil(10 * 0.9) = 9th
    [b95] = metrics.conformal_bands(y, p, alphas=(0.05,))
    assert b95.q == math.inf  # ceil(10 * 0.95) = 10 > 9: no finite band
    assert metrics.conformal_quantiles(y, p, alphas=(0.05,))["q95"] == pytest.approx(0.9)
    assert metrics.conformal_bands([], [], alphas=(0.1,))[0].q == math.inf


def test_band_coverage_overall_and_by_group() -> None:
    cov = metrics.band_coverage(
        [0, 1, 0, 1], [0.1, 0.2, 0.5, 0.9], 0.3, groups=["a", "a", "b", "b"]
    )
    assert (cov["all"].n, cov["all"].covered) == (4, 2)
    assert cov["a"].share == 0.5 and cov["b"].share == 0.5
    assert metrics.band_coverage([], [], 0.1)["all"].share is None


@pytest.mark.parametrize("seed", range(5))
def test_split_conformal_covers_on_exchangeable_data(seed: int) -> None:
    rng = np.random.default_rng(seed)
    p = rng.random(4000)
    y = (rng.random(4000) < p).astype(int)
    [band] = metrics.conformal_bands(y[:2000], p[:2000], alphas=(0.1,))
    share = metrics.band_coverage(y[2000:], p[2000:], band.q)["all"].share
    assert share is not None and share >= 0.88


# --------------------------------------------------------------------------- calibration apart


def test_calibrate_apart_refuses_shared_or_empty_rows() -> None:
    p, y = np.array([0.1, 0.4, 0.6, 0.9]), np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="both"):
        train.calibrate_apart(p, y, fit=[1, 1, 1, 0], conformal=[0, 0, 1, 1])
    with pytest.raises(ValueError, match="at least one"):
        train.calibrate_apart(p, y, fit=[0, 0, 0, 0], conformal=[1, 1, 1, 1])


def test_calibrate_apart_fits_and_bands_on_their_own_rows() -> None:
    rng = np.random.default_rng(1)
    p = rng.random(600)
    y = (rng.random(600) < p**2).astype(int)
    fit = np.arange(600) < 300
    out = train.calibrate_apart(p, y, fit=fit, conformal=~fit, alphas=(0.1,))
    assert (out.fit_rows, out.conformal_rows) == (300, 300)
    assert out.bands[0].n == 300 and math.isfinite(out.bands[0].q)
    calibrated = out.calibrator.predict(p[fit])
    assert np.all((calibrated >= 0) & (calibrated <= 1))


# --------------------------------------------------------------------------- cross-validation


def test_cross_validation_reports_each_fold_and_keeps_the_legacy() -> None:
    m = _matrix(0)
    f = folds.spatial_block_folds(list(m.groups), 4, rng_seed=0)
    cv = train.cross_validate(m, f, PARAMS)
    assert len(cv.folds) == 4 and cv.unassigned == 0
    assert sum(r.rows for r in cv.folds) == len(m.y)
    assert cv.folds_evaluated == sum(r.positives > 0 for r in cv.folds)
    evaluated = [r.auc_pr for r in cv.folds if r.auc_pr is not None]
    assert cv.auc_pr_strict == pytest.approx(np.mean(evaluated))
    assert cv.auc_pr_mean == pytest.approx(np.mean(evaluated))


def _no_event_matrix() -> tuple[TrainingMatrix, list[list[str]]]:
    m = _matrix(1)
    y = m.y.copy()
    groups = list(m.groups)
    quiet = sorted(set(groups))[:3]
    for i, g in enumerate(groups):
        if g in quiet:
            y[i] = 0
    rest = [b for b in sorted(set(groups)) if b not in quiet]
    return TrainingMatrix(m.feature_names, m.X, y, m.groups), [quiet, rest[::2], rest[1::2]]


def test_a_fold_with_no_event_has_a_brier_and_no_auc() -> None:
    m, f = _no_event_matrix()
    cv = train.cross_validate(m, f, PARAMS)
    quiet = cv.folds[0]
    assert quiet.positives == 0 and quiet.auc_pr is None and quiet.brier is not None
    assert cv.folds_evaluated == 2
    with_events = [r.brier for r in cv.folds if r.positives > 0 and r.brier is not None]
    assert cv.brier_mean == pytest.approx(np.mean(with_events))  # legacy
    assert cv.brier_strict == pytest.approx(
        np.mean([r.brier for r in cv.folds if r.brier is not None])
    )


def test_no_evaluable_fold_is_none_strict_and_zero_legacy() -> None:
    cv = train.CrossValidation(
        auc_pr_mean=0.0,
        auc_pr_std=0.0,
        brier_mean=0.0,
        oof_prob=np.array([0.1, 0.2]),
        y=np.array([0, 0]),
        folds=(train.FoldResult(0, 1, 0, None, 0.01), train.FoldResult(1, 1, 0, None, 0.04)),
    )
    assert cv.folds_evaluated == 0
    assert cv.auc_pr_strict is None
    assert cv.brier_strict == pytest.approx(0.025)
    assert train.CrossValidation(0.0, 0.0, 0.0, None, None).brier_strict is None


def test_strict_refuses_rows_in_no_fold_and_leaves_unpredicted_nan() -> None:
    m = _matrix(3)
    blocks = sorted(set(m.groups))
    f = [blocks[:5], blocks[5:-1]]  # the last block is in no fold
    legacy = train.cross_validate(m, f, PARAMS)
    assert legacy.unassigned > 0
    with pytest.raises(ValueError, match="no fold"):
        train.cross_validate(m, f, PARAMS, strict=True)
    full = [blocks[::2], blocks[1::2]]
    strict = train.cross_validate(m, full, PARAMS, strict=True)
    assert np.isfinite(strict.oof_prob).all()
    np.testing.assert_allclose(strict.oof_prob, train.cross_validate(m, full, PARAMS).oof_prob)
