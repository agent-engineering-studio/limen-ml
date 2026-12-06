"""Explicit splits and nested validation (#13): no row learns from its test."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from limen_ml import folds, train
from limen_ml.matrix import TrainingMatrix

T0 = datetime(2024, 1, 1, tzinfo=UTC)
PARAMS = {"learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 2, "n_estimators": 150}


def _hours(*h: float) -> list[datetime]:
    return [T0 + timedelta(hours=x) for x in h]


# --------------------------------------------------------------------------- group splits


def test_every_row_is_tested_exactly_once_and_deterministically() -> None:
    groups = ["a", "b", "c", "a", "b", "c"]
    fs = folds.spatial_block_folds(groups, 3, rng_seed=1)
    splits = folds.group_splits(groups, fs)
    tested = np.sum([np.asarray(s.test, dtype=int) for s in splits], axis=0)
    assert tested.tolist() == [1] * 6
    again = folds.group_splits(groups, folds.spatial_block_folds(groups, 3, rng_seed=1))
    assert all((a.test == b.test).all() for a, b in zip(splits, again, strict=True))
    for s in splits:
        assert not (s.train & s.test).any()


def test_a_group_twice_or_in_no_fold_is_refused() -> None:
    with pytest.raises(ValueError, match="in fold 0 and in fold 1"):
        folds.group_splits(["a", "b"], [["a"], ["a", "b"]])
    with pytest.raises(ValueError, match="in no fold"):
        folds.group_splits(["a", "b", "c"], [["a"], ["b"]])


def test_an_episode_the_test_touches_leaves_the_train() -> None:
    groups = ["a", "a", "b", "b"]
    episodes = ["storm", None, "storm", "other"]
    s_a, s_b = folds.group_splits(groups, [["a"], ["b"]], episodes=episodes)
    # testing a: the storm's row in b goes; "other" stays
    assert s_a.train.tolist() == [False, False, False, True]
    assert s_a.episode_dropped == 1
    assert s_b.train.tolist() == [False, True, False, False]
    assert s_b.episode_dropped == 1


def test_the_embargo_is_strict_and_counted() -> None:
    groups = ["a", "b", "b", "b"]
    times = _hours(0, 5, 6, 30)
    [s_a, _] = folds.group_splits(groups, [["a"], ["b"]], times=times, embargo=timedelta(hours=6))
    # 5 h from the test is inside the embargo; exactly 6 h is not
    assert s_a.train.tolist() == [False, False, True, True]
    assert s_a.embargoed == 1


def test_times_need_a_zone_and_an_embargo() -> None:
    with pytest.raises(ValueError, match="time zone"):
        folds.group_splits(
            ["a", "b"], [["a"], ["b"]], times=[datetime(2024, 1, 1)] * 2, embargo=timedelta(1)
        )
    with pytest.raises(ValueError, match="together"):
        folds.group_splits(["a", "b"], [["a"], ["b"]], times=_hours(0, 1))


# --------------------------------------------------------------------------- chronological


def test_forward_chaining_never_trains_on_the_future() -> None:
    times = _hours(*[h for h in range(40) for _ in range(3)])  # three rows per instant
    splits = folds.chronological_splits(times, 3, embargo=timedelta(hours=2))
    ts = np.array([t.timestamp() for t in times])
    for s in splits:
        start = ts[s.test].min()
        assert s.train.any()
        assert ts[s.train].max() <= start - 2 * 3600
        # rows of one instant are all in the test or none
        for t in np.unique(ts[s.test]):
            assert s.test[ts == t].all()
    tested = np.sum([np.asarray(s.test, dtype=int) for s in splits], axis=0)
    assert tested.max() == 1
    assert not tested[ts == ts.min()].any()  # the first slice has no past
    assert splits[0].embargoed == 3  # the instant 1 h before the start; 2 h before stays


def test_forward_chaining_needs_enough_instants() -> None:
    with pytest.raises(ValueError, match="distinct instants"):
        folds.chronological_splits(_hours(0, 0, 1), 2)


# --------------------------------------------------------------------------- checks


def _split(train: list[int], test: list[int]) -> folds.Split:
    return folds.Split(np.array(train, dtype=bool), np.array(test, dtype=bool))


@pytest.mark.parametrize(
    ("splits", "match"),
    [
        ([_split([1, 1, 1, 0], [0, 0, 1, 1])], "in train and test"),
        ([_split([1, 1, 0, 0], [0, 0, 1, 1])], "not both"),
        ([_split([1, 0, 1, 0], [0, 1, 0, 1]), _split([1, 0, 1, 0], [0, 1, 0, 1])], "more than"),
        ([_split([1, 0, 1, 0], [0, 1, 0, 1])], "never tested"),
    ],
)
def test_check_splits_refuses(splits: list[folds.Split], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        folds.check_splits(splits, np.array([0, 0, 1, 1]))


# --------------------------------------------------------------------------- validation


def _episodes_world(seed: int = 0) -> tuple[TrainingMatrix, list[str], list[str]]:
    """Episodes of four rows in two neighbouring blocks; a feature names the episode.

    A model that sees three rows of an episode learns its signature and gets
    the fourth: spatial folds alone measure memory. Leaving the episode out
    of the train measures what the features really say (here: nothing).
    """
    rng = np.random.default_rng(seed)
    n_episodes = 80
    rows_x, ys, groups, episodes = [], [], [], []
    for e in range(n_episodes):
        label = int(rng.random() < 0.3)
        signature = rng.random()
        for b in range(4):
            rows_x.append([signature, rng.normal()])
            ys.append(label)
            groups.append(f"b{(e + b // 2) % 16}")
            episodes.append(f"e{e}")
    m = TrainingMatrix(("sig", "noise"), np.array(rows_x), np.array(ys), tuple(groups))
    return m, groups, episodes


def test_episode_leakage_inflates_spatial_cv() -> None:
    """Measured on 8 seeds: spatial-only CV beats episode-aware CV by 0.08 to 0.30 AUC-PR."""
    gaps = []
    for seed in range(8):
        m, groups, episodes = _episodes_world(seed)
        fs = folds.spatial_block_folds(groups, 4, rng_seed=0)
        leaky = train.validate_splits(m, folds.group_splits(groups, fs), PARAMS)
        honest = train.validate_splits(m, folds.group_splits(groups, fs, episodes=episodes), PARAMS)
        assert leaky.auc_pr_strict is not None and honest.auc_pr_strict is not None
        assert np.isfinite(leaky.oof_prob).all()
        gaps.append(leaky.auc_pr_strict - honest.auc_pr_strict)
    assert min(gaps) > 0.0
    assert float(np.mean(gaps)) > 0.1


def test_validate_splits_leaves_untested_rows_nan() -> None:
    m, _, _ = _episodes_world(1)
    times = [T0 + timedelta(hours=i // 4) for i in range(len(m.y))]
    splits = folds.chronological_splits(times, 2)
    out = train.validate_splits(m, splits, PARAMS, complete=False)
    assert np.isnan(out.oof_prob[~out.tested]).all() and (~out.tested).any()
    assert len(out.folds) == 2 and len(out.params) == 2
    with pytest.raises(ValueError, match="never tested"):
        train.validate_splits(m, splits, PARAMS)


def test_nested_tunes_only_inside_the_outer_train() -> None:
    m, groups, episodes = _episodes_world(2)
    outer = folds.group_splits(
        groups, folds.spatial_block_folds(groups, 3, rng_seed=0), episodes=episodes
    )
    seen: list[Any] = []

    def inner(rows: Any) -> list[folds.Split]:
        seen.append(rows)
        sub = [groups[i] for i in rows]
        return folds.group_splits(
            sub, folds.spatial_block_folds(sub, 3, rng_seed=1), episodes=[episodes[i] for i in rows]
        )

    out = train.nested_validate(m, outer, inner, trials=2)
    assert len(seen) == 3 and len(out.params) == 3
    for rows, split in zip(seen, outer, strict=True):
        assert not np.asarray(split.test)[rows].any()
    assert out.tested.all()
    assert out.auc_pr_strict is not None
