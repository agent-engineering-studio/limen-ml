"""Spatial blocks for cross-validation: no fold learns from its neighbours.

Two cells a kilometre apart share their rain, their rock and often their
landslides. A random split would put one in training and the other in
validation and measure memory, not skill. Cells are grouped into coarse
blocks (:class:`SpatialBlockGrid`) and whole blocks go to one fold.

:func:`spatial_block_folds` and :func:`fold_index` are the legacy pair. The
explicit splits (#13) are :class:`Split`: the train and test rows of one
fold, built by :func:`group_splits` from any caller-supplied groups (blocks,
basins, episodes), with the rows of an episode the test touches and those
within an embargo of its times taken out of the train, or by
:func:`chronological_splits` (forward chaining: the test is always the future
of its train). :func:`check_splits` refuses overlaps, unassigned or twice
assigned rows, and a train without both classes.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class SpatialBlockGrid:
    """A coarse grid of square blocks of ``edge_deg`` degrees."""

    edge_deg: float

    def block_for(self, lon: float, lat: float) -> str:
        """The block id ``"{lon_index}|{lat_index}"`` of a point."""
        return f"{int(lon // self.edge_deg)}|{int(lat // self.edge_deg)}"


def spatial_block_folds(blocks: Sequence[str], k: int, *, rng_seed: int = 42) -> list[list[str]]:
    """``blocks`` into ``k`` disjoint folds, round-robin after a seeded shuffle."""
    if k < 2:
        raise ValueError("k must be >= 2")
    if not blocks:
        return [[] for _ in range(k)]
    ordered = sorted(set(blocks))
    random.Random(rng_seed).shuffle(ordered)
    folds: list[list[str]] = [[] for _ in range(k)]
    for i, block in enumerate(ordered):
        folds[i % k].append(block)
    return folds


def fold_index(groups: Sequence[str], folds: Sequence[Sequence[str]]) -> Any:
    """The fold of each row, from its block; a block in no fold goes to fold 0."""
    block_to_fold = {b: i for i, fold in enumerate(folds) for b in fold}
    return np.array([block_to_fold.get(g, 0) for g in groups])


def class_weight(y: Any) -> dict[int, float]:
    """Inverse-frequency weights of the two classes, for the heavy 0/1 imbalance."""
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    total = counts.sum()
    return {
        0: float(total / (2.0 * max(counts[0], 1))),
        1: float(total / (2.0 * max(counts[1], 1))),
    }


# --------------------------------------------------------------------------- explicit splits (#13)


@dataclass(frozen=True, slots=True)
class Split:
    """One fold: boolean masks of its train and test rows, and what was taken out.

    ``embargoed`` and ``episode_dropped`` count the rows removed from the
    train because they sit within the embargo of a test time, or share an
    episode with a test row.
    """

    train: Any
    test: Any
    embargoed: int = 0
    episode_dropped: int = 0


def _times(times: Sequence[datetime]) -> Any:
    for t in times:
        if t.tzinfo is None or t.utcoffset() is None:
            raise ValueError(f"times must carry a time zone, got {t!r}")
    return np.array([t.timestamp() for t in times], dtype=float)


def _near(times: Any, test: Any, embargo: timedelta) -> Any:
    """Rows within ``embargo`` of some test time (strictly closer)."""
    ref = np.sort(times[test])
    if ref.size == 0:
        return np.zeros(times.size, dtype=bool)
    pos = np.searchsorted(ref, times)
    before = np.abs(times - ref[np.clip(pos - 1, 0, ref.size - 1)])
    after = np.abs(ref[np.clip(pos, 0, ref.size - 1)] - times)
    out: Any = np.minimum(before, after) < embargo.total_seconds()
    return out


def group_splits(
    groups: Sequence[str],
    folds: Sequence[Sequence[str]],
    *,
    episodes: Sequence[str | None] | None = None,
    times: Sequence[datetime] | None = None,
    embargo: timedelta | None = None,
) -> list[Split]:
    """One split per fold of caller-supplied groups; every row tested exactly once.

    A group must be in exactly one fold, and every row's group in some fold:
    no row goes to fold 0 by default, as :func:`fold_index` does. With
    ``episodes`` (``None`` = a row of no episode) a train row of an episode
    the test touches is dropped: one storm in two blocks is one event, not
    two independent ones. With ``times`` and ``embargo`` a train row closer
    than ``embargo`` to a test time is dropped.
    """
    owner: dict[str, int] = {}
    for i, fold in enumerate(folds):
        for g in fold:
            if g in owner:
                raise ValueError(f"group {g!r} is in fold {owner[g]} and in fold {i}")
            owner[g] = i
    missing = sorted({g for g in groups if g not in owner})
    if missing:
        raise ValueError(f"{len(missing)} groups are in no fold: {missing[:5]}")
    n = len(groups)
    if episodes is not None and len(episodes) != n:
        raise ValueError("episodes must have one entry per row")
    if (times is None) != (embargo is None):
        raise ValueError("times and embargo go together")
    ts = None
    if times is not None:
        if len(times) != n:
            raise ValueError("times must have one entry per row")
        ts = _times(times)
    idx = np.array([owner[g] for g in groups], dtype=int)
    ep = None if episodes is None else np.array([e or "" for e in episodes], dtype=object)
    out: list[Split] = []
    for k in range(len(folds)):
        test = idx == k
        train = ~test
        dropped = 0
        if ep is not None:
            touched = {e for e in ep[test] if e}
            same = train & np.isin(ep, list(touched)) if touched else np.zeros(n, dtype=bool)
            dropped = int(same.sum())
            train = train & ~same
        embargoed = 0
        if ts is not None and embargo is not None:
            near = train & _near(ts, test, embargo)
            embargoed = int(near.sum())
            train = train & ~near
        out.append(Split(train, test, embargoed, dropped))
    return out


def chronological_splits(
    times: Sequence[datetime], n_splits: int, *, embargo: timedelta = timedelta(0)
) -> list[Split]:
    """Forward chaining: ``n_splits`` successive test periods, each trained on its past.

    The rows are cut by time into ``n_splits + 1`` slices of distinct instants
    (rows at the same instant are never split). Split ``i`` tests slice
    ``i + 1`` and trains on the rows earlier than its first instant by at
    least ``embargo``. The first slice is never tested: it has no past.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    ts = _times(times)
    instants = np.unique(ts)
    if instants.size < n_splits + 1:
        raise ValueError(f"{instants.size} distinct instants cannot make {n_splits + 1} slices")
    edges = [instants[round(i * instants.size / (n_splits + 1))] for i in range(n_splits + 1)]
    edges.append(np.inf)
    out: list[Split] = []
    for i in range(1, n_splits + 1):
        start, end = edges[i], edges[i + 1]
        test = (ts >= start) & (ts < end)
        before = ts < start
        train = ts <= start - embargo.total_seconds()
        train &= before
        out.append(Split(train, test, int((before & ~train).sum()), 0))
    return out


def check_splits(splits: Sequence[Split], y: Any, *, complete: bool = True) -> None:
    """``ValueError`` unless the splits can be measured honestly.

    Train and test of a split never share a row; each train holds both
    classes; no row is tested twice; with ``complete`` every row is tested
    once (cross-validation; forward chaining is not complete).
    """
    labels = np.asarray(y)
    tested = np.zeros(labels.size, dtype=int)
    for k, s in enumerate(splits):
        train, test = np.asarray(s.train, dtype=bool), np.asarray(s.test, dtype=bool)
        if train.shape != labels.shape or test.shape != labels.shape:
            raise ValueError(f"split {k}: masks must have one entry per row")
        if (train & test).any():
            raise ValueError(f"split {k}: {int((train & test).sum())} rows in train and test")
        classes = set(np.unique(labels[train]).tolist())
        if classes != {0, 1}:
            raise ValueError(f"split {k}: the train holds classes {sorted(classes)}, not both")
        tested += test
    if (tested > 1).any():
        raise ValueError(f"{int((tested > 1).sum())} rows are tested more than once")
    if complete and (tested == 0).any():
        raise ValueError(f"{int((tested == 0).sum())} rows are never tested")


__all__ = [
    "SpatialBlockGrid",
    "Split",
    "check_splits",
    "chronological_splits",
    "class_weight",
    "fold_index",
    "group_splits",
    "spatial_block_folds",
]
