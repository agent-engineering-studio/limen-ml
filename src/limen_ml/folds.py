"""Spatial blocks for cross-validation: no fold learns from its neighbours.

Two cells a kilometre apart share their rain, their rock and often their
landslides. A random split would put one in training and the other in
validation and measure memory, not skill. Cells are grouped into coarse
blocks (:class:`SpatialBlockGrid`) and whole blocks go to one fold.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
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


__all__ = ["SpatialBlockGrid", "class_weight", "fold_index", "spatial_block_folds"]
