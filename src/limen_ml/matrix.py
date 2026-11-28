"""Training samples into the matrix a model learns from.

A sample is a ``features`` dictionary of blocks (``{"static": {"slope_deg":
31.0}, "rain": {...}}``), a 0/1 ``label`` and the ``split_block`` it belongs
to for spatial cross-validation. :func:`to_matrix` flattens the blocks into
``"block.name"`` columns, in the order of the schema given: the order is what
a registered model reads back, so it never changes silently.

A feature a sample does not carry takes ``missing(name)``: NaN where "not
measured" must stay unknown (a cell with no satellite pixel is not a still
slope), 0 where absence is a true zero. The schema and that rule belong to the
application.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class Sample(Protocol):
    """What a training sample carries."""

    @property
    def features(self) -> Mapping[str, Any]: ...

    @property
    def label(self) -> int | bool: ...

    @property
    def split_block(self) -> str: ...


@dataclass(frozen=True, slots=True)
class TrainingMatrix:
    """X, y, the spatial block of each row, and the ordered feature schema."""

    feature_names: tuple[str, ...]
    X: Any  # np.ndarray, rows by features
    y: Any  # np.ndarray of 0/1
    groups: tuple[str, ...]


def flatten(features: Mapping[str, Any]) -> dict[str, float]:
    """``{"block.name": value}`` for the numbers of each block; everything else left out.

    A sample may also carry raw inputs that are provenance, not columns (a land
    cover code as text, a flag): a string or a bool never becomes a number here.
    """
    flat: dict[str, float] = {}
    for top, child in features.items():
        if not isinstance(child, Mapping):
            continue
        for k, v in child.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            flat[f"{top}.{k}"] = float(v)
    return flat


def zero(_name: str) -> float:
    """The default for a feature a sample does not carry."""
    return 0.0


def to_matrix(
    samples: Iterable[Sample],
    features: Sequence[str],
    *,
    missing: Callable[[str], float] = zero,
) -> TrainingMatrix:
    """Stack ``samples`` into the matrix of the ordered schema ``features``."""
    names = tuple(features)
    rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[str] = []
    for s in samples:
        flat = flatten(s.features)
        rows.append([flat.get(name, missing(name)) for name in names])
        labels.append(int(s.label))
        groups.append(s.split_block)
    return TrainingMatrix(
        feature_names=names,
        X=np.array(rows, dtype=float).reshape(len(rows), len(names)),
        y=np.array(labels, dtype=int),
        groups=tuple(groups),
    )


def matrix_sha(matrix: TrainingMatrix) -> str:
    """The SHA-256 of a matrix: same data, same hash, on any machine.

    On the values **rounded to nine decimals**, not the raw bytes: BLAS sums in
    an order that depends on the number of threads, and a last-bit difference
    would change the hash without the data having changed. Names, labels and
    blocks are in it: the same numbers under other columns or another split are
    another dataset.
    """
    digest = hashlib.sha256()
    digest.update("|".join(matrix.feature_names).encode("utf-8"))
    digest.update(b"\x00")
    rounded = np.round(np.asarray(matrix.X, dtype=float), 9)
    digest.update(np.ascontiguousarray(rounded).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(matrix.y, dtype=np.int64)).tobytes())
    digest.update("|".join(matrix.groups).encode("utf-8"))
    return digest.hexdigest()


def prune_collinear(
    matrix: TrainingMatrix, *, threshold: float
) -> tuple[TrainingMatrix, list[tuple[str, str, float]]]:
    """Drop each feature whose |Pearson r| with an earlier one exceeds ``threshold``.

    The schema order is the priority: the first of a collinear pair stays.
    Boosted trees tolerate collinearity, but it splits the SHAP credit between
    twins. The correlation of two columns is computed on the rows where both
    are measured; a constant column correlates 0. Returns the matrix and the
    dropped pairs ``(kept, dropped, r)``.
    """
    x = np.asarray(matrix.X, dtype=float)
    names = list(matrix.feature_names)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.ma.corrcoef(np.ma.masked_invalid(x), rowvar=False).filled(np.nan)
    corr = np.nan_to_num(corr, nan=0.0)
    dropped: list[tuple[str, str, float]] = []
    keep: list[int] = []
    for j in range(len(names)):
        twin = next((i for i in keep if abs(corr[i, j]) > threshold), None)
        if twin is None:
            keep.append(j)
        else:
            dropped.append((names[twin], names[j], float(corr[twin, j])))
    if not dropped:
        return matrix, []
    pruned = TrainingMatrix(
        feature_names=tuple(names[j] for j in keep),
        X=x[:, keep],
        y=matrix.y,
        groups=matrix.groups,
    )
    return pruned, dropped


__all__ = [
    "Sample",
    "TrainingMatrix",
    "flatten",
    "matrix_sha",
    "prune_collinear",
    "to_matrix",
    "zero",
]
