"""The metrics of a probabilistic model that need scikit-learn, and its error bands.

The plain ones (AUC, contingency, Brier, reliability) are in
``limen_core.verification``; these are the model's own:

- :func:`auc_pr`: the area under the precision-recall curve, the measure that
  stays honest when landslides are one row in a thousand;
- :func:`threshold_sweep`: what catching 50, 70 or 90 % of the events costs in
  false alarms;
- :func:`conformal_quantiles`: split-conformal error bands on calibrated
  probabilities.

Those three keep their answers, for parity with what Limen has published.
The strict ones (#14) say when there is nothing to say:

- :func:`check_binary` refuses labels other than 0/1 and probabilities that
  are not finite or outside ``[0, 1]``;
- :func:`operating_points`: the exact empirical threshold for each recall
  target (order statistics, ties caught), with ``None`` for an undefined
  rate instead of 0.0 and the denominators it was read on;
- :func:`brier`: valid on a fold with no event, ``None`` only when empty;
- :func:`conformal_bands` and :func:`band_coverage`: split-conformal with the
  exact rank (infinite when the calibration set is too small for the level)
  and the coverage measured on a separate test set, by subgroup.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from limen_core import verification


def auc_pr(y_true: Any, y_prob: Any) -> float:
    """Area under the precision-recall curve (average precision)."""
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, y_prob))


def _contingency(y_true: Any, y_prob: Any, threshold: float) -> verification.Contingency:
    return verification.Contingency.at(
        np.asarray(y_true, dtype=int).astype(bool).tolist(),
        np.asarray(y_prob, dtype=float).tolist(),
        threshold=threshold,
    )


def threshold_sweep(
    y_true: Any, y_prob: Any, *, recall_targets: Sequence[float] = (0.5, 0.7, 0.9)
) -> list[dict[str, float]]:
    """The operating point at each recall target: threshold, hit rate, FAR, TSS.

    For each target, the highest threshold whose recall meets it. With no
    event the threshold is 1.0 and nothing else is said. An empty denominator
    reads 0.0.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    out: list[dict[str, float]] = []
    for target in recall_targets:
        threshold = verification.threshold_for_recall(yt.astype(bool).tolist(), yp.tolist(), target)
        if threshold is None:
            out.append({"recall_target": float(target), "threshold": 1.0})
            continue
        c = _contingency(yt, yp, threshold)
        sens = float(c.hit_rate or 0.0)
        spec = float(c.specificity or 0.0)
        out.append(
            {
                "recall_target": float(target),
                "threshold": float(threshold),
                "hit_rate": sens,
                "far": float(c.false_alarm_ratio or 0.0),
                "tss": sens + spec - 1.0,
                "sensitivity": sens,
                "specificity": spec,
            }
        )
    return out


def conformal_quantiles(
    y_true: Any, y_prob: Any, *, alphas: Sequence[float] = (0.2, 0.1, 0.05)
) -> dict[str, float]:
    """Split-conformal error quantiles: ``[p - q, p + q]`` covers the outcome 1 - alpha.

    Nonconformity is ``|y - p|`` on calibrated out-of-fold predictions, with the
    finite-sample corrected rank. Keys are ``q80``, ``q90``, ``q95``.
    """
    scores = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_prob, dtype=float))
    n = scores.size
    out: dict[str, float] = {}
    for alpha in alphas:
        rank = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        out[f"q{int((1 - alpha) * 100)}"] = float(np.quantile(scores, rank))
    return out


# --------------------------------------------------------------------------- strict (#14)


def check_binary(y_true: Any, y_prob: Any) -> tuple[Any, Any]:
    """Labels as 0/1 integers and probabilities as floats, or ``ValueError``.

    A label other than 0 or 1, a probability that is NaN, infinite or outside
    ``[0, 1]``, or two lengths that differ are refused: they were scored
    silently before.
    """
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError(f"labels {y.shape} and probabilities {p.shape} must be 1-D, same length")
    if y.size and not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if not np.isfinite(p).all() or ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("every probability must be finite and in [0, 1]")
    return y.astype(int), p


def _ratio(value: float, what: str) -> Fraction:
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"{what} must be in [0, 1], got {value}")
    return Fraction(value).limit_denominator(1_000_000)


def recall_threshold(y_true: Any, y_prob: Any, recall: float) -> float | None:
    """The highest threshold whose recall is at least ``recall``; ``None`` with no event.

    With the events' probabilities sorted from the highest, the ``m``-th,
    ``m = ceil(recall * P)``; every event tied with it is caught too. A
    recall of 0 is ``inf``: nothing needs to be warned. The same rule as
    ``limen_core.verification.recall_cutoff`` (limen-core >= 0.17).
    """
    y, p = check_binary(y_true, y_prob)
    events = np.sort(p[y == 1])[::-1]
    if events.size == 0:
        return None
    needed = math.ceil(_ratio(recall, "recall") * events.size)
    return math.inf if needed == 0 else float(events[needed - 1])


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    """One recall target: its threshold, the rates there, and what they were read on.

    A rate whose denominator is empty is ``None``, never 0.0.
    """

    recall_target: float
    threshold: float | None
    positives: int
    negatives: int
    hits: int | None = None
    false_alarms: int | None = None
    hit_rate: float | None = None
    far: float | None = None
    specificity: float | None = None
    tss: float | None = None


def operating_points(
    y_true: Any, y_prob: Any, *, recall_targets: Sequence[float] = (0.5, 0.7, 0.9)
) -> list[OperatingPoint]:
    """The exact operating point at each recall target (warned where ``p >= threshold``)."""
    y, p = check_binary(y_true, y_prob)
    positives, negatives = int(y.sum()), int(y.size - y.sum())
    out: list[OperatingPoint] = []
    for target in recall_targets:
        threshold = recall_threshold(y, p, target)
        if threshold is None:
            out.append(OperatingPoint(float(target), None, positives, negatives))
            continue
        warned = p >= threshold
        hits = int((warned & (y == 1)).sum())
        false_alarms = int((warned & (y == 0)).sum())
        hit_rate = hits / positives
        warnings = hits + false_alarms
        specificity = (negatives - false_alarms) / negatives if negatives else None
        out.append(
            OperatingPoint(
                recall_target=float(target),
                threshold=threshold,
                positives=positives,
                negatives=negatives,
                hits=hits,
                false_alarms=false_alarms,
                hit_rate=hit_rate,
                far=false_alarms / warnings if warnings else None,
                specificity=specificity,
                tss=None if specificity is None else hit_rate + specificity - 1.0,
            )
        )
    return out


def brier(y_true: Any, y_prob: Any) -> float | None:
    """Mean squared error of the probabilities; ``None`` only with no row.

    A fold with no event has a Brier score: it says how close to zero the
    model kept its probabilities there.
    """
    y, p = check_binary(y_true, y_prob)
    return float(np.mean((p - y) ** 2)) if y.size else None


@dataclass(frozen=True, slots=True)
class ConformalBand:
    """``[p - q, p + q]`` covers the outcome with probability at least ``1 - alpha``.

    The guarantee is marginal and needs the calibration and test rows to be
    exchangeable: it says nothing for a subgroup, nor across a change of
    period or region (:func:`band_coverage` measures it). ``q`` is infinite
    when ``n`` is too small for the level: ``ceil((n + 1)(1 - alpha)) > n``.
    """

    alpha: float
    q: float
    n: int

    @property
    def level(self) -> float:
        return 1.0 - self.alpha


def conformal_bands(
    y_cal: Any, p_cal: Any, *, alphas: Sequence[float] = (0.2, 0.1, 0.05)
) -> list[ConformalBand]:
    """Split-conformal on a calibration set the model and its calibrator never saw.

    The ``k``-th smallest ``|y - p|``, ``k = ceil((n + 1)(1 - alpha))``: the
    exact finite-sample rank. The legacy :func:`conformal_quantiles`
    interpolates and clamps the rank to ``n``, which can cover less than
    promised.
    """
    y, p = check_binary(y_cal, p_cal)
    scores = np.sort(np.abs(y - p))
    n = int(scores.size)
    out: list[ConformalBand] = []
    for alpha in alphas:
        a = _ratio(alpha, "alpha")
        k = math.ceil((n + 1) * (1 - a))
        q = math.inf if k > n or n == 0 else float(scores[k - 1])
        out.append(ConformalBand(float(alpha), q, n))
    return out


@dataclass(frozen=True, slots=True)
class Coverage:
    """How many outcomes of a group fell inside the band."""

    n: int
    covered: int

    @property
    def share(self) -> float | None:
        return self.covered / self.n if self.n else None


def band_coverage(
    y_test: Any, p_test: Any, q: float, *, groups: Sequence[str] | None = None
) -> Mapping[str, Coverage]:
    """The coverage of ``[p - q, p + q]`` on test rows, overall (``"all"``) and per group."""
    y, p = check_binary(y_test, p_test)
    inside = np.abs(y - p) <= q
    out = {"all": Coverage(int(y.size), int(inside.sum()))}
    if groups is not None:
        g = np.asarray(groups)
        if g.shape != y.shape:
            raise ValueError("groups must have one entry per row")
        for name in sorted(set(g.tolist())):
            mask = g == name
            out[str(name)] = Coverage(int(mask.sum()), int(inside[mask].sum()))
    return out


__all__ = [
    "ConformalBand",
    "Coverage",
    "OperatingPoint",
    "auc_pr",
    "band_coverage",
    "brier",
    "check_binary",
    "conformal_bands",
    "conformal_quantiles",
    "operating_points",
    "recall_threshold",
    "threshold_sweep",
]
