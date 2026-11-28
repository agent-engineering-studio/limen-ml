"""The metrics of a probabilistic model that need scikit-learn, and its error bands.

The plain ones (AUC, contingency, Brier, reliability) are in
``limen_core.verification``; these are the model's own:

- :func:`auc_pr`: the area under the precision-recall curve, the measure that
  stays honest when landslides are one row in a thousand;
- :func:`threshold_sweep`: what catching 50, 70 or 90 % of the events costs in
  false alarms;
- :func:`conformal_quantiles`: split-conformal error bands on calibrated
  probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence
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


__all__ = ["auc_pr", "conformal_quantiles", "threshold_sweep"]
