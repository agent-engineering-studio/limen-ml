"""Historical analogues and reusable explanations (limen-ml#16).

An *analogue* is a past row (a cell or a comune on a day) whose features look
like the ones of a query. :class:`AnalogueIndex` is a plain k-nearest-neighbour
search in NumPy over a matrix the application brings: no vector database, no
GPU, no model to train.

The rules against leakage, all enforced here and all tested:

- a row is a candidate only if it was **available strictly before**
  ``at - embargo``; ``available_at`` is when the application could know the
  row (an event's record time, not its date of occurrence);
- an episode with even one row at or after that cutoff is out **entirely**: it
  is the query's own episode or still open, and its earlier rows are the same
  storm seen before;
- the query's episode and the ones the caller names are out entirely;
- held-out rows are dropped when the index is built: never a candidate, never
  in the scaling.

The scaling (median and interquartile range) is fitted on the development rows
only, a NaN stays a NaN, and a feature that one side does not carry is not a
zero: it leaves the distance, and the share of the weight that was compared is
reported as ``coverage``. Every neighbour says which features it was compared
on and how far it was on each.

The explanations are **associations, not causes**. :func:`ablation_importance`
says how much a metric loses when one feature is hidden from a fitted scorer,
with an interval from a bootstrap over episodes; :func:`shap_summary` reads a
SHAP explainer. Neither says what triggered an event. :func:`at_equal_load` and
:func:`paired_gain` compare scorers when they fire the same share of rows, the
gate Limen uses: an analogue score is a challenger, never promoted here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal

import numpy as np
from limen_core import verification

#: Said with every explanation, because a reader will take it as a cause.
NONCAUSAL_NOTE = (
    "Association in this model and data, not a cause: hiding or attributing a "
    "feature says how much the score leans on it, not what triggered an event."
)


def _times(times: Sequence[datetime], what: str) -> Any:
    for t in times:
        if t.tzinfo is None or t.utcoffset() is None:
            raise ValueError(f"{what} must carry a time zone, got {t!r}")
    return np.array([t.timestamp() for t in times], dtype=float)


def _mask(values: Sequence[bool] | Any, n: int, what: str) -> Any:
    m = np.asarray(values, dtype=bool)
    if m.shape != (n,):
        raise ValueError(f"{what} must have one entry per row")
    return m


# --------------------------------------------------------------------------- scaling


@dataclass(frozen=True, slots=True)
class Scaler:
    """Median and interquartile range of each feature, fitted on development rows.

    A feature with no measured development value has a NaN centre: it is never
    compared. A constant feature has scale 1, so it compares as equal or not.
    """

    feature_names: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    n_fit: int

    @classmethod
    def fit(cls, x: Any, feature_names: Sequence[str], *, rows: Any) -> Scaler:
        """Fit on ``x[rows]`` only; NaN values are left out per feature."""
        x = np.asarray(x, dtype=float)
        names = tuple(feature_names)
        if x.ndim != 2 or x.shape[1] != len(names):
            raise ValueError("x must have one column per feature name")
        r = _mask(rows, x.shape[0], "rows")
        if not r.any():
            raise ValueError("the scaler needs at least one development row")
        center: list[float] = []
        scale: list[float] = []
        for j in range(len(names)):
            col = x[r, j]
            col = col[np.isfinite(col)]
            if col.size == 0:
                center.append(math.nan)
                scale.append(math.nan)
                continue
            q1, med, q3 = np.percentile(col, [25, 50, 75])
            iqr = float(q3 - q1)
            if iqr <= 0:
                iqr = float(np.std(col))
            center.append(float(med))
            scale.append(iqr if iqr > 0 else 1.0)
        return cls(names, tuple(center), tuple(scale), int(r.sum()))

    def transform(self, x: Any) -> Any:
        """``(x - centre) / scale``; NaN and infinite values become NaN."""
        x = np.asarray(x, dtype=float)
        if x.shape[-1] != len(self.feature_names):
            raise ValueError("x must have one column per feature name")
        with np.errstate(invalid="ignore"):
            z = (x - np.array(self.center)) / np.array(self.scale)
        out: Any = np.where(np.isfinite(z), z, np.nan)
        return out


# --------------------------------------------------------------------------- the index


@dataclass(frozen=True, slots=True)
class Neighbour:
    """One past row like the query, and on what it was compared.

    ``terms`` holds, for each feature both sides carry, the clipped scaled
    difference in ``[0, 1]`` (0 = equal); ``missing`` the features left out.
    """

    row: int
    key: str
    episode: str | None
    available_at: datetime
    label: int
    distance: float
    coverage: float
    terms: Mapping[str, float]
    missing: tuple[str, ...]


@dataclass(slots=True)
class Exclusions:
    """How many rows each rule took out, so a reader sees the rules at work."""

    not_before_cutoff: int = 0
    open_episode: int = 0
    excluded_episode: int = 0
    low_coverage: int = 0
    same_episode_duplicate: int = 0
    episodes: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Analogues:
    """The answer to one query: the neighbours, the cutoff and what was excluded."""

    cutoff: datetime
    neighbours: tuple[Neighbour, ...]
    exclusions: Exclusions

    @property
    def events(self) -> int:
        return sum(n.label for n in self.neighbours)

    def event_share(self) -> float | None:
        """The share of neighbours that are events; ``None`` with no neighbour."""
        return self.events / len(self.neighbours) if self.neighbours else None

    def share_interval(self, *, z: float = 1.645) -> tuple[float, float] | None:
        """Wilson interval of :meth:`event_share` (90 % by default); ``None`` with none.

        The neighbours are distinct episodes, but they were chosen for being
        alike: read the interval as a floor on the uncertainty, not a guarantee.
        """
        n = len(self.neighbours)
        if n == 0:
            return None
        p = self.events / n
        den = 1 + z * z / n
        mid = (p + z * z / (2 * n)) / den
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return max(0.0, mid - half), min(1.0, mid + half)


class AnalogueIndex:
    """A k-nearest-neighbour search over past rows, with strict availability.

    ``weights`` default to 1 per feature; ``clip`` is the scaled difference
    that counts as fully different. A candidate compared on less than
    ``min_coverage`` of the weight is left out. ``per_episode`` keeps only the
    nearest row of each episode, so the neighbours are distinct events.
    """

    def __init__(
        self,
        x: Any,
        *,
        feature_names: Sequence[str],
        available_at: Sequence[datetime],
        episodes: Sequence[str | None],
        labels: Any,
        held_out: Sequence[bool] | Any,
        scaler: Scaler,
        keys: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
        clip: float = 3.0,
        min_coverage: float = 0.5,
        per_episode: bool = True,
    ) -> None:
        x = np.asarray(x, dtype=float)
        names = tuple(feature_names)
        if x.ndim != 2 or x.shape[1] != len(names):
            raise ValueError("x must have one column per feature name")
        if scaler.feature_names != names:
            raise ValueError("the scaler was fitted on other features")
        n = x.shape[0]
        if len(available_at) != n or len(episodes) != n:
            raise ValueError("available_at and episodes must have one entry per row")
        y = np.asarray(labels)
        if y.shape != (n,) or not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1, one per row")
        if keys is not None and len(keys) != n:
            raise ValueError("keys must have one entry per row")
        if not (clip > 0 and math.isfinite(clip)):
            raise ValueError("clip must be positive and finite")
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError("min_coverage must be in [0, 1]")
        w = np.array([1.0 if weights is None else float(weights.get(f, 0.0)) for f in names])
        if weights is not None and set(weights) - set(names):
            raise ValueError(f"weights for unknown features: {sorted(set(weights) - set(names))}")
        if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError("weights must be finite, non-negative and not all zero")
        keep = ~_mask(held_out, n, "held_out")
        self.held_out_dropped = int(n - keep.sum())
        self.feature_names = names
        self.scaler = scaler
        self.clip = float(clip)
        self.min_coverage = float(min_coverage)
        self.per_episode = per_episode
        self._weights = w
        self._rows = np.flatnonzero(keep)
        self._z = scaler.transform(x[keep])
        self._t = _times(available_at, "available_at")[keep]
        self._when = [available_at[int(i)] for i in self._rows]
        ep = [episodes[int(i)] for i in self._rows]
        self._episode = ep
        codes = {e: i for i, e in enumerate(sorted({e for e in ep if e is not None}))}
        self._ep_code = np.array([-1 if e is None else codes[e] for e in ep], dtype=int)
        self._ep_names = sorted(codes, key=codes.__getitem__)
        self._ep_of = codes
        self._y = y[keep].astype(int)
        self._keys = [str(i) if keys is None else keys[int(i)] for i in self._rows]
        self._key_arr = np.array(self._keys, dtype=str)

    def __len__(self) -> int:
        return int(self._rows.size)

    def _eligible(self, cutoff: float, drop: set[str], ex: Exclusions) -> Any:
        before = self._t < cutoff
        ex.not_before_cutoff = int((~before).sum())
        open_codes = np.unique(self._ep_code[~before])
        open_codes = open_codes[open_codes >= 0]
        open_rows = before & np.isin(self._ep_code, open_codes)
        ex.open_episode = int(open_rows.sum())
        ok = before & ~open_rows
        drop_codes = [self._ep_of[e] for e in drop if e in self._ep_of]
        dropped = ok & np.isin(self._ep_code, drop_codes)
        ex.excluded_episode = int(dropped.sum())
        cut = {self._ep_names[c] for c in np.unique(self._ep_code[open_rows])}
        ex.episodes = sorted(cut | (drop & set(self._ep_of)))
        out: Any = ok & ~dropped
        return out

    def _pick(self, idx: Any, order: Any, k: int) -> tuple[list[int], int]:
        chosen: list[int] = []
        seen: set[int] = set()
        skipped = 0
        for o in order:
            code = int(self._ep_code[idx[o]])
            if self.per_episode and code >= 0:
                if code in seen:
                    skipped += 1
                    continue
                seen.add(code)
            chosen.append(int(o))
            if len(chosen) == k:
                break
        return chosen, skipped

    def query(
        self,
        x: Any,
        *,
        at: datetime,
        k: int = 10,
        episode: str | None = None,
        embargo: timedelta = timedelta(0),
        exclude_episodes: Sequence[str] = (),
    ) -> Analogues:
        """The ``k`` past rows nearest to ``x`` that were available before ``at - embargo``.

        Ties go to the more recent row, then to the key: the answer does not
        depend on the order of the rows.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        cutoff_dt = at - embargo
        cutoff = _times([cutoff_dt], "at")[0]
        ex = Exclusions()
        drop = set(exclude_episodes) | ({episode} if episode is not None else set())
        ok = self._eligible(cutoff, drop, ex)
        q = self.scaler.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]
        idx = np.flatnonzero(ok)
        z = self._z[idx]
        both = np.isfinite(z) & np.isfinite(q)
        diff = np.where(both, np.minimum(np.abs(z - q) / self.clip, 1.0), 0.0)
        covered = both @ self._weights
        total = self._weights.sum()
        coverage = covered / total
        with np.errstate(invalid="ignore", divide="ignore"):
            dist = np.where(covered > 0, (diff @ self._weights) / covered, np.inf)
        enough = (coverage >= self.min_coverage) & (covered > 0)
        ex.low_coverage = int((~enough).sum())
        idx, dist, coverage, diff, both = (
            idx[enough],
            dist[enough],
            coverage[enough],
            diff[enough],
            both[enough],
        )
        chosen: list[int] = []
        skipped = 0
        # A prefix of the full order (every row up to the m-th smallest distance,
        # ties included) is enough unless one-per-episode skips too many of it.
        m = min(dist.size, max(8 * k, 256))
        prefix = None
        if m < dist.size:
            limit = np.partition(dist, m - 1)[m - 1]
            prefix = np.flatnonzero(dist <= limit)
        for rows in (prefix, None):
            sub = np.arange(dist.size) if rows is None else rows
            order = sub[np.lexsort((self._key_arr[idx[sub]], -self._t[idx[sub]], dist[sub]))]
            chosen, skipped = self._pick(idx, order, k)
            if len(chosen) == k or rows is None or rows.size == dist.size:
                break
        ex.same_episode_duplicate = skipped
        neighbours = tuple(
            Neighbour(
                row=int(self._rows[idx[o]]),
                key=self._keys[idx[o]],
                episode=self._episode[idx[o]],
                available_at=self._when[idx[o]],
                label=int(self._y[idx[o]]),
                distance=float(dist[o]),
                coverage=float(coverage[o]),
                terms={
                    f: float(diff[o, j]) for j, f in enumerate(self.feature_names) if both[o, j]
                },
                missing=tuple(f for j, f in enumerate(self.feature_names) if not both[o, j]),
            )
            for o in chosen
        )
        return Analogues(cutoff_dt, neighbours, ex)


def knn_scores(
    index: AnalogueIndex,
    x: Any,
    *,
    at: Sequence[datetime],
    episodes: Sequence[str | None],
    k: int = 10,
    prior: float,
    prior_weight: float = 1.0,
    embargo: timedelta = timedelta(0),
) -> tuple[Any, Any]:
    """The analogue score of each query row and how many neighbours it was read on.

    The score is the neighbours' event share shrunk towards ``prior`` (a base
    rate read on development rows) with the weight of ``prior_weight``
    neighbours: a row with no neighbour gets the prior, and its count of 0 says
    so. Each row is queried at its own time and episode, under the same rules
    as :meth:`AnalogueIndex.query`.
    """
    x = np.asarray(x, dtype=float)
    if len(at) != x.shape[0] or len(episodes) != x.shape[0]:
        raise ValueError("at and episodes must have one entry per row")
    if not 0.0 <= prior <= 1.0 or prior_weight < 0:
        raise ValueError("prior must be in [0, 1] and prior_weight non-negative")
    scores = np.empty(x.shape[0], dtype=float)
    counts = np.empty(x.shape[0], dtype=int)
    for i in range(x.shape[0]):
        a = index.query(x[i], at=at[i], k=k, episode=episodes[i], embargo=embargo)
        n = len(a.neighbours)
        den = n + prior_weight
        scores[i] = prior if den == 0 else (a.events + prior_weight * prior) / den
        counts[i] = n
    return scores, counts


# --------------------------------------------------------------------------- explanations


@dataclass(frozen=True, slots=True)
class Attribution:
    """How much a metric leans on one feature, with an interval; never a cause.

    ``drop`` is the metric with the feature minus the metric without it;
    ``None`` where the metric cannot be read (no event, or one class only).
    ``low`` and ``high`` are a percentile interval from a bootstrap over the
    groups (episodes or blocks), ``None`` with fewer than two groups.
    """

    feature: str
    base: float | None
    ablated: float | None
    drop: float | None
    low: float | None
    high: float | None
    n_rows: int
    n_events: int
    causal: Literal[False] = False
    note: str = NONCAUSAL_NOTE


def _auc_pr_or_none(y: Any, p: Any) -> float | None:
    from limen_ml.metrics import auc_pr

    if y.size == 0 or y.min() == y.max():
        return None
    return auc_pr(y, p)


def ablation_importance(
    predict: Callable[[Any], Any],
    x: Any,
    y: Any,
    feature_names: Sequence[str],
    *,
    fill: Mapping[str, float] | None = None,
    groups: Sequence[str] | None = None,
    n_boot: int = 200,
    seed: int = 0,
    metric: Callable[[Any, Any], float | None] = _auc_pr_or_none,
) -> list[Attribution]:
    """The loss of ``metric`` when each feature is hidden from a fitted scorer.

    Hidden means NaN (the scorer's own "not measured"), or the value in
    ``fill`` (a development median, say). Read it on rows the scorer never
    learned from. The default metric is the AUC-PR, ``None`` with one class.
    """
    x = np.asarray(x, dtype=float)
    labels = np.asarray(y, dtype=int)
    names = tuple(feature_names)
    if x.ndim != 2 or x.shape[1] != len(names) or labels.shape != (x.shape[0],):
        raise ValueError("x, y and feature_names must agree")
    g = None if groups is None else np.asarray(groups, dtype=object)
    if g is not None and g.shape != labels.shape:
        raise ValueError("groups must have one entry per row")
    base_p = np.asarray(predict(x), dtype=float)
    base = metric(labels, base_p)
    rng = np.random.default_rng(seed)
    uniq = None if g is None else np.unique(g)
    boot: list[Any] = []
    if uniq is not None and uniq.size >= 2 and n_boot > 0:
        members = {u: np.flatnonzero(g == u) for u in uniq}
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=uniq.size, replace=True)
            boot.append(np.concatenate([members[u] for u in pick]))
    out: list[Attribution] = []
    for j, name in enumerate(names):
        hidden = x.copy()
        hidden[:, j] = math.nan if fill is None or name not in fill else fill[name]
        p = np.asarray(predict(hidden), dtype=float)
        ablated = metric(labels, p)
        drop = None if base is None or ablated is None else base - ablated
        low = high = None
        if drop is not None and boot:
            drops = []
            for rows in boot:
                b, a = metric(labels[rows], base_p[rows]), metric(labels[rows], p[rows])
                if b is not None and a is not None:
                    drops.append(b - a)
            if drops:
                low, high = (float(v) for v in np.percentile(drops, [5, 95]))
        out.append(
            Attribution(
                name,
                base,
                ablated,
                drop,
                low,
                high,
                int(labels.size),
                int(labels.sum()),
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class ShapAttribution:
    """Mean absolute and mean signed SHAP value of a feature; never a cause."""

    feature: str
    mean_abs: float
    mean_signed: float
    n_rows: int
    causal: Literal[False] = False
    note: str = NONCAUSAL_NOTE


def shap_summary(explainer: Any, x: Any, feature_names: Sequence[str]) -> list[ShapAttribution]:
    """Per-feature SHAP magnitudes of the positive class, largest first.

    ``explainer`` is a SHAP explainer (``train.shap_explainer``). A binary
    classifier may give one array per class, or a third axis: the positive
    class is taken.
    """
    x = np.asarray(x, dtype=float)
    names = tuple(feature_names)
    values = explainer.shap_values(x)
    if isinstance(values, list):
        values = values[-1]
    v = np.asarray(values, dtype=float)
    if v.ndim == 3:
        v = v[:, :, -1]
    if v.shape != x.shape or v.shape[1] != len(names):
        raise ValueError(f"SHAP values of shape {v.shape} do not match x {x.shape}")
    out = [
        ShapAttribution(
            name, float(np.mean(np.abs(v[:, j]))), float(np.mean(v[:, j])), int(x.shape[0])
        )
        for j, name in enumerate(names)
    ]
    return sorted(out, key=lambda a: (-a.mean_abs, a.feature))


# --------------------------------------------------------------------------- equal load


@dataclass(frozen=True, slots=True)
class LoadPoint:
    """A scorer firing at most a share of rows: what it caught and at what cost.

    ``recall`` is ``None`` with no event, ``far`` (false alarms over alarms)
    ``None`` when nothing fired.
    """

    cutoff: float
    rows: int
    fired: int
    positives: int
    hits: int
    false_alarms: int

    @property
    def share(self) -> float | None:
        return self.fired / self.rows if self.rows else None

    @property
    def recall(self) -> float | None:
        return self.hits / self.positives if self.positives else None

    @property
    def far(self) -> float | None:
        return self.false_alarms / self.fired if self.fired else None


def _point(y: Any, s: Any, cutoff: float) -> LoadPoint:
    fired = s >= cutoff
    hits = int((fired & (y == 1)).sum())
    return LoadPoint(
        cutoff, int(y.size), int(fired.sum()), int(y.sum()), hits, int(fired.sum()) - hits
    )


def at_equal_load(
    y: Any,
    scores: Mapping[str, Any],
    share: float,
    *,
    subgroups: Sequence[str] | None = None,
) -> dict[str, dict[str, LoadPoint]]:
    """Every scorer at the cutoff that fires at most ``share`` of all rows.

    The cutoff is ``limen_core.verification.cutoff_at_most`` on all rows (a
    tie never lets a scorer fire more); each subgroup is read at that same
    cutoff, under ``"all"`` and its own name. A score of zero never fires.
    """
    labels = np.asarray(y, dtype=int)
    if not 0.0 < share <= 1.0:
        raise ValueError("share must be in (0, 1]")
    g = None if subgroups is None else np.asarray(subgroups, dtype=object)
    if g is not None and g.shape != labels.shape:
        raise ValueError("subgroups must have one entry per row")
    out: dict[str, dict[str, LoadPoint]] = {}
    for name, raw in scores.items():
        s = np.asarray(raw, dtype=float)
        if s.shape != labels.shape or not np.isfinite(s).all():
            raise ValueError(f"{name}: one finite score per row")
        cutoff = verification.cutoff_at_most([s], share)
        points = {"all": _point(labels, s, cutoff)}
        if g is not None:
            for sub in sorted(set(g.tolist())):
                m = g == sub
                points[str(sub)] = _point(labels[m], s[m], cutoff)
        out[name] = points
    return out


@dataclass(frozen=True, slots=True)
class Gain:
    """Recall of the challenger minus the reference's, at the same load.

    ``low`` and ``high`` come from a bootstrap over the clusters of the events
    (episodes): one storm is one draw. ``None`` where nothing can be read.
    """

    reference: LoadPoint
    challenger: LoadPoint
    delta: float | None
    low: float | None
    high: float | None
    clusters: int


def paired_gain(
    y: Any,
    reference: Any,
    challenger: Any,
    share: float,
    *,
    clusters: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
) -> Gain:
    """The challenger's recall gain at equal load, with an episode bootstrap."""
    labels = np.asarray(y, dtype=int)
    points = at_equal_load(labels, {"r": reference, "c": challenger}, share)
    r, c = points["r"]["all"], points["c"]["all"]
    if r.recall is None or c.recall is None:
        return Gain(r, c, None, None, None, 0)
    cl = np.asarray(clusters, dtype=object)
    if cl.shape != labels.shape:
        raise ValueError("clusters must have one entry per row")
    pos = labels == 1
    hit_r = (np.asarray(reference, dtype=float) >= r.cutoff)[pos].astype(float)
    hit_c = (np.asarray(challenger, dtype=float) >= c.cutoff)[pos].astype(float)
    ev = cl[pos]
    uniq = np.unique(ev)
    low = high = None
    if uniq.size >= 2 and n_boot > 0:
        members = {u: np.flatnonzero(ev == u) for u in uniq}
        rng = np.random.default_rng(seed)
        deltas = []
        for _ in range(n_boot):
            rows = np.concatenate([members[u] for u in rng.choice(uniq, uniq.size)])
            deltas.append(hit_c[rows].mean() - hit_r[rows].mean())
        low, high = (float(v) for v in np.percentile(deltas, [5, 95]))
    return Gain(r, c, c.recall - r.recall, low, high, int(uniq.size))


__all__ = [
    "NONCAUSAL_NOTE",
    "AnalogueIndex",
    "Analogues",
    "Attribution",
    "Exclusions",
    "Gain",
    "LoadPoint",
    "Neighbour",
    "Scaler",
    "ShapAttribution",
    "ablation_importance",
    "at_equal_load",
    "knn_scores",
    "paired_gain",
    "shap_summary",
]
