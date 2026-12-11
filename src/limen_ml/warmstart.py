"""Warm starts from past campaigns, and whether there are enough of them (limen-ml#17).

A feasibility study, not a meta-model. A new campaign compares the same
candidates (the points of a knob's grid, say) that earlier campaigns already
compared; a *warm start* measures first the candidates that did well before,
instead of a seeded random order (the *cold start*). Nothing is learned: the
rules are a mean rank and a count of past wins.

The application injects every identity (search space, metric, ladder,
dataset, engine version) as plain strings, and the library only compares
them. A past campaign is *comparable* only when:

- it is a development campaign, not a validation or a production check;
- every identity named in ``match_on`` is known and equal to the target's: an
  unknown identity is never equal to anything, not even to another unknown;
- it finished strictly before the target starts, so a warm start never reads
  the future;
- it measured no subset of the target's holdout, so a holdout result does not
  come back as feedback through the history;
- it scored at least ``min_overlap`` of the target's candidates.

Below ``min_campaigns`` comparable campaigns the history is insufficient and
:func:`warm_order` refuses to build an order: a NO-GO, not a guess. With
enough of them, :func:`compare_cold_warm` measures cold and warm start at the
same budget and seeds; the caller holds the truth and reads the regret.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np

from limen_ml import fidelity as fi

Rule = Literal["mean_rank", "winners_first"]
Start = Literal["cold", "warm"]
Strategy = Literal["full", "halving"]


class InsufficientHistoryError(ValueError):
    """Too few comparable campaigns to build a warm start."""


@dataclass(frozen=True, slots=True)
class CampaignRecord:
    """A finished campaign, as the application stored it.

    ``scores`` come from **one** fidelity, so that they rank together:
    ``None`` is a candidate that failed or could not be measured there, never
    a zero.
    """

    id: str
    #: Identities injected by the application; ``None`` means unknown.
    identity: Mapping[str, str | None]
    finished_at: datetime
    #: Every subset the campaign measured, on any fidelity.
    subsets: frozenset[str]
    scores: Mapping[str, float | None]
    direction: fi.Direction = "maximize"
    development: bool = True


@dataclass(frozen=True, slots=True)
class Target:
    """The campaign about to start."""

    id: str
    identity: Mapping[str, str | None]
    starts_at: datetime
    candidates: tuple[str, ...]
    holdout: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("candidates must be non-empty and unique")


@dataclass(frozen=True, slots=True)
class Selection:
    """The comparable campaigns, and why every other one was left out."""

    target: Target
    comparable: tuple[CampaignRecord, ...]
    #: Campaign id -> reason.
    excluded: Mapping[str, str]
    min_campaigns: int
    match_on: tuple[str, ...]

    @property
    def sufficient(self) -> bool:
        return len(self.comparable) >= self.min_campaigns

    @property
    def reason(self) -> str:
        n, k = len(self.comparable), self.min_campaigns
        if self.sufficient:
            return f"{n} comparable campaigns (at least {k} required)"
        return f"insufficient history: {n} comparable campaigns, at least {k} required"


def _finite(v: float | None) -> bool:
    return v is not None and math.isfinite(v)


def _why_not(
    r: CampaignRecord, target: Target, match_on: Sequence[str], min_overlap: int
) -> str | None:
    if r.id == target.id:
        return "self: the target campaign itself"
    if not r.development:
        return "not a development campaign"
    for k in match_on:
        mine, theirs = target.identity.get(k), r.identity.get(k)
        if mine is None or theirs is None:
            return f"unknown identity: {k}"
        if mine != theirs:
            return f"different identity: {k}"
    if r.finished_at >= target.starts_at:
        return "finished after the target starts"
    exposed = sorted(r.subsets & target.holdout)
    if exposed:
        return f"measured holdout subsets {exposed}"
    scored = sum(1 for c in target.candidates if _finite(r.scores.get(c)))
    if scored < min_overlap:
        return f"scored {scored} of the target's candidates, at least {min_overlap} required"
    return None


def select(
    target: Target,
    history: Sequence[CampaignRecord],
    *,
    match_on: Sequence[str] | None = None,
    min_campaigns: int = 3,
    min_overlap: int = 2,
) -> Selection:
    """Keep the comparable campaigns; ``match_on`` defaults to every target identity."""
    if min_campaigns < 1 or min_overlap < 2:
        raise ValueError("min_campaigns >= 1 and min_overlap >= 2")
    keys = tuple(sorted(target.identity) if match_on is None else match_on)
    if not keys:
        raise ValueError("at least one identity to match on")
    if len({r.id for r in history}) != len(history):
        raise ValueError("campaign ids must be unique")
    kept: list[CampaignRecord] = []
    excluded: dict[str, str] = {}
    for r in history:
        why = _why_not(r, target, keys, min_overlap)
        if why is None:
            kept.append(r)
        else:
            excluded[r.id] = why
    kept.sort(key=lambda r: (r.finished_at, r.id))
    return Selection(target, tuple(kept), excluded, min_campaigns, keys)


def _norm_ranks(r: CampaignRecord, candidates: Sequence[str]) -> dict[str, float]:
    """Rank in [0, 1] among the scored candidates: 0 is the best, ties averaged."""
    sign = 1.0 if r.direction == "maximize" else -1.0
    scored: list[tuple[str, float]] = []
    for c in candidates:
        v = r.scores.get(c)
        if v is not None and math.isfinite(v):
            scored.append((c, sign * float(v)))
    keyed = sorted(scored, key=lambda cv: -cv[1])
    out: dict[str, float] = {}
    i = 0
    while i < len(keyed):
        j = i
        while j + 1 < len(keyed) and keyed[j + 1][1] == keyed[i][1]:
            j += 1
        rank = (i + j) / 2 / (len(keyed) - 1)
        for c, _ in keyed[i : j + 1]:
            out[c] = rank
        i = j + 1
    return out


def prior(selection: Selection) -> dict[str, float | None]:
    """Mean normalised rank of each target candidate; ``None`` where never scored."""
    cands = selection.target.candidates
    per: dict[str, list[float]] = {c: [] for c in cands}
    for r in selection.comparable:
        for c, v in _norm_ranks(r, cands).items():
            per[c].append(v)
    return {c: (statistics.fmean(v) if v else None) for c, v in per.items()}


def warm_order(selection: Selection, *, rule: Rule = "mean_rank") -> tuple[str, ...]:
    """The target's candidates, best-looking first.

    ``mean_rank`` sorts on :func:`prior`; ``winners_first`` puts first the
    candidates that won most past campaigns, then the mean rank. A candidate
    never scored sits at the middle rank (0.5): unknown is neither good nor
    bad. Ties keep the caller's order.
    """
    if not selection.sufficient:
        raise InsufficientHistoryError(selection.reason)
    p = prior(selection)
    wins = dict.fromkeys(selection.target.candidates, 0)
    if rule == "winners_first":
        for r in selection.comparable:
            for c, v in _norm_ranks(r, selection.target.candidates).items():
                wins[c] += v == 0.0
    elif rule != "mean_rank":
        raise ValueError(f"unknown rule {rule!r}")
    cands = selection.target.candidates
    return tuple(
        sorted(cands, key=lambda c: (-wins[c], 0.5 if p[c] is None else p[c], cands.index(c)))
    )


def cold_order(candidates: Sequence[str], seed: int) -> tuple[str, ...]:
    """The seeded order a cold start uses: the same permutation as halving's shuffle."""
    rng = np.random.default_rng(seed)
    return tuple(candidates[i] for i in rng.permutation(len(candidates)))


def record_from_halving(
    sh: fi.SuccessiveHalving,
    *,
    campaign_id: str,
    identity: Mapping[str, str | None],
    finished_at: datetime,
    fidelity: str | None = None,
    development: bool = True,
) -> CampaignRecord:
    """A record from a finished selection, scored on one rung (default: the cheapest)."""
    f = sh.ladder.rungs[0].name if fidelity is None else fidelity
    sh.ladder.index(f)
    measured = {m.candidate for m in sh.measurements if m.fidelity == f}
    ok = sh.scores(f)
    subsets: set[str] = set()
    for m in sh.measurements:
        subsets |= set(sh.ladder.rungs[sh.ladder.index(m.fidelity)].subsets)
    return CampaignRecord(
        campaign_id,
        dict(identity),
        finished_at,
        frozenset(subsets),
        {c: ok.get(c) for c in sorted(measured)},
        sh.direction,
        development,
    )


# --------------------------------------------------------------------------- comparison


@dataclass(frozen=True, slots=True)
class StartResult:
    start: Start
    strategy: Strategy
    seed: int
    budget: float
    spent: float
    selected: str | None
    #: The fidelity the winner was chosen on.
    selected_on: str | None
    evaluations: int
    failed: int
    order: tuple[str, ...] = field(repr=False)


def _one(
    start: Start,
    strategy: Strategy,
    order: tuple[str, ...],
    ladder: fi.Ladder,
    measure: fi.Measure,
    budget: float,
    seed: int,
    eta: int,
    direction: fi.Direction,
    aggregate: fi.Aggregate,
) -> StartResult:
    if strategy == "full":
        f = ladder.full
        k = min(len(order), math.floor(budget / f.cost + 1e-9))
        if k == 0:
            raise ValueError(f"budget {budget} cannot afford one full evaluation ({f.cost})")
        lad = fi.Ladder((f,), ladder.holdout)
        sh = fi.SuccessiveHalving(
            lad, order[:k], budget, seed, 2, direction, aggregate, shuffle=False
        )
    elif strategy == "halving":
        sh = fi.SuccessiveHalving(
            ladder, order, budget, seed, eta, direction, aggregate, shuffle=False
        )
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    failed = fi._drive(sh, measure, ladder)
    win = sh.selected()
    return StartResult(
        start,
        strategy,
        seed,
        budget,
        sh.spent,
        win[0] if win else None,
        win[1].name if win else None,
        len(sh.measurements),
        failed,
        order,
    )


def compare_cold_warm(
    ladder: fi.Ladder,
    selection: Selection,
    measure: fi.Measure,
    *,
    budget: float,
    seeds: Sequence[int],
    strategy: Strategy = "full",
    rule: Rule = "mean_rank",
    eta: int = 3,
    direction: fi.Direction = "maximize",
    aggregate: fi.Aggregate = "mean",
) -> list[StartResult]:
    """Cold (seeded random order) and warm start at the same budget, strategy and seeds.

    ``full`` measures the first candidates of the order on the full fidelity
    as far as the budget goes; ``halving`` runs successive halving with that
    order for priorities and ties. Raising in ``measure`` is a failed run.
    The truth stays with the caller, who reads the regret of each winner.
    Refused without enough comparable campaigns
    (:class:`InsufficientHistoryError`), and when the ladder touches the
    target's holdout (:class:`~limen_ml.fidelity.HoldoutExposedError`).
    """
    exposed = sorted(set().union(*(f.subsets for f in ladder.rungs)) & selection.target.holdout)
    if exposed:
        raise fi.HoldoutExposedError(f"the ladder includes holdout subsets {exposed}")
    warm = warm_order(selection, rule=rule)
    out: list[StartResult] = []
    for seed in seeds:
        orders: tuple[tuple[Start, tuple[str, ...]], ...] = (
            ("cold", cold_order(selection.target.candidates, seed)),
            ("warm", warm),
        )
        for start, order in orders:
            out.append(
                _one(
                    start,
                    strategy,
                    order,
                    ladder,
                    measure,
                    budget,
                    seed,
                    eta,
                    direction,
                    aggregate,
                )
            )
    return out


__all__ = [
    "CampaignRecord",
    "InsufficientHistoryError",
    "Rule",
    "Selection",
    "Start",
    "StartResult",
    "Strategy",
    "Target",
    "cold_order",
    "compare_cold_warm",
    "prior",
    "record_from_halving",
    "select",
    "warm_order",
]
