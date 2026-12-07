"""Multi-fidelity selection: spend little on many candidates, much on few (limen-ml#15).

A *fidelity* is a predefined, representative calibration subset (a few
regions and seasons, say) with the cost of measuring one candidate on it. A
:class:`Ladder` orders fidelities by cost; each rung contains the subsets of
the rung below, so a promotion only adds data. Subsets of the final holdout
are refused when the ladder is built: a selection policy never sees them.

:class:`SuccessiveHalving` is a pure policy, not a scheduler. It says which
evaluations to run next and with which priority (:meth:`~SuccessiveHalving.requests`),
takes back what the application measured (:meth:`~SuccessiveHalving.report`)
and gives each candidate a stop reason. The application owns the queue, the
workers and resource monitoring. Its state is JSON and resumable.

Scores at different fidelities are never ranked together. A subset that
could not be measured makes the evaluation ``not_evaluable``: not a zero and
not a pass. A failed or not-evaluable candidate takes no promotion slot.

The policy earns its keep only if it beats spending the same budget on the
full fidelity: :func:`compare_at_same_cost` runs it next to ``full`` (the
caller's order) and ``random`` (a seeded sample) at the same cost.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

Direction = Literal["maximize", "minimize"]
Aggregate = Literal["mean", "worst"]
Outcome = Literal["ok", "not_evaluable", "failed"]
StopReason = Literal[
    "running",
    "selected",
    "completed",
    "pruned",
    "failed",
    "not_evaluable",
    "budget_exhausted",
    "not_scheduled",
]
StrategyName = Literal["halving", "full", "random"]


class HoldoutExposedError(ValueError):
    """A fidelity includes a subset of the final holdout."""


class IncomparableFidelityError(ValueError):
    """A measurement does not cover exactly the subsets of its fidelity."""


# --------------------------------------------------------------------------- ladder


@dataclass(frozen=True, slots=True)
class Fidelity:
    name: str
    subsets: tuple[str, ...]
    #: What one evaluation costs, in the application's unit (run-hours, say).
    cost: float


@dataclass(frozen=True, slots=True)
class Ladder:
    """Fidelities from cheapest to full, nested, none touching the holdout."""

    rungs: tuple[Fidelity, ...]
    holdout: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.rungs:
            raise ValueError("at least one fidelity")
        names = [f.name for f in self.rungs]
        if len(set(names)) != len(names):
            raise ValueError("fidelity names must be unique")
        previous: set[str] = set()
        last_cost = 0.0
        for f in self.rungs:
            if not f.subsets or len(set(f.subsets)) != len(f.subsets):
                raise ValueError(f"{f.name}: subsets must be non-empty and unique")
            exposed = sorted(set(f.subsets) & self.holdout)
            if exposed:
                raise HoldoutExposedError(f"{f.name} includes holdout subsets {exposed}")
            if not (math.isfinite(f.cost) and f.cost > last_cost):
                raise ValueError("costs must be finite, positive and strictly increasing")
            if not previous <= set(f.subsets):
                raise ValueError(f"{f.name} must contain every subset of the rung below")
            previous, last_cost = set(f.subsets), f.cost

    @property
    def full(self) -> Fidelity:
        return self.rungs[-1]

    @property
    def version(self) -> str:
        canon = [[f.name, sorted(f.subsets), float(f.cost)] for f in self.rungs]
        payload = json.dumps({"rungs": canon, "holdout": sorted(self.holdout)}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def index(self, name: str) -> int:
        for i, f in enumerate(self.rungs):
            if f.name == name:
                return i
        raise ValueError(f"unknown fidelity {name!r}")


#: Tolerance on budget comparisons, so that 3 x 0.1 fits a budget of 0.3.
_EPS = 1e-9


def _counts(n: int, rungs: int, eta: int) -> list[int]:
    out = [n]
    for _ in range(rungs - 1):
        out.append(max(1, out[-1] // eta))
    return out


def _cost(counts: Sequence[int], rungs: Sequence[Fidelity]) -> float:
    return sum(n * f.cost for n, f in zip(counts, rungs, strict=True))


def plan(ladder: Ladder, n: int, *, eta: int, budget: float) -> list[int]:
    """How many candidates each rung takes: as many at the bottom as the budget allows.

    Raises when the budget cannot carry one candidate through every rung.
    """
    if eta < 2:
        raise ValueError("eta must be >= 2")
    if n < 1:
        raise ValueError("at least one candidate")
    for k in range(n, 0, -1):
        counts = _counts(k, len(ladder.rungs), eta)
        if _cost(counts, ladder.rungs) <= budget + _EPS:
            return counts
    raise ValueError(
        f"budget {budget} cannot carry one candidate through every rung "
        f"({_cost(_counts(1, len(ladder.rungs), eta), ladder.rungs)})"
    )


# --------------------------------------------------------------------------- policy


@dataclass(frozen=True, slots=True)
class Request:
    """One evaluation to run: lower ``priority`` first."""

    candidate: str
    fidelity: str
    priority: int
    cost: float


@dataclass(frozen=True, slots=True)
class Measurement:
    candidate: str
    fidelity: str
    outcome: Outcome
    #: Subset -> value; ``None`` where the subset could not be measured.
    values: Mapping[str, float | None]
    score: float | None
    cost: float
    reason: str | None


@dataclass(frozen=True, slots=True)
class Stop:
    reason: StopReason
    #: The highest fidelity the candidate was measured on, if any.
    fidelity: str | None
    detail: str | None = None


@dataclass(slots=True)
class SuccessiveHalving:
    """Successive halving over a :class:`Ladder`, at a fixed budget.

    ``aggregate`` turns the per-subset values into one score: ``mean``, or
    ``worst`` so that a candidate good on average but bad on a minority subset
    is not promoted on the average alone. Ties go to the worse-subset value,
    then to the seeded order.
    """

    ladder: Ladder
    candidates: tuple[str, ...]
    budget: float
    seed: int
    eta: int = 3
    direction: Direction = "maximize"
    aggregate: Aggregate = "mean"
    #: ``False`` keeps the caller's order for priorities and ties.
    shuffle: bool = True
    measurements: list[Measurement] = field(init=False, default_factory=list)
    _order: tuple[str, ...] = field(init=False, repr=False)
    _counts: list[int] = field(init=False, repr=False)
    _rung: int = field(init=False, repr=False, default=0)
    _active: list[str] = field(init=False, repr=False)
    _stops: dict[str, Stop] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("candidate ids must be unique")
        self._counts = plan(self.ladder, len(self.candidates), eta=self.eta, budget=self.budget)
        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            self._order = tuple(self.candidates[i] for i in rng.permutation(len(self.candidates)))
        else:
            self._order = self.candidates
        self._active = list(self._order[: self._counts[0]])
        self._stops = {c: Stop("running", None) for c in self._active}
        for c in self._order[self._counts[0] :]:
            self._stops[c] = Stop("not_scheduled", None, "the budget does not reach it")

    # ----------------------------------------------------------------- reading

    @property
    def spent(self) -> float:
        return sum(m.cost for m in self.measurements)

    @property
    def remaining(self) -> float:
        return self.budget - self.spent

    @property
    def done(self) -> bool:
        return not self._active

    @property
    def fidelity(self) -> Fidelity:
        """The rung being measured now (the last one once done)."""
        return self.ladder.rungs[min(self._rung, len(self.ladder.rungs) - 1)]

    def planned(self) -> list[int]:
        return list(self._counts)

    def stops(self) -> dict[str, Stop]:
        return dict(self._stops)

    def requests(self) -> list[Request]:
        """The evaluations still due on the current rung, in priority order."""
        if self.done:
            return []
        f = self.fidelity
        seen = {m.candidate for m in self.measurements if m.fidelity == f.name}
        return [Request(c, f.name, p, f.cost) for p, c in enumerate(self._active) if c not in seen]

    def selected(self) -> tuple[str, Fidelity] | None:
        """The winner and the fidelity it won on.

        ``None`` while running, and when every candidate due on a rung failed or
        was not evaluable: a lower rung's score is not promoted to a winner
        that no run on the higher rung confirmed.
        """
        for c, s in self._stops.items():
            if s.reason == "selected":
                assert s.fidelity is not None
                return c, self.ladder.rungs[self.ladder.index(s.fidelity)]
        return None

    def scores(self, fidelity: str) -> dict[str, float]:
        """Every ``ok`` score on one fidelity: never mixed with another."""
        self.ladder.index(fidelity)
        return {
            m.candidate: m.score
            for m in self.measurements
            if m.fidelity == fidelity and m.outcome == "ok" and m.score is not None
        }

    # ----------------------------------------------------------------- writing

    def report(
        self,
        candidate: str,
        fidelity: str,
        values: Mapping[str, float | None] | None,
        *,
        cost: float | None = None,
        reason: str | None = None,
    ) -> Measurement:
        """What the application measured; ``values=None`` means the run failed.

        ``cost`` defaults to the fidelity's nominal one: pass the real one when
        it differs, and the next rung is re-planned on what is left. A rung
        already under way is never cut, so real costs above the nominal ones
        can overrun the budget by that rung at most.
        """
        f = self.ladder.rungs[self.ladder.index(fidelity)]
        if f is not self.fidelity or candidate not in self._active:
            raise ValueError(f"{candidate} is not due on {fidelity}")
        if any(m.candidate == candidate and m.fidelity == fidelity for m in self.measurements):
            raise ValueError(f"{candidate} already reported on {fidelity}")
        if values is not None and set(values) != set(f.subsets):
            raise IncomparableFidelityError(
                f"{fidelity} is {sorted(f.subsets)}, got {sorted(values)}"
            )
        spent = f.cost if cost is None else float(cost)
        if not (math.isfinite(spent) and spent >= 0):
            raise ValueError("cost must be finite and >= 0")
        m = self._measure(candidate, f, values, spent, reason)
        self._record(m)
        return m

    def _measure(
        self,
        candidate: str,
        f: Fidelity,
        values: Mapping[str, float | None] | None,
        cost: float,
        reason: str | None,
    ) -> Measurement:
        if values is None:
            return Measurement(candidate, f.name, "failed", {}, None, cost, reason or "failed")
        clean = {k: (None if v is None else float(v)) for k, v in values.items()}
        missing = sorted(k for k, v in clean.items() if v is None)
        if missing:
            return Measurement(
                candidate,
                f.name,
                "not_evaluable",
                clean,
                None,
                cost,
                reason or f"not measured: {', '.join(missing)}",
            )
        nums = [v for v in clean.values() if v is not None]
        bad = sorted(k for k, v in clean.items() if v is not None and not math.isfinite(v))
        if bad:
            # Values dropped: the state stays strict JSON.
            reason = reason or f"non-finite value: {', '.join(bad)}"
            return Measurement(candidate, f.name, "failed", {}, None, cost, reason)
        sign = 1.0 if self.direction == "maximize" else -1.0
        score = (
            float(np.mean(nums)) if self.aggregate == "mean" else sign * min(sign * v for v in nums)
        )
        return Measurement(candidate, f.name, "ok", clean, score, cost, reason)

    def _record(self, m: Measurement) -> None:
        self.measurements.append(m)
        if m.outcome != "ok":
            self._stops[m.candidate] = Stop(m.outcome, m.fidelity, m.reason)
        f = self.fidelity
        reported = {x.candidate for x in self.measurements if x.fidelity == f.name}
        if all(c in reported for c in self._active):
            self._advance()

    def _key(self, m: Measurement) -> tuple[float, float, int]:
        sign = 1.0 if self.direction == "maximize" else -1.0
        assert m.score is not None
        worst = min(sign * v for v in m.values.values() if v is not None)
        return (-sign * m.score, -worst, self._order.index(m.candidate))

    def _advance(self) -> None:
        f = self.fidelity
        ok = sorted(
            (
                m
                for m in self.measurements
                if m.fidelity == f.name and m.outcome == "ok" and m.candidate in self._active
            ),
            key=self._key,
        )
        last = self._rung == len(self.ladder.rungs) - 1
        if not ok:
            self._active = []
            return
        if last:
            self._finish(ok, f, None)
            return
        k = self._affordable(len(ok))
        if k == 0:
            self._finish(ok, f, "budget_exhausted")
            return
        promoted, pruned = ok[:k], ok[k:]
        cut = promoted[-1]
        for i, m in enumerate(pruned, start=k + 1):
            tie = m.score == cut.score
            detail = f"rank {i} of {len(ok)}" + (
                f", tied with {cut.candidate}, broken by worst subset then seed" if tie else ""
            )
            self._stops[m.candidate] = Stop("pruned", f.name, detail)
        self._rung += 1
        self._active = [m.candidate for m in promoted]

    def _affordable(self, ok: int) -> int:
        """Candidates the next rung can take so that the rest of the ladder fits."""
        nxt = self._rung + 1
        rest = self.ladder.rungs[nxt:]
        k = min(self._counts[nxt], ok)
        while k > 0:
            counts = [k]
            for j in range(nxt + 1, len(self.ladder.rungs)):
                counts.append(max(1, min(self._counts[j], counts[-1] // self.eta)))
            if _cost(counts, rest) <= self.remaining + _EPS:
                self._counts[nxt:] = counts
                return k
            k -= 1
        return 0

    def _finish(self, ok: list[Measurement], f: Fidelity, why: StopReason | None) -> None:
        winner, others = ok[0], ok[1:]
        partial = None if why is None else f"budget exhausted before {self._next_name()}"
        self._stops[winner.candidate] = Stop("selected", f.name, partial)
        for m in others:
            self._stops[m.candidate] = Stop(why or "completed", f.name, partial)
        self._active = []

    def _next_name(self) -> str:
        return self.ladder.rungs[min(self._rung + 1, len(self.ladder.rungs) - 1)].name

    # ----------------------------------------------------------------- state

    def state(self) -> dict[str, Any]:
        return {
            "ladder_version": self.ladder.version,
            "candidates": list(self.candidates),
            "budget": self.budget,
            "seed": self.seed,
            "eta": self.eta,
            "direction": self.direction,
            "aggregate": self.aggregate,
            "shuffle": self.shuffle,
            "measurements": [
                {
                    "candidate": m.candidate,
                    "fidelity": m.fidelity,
                    "values": None if m.outcome == "failed" else dict(m.values),
                    "cost": m.cost,
                    "reason": m.reason,
                }
                for m in self.measurements
            ],
        }

    @classmethod
    def resume(cls, ladder: Ladder, state: Mapping[str, Any]) -> SuccessiveHalving:
        """Replay a saved state; refused if the ladder changed."""
        if state["ladder_version"] != ladder.version:
            raise ValueError("the ladder changed since this selection was saved")
        sh = cls(
            ladder,
            tuple(state["candidates"]),
            float(state["budget"]),
            int(state["seed"]),
            int(state["eta"]),
            state["direction"],
            state["aggregate"],
            bool(state.get("shuffle", True)),
        )
        for m in state["measurements"]:
            sh.report(
                m["candidate"], m["fidelity"], m["values"], cost=m["cost"], reason=m["reason"]
            )
        return sh


# --------------------------------------------------------------------------- reading ranks


def rank_stability(
    low: Mapping[str, float], high: Mapping[str, float], *, direction: Direction = "maximize"
) -> float | None:
    """Spearman correlation of two rankings over their common candidates.

    ``None`` with fewer than three in common or a constant ranking: too few
    to say, not a zero.
    """
    common = sorted(set(low) & set(high))
    if len(common) < 3:
        return None
    a = np.array([low[c] for c in common], dtype=float)
    b = np.array([high[c] for c in common], dtype=float)
    if direction == "minimize":
        a, b = -a, -b
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def subset_rank_stability(
    low: Mapping[str, float],
    full: Mapping[str, Mapping[str, float]],
    *,
    direction: Direction = "maximize",
) -> dict[str, float | None]:
    """For each full-fidelity subset, how well the low-fidelity score ranks it.

    A minority region the low rung does not represent shows up here as a low
    or negative value, even when the overall stability is high.
    """
    subsets = sorted({s for v in full.values() for s in v})
    return {
        s: rank_stability(low, {c: v[s] for c, v in full.items() if s in v}, direction=direction)
        for s in subsets
    }


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


# --------------------------------------------------------------------------- comparison

Measure = Callable[[str, Fidelity], Mapping[str, float | None]]


@dataclass(frozen=True, slots=True)
class StrategyResult:
    strategy: StrategyName
    seed: int
    budget: float
    spent: float
    selected: str | None
    #: The fidelity the winner was chosen on: below full only if the budget ran out.
    selected_on: str | None
    evaluations: Mapping[str, int]
    failed: int


def _run_full(
    ladder: Ladder,
    order: Sequence[str],
    measure: Measure,
    budget: float,
    direction: Direction,
    aggregate: Aggregate,
    strategy: StrategyName,
    seed: int,
) -> StrategyResult:
    f = ladder.full
    k = min(len(order), math.floor(budget / f.cost + _EPS))
    if k == 0:
        raise ValueError(f"budget {budget} cannot afford one full evaluation ({f.cost})")
    sh = SuccessiveHalving(
        Ladder((f,), ladder.holdout),
        tuple(order[:k]),
        budget,
        0,
        2,
        direction,
        aggregate,
        shuffle=False,
    )
    failed = _drive(sh, measure, ladder)
    win = sh.selected()
    return StrategyResult(
        strategy,
        seed,
        budget,
        sh.spent,
        win[0] if win else None,
        win[1].name if win else None,
        {f.name: len(sh.measurements)},
        failed,
    )


def _drive(sh: SuccessiveHalving, measure: Measure, ladder: Ladder) -> int:
    failed = 0
    while not sh.done:
        for r in sh.requests():
            f = ladder.rungs[ladder.index(r.fidelity)]
            try:
                values: Mapping[str, float | None] | None = measure(r.candidate, f)
                reason = None
            except Exception as exc:
                values, reason = None, f"{type(exc).__name__}: {exc}"
                failed += 1
            sh.report(r.candidate, r.fidelity, values, reason=reason)
    return failed


def compare_at_same_cost(
    ladder: Ladder,
    candidates: Sequence[str],
    measure: Measure,
    *,
    budget: float,
    seeds: Sequence[int],
    eta: int = 3,
    direction: Direction = "maximize",
    aggregate: Aggregate = "mean",
) -> list[StrategyResult]:
    """Halving, ``full`` (caller's order) and ``random`` at the same budget and seeds.

    ``measure`` runs one candidate on one fidelity; raising is a failed
    evaluation. Read the winners against the full-fidelity truth, which the
    caller holds: this function never peeks at it.
    """
    out: list[StrategyResult] = []
    for seed in seeds:
        sh = SuccessiveHalving(ladder, tuple(candidates), budget, seed, eta, direction, aggregate)
        failed = _drive(sh, measure, ladder)
        win = sh.selected()
        per: dict[str, int] = {}
        for m in sh.measurements:
            per[m.fidelity] = per.get(m.fidelity, 0) + 1
        out.append(
            StrategyResult(
                "halving",
                seed,
                budget,
                sh.spent,
                win[0] if win else None,
                win[1].name if win else None,
                per,
                failed,
            )
        )
        out.append(
            _run_full(ladder, candidates, measure, budget, direction, aggregate, "full", seed)
        )
        rng = np.random.default_rng(seed)
        shuffled = [candidates[i] for i in rng.permutation(len(candidates))]
        out.append(
            _run_full(ladder, shuffled, measure, budget, direction, aggregate, "random", seed)
        )
    return out


__all__ = [
    "Aggregate",
    "Direction",
    "Fidelity",
    "HoldoutExposedError",
    "IncomparableFidelityError",
    "Ladder",
    "Measure",
    "Measurement",
    "Outcome",
    "Request",
    "Stop",
    "StopReason",
    "StrategyName",
    "StrategyResult",
    "SuccessiveHalving",
    "compare_at_same_cost",
    "plan",
    "rank_stability",
    "subset_rank_stability",
]
