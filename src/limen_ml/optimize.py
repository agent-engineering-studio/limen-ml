"""Constrained search over a closed, typed parameter space (limen-ml#12).

The caller owns the evaluation: an :class:`Evaluator` takes a candidate and
returns an :class:`Evaluation` with its objectives and constraints, computed
with whatever authoritative metrics the caller uses (limen-core's, in Limen).
This module only proposes candidates, records what came back and reads the
history. It opens no database and starts no process.

Four outcomes are kept apart, because each means something different:

- ``feasible``: every constraint holds and every objective is a finite number;
- ``infeasible``: at least one constraint is violated (``False``);
- ``not_evaluable``: no constraint is violated but one could not be measured
  (``None``), or the data had nothing to measure: it is not a zero and not a pass;
- ``failed``: the evaluator raised, or returned a non-finite objective.

Only feasible trials can be best or on the Pareto front.

Samplers, all seeded and serial:

- ``grid``: the product of each parameter's grid points, visited in a seeded
  permutation (each point once) and truncated to the budget;
- ``random``: independent uniform draws (log-uniform where asked);
- ``tpe``: Optuna's TPE, told about infeasible trials through
  ``Trial.set_constraint`` (needs the ``train`` extra);
- ``nsga2``: Optuna's NSGA-II for several objectives (``train`` extra).

Comparing them at the same budget (:func:`compare_samplers`) is the point: a
model-based sampler earns its complexity only if it beats grid and random on
the same data.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, get_args

import numpy as np

Direction = Literal["maximize", "minimize"]
Status = Literal["feasible", "infeasible", "not_evaluable", "failed"]
SamplerName = Literal["grid", "random", "tpe", "nsga2"]
Value = float | int | str | bool

#: Grid points of a float parameter when the caller does not say.
DEFAULT_GRID_POINTS = 5


class InvalidCandidateError(ValueError):
    """A candidate outside the space: missing, extra, out of range, not finite."""


# --------------------------------------------------------------------------- space


@dataclass(frozen=True, slots=True)
class FloatParam:
    name: str
    low: float
    high: float
    log: bool = False
    grid_points: int = DEFAULT_GRID_POINTS

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high)) or self.low >= self.high:
            raise ValueError(f"{self.name}: need finite low < high")
        if self.log and self.low <= 0:
            raise ValueError(f"{self.name}: a log scale needs low > 0")
        if self.grid_points < 2:
            raise ValueError(f"{self.name}: at least 2 grid points")

    def grid(self) -> list[Value]:
        if self.log:
            pts = np.geomspace(self.low, self.high, self.grid_points)
        else:
            pts = np.linspace(self.low, self.high, self.grid_points)
        return [float(p) for p in pts]

    def draw(self, rng: np.random.Generator) -> Value:
        if self.log:
            return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return float(rng.uniform(self.low, self.high))

    def check(self, value: Any) -> Value:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise InvalidCandidateError(f"{self.name}: not a number")
        v = float(value)
        if not math.isfinite(v) or not self.low <= v <= self.high:
            raise InvalidCandidateError(f"{self.name}: {value!r} outside [{self.low}, {self.high}]")
        return v

    def spec(self) -> dict[str, Any]:
        return {
            "type": "float",
            "low": self.low,
            "high": self.high,
            "log": self.log,
            "grid_points": self.grid_points,
        }


@dataclass(frozen=True, slots=True)
class IntParam:
    name: str
    low: int
    high: int
    step: int = 1

    def __post_init__(self) -> None:
        if self.low >= self.high or self.step < 1 or (self.high - self.low) % self.step:
            raise ValueError(f"{self.name}: need low < high and (high - low) a multiple of step")

    def grid(self) -> list[Value]:
        return list(range(self.low, self.high + 1, self.step))

    def draw(self, rng: np.random.Generator) -> Value:
        return self.low + self.step * int(rng.integers(0, (self.high - self.low) // self.step + 1))

    def check(self, value: Any) -> Value:
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidCandidateError(f"{self.name}: not an integer")
        if not self.low <= value <= self.high or (value - self.low) % self.step:
            raise InvalidCandidateError(f"{self.name}: {value!r} not on the grid of the space")
        return value

    def spec(self) -> dict[str, Any]:
        return {"type": "int", "low": self.low, "high": self.high, "step": self.step}


@dataclass(frozen=True, slots=True)
class ChoiceParam:
    name: str
    choices: tuple[Value, ...]

    def __post_init__(self) -> None:
        if len(self.choices) < 2 or len(set(self.choices)) != len(self.choices):
            raise ValueError(f"{self.name}: at least two distinct choices")

    def grid(self) -> list[Value]:
        return list(self.choices)

    def draw(self, rng: np.random.Generator) -> Value:
        return self.choices[int(rng.integers(0, len(self.choices)))]

    def check(self, value: Any) -> Value:
        # Same type and value: ``True == 1`` must not let a bool pass for an int.
        for c in self.choices:
            if type(c) is type(value) and c == value:
                return c
        raise InvalidCandidateError(f"{self.name}: {value!r} not among {self.choices}")

    def spec(self) -> dict[str, Any]:
        return {"type": "choice", "choices": list(self.choices)}


Param = FloatParam | IntParam | ChoiceParam


@dataclass(frozen=True, slots=True)
class SearchSpace:
    """A closed space: the candidates are exactly the declared parameters."""

    params: tuple[Param, ...]

    def __post_init__(self) -> None:
        names = [p.name for p in self.params]
        if not names or len(set(names)) != len(names):
            raise ValueError("a space needs at least one parameter and unique names")

    @property
    def version(self) -> str:
        """SHA-256 of the canonical JSON of the space: two studies compare only if equal."""
        canonical = json.dumps(
            {p.name: p.spec() for p in self.params}, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    def validate(self, candidate: Mapping[str, Any]) -> dict[str, Value]:
        """The candidate with checked values, or :class:`InvalidCandidateError`."""
        names = {p.name for p in self.params}
        if missing := names - candidate.keys():
            raise InvalidCandidateError(f"missing: {sorted(missing)}")
        if extra := candidate.keys() - names:
            raise InvalidCandidateError(f"not in the space: {sorted(extra)}")
        return {p.name: p.check(candidate[p.name]) for p in self.params}

    def grid_size(self) -> int:
        return math.prod(len(p.grid()) for p in self.params)


# --------------------------------------------------------------------------- evaluation


@dataclass(frozen=True, slots=True)
class Objective:
    name: str
    direction: Direction = "maximize"


@dataclass(frozen=True, slots=True)
class Evaluation:
    """What the caller's evaluator measured for one candidate.

    ``constraints``: ``True`` holds, ``False`` violated, ``None`` not measurable.
    ``objectives`` may be empty when nothing could be measured.
    """

    objectives: Mapping[str, float] = field(default_factory=dict)
    constraints: Mapping[str, bool | None] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None


class Evaluator(Protocol):
    def __call__(self, candidate: Mapping[str, Value], /) -> Evaluation: ...


@dataclass(frozen=True, slots=True)
class Trial:
    number: int
    sampler: str
    candidate: Mapping[str, Value]
    status: Status
    objectives: Mapping[str, float]
    constraints: Mapping[str, bool | None]
    reason: str | None
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "sampler": self.sampler,
            "candidate": dict(self.candidate),
            "status": self.status,
            "objectives": dict(self.objectives),
            "constraints": dict(self.constraints),
            "reason": self.reason,
            "seconds": self.seconds,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Trial:
        return cls(
            number=int(d["number"]),
            sampler=str(d["sampler"]),
            candidate=dict(d["candidate"]),
            status=d["status"],
            objectives={k: float(v) for k, v in d["objectives"].items()},
            constraints=dict(d["constraints"]),
            reason=d.get("reason"),
            seconds=float(d.get("seconds", 0.0)),
        )


def classify(evaluation: Evaluation, objectives: Sequence[Objective]) -> tuple[Status, str | None]:
    """The status of an evaluation: a violation wins over a missing measure."""
    if any(v is False for v in evaluation.constraints.values()):
        bad = sorted(k for k, v in evaluation.constraints.items() if v is False)
        return "infeasible", evaluation.reason or f"violated: {', '.join(bad)}"
    if any(v is None for v in evaluation.constraints.values()):
        unknown = sorted(k for k, v in evaluation.constraints.items() if v is None)
        return "not_evaluable", evaluation.reason or f"not measurable: {', '.join(unknown)}"
    names = [o.name for o in objectives]
    if any(n not in evaluation.objectives for n in names):
        return "not_evaluable", evaluation.reason or "objective not measured"
    if not all(math.isfinite(evaluation.objectives[n]) for n in names):
        return "failed", "non-finite objective"
    return "feasible", evaluation.reason


# --------------------------------------------------------------------------- study


@dataclass(slots=True)
class Study:
    """The history of one search, resumable from :meth:`state`."""

    space: SearchSpace
    objectives: tuple[Objective, ...]
    sampler: SamplerName
    seed: int
    trials: list[Trial] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sampler not in get_args(SamplerName):
            raise ValueError(f"unknown sampler {self.sampler!r}: one of {get_args(SamplerName)}")
        if not self.objectives:
            raise ValueError("at least one objective")
        if len({o.name for o in self.objectives}) != len(self.objectives):
            raise ValueError("objective names must be unique")
        if self.sampler == "nsga2" and len(self.objectives) < 2:
            raise ValueError("nsga2 is for several objectives")

    def feasible(self) -> list[Trial]:
        return [t for t in self.trials if t.status == "feasible"]

    def best(self) -> Trial | None:
        """The best feasible trial on the first objective; ties go to the earliest."""
        o = self.objectives[0]
        sign = 1.0 if o.direction == "maximize" else -1.0
        ok = self.feasible()
        if not ok:
            return None
        return max(ok, key=lambda t: (sign * t.objectives[o.name], -t.number))

    def pareto(self) -> list[Trial]:
        """The non-dominated feasible trials, in trial order; equal vectors all stay."""

        def vec(t: Trial) -> tuple[float, ...]:
            return tuple(
                t.objectives[o.name] * (1.0 if o.direction == "maximize" else -1.0)
                for o in self.objectives
            )

        ok = self.feasible()
        vs = [vec(t) for t in ok]

        def dominated(i: int) -> bool:
            return any(
                all(a >= b for a, b in zip(vs[j], vs[i], strict=True)) and vs[j] != vs[i]
                for j in range(len(ok))
                if j != i
            )

        return [t for i, t in enumerate(ok) if not dominated(i)]

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(("feasible", "infeasible", "not_evaluable", "failed"), 0)
        for t in self.trials:
            out[t.status] += 1
        return out

    def state(self) -> dict[str, Any]:
        """A JSON-able snapshot: space version, sampler, seed and every trial."""
        return {
            "space_version": self.space.version,
            "objectives": [[o.name, o.direction] for o in self.objectives],
            "sampler": self.sampler,
            "seed": self.seed,
            "trials": [t.to_dict() for t in self.trials],
        }

    @classmethod
    def resume(
        cls, space: SearchSpace, objectives: Sequence[Objective], state: Mapping[str, Any]
    ) -> Study:
        """A study from :meth:`state`; refused if the space or objectives changed."""
        if state["space_version"] != space.version:
            raise ValueError("the space changed since this study was saved")
        if [list(x) for x in state["objectives"]] != [[o.name, o.direction] for o in objectives]:
            raise ValueError("the objectives changed since this study was saved")
        return cls(
            space,
            tuple(objectives),
            state["sampler"],
            int(state["seed"]),
            [Trial.from_dict(t) for t in state["trials"]],
        )


# --------------------------------------------------------------------------- samplers


class _Proposer(Protocol):
    def ask(self) -> dict[str, Value] | None: ...
    def tell(self, trial: Trial) -> None: ...


class _Grid:
    def __init__(self, study: Study) -> None:
        names = [p.name for p in study.space.params]
        points = list(itertools.product(*(p.grid() for p in study.space.params)))
        # A seeded permutation, as Optuna's GridSampler: a grid truncated in
        # product order would explore one corner of the space only.
        order = np.random.default_rng(study.seed).permutation(len(points))
        self._it = (dict(zip(names, points[i], strict=True)) for i in order)
        for _ in study.trials:
            next(self._it, None)

    def ask(self) -> dict[str, Value] | None:
        return next(self._it, None)

    def tell(self, trial: Trial) -> None:  # noqa: ARG002 - nothing to learn
        return None


class _Random:
    def __init__(self, study: Study) -> None:
        self._space = study.space
        self._rng = np.random.default_rng(study.seed)
        for _ in study.trials:
            self._draw()

    def _draw(self) -> dict[str, Value]:
        return {p.name: p.draw(self._rng) for p in self._space.params}

    def ask(self) -> dict[str, Value] | None:
        return self._draw()

    def tell(self, trial: Trial) -> None:  # noqa: ARG002 - nothing to learn
        return None


_VIOLATED = "limen_violated"


class _Optuna:
    """TPE or NSGA-II through Optuna's ask/tell; history replayed with ``add_trial``."""

    def __init__(self, study: Study) -> None:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna = optuna
        self._study = study
        self._dist = {p.name: _distribution(optuna, p) for p in study.space.params}

        sampler: Any
        if study.sampler == "tpe":
            sampler = optuna.samplers.TPESampler(seed=study.seed)
        else:
            sampler = optuna.samplers.NSGAIISampler(seed=study.seed)
        self._o = optuna.create_study(
            directions=[o.direction for o in study.objectives], sampler=sampler
        )
        for t in study.trials:
            self._o.add_trial(self._frozen(t))
        self._pending: Any = None

    def _values(self, trial: Trial) -> list[float] | None:
        if trial.status in ("feasible", "infeasible") and all(
            o.name in trial.objectives and math.isfinite(trial.objectives[o.name])
            for o in self._study.objectives
        ):
            return [trial.objectives[o.name] for o in self._study.objectives]
        return None

    def _frozen(self, trial: Trial) -> Any:
        values = self._values(trial)
        state = self._optuna.trial.TrialState
        return self._optuna.trial.create_trial(
            params=dict(trial.candidate),
            distributions=self._dist,
            values=values,
            state=state.COMPLETE if values is not None else state.FAIL,
            constraints={_VIOLATED: _violation(trial)},
        )

    def ask(self) -> dict[str, Value] | None:
        self._pending = self._o.ask(self._dist)
        return dict(self._pending.params)

    def tell(self, trial: Trial) -> None:
        # Optuna 5: a positive constraint is a violation, and the sampler reads it.
        self._pending.set_constraint(_VIOLATED, _violation(trial))
        values = self._values(trial)
        if values is None:
            self._o.tell(self._pending, state=self._optuna.trial.TrialState.FAIL)
        else:
            self._o.tell(self._pending, values)
        self._pending = None


def _violation(trial: Trial) -> float:
    return 1.0 if trial.status == "infeasible" else 0.0


def _distribution(optuna: Any, p: Param) -> Any:
    if isinstance(p, FloatParam):
        return optuna.distributions.FloatDistribution(p.low, p.high, log=p.log)
    if isinstance(p, IntParam):
        return optuna.distributions.IntDistribution(p.low, p.high, step=p.step)
    return optuna.distributions.CategoricalDistribution(p.choices)


def _proposer(study: Study) -> _Proposer:
    if study.sampler == "grid":
        return _Grid(study)
    if study.sampler == "random":
        return _Random(study)
    return _Optuna(study)


# --------------------------------------------------------------------------- run


def evaluate(
    study: Study,
    candidate: Mapping[str, Any],
    evaluator: Evaluator,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> Trial:
    """Evaluate one candidate and append its trial. Never raises for the evaluator."""
    start = clock()
    checked: Mapping[str, Value] = dict(candidate)
    try:
        checked = study.space.validate(candidate)
        evaluation = evaluator(checked)
        status, reason = classify(evaluation, study.objectives)
        objectives = {k: float(v) for k, v in evaluation.objectives.items()}
        constraints = dict(evaluation.constraints)
    except InvalidCandidateError as exc:
        status, reason, objectives, constraints = "failed", f"invalid candidate: {exc}", {}, {}
    except Exception as exc:
        status, reason = "failed", f"{type(exc).__name__}: {exc}"
        objectives, constraints = {}, {}
    trial = Trial(
        number=len(study.trials),
        sampler=study.sampler,
        candidate=checked,
        status=status,
        objectives=objectives,
        constraints=constraints,
        reason=reason,
        seconds=clock() - start,
    )
    study.trials.append(trial)
    return trial


def run(study: Study, evaluator: Evaluator, budget: int) -> Study:
    """Run up to ``budget`` more trials, serially; the grid may end earlier.

    Serial on purpose: with one worker and a seed the candidates are a
    function of the seed and the history. A resumed grid or random study
    proposes exactly what the uninterrupted one would have; a resumed TPE or
    NSGA-II study is deterministic given the saved history, but its sampler
    starts from the seed again, so it is not bit-identical to an
    uninterrupted run.
    """
    if budget < 0:
        raise ValueError("budget must be >= 0")
    proposer = _proposer(study)
    for _ in range(budget):
        candidate = proposer.ask()
        if candidate is None:
            break
        proposer.tell(evaluate(study, candidate, evaluator))
    return study


# --------------------------------------------------------------------------- comparison


@dataclass(frozen=True, slots=True)
class SamplerComparison:
    """One sampler at a fixed budget, over several seeds."""

    sampler: SamplerName
    budget: int
    seeds: tuple[int, ...]
    #: Best feasible first-objective value after each trial, per seed (``None``
    #: until the first feasible trial): the sample-efficiency curve.
    curves: tuple[tuple[float | None, ...], ...]
    final: tuple[float | None, ...]
    counts: Mapping[str, int]
    seconds: float


def compare_samplers(
    space: SearchSpace,
    objectives: Sequence[Objective],
    evaluator: Evaluator,
    *,
    budget: int,
    seeds: Sequence[int],
    samplers: Sequence[SamplerName] = ("grid", "random", "tpe"),
) -> list[SamplerComparison]:
    """Every sampler with the same evaluator, budget and seeds."""
    out: list[SamplerComparison] = []
    first = objectives[0]
    for name in samplers:
        curves: list[tuple[float | None, ...]] = []
        totals = dict.fromkeys(("feasible", "infeasible", "not_evaluable", "failed"), 0)
        start = time.perf_counter()
        for seed in seeds:
            study = run(Study(space, tuple(objectives), name, seed), evaluator, budget)
            curves.append(_curve(study, first))
            for k, v in study.counts().items():
                totals[k] += v
        out.append(
            SamplerComparison(
                sampler=name,
                budget=budget,
                seeds=tuple(seeds),
                curves=tuple(curves),
                final=tuple(c[-1] if c else None for c in curves),
                counts=totals,
                seconds=time.perf_counter() - start,
            )
        )
    return out


def _curve(study: Study, o: Objective) -> tuple[float | None, ...]:
    sign = 1.0 if o.direction == "maximize" else -1.0
    best: float | None = None
    out: list[float | None] = []
    for t in study.trials:
        if t.status == "feasible":
            v = t.objectives[o.name]
            if best is None or sign * v > sign * best:
                best = v
        out.append(best)
    return tuple(out)


__all__ = [
    "DEFAULT_GRID_POINTS",
    "ChoiceParam",
    "Direction",
    "Evaluation",
    "Evaluator",
    "FloatParam",
    "IntParam",
    "InvalidCandidateError",
    "Objective",
    "Param",
    "SamplerComparison",
    "SamplerName",
    "SearchSpace",
    "Status",
    "Study",
    "Trial",
    "classify",
    "compare_samplers",
    "evaluate",
    "run",
]
