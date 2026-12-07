"""Constrained search: space, outcomes, samplers, Pareto, resume (limen-ml#12)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping

import pytest

from limen_ml import optimize as op

SPACE = op.SearchSpace(
    (
        op.FloatParam("threshold", 0.0, 1.0, grid_points=5),
        op.IntParam("window_days", 1, 3),
        op.ChoiceParam("rule", ("max", "mean")),
    )
)
RECALL = (op.Objective("recall"),)


def _evaluator(candidate: Mapping[str, op.Value]) -> op.Evaluation:
    """A deterministic toy: lower thresholds catch more but load more."""
    t = float(candidate["threshold"])
    w = int(candidate["window_days"])  # type: ignore[arg-type]
    bonus = 0.05 if candidate["rule"] == "max" else 0.0
    recall = min(1.0, (1.0 - t) * 0.8 + 0.05 * w + bonus)
    load = (1.0 - t) * 0.2 + 0.01 * w
    return op.Evaluation(
        objectives={"recall": recall, "load": load},
        constraints={"load_ceiling": load <= 0.10},
    )


# --------------------------------------------------------------------------- space


def test_the_space_version_is_stable_and_changes_with_the_space() -> None:
    again = op.SearchSpace(tuple(SPACE.params))
    assert again.version == SPACE.version
    other = op.SearchSpace((op.FloatParam("threshold", 0.0, 0.9), *SPACE.params[1:]))
    assert other.version != SPACE.version


@pytest.mark.parametrize(
    ("candidate", "fragment"),
    [
        ({"threshold": 0.5, "window_days": 1}, "missing"),
        ({"threshold": 0.5, "window_days": 1, "rule": "max", "x": 1}, "not in the space"),
        ({"threshold": 1.5, "window_days": 1, "rule": "max"}, "outside"),
        ({"threshold": math.nan, "window_days": 1, "rule": "max"}, "outside"),
        ({"threshold": math.inf, "window_days": 1, "rule": "max"}, "outside"),
        ({"threshold": "0.5", "window_days": 1, "rule": "max"}, "not a number"),
        ({"threshold": 0.5, "window_days": 1.0, "rule": "max"}, "not an integer"),
        ({"threshold": 0.5, "window_days": True, "rule": "max"}, "not an integer"),
        ({"threshold": 0.5, "window_days": 4, "rule": "max"}, "not on the grid"),
        ({"threshold": 0.5, "window_days": 1, "rule": "median"}, "not among"),
    ],
)
def test_invalid_candidates_are_refused(candidate: dict[str, object], fragment: str) -> None:
    with pytest.raises(op.InvalidCandidateError, match=fragment):
        SPACE.validate(candidate)


def test_a_bool_does_not_pass_for_an_int_choice() -> None:
    p = op.ChoiceParam("k", (1, 2))
    with pytest.raises(op.InvalidCandidateError):
        p.check(True)


def test_bad_parameter_declarations_are_refused() -> None:
    with pytest.raises(ValueError):
        op.FloatParam("x", 1.0, 1.0)
    with pytest.raises(ValueError):
        op.FloatParam("x", 0.0, 1.0, log=True)
    with pytest.raises(ValueError):
        op.IntParam("x", 0, 5, step=2)
    with pytest.raises(ValueError):
        op.ChoiceParam("x", ("a",))
    with pytest.raises(ValueError):
        op.SearchSpace(())


# --------------------------------------------------------------------------- outcomes


def test_a_violation_wins_over_a_missing_measure() -> None:
    e = op.Evaluation({"recall": 0.9}, {"load": False, "coverage": None})
    assert op.classify(e, RECALL)[0] == "infeasible"


def test_a_missing_measure_is_not_a_zero_and_not_a_pass() -> None:
    status, reason = op.classify(op.Evaluation({"recall": 0.0}, {"coverage": None}), RECALL)
    assert status == "not_evaluable" and reason is not None and "coverage" in reason
    assert op.classify(op.Evaluation({}, {}), RECALL)[0] == "not_evaluable"


def test_no_positives_is_not_evaluable_when_the_caller_says_so() -> None:
    e = op.Evaluation({}, {"has_events": None}, reason="no events in calibration")
    assert op.classify(e, RECALL) == ("not_evaluable", "no events in calibration")


def test_a_non_finite_objective_is_a_failure() -> None:
    assert op.classify(op.Evaluation({"recall": math.nan}), RECALL)[0] == "failed"


def test_a_raising_evaluator_is_a_failed_trial_not_a_crash() -> None:
    def boom(_c: Mapping[str, op.Value]) -> op.Evaluation:
        raise RuntimeError("disk full")

    study = op.run(op.Study(SPACE, RECALL, "random", 1), boom, 3)
    assert [t.status for t in study.trials] == ["failed"] * 3
    assert study.trials[0].reason == "RuntimeError: disk full"
    assert study.best() is None and study.pareto() == []


def test_an_invalid_candidate_from_outside_is_recorded_as_failed() -> None:
    study = op.Study(SPACE, RECALL, "random", 1)
    t = op.evaluate(study, {"threshold": 2.0, "window_days": 1, "rule": "max"}, _evaluator)
    assert t.status == "failed" and t.reason is not None and t.reason.startswith("invalid")


def test_an_unknown_sampler_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown sampler"):
        op.Study(SPACE, RECALL, "Random", 0)  # type: ignore[arg-type]  # the point of the test


def test_no_objective_is_refused() -> None:
    with pytest.raises(ValueError):
        op.Study(SPACE, (), "grid", 0)
    with pytest.raises(ValueError):
        op.Study(SPACE, RECALL, "nsga2", 0)


# --------------------------------------------------------------------------- samplers


def test_the_grid_is_exhaustive_and_stops_at_its_size() -> None:
    assert SPACE.grid_size() == 5 * 3 * 2
    study = op.run(op.Study(SPACE, RECALL, "grid", 0), _evaluator, 100)
    assert len(study.trials) == 30
    assert len({json.dumps(dict(t.candidate), sort_keys=True) for t in study.trials}) == 30


@pytest.mark.parametrize("sampler", ["grid", "random", "tpe"])
def test_the_same_seed_gives_the_same_trials(sampler: op.SamplerName) -> None:
    a = op.run(op.Study(SPACE, RECALL, sampler, 7), _evaluator, 15)
    b = op.run(op.Study(SPACE, RECALL, sampler, 7), _evaluator, 15)
    assert [t.candidate for t in a.trials] == [t.candidate for t in b.trials]
    assert all(SPACE.validate(t.candidate) == t.candidate for t in a.trials)


def test_the_best_is_feasible_and_ties_go_to_the_earliest() -> None:
    study = op.run(op.Study(SPACE, RECALL, "grid", 0), _evaluator, 100)
    best = study.best()
    assert best is not None and best.status == "feasible"
    assert best.objectives["load"] <= 0.10
    top = best.objectives["recall"]
    ties = [t for t in study.feasible() if t.objectives["recall"] == top]
    assert best.number == min(t.number for t in ties)


def test_tpe_learns_from_infeasible_trials() -> None:
    study = op.run(op.Study(SPACE, RECALL, "tpe", 3), _evaluator, 40)
    counts = study.counts()
    assert counts["infeasible"] > 0 and counts["feasible"] > 0
    assert sum(counts.values()) == 40


# --------------------------------------------------------------------------- pareto


def test_the_pareto_front_keeps_non_dominated_and_equal_trials() -> None:
    objectives = (op.Objective("recall"), op.Objective("load", "minimize"))
    study = op.Study(SPACE, objectives, "grid", 0)

    def fixed(values: dict[str, float]) -> op.Evaluator:
        return lambda _c: op.Evaluation(values, {"ok": True})

    cand = {"threshold": 0.5, "window_days": 1, "rule": "max"}
    op.evaluate(study, cand, fixed({"recall": 0.8, "load": 0.10}))  # 0: front
    op.evaluate(study, cand, fixed({"recall": 0.6, "load": 0.05}))  # 1: front
    op.evaluate(study, cand, fixed({"recall": 0.6, "load": 0.08}))  # 2: dominated by 1
    op.evaluate(study, cand, fixed({"recall": 0.8, "load": 0.10}))  # 3: equal to 0
    op.evaluate(study, cand, lambda _c: op.Evaluation({"recall": 0.99, "load": 0.0}, {"ok": False}))
    assert [t.number for t in study.pareto()] == [0, 1, 3]


def test_nsga2_runs_on_two_objectives() -> None:
    objectives = (op.Objective("recall"), op.Objective("load", "minimize"))
    study = op.run(op.Study(SPACE, objectives, "nsga2", 5), _evaluator, 20)
    assert len(study.trials) == 20 and study.pareto()


# --------------------------------------------------------------------------- resume


@pytest.mark.parametrize("sampler", ["grid", "random"])
def test_a_resumed_study_continues_where_it_stopped(sampler: op.SamplerName) -> None:
    whole = op.run(op.Study(SPACE, RECALL, sampler, 11), _evaluator, 12)
    half = op.run(op.Study(SPACE, RECALL, sampler, 11), _evaluator, 6)
    state = json.loads(json.dumps(half.state()))
    resumed = op.run(op.Study.resume(SPACE, RECALL, state), _evaluator, 6)
    assert [t.candidate for t in resumed.trials] == [t.candidate for t in whole.trials]


def test_a_resumed_tpe_study_is_deterministic_given_its_history() -> None:
    half = op.run(op.Study(SPACE, RECALL, "tpe", 11), _evaluator, 8)
    state = json.loads(json.dumps(half.state()))
    a = op.run(op.Study.resume(SPACE, RECALL, state), _evaluator, 5)
    b = op.run(op.Study.resume(SPACE, RECALL, state), _evaluator, 5)
    assert [t.candidate for t in a.trials] == [t.candidate for t in b.trials]
    assert len(a.trials) == 13


def test_resume_refuses_a_changed_space_or_objective() -> None:
    state = op.run(op.Study(SPACE, RECALL, "random", 1), _evaluator, 2).state()
    other = op.SearchSpace((op.FloatParam("threshold", 0.0, 0.5), *SPACE.params[1:]))
    with pytest.raises(ValueError, match="space"):
        op.Study.resume(other, RECALL, state)
    with pytest.raises(ValueError, match="objectives"):
        op.Study.resume(SPACE, (op.Objective("recall", "minimize"),), state)


# --------------------------------------------------------------------------- comparison


def test_samplers_compare_at_the_same_budget() -> None:
    res = op.compare_samplers(SPACE, RECALL, _evaluator, budget=10, seeds=(1, 2, 3))
    assert [r.sampler for r in res] == ["grid", "random", "tpe"]
    for r in res:
        assert len(r.curves) == 3 and all(len(c) == 10 for c in r.curves)
        for c in r.curves:
            seen = [v for v in c if v is not None]
            assert seen == sorted(seen)
    assert all(sum(r.counts.values()) == 30 for r in res)
