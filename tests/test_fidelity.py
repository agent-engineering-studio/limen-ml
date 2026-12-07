"""Multi-fidelity selection: ladder, halving, budget, stops, ranks (limen-ml#15)."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from limen_ml import fidelity as fi

LOW = fi.Fidelity("low", ("puglia-autumn",), 1.0)
MID = fi.Fidelity("mid", ("puglia-autumn", "liguria-autumn"), 3.0)
FULL = fi.Fidelity("full", ("puglia-autumn", "liguria-autumn", "sicilia-winter"), 9.0)
LADDER = fi.Ladder((LOW, MID, FULL), holdout=frozenset({"puglia-2026"}))
CANDIDATES = tuple(f"c{i}" for i in range(9))
#: The true quality of each candidate: c8 best, c0 worst.
QUALITY = {c: i / 10 for i, c in enumerate(CANDIDATES)}


def _measure(candidate: str, f: fi.Fidelity) -> Mapping[str, float | None]:
    return dict.fromkeys(f.subsets, QUALITY[candidate])


def _drive(sh: fi.SuccessiveHalving) -> None:
    while not sh.done:
        for r in sh.requests():
            f = LADDER.rungs[LADDER.index(r.fidelity)]
            sh.report(r.candidate, r.fidelity, _measure(r.candidate, f))


# --------------------------------------------------------------------------- ladder


def test_a_fidelity_touching_the_holdout_is_refused() -> None:
    with pytest.raises(fi.HoldoutExposedError, match="puglia-2026"):
        fi.Ladder((fi.Fidelity("low", ("puglia-2026",), 1.0),), holdout=frozenset({"puglia-2026"}))


@pytest.mark.parametrize(
    ("rungs", "fragment"),
    [
        ((), "at least one"),
        ((LOW, fi.Fidelity("low", ("x",), 2.0)), "unique"),
        ((fi.Fidelity("a", (), 1.0),), "non-empty"),
        ((LOW, fi.Fidelity("b", ("puglia-autumn",), 1.0)), "increasing"),
        ((fi.Fidelity("a", ("x",), float("nan")),), "finite"),
        ((LOW, fi.Fidelity("b", ("other",), 2.0)), "every subset"),
    ],
)
def test_an_ill_formed_ladder_is_refused(rungs: tuple[fi.Fidelity, ...], fragment: str) -> None:
    with pytest.raises(ValueError, match=fragment):
        fi.Ladder(rungs)


def test_the_ladder_version_follows_its_content() -> None:
    assert fi.Ladder((LOW, MID, FULL), frozenset({"puglia-2026"})).version == LADDER.version
    assert fi.Ladder((LOW, MID, FULL)).version != LADDER.version


def test_the_plan_fits_the_budget_and_shrinks_the_bottom_first() -> None:
    assert fi.plan(LADDER, 9, eta=3, budget=100) == [9, 3, 1]  # 9 + 9 + 9 = 27
    assert fi.plan(LADDER, 9, eta=3, budget=20) == [5, 1, 1]  # 5 + 3 + 9 = 17
    with pytest.raises(ValueError, match="cannot carry"):
        fi.plan(LADDER, 9, eta=3, budget=12)
    with pytest.raises(ValueError, match="eta"):
        fi.plan(LADDER, 9, eta=1, budget=100)


# --------------------------------------------------------------------------- halving


def test_halving_finds_the_best_and_says_why_each_other_stopped() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=1)
    _drive(sh)
    assert sh.selected() == ("c8", FULL)
    assert sh.spent == 27
    stops = sh.stops()
    assert {c for c, s in stops.items() if s.reason == "pruned" and s.fidelity == "low"} == {
        f"c{i}" for i in range(6)
    }
    assert stops["c6"].reason == "pruned" and stops["c6"].fidelity == "mid"
    assert stops["c0"].detail == "rank 9 of 9"


def test_requests_come_rung_by_rung_in_priority_order() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=1)
    first = sh.requests()
    assert [r.priority for r in first] == list(range(9))
    assert {r.fidelity for r in first} == {"low"} and all(r.cost == 1.0 for r in first)
    for r in first[:4]:
        sh.report(r.candidate, "low", _measure(r.candidate, LOW))
    assert [r.candidate for r in sh.requests()] == [r.candidate for r in first[4:]]
    for r in first[4:]:
        sh.report(r.candidate, "low", _measure(r.candidate, LOW))
    nxt = sh.requests()
    assert [r.candidate for r in nxt] == ["c8", "c7", "c6"]
    assert {r.fidelity for r in nxt} == {"mid"}


def test_the_same_seed_gives_the_same_selection_and_order() -> None:
    a = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=20, seed=7)
    b = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=20, seed=7)
    assert a.requests() == b.requests()
    _drive(a)
    _drive(b)
    assert a.stops() == b.stops()
    other = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=20, seed=8)
    assert [r.candidate for r in other.requests()] != [r.candidate for r in a.requests()]


def test_candidates_the_budget_cannot_reach_are_not_scheduled() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=20, seed=1)
    assert sh.planned() == [5, 1, 1]
    skipped = [c for c, s in sh.stops().items() if s.reason == "not_scheduled"]
    assert len(skipped) == 4
    assert all(r.candidate not in skipped for r in sh.requests())


def test_a_failed_run_takes_no_promotion_slot() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=1)
    for r in sh.requests():
        if r.candidate == "c8":
            sh.report("c8", "low", None, reason="worker died")
        else:
            sh.report(r.candidate, "low", _measure(r.candidate, LOW))
    assert [r.candidate for r in sh.requests()] == ["c7", "c6", "c5"]
    assert sh.stops()["c8"] == fi.Stop("failed", "low", "worker died")


def test_an_unmeasured_subset_is_not_a_zero() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=1)
    for r in sh.requests():
        sh.report(r.candidate, "low", _measure(r.candidate, LOW))
    for r in sh.requests():
        values = _measure(r.candidate, MID)
        if r.candidate == "c8":
            values = {**values, "liguria-autumn": None}
        sh.report(r.candidate, "mid", values)
    stop = sh.stops()["c8"]
    assert stop.reason == "not_evaluable" and stop.detail == "not measured: liguria-autumn"
    assert "c8" not in sh.scores("mid")
    _drive(sh)
    assert sh.selected() == ("c7", FULL)


def test_a_non_finite_value_fails_the_evaluation() -> None:
    sh = fi.SuccessiveHalving(fi.Ladder((LOW,)), ("a", "b"), budget=2, seed=0)
    sh.report("a", "low", {"puglia-autumn": float("inf")})
    sh.report("b", "low", {"puglia-autumn": 0.1})
    assert sh.stops()["a"].reason == "failed"
    assert sh.selected() == ("b", LOW)


def test_nothing_measurable_selects_nothing() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES[:3], budget=27, seed=0)
    for r in sh.requests():
        sh.report(r.candidate, "low", None)
    assert sh.done and sh.selected() is None
    assert {s.reason for s in sh.stops().values()} == {"failed"}


def test_a_measurement_on_other_subsets_is_incomparable() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=1)
    c = sh.requests()[0].candidate
    with pytest.raises(fi.IncomparableFidelityError):
        sh.report(c, "low", {"liguria-autumn": 0.5})
    with pytest.raises(ValueError, match="not due"):
        sh.report(c, "mid", _measure(c, MID))
    sh.report(c, "low", _measure(c, LOW))
    with pytest.raises(ValueError, match="already reported"):
        sh.report(c, "low", _measure(c, LOW))
    with pytest.raises(ValueError, match="cost"):
        sh.report(sh.requests()[0].candidate, "low", _measure(c, LOW), cost=-1)
    with pytest.raises(ValueError, match="unknown fidelity"):
        sh.scores("nope")


def test_ties_go_to_the_worse_subset_then_to_the_seed_and_say_so() -> None:
    two = fi.Ladder((LOW, MID))
    sh = fi.SuccessiveHalving(two, ("a", "b", "c"), budget=6, seed=3)
    for r in sh.requests():
        sh.report(r.candidate, "low", {"puglia-autumn": 0.5})
    (promoted,) = sh.requests()
    pruned = [s for s in sh.stops().values() if s.reason == "pruned"]
    assert len(pruned) == 2
    assert all(f"tied with {promoted.candidate}" in (s.detail or "") for s in pruned)
    again = fi.SuccessiveHalving(two, ("a", "b", "c"), budget=6, seed=3)
    for r in again.requests():
        again.report(r.candidate, "low", {"puglia-autumn": 0.5})
    assert again.requests() == [promoted]


def test_worst_aggregate_protects_a_minority_subset() -> None:
    two = fi.Ladder((MID, FULL))
    # "avg" shines on the majority and fails the minority; "even" is fair.
    values = {
        "avg": {"puglia-autumn": 0.9, "liguria-autumn": 0.1},
        "even": {"puglia-autumn": 0.45, "liguria-autumn": 0.45},
        "low": {"puglia-autumn": 0.2, "liguria-autumn": 0.2},
    }
    winners = {}
    for agg in ("mean", "worst"):
        sh = fi.SuccessiveHalving(two, tuple(values), budget=18, seed=0, aggregate=agg)
        for r in sh.requests():
            sh.report(r.candidate, "mid", values[r.candidate])
        winners[agg] = sh.requests()[0].candidate
    assert winners == {"mean": "avg", "worst": "even"}


def test_minimize_ranks_the_other_way() -> None:
    sh = fi.SuccessiveHalving(
        fi.Ladder((LOW,)), ("a", "b"), budget=2, seed=0, direction="minimize", aggregate="worst"
    )
    sh.report("a", "low", {"puglia-autumn": 0.3})
    sh.report("b", "low", {"puglia-autumn": 0.1})
    assert sh.selected() == ("b", LOW)
    assert sh.scores("low") == {"a": 0.3, "b": 0.1}


def test_real_costs_above_nominal_shrink_the_next_rung() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=1)
    for r in sh.requests():
        sh.report(r.candidate, "low", _measure(r.candidate, LOW), cost=1.5)
    # 13.5 spent, 13.5 left: 3 at mid (9) + 1 at full (9) no longer fit, 1 + 1 do.
    assert [r.candidate for r in sh.requests()] == ["c8"]
    assert sh.planned() == [9, 1, 1]


def test_budget_exhausted_selects_on_the_rung_reached_and_says_so() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=1)
    for r in sh.requests():
        sh.report(r.candidate, "low", _measure(r.candidate, LOW), cost=2.5)
    assert sh.done
    assert sh.selected() == ("c8", LOW)
    stops = sh.stops()
    assert stops["c8"].detail == "budget exhausted before mid"
    assert stops["c7"].reason == "budget_exhausted"
    assert sh.remaining == 4.5  # less than mid + full (12)


def test_duplicate_candidates_are_refused() -> None:
    with pytest.raises(ValueError, match="unique"):
        fi.SuccessiveHalving(LADDER, ("a", "a"), budget=27, seed=0)


# --------------------------------------------------------------------------- state


def test_a_saved_selection_resumes_where_it_stopped() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=27, seed=4, aggregate="worst")
    for r in sh.requests():
        sh.report(r.candidate, "low", None if r.candidate == "c2" else _measure(r.candidate, LOW))
    state = json.loads(json.dumps(sh.state()))
    again = fi.SuccessiveHalving.resume(LADDER, state)
    assert again.requests() == sh.requests()
    assert again.stops() == sh.stops()
    _drive(sh)
    _drive(again)
    assert again.selected() == sh.selected()
    with pytest.raises(ValueError, match="ladder changed"):
        fi.SuccessiveHalving.resume(fi.Ladder((LOW, MID, FULL)), state)


# --------------------------------------------------------------------------- ranks


def test_rank_stability_is_spearman_and_none_when_too_few() -> None:
    low = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    assert fi.rank_stability(low, low) == pytest.approx(1.0)
    assert fi.rank_stability(low, {k: -v for k, v in low.items()}) == pytest.approx(-1.0)
    assert fi.rank_stability(low, {"a": 1.0, "b": 2.0}) is None
    assert fi.rank_stability(low, dict.fromkeys(low, 0.5)) is None
    assert fi.rank_stability(low, low, direction="minimize") == pytest.approx(1.0)
    tied = fi.rank_stability({"a": 1.0, "b": 1.0, "c": 2.0}, {"a": 1.0, "b": 2.0, "c": 3.0})
    assert tied == pytest.approx(0.866, abs=1e-3)


def test_subset_stability_shows_a_minority_the_low_rung_misses() -> None:
    low = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    full = {c: {"majority": v, "minority": 1 - v} for c, v in low.items()}
    out = fi.subset_rank_stability(low, full)
    assert out["majority"] == pytest.approx(1.0)
    assert out["minority"] == pytest.approx(-1.0)


# --------------------------------------------------------------------------- comparison


def test_the_comparison_spends_the_same_budget_on_every_strategy() -> None:
    def measure(candidate: str, f: fi.Fidelity) -> Mapping[str, float | None]:
        if candidate == "c3" and f.name == "full":
            raise RuntimeError("out of memory")
        return _measure(candidate, f)

    out = fi.compare_at_same_cost(LADDER, CANDIDATES, measure, budget=27, seeds=(0, 1))
    assert [r.strategy for r in out] == ["halving", "full", "random"] * 2
    for r in out:
        assert r.spent <= 27
    halving = [r for r in out if r.strategy == "halving"]
    assert all(r.selected == "c8" and r.selected_on == "full" for r in halving)
    assert halving[0].evaluations == {"low": 9, "mid": 3, "full": 1}
    full = [r for r in out if r.strategy == "full"]
    # 27 buys three full evaluations: c0, c1, c2 in the caller's order.
    assert all(r.selected == "c2" and r.evaluations == {"full": 3} for r in full)
    with pytest.raises(ValueError, match="cannot"):
        fi.compare_at_same_cost(LADDER, CANDIDATES, measure, budget=5, seeds=(0,))


def test_a_raising_measure_is_counted_as_failed() -> None:
    def measure(candidate: str, f: fi.Fidelity) -> Mapping[str, float | None]:
        raise RuntimeError("boom")

    out = fi.compare_at_same_cost(
        fi.Ladder((LOW, FULL)), CANDIDATES[:2], measure, budget=20, seeds=(0,)
    )
    assert all(r.selected is None for r in out)
    assert out[0].failed == 2


# --------------------------------------------------------------------------- review


def test_the_version_does_not_care_whether_a_cost_is_written_as_int() -> None:
    assert fi.Ladder((fi.Fidelity("a", ("x",), 1),)).version == (
        fi.Ladder((fi.Fidelity("a", ("x",), 1.0),)).version
    )


def test_a_non_finite_value_keeps_the_state_strict_json() -> None:
    sh = fi.SuccessiveHalving(fi.Ladder((LOW, MID)), ("a", "b"), budget=6, seed=0)
    sh.report("a", "low", {"puglia-autumn": float("nan")})
    assert sh.stops()["a"].detail == "non-finite value: puglia-autumn"
    state = json.loads(json.dumps(sh.state(), allow_nan=False))
    again = fi.SuccessiveHalving.resume(fi.Ladder((LOW, MID)), state)
    assert again.stops() == sh.stops()


def test_fractional_costs_fit_their_budget_exactly() -> None:
    small = fi.Ladder((fi.Fidelity("a", ("x",), 0.1), fi.Fidelity("b", ("x", "y"), 0.3)))
    assert fi.plan(small, 3, eta=3, budget=0.6) == [3, 1]
    tenths = fi.Ladder((fi.Fidelity("a", ("x",), 0.05), fi.Fidelity("b", ("x",), 0.1)))
    out = fi.compare_at_same_cost(
        tenths,
        tuple("abcdefghij"),
        lambda c, f: dict.fromkeys(f.subsets, 0.5),
        budget=0.3,
        seeds=(0,),
    )
    assert out[1].evaluations == {"b": 3}


def test_full_breaks_ties_in_the_callers_order() -> None:
    out = fi.compare_at_same_cost(
        fi.Ladder((LOW, FULL)),
        CANDIDATES[:5],
        lambda c, f: dict.fromkeys(f.subsets, 1.0),
        budget=45,
        seeds=(0,),
    )
    assert out[1].strategy == "full" and out[1].selected == "c0"


def test_a_failure_on_every_promoted_candidate_selects_nothing() -> None:
    two = fi.Ladder((LOW, MID))
    sh = fi.SuccessiveHalving(two, ("x", "y", "z"), budget=6, seed=0)
    for r in sh.requests():
        sh.report(r.candidate, "low", {"puglia-autumn": 0.5})
    (r,) = sh.requests()
    sh.report(r.candidate, "mid", None)
    assert sh.done and sh.selected() is None
    assert sh.stops()[r.candidate].reason == "failed"
