"""Warm starts from comparable campaigns, leakage guards and the NO-GO (limen-ml#17)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

import pytest

from limen_ml import fidelity as fi
from limen_ml import warmstart as ws

T0 = datetime(2026, 12, 1, tzinfo=UTC)
IDENTITY = {"space": "s1", "metric": "recall_at_load", "ladder": "l1", "dataset": "d1"}
CANDIDATES = tuple(f"c{i}" for i in range(9))
#: c8 best, c0 worst, in every past campaign and in the target.
QUALITY = {c: i / 10 for i, c in enumerate(CANDIDATES)}
TARGET = ws.Target("new", IDENTITY, T0, CANDIDATES, frozenset({"liguria-2024"}))

LOW = fi.Fidelity("low", ("liguria-2019",), 1.0)
FULL = fi.Fidelity("full", ("liguria-2019", "lombardia-2019"), 4.0)
LADDER = fi.Ladder((LOW, FULL), holdout=frozenset({"liguria-2024"}))


def _record(
    rid: str,
    *,
    days_before: int = 10,
    identity: Mapping[str, str | None] = IDENTITY,
    subsets: frozenset[str] = frozenset({"liguria-2019"}),
    scores: Mapping[str, float | None] | None = None,
    development: bool = True,
) -> ws.CampaignRecord:
    return ws.CampaignRecord(
        rid,
        identity,
        T0 - timedelta(days=days_before),
        subsets,
        dict(QUALITY) if scores is None else scores,
        development=development,
    )


def _history(n: int = 3) -> list[ws.CampaignRecord]:
    return [_record(f"h{i}", days_before=10 + i) for i in range(n)]


def _measure(candidate: str, f: fi.Fidelity) -> Mapping[str, float | None]:
    return dict.fromkeys(f.subsets, QUALITY[candidate])


# --------------------------------------------------------------------------- selection


@pytest.mark.parametrize(
    ("record", "fragment"),
    [
        (_record("new"), "self"),
        (_record("x", development=False), "not a development"),
        (_record("x", identity={**IDENTITY, "dataset": "d2"}), "different identity: dataset"),
        (_record("x", identity={**IDENTITY, "ladder": None}), "unknown identity: ladder"),
        (_record("x", identity={"space": "s1"}), "unknown identity"),
        (_record("x", days_before=0), "after the target starts"),
        (_record("x", days_before=-3), "after the target starts"),
        (
            _record("x", subsets=frozenset({"liguria-2019", "liguria-2024"})),
            "holdout subsets ['liguria-2024']",
        ),
        (_record("x", scores={"c0": 0.1, "zz": 0.9}), "scored 1 of the target's"),
        (_record("x", scores={"c0": 0.1, "c1": None, "c2": float("nan")}), "scored 1"),
    ],
)
def test_a_campaign_that_is_not_comparable_is_left_out_with_its_reason(
    record: ws.CampaignRecord, fragment: str
) -> None:
    s = ws.select(TARGET, [record], min_campaigns=1)
    assert s.comparable == ()
    assert fragment in s.excluded[record.id]
    assert not s.sufficient


def test_two_unknown_identities_are_not_equal() -> None:
    target = ws.Target("new", {**IDENTITY, "dataset": None}, T0, CANDIDATES)
    s = ws.select(target, [_record("x", identity={**IDENTITY, "dataset": None})], min_campaigns=1)
    assert s.excluded == {"x": "unknown identity: dataset"}


def test_match_on_restricts_the_identities_compared() -> None:
    other = _record("x", identity={**IDENTITY, "dataset": "d2"})
    s = ws.select(TARGET, [other], match_on=("space", "metric"), min_campaigns=1)
    assert [r.id for r in s.comparable] == ["x"]
    assert s.match_on == ("space", "metric")


def test_comparable_campaigns_come_in_time_order() -> None:
    s = ws.select(TARGET, _history(3))
    assert [r.id for r in s.comparable] == ["h2", "h1", "h0"]
    assert s.sufficient
    assert s.reason == "3 comparable campaigns (at least 3 required)"


def test_too_few_comparable_campaigns_is_a_no_go() -> None:
    s = ws.select(TARGET, _history(2))
    assert not s.sufficient
    assert s.reason.startswith("insufficient history: 2 comparable")
    with pytest.raises(ws.InsufficientHistoryError, match="insufficient"):
        ws.warm_order(s)
    with pytest.raises(ws.InsufficientHistoryError):
        ws.compare_cold_warm(LADDER, s, _measure, budget=8, seeds=(0,))


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"min_campaigns": 0}, "min_campaigns"),
        ({"min_overlap": 1}, "min_overlap"),
        ({"match_on": ()}, "at least one identity"),
    ],
)
def test_bad_selection_arguments_are_refused(kwargs: dict[str, object], fragment: str) -> None:
    with pytest.raises(ValueError, match=fragment):
        ws.select(TARGET, [], **kwargs)  # type: ignore[arg-type]


def test_duplicate_campaign_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="unique"):
        ws.select(TARGET, [_record("x"), _record("x")])


@pytest.mark.parametrize("candidates", [(), ("a", "a")])
def test_a_target_needs_unique_candidates(candidates: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="unique"):
        ws.Target("t", IDENTITY, T0, candidates)


# --------------------------------------------------------------------------- order


def test_the_warm_order_puts_the_past_best_first() -> None:
    s = ws.select(TARGET, _history())
    assert ws.warm_order(s) == tuple(reversed(CANDIDATES))
    assert ws.warm_order(s, rule="winners_first")[0] == "c8"


def test_minimised_metrics_rank_the_other_way() -> None:
    hist = [
        ws.CampaignRecord(
            f"h{i}", IDENTITY, T0 - timedelta(days=5), frozenset(), dict(QUALITY), "minimize"
        )
        for i in range(3)
    ]
    assert ws.warm_order(ws.select(TARGET, hist))[0] == "c0"


def test_a_never_scored_candidate_sits_at_the_middle_and_ties_keep_the_callers_order() -> None:
    scores: dict[str, float | None] = {"c0": 0.0, "c1": 1.0}
    hist = [_record(f"h{i}", scores=scores) for i in range(3)]
    s = ws.select(TARGET, hist)
    p = ws.prior(s)
    assert p["c1"] == 0.0 and p["c0"] == 1.0 and p["c5"] is None
    assert ws.warm_order(s) == ("c1", *CANDIDATES[2:], "c0")


def test_ties_inside_a_campaign_share_the_average_rank() -> None:
    hist = [_record(f"h{i}", scores={"c0": 0.5, "c1": 0.5, "c2": 0.1}) for i in range(3)]
    p = ws.prior(ws.select(TARGET, hist))
    assert p["c0"] == p["c1"] == 0.25 and p["c2"] == 1.0


def test_winners_first_counts_wins_before_the_mean_rank() -> None:
    a = {"c0": 1.0, "c1": 0.9, "c2": 0.0}  # c0 wins
    b = {"c0": 0.0, "c1": 0.9, "c2": 1.0}  # c2 wins
    c = {"c0": 1.0, "c1": 0.9, "c2": 0.0}  # c0 wins
    hist = [_record("a", scores=a), _record("b", scores=b), _record("c", scores=c)]
    s = ws.select(TARGET, hist)
    assert ws.warm_order(s, rule="winners_first")[:3] == ("c0", "c2", "c1")
    # On the mean rank c2 (2/3) falls behind the never-scored ones (1/2).
    assert ws.warm_order(s) == ("c0", "c1", *CANDIDATES[3:], "c2")


def test_an_unknown_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown rule"):
        ws.warm_order(ws.select(TARGET, _history()), rule="learned")  # type: ignore[arg-type]


def test_the_cold_order_is_halvings_shuffle() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=100, seed=7)
    assert tuple(r.candidate for r in sh.requests()) == ws.cold_order(CANDIDATES, 7)


# --------------------------------------------------------------------------- record


def test_a_record_from_a_finished_halving() -> None:
    sh = fi.SuccessiveHalving(LADDER, CANDIDATES, budget=100, seed=1)
    fails = {"c3"}
    while not sh.done:
        for r in sh.requests():
            f = LADDER.rungs[LADDER.index(r.fidelity)]
            sh.report(
                r.candidate, r.fidelity, None if r.candidate in fails else _measure(r.candidate, f)
            )
    rec = ws.record_from_halving(sh, campaign_id="h", identity=IDENTITY, finished_at=T0)
    assert rec.scores["c3"] is None
    assert rec.scores["c8"] == QUALITY["c8"]
    assert set(rec.scores) == set(CANDIDATES)
    assert rec.subsets == frozenset(FULL.subsets)
    full = ws.record_from_halving(
        sh, campaign_id="h", identity=IDENTITY, finished_at=T0, fidelity="full"
    )
    assert set(full.scores) < set(CANDIDATES)
    with pytest.raises(ValueError, match="unknown fidelity"):
        ws.record_from_halving(sh, campaign_id="h", identity=IDENTITY, finished_at=T0, fidelity="x")


# --------------------------------------------------------------------------- comparison


def test_warm_start_finds_the_best_at_a_budget_where_cold_start_may_not() -> None:
    s = ws.select(TARGET, _history())
    out = ws.compare_cold_warm(LADDER, s, _measure, budget=8, seeds=range(10))
    warm = [r for r in out if r.start == "warm"]
    cold = [r for r in out if r.start == "cold"]
    assert len(warm) == len(cold) == 10
    assert all(r.selected == "c8" and r.evaluations == 2 and r.spent == 8 for r in warm)
    assert any(r.selected != "c8" for r in cold)
    assert all(r.spent == 8 and r.selected_on == "full" for r in cold)


def test_halving_with_a_warm_order_and_the_same_budget() -> None:
    s = ws.select(TARGET, _history())
    out = ws.compare_cold_warm(
        LADDER, s, _measure, budget=6, seeds=(0, 1), strategy="halving", eta=3
    )
    for r in out:
        assert r.spent <= 6 + 1e-9
    assert all(r.selected == "c8" for r in out if r.start == "warm")


def test_a_failing_measure_is_counted_not_hidden() -> None:
    def measure(candidate: str, f: fi.Fidelity) -> Mapping[str, float | None]:
        if candidate == "c8":
            raise RuntimeError("worker lost")
        return _measure(candidate, f)

    s = ws.select(TARGET, _history())
    warm = [
        r
        for r in ws.compare_cold_warm(LADDER, s, measure, budget=8, seeds=(0,))
        if r.start == "warm"
    ]
    assert warm[0].failed == 1 and warm[0].selected == "c7"


def test_the_comparison_refuses_a_ladder_on_the_targets_holdout_and_bad_arguments() -> None:
    s = ws.select(TARGET, _history())
    leaky = fi.Ladder((fi.Fidelity("x", ("liguria-2024",), 1.0),))
    with pytest.raises(fi.HoldoutExposedError):
        ws.compare_cold_warm(leaky, s, _measure, budget=8, seeds=(0,))
    with pytest.raises(ValueError, match="cannot afford"):
        ws.compare_cold_warm(LADDER, s, _measure, budget=1, seeds=(0,))
    with pytest.raises(ValueError, match="unknown strategy"):
        ws.compare_cold_warm(LADDER, s, _measure, budget=8, seeds=(0,), strategy="tpe")  # type: ignore[arg-type]
