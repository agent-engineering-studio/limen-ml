"""Historical analogues and reusable explanations (#16): no leakage, no zero for absent."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from limen_ml import analogues as an

T0 = datetime(2024, 10, 1, 12, tzinfo=UTC)
NAMES = ("rain", "slope")


def _day(d: int) -> datetime:
    return T0 + timedelta(days=d)


def _index(
    x: Any,
    days: list[int],
    episodes: Sequence[str | None],
    labels: list[int],
    held_out: list[bool] | None = None,
    **kw: Any,
) -> an.AnalogueIndex:
    x = np.asarray(x, dtype=float)
    held = held_out or [False] * len(days)
    scaler = an.Scaler.fit(x, NAMES, rows=~np.asarray(held))
    return an.AnalogueIndex(
        x,
        feature_names=NAMES,
        available_at=[_day(d) for d in days],
        episodes=episodes,
        labels=labels,
        held_out=held,
        scaler=scaler,
        **kw,
    )


# --------------------------------------------------------------------------- scaling


def test_scaler_is_fitted_on_development_rows_only() -> None:
    x = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [1000.0, 0.0]])
    s = an.Scaler.fit(x, NAMES, rows=[True, True, True, False])
    assert s.center[0] == 2.0 and s.n_fit == 3
    assert s.scale[1] == 1.0  # a constant feature compares as equal or not
    full = an.Scaler.fit(x, NAMES, rows=[True] * 4)
    assert full.center[0] != s.center[0]


def test_scaler_keeps_nan_and_a_column_never_measured() -> None:
    x = np.array([[1.0, math.nan], [3.0, math.nan], [5.0, math.nan]])
    s = an.Scaler.fit(x, NAMES, rows=[True] * 3)
    assert math.isnan(s.center[1])
    z = s.transform(np.array([[3.0, 7.0], [math.inf, 1.0]]))
    assert z[0, 0] == 0.0 and np.isnan(z[0, 1]) and np.isnan(z[1, 0])


def test_scaler_refuses_no_development_row_and_wrong_shape() -> None:
    with pytest.raises(ValueError, match="development"):
        an.Scaler.fit(np.ones((2, 2)), NAMES, rows=[False, False])
    with pytest.raises(ValueError, match="column"):
        an.Scaler.fit(np.ones((2, 3)), NAMES, rows=[True, True])
    s = an.Scaler.fit(np.ones((2, 2)), NAMES, rows=[True, True])
    with pytest.raises(ValueError, match="column"):
        s.transform(np.ones((1, 3)))


# --------------------------------------------------------------------------- leakage rules


def test_strict_availability_and_embargo() -> None:
    idx = _index([[1, 1], [1, 1], [1, 1]], [0, 5, 10], ["a", "b", "c"], [1, 1, 1])
    a = idx.query([1, 1], at=_day(10))
    assert [n.key for n in a.neighbours] == ["1", "0"]  # day 10 is not strictly before
    assert a.exclusions.not_before_cutoff == 1
    b = idx.query([1, 1], at=_day(10), embargo=timedelta(days=5))
    assert [n.key for n in b.neighbours] == ["0"] and b.cutoff == _day(5)


def test_an_open_episode_leaves_entirely() -> None:
    # Episode "storm" has a row before and one after the cutoff: both go.
    idx = _index([[1, 1], [1, 1], [1, 1]], [0, 3, 8], ["old", "storm", "storm"], [1, 1, 1])
    a = idx.query([1, 1], at=_day(5))
    assert [n.episode for n in a.neighbours] == ["old"]
    assert a.exclusions.open_episode == 1 and a.exclusions.episodes == ["storm"]


def test_the_query_episode_and_named_episodes_leave() -> None:
    idx = _index([[1, 1], [1, 1], [1, 1]], [0, 1, 2], ["a", "b", "c"], [1, 0, 1])
    a = idx.query([1, 1], at=_day(9), episode="a", exclude_episodes=("c",))
    assert [n.episode for n in a.neighbours] == ["b"]
    assert a.exclusions.excluded_episode == 2 and a.exclusions.episodes == ["a", "c"]


def test_held_out_rows_are_never_candidates_nor_in_the_scaling() -> None:
    x = [[1, 1], [2, 1], [1000, 1]]
    idx = _index(x, [0, 1, 2], ["a", "b", "c"], [1, 1, 1], held_out=[False, False, True])
    assert idx.held_out_dropped == 1 and len(idx) == 2
    assert idx.scaler.n_fit == 2
    a = idx.query([1000, 1], at=_day(9), k=5)
    assert {n.key for n in a.neighbours} == {"0", "1"}


def test_one_row_per_episode_and_ties_to_the_most_recent() -> None:
    idx = _index([[1, 1], [1, 1], [1, 1], [5, 1]], [0, 1, 2, 3], ["a", "a", "b", "c"], [1, 1, 0, 1])
    a = idx.query([1, 1], at=_day(9), k=3)
    assert [n.key for n in a.neighbours] == ["2", "1", "3"]
    assert a.exclusions.same_episode_duplicate == 1
    many = _index([[1, 1], [1, 1]], [0, 1], ["a", "a"], [1, 1], per_episode=False)
    assert len(many.query([1, 1], at=_day(9)).neighbours) == 2


def test_rows_with_no_episode_are_distinct() -> None:
    idx = _index([[1, 1], [1, 1]], [0, 1], [None, None], [0, 0])
    a = idx.query([1, 1], at=_day(9))
    assert len(a.neighbours) == 2 and a.exclusions.episodes == []


def test_the_answer_does_not_depend_on_row_order() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 2))
    days = list(range(40))
    eps = [f"e{i // 2}" for i in range(40)]
    labels = [int(i % 3 == 0) for i in range(40)]
    keys = [f"k{i}" for i in range(40)]
    perm = rng.permutation(40)
    a = _index(x, days, eps, labels, keys=keys).query(x[0], at=_day(50), k=6)
    b = _index(
        x[perm],
        [days[i] for i in perm],
        [eps[i] for i in perm],
        [labels[i] for i in perm],
        keys=[keys[i] for i in perm],
    ).query(x[0], at=_day(50), k=6)
    assert [n.key for n in a.neighbours] == [n.key for n in b.neighbours]


# --------------------------------------------------------------------------- distance and missingness


def test_missing_features_leave_the_distance_and_are_reported() -> None:
    idx = _index([[1, math.nan], [1, 1], [0, 0]], [0, 1, 2], ["a", "b", "c"], [1, 0, 0])
    a = idx.query([1, 5], at=_day(9), k=3)
    first = next(n for n in a.neighbours if n.key == "0")
    assert first.missing == ("slope",) and set(first.terms) == {"rain"}
    assert first.coverage == 0.5 and first.distance == 0.0
    assert all(0.0 <= v <= 1.0 for n in a.neighbours for v in n.terms.values())


def test_low_coverage_is_excluded_not_counted_as_near() -> None:
    idx = _index([[1, math.nan], [9, 9]], [0, 1], ["a", "b"], [1, 0], min_coverage=0.75)
    a = idx.query([1, 1], at=_day(9))
    assert [n.key for n in a.neighbours] == ["1"] and a.exclusions.low_coverage == 1


def test_weights_and_clip() -> None:
    x = [[0, 0], [1, 10], [10, 1]]
    idx = _index(x, [0, 1, 2], ["a", "b", "c"], [0, 0, 0], weights={"rain": 1.0, "slope": 0.0})
    a = idx.query([1, 0], at=_day(9), k=1)
    assert a.neighbours[0].key == "1"
    with pytest.raises(ValueError, match="unknown"):
        _index(x, [0, 1, 2], ["a", "b", "c"], [0, 0, 0], weights={"x": 1.0})
    with pytest.raises(ValueError, match="weights"):
        _index(x, [0, 1, 2], ["a", "b", "c"], [0, 0, 0], weights={"rain": 0.0})
    with pytest.raises(ValueError, match="clip"):
        _index(x, [0, 1, 2], ["a", "b", "c"], [0, 0, 0], clip=0.0)
    with pytest.raises(ValueError, match="min_coverage"):
        _index(x, [0, 1, 2], ["a", "b", "c"], [0, 0, 0], min_coverage=1.5)


def test_bad_inputs_are_refused() -> None:
    x = np.ones((2, 2))
    s = an.Scaler.fit(x, NAMES, rows=[True, True])
    base: dict[str, Any] = {
        "feature_names": NAMES,
        "available_at": [_day(0), _day(1)],
        "episodes": ["a", "b"],
        "labels": [0, 1],
        "held_out": [False, False],
        "scaler": s,
    }
    with pytest.raises(ValueError, match="time zone"):
        an.AnalogueIndex(x, **{**base, "available_at": [datetime(2024, 1, 1)] * 2})
    with pytest.raises(ValueError, match="labels"):
        an.AnalogueIndex(x, **{**base, "labels": [0, 2]})
    with pytest.raises(ValueError, match="other features"):
        an.AnalogueIndex(x, **{**base, "feature_names": ("a", "b")})
    with pytest.raises(ValueError, match="one entry per row"):
        an.AnalogueIndex(x, **{**base, "episodes": ["a"]})
    with pytest.raises(ValueError, match="held_out"):
        an.AnalogueIndex(x, **{**base, "held_out": [False]})
    with pytest.raises(ValueError, match="keys"):
        an.AnalogueIndex(x, **{**base, "keys": ["a"]})
    with pytest.raises(ValueError, match="column"):
        an.AnalogueIndex(np.ones((2, 3)), **base)
    idx = an.AnalogueIndex(x, **base)
    with pytest.raises(ValueError, match="k must"):
        idx.query([1, 1], at=_day(5), k=0)


# --------------------------------------------------------------------------- event share and score


def test_event_share_and_interval() -> None:
    idx = _index([[1, 1]] * 4, [0, 1, 2, 3], ["a", "b", "c", "d"], [1, 1, 0, 0])
    a = idx.query([1, 1], at=_day(9), k=4)
    assert a.events == 2 and a.event_share() == 0.5
    lo, hi = a.share_interval() or (0, 0)
    assert 0 < lo < 0.5 < hi < 1
    empty = idx.query([1, 1], at=_day(-1))
    assert empty.event_share() is None and empty.share_interval() is None


def test_knn_scores_shrink_to_the_prior_and_say_on_how_many() -> None:
    idx = _index([[1, 1]] * 3, [0, 1, 2], ["a", "b", "c"], [1, 1, 1])
    s, n = an.knn_scores(
        idx,
        [[1, 1], [1, 1]],
        at=[_day(9), _day(-1)],
        episodes=["q", "a"],
        k=3,
        prior=0.1,
        prior_weight=1.0,
    )
    assert n.tolist() == [3, 0]
    assert s[0] == pytest.approx((3 + 0.1) / 4) and s[1] == 0.1
    with pytest.raises(ValueError, match="prior"):
        an.knn_scores(idx, [[1, 1]], at=[_day(9)], episodes=[None], prior=2.0)
    with pytest.raises(ValueError, match="one entry"):
        an.knn_scores(idx, [[1, 1]], at=[], episodes=[], prior=0.1)
    z, _ = an.knn_scores(idx, [[1, 1]], at=[_day(-1)], episodes=[None], prior=0.2, prior_weight=0)
    assert z[0] == 0.2


# --------------------------------------------------------------------------- explanations


def _data(n: int = 400, seed: int = 0) -> tuple[Any, Any, list[str]]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + 0.2 * rng.normal(size=n) > 1.0).astype(int)
    groups = [f"g{i % 20}" for i in range(n)]
    return x, y, groups


def test_ablation_finds_the_feature_the_scorer_uses_and_says_it_is_not_causal() -> None:
    x, y, groups = _data()

    def predict(m: Any) -> Any:
        return 1 / (1 + np.exp(-np.nan_to_num(m[:, 0], nan=0.0)))

    out = an.ablation_importance(predict, x, y, ("a", "b", "c"), groups=groups, n_boot=50)
    by = {a.feature: a for a in out}
    assert by["a"].drop is not None and by["a"].drop > 0.5
    assert by["b"].drop == 0.0 and by["c"].drop == 0.0
    assert by["a"].low is not None and by["a"].high is not None
    assert by["a"].low <= by["a"].drop <= by["a"].high
    assert all(a.causal is False and "not a cause" in a.note for a in out)


def test_ablation_with_a_fill_value_and_no_event_is_none() -> None:
    x, y, _ = _data()

    def predict(m: Any) -> Any:
        return 1 / (1 + np.exp(-m[:, 0]))

    filled = an.ablation_importance(predict, x, y, ("a", "b", "c"), fill={"a": 0.0})
    assert filled[0].drop is not None and filled[0].drop > 0 and filled[0].low is None
    none = an.ablation_importance(predict, x, np.zeros(len(y), dtype=int), ("a", "b", "c"))
    assert none[0].base is None and none[0].drop is None
    with pytest.raises(ValueError, match="agree"):
        an.ablation_importance(predict, x, y, ("a",))
    with pytest.raises(ValueError, match="groups"):
        an.ablation_importance(predict, x, y, ("a", "b", "c"), groups=["g"])


def test_shap_summary_reads_the_positive_class() -> None:
    x, _, _ = _data(50)

    class Fake:
        def __init__(self, shape: str) -> None:
            self.shape = shape

        def shap_values(self, m: Any) -> Any:
            v = np.zeros_like(m)
            v[:, 1] = -2.0
            v[:, 0] = 0.5
            if self.shape == "list":
                return [-v, v]
            if self.shape == "3d":
                return np.stack([-v, v], axis=-1)
            return v

    for shape in ("2d", "list", "3d"):
        out = an.shap_summary(Fake(shape), x, ("a", "b", "c"))
        assert [a.feature for a in out] == ["b", "a", "c"]
        assert out[0].mean_abs == 2.0 and out[0].mean_signed == -2.0
        assert out[0].causal is False and out[0].n_rows == 50
    with pytest.raises(ValueError, match="match"):
        an.shap_summary(Fake("2d"), x, ("a", "b"))


def test_shap_summary_with_a_real_tree_explainer() -> None:
    shap = pytest.importorskip("shap")
    ensemble = pytest.importorskip("sklearn.ensemble")
    x, y, _ = _data()
    model = ensemble.RandomForestClassifier(n_estimators=20, max_depth=3, random_state=0)
    model.fit(x, y)
    out = an.shap_summary(shap.TreeExplainer(model), x[:60], ("a", "b", "c"))
    assert out[0].feature == "a"


# --------------------------------------------------------------------------- equal load


def test_equal_load_never_fires_more_and_reads_subgroups_at_the_same_cutoff() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    good = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7])
    tied = np.full(10, 0.5)
    sub = ["n"] * 5 + ["s"] * 5
    out = an.at_equal_load(y, {"good": good, "tied": tied}, 0.3, subgroups=sub)
    g = out["good"]["all"]
    assert (g.fired, g.hits, g.recall, g.far, g.share) == (3, 3, 1.0, 0.0, 0.3)
    t = out["tied"]["all"]
    assert t.fired == 0 and t.recall == 0.0 and t.far is None
    assert out["good"]["n"].cutoff == g.cutoff and out["good"]["s"].hits == 1
    none = an.at_equal_load(np.zeros(4, dtype=int), {"x": [0.1, 0.2, 0.3, 0.4]}, 0.5)
    assert none["x"]["all"].recall is None
    with pytest.raises(ValueError, match="share"):
        an.at_equal_load(y, {"g": good}, 0.0)
    with pytest.raises(ValueError, match="finite"):
        an.at_equal_load(y, {"g": [math.nan] * 10}, 0.3)
    with pytest.raises(ValueError, match="subgroups"):
        an.at_equal_load(y, {"g": good}, 0.3, subgroups=["a"])
    assert an.LoadPoint(1.0, 0, 0, 0, 0, 0).share is None


def test_paired_gain_with_an_episode_bootstrap() -> None:
    rng = np.random.default_rng(3)
    n = 2000
    y = (rng.random(n) < 0.05).astype(int)
    noise = rng.random(n)
    reference = np.clip(0.3 * y + noise * 0.7, 0, 1)
    challenger = np.clip(0.6 * y + noise * 0.4, 0, 1)
    clusters = [f"e{i % 60}" for i in range(n)]
    g = an.paired_gain(y, reference, challenger, 0.05, clusters=clusters, n_boot=200)
    assert g.delta is not None and g.delta > 0 and g.clusters > 1
    assert g.low is not None and g.high is not None and g.low <= g.delta <= g.high
    assert g.reference.fired <= 0.05 * n and g.challenger.fired <= 0.05 * n
    empty = an.paired_gain(np.zeros(n, dtype=int), reference, challenger, 0.05, clusters=clusters)
    assert empty.delta is None and empty.clusters == 0
    with pytest.raises(ValueError, match="clusters"):
        an.paired_gain(y, reference, challenger, 0.05, clusters=["x"])


def test_the_fast_prefix_gives_the_full_order_even_when_episodes_repeat() -> None:
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.normal(size=(n, 2))
    x[:600] = 0.0  # 600 rows at distance 0 from the query, all in two episodes
    eps: list[str | None] = ["a" if i < 300 else "b" if i < 600 else f"e{i}" for i in range(n)]
    days = [i % 50 for i in range(n)]
    labels = [int(i % 7 == 0) for i in range(n)]
    fast = _index(x, days, eps, labels).query([0.0, 0.0], at=_day(60), k=5)
    assert fast.neighbours[0].distance == 0.0 and len(fast.neighbours) == 5
    assert len({nb.episode for nb in fast.neighbours}) == 5
    assert fast.exclusions.same_episode_duplicate >= 598
    full = _index(x, days, eps, labels).query([0.0, 0.0], at=_day(60), k=n)
    assert [nb.key for nb in fast.neighbours] == [nb.key for nb in full.neighbours[:5]]
