"""Analogue scores against simple baselines at equal load, on a synthetic problem (limen-ml#16).

    uv run python scripts/compare_analogues.py

Sixty cells in two regions, six wet seasons of 120 days. Storms are
episodes: one to three days over a region, with rain on every cell and the
landslides they trigger. A fifth of the soil-moisture readings are missing.
In the north the events follow rain on wet, steep ground; in the south they
follow the antecedent rain more than the day's.

- development: the first four seasons (models, scaling, base rate);
- test: the fifth season, read once;
- held-out: the sixth, flagged and never read (the index drops it).

Each test row is a query at noon of its day; a row becomes available the
next day, so a storm's own rows never answer for it. A "leaky" index that
ignores availability and episodes is run for contrast only.

The numbers describe this synthetic problem, not Limen's data: whether
analogues earn a place in Limen is measured on the lab's own runs.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import statistics
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from limen_ml import analogues as an
from limen_ml.metrics import auc_pr

SEED = 2026
FEATURES = ("rain_24h_mm", "antecedent_7d_mm", "slope_deg", "soil_moisture", "season")
LOAD = 0.05
K = 20


def simulate() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    cells = 60
    region = np.array(["north"] * 40 + ["south"] * 20)
    slope = rng.uniform(5, 40, cells)
    rows: list[list[float]] = []
    labels: list[int] = []
    episodes: list[str | None] = []
    days: list[datetime] = []
    seasons: list[int] = []
    regions: list[str] = []
    for season in range(6):
        start = datetime(2019 + season, 10, 1, 12, tzinfo=UTC)
        antecedent = np.zeros(cells)
        storm_of: dict[tuple[str, int], str] = {}
        for r in ("north", "south"):
            for s in range(15):
                first = int(rng.integers(0, 118))
                for d in range(first, first + int(rng.integers(1, 4))):
                    storm_of[(r, d)] = f"{season}-{r}-{s}"
        recent: list[Any] = []
        for d in range(120):
            rain = rng.gamma(0.6, 3.0, cells)
            for r in ("north", "south"):
                if (r, d) in storm_of:
                    m = region == r
                    rain[m] += rng.gamma(4.0, 12.0) * rng.uniform(0.6, 1.4, int(m.sum()))
            recent.append(rain)
            antecedent = np.sum(recent[-8:-1], axis=0) if len(recent) > 1 else np.zeros(cells)
            soil = np.clip(antecedent / 120 + rng.normal(0, 0.1, cells), 0, 1)
            soil_obs = np.where(rng.random(cells) < 0.2, np.nan, soil)
            phase = np.sin(2 * np.pi * d / 120)
            north = -9.0 + 0.045 * rain + 0.6 * soil * rain / 30 + 0.06 * slope
            south = -8.0 + 0.012 * rain + 0.035 * antecedent + 0.03 * slope
            logit = np.where(region == "north", north, south)
            p = 1 / (1 + np.exp(-logit))
            y = (rng.random(cells) < p).astype(int)
            for c in range(cells):
                rows.append([rain[c], antecedent[c], slope[c], soil_obs[c], phase])
                labels.append(int(y[c]))
                episodes.append(storm_of.get((region[c], d)))
                days.append(start + timedelta(days=d))
                seasons.append(season)
                regions.append(str(region[c]))
    return {
        "x": np.array(rows),
        "y": np.array(labels),
        "episodes": episodes,
        "days": days,
        "season": np.array(seasons),
        "region": np.array(regions),
    }


def _latency(index: an.AnalogueIndex, x: Any, at: list[datetime], eps: list[str | None]) -> str:
    took = []
    for i in range(0, len(at), max(1, len(at) // 300)):
        t0 = time.perf_counter()
        index.query(x[i], at=at[i], k=K, episode=eps[i])
        took.append((time.perf_counter() - t0) * 1000)
    q = statistics.quantiles(took, n=20)
    return f"p50 {statistics.median(took):.2f} ms, p95 {q[18]:.2f} ms over {len(took)} queries"


def main() -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = simulate()
    x, y, season = d["x"], d["y"], d["season"]
    dev, test, held = season < 4, season == 4, season == 5
    print(f"rows {y.size}: development {dev.sum()}, test {test.sum()}, held-out {held.sum()}")
    print(f"event rate: development {y[dev].mean():.4f}, test {y[test].mean():.4f}")

    t0 = time.perf_counter()
    logistic = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    ).fit(x[dev], y[dev])
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=SEED)
    hgb.fit(x[dev], y[dev])
    fit_s = time.perf_counter() - t0

    available = [t + timedelta(days=1) for t in d["days"]]
    scaler = an.Scaler.fit(x, FEATURES, rows=dev)
    t0 = time.perf_counter()
    index = an.AnalogueIndex(
        x,
        feature_names=FEATURES,
        available_at=available,
        episodes=d["episodes"],
        labels=y,
        held_out=held,
        scaler=scaler,
    )
    leaky = an.AnalogueIndex(
        x,
        feature_names=FEATURES,
        available_at=[t - timedelta(hours=1) for t in d["days"]],
        episodes=[None] * y.size,
        labels=y,
        held_out=held,
        scaler=scaler,
        per_episode=False,
    )
    build_s = time.perf_counter() - t0

    ti = np.flatnonzero(test)
    xt, yt = x[ti], y[ti]
    at = [d["days"][i] for i in ti]
    eps = [d["episodes"][i] for i in ti]
    prior = float(y[dev].mean())
    t0 = time.perf_counter()
    knn, counts = an.knn_scores(index, xt, at=at, episodes=eps, k=K, prior=prior)
    knn_s = time.perf_counter() - t0
    leak, _ = an.knn_scores(leaky, xt, at=at, episodes=[None] * len(at), k=K, prior=prior)
    p_log = logistic.predict_proba(xt)[:, 1]
    p_hgb = hgb.predict_proba(xt)[:, 1]
    scores = {
        "rain only": xt[:, 0],
        "logistic": p_log,
        "gradient boosting": p_hgb,
        "analogues (k=20)": knn,
        "blend boosting+analogues": 0.5 * p_hgb + 0.5 * knn,
        "analogues LEAKY (contrast)": leak,
    }
    print(
        f"fit {fit_s:.1f} s, index {build_s:.2f} s ({len(index)} rows, "
        f"{index.held_out_dropped} held-out dropped), analogue scoring {knn_s:.1f} s"
    )
    print(f"analogue latency: {_latency(index, xt, at, eps)}")
    print(f"test rows with no neighbour: {int((counts == 0).sum())}")
    print()
    region = d["region"][ti]
    table = an.at_equal_load(yt, scores, LOAD, subgroups=list(region))
    print(f"| Scorer | AUC-PR | Recall @ {LOAD:.0%} load | FAR | Recall north | Recall south |")
    print("|---|---|---|---|---|---|")
    for name, s in scores.items():
        p = table[name]
        rec = p["all"].recall
        print(
            f"| {name} | {auc_pr(yt, s):.3f} | {rec:.3f} | {p['all'].far:.3f} "
            f"| {p['north'].recall:.3f} | {p['south'].recall:.3f} |"
        )
    print()
    clusters = [e or f"day-{i}" for i, e in zip(ti, eps, strict=True)]
    for name in ("analogues (k=20)", "blend boosting+analogues"):
        g = an.paired_gain(yt, p_hgb, scores[name], LOAD, clusters=clusters, n_boot=2000)
        print(
            f"gain of {name} over gradient boosting: {g.delta:+.3f} "
            f"[{g.low:+.3f}, {g.high:+.3f}] over {g.clusters} episodes"
        )
    print()
    print("ablation of gradient boosting (AUC-PR drop, 90 % episode bootstrap; not causal):")
    for a in an.ablation_importance(
        lambda m: hgb.predict_proba(m)[:, 1], xt, yt, FEATURES, groups=clusters, n_boot=300
    ):
        print(f"  {a.feature:18s} {a.drop:+.3f} [{a.low:+.3f}, {a.high:+.3f}]")
    print()
    versions = ", ".join(
        f"{p} {md.version(p)}" for p in ("limen-ml", "limen-core", "numpy", "scikit-learn")
    )
    print(f"{versions}; Python {platform.python_version()} on {platform.machine()}")


if __name__ == "__main__":
    main()
