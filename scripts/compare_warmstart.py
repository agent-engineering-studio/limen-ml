"""Cold vs warm start at the same budget, on synthetic campaign families (limen-ml#17).

    uv run python scripts/compare_warmstart.py

Each *world* draws a latent quality per candidate. Every past campaign and the
target see it through a correlation ``rho``: the rest is what changed between
campaigns (region, year, data). Past campaigns are measured with noise on a
cheap rung; the target is measured on the full fidelity with less noise. The
truth is the target's noiseless score, held here and never shown to the
policy. ``rho < 0`` is a history that the identities should have excluded but
did not: what a warm start costs when comparability is wrong.

The numbers describe these synthetic families only. Whether Limen has enough
comparable campaigns is a count of its own registry, not of this script.
"""

from __future__ import annotations

import hashlib
import statistics
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

import numpy as np

from limen_ml import fidelity as fi
from limen_ml import warmstart as ws

T0 = datetime(2026, 12, 1, tzinfo=UTC)
IDENTITY = {"space": "grid", "metric": "recall", "ladder": "v1", "dataset": "cal"}
WORLDS = 400
HISTORY_NOISE = 0.3
TARGET_NOISE = {"low": 0.4, "mid": 0.2, "full": 0.1}

FULL_ONLY = fi.Ladder((fi.Fidelity("full", ("a", "b", "c"), 1.0),))
#: Limen's landslide ladder shape (#876): 2.5 h, 12.5 h, 22 h.
LIMEN_LIKE = fi.Ladder(
    (
        fi.Fidelity("low", ("a",), 2.5),
        fi.Fidelity("mid", ("a", "b"), 12.5),
        fi.Fidelity("full", ("a", "b", "c"), 22.0),
    )
)


def _world(world: int, k: int, rho: float, n_hist: int) -> tuple[ws.Selection, np.ndarray]:
    rng = np.random.default_rng([world, k, int(rho * 100) + 100, n_hist])
    latent = rng.normal(0, 1, k)
    mix = float(np.sqrt(1 - rho**2))
    cands = tuple(f"c{i:02d}" for i in range(k))
    history = []
    for j in range(n_hist):
        s = rho * latent + mix * rng.normal(0, 1, k) + rng.normal(0, HISTORY_NOISE, k)
        history.append(
            ws.CampaignRecord(
                f"h{j}",
                IDENTITY,
                T0 - timedelta(days=30 * (j + 1)),
                frozenset({"a"}),
                {c: float(v) for c, v in zip(cands, s, strict=True)},
            )
        )
    # With rho < 0 the history ran the other way: the target is its mirror.
    truth = abs(rho) * latent + mix * rng.normal(0, 1, k)
    target = ws.Target("target", IDENTITY, T0, cands)
    return ws.select(target, history, min_campaigns=min(3, max(n_hist, 1))), truth


def _measure(world: int, truth: np.ndarray, cands: tuple[str, ...]) -> fi.Measure:
    def measure(candidate: str, f: fi.Fidelity) -> Mapping[str, float | None]:
        out: dict[str, float | None] = {}
        for s in f.subsets:
            h = hashlib.sha256(f"{world}:{candidate}:{f.name}:{s}".encode()).digest()
            noise = np.random.default_rng(int.from_bytes(h[:8], "big")).normal(
                0, TARGET_NOISE[f.name]
            )
            out[s] = float(truth[cands.index(candidate)] + noise)
        return out

    return measure


def run(
    *, k: int, rho: float, n_hist: int, budget: float, ladder: fi.Ladder, strategy: ws.Strategy
) -> dict[str, tuple[float, float, float]]:
    regrets: dict[str, list[float]] = {"cold": [], "warm": []}
    best: dict[str, int] = {"cold": 0, "warm": 0}
    for w in range(WORLDS):
        sel, truth = _world(w, k, rho, n_hist)
        cands = sel.target.candidates
        for r in ws.compare_cold_warm(
            ladder,
            sel,
            _measure(w, truth, cands),
            budget=budget,
            seeds=(w,),
            strategy=strategy,
        ):
            assert r.selected is not None
            v = float(truth[cands.index(r.selected)])
            regrets[r.start].append(float(truth.max()) - v)
            best[r.start] += v == float(truth.max())
    return {
        s: (statistics.median(x), float(np.quantile(x, 0.9)), best[s] / WORLDS)
        for s, x in regrets.items()
    }


def main() -> None:
    print(f"{WORLDS} worlds per row; regret in units of the candidates' spread (sd 1)")
    print("strategy  k  budget  rho  hist | cold med/p90/P(best) | warm med/p90/P(best)")
    rows: list[tuple[ws.Strategy, int, float, fi.Ladder]] = [
        ("full", 9, 2.0, FULL_ONLY),
        ("full", 9, 3.0, FULL_ONLY),
        ("full", 40, 5.0, FULL_ONLY),
        ("halving", 9, 45.0, LIMEN_LIKE),
        ("halving", 9, 82.0, LIMEN_LIKE),
    ]
    for strategy, k, budget, ladder in rows:
        for rho in (0.0, 0.5, 0.9, -0.5):
            for n_hist in (1, 3, 5):
                r = run(
                    k=k, rho=rho, n_hist=n_hist, budget=budget, ladder=ladder, strategy=strategy
                )
                c, w = r["cold"], r["warm"]
                print(
                    f"{strategy:8} {k:2} {budget:6.0f} {rho:4.1f} {n_hist:4} |"
                    f" {c[0]:.2f} / {c[1]:.2f} / {c[2]:.2f}        |"
                    f" {w[0]:.2f} / {w[1]:.2f} / {w[2]:.2f}"
                )


if __name__ == "__main__":
    main()
