"""Successive halving vs full and random at the same cost, on a synthetic problem (limen-ml#15).

    uv run python scripts/compare_fidelity.py

Forty candidates, three calibration subsets: two majority regions that agree
and a minority region where a third of the candidates (good on average)
fall apart. Low fidelity sees only the first region with a short window, so
its measurement is noisy; noise shrinks as the fidelity grows. Each seed
draws new noise. The truth is the noiseless full-fidelity score, held here
and never shown to the policy.

The numbers say how the policies behave on this problem, not on Limen's
data: the GO for Limen comes from the lab's own runs (limen#876).
"""

from __future__ import annotations

import hashlib
import statistics
from collections.abc import Mapping

import numpy as np

from limen_ml import fidelity as fi

LOW = fi.Fidelity("low", ("north",), 1.0)
MID = fi.Fidelity("mid", ("north", "centre"), 3.0)
FULL = fi.Fidelity("full", ("north", "centre", "minority"), 9.0)
LADDER = fi.Ladder((LOW, MID, FULL), holdout=frozenset({"final-holdout"}))
#: Measurement noise per fidelity: a shorter window measures less precisely.
NOISE = {"low": 0.08, "mid": 0.04, "full": 0.01}
N = 40

_rng = np.random.default_rng(2026)
_base = _rng.uniform(0.3, 0.8, N)
_fragile = _rng.random(N) < 1 / 3
TRUTH: dict[str, dict[str, float]] = {
    f"c{i:02d}": {
        "north": float(_base[i] + _rng.normal(0, 0.02)),
        "centre": float(_base[i] + _rng.normal(0, 0.02)),
        "minority": float(_base[i] - (0.35 if _fragile[i] else 0.0) + _rng.normal(0, 0.02)),
    }
    for i in range(N)
}
CANDIDATES = tuple(TRUTH)


def _true(c: str, aggregate: fi.Aggregate) -> float:
    v = TRUTH[c].values()
    return statistics.fmean(v) if aggregate == "mean" else min(v)


def _measure_for(seed: int) -> fi.Measure:
    def measure(candidate: str, f: fi.Fidelity) -> Mapping[str, float | None]:
        out: dict[str, float | None] = {}
        for s in f.subsets:
            h = hashlib.sha256(f"{seed}:{candidate}:{f.name}:{s}".encode()).digest()
            noise = np.random.default_rng(int.from_bytes(h[:8], "big")).normal(0, NOISE[f.name])
            out[s] = TRUTH[candidate][s] + float(noise)
        return out

    return measure


def main() -> None:
    seeds = range(50)
    for aggregate in ("mean", "worst"):
        best = max(_true(c, aggregate) for c in CANDIDATES)
        print(f"\naggregate={aggregate}  true best {best:.3f}")
        for budget in (27.0, 54.0, 108.0):
            regrets: dict[str, list[float]] = {"halving": [], "full": [], "random": []}
            top: dict[str, int] = dict.fromkeys(regrets, 0)
            fragile: dict[str, int] = dict.fromkeys(regrets, 0)
            for seed in seeds:
                for r in fi.compare_at_same_cost(
                    LADDER,
                    CANDIDATES,
                    _measure_for(seed),
                    budget=budget,
                    seeds=(seed,),
                    aggregate=aggregate,
                ):
                    assert r.selected is not None
                    v = _true(r.selected, aggregate)
                    regrets[r.strategy].append(best - v)
                    top[r.strategy] += v == best
                    fragile[r.strategy] += bool(_fragile[CANDIDATES.index(r.selected)])
            k = len(seeds)
            print(f"  budget {budget:5.0f} ({budget / FULL.cost:.0f} full evaluations)")
            for s, rs in regrets.items():
                q = np.quantile(rs, [0.5, 0.9])
                print(
                    f"    {s:8} regret median {q[0]:.3f} p90 {q[1]:.3f}"
                    f"  true best {top[s]}/{k}  fragile picked {fragile[s]}/{k}"
                )

    full_truth = {c: dict(v) for c, v in TRUTH.items()}
    m = _measure_for(0)
    low = {c: statistics.fmean(v for v in m(c, LOW).values() if v is not None) for c in CANDIDATES}
    mid = {c: statistics.fmean(v for v in m(c, MID).values() if v is not None) for c in CANDIDATES}
    true_mean = {c: _true(c, "mean") for c in CANDIDATES}
    print("\nrank stability vs the true full-fidelity mean (seed 0):")
    print(
        f"  low {fi.rank_stability(low, true_mean):.3f}"
        f"  mid {fi.rank_stability(mid, true_mean):.3f}"
    )
    print(
        "  low vs each full subset:",
        {
            k: round(v, 3) if v is not None else None
            for k, v in fi.subset_rank_stability(low, full_truth).items()
        },
    )


if __name__ == "__main__":
    main()
