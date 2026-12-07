"""Grid, random and TPE at the same budget on a synthetic constrained problem (limen-ml#12).

    uv run --extra train python scripts/compare_samplers.py

The problem mimics a threshold search under a load ceiling: four parameters,
a feasible region that is a minority of the space, an optimum on its edge.
The numbers say how the samplers behave here, not on Limen's data.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping

from limen_ml import optimize as op

SPACE = op.SearchSpace(
    (
        op.FloatParam("threshold", 0.05, 0.95, grid_points=4),
        op.FloatParam("decay", 0.01, 1.0, log=True, grid_points=4),
        op.IntParam("window_days", 1, 4),
        op.ChoiceParam("rule", ("max", "mean", "p90")),
    )
)
OBJECTIVES = (op.Objective("recall"),)


def evaluate(c: Mapping[str, op.Value]) -> op.Evaluation:
    t, d = float(c["threshold"]), float(c["decay"])
    w = int(c["window_days"])  # type: ignore[arg-type]
    rule = {"max": 0.06, "mean": 0.0, "p90": 0.04}[str(c["rule"])]
    recall = (
        (1 - t) * 0.7 + 0.08 * math.log(w + 1) + rule + 0.1 * math.exp(-((math.log10(d) + 1) ** 2))
    )
    load = (1 - t) ** 2 * 0.25 + 0.012 * w + (0.02 if c["rule"] == "max" else 0.0)
    return op.Evaluation({"recall": min(recall, 1.0)}, {"load_ceiling": load <= 0.10})


def _summary(values: list[float | None]) -> str:
    """Median and worst seed; seeds with nothing feasible are counted apart."""
    found = [v for v in values if v is not None]
    none = len(values) - len(found)
    if not found:
        return f"none feasible ({none} seeds)"
    return f"median {statistics.median(found):.4f} worst {min(found):.4f} (none: {none})"


def main() -> None:
    budget, seeds = 30, tuple(range(1, 21))
    print(f"grid size {SPACE.grid_size()}, budget {budget}, seeds {len(seeds)}")
    for r in op.compare_samplers(SPACE, OBJECTIVES, evaluate, budget=budget, seeds=seeds):
        print(
            f"{r.sampler:6} best@10 {_summary([c[9] for c in r.curves])}"
            f"  best@30 {_summary(list(r.final))}"
            f"  feasible {r.counts['feasible']}/{sum(r.counts.values())}  {r.seconds:.2f}s"
        )
    grid_all = op.run(op.Study(SPACE, OBJECTIVES, "grid", 0), evaluate, SPACE.grid_size())
    best = grid_all.best()
    print(
        f"exhaustive grid ({SPACE.grid_size()} trials): {best.objectives['recall']:.4f}"
        if best
        else "no feasible"
    )


if __name__ == "__main__":
    main()
