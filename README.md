# limen-ml

[Documentation](https://agentengineering.it/limen-ml/) · [Changelog](CHANGELOG.md)

**limen-ml** is the machine learning of [Limen](https://github.com/agent-engineering-studio/limen),
an open early-warning system for landslides, floods and wildfires in Italy: it
trains a hazard model on spatial folds, calibrates it, tells when the world has
drifted from its data, and serves a small network over a week of rain.

```bash
pip install "limen-ml[train]"         # LightGBM, scikit-learn, Optuna, SHAP
pip install "limen-ml[serve]"         # onnxruntime, to score with the rainfall network
pip install "limen-ml[dl]"            # PyTorch, to train it
```

```python
from limen_ml import folds, matrix, metrics, train

m = matrix.to_matrix(samples, ("static.slope_deg", "rain.rain_72h_mm", "insar.velocity_mmy"))
k = folds.spatial_block_folds(list(m.groups), 5, rng_seed=42)

best = train.tune(m, k, trials=50, seed=42)
cv = train.cross_validate(m, k, best)  # AUC-PR, Brier, out-of-fold probabilities
calibrator = train.fit_isotonic(cv.oof_prob, cv.y)
model = train.fit_final(m, best, seed=42)
print(cv.auc_pr_mean, metrics.conformal_quantiles(cv.y, calibrator.transform(cv.oof_prob)))
```

A sample is anything with `features` (blocks of numbers), `label` (0/1) and
`split_block` (its spatial block).

Constrained search over the application's own parameters (thresholds, windows,
weights), where the application measures and the library only proposes:

```python
from limen_ml import optimize as op

space = op.SearchSpace(
    (
        op.FloatParam("threshold", 0.05, 0.95),
        op.IntParam("window_days", 1, 4),
        op.ChoiceParam("rule", ("max", "p90")),
    )
)


def evaluate(c):  # the application's metrics, on calibration data only
    recall, load = measure(c)
    return op.Evaluation(
        {"recall": recall}, {"load_ceiling": None if load is None else load <= 0.10}
    )


study = op.run(op.Study(space, (op.Objective("recall"),), "tpe", seed=42), evaluate, budget=40)
study.best(), study.pareto(), study.counts()  # feasible / infeasible / not_evaluable / failed
op.compare_samplers(space, (op.Objective("recall"),), evaluate, budget=40, seeds=range(10))
```

Many candidates, little budget: measure them all on a cheap calibration subset
and only the best on the full one. The policy says what to run; the
application runs it and reports back:

```python
from limen_ml import fidelity as fi

ladder = fi.Ladder(
    (
        fi.Fidelity("one-region", ("puglia-autumn",), cost=1),
        fi.Fidelity("calibration", ("puglia-autumn", "liguria-autumn", "sicilia-winter"), cost=9),
    ),
    holdout=frozenset({"puglia-2026"}),  # refused in any fidelity
)
sh = fi.SuccessiveHalving(ladder, candidate_ids, budget=60, seed=42, aggregate="worst")
while not sh.done:  # one rung at a time
    for r in sh.requests():  # priority order; the application owns the queue
        sh.report(r.candidate, r.fidelity, values_per_subset_or_None)
sh.selected(), sh.stops()  # winner and fidelity; why every other one stopped
```

Whether past campaigns can warm-start a new one: only comparable development
campaigns count (identities injected by the application, finished before the
target starts, never on its holdout), and with too few of them the answer is
NO-GO, not a guess:

```python
from limen_ml import warmstart as ws

sel = ws.select(ws.Target("next", identity, starts_at, candidate_ids, holdout), history)
sel.sufficient, sel.reason, sel.excluded  # every left-out campaign, with its reason
order = ws.warm_order(sel)  # raises InsufficientHistoryError below min_campaigns
ws.compare_cold_warm(ladder, sel, measure, budget=82, seeds=range(10), strategy="halving")
```

Past rows like today's, with strict availability, never the query's own
storm, never the holdout; and explanations that say they are not causes:

```python
from limen_ml import analogues as an

scaler = an.Scaler.fit(x, names, rows=development)  # never on held-out rows
index = an.AnalogueIndex(
    x,
    feature_names=names,
    available_at=recorded_at,
    episodes=episodes,
    labels=y,
    held_out=held_out,
    scaler=scaler,
)
a = index.query(x_today, at=now, k=10, episode=today_episode, embargo=timedelta(hours=24))
a.neighbours  # each with distance, per-feature terms, missing features, coverage
a.exclusions  # how many rows each rule took out
an.ablation_importance(model_predict, x_test, y_test, names, groups=episodes_test)
an.at_equal_load(y_test, {"model": p, "analogues": s}, 0.05, subgroups=regions)
```

## The rules

- **Spatial folds, the same for every model.** Two cells a kilometre apart share
  their rain and their rock: a random split measures memory. Whole blocks go to
  one fold, and every algorithm is compared on the same folds.
- **AUC-PR, not accuracy.** Landslides are one row in many; the area under the
  precision-recall curve stays honest where accuracy does not.
- **Not measured stays not measured.** The application says which absent
  feature is NaN (a cell the satellite does not see is not a still slope) and
  which is a true zero; the logistic reference imputes with a "was missing"
  column.
- **A linear reference.** A standardised logistic regression runs next to the
  boosted trees: if they do not beat it, the non-linear structure buys nothing.
- **Reproducible.** Seeded search and folds, deterministic LightGBM, and a
  matrix hash on values rounded to nine decimals, so threads do not change it.
- **No database, no tracking, no schema.** The application brings its samples,
  its feature schema and its baselines, and logs where it wants.
- **Checked against the code it replaces.** Every function that comes from Limen
  is compared with Limen's own, frozen in `tests/limen_reference.py`.
- **Infeasible is not zero, not measured is not a pass.** A search keeps four
  outcomes apart (feasible, infeasible, not evaluable, failed); only feasible
  trials can be best or on the Pareto front, and a model-based sampler is
  always compared with grid and random at the same budget.
- **Cheap rungs never see the holdout.** A fidelity containing a holdout subset
  is refused; scores at different fidelities are never ranked together, and
  a subset that could not be measured is not a zero.
- **History is evidence only when it is comparable.** A warm start reads only
  development campaigns with the same identities, finished before the target
  and off its holdout; an unknown identity matches nothing. A wrong history
  costs more than a cold start, so the gain is measured at the same budget
  before anyone relies on it.
- **An analogue never answers for its own storm.** A past row counts only if
  it was available strictly before the query (minus an embargo); an episode
  still open then, and the query's own, leave entirely; held-out rows are
  dropped and never scaled. Explanations carry `causal=False`.
- **A model never decides an alert.** It is a challenger, promoted only by a
  person after a backtest. The official warning is the criticality bulletin of
  the Civil Protection Department.

## Develop

```bash
make help    # the targets
make check   # ruff, mypy --strict, pytest: the gate CI runs
```

## Licence

Code: Apache-2.0.
