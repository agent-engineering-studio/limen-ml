# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `limen_ml.warmstart`, a feasibility study of experiment meta-learning
  (#17). It uses simple rules and no learned meta-model, and it stores
  nothing.
  - `select` keeps the comparable past campaigns. A campaign is left out,
    with its reason in `Selection.excluded`, when:
    - it is not a development campaign;
    - an identity differs, or is unknown (`None` never matches `None`);
    - it finished at or after the target's start;
    - it measured a subset of the target's holdout;
    - it scored too few of the target's candidates.
  - `Selection.sufficient` and `reason` give the NO-GO below
    `min_campaigns` (3 by default). `warm_order` then raises
    `InsufficientHistoryError`.
  - `warm_order` has two rules:
    - `mean_rank`, the mean normalised rank, with a never-scored candidate
      at the middle;
    - `winners_first`, past wins first.
  - `prior` gives the mean ranks. `cold_order` is halving's seeded shuffle.
  - `record_from_halving` builds a record from a finished
    `SuccessiveHalving`, scored on one rung.
  - `compare_cold_warm` runs cold and warm start at the same budget and
    seeds, on the full fidelity or with successive halving, and refuses a
    ladder on the target's holdout.
  - `scripts/compare_warmstart.py` and `docs/api/warmstart.md` hold the
    report:
    - related campaigns (ρ ≥ 0.5) more than halve the median regret;
    - unrelated ones gain nothing;
    - a mislabelled history is worse than a cold start;
    - at Limen's planned budget, which screens the whole grid, the order
      changes nothing.
  - Decision: **NO-GO** for Limen today. Limen's exported measurements show
    zero finished campaigns, and three comparable ones are required.
- `limen_ml.analogues`, historical analogues and reusable explanations (#16).
  CPU-only NumPy, no vector database, nothing promoted.
  - `Scaler.fit` takes the median and interquartile range of the development
    rows only. A NaN stays NaN, and a column never measured is never
    compared.
  - `AnalogueIndex.query` returns the `k` nearest past rows:
    - only rows available strictly before `at - embargo`;
    - no row of an episode still open at that cutoff, none of the query's
      own episode, none of the episodes the caller names;
    - no held-out row: those are dropped when the index is built;
    - one row per episode by default;
    - ties go to the more recent row, then to the key.
  - Each `Neighbour` says its distance, the per-feature terms, the missing
    features and the weight coverage; a candidate below `min_coverage` is
    left out. `Exclusions` counts what each rule removed.
  - `Analogues.event_share` and `share_interval` (Wilson) are `None` with no
    neighbour. `knn_scores` shrinks the share towards a development base rate
    and returns how many neighbours each score was read on.
  - `ablation_importance` gives the metric lost when a feature is hidden (NaN
    or a fill value), with an episode-bootstrap interval; the metric is `None`
    with one class only. `shap_summary` reads a SHAP explainer. Both carry
    `causal=False` and `NONCAUSAL_NOTE`.
  - `at_equal_load` reads scorers at `limen_core.verification.cutoff_at_most`
    overall and per subgroup at the same cutoff. `paired_gain` gives the
    recall gain at equal load with an episode bootstrap.
  - `scripts/compare_analogues.py` measures them on a synthetic problem
    against rain-only, logistic and gradient-boosting baselines. Result:
    NO-GO for analogues as a score, see `docs/api/analogues.md`.

## [0.4.0] - 2026-12-07

### Added

- `limen_ml.fidelity`, multi-fidelity selection (#15). A pure policy: it
  says what to measure next and why each candidate stopped; the application
  owns the queue, the workers and resource monitoring.
  - `Fidelity` is a predefined calibration subset with a cost. A `Ladder`
    orders fidelities by strictly increasing cost; each rung contains the one
    below, and a rung that touches the holdout is refused
    (`HoldoutExposedError`). `Ladder.version` is a SHA-256 of the ladder.
  - `plan` gives how many candidates each rung takes so that the whole ladder
    fits the budget, shrinking the bottom rung first.
  - `SuccessiveHalving`:
    - `requests` returns the evaluations still due, in priority order;
    - `report` takes per-subset values, `None` for a failed run, and the real
      cost when it differs from the nominal one;
    - `stops` says why each candidate stopped: `selected`, `completed`,
      `pruned` (with rank), `failed`, `not_evaluable`, `budget_exhausted` or
      `not_scheduled`;
    - `state` and `resume` save and restore a selection, refused if the
      ladder changed.
  - Outcomes and fairness:
    - a measurement on other subsets raises `IncomparableFidelityError`;
    - a subset with no value makes the evaluation `not_evaluable`;
    - failed and not-evaluable candidates take no promotion slot;
    - ties go to the worse subset, then to the seed, and the pruned candidate's
      stop reason says so;
    - `aggregate="worst"` ranks a candidate on its worst subset.
  - When real costs run high, the next rung is re-planned on what is left.
    If nothing fits, the winner is chosen on the rung reached, and its stop
    reason says so.
  - `rank_stability` (Spearman, `None` below three candidates) and
    `subset_rank_stability`, the latter per full-fidelity subset, show a
    minority region that the cheap rung does not represent.
  - `compare_at_same_cost` runs halving, `full` (the caller's order) and
    `random` at the same budget and seeds. `scripts/compare_fidelity.py`
    runs them on a synthetic problem.

## [0.3.0] - 2026-12-07

### Added

- `limen_ml.optimize`, constrained search over a closed, typed parameter
  space (#12). The library proposes, the application measures.
  - Spaces: `FloatParam` (optionally on a log scale), `IntParam` with a step,
    and `ChoiceParam`. `SearchSpace.version` is a SHA-256 of the canonical
    space. `validate` refuses missing, extra, out-of-range and non-finite
    values, and a bool passed as an int.
  - Outcomes: an `Evaluator` returns an `Evaluation` (objectives, plus
    constraints that are true, false or `None`). Each trial is `feasible`,
    `infeasible`, `not_evaluable` or `failed`:
    - a violated constraint wins over a missing measure;
    - a missing measure is neither a zero nor a pass;
    - a raising evaluator or a non-finite objective is a failed trial, not a
      crash.
  - Samplers (an unknown name is refused): `grid` visits the grid in a seeded permutation, `random` draws
    seeded uniform values, and `tpe` and `nsga2` are Optuna's, told about
    infeasible trials through `Trial.set_constraint`. Every sampler runs
    serially.
  - `Study.best` returns the best feasible trial; on ties the earliest wins.
    `Study.pareto` keeps every non-dominated feasible trial, equal ones
    included.
  - `Study.state` and `Study.resume` save and restore a study. Resuming is
    refused if the space or the objectives changed. A resumed grid or random
    study proposes what the uninterrupted one would have.
  - `compare_samplers` runs every sampler at the same budget and on the same
    seeds, and returns the sample-efficiency curves.
    `scripts/compare_samplers.py` reports them on a synthetic problem.

### Changed

- `optuna>=5.0` (was `>=4.0`), for `Trial.set_constraint`. The existing
  `train.tune` is unchanged.

## [0.2.1] - 2026-12-06

### Changed

- `limen-core>=0.6,<0.18` (was `<0.17`), so Limen can take limen-core 0.17.0.
  The tests pass against 0.17.0.

## [0.2.0] - 2026-12-06

### Added

- Explicit splits and nested validation (#13):
  - `folds.Split` and `folds.group_splits`: train and test masks from
    caller-supplied groups (blocks, basins, episodes). A group in two folds,
    or a row's group in no fold, is refused. With `episodes`, a train row of
    an episode the test touches is dropped. With `times` and `embargo`, a
    train row closer than `embargo` to a test time is dropped. Both counts are
    reported.
  - `folds.chronological_splits`: forward chaining with an embargo. A train
    is always earlier than its test, and the rows of one instant are never
    split.
  - `folds.check_splits`: no overlap, both classes in each train, no row
    tested twice, every row tested (with `complete`).
  - `train.validate_splits` and `train.nested_validate`: explicit splits,
    with NaN out-of-fold for untested rows and a check that every score is
    finite. The nested one tunes each outer split only on inner splits that
    the caller builds from that split's train rows. The final sealed holdout
    stays the application's.
  - The objective's search space is now `_suggest`, shared with the nested
    tuning. `objective` keeps its answers (parity test).
- Strict metrics (#14). Absent is not zero, and every number says what it was
  read on. The legacy functions keep their answers, for parity with Limen.
  - `metrics.check_binary`: refuses labels other than 0/1, probabilities that
    are NaN, infinite or outside `[0, 1]`, and mismatched lengths.
  - `metrics.recall_threshold` and `metrics.operating_points`: the exact
    operating point. It uses order statistics, catches ties and never falls
    below the target. Events at `[0.2, 0.8]` with target 0.9 give 0.2, where
    `threshold_sweep` gives 0.26, which catches one of two. It reports
    positives, negatives, hits and false alarms, and `None` where a
    denominator is empty (`threshold_sweep` reads 0.0). The rule is the same
    as limen-core's `recall_cutoff` (limen-core#70, not yet released).
  - `metrics.brier`: valid on a fold with no event, `None` only with no row.
  - `metrics.conformal_bands`: split-conformal with the exact rank
    `ceil((n + 1)(1 - alpha))`, infinite when the set is too small for the
    level. `conformal_quantiles` interpolates and clamps the rank, so it can
    cover less than it promises.
  - `metrics.band_coverage`: the coverage measured on a test set, overall and
    by subgroup. The conformal guarantee is marginal and assumes
    exchangeability.
  - `train.CrossValidation.folds`: one `FoldResult` per fold, with rows,
    events, AUC-PR (`None` with no event) and Brier.
  - `train.CrossValidation`: `folds_evaluated`, `auc_pr_strict` and
    `brier_strict` (`None`, not 0.0, when nothing was measured; the Brier
    includes folds with no event), and `unassigned`, the rows whose block is
    in no fold.
  - `train.cross_validate(..., strict=True)`: refuses rows in no fold (by
    default they are validated in fold 0), checks the labels, and leaves an
    unpredicted row NaN rather than 0.0.
  - `train.calibrate_apart`: the isotonic calibrator and the conformal bands,
    each on its own rows. Fitting both on the same out-of-fold rows makes the
    bands too narrow.

## [0.1.10] - 2026-12-03

### Changed

- `limen-core>=0.6,<0.17` (was `<0.16`), so Limen can take limen-core 0.16.0.
  `verification.threshold_for_recall`, the one function read here, did not
  change.

## [0.1.9] - 2026-12-03

### Changed

- `limen-core>=0.6,<0.16` (was `<0.14`), so Limen can take limen-core 0.15.0.
  The one function read here, `verification.threshold_for_recall`, gives the
  same thresholds; its quantile now comes from limen-common, which leaves a
  `NaN` out and refuses an infinite value.

## [0.1.8] - 2026-12-03

### Changed

- limen-core range `>=0.6,<0.14` (was `<0.12`), locked at 0.13.0, so Limen can
  take limen-core 0.13 and with it glofas-ewds 0.6. `verification`, the part
  used here, is unchanged.

## [0.1.7] - 2026-12-03

### Changed

- limen-core locked at 0.11.1 (range `>=0.6,<0.12` unchanged): it only moves
  dpc-radar to 0.8.0; `verification`, the part used here, is unchanged.

## [0.1.6] - 2026-11-30

### Changed

- limen-core `>=0.6,<0.12`: 0.11.0 adds `cutoff_for_share` and
  `cutoff_at_most` to `verification`; nothing used here changes.

## [0.1.5] - 2026-11-29

### Changed

- limen-core `>=0.6,<0.11`: 0.10.0 adds the EGMS motion before a day and the
  EMS water readings to `evidence`; `verification`, the part used here, is
  unchanged.

## [0.1.4] - 2026-11-29

### Changed

- limen-core `>=0.6,<0.10`: 0.9.0 adds the IFFI reliability and the number
  checks for IdroGEO and rain texts; `verification`, the part used here, is
  unchanged.

## [0.1.3] - 2026-11-29

### Changed

- limen-core `>=0.6,<0.9`: 0.8.0 adds three readings to `evidence` (river
  discharge, flood activations, ground motion); `verification`, the part
  used here, is unchanged.

## [0.1.2] - 2026-11-29

### Fixed

- `rainfall_cnn.train_rainfall_cnn` no longer raises when the ONNX export
  fails: it logs the failure and returns the result with `onnx_path=None`, as
  Limen's code did before it moved here. New `try_export_onnx`; `export_onnx`
  still raises.
- The `dl` extra adds `onnxscript`: recent PyTorch needs it to export to ONNX,
  and without it every export failed.

## [0.1.1] - 2026-11-29

### Changed

- limen-core `>=0.6,<0.8`: 0.7.0 adds `evidence` and moves to the libraries
  without MCP servers; `verification`, the part used here, is unchanged.

## [0.1.0] - 2026-11-28

### Added

- `matrix`: samples into an ordered matrix with the caller's schema and rule
  for absent features; `matrix_sha`; `prune_collinear`.
- `folds`: `SpatialBlockGrid`, `spatial_block_folds`, `fold_index`,
  `class_weight`.
- `train`: `objective` and `tune` (Optuna over LightGBM, AUC-PR across spatial
  folds), `cross_validate`, `algorithm_candidates` and `compare_algorithms`
  (random forest, logistic regression, LightGBM on the same folds),
  `fit_final`, `fit_isotonic`, `shap_explainer`, `too_few`.
- `metrics`: `auc_pr`, `threshold_sweep`, `conformal_quantiles`.
- `drift`: PSI, Kolmogorov-Smirnov, prediction drift, `make_report`, `worst`,
  `RetrainingTrigger`.
- `rainfall_cnn`: the 1D-CNN over 168 hours of rain, its training and ONNX
  export, and `RainfallProbability` to score with it.
- Moved from Limen (`limen/ml`), checked against a frozen copy of its code:
  same matrices, hashes, folds, cross-validated scores, objective and
  comparison of algorithms. Two deliberate differences: `train_rainfall_cnn`
  raises on a bad input where Limen returned an empty result, and the trigger
  counts "new events" where Limen said "new IFFI events".
