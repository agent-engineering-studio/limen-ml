# Analogues and explanations

Past rows that look like today's, under the same leakage rules as Limen's
event memory (limen#829): a row is a candidate only if it was available
strictly before the query time minus an embargo; an episode still open at
that time, the query's own episode and the ones the caller names leave
entirely; held-out rows are dropped when the index is built and never enter
the scaling, which is fitted on development rows only. A missing feature is
not a zero: it leaves the distance, and each neighbour says which features it
was compared on (`terms`), which it was not (`missing`) and the share of the
weight that was compared (`coverage`). The search is plain NumPy on the CPU:
no vector database.

The explanations are associations in a model and its data, **not causes**:
every `Attribution` and `ShapAttribution` carries `causal=False` and
`NONCAUSAL_NOTE`. `ablation_importance` reads how much a metric loses when
one feature is hidden, with an interval from a bootstrap over episodes;
`shap_summary` reads a SHAP explainer (`train.shap_explainer`).

`at_equal_load` and `paired_gain` compare scorers when each fires at most the
same share of rows (`limen_core.verification.cutoff_at_most`), overall and
per subgroup at the same cutoff, with the recall gain's interval from a
bootstrap over episodes. Nothing here promotes anything.

## Measured on a synthetic problem

`scripts/compare_analogues.py` simulates 60 cells in two regions over six
wet seasons of 120 days (43,200 rows, event rate 4.5 %). Storms are
episodes of one to three days over a region; a fifth of the soil-moisture
readings are missing. In the north events follow rain on wet, steep ground,
in the south the antecedent rain. Seasons 1–4 are development (models,
scaling, base rate), season 5 is the test, read once, season 6 is held out
and dropped by the index. A row becomes available the day after its date and
each test row is queried at noon of its own day, so no storm answers for
itself. Every scorer is read at the same load, 5 % of the test rows.

| Scorer | AUC-PR | Recall at 5 % | FAR | Recall north | Recall south |
|---|---|---|---|---|---|
| rain only | 0.183 | 0.248 | 0.789 | 0.829 | 0.158 |
| logistic (imputed, with missing flags) | 0.358 | 0.391 | 0.667 | 0.610 | 0.357 |
| gradient boosting (scikit-learn, CPU) | 0.719 | 0.710 | 0.394 | 0.537 | 0.737 |
| analogues, k = 20 | 0.269 | 0.349 | 0.667 | 0.073 | 0.391 |
| blend: ½ boosting + ½ analogues | 0.647 | 0.678 | 0.422 | 0.561 | 0.695 |
| analogues **without** the rules (contrast only) | 0.558 | 0.590 | 0.478 | 0.537 | 0.598 |

Recall gain over gradient boosting at equal load, 90 % bootstrap over 183
episodes: analogues −0.362 [−0.484, −0.265]; the blend −0.033
[−0.066, −0.008].

Ablation of the gradient boosting on the test season (AUC-PR drop, 90 %
episode bootstrap, not causal): antecedent rain +0.482 [+0.337, +0.606],
slope +0.385 [+0.256, +0.466], the day's rain +0.088 [−0.039, +0.286]; soil
moisture and season about zero. Hiding soil moisture costs nothing partly
because the model already learned to route its missing fifth.

Latency on one x86 laptop core: index built in 0.15 s on 36,000 rows; one
query p50 5.4 ms, p95 10.0 ms; the 7,200 test queries in 41 s. Models fit in
1.3 s. No GPU, no download, no paid service. Versions: limen-ml 0.4.0,
limen-core 0.17.2, numpy 2.5.5, scikit-learn 1.10.0, Python 3.13 on x86_64.
`uv run python scripts/compare_analogues.py` reproduces every number (seed
2026).

**Reading — NO-GO for analogues as a score.** On this problem an
equal-weight analogue score is far below a gradient-boosting model at the
same load (it nearly misses the north, where the trigger is an interaction
that a mean distance dilutes) and adding it to the model lowers the recall.
The index *without* the availability and episode rules reaches 0.590: the
0.241 above the honest index is the storm answering for itself, which is
the leakage the rules exist to stop. What stays useful is the reading, not
the score: a list of past episodes, each with its distance per feature and
its coverage, to show beside a deterministic score as context. Whether
analogues help on Limen's catalogue is measured by the lab (limen#829,
#866), never promoted from here.

::: limen_ml.analogues
