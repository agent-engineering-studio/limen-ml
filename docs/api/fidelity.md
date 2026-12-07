# Multi-fidelity selection

A selection policy for when a full measurement is expensive: every candidate
is measured on a cheap, representative calibration subset, and only the best
go on to the fuller ones. The policy never sees the final holdout. It does not
run anything: it returns what to measure and with which priority, and why
each candidate stopped.

## Measured on a synthetic problem

`scripts/compare_fidelity.py` uses 40 candidates and three subsets. Two are
majority regions that agree with each other. The third is a minority region,
where a third of the candidates, good on average, collapse. Measurement noise
shrinks with the fidelity, from σ 0.08 to 0.04 to 0.01, and each of the 50
seeds draws new noise. The table gives the regret of the winner against the
noiseless full-fidelity truth.

| Budget, in full evaluations | Halving, median / p90 | Full (caller's order) | Random, median / p90 |
|---|---|---|---|
| 3 | 0.034 / 0.122 | 0.271 | 0.112 / 0.310 |
| 6 | 0.004 / 0.052 | 0.118 | 0.049 / 0.187 |
| 12 | 0.000 / 0.004 | 0.004 | 0.016 / 0.080 |

Ranking on the worst subset (`aggregate="worst"`) gives the same picture:

- at 3 full evaluations, halving has a median regret of 0.059 against 0.131
  for random;
- at 6, 0.003 against 0.066.

At 3 evaluations, though, halving picks a fragile candidate 7 times out of 50,
whatever the aggregate. The cheap rung contains only one majority region, so
it cannot see the minority, and the worst-subset rule only acts from the rung
that does contain it. On seed 0 the cheap rung's rank stability against the
truth is 0.72 overall but 0.59 on the minority subset;
`subset_rank_stability` is how to see this before trusting a ladder.

**Reading:** at the same cost, halving beats both baselines when the budget
is tight, and matches them once the budget covers about a third of the
candidates at full fidelity. A cheap rung must represent every region that
matters, or the policy can prune on the majority alone. These numbers describe
this synthetic problem only. Whether halving is worth it for Limen is decided
on the lab's own runs (limen#876), not here.

::: limen_ml.fidelity
