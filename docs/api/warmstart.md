# Warm starts from past campaigns

A feasibility study for experiment meta-learning (#17), without a learned
meta-model. A *warm start* measures first the candidates that did well in
earlier, comparable campaigns; a *cold start* uses a seeded random order. The
rules are a mean rank across campaigns (`mean_rank`) and a count of past wins
(`winners_first`). Nothing is trained, nothing is stored.

```python
from limen_ml import warmstart as ws

target = ws.Target("campaign-12", identity, starts_at, candidates, holdout=frozenset(sealed))
sel = ws.select(target, history, min_campaigns=3)  # history: CampaignRecord, built by the app
if not sel.sufficient:
    print("NO-GO:", sel.reason, sel.excluded)  # every left-out campaign, with its reason
else:
    order = ws.warm_order(sel)  # priorities for SuccessiveHalving(shuffle=False) or a full search
    ws.compare_cold_warm(ladder, sel, measure, budget=82, seeds=range(10), strategy="halving")
```

The application injects every identity (search space, metric, ladder,
dataset, engine version) as strings. `ws.record_from_halving` turns a finished
`fidelity.SuccessiveHalving` into a record scored on one rung.

A past campaign counts only if all of these hold:

- it is a development campaign;
- every identity in `match_on` is known and equal (an unknown identity is
  never equal, not even to another unknown);
- it finished strictly before the target starts;
- it measured no subset of the target's holdout;
- it scored at least `min_overlap` of the target's candidates.

Below `min_campaigns` the selection is insufficient and `warm_order` raises
`InsufficientHistoryError`.

## Report (11/12/2026)

**Setup.**

- limen-ml 0.4.0 plus this module, Python 3.13.18, numpy 2.5.5, uv 0.13.10,
  on an x86 Mac.
- Command: `uv run python scripts/compare_warmstart.py`.
- Cost: 26 s of CPU and no money. No LLM, no network, no data download.

**The synthetic families.**

- **Candidates and campaigns.** Each world draws a latent quality per
  candidate. Past campaigns and the target see it through a correlation ρ;
  the rest changes from campaign to campaign.
- **Measurement noise.** Past campaigns carry σ 0.3 of noise on a cheap
  rung. The target carries 0.4, 0.2 and 0.1 on the low, mid and full rungs.
- **Mislabelled history.** ρ = −0.5 is a history that the identities should
  have excluded but did not.
- **Regret.** It is measured against the target's noiseless truth, in units
  of the candidates' spread. Each row covers 400 worlds.

| Strategy, candidates, budget | ρ | Past campaigns | Cold: median regret / P(true best) | Warm: median regret / P(true best) |
|---|---|---|---|---|
| full, 9, 2 evaluations | 0 | 3 | 0.84 / 0.20 | 0.91 / 0.19 |
| full, 9, 2 evaluations | 0.5 | 3 | 0.90 / 0.16 | 0.26 / 0.38 |
| full, 9, 2 evaluations | 0.9 | 3 | 0.75 / 0.24 | 0.00 / 0.80 |
| full, 9, 2 evaluations | −0.5 | 3 | 0.73 / 0.24 | 1.25 / 0.11 |
| full, 40, 5 evaluations | 0.5 | 3 | 0.91 / 0.12 | 0.37 / 0.32 |
| halving, 9, budget 45 (ladder 2.5/12.5/22) | 0.5 | 3 | 0.39 / 0.30 | 0.00 / 0.50 |
| halving, 9, budget 45 | −0.5 | 3 | 0.16 / 0.41 | 0.67 / 0.23 |
| halving, 9, budget 82 (Limen's plan) | any | any | identical | identical |

The script prints every combination of ρ ∈ {0, 0.5, 0.9, −0.5} and 1, 3 or 5
past campaigns.

**What the numbers say.**

- **The gain depends on comparability.** With related campaigns (ρ ≥ 0.5) a
  warm start at the same budget cuts the median regret by more than half.
  With unrelated ones (ρ = 0) it gains nothing.
- **Wrong comparability costs more than a cold start.** With ρ = −0.5 the
  warm start is worse than cold everywhere. This is why identities and the
  history's time cut are checked one by one, and an unknown is never a match.
- **An order matters only where the budget cannot reach every candidate.**
  With Limen's landslide campaign (nine grid points, budget 82 h,
  `config/lab_campaigns.yaml`), the cheap rung screens all nine, and the warm
  and cold winners are the same in every world. A warm start helps the
  standard search at the same budget (four of nine on the full rung), or a
  grid larger than the cheap rung can take.

**Limen's history.**

The history was read only from what Limen already exports in `docs/misure`
(Limen at commit 273261d8), with no database query. On that date:

- There is **one** campaign configuration: landslide,
  `LIMEN_BACKTEST_RAIN_NODE_DEG`, ladder Liguria → Piemonte → Lombardia 2019.
  Flood and wildfire have none, because their backtests do not write the
  metric yet.
- `docs/misure/lab-pianificazione-876.md` reports the infrastructure and **no
  finished campaign**. Running the halving and random campaigns is an
  operator action not yet taken.
- When both run, they are at most two campaigns with the same identity. The
  random one reuses the halving campaign's runs, so it is not independent
  evidence.

**Decision: NO-GO for Limen today.**

- The threshold is three comparable development campaigns, and Limen has
  zero.
- Even with enough history, its only campaign screens its whole grid, so a
  warm start could not change the winner.
- The module stays as a pure tool. When a family reaches three comparable
  development campaigns and a budget that cannot screen every candidate,
  `select` says so, and `compare_cold_warm` measures the gain before anyone
  relies on it.

**Not measured.**

- Real lab runs.
- How the correlation ρ between Limen's campaigns behaves in practice, for
  example between years or regions on the same knob.
- Any learned meta-model: the issue rules it out until simple rules are shown
  to help.

::: limen_ml.warmstart
