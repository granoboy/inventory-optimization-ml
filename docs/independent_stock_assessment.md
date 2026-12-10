# Independent stock assessment (step 11.3.1, revised)

This experimental module derives demand targets and feedback from actual calendar
history, not FN's probability forecast, its reported OTZ or curve labels. It does
not update FN, train a model, select a winning heuristic or publish private data.

## Input and run

The existing `working_sku` and `demand_time_series` tables/views must have been
rebuilt for the history end in `config/settings.json`. Sales include the accepted
warehouse contour; free stock uses the main warehouse under the existing rules.
No report Efficiency and no control curve files are read.

```bash
python -m pytest tests/test_independent_stock_assessment.py -q
python -m src.independent_stock_assessment
```

The optional `independent_assessment` object in local settings supports these
defaults (no config edit necessary):

```json
{
  "target_horizon_cycles": 5,
  "feedback_days": 90,
  "demand_lookback_days": 180,
  "min_reference_days": 30,
  "min_reference_positive_days": 3,
  "min_target_windows": 3,
  "max_shortage_share": 0.5,
  "validation_windows": 3
}
```

These are preliminary experiment choices, not validated business limits. The feedback and reference lookback remain fixed for this experiment, separate from the target OTZ lookback.

## Target OTZ

For each SKU with horizon H, calculate rolling H-calendar-day sales sums within
the preceding 5 * H calendar days. H equals order period plus extra stock days;
delivery lead time is not included. The multiplier is configurable
(`target_horizon_cycles`); the old fixed `target_lookback_days` setting should
be removed if previously added. Examples: H=11 gives 55 days; H=18 gives 90;
H=44 gives 220. Overlapping windows estimate the distribution rather than
constituting independent samples. Admit only complete consecutive windows whose
days have known strictly positive free stock and are classified non-shortage.
This is stricter than the FN preparation pipeline: restored rows with compressed
calendar time, filtered sales, and forecast values are not inputs here. Require
at least 3 usable windows and at least two nonoverlapping usable windows. No
positive observed demand => no recommendation, not automatic zero stock.

Compare ceiling-rounded arithmetic mean, half-sum of mean and maximum,
80th percentile (linear interpolation) and mean weighted linearly by recency of
window end. All outputs are item units. The target comparison deliberately uses
raw sales, not current FN weekly profiles, which may contain information not
available at historical origins. Seasonality is not yet incorporated into these
heuristics; assess results before adding a standalone seasonal correction.

## Paired retrospective experiment

For each SKU, take three consecutive nonoverlapping H-day validation intervals
ending at the history end. Fit each target using only observations preceding
that interval, using its own 5 * H lookback. The complete experiment requires
(5+3)*H classified history days at the longest horizon (352 for H=44).
If the configured lookback and number of folds exceed the available classified
history, stop rather than silently shorten the period. Score only completely usable validation intervals. All four
methods see the same cases. Mean absolute, under- and over-target errors and
coverage are averaged within SKU first; simulated volume fill is volume-weighted
sum(min(target, demand))/sum(demand), not actual historical fill or measured
inventory savings. Report the coverage and selection bias: fully available
windows may underrepresent high-demand periods; the existing working assortment
is selected at the snapshot date. These comparisons do not establish economic
optimality or replace a future temporal validation. No automatic method choice.

## Independent feedback

For each shortage day in the last 90 calendar days, estimate lost sales as
max(0, past 180-day mean of sales on non-shortage days with positive free stock
minus that day's sales). The reference strictly precedes the day and must have
at least 30 usable days and 3 positive-sales days. Unclassified days or missing
references make the period unreliable. Do not equate missing estimates with zero.
A shortage share >= 50% is a separate low-reliability status; it does not
zero out lost demand. With no demand evidence do not claim perfect service.

For reliable periods estimated actual US2 = 100 * sales / (sales + estimated
lost sales). This is an estimate, not observed unmet orders or a reproduced
FN output; its definition is conditional on existing warehouse and shortage
classification rules. Past sales even with positive closing stock may be
censored, and changing seasonal demand may bias this estimate. The model
uncertainty must limit automatic changes.

Also compute minimum, average and current free stock, and shares of days above
each candidate current OTZ over the 90-day window. These are descriptive
signals, not a causal diagnosis or a claim that the historical current target
was unchanged. No current OTZ from FN is required. Later combine persistent
stock excess, service evidence, the ML-implied target US2, current configured
US2, sufficient post-change history, and supply/parameter checks before
recommending changes.

Output tables: `sku_independent_targets`, `stock_target_backtest`,
`sku_independent_effectiveness`. Only these tables and session temporary tables
are created/replaced. No existing pipeline tables, models or controls are changed.
