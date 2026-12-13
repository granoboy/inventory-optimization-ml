# Independent stock correction (prototype)

## Prerequisites and output

Run `python -m src.stock_correction` after the independent stock assessment and
`current_service_inputs` have completed on the frozen history. The module reads
`sku_correction_inputs`, `sku_curve_features`, the normalized historical series,
the configured weekly profiles, and original training feature ranges. It checks
the frozen `hybrid_operating` model against its manifest and uses it without
fitting, changing the control set, or reading control labels. The database is
opened read-only. No connection to FN and no parameter updates occur.

The operational start is `experiment.calculation_date` (the day after
`history_end_date`), not the March forecast start used in development. Historical
features are unchanged; future seasonality mean, population CV and expected
horizon demand are recomputed from the operational calendar and its ISO week
coefficients, for the existing individual horizon (order period plus extra
stock days). The historical independent target (by default `mean_max`, on five
coverage cycles) is not seasonally normalized by this module. The model's
bootstrap input is calculated on the normalized sales and operational seasonal
coefficients, with the original simulation procedure and deterministic seed.

The prediction checks that each continuous feature lies inside the marginal
min/max of the 372 development SKU features, and the stock-to-demand ratio is
within the original 183-curve training feature range (lower bound zero).
This is a conservative screening rule, NOT evidence of joint feature support,
calendar transfer validity, or reliable prediction for every passing SKU.
The winter operational horizon may be materially different from March and
therefore a substantial fraction of SKU may be blocked. Do not silently relax
this restriction. No independent operational-season accuracy has been established.

## Decision policy

For independently derived integer target stock q, the model predicts service
f(q) and f(q-1). The proposed target setting is f(q) rounded down to one tenth
of a percentage point, and it must be strictly higher than f(q-1). This guards
against an unresolved discrete stock step, conditional on the predicted curve
(and does not guarantee that FN will return q). Both the current setting and
f(q) must lie in the experimentally studied interval, 70–99%. The default
bounds can be narrowed using `optimization.us2_min` and `optimization.us2_max`.
No extrapolation by clipping to these bounds.

The independent feedback is an estimate based on stock, sales, and estimated
lost demand, not the actual FN service, a direct measure of all lost sales, or
proof that the current service setting caused the observed problem. This is
conservative decision support, not causal optimization of all FN parameters.

- Deficit: positive shortage days and estimated lost sales, and estimated
  achieved service at least `deficit_gap_pp` (default 2) below the inferred
  target setting. The present configured setting is not the feedback target.
- Persistent excess: minimum free stock greater than q, or at least
  `excess_days_pct` (default 80) of feedback days above q AND average and most
  recent free stock greater than q. This is a proxy, not FN's excess metric.
- Conflicting deficit and excess signals require review.
- Deadband: hold if |target setting - configured setting| is below
  `deadband_pp` (default 4). This prevents chasing small estimated differences;
  the threshold is a prototype policy, not a statistically calibrated CI.
- Deficit with a higher inferred setting: raise by no more than
  `increase_step_pp` (default 2), and never above the inferred setting.
- Persistent excess with a lower inferred setting and no deficit: decrease
  directly to the inferred setting.
- Without confirmation, keep the present setting; a model direction that
  contradicts the observed inventory signal requires review.
- Invalid data, unsupported features and earlier exclusions are blocked.

Optional overrides for the four policy parameters reside under
`stock_correction` in settings.json; no changes to settings are necessary for the
first prototype run. A recommendation is not an applied change. A future
operator-maintained `reports/private/us2_applied_changes.csv` can record actual
changes using `sku,warehouse_id,applied_date,applied_us2` (ISO date and percentage
points). If a logged setting differs from the current export, review. After a
logged change, the entire feedback period and at least one coverage horizon
must elapse before another recommendation. The current module requires the
original frozen history date and is not an unattended rolling deployment.
A new data snapshot requires a separately validated refresh process.

## Outputs

- `reports/private/stock_correction/us2_recommendations.csv`: all working keys,
  input statuses, operational model context, predicted service at q and q-1,
  action (`increase`, `decrease`, `hold`, `review`, `blocked`), reason, current
  and recommended service, difference in percentage points, and
  `execution_status=recommendation_only`.
- `reports/private/stock_correction/run_metadata.json`: model manifest hash,
  history and forecast dates, policy and reference ranges.

The report is private and is not an FN import file. Repeated execution on
unchanged inputs gives the same recommendations, not cumulative increments.

## Production requirement: adaptive correction step

The prototype uses a fixed upward US2 step of 2 percentage
points, limited by the target setting.

Because the OTZ–US2 relationship is nonlinear, equal US2
increments may produce substantially different stock changes.

The production implementation shall:

- Estimate OTZ corresponding to the current US2.
- Determine an admissible stock increment in units.
- Convert the intermediate OTZ into US2 using the
  SKU-specific predicted curve.
- Limit the resulting US2 increment to the configured
  maximum step and the independently derived target.
- Account for integer stock quantities and curve uncertainty.
- Block correction when the inverse curve is unreliable.
- Evaluate the result before subsequent corrections.

The maximum US2 step is a safety limit, not a mandatory
increment.

This requirement must be implemented and validated before
unattended application of recommendations in ForecastNOW.


## Отдельный вычислительный эксперимент ВКР

Для воспроизведения сценария на дате формирования обучающих кривых
и пороге 1 п.п. используется `python -m src.march_economic_experiment`.
Этот условный расчёт не изменяет эксплуатационный сценарий; см.
[методику экономического эксперимента](march_economic_experiment.md).
