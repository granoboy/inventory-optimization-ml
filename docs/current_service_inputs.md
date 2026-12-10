# Configured US2 and correction inputs (11.3.2)

The frozen experiment does not need to be rerun. Use the updated private
parameters.xlsx from the same FN snapshot, with the column
"Уровень сервиса I рода". Its meaning as the configured second-kind service
level in this installation was confirmed by the operator. Do not treat it as
historical actual service.

The import is independent of the existing data_loader invocation. It reads
Sheet1, maps headers rather than position, reads Excel percentage formatting,
and accepts explicit percent text or percentage-point numbers. Unformatted
fractions between 0 and 1 are ambiguous in automatic mode and blocked instead
of guessing. The operator can explicitly specify the export units:
`--service-units fraction` converts unformatted 0..1 values to 0..100;
`--service-units percentage_points` treats them as percentage points. A fraction
mode value outside 0..1 is rejected. Excel percentage format and explicit
percent text are handled separately and never multiplied twice. The choice can
also be saved as `stock_correction.current_service_units` in local configuration;
the CLI overrides it.
Missing and invalid values are also blocked, not replaced by factory settings.

Match exact code and warehouse name to working_sku. The relevant historical
settings must agree with the previously loaded snapshot. Check hierarchy flag,
actuality, sales minimum, extra stock, order schedule, weekly profile, analysis
period, shortage threshold, outlier filtering, restoration and liquidity group.
Rows with changed settings or absent keys cannot proceed automatically. This
cannot prove that other, not exported FN settings are unchanged.

Use stock_correction.target_method in config/settings.json to set a business
heuristic, if desired:

```json
"stock_correction": {
  "target_method": "mean_max"
}
```

Allowed values mean, mean_max, p80, weighted_mean. Default mean_max is the
original business heuristic and gave the best simulated fill on the paired
historical cases; it also had the greatest average excess requirement. This is
a tradeoff, not proof of optimality. No control labels are selected or read.

Run:

```bash
python -m pytest tests/test_current_service_inputs.py -q
python -m src.current_service_inputs --service-units fraction
```

New tables (all working SKU keys are retained):
- sku_current_service: imported configured US2 in percentage points, status,
  changed settings.
- sku_correction_inputs: selected OTZ, actual service estimate, independent
  stock metrics, configured US2, candidate eligibility and readiness status.

The input snapshot date and horizon must match independent assessment.
Only main report-candidate SKUs with ready target, feedback and parameter
status proceed. No inferred recommendation is yet produced. "actual below
setting", "persistent excess" and share of days above target are descriptive
signals, not automatic diagnoses. For downstream prediction, align features
and seasonal horizon with the target date; the frozen experimental March
forecast is not the December operational horizon. No source or frozen model
table is changed, and no FN parameter is written.
