"""Reproduce the thesis snapshot experiment; no live FN writes or model fitting."""
from dataclasses import replace
import json
import math

import duckdb
import numpy as np
import pandas as pd

from .stock_correction import (
    ROOT, KEY, PRIMARY, HISTORY_FEATURES, MODEL_FEATURES, CURVE_KEYS,
    Policy, load_config, load_frozen_model, reference_bounds,
    seasonal_context, outside_support, stable_seed, simulate_demand,
    simulated_service, predict_hybrid, predict_targets, recommendations,
    load_applied_log, sha,
)


def experiment_policy(config):
    return replace(Policy.from_config(config), deadband_pp=1.0)


def invert_minimum(service_at, us2, q_max, tol=1e-6):
    """Minimum positive integer stock achieving US2 in the supported range."""
    if q_max < 1:
        raise ValueError("invalid_stock_range")
    if service_at(q_max) < us2 - tol:
        raise ValueError("unreachable_us2")
    left, right = 1, q_max
    while left < right:
        mid = (left + right) // 2
        if service_at(mid) >= us2 - tol:
            right = mid
        else:
            left = mid + 1
    if service_at(left) < us2 - tol or (
        left > 1 and service_at(left - 1) >= us2 - tol
    ):
        raise ValueError("invalid_inverse")
    return left


def financial_inputs(con, keys, raw_path):
    """Latest positive purchase price and physical stock as of history end."""
    con.register("econ_keys", keys[KEY + ["history_end"]])
    try:
        prices = con.execute("""
            WITH raw AS (
                SELECT TRIM("Артикул") AS sku,
                    TRIM("Склад") AS warehouse_id,
                    TRY_CAST("Дата" AS DATE) AS date,
                    TRY_CAST("Цена закупки" AS DOUBLE) AS purchase_price
                FROM read_csv(?, delim=';', header=true, all_varchar=true)
            )
            SELECT k.sku, k.warehouse_id,
                ARG_MAX(r.purchase_price, r.date)
                    FILTER (WHERE r.purchase_price > 0) AS purchase_price
            FROM econ_keys k LEFT JOIN raw r
                ON k.sku=r.sku AND k.warehouse_id=r.warehouse_id
                AND r.date <= CAST(k.history_end AS DATE)
            GROUP BY k.sku,k.warehouse_id
        """, [str(raw_path)]).df()
        stock = con.execute("""
            SELECT k.sku,k.warehouse_id,ARG_MAX(h.stock,h.date) AS physical_stock
            FROM econ_keys k LEFT JOIN sales_history h
                ON k.sku=h.sku AND k.warehouse_id=CAST(h.warehouse_id AS VARCHAR)
                AND h.date <= CAST(k.history_end AS DATE)
            GROUP BY k.sku,k.warehouse_id
        """).df()
        return prices.merge(stock, on=KEY, validate="one_to_one")
    finally:
        con.unregister("econ_keys")


def invert_row(row, source, history, profile, model, bounds, xyz, start, policy):
    out = {k: source[k] for k in KEY + ["action", "current_us2",
        "recommended_us2", "target_otz", "purchase_price"]}
    out.update(status="invalid_context", reproduction_error_pp=np.nan,
               estimated_current_otz=np.nan, estimated_recommended_otz=np.nan,
               delta_otz=np.nan, delta_stock_value=np.nan)
    try:
        if history is None or profile is None:
            raise ValueError("missing_context")
        r, c = seasonal_context(row, profile, start)
        if not len(history) or not np.isclose(history.mean(), r["daily_mean"], rtol=1e-7, atol=1e-9):
            raise ValueError("invalid_demand_history")
        if outside_support(r, bounds, xyz):
            raise ValueError("outside_development_range")
        samples = simulate_demand(history, c, stable_seed(tuple(r[k] for k in CURVE_KEYS)))
        expected = r["expected_horizon_demand"]
        q_max = math.floor(expected * bounds["target_coverage_ratio"][1])

        def predict_at(stocks):
            stocks = list(map(int, stocks))
            services = simulated_service(samples, stocks)
            points = []
            for stock, service in zip(stocks, services):
                point = {k: r[k] for k in MODEL_FEATURES + KEY}
                point.update(target_otz=stock, target_coverage_ratio=stock/expected,
                             empirical_bootstrap=float(service))
                points.append(point)
            values = np.asarray(predict_hybrid(model, pd.DataFrame(points)), float).reshape(-1)
            if not np.isfinite(values).all():
                raise ValueError("invalid_prediction")
            return values

        q = int(row["target_otz"])
        lo, hi = predict_at([q-1, q])
        error = max(abs(lo-source["predicted_previous_us2"]), abs(hi-source["predicted_target_us2"]))
        out["reproduction_error_pp"] = error
        if error > 1e-5:
            raise ValueError("reproduction_mismatch")
        current, recommended = float(source["current_us2"]), float(source["recommended_us2"])
        if not all(policy.min_us2 <= v <= policy.max_us2 for v in (current, recommended)):
            raise ValueError("outside_us2_range")
        if q_max < 1:
            raise ValueError("invalid_stock_range")
        grid = np.unique(np.linspace(1, q_max, 20).astype(int))
        values = predict_at(grid)
        if (np.diff(values) < -1e-6).any():
            raise ValueError("non_monotonic_curve")
        cache = dict(zip(grid, values))

        def service_at(stock):
            if stock not in cache:
                cache[stock] = predict_at([stock])[0]
            return cache[stock]

        before = invert_minimum(service_at, current, q_max)
        after = invert_minimum(service_at, recommended, q_max)
        delta = after-before
        if (source["action"] == "decrease" and delta > 0 or
                source["action"] == "increase" and delta < 0):
            raise ValueError("direction_mismatch")
        price = float(source["purchase_price"])
        if not np.isfinite(price) or price <= 0:
            raise ValueError("invalid_purchase_price")
        out.update(status="calculated", estimated_current_otz=before,
                   estimated_recommended_otz=after, delta_otz=delta,
                   delta_stock_value=delta*price)
    except ValueError as exc:
        out["status"] = str(exc)
    return out


def potential_profit(con, keys, raw_path):
    """Value historical estimated lost sales in the matching observed-sales scope."""
    con.register("profit_keys", keys)
    try:
        return con.execute("""
            WITH keys AS (
                SELECT sku,warehouse_id,observed_sales,estimated_lost_sales,feedback_days,
                    CAST(history_end AS DATE) AS end_date,
                    CAST(history_end AS DATE)-CAST(feedback_days AS INTEGER)+1 AS start_date
                FROM profit_keys
            ), scope AS (
                SELECT DISTINCT k.sku,k.warehouse_id AS main_warehouse_id,
                    CAST(h.warehouse_id AS VARCHAR) AS warehouse_id
                FROM keys k JOIN working_history h ON k.sku=h.sku
            ), raw AS (
                SELECT TRIM("Артикул") AS sku,TRIM("Склад") AS warehouse_id,
                    TRY_CAST("Дата" AS DATE) AS date,
                    TRY_CAST("Кол-во" AS DOUBLE) AS sales,
                    TRY_CAST("Прибыль" AS DOUBLE) AS profit
                FROM read_csv(?,delim=';',header=true,all_varchar=true)
                WHERE TRIM("Артикул") IN (SELECT sku FROM keys)
            ), totals AS (
                SELECT k.sku,k.warehouse_id,k.observed_sales,k.estimated_lost_sales,k.feedback_days,
                    SUM(r.sales) AS scope_sales,SUM(r.profit) AS scope_profit,
                    SUM(r.sales) FILTER (WHERE r.warehouse_id=k.warehouse_id) AS main_sales,
                    SUM(r.profit) FILTER (WHERE r.warehouse_id=k.warehouse_id) AS main_profit
                FROM keys k LEFT JOIN scope s
                    ON k.sku=s.sku AND k.warehouse_id=s.main_warehouse_id
                LEFT JOIN raw r ON r.sku=s.sku AND r.warehouse_id=s.warehouse_id
                    AND r.date BETWEEN k.start_date AND k.end_date
                GROUP BY k.sku,k.warehouse_id,k.observed_sales,k.estimated_lost_sales,k.feedback_days
            ), margins AS (
                SELECT *,CASE
                    WHEN ABS(scope_sales-observed_sales)<0.001 THEN scope_profit/NULLIF(scope_sales,0)
                    WHEN ABS(main_sales-observed_sales)<0.001 THEN main_profit/NULLIF(main_sales,0)
                END AS profit_per_unit FROM totals
            ) SELECT *,estimated_lost_sales*profit_per_unit AS estimated_lost_profit,
                estimated_lost_sales*profit_per_unit*365/feedback_days AS annual_lost_profit
            FROM margins
        """, [str(raw_path)]).df()
    finally:
        con.unregister("profit_keys")


def run():
    config = load_config()
    policy = experiment_policy(config)
    end = pd.Timestamp(config["experiment"]["history_end_date"])
    private = ROOT/"reports/private"
    bundle = private/"final_curve_models"
    model, manifest, manifest_hash = load_frozen_model(bundle, end)
    start = pd.Timestamp(manifest["forecast_start"])
    raw_path = ROOT/config["paths"]["sales_history"]
    db_path = ROOT/config["paths"]["database"]
    out = private/"march_economic_experiment"
    out.mkdir(parents=True, exist_ok=True)
    print("History end:", end.date(), "Forecast start:", start.date(), flush=True)
    print("Policy:", policy)
    with duckdb.connect(str(db_path), read_only=True) as con:
        inputs = con.execute("SELECT * FROM sku_correction_inputs ORDER BY sku,warehouse_id").df()
        expected = con.execute("SELECT sku,warehouse_id FROM working_sku ORDER BY sku,warehouse_id").df()
        if (inputs.empty or inputs.duplicated(KEY).any() or not inputs[KEY].equals(expected)
                or not pd.to_datetime(inputs.history_end).eq(end).all()
                or not inputs.target_method.eq(config.get("stock_correction", {}).get("target_method", "mean_max")).all()):
            raise ValueError("Correction inputs incomplete or stale")
        features = con.execute("SELECT * FROM sku_curve_features").df()
        training = con.execute("SELECT sku,forecast_start,target_coverage_ratio FROM curve_training_data").df()
        bounds, xyz = reference_bounds(features, training, manifest)
        history = con.execute("""SELECT h.sku,h.warehouse_id,h.series_index,h.normalized_sales
            FROM seasonality_adjusted_demand_series h JOIN sku_correction_inputs i
            USING (sku,warehouse_id) WHERE i.input_status='ready_for_prediction'""").df()
        profiles = con.execute("""SELECT p.sku,p.warehouse_id,w.week_number,w.effective_coefficient
            FROM sku_seasonality_profiles p JOIN weekly_seasonality_profiles w USING (profile_id)
            JOIN sku_correction_inputs i USING (sku,warehouse_id)
            WHERE i.input_status='ready_for_prediction'""").df()
        if profiles.duplicated(KEY+["week_number"]).any() or history.duplicated(KEY+["series_index"]).any():
            raise ValueError("Duplicate model context rows")
        log = load_applied_log(private/"us2_applied_changes.csv", end)
        pred = predict_targets(inputs, features, history, profiles, model, bounds, xyz, start)
        result = recommendations(inputs, pred, policy, log)
        result[KEY] = result[KEY].astype(str)
        result = result.merge(financial_inputs(con, result, raw_path), on=KEY, validate="one_to_one")
        result["stock_value"] = result.physical_stock*result.purchase_price
        result["mean_excess_value"] = (result.mean_free_stock-result.target_otz).clip(lower=0)*result.purchase_price
        result["persistent_excess_value"] = (result.min_free_stock-result.target_otz).clip(lower=0)*result.purchase_price
        result.to_csv(out/"us2_recommendations.csv", index=False)
        print("\n=== PREDICTION COVERAGE ===\n", result.prediction_status.value_counts().to_string())
        print("\n=== ACTIONS ===\n", result.action.value_counts().to_string())
        print("\n=== DECISION REASONS ===\n", result.groupby(["action", "reason"]).size().to_string())
        rec = result[result.action.isin(["decrease", "increase"])].copy()
        print("\n=== RECOMMENDATION ECONOMICS ===\n", rec.groupby("action").agg(
            sku_count=("sku", "count"), stock_value=("stock_value", "sum"),
            mean_excess_value=("mean_excess_value", "sum"),
            persistent_excess_value=("persistent_excess_value", "sum")).round(2).to_string())
        ctx = inputs.merge(features[KEY+HISTORY_FEATURES+["daily_mean"]].drop(columns=["horizon_days"]),
                           on=KEY, how="left", validate="one_to_one")
        ctx = ctx[pd.MultiIndex.from_frame(ctx[KEY].astype(str)).isin(pd.MultiIndex.from_frame(rec[KEY]))]
        if len(ctx) != len(rec):
            raise ValueError("Incomplete inversion context")
        hist = {key:g.sort_values("series_index").normalized_sales.dropna().to_numpy(float)
                for key,g in history.groupby(KEY,sort=False)}
        prof = {key:dict(zip(g.week_number,g.effective_coefficient)) for key,g in profiles.groupby(KEY,sort=False)}
        lookup = {tuple(r[k] for k in KEY):r for r in rec.to_dict("records")}
        rows = []
        for n,row in enumerate(ctx.to_dict("records"), 1):
            key = tuple(row[k] for k in KEY)
            rows.append(invert_row(row, lookup[tuple(map(str,key))], hist.get(key), prof.get(key),
                                   model,bounds,xyz,start,policy))
            if n%100 == 0 or n == len(ctx):
                print(f"Processed: {n}/{len(ctx)}", flush=True)
        columns = KEY+["action","current_us2","recommended_us2","target_otz","purchase_price","status",
                       "reproduction_error_pp","estimated_current_otz","estimated_recommended_otz","delta_otz","delta_stock_value"]
        df = pd.DataFrame(rows, columns=columns)
        df.to_csv(out/"economic_otz.csv", index=False)
        valid = df[df.status.eq("calculated")].copy()
        valid["current_otz_value"] = valid.estimated_current_otz*valid.purchase_price
        valid["recommended_otz_value"] = valid.estimated_recommended_otz*valid.purchase_price
        print("\n=== INVERSION COVERAGE ===\n", pd.crosstab(df.action, df.status).to_string())
        print("\n=== ECONOMIC OTZ SUMMARY ===\n", valid.groupby("action").agg(
            sku_count=("sku","count"), current_otz_units=("estimated_current_otz","sum"),
            recommended_otz_units=("estimated_recommended_otz","sum"), delta_otz_units=("delta_otz","sum"),
            current_otz_value=("current_otz_value","sum"), recommended_otz_value=("recommended_otz_value","sum"),
            delta_stock_value=("delta_stock_value","sum"), unchanged_otz=("delta_otz",lambda s:(s==0).sum()),
            max_reproduction_error_pp=("reproduction_error_pp","max")).round(4).to_string())
        release = -valid.loc[valid.action.eq("decrease"),"delta_stock_value"].sum()
        investment = valid.loc[valid.action.eq("increase"),"delta_stock_value"].sum()
        net = release-investment
        print(f"\nNet OTZ value reduction: {net:,.2f} RUB")
        for k in (.25,.5,1.):
            print(f"Scenario {k:.0%}: capital={net*k:,.2f}; annual effect={net*k*.22:,.2f} RUB/year")
        increase = valid[valid.action.eq("increase") & valid.delta_otz.gt(0)].merge(
            rec[KEY+["history_end","feedback_days","observed_sales","estimated_lost_sales"]],
            on=KEY,validate="one_to_one")
        if not increase.empty:
            profit = potential_profit(con,increase,raw_path)
            profit.to_csv(out/"economic_lost_profit.csv", index=False)
            print(f"\nProfit data coverage: {profit.profit_per_unit.notna().sum()}/{len(profit)}")
            print("Historical lost profit:", round(profit.estimated_lost_profit.sum(min_count=1),2))
            print("Annual lost profit potential:", round(profit.annual_lost_profit.sum(min_count=1),2))
        else:
            print("No calculated positive OTZ changes; lost profit not estimated")
    if sha(bundle/"manifest.json") != manifest_hash or sha(bundle/(PRIMARY+".cbm")) != manifest["files"][PRIMARY+".cbm"]:
        raise ValueError("Frozen model changed during inference")
    metadata = dict(history_end=str(end.date()), forecast_start=str(start.date()),
        scope="conditional_snapshot_experiment", model=PRIMARY, model_manifest_sha256=manifest_hash,
        policy=vars(policy), bounds=bounds, automatic_application=False,
        annual_cost_of_capital=.22, capital_realization_scenarios=[.25,.5,1.])
    (out/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("\nSaved:", out, "\nModel unchanged; FN writes: 0")


if __name__ == "__main__":
    run()
