"""Independent, history-only stock target and effectiveness diagnostics.

No FN forecast, reported OTZ or curve labels are read. All dates in the
heuristic backtest are calendar dates, never compressed restored-series indices.
"""
import time
from dataclasses import dataclass

import duckdb

from .data_loader import ROOT, load_config
from .time_series import get_classification_bounds

METHODS = ("mean", "mean_max", "p80", "weighted_mean")


@dataclass(frozen=True)
class Settings:
    target_horizon_cycles: int = 5
    feedback_days: int = 90
    demand_lookback_days: int = 180
    min_reference_days: int = 30
    min_reference_positive_days: int = 3
    min_target_windows: int = 3
    max_shortage_share: float = 0.5
    validation_windows: int = 3

    @classmethod
    def from_config(cls, config):
        s = cls(**config.get("independent_assessment", {}))
        for key in ("target_horizon_cycles", "feedback_days",
                    "demand_lookback_days", "min_reference_days",
                    "min_reference_positive_days", "min_target_windows",
                    "validation_windows"):
            value = getattr(s, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if s.target_horizon_cycles < 2:
            raise ValueError("At least two target horizons are required")
        if not 0 < s.max_shortage_share <= 1:
            raise ValueError("max_shortage_share must be in (0, 1]")
        if s.min_reference_days > s.demand_lookback_days:
            raise ValueError("Reference days exceed reference lookback")
        return s


def validate_history(con, end):
    dups, invalid = con.execute("""
        SELECT COUNT(*) - COUNT(DISTINCT (sku, warehouse_id, date)),
            COUNT(*) FILTER (WHERE date IS NULL OR sku IS NULL
                OR warehouse_id IS NULL OR sales IS NULL OR sales < 0
                OR (free_stock < 0)
                OR (stock_known IS DISTINCT FROM (free_stock IS NOT NULL)))
        FROM demand_time_series WHERE date <= ? OR date IS NULL
    """, [end]).fetchone()
    latest = con.execute("SELECT MAX(date) FROM demand_time_series WHERE date <= ?",[end]).fetchone()[0]
    if latest != end:
        raise ValueError("Classified history does not reach configured history end")
    if dups or invalid:
        raise ValueError(f"Invalid daily history: duplicates={dups}, invalid={invalid}")
    bad = con.execute("""
        SELECT COUNT(*) FROM working_sku WHERE horizon_days IS NULL
            OR horizon_days <= 0 OR horizon_days <> FLOOR(horizon_days)
    """).fetchone()[0]
    if bad:
        raise ValueError("Invalid working SKU horizon")
    if con.execute("""
        SELECT COUNT(*) FROM (
            SELECT sku, warehouse_id FROM working_sku
            GROUP BY ALL HAVING COUNT(*) <> 1
        )
    """).fetchone()[0]:
        raise ValueError("Duplicate working SKU keys")


def prepare_windows(con, s, end):
    # A fully observed window never includes shortage, unknown stock, or
    # zero closing free stock (possible partial-day censoring).
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _assessment_windows AS
        WITH base AS (
            SELECT d.sku, d.warehouse_id, d.date, d.sales,
                CAST(w.horizon_days AS INTEGER) AS h,
                (d.is_shortage IS FALSE AND d.stock_known
                    AND d.free_stock > 0) AS observed
            FROM demand_time_series d JOIN working_sku w
                USING (sku, warehouse_id)
            WHERE d.date <= ?
              AND d.date >= CAST(? AS DATE)
                  - (({s.target_horizon_cycles} + {s.validation_windows}) * w.horizon_days)
                    * INTERVAL '1 day'
        ), rolling AS (
            SELECT *, COUNT(*) OVER win AS days,
                COUNT(*) FILTER (WHERE observed) OVER win AS observed_days,
                MIN(date) OVER win AS first_day,
                SUM(sales) OVER win AS volume
            FROM base
            WINDOW win AS (PARTITION BY sku, warehouse_id ORDER BY date
                ROWS BETWEEN (h - 1) PRECEDING AND CURRENT ROW)
        )
        SELECT sku, warehouse_id, date, h, volume
        FROM rolling
        WHERE days = h AND observed_days = h
            AND DATE_DIFF('day', first_day, date) = h - 1
    """, [end, end])


def create_targets(con, s, end):
    # origin = final day known at prediction time. Validation labels are
    # looked up only after all predictors have been computed.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _assessment_origins AS
        SELECT sku, warehouse_id, CAST(horizon_days AS INTEGER) AS h, fold,
            CAST(horizon_days AS INTEGER) * {s.target_horizon_cycles} AS target_lookback_days,
            CAST(? AS DATE) - CAST(fold * horizon_days AS INTEGER) AS origin
        FROM working_sku CROSS JOIN RANGE({s.validation_windows+1}) a(fold)
    """, [end])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _assessment_predictions AS
        WITH summary AS (
            SELECT o.sku, o.warehouse_id, o.h, o.fold, o.origin, o.target_lookback_days,
                COUNT(w.date) AS usable_windows,
                DATE_DIFF('day', MIN(w.date), MAX(w.date)) AS window_span,
                AVG(w.volume) AS mean_volume,
                MAX(w.volume) AS max_volume,
                QUANTILE_CONT(w.volume, 0.8) AS p80_volume,
                SUM(w.volume * (1.0 + DATE_DIFF('day',
                    o.origin - o.target_lookback_days, w.date)))
                / NULLIF(SUM(1.0 + DATE_DIFF('day',
                    o.origin - o.target_lookback_days, w.date)), 0)
                    AS weighted_volume
            FROM _assessment_origins o
            LEFT JOIN _assessment_windows w ON w.sku = o.sku
                AND w.warehouse_id = o.warehouse_id
                AND w.date BETWEEN o.origin - o.target_lookback_days + o.h
                    AND o.origin
            GROUP BY o.sku, o.warehouse_id, o.h, o.fold, o.origin, o.target_lookback_days
        )
        SELECT *, CASE
            WHEN usable_windows < {s.min_target_windows}
                OR COALESCE(window_span, 0) < h
                THEN 'insufficient_observed_windows'
            WHEN max_volume <= 0 THEN 'no_observed_demand'
            ELSE 'ready' END AS target_status,
            CASE WHEN target_status = 'ready' THEN CEIL(mean_volume)::BIGINT END AS target_mean,
            CASE WHEN target_status = 'ready' THEN CEIL((mean_volume + max_volume)/2)::BIGINT END AS target_mean_max,
            CASE WHEN target_status = 'ready' THEN CEIL(p80_volume)::BIGINT END AS target_p80,
            CASE WHEN target_status = 'ready' THEN CEIL(weighted_volume)::BIGINT END AS target_weighted_mean
        FROM summary
    """)
    con.execute("""
        CREATE OR REPLACE TABLE sku_independent_targets AS
        SELECT * EXCLUDE(fold) FROM _assessment_predictions WHERE fold=0
    """)
    con.execute("""
        CREATE OR REPLACE TABLE stock_target_backtest AS
        SELECT p.*, w.volume AS observed_future_demand
        FROM _assessment_predictions p
        LEFT JOIN _assessment_windows w ON w.sku=p.sku
            AND w.warehouse_id=p.warehouse_id
            AND w.date=p.origin+p.h
        WHERE p.fold > 0
    """)


def create_effectiveness(con, s, end):
    # A separate past-only reference, independent of FN and the target method.
    # No target-based imputation, no clipping lost demand by FN's threshold.
    con.execute(f"""
        CREATE OR REPLACE TABLE sku_independent_effectiveness AS
        WITH reference AS (
            SELECT sku, warehouse_id, date, sales, free_stock, stock_known, is_shortage,
                AVG(sales) FILTER (WHERE is_shortage IS FALSE AND free_stock > 0)
                    OVER win AS baseline,
                COUNT(*) FILTER (WHERE is_shortage IS FALSE AND free_stock > 0)
                    OVER win AS reference_days,
                COUNT(*) FILTER (WHERE is_shortage IS FALSE AND free_stock > 0
                    AND sales > 0) OVER win AS reference_positive_days
            FROM demand_time_series
            WHERE date BETWEEN CAST(? AS DATE)
                - ({s.feedback_days} + {s.demand_lookback_days}) * INTERVAL '1 day' AND ?
            WINDOW win AS (PARTITION BY sku, warehouse_id ORDER BY date
                RANGE BETWEEN INTERVAL '{s.demand_lookback_days} days' PRECEDING
                          AND INTERVAL '1 day' PRECEDING)
        ), daily AS (
            SELECT *, CASE
                WHEN is_shortage IS FALSE THEN 0.0
                WHEN is_shortage IS TRUE AND baseline > 0
                    AND reference_days >= {s.min_reference_days}
                    AND reference_positive_days >= {s.min_reference_positive_days}
                    THEN GREATEST(0.0, baseline - sales)
                ELSE NULL END AS lost
            FROM reference WHERE date > CAST(? AS DATE) - {s.feedback_days}
        ), aggregated AS (
            SELECT w.sku, w.warehouse_id, COUNT(d.date) AS history_days,
                COUNT(*) FILTER (WHERE d.stock_known) AS known_stock_days,
                COUNT(*) FILTER (WHERE d.is_shortage IS TRUE) AS shortage_days,
                COUNT(d.date) - COUNT(d.lost) AS unestimated_days,
                SUM(d.sales) AS observed_sales, SUM(d.lost) AS partial_lost_sales,
                MIN(d.free_stock) AS min_free_stock,
                CASE WHEN MAX(t.target_mean) IS NOT NULL
                    AND COUNT(d.date) = {s.feedback_days}
                    AND COUNT(d.free_stock) = {s.feedback_days}
                    THEN 100.0 * COUNT(*) FILTER (WHERE d.free_stock > t.target_mean)
                         / {s.feedback_days} END AS above_mean_pct,
                CASE WHEN MAX(t.target_mean_max) IS NOT NULL
                    AND COUNT(d.date) = {s.feedback_days}
                    AND COUNT(d.free_stock) = {s.feedback_days}
                    THEN 100.0 * COUNT(*) FILTER (WHERE d.free_stock > t.target_mean_max)
                         / {s.feedback_days} END AS above_mean_max_pct,
                CASE WHEN MAX(t.target_p80) IS NOT NULL
                    AND COUNT(d.date) = {s.feedback_days}
                    AND COUNT(d.free_stock) = {s.feedback_days}
                    THEN 100.0 * COUNT(*) FILTER (WHERE d.free_stock > t.target_p80)
                         / {s.feedback_days} END AS above_p80_pct,
                CASE WHEN MAX(t.target_weighted_mean) IS NOT NULL
                    AND COUNT(d.date) = {s.feedback_days}
                    AND COUNT(d.free_stock) = {s.feedback_days}
                    THEN 100.0 * COUNT(*) FILTER (WHERE d.free_stock > t.target_weighted_mean)
                         / {s.feedback_days} END AS above_weighted_mean_pct,
                AVG(d.free_stock) AS mean_free_stock,
                ARG_MAX(d.free_stock, d.date) FILTER (WHERE d.date = ?) AS current_free_stock
            FROM working_sku w LEFT JOIN daily d USING (sku, warehouse_id)
            LEFT JOIN sku_independent_targets t USING (sku, warehouse_id)
            GROUP BY w.sku, w.warehouse_id
        )
        SELECT *, CAST(? AS DATE) AS history_end,
            {s.feedback_days} AS feedback_days,
            CASE WHEN history_days <> {s.feedback_days}
                OR known_stock_days <> {s.feedback_days} OR unestimated_days > 0
                    THEN 'insufficient_history'
                WHEN shortage_days / {float(s.feedback_days)} >= {s.max_shortage_share}
                    THEN 'high_shortage'
                WHEN COALESCE(observed_sales + partial_lost_sales, 0) <= 0
                    THEN 'no_observed_demand'
                ELSE 'ready' END AS feedback_status,
            CASE WHEN history_days = {s.feedback_days} AND unestimated_days = 0
                AND known_stock_days = {s.feedback_days}
                THEN partial_lost_sales END AS estimated_lost_sales,
            CASE WHEN feedback_status = 'ready'
                THEN 100.0 * observed_sales / (observed_sales + partial_lost_sales)
                END AS estimated_actual_us2
        FROM aggregated
    """, [end, end, end, end, end])


def backtest_summary(con):
    return con.execute("""
        WITH cases AS (
            SELECT b.sku, b.warehouse_id, b.observed_future_demand AS demand,
                m.method, m.q AS predicted
            FROM stock_target_backtest b
            CROSS JOIN LATERAL (VALUES
                ('mean', target_mean), ('mean_max', target_mean_max),
                ('p80', target_p80), ('weighted_mean', target_weighted_mean)
            ) m(method, q)
            WHERE b.target_status='ready' AND b.observed_future_demand IS NOT NULL
        ), per_sku AS (
            SELECT sku, warehouse_id, method, COUNT(*) AS cases,
                AVG(ABS(predicted-demand)) AS mae,
                AVG(GREATEST(demand-predicted, 0)) AS under_units,
                AVG(GREATEST(predicted-demand, 0)) AS over_units,
                AVG(CAST(predicted>=demand AS DOUBLE)) AS covered,
                SUM(LEAST(predicted,demand)) AS served, SUM(demand) AS demand
            FROM cases GROUP BY sku, warehouse_id, method
        )
        SELECT method, COUNT(*) AS skus, SUM(cases) AS cases,
            AVG(mae) AS mae_units, AVG(under_units) AS under_units,
            AVG(over_units) AS over_units, 100*AVG(covered) AS covered_pct,
            100*SUM(served)/NULLIF(SUM(demand),0) AS simulated_fill_pct
        FROM per_sku GROUP BY method ORDER BY method
    """).df()


def run():
    config = load_config()
    s = Settings.from_config(config)
    start, end = get_classification_bounds(config)
    started = time.perf_counter()
    with duckdb.connect(str(ROOT/config["paths"]["database"])) as con:
        validate_history(con, end)
        max_horizon = con.execute("SELECT MAX(horizon_days) FROM working_sku").fetchone()[0]
        if max_horizon is None:
            raise ValueError("Working SKU selection is empty")
        required_days = max(s.feedback_days+s.demand_lookback_days,
                            int(max_horizon)*(s.target_horizon_cycles+s.validation_windows))
        if (end-start).days+1 < required_days:
            raise ValueError(f"Classified history too short: need {required_days} days "
                             "for configured lookbacks and validation")
        con.execute("BEGIN")
        try:
            prepare_windows(con, s, end)
            create_targets(con, s, end)
            create_effectiveness(con, s, end)
            print("=== TARGET LOOKBACK BY HORIZON ===")
            print(con.execute("""
                SELECT h AS horizon_days, target_lookback_days, COUNT(*) AS sku_count
                FROM sku_independent_targets GROUP BY 1,2 ORDER BY 1
            """).df().to_string(index=False))
            print("\n=== TARGET AVAILABILITY ===")
            print(con.execute("""
                SELECT target_status, COUNT(*) AS sku_count,
                    AVG(usable_windows) AS mean_windows
                FROM sku_independent_targets GROUP BY 1 ORDER BY 1
            """).df().to_string(index=False))
            print("\n=== BACKTEST COVERAGE ===")
            print(con.execute("""
                SELECT fold, COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE target_status='ready') AS predicted,
                    COUNT(observed_future_demand) AS observed,
                    COUNT(*) FILTER (WHERE target_status='ready'
                        AND observed_future_demand IS NOT NULL) AS scored
                FROM stock_target_backtest GROUP BY 1 ORDER BY 1
            """).df().to_string(index=False))
            print("\n=== PAIRED HISTORICAL BACKTEST ===")
            print(backtest_summary(con).round(4).to_string(index=False))
            print("\n=== INDEPENDENT FEEDBACK ===")
            print(con.execute("""
                SELECT feedback_status, COUNT(*) AS sku_count,
                    AVG(estimated_actual_us2) AS mean_us2,
                    SUM(observed_sales) AS sales,
                    SUM(estimated_lost_sales) AS estimated_lost
                FROM sku_independent_effectiveness GROUP BY 1 ORDER BY 1
            """).df().round(4).to_string(index=False))
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    print(f"Elapsed: {time.perf_counter()-started:.2f} s")
    print("No FN parameters changed. No target method selected automatically.")


if __name__ == "__main__":
    run()
