import json
import time
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "settings.json"


PARAMETER_COLUMNS = {
    "Код": "sku",
    "Код (доп.)": "sku_alt",
    "Продукт": "product_name",
    "Склад": "warehouse_name",
    "Учитывать продажи дочерних складов": "include_child_sales",
    "Актуальный период, дней": "actual_period_days",
    "Минимальное число дней продаж": "min_sales_days",
    "Дополнительный запас в днях": "extra_stock_days",
    "Расписание заказов": "order_schedule",
    "Понедельная сезонность": "weekly_seasonality",
    "Анализируемый период, месяцев": "analysis_months",
    "Порог дефицита, %": "shortage_threshold_pct",
    "Фильтрация выбросов, %": "outlier_filter_pct",
    "Восстанавливать спрос по остаткам": "restore_demand",
    "Группа": "product_group",
    "Подгруппа 1": "subgroup_1",
    "Подгруппа 2": "subgroup_2",
    "Подгруппа 3": "subgroup_3",
    "Группа ликвидности (глубиномеры)": "liquidity_group",
}


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def load_history(con, path):
    print("\nLoading sales history...", flush=True)
    started = time.perf_counter()

    con.execute("""
        CREATE OR REPLACE TABLE sales_history AS
        SELECT
            CAST("Склад" AS INTEGER) AS warehouse_id,
            CAST("Артикул" AS VARCHAR) AS sku,
            CAST("Дата" AS DATE) AS date,
            CAST("Кол-во" AS BIGINT) AS sales,
            CAST("Остаток" AS BIGINT) AS stock,
            CAST("В резерве, ед." AS BIGINT) AS reserved
        FROM read_csv(
            ?,
            delim = ';',
            header = true,
            all_varchar = true
        )
    """, [str(path)])

    count = con.execute(
        "SELECT COUNT(*) FROM sales_history"
    ).fetchall()[0][0]

    print(f"History rows: {count:,}")
    print(f"Elapsed: {time.perf_counter() - started:.2f} s")


def load_parameters(con, path):
    print("\nLoading SKU parameters...", flush=True)

    df = pd.read_excel(
        path,
        sheet_name="Sheet1",
        dtype={
            "Код": "string",
            "Код (доп.)": "string",
            "Подгруппа 1": "string",
            "Подгруппа 2": "string",
            "Подгруппа 3": "string",
        },
        keep_default_na=False,
        na_values=[""]
    )

    missing = set(PARAMETER_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing parameter columns: {missing}")

    df = df[list(PARAMETER_COLUMNS)].rename(
        columns=PARAMETER_COLUMNS
    )

    con.register("parameters_df", df)

    con.execute("""
        CREATE OR REPLACE TABLE sku_parameters AS
        SELECT * FROM parameters_df
    """)

    con.unregister("parameters_df")

    print(f"Parameter rows: {len(df):,}")


def load_warehouses(con, path):
    print("\nLoading warehouses...", flush=True)

    con.execute("""
        CREATE OR REPLACE TABLE warehouses AS
        SELECT *
        FROM read_csv(
            ?,
            delim = ';',
            header = false,
            columns = {
                'warehouse_id': 'INTEGER',
                'warehouse_name': 'VARCHAR',
                'warehouse_code': 'VARCHAR'
            }
        )
    """, [str(path)])

    count = con.execute(
        "SELECT COUNT(*) FROM warehouses"
    ).fetchall()[0][0]

    print(f"Warehouse rows: {count:,}")


def run():
    config = load_config()
    paths = {
        key: ROOT / value
        for key, value in config["paths"].items()
    }

    for key in ["sales_history", "sku_parameters", "warehouses"]:
        if not paths[key].is_file():
            raise FileNotFoundError(paths[key])

    paths["database"].parent.mkdir(
        parents=True, exist_ok=True
    )

    started = time.perf_counter()

    with duckdb.connect(str(paths["database"])) as con:
        con.execute("BEGIN TRANSACTION")

        try:
            load_warehouses(con, paths["warehouses"])
            load_parameters(con, paths["sku_parameters"])
            load_history(con, paths["sales_history"])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        con.execute("CHECKPOINT")

        print("\n=== DATABASE SUMMARY ===")
        print(con.execute("SHOW TABLES").fetchdf().to_string(index=False))

    size_mb = paths["database"].stat().st_size / 1024**2

    print(f"\nDatabase size: {size_mb:.2f} MiB")
    print(f"Total elapsed: {time.perf_counter() - started:.2f} s")
    print("Data loading completed successfully.")


if __name__ == "__main__":
    run()
