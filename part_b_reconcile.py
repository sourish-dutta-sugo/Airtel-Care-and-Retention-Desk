"""SQLite rounds half away from zero; pandas uses half-to-even on exact halves."""
import os
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


Q07_DUCK = """
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num
"""

Q08_DUCK = """
WITH usage AS (
    SELECT subscriber_id, month, data_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                              ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_avg
    FROM monthly_usage
)
SELECT subscriber_id,
       MAX(CASE WHEN month='2026-10' THEN data_gb END) AS usage_oct_gb,
       MAX(CASE WHEN month='2026-09' THEN data_gb END) AS usage_sep_gb,
       ROUND(100.0 * (MAX(CASE WHEN month='2026-10' THEN data_gb END)
                    - MAX(CASE WHEN month='2026-09' THEN data_gb END))
             / NULLIF(MAX(CASE WHEN month='2026-09' THEN data_gb END), 0), 2) AS usage_change_pct,
       ROUND(MAX(CASE WHEN month='2026-10' THEN moving_avg END), 2) AS usage_3m_avg_gb
FROM usage
GROUP BY subscriber_id
ORDER BY subscriber_id
"""


def pandas_q02(plans, subscribers):
    result = plans.merge(subscribers, on="plan_id").groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda values: 100 * values.mean()),
    )
    result["avg_charges_inr"] = result["avg_charges_inr"].round(2)
    result["churn_rate_pct"] = result["churn_rate_pct"].round(2)
    return result[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(plans, subscribers):
    counts = subscribers.groupby("plan_id").size().rename("subscribers").reset_index()
    result = plans[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")
    result["subscribers"] = result["subscribers"].fillna(0).astype(int)
    return result


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets.category == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets.category == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    data = subscribers.copy()
    data["rnk"] = data.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False)
    data["dense_rnk"] = data.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False)
    data = data.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                            ascending=[True, False, True], kind="stable")
    data["row_num"] = data.groupby("city").cumcount() + 1
    data["city_avg_charges_inr"] = data.groupby("city")["monthly_charges_inr"].transform("mean")
    result = data.loc[data.row_num <= 3, [
        "city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
        "dense_rnk", "city_avg_charges_inr"
    ]].copy()
    result["city_avg_charges_inr"] = result["city_avg_charges_inr"].round(2)
    return result.reset_index(drop=True)


def pandas_q08(usage):
    pivot = usage.pivot(index="subscriber_id", columns="month", values="data_gb")
    result = pd.DataFrame({
        "subscriber_id": pivot.index,
        "usage_oct_gb": pivot["2026-10"].values,
        "usage_sep_gb": pivot["2026-09"].values,
        "usage_change_pct": (100 * (pivot["2026-10"] - pivot["2026-09"])
                             / pivot["2026-09"]).round(2).values,
        "usage_3m_avg_gb": pivot[["2026-08", "2026-09", "2026-10"]].mean(axis=1).round(2).values,
    })
    return result.sort_values("subscriber_id").reset_index(drop=True)


def frames_match(expected, actual):
    if list(expected.columns) != list(actual.columns) or expected.shape != actual.shape:
        return False
    for column in expected.columns:
        left, right = expected[column], actual[column]
        if pd.api.types.is_numeric_dtype(left) or pd.api.types.is_numeric_dtype(right):
            a = pd.to_numeric(left, errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(right, errors="coerce").to_numpy(dtype=float)
            if not np.all(np.isclose(a, b, atol=0.010000000001, rtol=0, equal_nan=True)):
                return False
        elif not left.fillna("").astype(str).equals(right.fillna("").astype(str)):
            return False
    return True


def main():
    os.makedirs("outputs", exist_ok=True)
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    plans = pd.read_csv("data/plans.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    query_text = open("queries.sql", encoding="utf-8").read()
    pieces = re.split(r"^-- name: (\w+)\s*$", query_text, flags=re.M)
    queries = dict(zip(pieces[1::2], [part.strip().rstrip(";") for part in pieces[2::2]]))
    sql_results = {
        name: pd.read_sql_query(queries[name], con)
        for name in ("q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations",
                     "q07_top_per_city", "q08_usage_trend")
    }
    pd.read_csv("outputs/sql_q09_features.csv").to_csv(
        "outputs/subscriber_features.csv", index=False
    )

    comparisons = [
        ("q02", pandas_q02(plans, subscribers), sql_results["q02_plan_summary"]),
        ("q03", pandas_q03(plans, subscribers), sql_results["q03_plan_leftjoin"]),
        ("q05", pandas_q05(tickets), sql_results["q05_set_operations"]),
        ("q07", pandas_q07(subscribers), sql_results["q07_top_per_city"]),
        ("q08", pandas_q08(usage), sql_results["q08_usage_trend"]),
    ]

    duckdb.register("subscribers", subscribers)
    duckdb.register("monthly_usage", usage)
    q07_duck = duckdb.sql(Q07_DUCK).df()
    comparisons.append(("q07", q07_duck, sql_results["q07_top_per_city"]))
    pd.DataFrame([
        (name, "duckdb" if name == "q07" and result is q07_duck else "pandas",
         len(sql_frame), len(result), frames_match(sql_frame, result))
        for name, result, sql_frame in comparisons
    ], columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False
    )

    q01 = subscribers[
        subscribers.city.isin(["Delhi", "Pune"])
        & subscribers.monthly_charges_inr.between(600, 900)
        & subscribers.name.str.startswith("A", na=False)
    ]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as handle:
        handle.write(str(len(q01)))

    engines = []
    for engine in ("sqlite", "pandas", "duckdb"):
        for name in ("q07", "q08"):
            started = time.perf_counter()
            if engine == "sqlite":
                con.execute(queries["q07_top_per_city" if name == "q07" else "q08_usage_trend"]).fetchall()
            elif engine == "pandas":
                pandas_q07(subscribers) if name == "q07" else pandas_q08(usage)
            else:
                duckdb.sql(Q07_DUCK if name == "q07" else Q08_DUCK).df()
            engines.append((engine, name, time.perf_counter() - started))
    pd.DataFrame(engines, columns=["engine", "query", "seconds"]).to_csv(
        "outputs/engine_comparison.csv", index=False
    )
    con.close()


if __name__ == "__main__":
    main()
