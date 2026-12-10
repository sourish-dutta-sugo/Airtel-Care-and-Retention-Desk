import json
import os

import numpy as np
import pandas as pd
from scipy import stats


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    values = closed["resolution_hours"]

    q1, q3 = values.quantile([0.25, 0.75])
    descriptives = [
        ("n", len(values)),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", values.std(ddof=0)),
        ("skew", values.skew()),
        ("q1", q1),
        ("q3", q3),
    ]
    pd.DataFrame(descriptives, columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    iqr = q3 - q1
    outliers = []
    for k in (1.0, 1.5, 3.0):
        outliers.append(("IQR", k, int((values > q3 + k * iqr).sum())))
    population_z = (values - values.mean()) / values.std(ddof=0)
    outliers.append(("z-score", 3, int((population_z.abs() > 3).sum())))
    pd.DataFrame(outliers, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)

    population_mean = values.mean()
    population_city = tickets[tickets["resolution_hours"].notna()]
    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    def tvd(sample):
        left = sample["city"].value_counts(normalize=True)
        right = closed["city"].value_counts(normalize=True)
        return 0.5 * sum(abs(left.get(city, 0) - right.get(city, 0)) for city in set(left.index) | set(right.index))

    sampling = [
        ("srs", len(srs), abs(srs["resolution_hours"].mean() - population_mean), tvd(srs)),
        ("stratified", len(stratified), abs(stratified["resolution_hours"].mean() - population_mean), tvd(stratified)),
        ("convenience", len(convenience), abs(convenience["resolution_hours"].mean() - population_mean), tvd(convenience)),
    ]
    pd.DataFrame(sampling, columns=["method", "n", "mean_error", "city_tvd"]).to_csv("outputs/sampling.csv", index=False)

    rng = np.random.default_rng(42)
    means = [rng.choice(values.to_numpy(), size=50, replace=True).mean() for _ in range(500)]
    theoretical = values.std(ddof=0) / np.sqrt(50)
    clt = {
        "empirical_sd_of_means": float(np.std(means, ddof=1)),
        "theoretical_se": float(theoretical),
        "ratio": float(np.std(means, ddof=1) / theoretical),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(values.skew()),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as handle:
        json.dump(clt, handle)

    tests = []
    t1 = (values.mean() - 24) / (values.std(ddof=1) / np.sqrt(len(values)))
    p1 = 2 * stats.t.sf(abs(t1), len(values) - 1)
    tests.append(("T1", "Mean resolution time is 24 hours", t1, len(values)-1, p1,
                  "reject_H0" if p1 < 0.05 else "fail_to_reject_H0"))

    created = pd.to_datetime(closed["created_at"])
    weekday = closed[created.dt.dayofweek < 5]["resolution_hours"]
    weekend = closed[created.dt.dayofweek >= 5]["resolution_hours"]
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(weekday.var(ddof=1)/len(weekday) + weekend.var(ddof=1)/len(weekend))
    df2 = len(weekday) + len(weekend) - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    tests.append(("T2", "Weekday and weekend mean resolution time", t2, df2, p2,
                  "reject_H0" if p2 < 0.05 else "fail_to_reject_H0"))

    agents = pd.read_csv("data/agents.csv")
    difference = agents["hours_before"] - agents["hours_after"]
    t3 = difference.mean() / (difference.std(ddof=1) / np.sqrt(len(difference)))
    p3 = 2 * stats.t.sf(abs(t3), len(difference)-1)
    tests.append(("T3", "Agent mean resolution changed after training", t3, len(difference)-1, p3,
                  "reject_H0" if p3 < 0.05 else "fail_to_reject_H0"))

    cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    groups = [closed.loc[closed["city"] == city, "resolution_hours"].dropna() for city in cities]
    f4, p4 = stats.f_oneway(*groups)
    tests.append(("T4", "Four metro cities have equal mean resolution time", f4, 3, p4,
                  "reject_H0" if p4 < 0.05 else "fail_to_reject_H0"))

    table = pd.crosstab(closed.loc[closed["city"].isin(cities), "city"],
                        closed.loc[closed["city"].isin(cities), "channel"])
    chi5, p5, df5, _ = stats.chi2_contingency(table)
    tests.append(("T5", "Channel mix is independent of city", chi5, df5, p5,
                  "reject_H0" if p5 < 0.05 else "fail_to_reject_H0"))
    pd.DataFrame(tests, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]) \
        .to_csv("outputs/hypothesis_tests.csv", index=False)

    intervals = []
    for city in cities:
        sample = closed.loc[closed["city"] == city, "resolution_hours"]
        n = len(sample)
        mean = sample.mean()
        half = stats.t.ppf(0.975, n-1) * sample.std(ddof=1) / np.sqrt(n)
        intervals.append((city, n, mean, mean-half, mean+half))
    pd.DataFrame(intervals, columns=["city", "n", "mean", "ci_low", "ci_high"]) \
        .to_csv("outputs/confidence_intervals.csv", index=False)

    base = values.to_numpy()
    error_rows = []
    for true_mean, n in ((24, 40), (28, 40), (24, 160), (28, 160)):
        shifted = base - base.mean() + true_mean
        rng = np.random.default_rng(11)
        rejected = 0
        critical = stats.t.ppf(0.975, n-1)
        for _ in range(2000):
            sample = rng.choice(shifted, size=n, replace=True)
            statistic = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(n))
            rejected += abs(statistic) > critical
        error_rows.append((true_mean, n, rejected / 2000))
    pd.DataFrame(error_rows, columns=["true_mean", "sample_size", "rejection_rate"]) \
        .to_csv("outputs/error_rates.csv", index=False)


if __name__ == "__main__":
    main()