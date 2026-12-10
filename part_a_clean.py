import hashlib
import json
import os
import random
import re

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record


def is_missing(value):
    return str(value).strip().lower() in {"", "na", "null", "none"}


def clean_text(value):
    return re.sub(r"\s+", " ", "" if value is None else str(value).strip())


def clean_once():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    plan_ids = set(plans["plan_id"])

    audit = {
        "rows": len(raw),
        "exact_duplicate_rows": int(raw.duplicated(keep="first").sum()),
        "key_duplicate_rows_after_exact": 0,
        "missing_tenure_months": int(raw["tenure_months"].apply(is_missing).sum()),
        "missing_monthly_charges_inr": int(raw["monthly_charges_inr"].apply(is_missing).sum()),
        "missing_support_calls_30d": int(raw["support_calls_30d"].apply(is_missing).sum()),
        "missing_plan_id": int(raw["plan_id"].apply(is_missing).sum()),
        "contract_distinct_raw": raw["contract"].nunique(),
        "city_distinct_raw": raw["city"].nunique(),
    }

    df = raw.copy()
    for column in df.columns:
        df[column] = df[column].map(clean_text)
        if column != "cancellation_reason":
            df[column] = df[column].map(lambda value: "" if is_missing(value) else value)

    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].astype(str).str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = df["contract"].str.lower().str.replace(" ", "-", regex=False)
    df["contract"] = df["contract"].replace("mnth-to-month", "month-to-month")
    df["city"] = df["city"].str.title()

    exact_dropped = int(df.duplicated(keep="first").sum())
    df = df.drop_duplicates(keep="first").copy()
    key_duplicates_after_exact = int(df.duplicated("subscriber_id", keep="first").sum())
    audit["key_duplicate_rows_after_exact"] = key_duplicates_after_exact
    df["_rank"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df["_file"] = range(len(df))
    df = df.sort_values(["subscriber_id", "_rank", "_file"], ascending=[True, False, False], kind="stable").drop_duplicates("subscriber_id", keep="first").copy()
    stale_dropped = key_duplicates_after_exact
    df = df.drop(columns=["_rank", "_file"])

    plan_rejected = df["plan_id"].apply(is_missing)
    unknown_rejected = (~plan_rejected) & (~df["plan_id"].isin(plan_ids))
    rejected_subscribers = []
    for _, row in df[plan_rejected].iterrows():
        rejected_subscribers.append(("subscriber", row["subscriber_id"], "missing_plan_id"))
    for _, row in df[unknown_rejected].iterrows():
        rejected_subscribers.append(("subscriber", row["subscriber_id"], "unknown_plan_id"))
    df = df[(~plan_rejected) & (~unknown_rejected)].copy()

    tenure_raw = df["tenure_months"].copy()
    charges_raw = df["monthly_charges_inr"].copy()
    support_raw = df["support_calls_30d"].copy()
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))
    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)
    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")

    raw_missing_tenure = tenure_raw.apply(is_missing)
    raw_missing_charges = charges_raw.apply(is_missing)
    raw_missing_support = support_raw.apply(is_missing)
    tenure_valid = pd.to_numeric(tenure_raw, errors="coerce").between(1, 72)
    charges_valid = pd.to_numeric(charges_raw, errors="coerce") > 0
    df["tenure_months_imputed"] = raw_missing_tenure.reindex(df.index) | ~tenure_valid.reindex(df.index)
    df["monthly_charges_inr_imputed"] = raw_missing_charges.reindex(df.index) | ~charges_valid.reindex(df.index)
    df["support_calls_30d_imputed"] = raw_missing_support.reindex(df.index)

    tenure_median = df["tenure_months"].median()
    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    support_median = df["support_calls_30d"].median()
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)
    df["monthly_charges_inr"] = df.groupby("plan_id", sort=False)["monthly_charges_inr"].transform(
        lambda values: values.fillna(values.median())
    )

    dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")

    ten_imp = df["tenure_months_imputed"].fillna(False)
    charge_imp = df["monthly_charges_inr_imputed"].fillna(False)
    total = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = (~ten_imp & ~charge_imp) & (total != expected)

    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").fillna(0).astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").fillna(0).astype(int)
    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].astype(int)

    columns = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
               "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
               "retention_offer_declined", "churned", "tenure_months_imputed",
               "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
    df = df.sort_values("subscriber_id", kind="stable")
    df.to_csv("data/clean/subscribers.csv", columns=columns, index=False)
    clean_subscribers = df

    api = MockTicketAPI()
    tickets, ingest_stats = fetch_all(api, per_page=50, sleep=lambda seconds: None)
    rejected_ticket_rows = []
    clean_tickets = []
    valid_ids = set(clean_subscribers["subscriber_id"])
    for ticket in tickets:
        if ticket["subscriber_id"] not in valid_ids:
            rejected_ticket_rows.append(("ticket", ticket["ticket_id"], "orphan_subscriber"))
            continue
        copy = dict(ticket)
        copy["created_at"] = pd.to_datetime(copy["created_at"], errors="coerce").isoformat()
        clean_tickets.append(copy)
    ticket_columns = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city",
                      "agent_id", "resolution_hours", "text"]
    tickets_df = pd.DataFrame(clean_tickets, columns=ticket_columns)
    tickets_df = tickets_df.sort_values("ticket_id", kind="stable")
    tickets_df["resolution_hours"] = pd.to_numeric(tickets_df["resolution_hours"], errors="coerce")
    tickets_df.to_csv("data/clean/tickets.csv", columns=ticket_columns, index=False)

    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    usage_rejected = []
    usage_clean = []
    for _, row in usage.iterrows():
        if row["subscriber_id"] not in valid_ids:
            usage_rejected.append(("monthly_usage", "%s|%s" % (row["subscriber_id"], row["month"]), "orphan_subscriber"))
        else:
            usage_clean.append(row)
    usage_df = pd.DataFrame(usage_clean, columns=["subscriber_id", "month", "data_gb"])
    usage_df["data_gb"] = pd.to_numeric(usage_df["data_gb"], errors="coerce")
    usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    rejected = rejected_subscribers + rejected_ticket_rows + usage_rejected
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)

    # Missing placeholders are excluded from numeric range counts.
    numeric_tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    numeric_charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    audit["tenure_out_of_range"] = int(((~numeric_tenure.isna()) & (~numeric_tenure.between(1, 72))).sum())
    audit["monthly_charges_not_positive"] = int(((~numeric_charges.isna()) & (numeric_charges <= 0)).sum())
    audit["billing_total_mismatch"] = int(((numeric_tenure.between(1, 72)) &
                                           (numeric_charges > 0) &
                                           (pd.to_numeric(raw["total_billed_inr"], errors="coerce") !=
                                            numeric_tenure * numeric_charges)).sum())
    audit["unparseable_signup_date"] = int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())
    audit["unknown_plan_id"] = int((~raw["plan_id"].apply(is_missing) & ~raw["plan_id"].isin(plan_ids)).sum())
    pd.DataFrame(list(audit.items()), columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)

    raw_validation = []
    for _, record in raw.iterrows():
        for field, rule in validate_record(record.to_dict(), SCHEMA):
            raw_validation.append(("raw", field, rule))
    clean_validation = []
    for _, record in clean_subscribers[["subscriber_id", "plan_id", "contract", "tenure_months",
                                        "monthly_charges_inr", "support_calls_30d", "autopay"]].iterrows():
        for field, rule in validate_record(record.to_dict(), SCHEMA):
            clean_validation.append(("clean", field, rule))
    validation_rows = []
    for stage, field_rule in (("raw", raw_validation), ("clean", clean_validation)):
        count_map = pd.Series([(field, rule) for _, field, rule in field_rule]).value_counts()
        for (field, rule), count in count_map.items():
            validation_rows.append((stage, field, rule, int(count)))
    validation_rows.extend([
        ("raw", "ALL", "rows_with_any_violation", sum(bool(validate_record(record.to_dict(), SCHEMA)) for _, record in raw.iterrows())),
        ("clean", "ALL", "rows_with_any_violation", sum(bool(validate_record(record.to_dict(), SCHEMA)) for _, record in clean_subscribers.iterrows())),
    ])
    pd.DataFrame(validation_rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False
    )
    if clean_validation:
        raise RuntimeError("clean subscriber validation failed; see outputs/validation_report.csv")

    auth_api = MockTicketAPI()
    auth_calls_before = auth_api.calls
    auth_failure_status = None
    try:
        response = auth_api.get()
        if response.status_code in (400, 401):
            auth_failure_status = response.status_code
            raise RuntimeError("HTTP %d" % response.status_code)
    except RuntimeError as error:
        if auth_failure_status is None:
            raise
        if str(error) != "HTTP 401":
            raise
    auth_failure_retried = auth_api.calls - auth_calls_before > 1
    if auth_failure_status != 401 or auth_api.calls - auth_calls_before != 1:
        raise RuntimeError("authorization probe did not return one HTTP 401")
    ingest_stats.update({
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried,
    })
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as handle:
        json.dump(ingest_stats, handle)

    # The 200-row imputation experiment uses only originally usable charges.
    eligible = []
    for _, row in clean_subscribers.iterrows():
        original = raw.loc[raw["subscriber_id"] == row["subscriber_id"]]
        if len(original):
            value = pd.to_numeric(original.iloc[0]["monthly_charges_inr"], errors="coerce")
            if pd.notna(value) and value > 0:
                eligible.append((row["subscriber_id"], row["plan_id"], float(row["monthly_charges_inr"])))
    rng = random.Random(7)
    ids = rng.sample(range(len(eligible)), 200)
    values = [eligible[i][2] for i in ids]
    remaining = [eligible[i][2] for i in range(len(eligible)) if i not in set(ids)]
    held = set(ids)
    global_mean = sum(remaining) / len(remaining)
    remaining_series = pd.Series(remaining)
    global_median = remaining_series.median()
    maes = [
        ("global_mean", sum(abs(truth - global_mean) for _, truth in [(0, v) for v in values]) / 200),
        ("global_median", sum(abs(truth - global_median) for _, truth in [(0, v) for v in values]) / 200),
    ]
    plan_maes = []
    for i in ids:
        plan_values = [row[2] for j, row in enumerate(eligible) if j not in held and row[1] == eligible[i][1]]
        fallback = remaining_series.median()
        plan_maes.append(abs(eligible[i][2] - (pd.Series(plan_values).median() if plan_values else fallback)))
    maes.append(("plan_median", sum(plan_maes) / 200))
    pd.DataFrame(maes, columns=["strategy", "mae_inr"]).to_csv("outputs/imputation_experiment.csv", index=False)

    clean_log = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected_subscribers),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
        "tickets_out": len(tickets_df),
        "usage_rows_out": len(usage_df),
        "rejected_tickets": len(rejected_ticket_rows),
        "rejected_usage_rows": len(usage_rejected),
    }
    with open("data/clean/subscribers.csv", "rb") as handle:
        sha1 = hashlib.sha256(handle.read()).hexdigest()
    clean_log["sha256_run1"] = sha1
    clean_log["sha256_run2"] = ""
    with open("outputs/clean_log.json", "w", encoding="utf-8") as handle:
        json.dump(clean_log, handle)
    return clean_log


def main():
    clean_log = clean_once()
    with open("data/clean/subscribers.csv", "rb") as handle:
        sha1 = hashlib.sha256(handle.read()).hexdigest()
    clean_log = clean_once()
    with open("data/clean/subscribers.csv", "rb") as handle:
        sha2 = hashlib.sha256(handle.read()).hexdigest()
    clean_log["sha256_run1"] = sha1
    clean_log["sha256_run2"] = sha2
    if sha1 != sha2:
        raise RuntimeError("clean subscriber output changed between full runs")
    with open("outputs/clean_log.json", "w", encoding="utf-8") as handle:
        json.dump(clean_log, handle)


if __name__ == "__main__":
    main()