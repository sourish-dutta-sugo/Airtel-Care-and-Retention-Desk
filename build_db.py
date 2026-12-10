import os
import sqlite3

import pandas as pd


def connect():
    connection = sqlite3.connect("data/care.db")
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists("data/care.db"):
        os.remove("data/care.db")
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())

    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    subscribers = pd.read_csv("data/clean/subscribers.csv")
    subscriber_columns = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                           "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
                           "cancellation_reason", "retention_offer_declined", "churned"]
    db_subscribers = subscribers[subscriber_columns].copy()
    db_subscribers["autopay"] = db_subscribers["autopay"].map({"Yes": 1, "No": 0})
    db_subscribers["signup_date"] = db_subscribers["signup_date"].replace("", None)
    db_subscribers["cancellation_reason"] = db_subscribers["cancellation_reason"].replace("", None)
    db_subscribers.to_sql("subscribers", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)
    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets["resolution_hours"] = tickets["resolution_hours"].where(tickets["resolution_hours"].notna(), None)
    tickets.to_sql("tickets", con, if_exists="append", index=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()

    counts = []
    for table in ("plans", "subscribers", "agents", "tickets", "monthly_usage"):
        count = con.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
        counts.append((table, count))
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

    tests = []
    def check(name, sql, params=()):
        con.execute("SAVEPOINT test_insert")
        try:
            con.execute(sql, params)
        except sqlite3.IntegrityError as error:
            tests.append((name, True, str(error)))
        else:
            tests.append((name, False, ""))
        finally:
            con.execute("ROLLBACK TO test_insert")
            con.execute("RELEASE test_insert")
    check("fk_unknown_plan",
          "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
          ("TEST1", "Test User", "7000000001", "Delhi", "P99", "month-to-month", 12, 500, 1, 1, None, None, 0, 0))
    check("pk_duplicate",
          "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
          ("S0001", "Test User", "7000000002", "Delhi", "P01", "month-to-month", 12, 500, 1, 1, None, None, 0, 0))
    first_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    check("unique_phone",
          "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
          ("TEST3", "Test User", first_phone, "Delhi", "P01", "month-to-month", 12, 500, 1, 1, None, None, 0, 0))
    check("not_null_name",
          "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
          ("TEST4", None, "7000000004", "Delhi", "P01", "month-to-month", 12, 500, 1, 1, None, None, 0, 0))
    check("fk_unknown_subscriber",
          "INSERT INTO tickets (ticket_id,subscriber_id,created_at,category,channel,priority,city,agent_id,resolution_hours,text) VALUES (?,?,?,?,?,?,?,?,?,?)",
          ("TEST5", "S9999", "2026-10-31T10:00:00", "billing", "app", "Low", "Delhi", "A01", 20.0, "test"))

    con.execute("SAVEPOINT default_insert")
    con.execute(
        "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,autopay,signup_date,cancellation_reason,retention_offer_declined,churned) VALUES (?,?,?,?,?,?,?,?,?,?,?, ?,?)",
        ("TEST6", "Test User", "7000000006", "Delhi", "P01", "month-to-month", 12, 500, 1, None, None, 0, 0),
    )
    defaults = con.execute("SELECT country,support_calls_30d FROM subscribers WHERE subscriber_id='TEST6'").fetchone()
    con.execute("ROLLBACK TO default_insert")
    con.execute("RELEASE default_insert")
    tests.append(("defaults", False, "country=%s;support_calls_30d=%d" % (defaults[0], defaults[1])))
    pd.DataFrame(tests, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)
    con.close()


if __name__ == "__main__":
    main()