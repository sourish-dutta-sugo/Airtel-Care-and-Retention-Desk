import json
import os

import pandas as pd


def main():
    os.makedirs("outputs", exist_ok=True)
    accepted = pd.read_csv("outputs/extraction_results.csv")
    accepted = accepted[accepted["status"] == "accepted"].copy()
    tickets = pd.read_csv("data/clean/tickets.csv")
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")

    queue = accepted.merge(tickets[["ticket_id", "subscriber_id", "created_at"]],
                           on="ticket_id", how="left")
    queue = queue.merge(scores, on="subscriber_id", how="left")
    urgency_rank = {"urgent": 0, "normal": 1, "low": 2}
    band_rank = {"High": 0, "Medium": 1, "Low": 2}
    queue["_urgency"] = queue["urgency"].map(urgency_rank)
    queue["_band"] = queue["risk_band"].map(band_rank)

    urgency_only = queue.sort_values(["_urgency", "created_at", "ticket_id"]).head(25)
    risk_aware = queue.sort_values(["_urgency", "_band", "created_at", "ticket_id"]).head(25)

    output = risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]]
    output.to_csv("outputs/priority_queue.csv", index=False)

    base = features["churned"].mean()
    def queue_churn(frame):
        subscribers = frame["subscriber_id"].drop_duplicates()
        churned = set(features.loc[features["churned"] == 1, "subscriber_id"])
        return sum(s in churned for s in subscribers) / len(subscribers)

    urgency_rate = queue_churn(urgency_only)
    risk_rate = queue_churn(risk_aware)
    chosen = json.load(open("outputs/chosen_threshold.json", encoding="utf-8"))
    evaluation = {
        "base_churn_rate": float(base),
        "urgency_only_distinct_subscribers": int(urgency_only["subscriber_id"].nunique()),
        "urgency_only_churn_rate": float(urgency_rate),
        "risk_aware_distinct_subscribers": int(risk_aware["subscriber_id"].nunique()),
        "risk_aware_churn_rate": float(risk_rate),
        "risk_aware_lift": float(risk_rate / base),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(evaluation, handle)


if __name__ == "__main__":
    main()