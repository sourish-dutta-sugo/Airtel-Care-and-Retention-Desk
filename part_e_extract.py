import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_attempts = 0
    prompt_chars = 0
    for attempt in range(1, max_attempts + 1):
        total_attempts = attempt
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
            problems = check(result)
            if problems:
                feedback = "Your previous response was invalid: " + "; ".join(problems)
                if attempt == max_attempts:
                    return "rejected", attempt, "validation", None, None, prompt_chars
                continue
            return "accepted", attempt, "", result["issue_type"], result["urgency"], prompt_chars
        except (json.JSONDecodeError, ValueError):
            feedback = "Your previous response was invalid: parse"
            if attempt == max_attempts:
                return "rejected", attempt, "parse", None, None, prompt_chars
    return "rejected", total_attempts, "parse", None, None, prompt_chars


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    tradeoff = []
    final_results = None
    before_chars = 0
    after_chars = 0
    for max_attempts in (1, 2, 3):
        rows = []
        prompt_chars = 0
        total_calls = 0
        for _, ticket in tickets.iterrows():
            cleaned = clean_for_prompt(str(ticket["text"]))
            if max_attempts == 1:
                before_chars += len(str(ticket["text"]))
                after_chars += len(cleaned)
            status, attempts, failure, issue, urgency, ticket_prompt_chars = extract(
                ticket["ticket_id"], cleaned, max_attempts
            )
            total_calls += attempts
            prompt_chars += ticket_prompt_chars
            rows.append((ticket["ticket_id"], status, attempts, failure, issue, urgency))
        tradeoff.append((max_attempts,
                         sum(row[1] == "accepted" for row in rows),
                         sum(row[1] == "rejected" for row in rows),
                         total_calls / 300,
                         prompt_chars))
        if max_attempts == 2:
            final_results = rows
    pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]) \
        .to_csv("outputs/extraction_tradeoff.csv", index=False)
    pd.DataFrame(final_results, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]) \
        .to_csv("outputs/extraction_results.csv", index=False)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as handle:
        json.dump({
            "chars_before": before_chars,
            "chars_after": after_chars,
            "reduction_pct": 100 * (before_chars-after_chars) / before_chars,
        }, handle)

    results = pd.read_csv("outputs/extraction_results.csv")
    accepted = results[results["status"] == "accepted"]
    mapping = {"billing": "billing", "router": "technical", "roaming": "technical",
               "sim": "technical", "cancellation": "cancellation", "other": "other"}
    clean_tickets = tickets.set_index("ticket_id")
    agreements = []
    for _, row in accepted.iterrows():
        agreements.append(row["issue_type"] == mapping[clean_tickets.loc[row["ticket_id"], "category"]])
    quality = {"accepted": len(accepted), "issue_type_agreement": sum(agreements) / len(agreements)}
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as handle:
        json.dump(quality, handle)


if __name__ == "__main__":
    main()