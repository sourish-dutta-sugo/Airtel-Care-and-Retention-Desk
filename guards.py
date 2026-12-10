import re


def guard(text):
    text = "" if text is None else str(text)
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(word in low for word in ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self.allowed = [value for value in self.allowed if value > cutoff]
        if len(self.allowed) >= self.max_calls:
            return False
        self.allowed.append(timestamp)
        return True


def run_outputs():
    import os
    import pandas as pd
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    rows = []
    for _, row in tests.iterrows():
        got = guard(row["text"])
        rows.append((row["test_id"], row["expected"], got, got == row["expected"]))
    pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"]).to_csv(
        "outputs/guard_results.csv", index=False
    )
    limiter = RateLimiter(10, 60)
    rate_rows = []
    timestamps = [0,1,2,3,4,5,6,7,8,9,10,11,59,60,61,70]
    for index, timestamp in enumerate(timestamps):
        rate_rows.append((index, timestamp, limiter.allow(timestamp)))
    pd.DataFrame(rate_rows, columns=["index", "timestamp", "allowed"]).to_csv(
        "outputs/rate_limit_results.csv", index=False
    )


if __name__ == "__main__":
    run_outputs()