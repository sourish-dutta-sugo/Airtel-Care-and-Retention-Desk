import os
import requests


def fetch_all(api, per_page=50, sleep=lambda seconds: None):
    headers = {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}
    rows = []
    pages_with_data = 0
    rate_limited = 0
    timeouts = 0
    waits = 0
    page = 1
    while True:
        failures = 0
        while True:
            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                timeouts += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError("timeout retries exceeded on page %d" % page)
                seconds = 1 << (failures - 1)
                sleep(seconds)
                waits += seconds
                continue
            if response.status_code == 429:
                rate_limited += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError("rate-limit retries exceeded on page %d" % page)
                seconds = int(response.headers.get("Retry-After", 1 << (failures - 1)))
                sleep(seconds)
                waits += seconds
                continue
            if response.status_code in (400, 401):
                raise RuntimeError("HTTP %d" % response.status_code)
            break
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError("response JSON is not a list")
        if not payload:
            break
        pages_with_data += 1
        rows.extend(payload)
        page += 1
    seen = set()
    unique = []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)
    stats = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": api.calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited,
        "timeouts": timeouts,
        "simulated_wait_seconds": waits,
    }
    return unique, stats