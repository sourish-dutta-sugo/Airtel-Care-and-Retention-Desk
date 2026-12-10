SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def validate_record(record, schema):
    problems = []
    missing = {"", "na", "null", "none"}
    for field, rules in schema.items():
        raw = record.get(field)
        text = "" if raw is None else str(raw).strip()
        if text.lower() in missing:
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        kind = rules["type"]
        if kind == "str":
            value = text
        elif kind == "int":
            value = safe_int(text)
            if value is None:
                problems.append((field, "type"))
                continue
        else:
            value = safe_float(text)
            if value is None:
                problems.append((field, "type"))
                continue
        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        elif "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        elif "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems