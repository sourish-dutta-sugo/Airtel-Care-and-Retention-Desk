import json


CONTRACT = {
    "reasoning": {"type": "string", "rule": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    prompt = "Write only valid JSON following this contract\n" + json.dumps(CONTRACT)
    if feedback:
        prompt += "\n" + feedback
    return prompt + "\nMESSAGE: " + text


def parse(raw):
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("reply is not a JSON object")
    return value


def check(result):
    problems = []
    for key, rules in CONTRACT.items():
        if key not in result:
            problems.append("missing " + key)
            continue
        value = result[key]
        kind = rules["type"] if isinstance(rules["type"], str) else None
        types = rules["type"] if isinstance(rules["type"], list) else [kind]
        valid = False
        for expected in types:
            if expected == "string" and isinstance(value, str):
                valid = True
            elif expected == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                valid = True
            elif expected == "boolean" and isinstance(value, bool):
                valid = True
            elif expected == "null" and value is None:
                valid = True
        if not valid:
            problems.append("wrong type " + key)
            continue
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append("invalid " + key)
    return problems