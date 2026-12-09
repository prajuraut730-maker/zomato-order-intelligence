"""Prompt-engineered ticket triage."""
import json
import re

from app.llm import generate, get_backend

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# keyword rules used only by the deterministic stub
RULES = {
    "delivery_delay": ["late", "rider", "waiting", "delivery time", "after an hour"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["different dish", "missing", "wrong order", "someone else"],
    "payment_failure": ["deducted", "payment", "charged", "declined", "debited"],
    "food_quality": ["cold", "stale", "tasted", "hair", "soggy", "oily", "poor quality"],
    "account": ["log in", "delete my account", "phone number", "otp", "address"],
}


def load_prompt(path):
    return open(path, encoding="utf-8").read()


def _stub(text):
    t = text.lower()
    scores = {c: sum(k in t for k in kws) for c, kws in RULES.items()}
    best = max(scores, key=scores.get)
    return json.dumps({"category": best if scores[best] > 0 else "account"})


def classify_ticket(text, prompt):
    """Return one of the six labels, or None when the output is unparsable or invalid (counted as an error)."""
    full = prompt.replace("{ticket}", text)
    raw = generate(full) if get_backend() == "qwen" else _stub(text)
    m = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    label = obj.get("category") if isinstance(obj, dict) else None
    return label if isinstance(label, str) and label in LABELS else None