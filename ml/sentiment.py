from typing import Tuple

NEGATIVE_WORDS = {
    "angry", "worst", "terrible", "delayed", "delay", "broken", "damaged", "missing",
    "failed", "twice", "duplicate", "scam", "fraud", "never", "frustrated", "bad",
    "wrong", "not received", "still waiting", "urgent", "immediately", "refund not"
}
POSITIVE_WORDS = {"thanks", "thank", "great", "good", "happy", "resolved", "appreciate", "please"}


def analyze_sentiment(text: str) -> Tuple[str, str]:
    """Returns (sentiment, urgency)."""
    t = text.lower()
    neg_hits = sum(1 for w in NEGATIVE_WORDS if w in t)
    pos_hits = sum(1 for w in POSITIVE_WORDS if w in t)
    exclamations = text.count("!")

    if neg_hits >= 2 or exclamations >= 2 or "charged twice" in t or "broken" in t:
        return "Angry / Negative", "High"
    if neg_hits == 1:
        return "Negative", "Medium"
    if pos_hits > 0:
        return "Positive", "Low"
    return "Neutral", "Low"
