import re
from typing import Dict, Optional


def clean_text(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_order_id(text: str) -> Optional[str]:
    match = re.search(r"\b(ORD[-_]?\d{3,10}|#\d{4,10})\b", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def extract_entities(text: str) -> Dict[str, Optional[str]]:
    return {
        "order_id": extract_order_id(text),
    }
