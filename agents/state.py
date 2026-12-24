from typing import Any, Dict, List, Optional, TypedDict


class SupportState(TypedDict):
    query: str
    cleaned_query: str
    order_id: Optional[str]
    intent: Optional[str]
    sentiment: Optional[str]
    urgency: Optional[str]
    category: Optional[str]
    priority: Optional[str]
    routed_team: Optional[str]
    retrieved_docs: List[Dict[str, Any]]
    response: Optional[str]
    confidence: float
    escalated: bool
    escalation_reason: Optional[str]
    history: List[Dict[str, Any]]


def new_state(query: str) -> SupportState:
    return {
        "query": query,
        "cleaned_query": "",
        "order_id": None,
        "intent": None,
        "sentiment": None,
        "urgency": None,
        "category": None,
        "priority": None,
        "routed_team": None,
        "retrieved_docs": [],
        "response": None,
        "confidence": 0.0,
        "escalated": False,
        "escalation_reason": None,
        "history": [],
    }
