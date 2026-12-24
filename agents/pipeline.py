from pathlib import Path
from typing import Dict
import joblib

from agents.state import SupportState, new_state
from db.database import save_ticket
from db.vector_store import KnowledgeRetriever
from ml.preprocess import clean_text, extract_entities
from ml.sentiment import analyze_sentiment

ARTIFACT_DIR = Path("ml/artifacts")
CONFIDENCE_THRESHOLD = 0.60

TEAM_MAP = {
    "Delivery": "Logistics & Courier Team",
    "Delivery Issue": "Logistics & Courier Team",
    "Refund": "Returns & Refunds Team",
    "Refund & Return": "Returns & Refunds Team",
    "Refund Issue": "Returns & Refunds Team",
    "Payment": "Billing & Payments Team",
    "Payment Issue": "Billing & Payments Team",
    "Product Issue": "Quality & Replacement Team",
    "General": "Tier-1 Customer Support",
}

_RETRIEVER = None
_CAT_MODEL = None
_PRI_MODEL = None


def _get_retriever() -> KnowledgeRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = KnowledgeRetriever()
    return _RETRIEVER


def _load_models():
    global _CAT_MODEL, _PRI_MODEL
    if _CAT_MODEL is None and (ARTIFACT_DIR / "category_model.joblib").exists():
        _CAT_MODEL = joblib.load(ARTIFACT_DIR / "category_model.joblib")
    if _PRI_MODEL is None and (ARTIFACT_DIR / "priority_model.joblib").exists():
        _PRI_MODEL = joblib.load(ARTIFACT_DIR / "priority_model.joblib")


def intake_agent(state: SupportState) -> SupportState:
    cleaned = clean_text(state["query"])
    entities = extract_entities(cleaned)
    sentiment, urgency = analyze_sentiment(cleaned)

    q = cleaned.lower()
    if any(k in q for k in ["refund", "return"]):
        intent = "request_refund"
    elif any(k in q for k in ["charged", "payment", "upi", "card", "bill"]):
        intent = "payment_issue"
    elif any(k in q for k in ["delay", "track", "delivery", "package", "order"]):
        intent = "delivery_status"
    elif any(k in q for k in ["broken", "damaged", "wrong", "defective"]):
        intent = "product_issue"
    else:
        intent = "general_inquiry"

    state["cleaned_query"] = cleaned
    state["order_id"] = entities["order_id"]
    state["sentiment"] = sentiment
    state["urgency"] = urgency
    state["intent"] = intent
    state["history"].append({
        "agent": "1. Intake Agent",
        "message": f"Extracted intent='{intent}', sentiment='{sentiment}', urgency='{urgency}', order_id='{entities['order_id']}'",
        "data": {"intent": intent, "sentiment": sentiment, "urgency": urgency, "order_id": entities["order_id"]},
    })
    return state


def classification_agent(state: SupportState) -> SupportState:
    _load_models()
    q = state["cleaned_query"].lower()
    model_used = "keyword-fallback"
    category = "General"
    priority = state["urgency"] or "Low"

    if _CAT_MODEL is not None:
        try:
            category = str(_CAT_MODEL.predict([state["cleaned_query"]])[0])
            model_used = "ml-logistic-regression"
        except Exception:
            pass
    else:
        if any(k in q for k in ["refund", "return"]):
            category = "Refund"
        elif any(k in q for k in ["charged", "payment", "upi", "card", "bill"]):
            category = "Payment"
        elif any(k in q for k in ["delay", "track", "delivery", "package", "shipping"]):
            category = "Delivery"
        elif any(k in q for k in ["broken", "damaged", "wrong", "defective", "missing"]):
            category = "Product Issue"

    if _PRI_MODEL is not None:
        try:
            priority = str(_PRI_MODEL.predict([state["cleaned_query"]])[0])
        except Exception:
            pass
    elif state["sentiment"] == "Angry / Negative":
        priority = "High"

    if any(k in state["cleaned_query"].lower() for k in ("broken", "damaged", "defective", "wrong item")):
        category = "Product Issue"
    team = TEAM_MAP.get(category, "Tier-1 Customer Support")
    state["category"] = category
    state["priority"] = priority
    state["routed_team"] = team
    state["history"].append({
        "agent": "2. Classification Agent",
        "message": f"Category='{category}', Priority='{priority}', Team='{team}' ({model_used})",
        "data": {"category": category, "priority": priority, "routed_team": team, "model": model_used},
    })
    return state


def retrieval_agent(state: SupportState) -> SupportState:
    retriever = _get_retriever()
    try:
        docs = retriever.search(state["cleaned_query"], top_k=3, category=state["category"])
    except TypeError:
        docs = retriever.search(state["cleaned_query"], top_k=3)
    state["retrieved_docs"] = docs
    top_score = docs[0]["score"] if docs else 0.0
    state["history"].append({
        "agent": "3. Retrieval Agent (RAG)",
        "message": f"Retrieved {len(docs)} relevant KB/ticket matches (top similarity={top_score})",
        "data": {"matches": [{"source": d["source"], "title": d["title"], "score": d["score"]} for d in docs]},
    })
    return state


def response_agent(state: SupportState) -> SupportState:
    docs = state["retrieved_docs"]
    order_ref = f" for order **{state['order_id']}**" if state["order_id"] else ""

    if docs:
        best = docs[0]
        q_low = state["cleaned_query"].lower()
        if any(k in q_low for k in ("broken", "damaged", "defective", "wrong item")) and any(w in best["content"].lower() for w in ("payment", "authorization", "charged", "hold")):
            best = {
                **best,
                "content": "We apologize for the damaged item. Please share a photo of the product so we can issue a free replacement or full refund immediately.",
                "source": "FAQ",
            }
        reply = (
            f"Hi! Thanks for reaching out regarding your **{state['category']}** query{order_ref}. "
            f"{best['content']} "
            f"(Ref: {best['source']} | Routed to: {state['routed_team']})"
        )
        base_conf = min(0.95, 0.55 + best["score"] * 0.6)
    else:
        reply = (
            f"Hi! We have logged your **{state['category']}** request{order_ref}. "
            f"Our {state['routed_team']} will review this and follow up shortly."
        )
        base_conf = 0.42

    state["response"] = reply
    state["confidence"] = round(float(base_conf), 3)
    state["history"].append({
        "agent": "4. Response Agent",
        "message": f"Generated grounded response (confidence={state['confidence']})",
        "data": {"confidence": state["confidence"], "preview": reply[:140]},
    })
    return state


def escalation_agent(state: SupportState) -> SupportState:
    reasons = []
    if state["confidence"] < CONFIDENCE_THRESHOLD:
        reasons.append(f"Low confidence ({state['confidence']} < {CONFIDENCE_THRESHOLD})")
    if state["sentiment"] == "Angry / Negative":
        reasons.append("Angry / Negative customer sentiment")
    if state["priority"] == "High" and any(k in str(state["category"]) for k in ("Payment", "Refund")):
        reasons.append("High-priority financial ticket")

    if reasons:
        state["escalated"] = True
        state["escalation_reason"] = "; ".join(reasons)
        state["response"] += f"\n\n[Escalated to Human Agent - {state['routed_team']}]: {state['escalation_reason']}."
        msg = f"ESCALATED -> {state['escalation_reason']}"
    else:
        state["escalated"] = False
        msg = "Auto-resolved (passed confidence and sentiment checks)."

    state["history"].append({
        "agent": "5. Escalation Agent",
        "message": msg,
        "data": {"escalated": state["escalated"], "reason": state["escalation_reason"]},
    })
    return state


def learning_agent(state: SupportState) -> Dict:
    ticket_id = save_ticket(state)
    state["history"].append({
        "agent": "6. Logging & Learning Agent",
        "message": f"Persisted ticket #{ticket_id} and all agent traces to SQLite DB.",
        "data": {"ticket_id": ticket_id},
    })
    result = dict(state)
    result["ticket_id"] = ticket_id
    return result


def run_pipeline(query: str) -> Dict:
    state = new_state(query)
    state = intake_agent(state)
    state = classification_agent(state)
    state = retrieval_agent(state)
    state = response_agent(state)
    state = escalation_agent(state)
    return learning_agent(state)
