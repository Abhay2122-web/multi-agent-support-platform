from agents.pipeline import run_pipeline
from db.database import init_db, get_ticket, get_logs


def test_delivery_pipeline():
    init_db()
    res = run_pipeline("Where is my order ORD1234? It is delayed.")
    assert "Delivery" in res["category"]
    assert res["order_id"] == "ORD1234"
    assert len(res["history"]) == 6
    assert get_ticket(res["ticket_id"]) is not None
    assert len(get_logs(res["ticket_id"])) >= 5


def test_escalation_on_angry_payment():
    init_db()
    res = run_pipeline("I was charged twice for ORD5555! Terrible, angry, urgent!!")
    assert "Payment" in res["category"]
    assert res["escalated"] is True
