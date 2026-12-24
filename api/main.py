from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from agents.pipeline import run_pipeline
from db.database import init_db, get_ticket, get_logs, save_feedback, get_analytics

app = FastAPI(title="Multi-Agent Customer Support Intelligence Platform", version="1.0.0")


@app.on_event("startup")
def on_startup():
    init_db()


class TicketRequest(BaseModel):
    text: str


class FeedbackRequest(BaseModel):
    ticket_id: int
    is_correct: bool
    corrected_response: Optional[str] = ""
    notes: Optional[str] = ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ticket")
@app.post("/process")
def process_ticket(req: TicketRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Ticket text cannot be empty.")
    return run_pipeline(req.text.strip())


@app.get("/ticket/{ticket_id}")
def fetch_ticket(ticket_id: int):
    t = get_ticket(ticket_id)
    if not t:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return t


@app.get("/logs/{ticket_id}")
def fetch_logs(ticket_id: int):
    logs = get_logs(ticket_id)
    if not logs:
        raise HTTPException(status_code=404, detail="Logs not found.")
    return {"ticket_id": ticket_id, "logs": logs}


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    fid = save_feedback(req.ticket_id, req.is_correct, req.corrected_response or "", req.notes or "")
    return {"status": "saved", "feedback_id": fid}


@app.get("/analytics")
def analytics():
    return get_analytics()
