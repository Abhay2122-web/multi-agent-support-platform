import sqlite3
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path("db/support_platform.db")


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_text TEXT NOT NULL,
            order_id TEXT,
            intent TEXT,
            sentiment TEXT,
            category TEXT,
            priority TEXT,
            routed_team TEXT,
            confidence REAL,
            escalated INTEGER DEFAULT 0,
            response TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS agent_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER NOT NULL,
            agent_name TEXT NOT NULL,
            log_message TEXT NOT NULL,
            payload_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (ticket_id) REFERENCES tickets(id)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS feedback_loop (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER NOT NULL,
            is_correct INTEGER NOT NULL,
            corrected_response TEXT,
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (ticket_id) REFERENCES tickets(id)
        )
    """)
    conn.commit()
    conn.close()


def save_ticket(state: Dict[str, Any]) -> int:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO tickets (
            ticket_text, order_id, intent, sentiment, category, priority,
            routed_team, confidence, escalated, response
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            state.get("query", ""),
            state.get("order_id"),
            state.get("intent"),
            state.get("sentiment"),
            state.get("category"),
            state.get("priority"),
            state.get("routed_team"),
            float(state.get("confidence", 0.0)),
            1 if state.get("escalated") else 0,
            state.get("response", ""),
        ),
    )
    ticket_id = cur.lastrowid
    for step in state.get("history", []):
        cur.execute(
            """
            INSERT INTO agent_logs (ticket_id, agent_name, log_message, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (ticket_id, step.get("agent", "System"), step.get("message", ""), json.dumps(step.get("data", {}))),
        )
    conn.commit()
    conn.close()
    return ticket_id


def get_ticket(ticket_id: int) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_logs(ticket_id: int) -> List[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT agent_name, log_message, payload_json, created_at FROM agent_logs WHERE ticket_id = ? ORDER BY id ASC",
        (ticket_id,),
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
        except Exception:
            d["payload"] = {}
        out.append(d)
    return out


def save_feedback(ticket_id: int, is_correct: bool, corrected_response: str = "", notes: str = "") -> int:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO feedback_loop (ticket_id, is_correct, corrected_response, notes) VALUES (?, ?, ?, ?)",
        (ticket_id, 1 if is_correct else 0, corrected_response, notes),
    )
    fid = cur.lastrowid
    conn.commit()
    conn.close()
    return fid


def get_analytics() -> Dict[str, Any]:
    conn = get_conn()
    cur = conn.cursor()
    total = cur.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    escalated = cur.execute("SELECT COUNT(*) FROM tickets WHERE escalated = 1").fetchone()[0]
    avg_conf = cur.execute("SELECT COALESCE(AVG(confidence), 0) FROM tickets").fetchone()[0]
    by_cat = cur.execute("SELECT category, COUNT(*) as cnt FROM tickets GROUP BY category").fetchall()
    feedback_cnt = cur.execute("SELECT COUNT(*) FROM feedback_loop").fetchone()[0]
    conn.close()
    return {
        "total_tickets": total,
        "escalated_tickets": escalated,
        "automation_rate": round(((total - escalated) / total) * 100, 1) if total else 0.0,
        "avg_confidence": round(float(avg_conf), 3),
        "by_category": {r["category"]: r["cnt"] for r in by_cat if r["category"]},
        "feedback_count": feedback_cnt,
    }
