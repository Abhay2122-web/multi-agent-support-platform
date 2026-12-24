# Multi-Agent Customer Support Intelligence Platform

**GUVI | HCL Capstone Project** — An end-to-end automated customer support system powered by a 6-agent LangGraph-style pipeline, trained on 10,000 support tickets (`support_tickets_10k.csv`), and backed by category-aware RAG retrieval, SQLite persistence, FastAPI, and a Streamlit Chat UI.

---

## System Architecture (6-Agent Pipeline)

1. **Intake Agent:** Cleans incoming ticket text and extracts metadata (such as `order_id`, e.g., `ORD1021`).
2. **Classification Agent:** Uses TF-IDF + Logistic Regression models trained on 10,000 rows to predict **Category**, **Priority**, and **Sentiment**, then routes tickets via `TEAM_MAP` with domain guards for `Delivery Issue`, `Payment Issue`, `Refund & Return`, and `Product Issue` (`Quality & Replacement Team`).
3. **Retrieval Agent (RAG):** Searches `faq_knowledge_base_150.csv` and past resolved tickets (`resolution_text`) using category-aware TF-IDF cosine similarity with score boosting.
4. **Response Agent:** Generates a grounded reply citing the top RAG source (`FAQ` or `PastTicket`) with a damaged-item response guard to prevent unrelated payment-hold text from leaking into product-issue tickets.
5. **Escalation Agent (HITL):** Flags tickets for human review (`Escalated: YES`) when confidence is low (`< 0.60`), sentiment is `Angry / Negative`, or the ticket is a `High`-priority financial issue (`Payment` / `Refund`).
6. **Learning & Logging Agent:** Persists tickets, step-by-step agent logs, and user feedback into SQLite for live analytics.

---

## Project Structure

```text
multi_agent_support_platform/
├── agents/
│   └── pipeline.py           # 6-agent orchestration, routing map, and domain guards
├── api/
│   └── main.py               # FastAPI backend (/ticket, /process, /logs, /feedback, /analytics)
├── data/
│   ├── support_tickets_10k.csv
│   └── faq_knowledge_base_150.csv
├── db/
│   ├── database.py           # SQLite schema & logging helpers
│   └── vector_store.py       # Category-aware TF-IDF RAG retriever
├── ml/
│   ├── train_classifier.py   # Trains category & priority models on 10k rows
│   └── eval_leak_free.py     # Deduplicated / GroupShuffleSplit benchmark script
├── tests/
│   └── test_pipeline.py      # End-to-end pytest suite
├── ui/
│   └── app.py                # Streamlit Chat UI + Agent Logs + Analytics Dashboard
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Train Models on the 10k Dataset
```powershell
python ml/train_classifier.py
```

### 3. Run Tests
```powershell
python -m pytest -q
```

### 4. Launch the Application
Start the Streamlit UI:
```powershell
python -m streamlit run ui/app.py
```
*(Optional)* Start the FastAPI backend in a separate terminal:
```powershell
python -m uvicorn api.main:app --reload
```
FastAPI interactive docs will be available at `http://localhost:8000/docs`.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/ticket` & `/process` | Run the 6-agent pipeline on a support ticket |
| `GET` | `/ticket/{id}` | Retrieve a processed ticket record |
| `GET` | `/logs/{id}` | Retrieve step-by-step agent decision logs |
| `POST` | `/feedback` | Submit user feedback for analytics |
| `GET` | `/analytics` | Fetch aggregated ticket and escalation metrics |

---

## Routing & Escalation Highlights

| Sample Query | Predicted Category | Routed Team | Escalation |
| :--- | :--- | :--- | :--- |
| *"My order ORD1021 is delayed by 4 days..."* | Delivery Issue | Logistics & Courier Team | YES (negative sentiment) |
| *"I was charged twice on my card for ORD2045!"* | Payment Issue | Billing & Payments Team | YES (sentiment + high-priority financial) |
| *"When will I get my refund for ORD3312?"* | Refund & Return | Returns & Refunds Team | YES (high-priority financial) |
| *"I received a broken item in ORD9910..."* | Product Issue | Quality & Replacement Team | YES (negative sentiment + product guard) |

---

## Scope & Evaluation Caveats

- **Retrieval & Responses:** Uses local TF-IDF cosine similarity and grounded template responses rather than external LLM APIs or FAISS/Chroma.
- **Feedback Loop:** User feedback is persisted in SQLite for analytics rather than triggering automatic online model retraining.
- **Model Metrics:** A standard stratified split on `support_tickets_10k.csv` can yield `1.000` accuracy due to repeated template phrasing. Run `python ml/eval_leak_free.py` for a deduplicated, grouped evaluation split.