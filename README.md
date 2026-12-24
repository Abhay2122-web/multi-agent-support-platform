# Multi-Agent Customer Support Intelligence Platform

Complete, ready-to-run GUVI | HCL Capstone starter repository covering all 6 agents, RAG retrieval, SQLite persistence, FastAPI backend, Streamlit Chat UI, and pytest suite.

## Quick Start (3 Commands)

```bash
pip install -r requirements.txt
python ml/train_classifier.py
streamlit run ui/app.py
```

*(Optional)* Drop your full `support_tickets_10k.csv` and `faq_knowledge_base_150.csv` into `data/` and re-run `python ml/train_classifier.py` to train on the full 10k dataset.

## Run FastAPI Backend (Optional)

```bash
uvicorn api.main:app --reload
```
Endpoints:
- `POST /ticket` & `POST /process`
- `GET /ticket/{id}`
- `GET /logs/{id}`
- `POST /feedback`
- `GET /analytics`

## Run Tests

```bash
pytest -q
```
