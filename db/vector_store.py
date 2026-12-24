from pathlib import Path
from typing import Dict, List
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")


class KnowledgeRetriever:
    """Lightweight RAG retriever over FAQs and past resolved tickets."""

    def __init__(self) -> None:
        self.docs: List[Dict[str, str]] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = None
        self._load_sources()

    def _pick_file(self, preferred: str, fallback: str) -> Path:
        p = DATA_DIR / preferred
        return p if p.exists() else DATA_DIR / fallback

    def _load_sources(self) -> None:
        faq_path = self._pick_file("faq_knowledge_base_150.csv", "faq_knowledge_base_sample.csv")
        if faq_path.exists():
            df = pd.read_csv(faq_path).fillna("")
            for _, row in df.iterrows():
                q = str(row.get("question", row.get("Question", "")))
                a = str(row.get("answer", row.get("Answer", "")))
                cat = str(row.get("ticket_category", row.get("category", row.get("Category", "General"))))
                if q or a:
                    self.docs.append({
                        "source": "FAQ",
                        "category": cat,
                        "title": q[:120],
                        "content": a,
                        "text": f"{cat} {q} {a}",
                    })

        tkt_path = self._pick_file("support_tickets_10k.csv", "support_tickets_sample.csv")
        if tkt_path.exists():
            df = pd.read_csv(tkt_path).fillna("").head(500)
            for _, row in df.iterrows():
                text = str(row.get("text", row.get("ticket_text", row.get("description", ""))))
                res = str(row.get("resolution_text", row.get("resolution", row.get("answer", ""))))
                cat = str(row.get("ticket_category", row.get("category", row.get("Category", "General"))))
                if text and res:
                    self.docs.append({
                        "source": "PastTicket",
                        "category": cat,
                        "title": text[:120],
                        "content": res,
                        "text": f"{cat} {text} {res}",
                    })

        if self.docs:
            self.matrix = self.vectorizer.fit_transform([d["text"] for d in self.docs])

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if not self.docs or self.matrix is None or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = sims.argsort()[::-1][:top_k]
        results = []
        for idx in top_idx:
            score = float(sims[idx])
            if score > 0:
                item = dict(self.docs[idx])
                item["score"] = round(score, 3)
                results.append(item)
        return results
