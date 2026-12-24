from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_DIR = Path("data")
ARTIFACT_DIR = Path("ml/artifacts")


def train() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "support_tickets_10k.csv"
    if not path.exists():
        path = DATA_DIR / "support_tickets_sample.csv"

    df = pd.read_csv(path).fillna("")
    text_col = next((c for c in ["text", "ticket_text", "description", "query"] if c in df.columns), df.columns[0])
    cat_col = next((c for c in ["ticket_category", "category", "Category", "label"] if c in df.columns), None)
    pri_col = next((c for c in ["priority", "Priority"] if c in df.columns), None)

    if cat_col:
        cat_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
        X_c = df[text_col].astype(str)
        y_c = df[cat_col].astype(str)
        try:
            Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X_c, y_c, test_size=0.2, random_state=42, stratify=y_c)
            cat_pipe.fit(Xc_tr, yc_tr)
            preds = cat_pipe.predict(Xc_te)
            print(f"Category holdout acc={accuracy_score(yc_te, preds):.3f}, macro_f1={f1_score(yc_te, preds, average='macro'):.3f}")
        except Exception:
            pass
        cat_pipe.fit(X_c, y_c)
        joblib.dump(cat_pipe, ARTIFACT_DIR / "category_model.joblib")
        print(f"Saved category model trained on {len(df)} rows from {path.name}")

    if pri_col:
        pri_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
        pri_pipe.fit(df[text_col].astype(str), df[pri_col].astype(str))
        joblib.dump(pri_pipe, ARTIFACT_DIR / "priority_model.joblib")
        print(f"Saved priority model trained on {len(df)} rows from {path.name}")


if __name__ == "__main__":
    train()
