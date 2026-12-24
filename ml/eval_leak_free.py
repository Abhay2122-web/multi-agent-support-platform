import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/support_tickets_10k.csv")
text_col = "ticket_text" if "ticket_text" in df.columns else df.columns[0]
cat_col = "ticket_category" if "ticket_category" in df.columns else "category"

dedup = df.drop_duplicates(subset=[text_col]).copy()
print(f"Rows: {len(df)} -> Unique texts: {len(dedup)}")

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
text_groups = dedup[text_col].astype(str).str.slice(0, 40)

for tr_idx, te_idx in splitter.split(dedup, dedup[cat_col], groups=text_groups):
    tr, te = dedup.iloc[tr_idx], dedup.iloc[te_idx]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(tr[text_col].astype(str), tr[cat_col].astype(str))
    preds = pipe.predict(te[text_col].astype(str))
    print(
        f"Deduplicated split -> acc={accuracy_score(te[cat_col], preds):.3f}, "
        f"macro_f1={f1_score(te[cat_col], preds, average='macro'):.3f}"
    )