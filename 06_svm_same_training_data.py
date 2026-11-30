"""Fair comparison: train TF-IDF + SVM on the SAME 20,000 emails RoBERTa used.

Reads data/train.csv and the six test files in data/, writes
data/svm_same_training_results.csv.   Usage:  python3 06_svm_same_training_data.py
"""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

D = Path("data")
SETS = {"clean": "test", "typos": "test_typos", "synonyms": "test_synonyms",
        "char_swaps": "test_char_swaps", "all_combined": "test_all_combined",
        "external": "test_external"}

train = pd.read_csv(D / "train.csv").dropna()
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LinearSVC(C=1.0, class_weight="balanced", random_state=42),
).fit(train["text"].astype(str), train["label"])

rows = []
for name, f in SETS.items():
    d = pd.read_csv(D / f"{f}.csv").dropna()
    pred, y = model.predict(d["text"].astype(str)), d["label"]
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rows.append(dict(test_set=name, accuracy=accuracy_score(y, pred), precision=p, recall=r,
                     f1=f1, false_positive_rate=fp / (fp + tn), rows=len(d)))
out = pd.DataFrame(rows)
out.to_csv(D / "svm_same_training_results.csv", index=False)
print(out.round(4).to_string(index=False))
