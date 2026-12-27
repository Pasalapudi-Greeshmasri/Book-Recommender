"""
classification.py
------------------
Genre classification from book descriptions.

Baseline: TF-IDF + Logistic Regression (fast, no GPU, trains in seconds).
Upgrade path: swap `train_model()` for a fine-tuned transformer
(e.g. distilbert-base-uncased via Hugging Face `transformers.Trainer`) --
see the commented block at the bottom for a starting point once you have
internet/GPU access for model downloads.
"""

import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from eda import load_data

MODEL_PATH = Path(__file__).parent / "outputs" / "genre_classifier.joblib"


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train_model(df=None, save: bool = True):
    if df is None:
        df = load_data()

    X = df["description"]
    y = df["genre"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, zero_division=0)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 3),
    }

    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)

    return pipeline, metrics, report


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        pipeline, _, _ = train_model()
        return pipeline
    return joblib.load(MODEL_PATH)


def predict_genre(text: str, pipeline: Pipeline = None):
    if pipeline is None:
        pipeline = load_model()
    proba = pipeline.predict_proba([text])[0]
    classes = pipeline.classes_
    ranked = sorted(zip(classes, proba), key=lambda x: -x[1])
    top_label, top_conf = ranked[0]
    return top_label, round(float(top_conf), 3), ranked[:3]


if __name__ == "__main__":
    pipeline, metrics, report = train_model()
    print("Metrics:", metrics)
    print(report)

    sample = "A detective investigates a string of disappearances in a snowbound village."
    label, conf, top3 = predict_genre(sample, pipeline)
    print(f"\nSample prediction: '{sample}'")
    print(f"  -> {label} (confidence {conf})")
    print("  Top 3:", top3)

# ---------------------------------------------------------------------------
# UPGRADE PATH: fine-tuning distilbert instead of TF-IDF (requires internet
# to download the base model + a GPU is recommended). Sketch:
#
# from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
# import datasets
#
# tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
# model = AutoModelForSequenceClassification.from_pretrained(
#     "distilbert-base-uncased", num_labels=df["genre"].nunique()
# )
# ds = datasets.Dataset.from_pandas(df[["description", "genre"]])
# ds = ds.map(lambda x: tokenizer(x["description"], truncation=True, padding="max_length"))
# # ... encode labels, split, then Trainer(...).train()
# ---------------------------------------------------------------------------
