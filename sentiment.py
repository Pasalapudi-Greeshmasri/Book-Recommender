"""
sentiment.py
------------
Sentiment analysis on review text.

Baseline: VADER (rule-based, no model download, works fully offline,
good for short reviews). Upgrade path: swap in a pretrained transformer
pipeline (e.g. cardiffnlp/twitter-roberta-base-sentiment) once you have
internet access -- see the commented block at the bottom.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from eda import load_data

_analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(text: str) -> dict:
    scores = _analyzer.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return {"label": label, "compound": round(compound, 3), "raw": scores}


def add_sentiment_columns(df=None):
    if df is None:
        df = load_data()
    results = df["review_text"].apply(analyze_sentiment)
    df = df.copy()
    df["sentiment_label"] = results.apply(lambda r: r["label"])
    df["sentiment_score"] = results.apply(lambda r: r["compound"])
    return df


if __name__ == "__main__":
    df = add_sentiment_columns()
    print(df[["title", "rating", "sentiment_label", "sentiment_score"]].head(10))

    # Sanity check: does sentiment correlate with star rating?
    corr = df["rating"].corr(df["sentiment_score"])
    print(f"\nCorrelation between rating and sentiment score: {corr:.3f}")

    print("\nSentiment label counts:")
    print(df["sentiment_label"].value_counts())

# ---------------------------------------------------------------------------
# UPGRADE PATH: pretrained transformer sentiment model (requires internet
# to download weights on first run). Sketch:
#
# from transformers import pipeline
# sentiment_pipe = pipeline(
#     "sentiment-analysis",
#     model="cardiffnlp/twitter-roberta-base-sentiment-latest"
# )
# def analyze_sentiment_transformer(text: str) -> dict:
#     result = sentiment_pipe(text)[0]
#     return {"label": result["label"], "compound": result["score"]}
# ---------------------------------------------------------------------------
