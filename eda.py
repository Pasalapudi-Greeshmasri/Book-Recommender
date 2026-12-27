"""
eda.py
------
Data exploration utilities. Import these functions into the Gradio app,
or run this file directly for a quick console summary + saved PNG charts.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "books.csv"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["description"] = df["description"].fillna("")
    df["review_text"] = df["review_text"].fillna("")
    df["review_length"] = df["review_text"].str.split().apply(len)
    return df


def summary_stats(df: pd.DataFrame) -> dict:
    return {
        "n_books": len(df),
        "n_genres": df["genre"].nunique(),
        "n_authors": df["author"].nunique(),
        "avg_rating": round(df["rating"].mean(), 2),
        "avg_review_length": round(df["review_length"].mean(), 1),
        "missing_values": int(df.isna().sum().sum()),
    }


def genre_distribution_fig(df: pd.DataFrame):
    counts = df["genre"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_title("Books per Genre")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return fig


def rating_distribution_fig(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["rating"], bins=15, color="#55A868", edgecolor="white")
    ax.set_title("Rating Distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    return fig


def rating_vs_length_fig(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(df["review_length"], df["rating"], alpha=0.4, color="#C44E52")
    ax.set_title("Review Length vs. Rating")
    ax.set_xlabel("Review length (words)")
    ax.set_ylabel("Rating")
    plt.tight_layout()
    return fig


def top_authors_fig(df: pd.DataFrame, top_n: int = 10):
    counts = df["author"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="barh", ax=ax, color="#8172B2")
    ax.invert_yaxis()
    ax.set_title(f"Top {top_n} Authors by Book Count")
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    df = load_data()
    stats = summary_stats(df)
    print("Summary statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    for name, fig_fn in [
        ("genre_distribution.png", genre_distribution_fig),
        ("rating_distribution.png", rating_distribution_fig),
        ("rating_vs_length.png", rating_vs_length_fig),
        ("top_authors.png", top_authors_fig),
    ]:
        fig = fig_fn(df)
        fig.savefig(out_dir / name, dpi=120)
        print(f"Saved {out_dir / name}")
