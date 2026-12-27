"""
app.py
------
Gradio dashboard tying together EDA, genre classification, sentiment
analysis, and semantic vector search into one interface.

Run with:  python app.py
Then open the local URL Gradio prints (usually http://127.0.0.1:7860).
"""

import gradio as gr
import pandas as pd

from eda import (
    load_data, summary_stats,
    genre_distribution_fig, rating_distribution_fig,
    rating_vs_length_fig, top_authors_fig,
)
from classification import load_model, predict_genre
from sentiment import analyze_sentiment, add_sentiment_columns
from vector_search import BookVectorIndex

# --- Load everything once at startup ---
df = load_data()
stats = summary_stats(df)
genre_model = load_model()
vector_index = BookVectorIndex(df)
df_with_sentiment = add_sentiment_columns(df)


# --- Tab 1: EDA ---
def render_eda():
    text = (
        f"**Books:** {stats['n_books']}  |  "
        f"**Genres:** {stats['n_genres']}  |  "
        f"**Authors:** {stats['n_authors']}  |  "
        f"**Avg rating:** {stats['avg_rating']}  |  "
        f"**Avg review length:** {stats['avg_review_length']} words  |  "
        f"**Missing values:** {stats['missing_values']}"
    )
    return (
        text,
        genre_distribution_fig(df),
        rating_distribution_fig(df),
        rating_vs_length_fig(df),
        top_authors_fig(df),
    )


# --- Tab 2: Genre classification ---
def classify_genre(description):
    if not description or not description.strip():
        return "Enter a book description above.", None
    label, conf, top3 = predict_genre(description, genre_model)
    top3_df = pd.DataFrame(
        [(g, round(float(p), 3)) for g, p in top3],
        columns=["Genre", "Confidence"]
    )
    return f"**Predicted genre: {label}**  (confidence: {conf})", top3_df


# --- Tab 3: Sentiment analysis ---
def check_sentiment(review):
    if not review or not review.strip():
        return "Enter a review above.", None
    result = analyze_sentiment(review)
    breakdown = pd.DataFrame(
        [[result["raw"]["pos"], result["raw"]["neu"], result["raw"]["neg"], result["compound"]]],
        columns=["Positive", "Neutral", "Negative", "Compound"]
    )
    emoji = {"Positive": "🙂", "Negative": "🙁", "Neutral": "😐"}[result["label"]]
    return f"**Sentiment: {result['label']} {emoji}**  (compound score: {result['compound']})", breakdown


# --- Tab 4: Vector search recommendations ---
def recommend_books(query, top_k):
    if not query or not query.strip():
        return pd.DataFrame(columns=["Title", "Author", "Genre", "Rating", "Similarity", "Description"])
    results = vector_index.search(query, top_k=int(top_k))
    return pd.DataFrame([
        [r["title"], r["author"], r["genre"], r["rating"], r["similarity"], r["description"]]
        for r in results
    ], columns=["Title", "Author", "Genre", "Rating", "Similarity", "Description"])


# --- Tab 5: Combined book explorer ---
def explore_book(title):
    matches = df_with_sentiment[df_with_sentiment["title"] == title]
    if matches.empty:
        return "Book not found.", None, None
    row = matches.iloc[0]
    info = (
        f"**{row['title']}** by {row['author']}\n\n"
        f"Genre: {row['genre']}  |  Rating: {row['rating']}  |  "
        f"Review sentiment: {row['sentiment_label']}\n\n"
        f"{row['description']}"
    )
    similar = vector_index.search(row["title"] + ". " + row["description"], top_k=6)
    similar = [s for s in similar if s["title"] != title][:5]
    similar_df = pd.DataFrame([
        [s["title"], s["genre"], s["rating"], s["similarity"]] for s in similar
    ], columns=["Title", "Genre", "Rating", "Similarity"])
    return info, similar_df


with gr.Blocks(title="Book Recommender & Insight Dashboard") as demo:
    gr.Markdown("# 📚 Book Recommender & Review Analytics Dashboard")
    gr.Markdown(
        "Explore book data, classify genres, analyze review sentiment, "
        "and find semantically similar books — all in one place."
    )

    with gr.Tab("📊 Data Exploration"):
        eda_btn = gr.Button("Load / Refresh EDA")
        eda_summary = gr.Markdown()
        with gr.Row():
            genre_plot = gr.Plot(label="Genre distribution")
            rating_plot = gr.Plot(label="Rating distribution")
        with gr.Row():
            scatter_plot = gr.Plot(label="Review length vs. rating")
            authors_plot = gr.Plot(label="Top authors")
        eda_btn.click(render_eda, outputs=[eda_summary, genre_plot, rating_plot, scatter_plot, authors_plot])
        demo.load(render_eda, outputs=[eda_summary, genre_plot, rating_plot, scatter_plot, authors_plot])

    with gr.Tab("🏷️ Genre Classification"):
        gr.Markdown("Paste a book description and predict its genre (TF-IDF + Logistic Regression).")
        desc_input = gr.Textbox(lines=4, label="Book description",
                                 placeholder="A detective investigates a string of disappearances...")
        classify_btn = gr.Button("Classify")
        classify_output = gr.Markdown()
        classify_table = gr.Dataframe(label="Top 3 predictions")
        classify_btn.click(classify_genre, inputs=desc_input, outputs=[classify_output, classify_table])

    with gr.Tab("💬 Sentiment Analysis"):
        gr.Markdown("Paste a review to check its sentiment (VADER).")
        review_input = gr.Textbox(lines=4, label="Review text",
                                   placeholder="I couldn't put this book down...")
        sentiment_btn = gr.Button("Analyze")
        sentiment_output = gr.Markdown()
        sentiment_table = gr.Dataframe(label="Score breakdown")
        sentiment_btn.click(check_sentiment, inputs=review_input, outputs=[sentiment_output, sentiment_table])

    with gr.Tab("🔎 Semantic Recommendations"):
        gr.Markdown("Describe what you're in the mood for, in your own words.")
        query_input = gr.Textbox(lines=2, label="What are you looking for?",
                                  placeholder="atmospheric mystery with an unreliable narrator")
        top_k_input = gr.Slider(1, 10, value=5, step=1, label="Number of results")
        search_btn = gr.Button("Search")
        results_table = gr.Dataframe(label="Recommendations")
        search_btn.click(recommend_books, inputs=[query_input, top_k_input], outputs=results_table)

    with gr.Tab("📖 Book Explorer"):
        gr.Markdown("Pick a book to see its details, sentiment, and similar titles.")
        book_dropdown = gr.Dropdown(choices=sorted(df["title"].tolist()), label="Choose a book")
        explore_btn = gr.Button("Explore")
        explore_info = gr.Markdown()
        explore_similar = gr.Dataframe(label="Similar books")
        explore_btn.click(explore_book, inputs=book_dropdown, outputs=[explore_info, explore_similar])


if __name__ == "__main__":
    demo.launch()
