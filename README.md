# 📚 Book Recommender & Insight Dashboard

A ready-to-run NLP portfolio project combining **data exploration**,
**text classification**, **sentiment analysis**, **vector search**, and a
**Gradio dashboard** — built around a book dataset.

## Quick start

```bash
pip install -r requirements.txt

# 1. Generate the sample dataset (skip this if you're using your own data)
python data/generate_sample_data.py

# 2. Launch the dashboard
python app.py
```

Open the local URL Gradio prints (usually `http://127.0.0.1:7860`).

## Project structure

```
book_recommender/
├── data/
│   ├── generate_sample_data.py   # creates data/books.csv (400 synthetic books)
│   └── books.csv                 # generated on first run
├── eda.py                        # data loading + exploration charts
├── classification.py             # TF-IDF + Logistic Regression genre classifier
├── sentiment.py                  # VADER sentiment analysis
├── vector_search.py              # TF-IDF + FAISS semantic search
├── app.py                        # Gradio dashboard (5 tabs)
├── requirements.txt
└── README.md
```

## What each module does

| Module | Skill demonstrated | Approach used | Output |
|---|---|---|---|
| `eda.py` | Data exploration | pandas + matplotlib | genre/rating distributions, review length vs. rating, top authors |
| `classification.py` | Text classification | TF-IDF + Logistic Regression | predicts genre from a description, with accuracy/F1 report |
| `sentiment.py` | Sentiment analysis | VADER (rule-based) | Positive/Neutral/Negative label + compound score per review |
| `vector_search.py` | Vector search | TF-IDF embeddings + FAISS `IndexFlatIP` | free-text query → top-k semantically similar books |
| `app.py` | Deployment / dashboard | Gradio `Blocks`, 5 tabs | ties all of the above into one interactive UI |

## Using your own dataset instead of the synthetic one

Download a real dataset, e.g.:
- [Goodreads Books](https://www.kaggle.com/datasets/austinreese/goodreads-books)
- [Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews)

Save it as `data/books.csv` with at least these columns:
`title, author, genre, description, review_text, rating`

Then skip step 1 above — everything else works unchanged.

## Why TF-IDF/VADER instead of transformers?

The baseline models (TF-IDF for classification/search, VADER for sentiment)
run instantly with no internet connection and no GPU, so the project works
out of the box anywhere. Each module (`classification.py`, `sentiment.py`,
`vector_search.py`) has a commented **"UPGRADE PATH"** block at the bottom
showing exactly how to swap in:

- `distilbert-base-uncased` (fine-tuned) for classification
- `cardiffnlp/twitter-roberta-base-sentiment-latest` for sentiment
- `sentence-transformers` (`all-MiniLM-L6-v2`) embeddings for vector search

This is worth doing once you have internet/GPU access — it's a strong
detail to mention in a grad-school application or portfolio ("started
with classical baselines, upgraded to fine-tuned transformers, compared
performance").

## Suggested next steps

1. Swap in the real Kaggle dataset for realistic (non-perfect) metrics.
2. Implement the transformer upgrade path and add a side-by-side
   comparison table (TF-IDF vs. distilbert accuracy, VADER vs. RoBERTa
   agreement rate).
3. Persist the FAISS index to disk (`faiss.write_index`) so it doesn't
   rebuild on every app restart.
4. Deploy the Gradio app to Hugging Face Spaces for a public demo link.
