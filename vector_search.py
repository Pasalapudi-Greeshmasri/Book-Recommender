"""
vector_search.py
-----------------
Semantic search over book descriptions so users can query in free text
("atmospheric mystery with an unreliable narrator") and get back the
most similar books, not just keyword matches.

Baseline embedding: TF-IDF vectors (no internet/model download needed,
works instantly). FAISS is used as the actual vector index/search engine
on top of these vectors, which is the same interface you'd use with
richer embeddings.

Upgrade path (recommended once you have internet access): swap the TF-IDF
vectors for `sentence-transformers` embeddings (e.g. all-MiniLM-L6-v2).
This captures meaning, not just word overlap, and is a drop-in change --
see build_index() and the commented block at the bottom.
"""

import numpy as np
import faiss
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

from eda import load_data

INDEX_DIR = Path(__file__).parent / "outputs"


class BookVectorIndex:
    def __init__(self, df=None):
        self.df = df if df is not None else load_data()
        self.vectorizer = None
        self.index = None
        self._build()

    def _build(self):
        texts = (self.df["title"] + ". " + self.df["description"]).tolist()

        # --- Baseline: TF-IDF embeddings (offline, instant) ---
        self.vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
        vectors = self.vectorizer.fit_transform(texts).toarray().astype("float32")

        # Normalize so inner product == cosine similarity
        faiss.normalize_L2(vectors)

        self.dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vectors)

    def _embed_query(self, query: str) -> np.ndarray:
        vec = self.vectorizer.transform([query]).toarray().astype("float32")
        faiss.normalize_L2(vec)
        return vec

    def search(self, query: str, top_k: int = 5):
        query_vec = self._embed_query(query)
        scores, indices = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            row = self.df.iloc[idx]
            results.append({
                "title": row["title"],
                "author": row["author"],
                "genre": row["genre"],
                "description": row["description"],
                "rating": row["rating"],
                "similarity": round(float(score), 3),
            })
        return results


if __name__ == "__main__":
    idx = BookVectorIndex()
    query = "an unreliable narrator caught up in a slow-burn small town mystery"
    print(f"Query: {query}\n")
    for r in idx.search(query, top_k=5):
        print(f"  [{r['similarity']}] {r['title']} ({r['genre']}) - {r['description'][:70]}...")

# ---------------------------------------------------------------------------
# UPGRADE PATH: sentence-transformers embeddings instead of TF-IDF
# (requires internet to download the model on first run). Sketch:
#
# from sentence_transformers import SentenceTransformer
# model = SentenceTransformer("all-MiniLM-L6-v2")
# vectors = model.encode(texts, normalize_embeddings=True).astype("float32")
# index = faiss.IndexFlatIP(vectors.shape[1])
# index.add(vectors)
# # query time:
# query_vec = model.encode([query], normalize_embeddings=True).astype("float32")
# scores, indices = index.search(query_vec, top_k)
# ---------------------------------------------------------------------------
