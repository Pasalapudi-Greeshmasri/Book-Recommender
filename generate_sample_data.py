"""
generate_sample_data.py
------------------------
Creates a ready-to-use synthetic book dataset (data/books.csv) so the whole
project runs immediately without waiting on a Kaggle download.

To use a REAL dataset instead:
  1. Download e.g. https://www.kaggle.com/datasets/austinreese/goodreads-books
     or https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews
  2. Save it as data/books.csv with (at minimum) these columns:
     title, author, genre, description, review_text, rating
  3. Skip running this script.
"""

import random
import pandas as pd
from pathlib import Path

random.seed(42)

GENRES = ["Mystery", "Romance", "Science Fiction", "Fantasy", "Horror",
          "Historical Fiction", "Biography", "Self-Help", "Thriller", "Literary Fiction"]

AUTHORS = ["A. Rowen", "M. Castillo", "J. Okafor", "S. Lindqvist", "R. Bhatt",
           "T. Marchetti", "L. Nakamura", "E. Fontaine", "K. Osei", "P. Andersson"]

TEMPLATES = {
    "Mystery": [
        "A jaded detective unravels a web of lies in a fog-choked coastal town after a body washes ashore.",
        "When a locked-room murder baffles the police, an amateur sleuth with a photographic memory steps in.",
        "A cold case reopens when new evidence links it to a string of unsolved disappearances.",
    ],
    "Romance": [
        "Two rival chefs are forced to share a food truck and slowly fall for each other over burnt croissants.",
        "A wedding planner who doesn't believe in love meets a widower determined to prove her wrong.",
        "Childhood pen pals reunite as adults and must decide if their letters meant what they hoped.",
    ],
    "Science Fiction": [
        "A generation ship's AI begins hiding secrets from the crew as Earth's signal goes silent.",
        "In a near-future city run by algorithms, a glitch reveals a hidden layer of consciousness.",
        "Colonists on a terraformed moon discover the planet's ecosystem is quietly adapting to them.",
    ],
    "Fantasy": [
        "An exiled princess bargains with a dying god to reclaim her throne, at a terrible cost.",
        "A librarian discovers her archive is a prison for forgotten myths that are starting to escape.",
        "Twin siblings on opposite sides of a war must decide if blood outweighs belief.",
    ],
    "Horror": [
        "A family moves into a house that remembers every previous owner, and wants one more.",
        "Researchers at an Arctic station realize the thing they thawed out is still thinking.",
        "A small town's annual festival hides a ritual none of the newcomers were warned about.",
    ],
    "Historical Fiction": [
        "A seamstress in Reconstruction-era Charleston stitches coded messages into quilts for the Underground Railroad's successors.",
        "During the fall of a 16th-century trading empire, a cartographer race to save a city's maps.",
        "A young telegraph operator becomes an unlikely witness to a nation's turning point.",
    ],
    "Biography": [
        "The untold story of an engineer whose overlooked designs quietly reshaped modern aviation.",
        "A deeply reported life of a jazz musician who traded fame for artistic freedom.",
        "The story of a reluctant activist who became the face of a movement she never sought.",
    ],
    "Self-Help": [
        "A practical framework for rebuilding focus in a world engineered to fracture it.",
        "Short, science-backed exercises for turning chronic self-doubt into steady confidence.",
        "A guide to making better decisions faster by trusting structured intuition.",
    ],
    "Thriller": [
        "A cybersecurity analyst discovers the breach she's investigating traces back to her own team.",
        "An extraction specialist takes one last job that turns out to be a trap years in the making.",
        "A journalist's exposé puts her family under surveillance by the very people she's investigating.",
    ],
    "Literary Fiction": [
        "Three siblings reconvene at their childhood home to settle an inheritance and old resentments.",
        "A quiet meditation on grief, told through a year of a widow's letters she never sends.",
        "An immigrant's fragmented memory of two countries slowly reassembles into a single story.",
    ],
}

POSITIVE_SNIPPETS = [
    "I couldn't put this book down, the pacing was perfect.",
    "Beautifully written with characters that felt completely real.",
    "One of the best books I've read this year, highly recommend.",
    "The twist at the end genuinely surprised me in the best way.",
    "Such an emotionally resonant story, it stayed with me for days.",
]
NEGATIVE_SNIPPETS = [
    "The plot dragged in the middle and I nearly gave up.",
    "I found the main character frustrating and hard to root for.",
    "Disappointing ending after such a strong start.",
    "Too many subplots that never really went anywhere.",
    "The dialogue felt stiff and unnatural throughout.",
]
NEUTRAL_SNIPPETS = [
    "It was an okay read, nothing special but not bad either.",
    "Decent premise but the execution was uneven.",
    "Some parts were engaging, others felt like filler.",
    "Worth a library borrow, maybe not a purchase.",
    "A fairly standard entry in the genre, does what it says.",
]


def make_row(i):
    genre = random.choice(GENRES)
    author = random.choice(AUTHORS)
    description = random.choice(TEMPLATES[genre])
    title = f"{random.choice(['The', 'A', 'Beneath', 'After', 'Before'])} " \
            f"{random.choice(['Silence', 'Harbor', 'Ledger', 'Garden', 'Signal', 'Ember', 'Tide', 'Vault'])}" \
            f"{random.choice(['', ' of Glass', ' Untold', ' Rewritten', ''])}"

    rating = round(random.triangular(2.5, 5.0, 4.0), 2)
    if rating >= 4.2:
        review = random.choice(POSITIVE_SNIPPETS)
    elif rating <= 3.2:
        review = random.choice(NEGATIVE_SNIPPETS)
    else:
        review = random.choice(NEUTRAL_SNIPPETS)

    return {
        "book_id": i,
        "title": title,
        "author": author,
        "genre": genre,
        "description": description,
        "review_text": review,
        "rating": rating,
    }


def main(n=400):
    rows = [make_row(i) for i in range(1, n + 1)]
    df = pd.DataFrame(rows)
    out_path = Path(__file__).parent / "books.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
