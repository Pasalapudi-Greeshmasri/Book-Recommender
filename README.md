# Book Recommender

**Mood-based book recommendations using NLP.**

Describe how you feel in a few words or sentences, and the recommender maps your mood to book-related tags to suggest what to read.

## How it works

```
Free-text input ("how are you feeling?")
        ↓
Sentiment polarity (VADER) + emotion scores (NRC Emotion Lexicon)
        ↓
Mood signals mapped to book-related mood tags
        ↓
Book recommendations
```

- **Sentiment polarity:** VADER scores how positive or negative the text is.
- **Emotion scores:** the NRC Emotion Lexicon scores emotions such as joy, sadness, fear and anger in the text.
- **Mood mapping:** the polarity and emotion signals are combined and mapped to mood tags that describe books.

## Tech stack

Python · NLP · VADER · NRC Emotion Lexicon

## Run locally

```bash
git clone https://github.com/Pasalapudi-Greeshmasri/Book-Recommender.git
cd Book-Recommender
pip install -r requirements.txt
python YOUR_FILE.py
```

## About the NRC Emotion Lexicon

The NRC Emotion Lexicon is created by Saif M. Mohammad and Peter Turney (National Research Council Canada) and has its own terms of use. This repository does not redistribute the lexicon. Download it from the official NRC website and place it in the project folder as described in the code.

## Author

Greeshma Sri Pasalapudi

- LinkedIn: [Greeshma Sri Pasalapudi](https://www.linkedin.com/in/pasalapudi-greeshmasri)
- GitHub: [Pasalapudi-Greeshmasri](https://github.com/Pasalapudi-Greeshmasri)
