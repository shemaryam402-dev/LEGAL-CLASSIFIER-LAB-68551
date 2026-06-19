"""
preprocess.py
=============
Reusable text preprocessing utilities for the legal notice classifier.

Why this file exists (for the viva): the assignment requires a *reusable
function*, not inline code in the notebook. Every transformation step is
applied in a fixed order and explained with an inline comment so you can
defend each choice.
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Make sure the stopword corpus is available. If a student runs this on a
# fresh machine, this line downloads it once instead of crashing.
try:
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOPWORDS = set(stopwords.words("english"))

_stemmer = PorterStemmer()


def remove_html_tags(text: str) -> str:
    """Strip any HTML tags from the text.

    Legal notices are sometimes pasted from emails/web pages and can carry
    stray tags like <br> or <p>. We remove them so they don't get treated
    as vocabulary tokens.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """
    return re.sub(r"<[^>]+>", " ", text)


def to_lowercase(text: str) -> str:
    """Lowercase the text.

    Justification: "Contract" and "contract" should map to the same
    feature in Bag-of-Words / TF-IDF, otherwise we double our vocabulary
    size for no benefit.
    """
    return text.lower()


def remove_punctuation_and_special_chars(text: str) -> str:
    """Remove punctuation and special characters, keep plain word/number chars.

    Justification: punctuation (periods, $ signs, section symbols like
    section-sign) does not usually carry discriminative signal for *topic*
    classification here, and removing it keeps the vocabulary clean.
    """
    text = re.sub(r"[^\w\s]", " ", text)
    return text


def tokenize(text: str) -> list:
    """Split text into whitespace-separated tokens.

    Justification: scikit-learn vectorizers can tokenize internally, but
    we tokenize explicitly here so stopword removal and stemming can be
    applied in a controlled, inspectable order (a requirement of the
    rubric).
    """
    return text.split()


def remove_stopwords(tokens: list) -> list:
    """Remove common English stopwords (NLTK list).

    Justification: words like "the", "is", "to" appear in every class and
    add noise rather than signal for a 3-class topic classifier. We use
    NLTK's standard list (rather than a hand-rolled custom list) because
    it is well-tested and keeps the pipeline reproducible.
    """
    return [t for t in tokens if t not in STOPWORDS]


def stem_tokens(tokens: list) -> list:
    """Reduce tokens to their stem using the Porter stemmer.

    Justification: stemming is chosen over lemmatisation because it is
    faster (no POS tagging needed) and legal notices use a fairly
    consistent, formal vocabulary where aggressive stemming (e.g.
    "infringement"/"infringing" both reduce to "infring") still groups
    related terms usefully for a bag-of-words style model.
    """
    return [_stemmer.stem(t) for t in tokens]


def preprocess_text(text: str) -> str:
    """Run the full preprocessing pipeline on one document.

    Steps (in order, each justified above):
        1. HTML tag removal
        2. Lowercasing
        3. Punctuation / special character removal
        4. Tokenisation
        5. Stopword removal
        6. Stemming

    Parameters
    ----------
    text : str
        Raw legal notice text.

    Returns
    -------
    str
        Cleaned text, ready to be fed into CountVectorizer / TfidfVectorizer.
    """
    text = remove_html_tags(text)
    text = to_lowercase(text)
    text = remove_punctuation_and_special_chars(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return " ".join(tokens)


def preprocess_corpus(texts) -> list:
    """Apply preprocess_text to an iterable of documents.

    Parameters
    ----------
    texts : Iterable[str]

    Returns
    -------
    list[str]
    """
    return [preprocess_text(t) for t in texts]


if __name__ == "__main__":
    sample = "NOTICE OF CONTRACT TERMINATION <br> This is a TEST! $25,000 due."
    print("Before:", sample)
    print("After :", preprocess_text(sample))
