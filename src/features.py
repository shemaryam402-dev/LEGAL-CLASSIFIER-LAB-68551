"""
features.py
===========
Feature extraction utilities: Bag-of-Words and TF-IDF representations.

Both vectorisers are built with max_features capped (read from
config.json in the notebook) so vocabulary size stays controlled and
comparable across runs.
"""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def build_bow_vectorizer(max_features: int = 5000) -> CountVectorizer:
    """Create a Bag-of-Words (raw count) vectorizer.

    Parameters
    ----------
    max_features : int
        Maximum vocabulary size, keeps only the most frequent terms.

    Returns
    -------
    CountVectorizer
        Unfitted vectorizer; call .fit_transform() on training text.
    """
    return CountVectorizer(max_features=max_features)


def build_tfidf_vectorizer(max_features: int = 5000) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer.

    sublinear_tf=True is used because legal notices repeat key terms
    (e.g. "notice", "breach") many times; sublinear scaling (1 + log(tf))
    stops very frequent terms from dominating the vector purely because
    of raw repetition count.

    Parameters
    ----------
    max_features : int

    Returns
    -------
    TfidfVectorizer
    """
    return TfidfVectorizer(max_features=max_features, sublinear_tf=True)


def top_terms_per_class(vectorizer, X, labels, class_name, top_n: int = 20):
    """Return the top-N terms by summed weight for one class.

    Works for both CountVectorizer output (raw counts) and TfidfVectorizer
    output (tfidf weights) since both return a sparse matrix aligned with
    vectorizer.get_feature_names_out().

    Parameters
    ----------
    vectorizer : CountVectorizer or TfidfVectorizer
        Already fitted on the full / training corpus.
    X : scipy.sparse matrix
        Document-term matrix produced by the same vectorizer.
    labels : array-like
        Class label for every row in X.
    class_name : str
        Which class to compute the top terms for.
    top_n : int
        How many terms to return.

    Returns
    -------
    list[tuple[str, float]]
        (term, summed_weight) pairs, sorted descending.
    """
    labels = np.asarray(labels)
    mask = labels == class_name
    class_matrix = X[mask]
    summed = np.asarray(class_matrix.sum(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    top_idx = np.argsort(summed)[::-1][:top_n]
    return [(terms[i], float(summed[i])) for i in top_idx]
