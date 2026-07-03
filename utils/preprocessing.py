"""
preprocessing.py
-----------------
This file contains all the text-cleaning functions used to prepare
raw job posting text before it is fed into the TF-IDF vectorizer.

Why do we need this?
Machine Learning models cannot understand raw, messy text. Job
descriptions usually contain punctuation, numbers, HTML leftovers,
extra spaces, and common "filler" words (stopwords) that do not add
much meaning. Cleaning the text first helps the model focus on the
words that actually matter.
"""

import re
import string

# ---------------------------------------------------------
# Stopwords list
# ---------------------------------------------------------
# We try to use NLTK's stopwords list (it's more complete).
# If NLTK data is not downloaded yet, we fall back to a small
# built-in list so the project still works without internet access.
try:
    import nltk
    from nltk.corpus import stopwords

    try:
        STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOPWORDS = set(stopwords.words("english"))
except Exception:
    # Fallback stopword list (covers the most common English filler words)
    STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "if", "then", "so", "to",
        "of", "in", "on", "at", "for", "with", "is", "are", "was", "were",
        "be", "been", "being", "this", "that", "these", "those", "it",
        "its", "as", "by", "from", "we", "you", "your", "our", "they",
        "he", "she", "his", "her", "them", "will", "would", "can",
        "could", "should", "have", "has", "had", "do", "does", "did",
        "not", "no", "yes", "up", "out", "about", "into", "over", "than"
    }


def to_lowercase(text: str) -> str:
    """Convert all characters in the text to lowercase."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Remove all punctuation marks (., !, ?, #, etc.) from the text."""
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_numbers(text: str) -> str:
    """Remove all digits (0-9) from the text."""
    return re.sub(r"\d+", "", text)


def remove_extra_spaces(text: str) -> str:
    """Collapse multiple spaces/tabs/newlines into a single space and trim."""
    return re.sub(r"\s+", " ", text).strip()


def remove_stopwords(text: str) -> str:
    """Remove common English stopwords (the, is, and, etc.) from the text."""
    words = text.split()
    filtered_words = [word for word in words if word not in STOPWORDS]
    return " ".join(filtered_words)


def clean_text(text: str) -> str:
    """
    Master cleaning function.

    Runs the raw text through every cleaning step, in order:
    1. Lowercase everything
    2. Remove punctuation
    3. Remove numbers
    4. Remove stopwords
    5. Remove extra spaces

    This is the single function that both training and prediction
    code should call, to guarantee the text is cleaned the exact
    same way every time.
    """
    if not isinstance(text, str):
        return ""

    text = to_lowercase(text)
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_stopwords(text)
    text = remove_extra_spaces(text)

    return text


def merge_text_columns(row, columns=None) -> str:
    """
    Combine multiple text columns (title, company_profile, description,
    requirements, benefits) into a single text string for one row of
    the dataset.

    Parameters:
        row (dict or pandas Series): a single row of the dataset
        columns (list): which columns to merge (defaults to the
                         standard job-posting text columns)

    Returns:
        str: all the column values joined together with spaces
    """
    if columns is None:
        columns = ["title", "company_profile", "description",
                   "requirements", "benefits"]

    parts = []
    for col in columns:
        value = row.get(col, "")
        if isinstance(value, str):
            parts.append(value)

    return " ".join(parts)
