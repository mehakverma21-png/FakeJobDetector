"""
predict.py
----------
This file contains the reusable prediction logic used by the Flask
web app (app.py). It loads the trained model + vectorizer once, and
exposes a single function: predict_job(text).

The prediction also comes with "Explainable AI" output:
- Top suspicious words that pushed the model toward FAKE
- Rule-based reasons (unrealistic salary, missing company info, etc.)

Run this file directly to test predictions from the command line:
    python predict.py
"""

import os
import joblib
import numpy as np

from utils.preprocessing import clean_text
from utils.helper import find_suspicious_words, generate_reasons, format_confidence

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

# ---------------------------------------------------------
# Load the trained model + vectorizer ONE time when this module
# is imported. Loading them fresh on every request would be slow.
# ---------------------------------------------------------
_model = None
_vectorizer = None


def _load_artifacts():
    """
    Lazily load the trained model and vectorizer from disk.
    Raises a helpful error if train_model.py hasn't been run yet.
    """
    global _model, _vectorizer

    if _model is not None and _vectorizer is not None:
        return _model, _vectorizer

    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "model.pkl or vectorizer.pkl not found. "
            "Please run 'python train_model.py' first to train and save the model."
        )

    _model = joblib.load(MODEL_PATH)
    _vectorizer = joblib.load(VECTORIZER_PATH)

    return _model, _vectorizer


def get_top_contributing_words(text_clean: str, vectorizer, model, top_n: int = 8) -> list:
    """
    Find which words in this specific job posting contributed the most
    toward a FAKE prediction, using the model's learned coefficients.

    How it works:
    - Each word in the TF-IDF vocabulary has a learned weight (coefficient).
    - A positive weight means the word pushes the prediction toward FAKE.
    - We look only at the words that are actually present in this text,
      multiply their TF-IDF value by their model weight, and pick the
      words with the highest positive contribution.

    Returns:
        list[str]: top suspicious words for this specific posting
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefficients = model.coef_[0]  # one weight per TF-IDF feature

    # Transform this single text into its TF-IDF vector
    text_vector = vectorizer.transform([text_clean])
    text_vector = text_vector.toarray()[0]

    # Contribution = tfidf_value * model_weight, only for words present in the text
    contributions = text_vector * coefficients

    # Get indices of words with the highest positive contribution (toward FAKE)
    top_indices = np.argsort(contributions)[::-1][:top_n]

    top_words = [
        feature_names[i] for i in top_indices
        if contributions[i] > 0
    ]

    return top_words


def predict_job(text: str, company_profile: str = "", description: str = "") -> dict:
    """
    Main prediction function used by the web app.

    Parameters:
        text (str): the full job posting text (or merged text fields)
        company_profile (str): optional, used for the "missing company info" rule
        description (str): optional, used for the "short description" rule

    Returns:
        dict with keys:
            prediction        -> "REAL" or "FAKE"
            confidence         -> float, 0-100 (%)
            suspicious_words   -> list[str] (model-based, explainable AI)
            reasons            -> list[str] (rule-based reasons)
    """
    model, vectorizer = _load_artifacts()

    # Step 1: Clean the input text the same way training data was cleaned
    text_clean = clean_text(text)

    # Step 2: Convert to TF-IDF vector
    text_vector = vectorizer.transform([text_clean])

    # Step 3: Predict class (0 = REAL, 1 = FAKE) and probability
    predicted_class = model.predict(text_vector)[0]
    probabilities = model.predict_proba(text_vector)[0]  # [P(REAL), P(FAKE)]

    fake_probability = probabilities[1]
    confidence = format_confidence(fake_probability if predicted_class == 1 else probabilities[0])

    label = "FAKE" if predicted_class == 1 else "REAL"

    # Step 4: Explainable AI - model-based suspicious words
    model_suspicious_words = get_top_contributing_words(text_clean, vectorizer, model)

    # Step 4b: Explainable AI - simple keyword-based suspicious words (for highlighting in UI)
    keyword_suspicious_words = find_suspicious_words(text)

    # Combine both lists without duplicates, keep it readable
    all_suspicious_words = list(dict.fromkeys(model_suspicious_words + keyword_suspicious_words))

    # Step 5: Rule-based reasons
    reasons = generate_reasons(text, company_profile=company_profile, description=description or text)

    return {
        "prediction": label,
        "confidence": confidence,
        "fake_probability": round(float(fake_probability) * 100, 2),
        "suspicious_words": all_suspicious_words[:10],
        "reasons": reasons,
    }


# ---------------------------------------------------------
# Simple command-line test when running this file directly
# ---------------------------------------------------------
if __name__ == "__main__":
    sample_fake = (
        "URGENT HIRING!!! Earn $5000 per week working from home. "
        "No experience needed. Immediate start. Send your bank details "
        "and a processing fee via Western Union to get started today!"
    )

    sample_real = (
        "We are looking for a Software Engineer with 3+ years of experience "
        "in Python and Flask to join our backend team. Responsibilities include "
        "designing REST APIs, writing unit tests, and collaborating with the "
        "product team. Bachelor's degree in Computer Science preferred. "
        "Competitive salary and health benefits included."
    )

    for label, sample in [("FAKE sample", sample_fake), ("REAL sample", sample_real)]:
        print(f"\n--- Testing {label} ---")
        result = predict_job(sample)
        print(result)
