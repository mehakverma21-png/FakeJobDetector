"""
train_model.py
---------------
This script trains a Logistic Regression model to detect fake job
postings, using the real Kaggle "Fake Job Postings" dataset.

WORKFLOW:
1. Load the dataset (dataset/fake_job_postings.csv)
2. Handle missing values
3. Merge all relevant text columns into a single "text" feature
4. Clean/preprocess the text
5. Convert text into TF-IDF vectors
6. Split into train/test sets
7. Train a Logistic Regression classifier
8. Evaluate the model (Accuracy, Precision, Recall, F1, Confusion Matrix)
9. Save the trained model + vectorizer to disk (model.pkl, vectorizer.pkl)

Run this file with:
    python train_model.py
"""

import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from utils.preprocessing import clean_text, merge_text_columns


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
DATASET_PATH = "dataset/fake_job_postings.csv"
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
TARGET_COLUMN = "fraudulent"

TEST_SIZE = 0.2       # 20% of the data is held out for testing
RANDOM_STATE = 42      # Fixed seed so results are reproducible
MAX_TFIDF_FEATURES = 5000


def load_dataset(path: str) -> pd.DataFrame:
    """
    Load the Kaggle Fake Job Postings dataset from a CSV file.
    """
    print(f"[1/8] Loading dataset from '{path}' ...")
    df = pd.read_csv(path)
    print(f"      Loaded {len(df)} rows and {len(df.columns)} columns.")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values in the text columns with empty strings so
    that merging/cleaning doesn't break on NaN values. Also drops
    rows where the target column itself is missing.
    """
    print("[2/8] Handling missing values ...")

    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("")

    df = df.dropna(subset=[TARGET_COLUMN])

    print(f"      Remaining rows after dropping missing targets: {len(df)}")
    return df


def merge_and_clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge all text columns (title, company_profile, description,
    requirements, benefits) into a single 'text' column, then apply
    text cleaning (lowercase, remove punctuation/numbers/stopwords).
    """
    print("[3/8] Merging text columns into a single feature ...")
    df["text"] = df.apply(lambda row: merge_text_columns(row, TEXT_COLUMNS), axis=1)

    print("[4/8] Cleaning text (lowercase, punctuation, numbers, stopwords) ...")
    df["clean_text"] = df["text"].apply(clean_text)

    return df


def vectorize_text(train_texts, test_texts):
    """
    Convert cleaned text into TF-IDF feature vectors.

    TF-IDF (Term Frequency - Inverse Document Frequency) gives higher
    weight to words that are frequent in a specific document but rare
    across all documents -- these words tend to be more meaningful
    than very common words.
    """
    print("[5/8] Converting text into TF-IDF vectors ...")

    vectorizer = TfidfVectorizer(
        max_features=MAX_TFIDF_FEATURES,
        ngram_range=(1, 2),   # use single words and pairs of words
        sublinear_tf=True
    )

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    print(f"      TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    return X_train, X_test, vectorizer


def train_logistic_regression(X_train, y_train):
    """
    Train a Logistic Regression classifier.

    Logistic Regression is chosen because:
    - It works well for text classification with TF-IDF features
    - It's fast to train
    - It's easy to interpret (feature weights = word importance)
    - It's a strong, simple baseline model
    """
    print("[6/8] Training Logistic Regression model ...")

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",  # dataset is imbalanced (few fake postings)
        random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)

    print("      Model training complete.")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model on the held-out test set and print
    all the standard classification metrics.
    """
    print("[7/8] Evaluating model performance ...")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["REAL", "FAKE"], zero_division=0))
    print("=======================================\n")


def save_model(model, vectorizer):
    """
    Save the trained model and TF-IDF vectorizer to disk using joblib,
    so they can be loaded later by predict.py / app.py without
    retraining.
    """
    print(f"[8/8] Saving model to '{MODEL_PATH}' and vectorizer to '{VECTORIZER_PATH}' ...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("      Done!")


def main():
    """Run the full training pipeline end-to-end."""
    df = load_dataset(DATASET_PATH)
    df = handle_missing_values(df)
    df = merge_and_clean_text(df)

    X = df["clean_text"]
    y = df[TARGET_COLUMN].astype(int)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y   # keep the same REAL/FAKE ratio in train and test sets
    )

    X_train, X_test, vectorizer = vectorize_text(X_train_text, X_test_text)

    model = train_logistic_regression(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model, vectorizer)

    print("Training pipeline finished successfully! ")
    print("You can now run 'python app.py' to start the web application.")


if __name__ == "__main__":
    main()
