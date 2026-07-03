# Fake Job Posting Detector

A web application that uses Machine Learning (NLP + Logistic Regression)
to predict whether a job posting is **REAL** or **FAKE**, and explains
*why* using both model-based and rule-based explainability.

---

## Project Overview

Online job scams trick job seekers by posting fake listings that ask for
personal information, upfront fees, or bank details. This project trains
a text-classification model on the **Kaggle Fake Job Postings dataset**
to automatically flag suspicious postings, and presents the result
through a simple, responsive web app built with Flask + Bootstrap 5.

**Key features:**
- TF-IDF + Logistic Regression text classifier
- Explainable AI: shows which words pushed the prediction toward FAKE
- Rule-based reasons (unrealistic salary, missing company info, short
  description, promotional/scammy language)
- Modern, responsive UI with dark mode, loading animation, confidence
  ring, probability meter, and sample job buttons

---

## Tech Stack

| Layer         | Technology                              |
|---------------|------------------------------------------|
| Backend       | Python, Flask                            |
| Machine Learning | scikit-learn, pandas, numpy, joblib   |
| NLP           | TF-IDF Vectorizer, Logistic Regression   |
| Frontend      | HTML, CSS, JavaScript, Bootstrap 5       |

---

## Project Structure

```
FakeJobDetector/
│
├── app.py                  # Flask web server
├── train_model.py          # Trains the ML model on the dataset
├── predict.py               # Loads model + makes predictions
├── requirements.txt
├── README.md
├── INTERVIEW_GUIDE.md
├── REPORT.md
├── model.pkl                # Saved trained model (generated after training)
├── vectorizer.pkl           # Saved TF-IDF vectorizer (generated after training)
│
├── dataset/
│   └── fake_job_postings.csv
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── script.js
│
├── utils/
│   ├── preprocessing.py     # Text cleaning functions
│   └── helper.py             # Explainability + rule-based helpers
│
└── screenshots/
```

---

## Dataset

This project uses the **[Fake Job Postings dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)**
from Kaggle.

- **Target column:** `fraudulent` (0 = real, 1 = fake)
- **Text columns used:** `title`, `company_profile`, `description`,
  `requirements`, `benefits`

Download the CSV from Kaggle and place it at:

```
dataset/fake_job_postings.csv
```

---

## Installation

1. Clone or download this project folder.

2. (Recommended) create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Make sure `dataset/fake_job_postings.csv` exists (see **Dataset** above).

---

## How to Train the Model

Run the training script from the project root:

```bash
python train_model.py
```

This will:
1. Load and clean the dataset
2. Merge text columns and preprocess the text
3. Convert text into TF-IDF vectors
4. Train a Logistic Regression classifier
5. Print Accuracy, Precision, Recall, F1-score, and Confusion Matrix
6. Save `model.pkl` and `vectorizer.pkl` to the project root

You only need to do this once (or whenever you want to retrain with new data).

---

## How to Run the Web App

After training the model, start the Flask server:

```bash
python app.py
```

Then open your browser at:

```
http://127.0.0.1:5000
```

Paste a job description into the textarea (or use the "Sample real job" /
"Sample fake job" buttons) and click **Analyze posting** to see the result.

---

## Screenshots

> Add your screenshots to the `screenshots/` folder and reference them here.

| Home Page | Real Job Result | Fake Job Result |
|-----------|------------------|-------------------|
| `screenshots/home.png` | `screenshots/real_result.png` | `screenshots/fake_result.png` |

---

## How Explainability Works

1. **Model-based:** Logistic Regression assigns a weight to every word in
   the TF-IDF vocabulary. For a given posting, we multiply each word's
   TF-IDF value by its learned weight to find which words contributed
   most toward the FAKE prediction.
2. **Rule-based:** Simple heuristics check for unrealistic salary
   figures, missing/short company information, very short descriptions,
   and a high count of known scammy phrases (e.g. "urgent", "wire
   transfer", "no experience needed").

Both explanations are shown together in the UI so the user understands
*why* a posting was flagged, not just the raw prediction.

---

## Future Improvements

- Add more advanced models (Random Forest, XGBoost, or a fine-tuned
  transformer like BERT) and compare performance
- Add user accounts to save scan history
- Support scanning postings directly from a URL
- Add multi-language support for non-English job postings
- Deploy the app to a cloud platform (Render, Railway, Heroku, etc.)
- Add a browser extension that scans job postings on LinkedIn/Indeed directly

---

## License

This project was built for educational purposes as part of a college
Machine Learning course assignment.
