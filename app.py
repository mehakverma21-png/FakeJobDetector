"""
app.py
------
Flask web application for the Fake Job Posting Detector.

Routes:
    GET  /            -> renders the home page (templates/index.html)
    POST /predict      -> receives job posting text, returns JSON prediction
    GET  /sample/<type> -> returns sample fake/real job text for the demo buttons

Run this file with:
    python app.py

Then open http://127.0.0.1:5000 in your browser.
"""

from flask import Flask, render_template, request, jsonify

from predict import predict_job

app = Flask(__name__)


# ---------------------------------------------------------
# Sample job postings used by the "Sample Fake Job" / "Sample Real Job"
# buttons in the UI, so users can try the app instantly without
# writing their own job description.
# ---------------------------------------------------------
SAMPLE_JOBS = {
    "fake": (
        "URGENT HIRING!!! Earn $5000 per week working from home. "
        "No experience needed. Immediate start, no interview required. "
        "Send your bank details and a small registration fee via "
        "Western Union to get started today. Limited slots available, "
        "act now! Congratulations, you have been selected!"
    ),
    "real": (
        "We are looking for a Software Engineer with 3+ years of experience "
        "in Python and Flask to join our backend engineering team. "
        "Responsibilities include designing REST APIs, writing unit tests, "
        "reviewing code, and collaborating closely with the product and "
        "design teams. Bachelor's degree in Computer Science or related "
        "field preferred. We offer a competitive salary, health insurance, "
        "and a hybrid work environment based in our downtown office."
    ),
}


@app.route("/")
def home():
    """Render the main page with the job posting input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Receives job posting text from the frontend (as JSON), runs the
    ML model + explainable AI logic, and returns the result as JSON.

    Expected request JSON:
        { "text": "<job posting text>" }

    Response JSON:
        {
            "prediction": "REAL" | "FAKE",
            "confidence": 87.5,
            "fake_probability": 87.5,
            "suspicious_words": ["urgent", "earn", ...],
            "reasons": ["Contains unrealistic salary claims", ...]
        }
    """
    data = request.get_json(silent=True) or {}
    job_text = data.get("text", "").strip()

    if not job_text:
        return jsonify({"error": "Please provide job posting text."}), 400

    try:
        result = predict_job(job_text)
        return jsonify(result), 200
    except FileNotFoundError as e:
        # Happens if train_model.py hasn't been run yet
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"Something went wrong: {str(e)}"}), 500


@app.route("/sample/<job_type>")
def sample(job_type):
    """
    Returns a sample job posting text (fake or real) for the
    'Sample Fake Job' / 'Sample Real Job' buttons in the UI.
    """
    job_type = job_type.lower()

    if job_type not in SAMPLE_JOBS:
        return jsonify({"error": "Invalid sample type. Use 'fake' or 'real'."}), 400

    return jsonify({"text": SAMPLE_JOBS[job_type]}), 200


if __name__ == "__main__":
    app.run(debug=True)
