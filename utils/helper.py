"""
helper.py
---------
Small helper/utility functions used across the project:

- A list of "suspicious" words commonly found in scammy job postings
- Rule-based reason generators (explainable AI, non-ML heuristics)
- Formatting helpers for the API response

Keeping these separate from train_model.py / predict.py / app.py
keeps each file focused on a single responsibility.
"""

# ---------------------------------------------------------
# Words that commonly appear in fake / scammy job postings.
# This list is used for the "highlight suspicious words" feature.
# It is NOT what the ML model uses internally (the model learns its
# own weights from TF-IDF), but it's a simple, explainable way to
# show the user *why* a posting looks suspicious.
# ---------------------------------------------------------
SUSPICIOUS_WORDS = [
    "urgent", "earn", "quick", "easy money", "investment", "wire transfer",
    "no experience", "work from home", "click here", "guaranteed",
    "cash", "immediate start", "bitcoin", "processing fee", "registration fee",
    "money back", "unlimited income", "be your own boss", "act now",
    "limited slots", "congratulations", "winner", "lottery", "free laptop",
    "payment upfront", "western union", "moneygram", "hiring immediately",
    "no interview", "whatsapp", "telegram"
]


def find_suspicious_words(text: str) -> list:
    """
    Scan the (already lowercased) text for suspicious words/phrases.

    Parameters:
        text (str): raw or cleaned job posting text

    Returns:
        list[str]: unique suspicious words/phrases found in the text
    """
    text_lower = text.lower()
    found = []

    for word in SUSPICIOUS_WORDS:
        if word in text_lower and word not in found:
            found.append(word)

    return found


def has_unrealistic_salary(text: str) -> bool:
    """
    Very simple heuristic: flags postings that mention huge, unrealistic
    salary figures (e.g. "$10000 per week", "earn 500000 monthly").
    This is intentionally simple/rule-based, not ML-based.
    """
    import re

    text_lower = text.lower()

    # Look for patterns like "$10000", "10,000 per week", "500000/month"
    money_matches = re.findall(r"\$?\s?[\d,]{4,}\s?(per\s?(day|week|month)|/\s?(day|week|month))?", text_lower)

    for match in money_matches:
        digits = re.sub(r"[^\d]", "", match[0]) if isinstance(match, tuple) else re.sub(r"[^\d]", "", match)
        if digits and int(digits) >= 5000 and ("week" in text_lower or "day" in text_lower):
            return True

    return False


def is_company_info_missing(company_profile: str) -> bool:
    """Returns True if the company_profile field is empty or very short."""
    if not company_profile or not isinstance(company_profile, str):
        return True
    return len(company_profile.strip()) < 20


def is_description_too_short(description: str, min_words: int = 20) -> bool:
    """Returns True if the job description has very few words."""
    if not description or not isinstance(description, str):
        return True
    word_count = len(description.strip().split())
    return word_count < min_words


def has_too_many_promo_words(text: str, threshold: int = 3) -> bool:
    """Returns True if the text contains many promotional/suspicious words."""
    return len(find_suspicious_words(text)) >= threshold


def generate_reasons(full_text: str, company_profile: str = "", description: str = "") -> list:
    """
    Rule-based "Explainable AI" reasons.

    These are simple, human-readable heuristics that help explain
    WHY a posting might be flagged as fake, in addition to the
    ML model's own prediction. They are easy to explain in an
    interview because they don't rely on any black-box logic.

    Returns:
        list[str]: reasons found (empty list if none triggered)
    """
    reasons = []

    if has_unrealistic_salary(full_text):
        reasons.append("Contains unrealistic salary claims")

    if is_company_info_missing(company_profile):
        reasons.append("Missing or very limited company information")

    if has_too_many_promo_words(full_text):
        reasons.append("Contains too many promotional / scammy words")

    if is_description_too_short(description or full_text):
        reasons.append("Very short job description")

    return reasons


def format_confidence(probability: float) -> float:
    """Convert a 0-1 probability into a rounded percentage (0-100)."""
    # Cast to a native Python float first -- scikit-learn often returns
    # numpy.float64, which Flask's default JSON encoder cannot serialize.
    return round(float(probability) * 100, 2)
