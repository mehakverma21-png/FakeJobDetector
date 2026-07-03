/* ===================================================================
   script.js
   ---------
   Handles all frontend interactivity for the Fake Job Posting Detector:
   - Sending job text to the /predict API and rendering the result
   - Dark mode toggle
   - Character counter
   - Reset button
   - Sample fake/real job buttons
   =================================================================== */

document.addEventListener("DOMContentLoaded", () => {

  // -----------------------------------------------------------------
  // Element references
  // -----------------------------------------------------------------
  const jobTextArea = document.getElementById("jobText");
  const charCounter = document.getElementById("charCounter");
  const predictBtn = document.getElementById("predictBtn");
  const resetBtn = document.getElementById("resetBtn");

  const sampleRealBtn = document.getElementById("sampleRealBtn");
  const sampleFakeBtn = document.getElementById("sampleFakeBtn");

  const loadingState = document.getElementById("loadingState");
  const resultSection = document.getElementById("resultSection");
  const resultCard = document.getElementById("resultCard");
  const errorState = document.getElementById("errorState");
  const errorMessage = document.getElementById("errorMessage");

  const resultStamp = document.getElementById("resultStamp");
  const resultSubtext = document.getElementById("resultSubtext");
  const confidenceValue = document.getElementById("confidenceValue");
  const ringProgress = document.getElementById("ringProgress");
  const probabilityFill = document.getElementById("probabilityFill");
  const reasonsList = document.getElementById("reasonsList");
  const suspiciousWordsBox = document.getElementById("suspiciousWords");
  const highlightedPreview = document.getElementById("highlightedPreview");

  const themeToggle = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");

  const RING_CIRCUMFERENCE = 264; // 2 * PI * r(42), matches the SVG circle in index.html

  // -----------------------------------------------------------------
  // Character counter
  // -----------------------------------------------------------------
  jobTextArea.addEventListener("input", () => {
    const count = jobTextArea.value.length;
    charCounter.textContent = `${count} character${count === 1 ? "" : "s"}`;
  });

  // -----------------------------------------------------------------
  // Reset button
  // -----------------------------------------------------------------
  resetBtn.addEventListener("click", () => {
    jobTextArea.value = "";
    charCounter.textContent = "0 characters";
    hideResult();
    hideError();
    jobTextArea.focus();
  });

  // -----------------------------------------------------------------
  // Sample job buttons — fetch sample text from Flask backend
  // -----------------------------------------------------------------
  sampleRealBtn.addEventListener("click", () => loadSample("real"));
  sampleFakeBtn.addEventListener("click", () => loadSample("fake"));

  async function loadSample(type) {
    try {
      const response = await fetch(`/sample/${type}`);
      const data = await response.json();

      if (response.ok) {
        jobTextArea.value = data.text;
        jobTextArea.dispatchEvent(new Event("input")); // update char counter
        hideResult();
        hideError();
      } else {
        showError(data.error || "Could not load sample.");
      }
    } catch (err) {
      showError("Could not reach the server for the sample text.");
    }
  }

  // -----------------------------------------------------------------
  // Predict button — main flow
  // -----------------------------------------------------------------
  predictBtn.addEventListener("click", async () => {
    const text = jobTextArea.value.trim();

    if (!text) {
      showError("Please paste a job description before analyzing.");
      return;
    }

    hideError();
    hideResult();
    showLoading();
    predictBtn.disabled = true;

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Prediction failed.");
      }

      renderResult(data, text);
    } catch (err) {
      showError(err.message || "Something went wrong while analyzing the text.");
    } finally {
      hideLoading();
      predictBtn.disabled = false;
    }
  });

  // -----------------------------------------------------------------
  // Render the prediction result onto the page
  // -----------------------------------------------------------------
  function renderResult(data, originalText) {
    const isFake = data.prediction === "FAKE";

    // Card style (green vs red theme)
    resultCard.classList.remove("is-real", "is-fake");
    resultCard.classList.add(isFake ? "is-fake" : "is-real");

    // Stamp text
    resultStamp.textContent = isFake ? "FAKE JOB" : "REAL JOB";
    resultSubtext.textContent = isFake
      ? "This posting shows signs of being fraudulent."
      : "This posting looks trustworthy.";

    // Confidence ring
    const confidence = data.confidence ?? 0;
    confidenceValue.textContent = `${confidence}%`;
    const offset = RING_CIRCUMFERENCE - (RING_CIRCUMFERENCE * confidence) / 100;
    // Reset then animate (forces the transition to play every time)
    ringProgress.style.strokeDashoffset = RING_CIRCUMFERENCE;
    requestAnimationFrame(() => {
      ringProgress.style.strokeDashoffset = offset;
    });

    // Probability meter (always shows probability of FAKE, 0-100)
    const fakeProbability = data.fake_probability ?? (isFake ? confidence : 100 - confidence);
    probabilityFill.style.width = "0%";
    requestAnimationFrame(() => {
      probabilityFill.style.width = `${fakeProbability}%`;
    });

    // Reasons list
    reasonsList.innerHTML = "";
    if (data.reasons && data.reasons.length > 0) {
      data.reasons.forEach((reason) => {
        const li = document.createElement("li");
        li.textContent = reason;
        reasonsList.appendChild(li);
      });
    } else {
      const li = document.createElement("li");
      li.className = "no-reasons";
      li.textContent = "No red flags detected by our rule-based checks.";
      reasonsList.appendChild(li);
    }

    // Suspicious words chips
    suspiciousWordsBox.innerHTML = "";
    if (data.suspicious_words && data.suspicious_words.length > 0) {
      data.suspicious_words.forEach((word) => {
        const chip = document.createElement("span");
        chip.className = "suspicious-word-chip";
        chip.textContent = word;
        suspiciousWordsBox.appendChild(chip);
      });
    } else {
      const span = document.createElement("span");
      span.className = "no-words-chip";
      span.textContent = "No suspicious words flagged.";
      suspiciousWordsBox.appendChild(span);
    }

    // Highlighted text preview
    highlightedPreview.innerHTML = highlightText(originalText, data.suspicious_words || []);

    resultSection.classList.remove("d-none");
    resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // -----------------------------------------------------------------
  // Wrap suspicious words in <mark> tags for highlighting
  // -----------------------------------------------------------------
  function highlightText(text, words) {
    // Escape HTML first so we don't accidentally render user input as markup
    let safeText = text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

    // Sort longer phrases first so multi-word phrases are matched before single words
    const sortedWords = [...words].sort((a, b) => b.length - a.length);

    sortedWords.forEach((word) => {
      if (!word) return;
      const escapedWord = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const pattern = new RegExp(`(${escapedWord})`, "gi");
      safeText = safeText.replace(pattern, "<mark>$1</mark>");
    });

    return safeText;
  }

  // -----------------------------------------------------------------
  // Loading / result / error visibility helpers
  // -----------------------------------------------------------------
  function showLoading() { loadingState.classList.remove("d-none"); }
  function hideLoading() { loadingState.classList.add("d-none"); }
  function hideResult() { resultSection.classList.add("d-none"); }

  function showError(message) {
    errorMessage.textContent = message;
    errorState.classList.remove("d-none");
  }
  function hideError() { errorState.classList.add("d-none"); }

  // -----------------------------------------------------------------
  // Dark mode toggle (persists only for the session, no localStorage
  // is used here to keep the app simple/dependency-free)
  // -----------------------------------------------------------------
  themeToggle.addEventListener("click", () => {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") === "dark";

    html.setAttribute("data-theme", isDark ? "light" : "dark");
    themeIcon.className = isDark ? "bi bi-moon-stars" : "bi bi-sun";
  });

});
