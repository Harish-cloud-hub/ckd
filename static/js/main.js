/* RENALAI Frontend Interactivity, Chart.js Rendering & Prediction API Client */
"use strict";

document.addEventListener("DOMContentLoaded", () => {
  initDashboardCharts();
  initPerformanceCharts();
  initPredictionForm();
});

function formatPercent(decimalValue) {
  return Number((Number(decimalValue) * 100).toFixed(2));
}

async function fetchJson(url) {
  const response = await fetch(url, {
    headers: { Accept: "application/json" },
  });
  const payload = await response.json();
  if (!response.ok || payload.status !== "success") {
    throw new Error(payload.message || "Failed to load data from server.");
  }
  return payload.data;
}

/* -------------------------------------------------------------------------- */
/* Dashboard Charts                                                           */
/* -------------------------------------------------------------------------- */
async function initDashboardCharts() {
  const distCanvas = document.getElementById("classDistributionChart");
  const impCanvas = document.getElementById("featureImportanceChart");
  const metricsCanvas = document.getElementById("evaluationSummaryChart");

  if (!distCanvas && !impCanvas && !metricsCanvas) {
    return;
  }

  try {
    const [datasetSummary, modelMetrics] = await Promise.all([
      fetchJson("/api/dataset-summary"),
      fetchJson("/api/model-metrics"),
    ]);

    if (distCanvas && typeof Chart !== "undefined") {
      new Chart(distCanvas, {
        type: "doughnut",
        data: {
          labels: ["CKD", "Non-CKD"],
          datasets: [
            {
              data: [datasetSummary.ckd_records, datasetSummary.notckd_records],
              backgroundColor: ["#0B2545", "#0D9488"],
              borderColor: "#FFFFFF",
              borderWidth: 3,
              hoverOffset: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "62%",
          plugins: {
            legend: {
              position: "bottom",
              labels: { usePointStyle: true, padding: 18 },
            },
            tooltip: {
              callbacks: {
                label: (ctx) => {
                  const total = datasetSummary.total_records || 1;
                  const val = ctx.parsed;
                  const pct = ((val / total) * 100).toFixed(1);
                  return ` ${ctx.label}: ${val} records (${pct}%)`;
                },
              },
            },
          },
        },
      });
    }

    if (impCanvas && typeof Chart !== "undefined") {
      const importances = modelMetrics.feature_importances || [];
      new Chart(impCanvas, {
        type: "bar",
        data: {
          labels: importances.map((item) => item.label),
          datasets: [
            {
              label: "Random Forest Importance",
              data: importances.map((item) => Number((item.importance * 100).toFixed(2))),
              backgroundColor: "#0D9488",
              borderRadius: 6,
              barThickness: 22,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => ` Importance: ${ctx.parsed.x.toFixed(2)}%`,
              },
            },
          },
          scales: {
            x: {
              beginAtZero: true,
              title: { display: true, text: "Relative Importance (%)" },
              grid: { color: "#E2E8F0" },
            },
            y: {
              grid: { display: false },
            },
          },
        },
      });
    }

    if (metricsCanvas && typeof Chart !== "undefined") {
      const tm = modelMetrics.test_metrics || {};
      new Chart(metricsCanvas, {
        type: "bar",
        data: {
          labels: ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
          datasets: [
            {
              label: "Held-Out Test Score (%)",
              data: [
                formatPercent(tm.accuracy),
                formatPercent(tm.precision),
                formatPercent(tm.recall),
                formatPercent(tm.f1_score),
                formatPercent(tm.roc_auc),
              ],
              backgroundColor: ["#0B2545", "#13315C", "#0D9488", "#14B8A6", "#1D4477"],
              borderRadius: 8,
              maxBarThickness: 48,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => ` ${ctx.label}: ${ctx.parsed.y.toFixed(2)}%`,
              },
            },
          },
          scales: {
            y: {
              min: 80,
              max: 100,
              title: { display: true, text: "Score (%)" },
              grid: { color: "#E2E8F0" },
            },
            x: {
              grid: { display: false },
            },
          },
        },
      });
    }
  } catch (err) {
    console.error("Dashboard chart initialization failed:", err);
  }
}

/* -------------------------------------------------------------------------- */
/* Performance Page Charts                                                    */
/* -------------------------------------------------------------------------- */
async function initPerformanceCharts() {
  const subsetCanvas = document.getElementById("cvSubsetChart");
  if (!subsetCanvas || typeof Chart === "undefined") {
    return;
  }

  try {
    const modelMetrics = await fetchJson("/api/model-metrics");
    const evals = modelMetrics.cv_subset_evaluations || [];
    if (!evals.length) {
      return;
    }

    new Chart(subsetCanvas, {
      type: "line",
      data: {
        labels: evals.map((e) => `Top ${e.k} Features`),
        datasets: [
          {
            label: "CV F1-Score (%)",
            data: evals.map((e) => formatPercent(e.cv_f1_mean)),
            borderColor: "#0D9488",
            backgroundColor: "rgba(13, 148, 136, 0.14)",
            tension: 0.25,
            fill: true,
            pointRadius: 5,
          },
          {
            label: "CV Accuracy (%)",
            data: evals.map((e) => formatPercent(e.cv_accuracy_mean)),
            borderColor: "#0B2545",
            backgroundColor: "transparent",
            borderDash: [5, 4],
            tension: 0.25,
            pointRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom" },
        },
        scales: {
          y: {
            min: 94,
            max: 100.5,
            title: { display: true, text: "5-Fold Training CV (%)" },
            grid: { color: "#E2E8F0" },
          },
          x: {
            grid: { display: false },
          },
        },
      },
    });
  } catch (err) {
    console.error("Performance chart initialization failed:", err);
  }
}

/* -------------------------------------------------------------------------- */
/* Prediction Form & Validation                                               */
/* -------------------------------------------------------------------------- */
function initPredictionForm() {
  const form = document.getElementById("ckdPredictionForm");
  if (!form) {
    return;
  }

  const submitBtn = document.getElementById("predictSubmitBtn");
  const resetBtn = document.getElementById("predictResetBtn");
  const globalAlert = document.getElementById("formErrorAlert");
  const resultPlaceholder = document.getElementById("resultPlaceholder");
  const resultContainer = document.getElementById("predictionResultContainer");

  const clearValidationUI = () => {
    if (globalAlert) {
      globalAlert.classList.add("d-none");
      globalAlert.textContent = "";
    }
    form.querySelectorAll(".form-control, .form-select").forEach((el) => {
      el.classList.remove("is-invalid");
    });
    form.querySelectorAll("[data-error-for]").forEach((el) => {
      el.textContent = "";
    });
  };

  const showFieldErrors = (errors, summaryMessage) => {
    if (globalAlert) {
      globalAlert.textContent = summaryMessage || "Please review the highlighted fields.";
      globalAlert.classList.remove("d-none");
    }
    Object.entries(errors || {}).forEach(([field, msg]) => {
      const input = form.querySelector(`[name="${field}"]`);
      const feedback = form.querySelector(`[data-error-for="${field}"]`);
      if (input) {
        input.classList.add("is-invalid");
      }
      if (feedback) {
        feedback.textContent = msg;
      }
    });
  };

  const validateClientSide = () => {
    const errors = {};
    const payload = {};
    const inputs = form.querySelectorAll("[data-feature-input]");

    inputs.forEach((input) => {
      const name = input.name;
      const label = input.dataset.label || name;
      const unit = input.dataset.unit || "";
      const raw = (input.value || "").trim();

      if (!raw) {
        errors[name] = `${label} is required.`;
        return;
      }

      if (input.tagName === "SELECT") {
        if (name === "al") {
          const intVal = Number(raw);
          if (!Number.isInteger(intVal) || intVal < 0 || intVal > 5) {
            errors[name] = `${label} must be an integer between 0 and 5.`;
            return;
          }
          payload[name] = intVal;
        } else {
          const lower = raw.toLowerCase();
          if (lower !== "yes" && lower !== "no") {
            errors[name] = `${label} must be 'yes' or 'no'.`;
            return;
          }
          payload[name] = lower;
        }
        return;
      }

      const num = Number(raw);
      if (!Number.isFinite(num)) {
        errors[name] = `${label} must be a valid numeric value.`;
        return;
      }
      const minAttr = input.getAttribute("min");
      const maxAttr = input.getAttribute("max");
      if (minAttr !== null && num < Number(minAttr)) {
        errors[name] = `${label} must be at least ${minAttr} ${unit}.`.trim();
        return;
      }
      if (maxAttr !== null && num > Number(maxAttr)) {
        errors[name] = `${label} must not exceed ${maxAttr} ${unit}.`.trim();
        return;
      }
      payload[name] = num;
    });

    return { errors, payload };
  };

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      form.reset();
      clearValidationUI();
      if (resultContainer) {
        resultContainer.classList.add("d-none");
      }
      if (resultPlaceholder) {
        resultPlaceholder.classList.remove("d-none");
      }
    });
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearValidationUI();

    const { errors, payload } = validateClientSide();
    if (Object.keys(errors).length > 0) {
      showFieldErrors(errors, "Please correct the invalid or missing clinical inputs.");
      return;
    }

    const originalBtnHtml = submitBtn ? submitBtn.innerHTML : "";
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.innerHTML =
        '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Predicting...';
    }

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(payload),
      });

      const body = await response.json();
      if (!response.ok || body.status !== "success") {
        if (body.errors) {
          showFieldErrors(body.errors, body.message);
        } else if (globalAlert) {
          globalAlert.textContent = body.message || "Prediction request failed.";
          globalAlert.classList.remove("d-none");
        }
        return;
      }

      renderPredictionResult(body.data, resultPlaceholder, resultContainer);
    } catch (err) {
      if (globalAlert) {
        globalAlert.textContent = "Unable to connect to the prediction API. Please try again.";
        globalAlert.classList.remove("d-none");
      }
      console.error("Prediction request error:", err);
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.innerHTML = originalBtnHtml;
      }
    }
  });
}

function renderPredictionResult(data, placeholderEl, containerEl) {
  if (!containerEl) {
    return;
  }

  if (placeholderEl) {
    placeholderEl.classList.add("d-none");
  }
  containerEl.classList.remove("d-none");

  const isCkd = data.prediction === "CKD";
  const banner = document.getElementById("resultStatusBanner");
  const badge = document.getElementById("resultPredictionBadge");
  const confidenceEl = document.getElementById("resultConfidence");
  const ckdProbBar = document.getElementById("ckdProbBar");
  const nonCkdProbBar = document.getElementById("nonCkdProbBar");
  const ckdProbText = document.getElementById("ckdProbText");
  const nonCkdProbText = document.getElementById("nonCkdProbText");
  const summaryBody = document.getElementById("resultInputSummaryBody");
  const explanationList = document.getElementById("resultExplanationList");
  const probDisclaimer = document.getElementById("resultProbDisclaimer");
  const medDisclaimer = document.getElementById("resultMedDisclaimer");

  if (banner) {
    banner.classList.remove("result-banner-ckd", "result-banner-nonckd");
    banner.classList.add(isCkd ? "result-banner-ckd" : "result-banner-nonckd");
  }
  if (badge) {
    badge.textContent = data.prediction;
    badge.className = `badge fs-5 px-3 py-2 ${isCkd ? "bg-danger" : "bg-success"}`;
  }
  if (confidenceEl) {
    confidenceEl.textContent = `${Number(data.confidence_pct).toFixed(2)}%`;
  }

  const ckdProb = Number(data.probabilities?.ckd ?? 0).toFixed(2);
  const nonCkdProb = Number(data.probabilities?.non_ckd ?? 0).toFixed(2);

  if (ckdProbBar) {
    ckdProbBar.style.width = `${ckdProb}%`;
  }
  if (nonCkdProbBar) {
    nonCkdProbBar.style.width = `${nonCkdProb}%`;
  }
  if (ckdProbText) {
    ckdProbText.textContent = `${ckdProb}%`;
  }
  if (nonCkdProbText) {
    nonCkdProbText.textContent = `${nonCkdProb}%`;
  }

  if (summaryBody) {
    summaryBody.innerHTML = "";
    (data.input_summary || []).forEach((item) => {
      const tr = document.createElement("tr");
      const tdLabel = document.createElement("td");
      tdLabel.className = "fw-medium";
      tdLabel.textContent = item.label;

      const tdVal = document.createElement("td");
      tdVal.className = "text-end font-monospace";
      tdVal.textContent = item.unit ? `${item.value} (${item.unit})` : String(item.value);

      tr.appendChild(tdLabel);
      tr.appendChild(tdVal);
      summaryBody.appendChild(tr);
    });
  }

  if (explanationList) {
    explanationList.innerHTML = "";
    (data.explanation || []).forEach((point) => {
      const li = document.createElement("li");
      li.className = "mb-1";
      li.textContent = point;
      explanationList.appendChild(li);
    });
  }

  if (probDisclaimer && data.probability_disclaimer) {
    probDisclaimer.textContent = data.probability_disclaimer;
  }
  if (medDisclaimer && data.medical_disclaimer) {
    medDisclaimer.textContent = data.medical_disclaimer;
  }

  containerEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
