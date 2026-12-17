# RENALAI – Chronic Kidney Disease Prediction System

**Tagline:** *Intelligent Kidney Health Prediction*

RENALAI is a full-stack academic biomedical machine learning web application built with **Python 3.11**, **Flask**, **Scikit-learn**, **Bootstrap 5**, and **Chart.js**. It processes the official UCI Chronic Kidney Disease ARFF dataset, performs training-only cross-validated feature selection, trains a class-balanced Random Forest Classifier inside a leak-free Scikit-learn pipeline, and serves real predictions and analytics through a medical-grade web interface and REST API.

---

## Disclaimer & Clinical Limitations

> **Academic Project Notice:** This application is an academic AI/ML project. Its prediction is not a medical diagnosis. Consult a qualified healthcare professional for medical evaluation.

- **Dataset Size & Over-Claiming Caution:** The UCI Chronic Kidney Disease dataset contains **400 records** (250 `ckd`, 150 `notckd`) from a single historical clinical cohort. Near-perfect accuracy or high F1/AUC scores on this small, well-separated benchmark dataset **must not be over-claimed** as validated performance in broader, real-world clinical populations.
- **No eGFR or uACR:** The UCI dataset does not contain estimated Glomerular Filtration Rate (eGFR) or quantitative urine albumin-to-creatinine ratio (uACR). RENALAI never fabricates these metrics. The column `al` is presented strictly as **Albumin Category (0–5)**.
- **Binary Output Only:** Because the dataset lacks validated CKD stage labels, RENALAI predicts binary outcomes only (**CKD** or **Non-CKD**).
- **Probability Interpretation:** Model confidence / probability estimates reflect Random Forest tree-vote proportions and are **not clinically calibrated or validated risk scores**.

---

## Project Structure

```text
RENALAI/
├── app.py                  # Flask web app & REST API
├── wsgi.py                 # Production WSGI entry point
├── config.py               # Environment & relative path configuration
├── Procfile                # Process file (gunicorn wsgi:app)
├── render.yaml             # Render deployment blueprint
├── requirements.txt        # Python package dependencies
├── .python-version         # Python 3.11 runtime pin
├── .gitignore
├── README.md
├── data/
│   ├── raw/                # Place chronic_kidney_disease.arff here (never modified)
│   └── processed/          # Cleaned CSV and missing-value report
├── models/
│   ├── renalai_model.pkl       # Trained Scikit-learn Pipeline (preprocessor + RF)
│   ├── selected_features.json  # Selected features, rationale & dynamic form schema
│   ├── metrics.json            # Real held-out test & CV evaluation metrics
│   └── dataset_summary.json    # Real dataset & missing-value summary for dashboard/API
├── outputs/
│   ├── feature_importance.csv
│   ├── classification_report.txt
│   └── confusion_matrix.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # SciPy ARFF parser + tolerant manual fallback & cleaning
│   ├── preprocessing.py        # Median / mode + OneHotEncoder ColumnTransformer
│   ├── feature_selection.py    # Training-only 5-fold Stratified CV feature selection
│   ├── train_model.py          # Stratified split, CV, Random Forest training & saving
│   ├── evaluation.py           # Test metrics, confusion matrix PNG & reports
│   └── predictor.py            # Safe artifact loading, strict input validation & inference
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/renalai-logo.svg
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── predict.html
│   ├── performance.html
│   ├── about.html
│   └── error.html
└── tests/
    ├── __init__.py
    ├── test_data.py
    ├── test_model.py
    └── test_app.py
```

---

## Windows Setup & Execution Guide

### 1. Install Python 3.11
Ensure Python 3.11 is installed (e.g., from [python.org](https://www.python.org/downloads/) or via `uv python install 3.11`).

### 2. Create & Activate a Virtual Environment (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If using `uv`: `uv venv .venv --python 3.11` and `.\.venv\Scripts\Activate.ps1`.)*

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Place the Official UCI Dataset
Download the **UCI Chronic Kidney Disease** dataset (`https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease`) and place the raw ARFF file at:
```text
data/raw/chronic_kidney_disease.arff
```
The original ARFF file is preserved untouched.

### 5. Train & Evaluate the Machine Learning Model
```powershell
python -m src.train_model
```
This step:
1. Parses `data/raw/chronic_kidney_disease.arff` (using `scipy.io.arff` first, falling back to a tolerant manual parser for UCI ARFF whitespace/comma quirks without fabricating values).
2. Saves `data/processed/chronic_kidney_disease_cleaned.csv` and `data/processed/missing_values_report.csv`.
3. Performs an 80/20 stratified train-test split (`random_state=42`).
4. Runs 5-fold Stratified Cross-Validation Random Forest feature selection **strictly on the training split**.
5. Fits a `Pipeline` (`ColumnTransformer` + `RandomForestClassifier(n_estimators=200, class_weight="balanced")`) on the training split and evaluates on the held-out test split.
6. Saves `models/renalai_model.pkl`, `models/selected_features.json`, `models/metrics.json`, `models/dataset_summary.json`, and `outputs/*`.

### 6. Run the Automated Tests
```powershell
python -m unittest discover -s tests -v
```

### 7. Start the Flask Web Application
```powershell
python app.py
```
Then open your browser to:
- **Home:** `http://127.0.0.1:5000/`
- **Dashboard:** `http://127.0.0.1:5000/dashboard`
- **CKD Prediction:** `http://127.0.0.1:5000/predict`
- **Model Performance:** `http://127.0.0.1:5000/performance`
- **About Project:** `http://127.0.0.1:5000/about`

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/dataset-summary` | Returns real dataset statistics and missing-value report JSON |
| `GET` | `/api/model-metrics` | Returns real test evaluation metrics, confusion matrix, CV results, and feature importances |
| `POST` | `/api/predict` | Validates clinical JSON input and returns real Random Forest prediction + disclaimers |

Example `POST /api/predict` JSON payload (for the 6 CV-selected features):
```json
{
  "bu": 36,
  "sc": 1.2,
  "hemo": 15.4,
  "htn": "no",
  "dm": "no",
  "al": 0
}
```

---

## Deployment Instructions (Render / PaaS)

**Chosen Deployment Approach:** The trained model and precomputed summary JSON files (`models/renalai_model.pkl`, `models/selected_features.json`, `models/metrics.json`, `models/dataset_summary.json`, plus `outputs/confusion_matrix.png`) are committed to the repository so the deployed application starts immediately under Gunicorn without requiring the raw ARFF dataset or retraining during server startup.

### Included Production Files
- `wsgi.py` — Production WSGI entry point (`app = create_app()`).
- `Procfile` — `web: gunicorn wsgi:app`
- `render.yaml` — Ready-to-use Render Free Web Service configuration (`PYTHON_VERSION=3.11.11`, `FLASK_DEBUG=false`, auto-generated `SECRET_KEY`).
- `.python-version` — Pins Python `3.11`.

### Deploy on Render
1. Push the repository (including `models/` and `outputs/`) to GitHub/GitLab.
2. Create a new **Blueprint** or **Web Service** on Render pointing to the repository.
3. Render automatically reads `render.yaml` (or set Build Command `pip install -r requirements.txt` and Start Command `gunicorn wsgi:app --bind 0.0.0.0:$PORT`).
4. Set environment variable `FLASK_DEBUG=false` and a strong `SECRET_KEY`.

---

## Troubleshooting

- **`Model artifacts are not available` warning or HTTP 503:** Run `python -m src.train_model` first to generate `models/` and `outputs/` artifacts.
- **`Dataset file not found` during training:** Verify `data/raw/chronic_kidney_disease.arff` exists in the project root.
- **Port already in use:** Set `PORT=5050` in your environment before running `python app.py`:
  ```powershell
  $env:PORT = "5050"; python app.py
  ```
- **Gunicorn on Windows:** Gunicorn is included in `requirements.txt` for Linux PaaS deployment (`Procfile`/`render.yaml`). On Windows local development, run `python app.py`.
#   c k d  
 #   c k d  
 #   c k d n e w  
 #   c k d  
 