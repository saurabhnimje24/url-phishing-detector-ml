# Phishing URL Detection System — Implementation Plan

## Overview
A production-quality, resume-worthy Phishing URL Detection System built with Python, Flask, Scikit-learn, Bootstrap, Pandas, NumPy, and Joblib. The system extracts 30+ hand-crafted features from URLs, trains an ensemble ML model, and exposes a beautiful Flask web app for real-time prediction with full REST API support.

---

## Architecture

```
phishing-url-detector/
├── app.py                        # Flask application entry point
├── config.py                     # Configuration (dev/prod/test)
├── requirements.txt
├── README.md
├── .gitignore
│
├── ml/
│   ├── __init__.py
│   ├── feature_extractor.py      # 30+ URL feature extraction
│   ├── trainer.py                # Model training pipeline
│   ├── predictor.py              # Prediction + confidence scoring
│   └── model_artifacts/          # Saved model, scaler, encoder
│       ├── model.joblib
│       ├── scaler.joblib
│       └── feature_names.json
│
├── api/
│   ├── __init__.py
│   └── routes.py                 # REST API endpoints (/predict, /batch, /health)
│
├── templates/
│   ├── base.html
│   ├── index.html                # Landing page with single URL check
│   ├── result.html               # Detailed result + feature breakdown
│   ├── batch.html                # Batch URL check (CSV upload)
│   ├── history.html              # Prediction history
│   └── about.html                # About / model performance page
│
├── static/
│   ├── css/
│   │   └── style.css             # Custom dark-mode cyberpunk styles
│   ├── js/
│   │   └── main.js               # Animations, AJAX, chart rendering
│   └── img/
│       └── logo.svg
│
├── data/
│   ├── raw/                      # Original dataset
│   └── processed/                # Cleaned, feature-engineered dataset
│
└── utils/
    ├── __init__.py
    ├── logger.py                 # Structured logging
    └── validators.py             # URL validation helpers
```

---

## Proposed Changes

### Module 1 — Project Scaffolding
#### [NEW] requirements.txt
#### [NEW] config.py
#### [NEW] .gitignore
#### [NEW] README.md

---

### Module 2 — Feature Engineering (`ml/feature_extractor.py`)
Extracts 30+ features across 5 categories:

| Category | Features |
|---|---|
| Lexical | URL length, domain length, digit count, special char count, hyphen count, dots in domain, path depth, query params |
| Host-based | IP address in URL, suspicious TLD, domain age (whois), subdomain depth |
| Content-based | Has `@` symbol, has `//` redirect, uses `http` vs `https`, port in URL |
| Statistical | Entropy of URL, ratio of digits to letters, ratio of uppercase |
| Brand-based | Keyword match (paypal, login, secure, account, update, verify) |

---

### Module 3 — Model Training (`ml/trainer.py`)
- Dataset: **UCI/Kaggle Phishing URL Dataset** (will be generated synthetically if not present)
- Pipeline: `StandardScaler` → `RandomForestClassifier` + `GradientBoostingClassifier` (VotingClassifier ensemble)
- Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
- Artifacts saved with `joblib`

---

### Module 4 — Flask Application (`app.py`, `api/routes.py`)
**Endpoints:**
- `GET /` — Landing page
- `POST /predict` — Single URL prediction (web form)
- `POST /api/predict` — JSON API endpoint
- `POST /api/batch` — CSV batch prediction
- `GET /api/health` — Health check
- `GET /history` — Past predictions (session-based)
- `GET /about` — Model metrics page

---

### Module 5 — Frontend (`templates/`, `static/`)
- Dark cyberpunk theme with cyan/purple gradient accents
- Animated threat meter (gauge chart via Chart.js)
- Feature breakdown radar chart
- Real-time AJAX URL check with loading animation
- Responsive Bootstrap 5 layout
- Batch CSV upload with drag-and-drop

---

## Verification Plan

### Automated
```bash
python ml/trainer.py          # Train and evaluate model
python -m pytest tests/       # Unit tests for feature extractor
```

### Manual
- Start Flask server, test single URL prediction
- Upload a CSV of URLs and verify batch results
- Test the REST API with curl / Postman
- Check model performance metrics on the About page
