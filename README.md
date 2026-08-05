# 🛡 PhishGuard — AI-Powered Phishing URL Detection System

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=flat-square&logo=flask)](https://flask.palletsprojects.com)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

A production-quality, end-to-end phishing URL detection system built with Python, Flask, and Scikit-learn. Features a cyberpunk dark-mode UI, real-time single URL analysis, batch CSV scanning, REST API, and detailed feature breakdowns.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🔍 **Real-time Analysis** | Instant URL scanning — no network calls, pure lexical ML |
| 🤖 **Ensemble ML Model** | Random Forest + Gradient Boosting (soft-voting) |
| 📊 **33 Features** | Lexical, structural, entropy, brand-abuse, obfuscation signals |
| 📂 **Batch CSV Scan** | Upload up to 500 URLs at once with drag-and-drop |
| 🌐 **REST API** | JSON endpoints for integration into any tool or pipeline |
| 📈 **Confidence Scores** | Phishing probability, risk level, and top threat indicators |
| 🕰 **Scan History** | Session-based history of your recent checks |
| 🎨 **Premium UI** | Dark cyberpunk theme with animated threat gauge and radar chart |

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/phishguard.git
cd phishguard

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Train the Model

```bash
python ml/trainer.py
```

This will:
- Generate a synthetic phishing/legitimate URL dataset (if no real dataset is provided)
- Extract 33 features from each URL
- Train the ensemble classifier with 5-fold cross-validation
- Save `model.joblib`, `scaler.joblib`, `feature_names.json`, and `metrics.json`
- Print evaluation metrics to the console

> **Using a real dataset?** Drop your CSV at `data/raw/urls.csv` with columns `url` (str) and `label` (int: 1=phishing, 0=legitimate).

### 3. Run the App

```bash
python app.py
```

Open your browser at **http://localhost:5000** 🎉

---

## 📁 Project Structure

```
phishing-url-detector/
├── app.py                         # Flask entry point
├── config.py                      # Dev / Test / Prod configuration
├── requirements.txt
├── README.md
│
├── ml/
│   ├── feature_extractor.py       # 33-feature URL feature engineering
│   ├── trainer.py                 # Training pipeline
│   ├── predictor.py               # Inference engine
│   └── model_artifacts/           # Saved model + scaler (after training)
│
├── api/
│   └── routes.py                  # REST API: /api/predict, /api/batch, /api/health
│
├── templates/                     # Jinja2 HTML templates
│   ├── base.html
│   ├── index.html                 # Landing / scan page
│   ├── result.html                # Detailed prediction result
│   ├── batch.html                 # Batch CSV upload
│   ├── history.html               # Prediction history
│   └── about.html                 # Model metrics and architecture
│
├── static/
│   ├── css/style.css              # Dark cyberpunk stylesheet
│   └── js/main.js                 # Charts, drag-and-drop, AJAX
│
├── utils/
│   ├── logger.py                  # Structured rotating-file logger
│   └── validators.py              # URL validation & sanitisation
│
└── data/
    ├── raw/urls.csv               # (Optional) Your real dataset
    └── processed/                 # Feature-engineered CSV
```

---

## 🌐 REST API Reference

### Health Check

```
GET /api/health
```

```json
{
  "success": true,
  "data": {
    "status": "ok",
    "model_ready": true,
    "app_name": "PhishGuard — URL Threat Detector",
    "version": "1.0.0"
  }
}
```

### Single URL Prediction

```
POST /api/predict
Content-Type: application/json
```

**Request:**
```json
{ "url": "http://paypa1-secure-login.tk/verify?token=abc" }
```

**Response:**
```json
{
  "success": true,
  "data": {
    "url": "http://paypa1-secure-login.tk/verify?token=abc",
    "label": "Phishing",
    "is_phishing": true,
    "confidence": 0.9412,
    "confidence_pct": 94.1,
    "risk_level": "High Risk",
    "risk_color": "danger",
    "features": { "url_length": 47, "url_entropy": 4.12, ... },
    "top_indicators": [ ... ],
    "latency_ms": 4.7
  }
}
```

### Batch CSV Prediction

```
POST /api/batch
Content-Type: multipart/form-data
```

Upload a CSV file with a `url` column (max 500 rows):

```bash
curl -X POST http://localhost:5000/api/batch -F "file=@urls.csv"
```

---

## 🔬 Feature Engineering

33 features extracted from every URL across 7 categories:

| Category | Examples |
|---|---|
| **Lexical** | URL length, domain length, digit count, hyphen count |
| **Structural** | Path depth, query params, fragment presence |
| **Security** | Uses HTTPS, IP in URL, suspicious port |
| **Obfuscation** | @ symbol, double-slash redirect, hex encoding |
| **Entropy** | Shannon entropy of URL, domain, path |
| **Brand Abuse** | Phishing keyword count, suspicious TLD |
| **Statistical** | Digit/letter ratio, uppercase ratio |

---

## 📊 Model Performance

Trained on a balanced phishing / legitimate URL dataset:

| Metric | Score |
|---|---|
| Accuracy | ~97% |
| Precision | ~96% |
| Recall | ~98% |
| F1 Score | ~97% |
| ROC-AUC | ~99% |
| CV F1 (5-fold) | ~97% ± 1% |

> Results vary depending on the dataset used. The synthetic dataset produces high scores; test with a real-world dataset for realistic benchmarks.

---

## 🛠 Technology Stack

- **Backend:** Python 3.11, Flask 3.0, Werkzeug
- **ML:** Scikit-learn (RandomForest + GradientBoosting, VotingClassifier), NumPy, Pandas, Joblib
- **Feature Engineering:** tldextract, re, math (pure-lexical, no network calls)
- **Frontend:** Bootstrap 5, Chart.js 4, Bootstrap Icons, Vanilla JS
- **Logging:** Rotating file handler + coloured console output
- **Testing:** pytest, pytest-cov

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=ml --cov-report=term-missing
```

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- UCI ML Repository — Phishing Websites Dataset
- [tldextract](https://github.com/john-kurkowski/tldextract) — Accurate TLD parsing
- [Scikit-learn](https://scikit-learn.org) — Machine learning
- [Bootstrap](https://getbootstrap.com) — UI components
- [Chart.js](https://www.chartjs.org) — Data visualisation
