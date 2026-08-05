"""
api/routes.py — REST API Endpoints
=====================================
Provides a JSON API for URL threat detection.

Endpoints
---------
GET  /api/health         → service health check
POST /api/predict        → single URL prediction
POST /api/batch          → batch CSV prediction (multipart/form-data)

All responses follow a consistent envelope:
    {
        "success": true | false,
        "data":    { ... },        // on success
        "error":   "message"       // on failure
    }
"""

import io
import time

import pandas as pd
from flask import current_app, jsonify, request

from api import api_bp
from utils.logger import get_logger
from utils.validators import URLValidator

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@api_bp.get("/health")
def health():
    """
    GET /api/health

    Returns service status and whether the model is loaded.
    """
    predictor = current_app.predictor  # type: ignore[attr-defined]
    return jsonify({
        "success": True,
        "data": {
            "status":       "ok",
            "model_ready":  predictor.is_ready,
            "app_name":     current_app.config["APP_NAME"],
            "version":      current_app.config["APP_VERSION"],
        },
    }), 200


# ---------------------------------------------------------------------------
# Single URL prediction
# ---------------------------------------------------------------------------

@api_bp.post("/predict")
def api_predict():
    """
    POST /api/predict
    Content-Type: application/json

    Request body:
        { "url": "https://example.com" }

    Response (200):
        {
            "success": true,
            "data": {
                "url":            "...",
                "label":          "Phishing" | "Legitimate" | "Suspicious",
                "is_phishing":    true | false,
                "confidence":     0.94,
                "confidence_pct": 94.0,
                "risk_level":     "High Risk" | "Suspicious" | "Safe",
                "risk_color":     "danger" | "warning" | "success",
                "features":       { ... },
                "top_indicators": [ ... ]
            }
        }
    """
    # ── Parse request ─────────────────────────────────────────────────────
    payload = request.get_json(silent=True)
    if not payload or "url" not in payload:
        return jsonify({"success": False, "error": "Request body must contain a 'url' field."}), 400

    # ── Validate ──────────────────────────────────────────────────────────
    ok, cleaned, err = URLValidator.validate(payload["url"])
    if not ok:
        return jsonify({"success": False, "error": err}), 422

    # ── Predict ───────────────────────────────────────────────────────────
    predictor = current_app.predictor  # type: ignore[attr-defined]
    if not predictor.is_ready:
        return jsonify({
            "success": False,
            "error":   "Model is not loaded. Please run 'python ml/trainer.py' first.",
        }), 503

    try:
        t0     = time.perf_counter()
        result = predictor.predict(cleaned)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        data          = result.to_dict()
        data["latency_ms"] = elapsed_ms
        return jsonify({"success": True, "data": data}), 200

    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Unexpected error during prediction for %r: %s", cleaned, exc)
        return jsonify({"success": False, "error": "Internal prediction error."}), 500


# ---------------------------------------------------------------------------
# Batch CSV prediction
# ---------------------------------------------------------------------------

@api_bp.post("/batch")
def api_batch():
    """
    POST /api/batch
    Content-Type: multipart/form-data
    File field: "file" (CSV with a 'url' column)

    Response (200):
        {
            "success": true,
            "data": {
                "total":      100,
                "phishing":   42,
                "legitimate": 58,
                "results": [ { url, label, confidence, risk_level }, ... ]
            }
        }
    """
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded. Use field name 'file'."}), 400

    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return jsonify({"success": False, "error": "Please upload a CSV file."}), 400

    # ── Read CSV ──────────────────────────────────────────────────────────
    try:
        df = pd.read_csv(io.StringIO(file.read().decode("utf-8")))
    except Exception as exc:
        return jsonify({"success": False, "error": f"Could not parse CSV: {exc}"}), 422

    if "url" not in df.columns:
        return jsonify({"success": False, "error": "CSV must contain a 'url' column."}), 422

    urls = df["url"].dropna().astype(str).tolist()
    max_batch = current_app.config.get("MAX_BATCH_URLS", 500)
    if len(urls) > max_batch:
        return jsonify({
            "success": False,
            "error": f"Batch size {len(urls)} exceeds limit of {max_batch}.",
        }), 413

    # ── Validate all URLs ─────────────────────────────────────────────────
    validated   = URLValidator.validate_batch(urls)
    valid_urls  = [v["cleaned"] for v in validated if v["valid"]]
    invalid_cnt = len(urls) - len(valid_urls)

    if not valid_urls:
        return jsonify({"success": False, "error": "No valid URLs found in the uploaded CSV."}), 422

    # ── Predict ───────────────────────────────────────────────────────────
    predictor = current_app.predictor  # type: ignore[attr-defined]
    if not predictor.is_ready:
        return jsonify({
            "success": False,
            "error":   "Model is not loaded. Please run 'python ml/trainer.py' first.",
        }), 503

    try:
        t0      = time.perf_counter()
        results = predictor.predict_batch(valid_urls)
        elapsed = round(time.perf_counter() - t0, 2)

        phishing_count    = sum(1 for r in results if r.is_phishing)
        legitimate_count  = len(results) - phishing_count

        # Slim down results for the batch response (no full feature dict)
        slim = [
            {
                "url":         r.url,
                "label":       r.label,
                "confidence":  round(r.confidence, 4),
                "risk_level":  r.risk_level,
                "risk_color":  r.risk_color,
                "risk_icon":   r.risk_icon,
                "is_phishing": r.is_phishing,
            }
            for r in results
        ]

        return jsonify({
            "success": True,
            "data": {
                "total":         len(results),
                "phishing":      phishing_count,
                "legitimate":    legitimate_count,
                "invalid_skipped": invalid_cnt,
                "elapsed_sec":   elapsed,
                "results":       slim,
            },
        }), 200

    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Batch prediction error: %s", exc)
        return jsonify({"success": False, "error": "Internal batch prediction error."}), 500
