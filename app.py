"""
app.py — Flask Application Entry Point
========================================
Creates, configures, and runs the PhishGuard web application.

Usage
-----
    python app.py                  # Development server
    flask run --host 0.0.0.0       # Production-like (use gunicorn for real prod)

Environment variables
---------------------
    FLASK_ENV   development | production  (default: development)
    SECRET_KEY  random secret key string
    PORT        server port (default: 5000)
"""

import json
import os
from datetime import datetime
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, session, url_for

from api import api_bp
from config import config as app_config
from ml.predictor import PhishingPredictor
from utils.logger import get_logger
from utils.validators import URLValidator

# ── Logger ────────────────────────────────────────────────────────────────────
logger = get_logger(__name__)

# ── Flask app factory ─────────────────────────────────────────────────────────

def create_app(env: str | None = None) -> Flask:
    """
    Application factory.

    Parameters
    ----------
    env : str, optional
        Configuration environment key: 'development' | 'testing' | 'production'.
        Falls back to the FLASK_ENV environment variable, then 'default'.

    Returns
    -------
    Flask
    """
    env = env or os.getenv("FLASK_ENV", "default")
    cfg = app_config.get(env, app_config["default"])

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(cfg)

    # ── Register API blueprint ────────────────────────────────────────────
    app.register_blueprint(api_bp)

    # ── Attach ML predictor as an app-level singleton ─────────────────────
    # Loaded once at startup; shared across all requests (thread-safe reads).
    app.predictor = PhishingPredictor()  # type: ignore[attr-defined]

    # ── Load model metrics (for the About page) ───────────────────────────
    metrics_path = cfg.MODEL_METRICS_PATH
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as fh:
            app.model_metrics = json.load(fh)  # type: ignore[attr-defined]
    else:
        app.model_metrics = {}  # type: ignore[attr-defined]

    # ── Register web routes ───────────────────────────────────────────────
    _register_web_routes(app)

    logger.info("PhishGuard app created [env=%s] [model_ready=%s]", env, app.predictor.is_ready)
    return app


# ---------------------------------------------------------------------------
# Web (HTML) Routes
# ---------------------------------------------------------------------------

def _register_web_routes(app: Flask) -> None:
    """Register all HTML page routes on *app*."""

    # ── Landing / Single URL check ────────────────────────────────────────
    @app.route("/", methods=["GET"])
    def index():
        """Landing page with the URL input form."""
        return render_template(
            "index.html",
            model_ready=app.predictor.is_ready,
        )

    @app.route("/predict", methods=["POST"])
    def predict():
        """Handle form submission → show detailed result page."""
        raw_url = request.form.get("url", "").strip()

        # Validate
        ok, cleaned, err = URLValidator.validate(raw_url)
        if not ok:
            flash(err or "Invalid URL. Please try again.", "danger")
            return redirect(url_for("index"))

        if not app.predictor.is_ready:
            flash("The model is not loaded yet. Please train it first.", "warning")
            return redirect(url_for("index"))

        # Predict
        result = app.predictor.predict(cleaned)

        # Add to session history
        _add_to_history(session, result.to_dict())

        return render_template("result.html", result=result)

    # ── Batch upload ──────────────────────────────────────────────────────
    @app.route("/batch", methods=["GET"])
    def batch():
        """Batch URL check page (drag-and-drop CSV upload)."""
        return render_template("batch.html", model_ready=app.predictor.is_ready)

    # ── History ───────────────────────────────────────────────────────────
    @app.route("/history")
    def history():
        """Display the user's past prediction history (session-based)."""
        history_items = session.get("history", [])
        return render_template("history.html", history=history_items)

    @app.route("/history/clear", methods=["POST"])
    def clear_history():
        """Clear the session prediction history."""
        session.pop("history", None)
        flash("History cleared.", "info")
        return redirect(url_for("history"))

    # ── About / Model performance ─────────────────────────────────────────
    @app.route("/about")
    def about():
        """About page: model metrics, feature list, architecture overview."""
        metrics      = getattr(app, "model_metrics", {})
        feature_names = app.predictor._extractor.FEATURE_NAMES if app.predictor.is_ready else []
        return render_template("about.html", metrics=metrics, feature_names=feature_names)

    # ── Error handlers ────────────────────────────────────────────────────
    @app.errorhandler(404)
    def not_found(e):
        return render_template("404.html", error=e), 404

    @app.errorhandler(413)
    def request_too_large(e):
        flash("Uploaded file is too large (max 5 MB).", "danger")
        return redirect(url_for("batch"))

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Unhandled server error: %s", e)
        return render_template("500.html", error=e), 500

    # ── Template context processor ────────────────────────────────────────
    @app.context_processor
    def inject_globals():
        """Inject variables available in every template."""
        return {
            "app_name":    app.config["APP_NAME"],
            "app_version": app.config["APP_VERSION"],
            "now":         datetime.utcnow(),
        }


# ---------------------------------------------------------------------------
# History helper
# ---------------------------------------------------------------------------

def _add_to_history(session_obj, result_dict: dict, max_items: int = 50) -> None:
    """Prepend *result_dict* to the session history, capped at *max_items*."""
    history = session_obj.get("history", [])
    # Add timestamp
    result_dict["checked_at"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    history.insert(0, result_dict)
    session_obj["history"] = history[:max_items]
    session_obj.modified = True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    logger.info("Starting PhishGuard on http://0.0.0.0:%d", port)
    app.run(host="0.0.0.0", port=port, debug=app.config.get("DEBUG", True))
