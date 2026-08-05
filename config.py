"""
config.py — Application Configuration
======================================
Centralised configuration for Development, Testing, and Production
environments. Settings are loaded from environment variables with
sensible defaults so the app works out-of-the-box without any setup.

Usage:
    from config import config
    app.config.from_object(config["development"])
"""

import os
from pathlib import Path

# Project root directory (same folder as this file)
BASE_DIR = Path(__file__).resolve().parent


class BaseConfig:
    """Shared settings for all environments."""

    # ── Flask ─────────────────────────────────────────────────────────────
    SECRET_KEY: str = os.getenv("SECRET_KEY", "phish-detect-secret-change-in-prod-2024")
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"

    # ── Application ───────────────────────────────────────────────────────
    APP_NAME: str = "PhishGuard — URL Threat Detector"
    APP_VERSION: str = "1.0.0"
    MAX_URL_LENGTH: int = 2048          # RFC 2616 practical limit
    MAX_BATCH_URLS: int = 500           # Max rows in a CSV batch upload
    MAX_CONTENT_LENGTH: int = 5 * 1024 * 1024  # 5 MB file upload limit

    # ── Paths ─────────────────────────────────────────────────────────────
    MODEL_DIR: Path = BASE_DIR / "ml" / "model_artifacts"
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    LOG_DIR: Path = BASE_DIR / "logs"

    # Ensure directories exist at import time
    for _dir in (MODEL_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, LOG_DIR):
        _dir.mkdir(parents=True, exist_ok=True)

    # ── ML Model ──────────────────────────────────────────────────────────
    MODEL_PATH: Path = MODEL_DIR / "model.joblib"
    SCALER_PATH: Path = MODEL_DIR / "scaler.joblib"
    FEATURE_NAMES_PATH: Path = MODEL_DIR / "feature_names.json"
    MODEL_METRICS_PATH: Path = MODEL_DIR / "metrics.json"

    # ── Prediction thresholds ─────────────────────────────────────────────
    # Probability >= HIGH_RISK_THRESHOLD  → "High Risk"
    # Probability >= MED_RISK_THRESHOLD   → "Suspicious"
    # Below                               → "Safe"
    HIGH_RISK_THRESHOLD: float = 0.70
    MED_RISK_THRESHOLD: float = 0.40

    # ── Session / History ─────────────────────────────────────────────────
    MAX_HISTORY_ITEMS: int = 50         # Keep last N predictions in session


class DevelopmentConfig(BaseConfig):
    """Development environment — verbose logging, debug mode on."""
    DEBUG: bool = True
    TESTING: bool = False
    LOG_LEVEL: str = "DEBUG"


class TestingConfig(BaseConfig):
    """Testing environment — no side-effects, in-memory everything."""
    DEBUG: bool = True
    TESTING: bool = True
    LOG_LEVEL: str = "WARNING"
    SECRET_KEY: str = "test-secret-key"
    WTF_CSRF_ENABLED: bool = False


class ProductionConfig(BaseConfig):
    """Production environment — strict security, minimal logging."""
    DEBUG: bool = False
    TESTING: bool = False
    LOG_LEVEL: str = "WARNING"
    SESSION_COOKIE_SECURE: bool = True  # HTTPS only


# ── Config registry ───────────────────────────────────────────────────────────
config: dict = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
