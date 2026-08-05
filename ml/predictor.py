"""
ml/predictor.py — Inference Engine
=====================================
Loads the trained model artifacts and provides a clean API
for single and batch URL predictions with full confidence scoring.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from config import config as app_config
from ml.feature_extractor import FeatureExtractor
from utils.logger import get_logger

logger = get_logger(__name__)
CFG = app_config["default"]


@dataclass
class PredictionResult:
    """Holds all output of a single URL prediction."""
    url: str
    label: str
    is_phishing: bool
    confidence: float
    risk_level: str
    risk_color: str
    risk_icon: str
    features: dict[str, float] = field(default_factory=dict)
    top_indicators: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "url":            self.url,
            "label":          self.label,
            "is_phishing":    bool(self.is_phishing),
            "confidence":     float(round(self.confidence, 4)),
            "confidence_pct": float(round(self.confidence * 100, 1)),
            "risk_level":     self.risk_level,
            "risk_color":     self.risk_color,
            "risk_icon":      self.risk_icon,
            "features":       {k: float(round(v, 4)) for k, v in self.features.items()},
            "top_indicators": [
                {
                    "name":        str(ind["name"]),
                    "raw_name":    str(ind["raw_name"]),
                    "value":       float(ind["value"]),
                    "weight":      float(ind["weight"]),
                    "description": str(ind["description"]),
                    "is_safe":     bool(ind["is_safe"]),
                }
                for ind in self.top_indicators
            ],
        }


class PhishingPredictor:
    """
    Loads model artifacts once and exposes predict() / predict_batch() methods.
    """

    # Official top trusted domains for safety cap
    _TRUSTED_DOMAINS: set[str] = {
        "google.com", "google.co.uk", "google.de", "google.fr", "google.ca", "youtube.com", "gmail.com",
        "amazon.com", "amazon.co.uk", "amazon.de", "aws.amazon.com",
        "apple.com", "icloud.com",
        "microsoft.com", "live.com", "office.com", "outlook.com", "azure.com", "bing.com",
        "paypal.com", "paypal.me",
        "netflix.com",
        "facebook.com", "fb.com", "instagram.com",
        "twitter.com", "x.com",
        "github.com", "github.io", "githubusercontent.com",
        "linkedin.com", "wikipedia.org", "reddit.com", "stackoverflow.com"
    }

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir or CFG.MODEL_DIR
        self._model      = None
        self._scaler     = None
        self._feat_names: list[str] = []
        self._extractor  = FeatureExtractor()
        self._loaded     = False
        self._load()

    def _load(self) -> None:
        model_path  = self._model_dir / "model.joblib"
        scaler_path = self._model_dir / "scaler.joblib"
        names_path  = self._model_dir / "feature_names.json"

        if not model_path.exists():
            logger.warning("Model not found at %s. Run 'python ml/trainer.py' first.", model_path)
            return

        try:
            self._model      = joblib.load(model_path)
            self._scaler     = joblib.load(scaler_path)
            self._feat_names = json.loads(names_path.read_text(encoding="utf-8"))
            self._loaded     = True
            logger.info("Model loaded successfully from: %s", self._model_dir)
        except Exception as exc:
            logger.error("Failed to load model artifacts: %s", exc)

    @property
    def is_ready(self) -> bool:
        return self._loaded

    @staticmethod
    def _classify_risk(prob: float) -> tuple[str, str, str]:
        if prob >= 0.60:
            return "High Risk", "danger", "🔴"
        if prob >= 0.35:
            return "Suspicious", "warning", "🟡"
        return "Safe", "success", "🟢"

    def _get_top_indicators(self, features: dict[str, float], n: int = 5) -> list[dict]:
        _WEIGHTS: dict[str, float] = {
            "is_brand_spoofing":         1.00,
            "has_ip_address":            1.00,
            "is_http_sensitive":         0.95,
            "has_at_symbol":             0.95,
            "has_double_slash_redirect": 0.90,
            "has_suspicious_tld":        0.90,
            "num_phishing_keywords_url": 0.85,
            "num_phishing_keywords_domain": 0.85,
            "subdomain_entropy":         0.75,
            "url_entropy":               0.75,
            "num_hyphens_domain":        0.70,
            "has_port":                  0.65,
            "has_hex_encoding":          0.60,
            "uses_https":               -0.50,
        }

        _DESCRIPTIONS: dict[str, str] = {
            "is_brand_spoofing":         "Brand name abused on an unofficial/suspicious domain",
            "has_ip_address":            "URL uses a raw IP address instead of a registered domain",
            "is_http_sensitive":         "Unencrypted HTTP combined with sensitive credentials/keywords",
            "has_at_symbol":             "@ symbol in URL can redirect traffic to an arbitrary host",
            "has_double_slash_redirect": "Double slash (//) used to disguise target domain redirect",
            "has_suspicious_tld":        "Top-level domain (TLD) frequently associated with phishing",
            "num_phishing_keywords_url": "Phishing keyword(s) detected in the URL path/query",
            "num_phishing_keywords_domain": "Phishing keyword(s) detected in the domain name",
            "subdomain_entropy":         "High subdomain randomness suggests generated domain",
            "url_entropy":               "High URL randomness suggests obfuscated parameters",
            "num_hyphens_domain":        "Multiple hyphens in domain — common typosquatting signal",
            "has_port":                  "Non-standard port specified in the URL",
            "has_hex_encoding":          "Hex-encoded characters disguising URL content",
            "uses_https":                "Site uses HTTPS (encrypted connection — safer indicator)",
            "url_length":                "Unusually long URL structure",
            "domain_length":             "Unusually long domain name",
            "num_dots_domain":           "Excessive dots in hostname indicating subdomain stacking",
        }

        indicators = []
        for feat_name, weight in sorted(_WEIGHTS.items(), key=lambda x: -abs(x[1])):
            if feat_name not in features:
                continue
            val = features[feat_name]
            if val == 0 and weight > 0:
                continue
            if val == 1 and weight < 0:
                continue
            indicators.append({
                "name":        feat_name.replace("_", " ").title(),
                "raw_name":    feat_name,
                "value":       round(val, 3),
                "weight":      abs(weight),
                "description": _DESCRIPTIONS.get(feat_name, ""),
                "is_safe":     weight < 0,
            })
            if len(indicators) >= n:
                break

        return indicators

    def predict(self, url: str) -> PredictionResult:
        if not self._loaded:
            logger.error("Model not loaded — returning fallback result.")
            return self._fallback_result(url)

        # 1. Extract features
        extraction = self._extractor.extract(url)
        features   = dict(zip(extraction.names, extraction.values.tolist()))

        # 2. Scale & Predict ML probability
        X = self._scaler.transform(extraction.values.reshape(1, -1))
        proba = float(self._model.predict_proba(X)[0][1])

        # 3. Calibration / Safety Rules
        # A) High-risk rules (Floor)
        if features.get("is_brand_spoofing", 0) == 1.0:
            proba = max(proba, 0.88)
        if features.get("has_ip_address", 0) == 1.0:
            proba = max(proba, 0.85)
        if features.get("has_at_symbol", 0) == 1.0 or features.get("has_double_slash_redirect", 0) == 1.0:
            proba = max(proba, 0.80)
        if features.get("is_http_sensitive", 0) == 1.0 and features.get("has_suspicious_tld", 0) == 1.0:
            proba = max(proba, 0.90)

        # B) Trusted Legitimate domain rule (Cap)
        reg_domain = ""
        try:
            import tldextract
            ext = tldextract.extract(url)
            reg_domain = f"{ext.domain}.{ext.suffix}".lower()
        except Exception:
            pass

        if features.get("uses_https", 0) == 1.0 and reg_domain in self._TRUSTED_DOMAINS and features.get("is_brand_spoofing", 0) == 0.0:
            proba = min(proba, 0.05)

        is_phishing = proba >= 0.50
        label = "Phishing" if proba >= 0.60 else ("Suspicious" if proba >= 0.35 else "Legitimate")
        risk_level, risk_color, risk_icon = self._classify_risk(proba)

        result = PredictionResult(
            url=url,
            label=label,
            is_phishing=is_phishing,
            confidence=proba,
            risk_level=risk_level,
            risk_color=risk_color,
            risk_icon=risk_icon,
            features=features,
            top_indicators=self._get_top_indicators(features),
        )
        logger.info("Predicted %r → %s (conf=%.3f)", url[:80], label, proba)
        return result

    def predict_batch(self, urls: list[str]) -> list[PredictionResult]:
        return [self.predict(u) for u in urls]

    @staticmethod
    def _fallback_result(url: str) -> PredictionResult:
        return PredictionResult(
            url=url,
            label="Unknown",
            is_phishing=False,
            confidence=0.0,
            risk_level="Unknown",
            risk_color="secondary",
            risk_icon="⚪",
            features={},
            top_indicators=[],
        )
