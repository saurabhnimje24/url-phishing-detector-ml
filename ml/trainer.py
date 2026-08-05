"""
ml/trainer.py — Model Training Pipeline
=========================================
Trains a Voting Ensemble (Random Forest + Gradient Boosting) with
CalibratedClassifierCV on a rich phishing / legitimate dataset.

Running this script
-------------------
    python ml/trainer.py
"""

import json
import sys
import time
from pathlib import Path

# Allow running the script directly from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from config import config as app_config
from ml.feature_extractor import FeatureExtractor
from utils.logger import get_logger

logger = get_logger(__name__, log_level="INFO")

# Optional matplotlib
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    _HAS_MATPLOTLIB = True
except Exception:
    _HAS_MATPLOTLIB = False

CFG = app_config["development"]
RANDOM_STATE = 42
TEST_SIZE     = 0.20


def _generate_synthetic_dataset(n_samples: int = 20_000) -> pd.DataFrame:
    """
    Generate a realistic, balanced phishing vs legitimate URL dataset (20,000 samples).
    Covers real-world distributions: HTTPS top brand domains vs typosquatting,
    subdomain spoofing, raw IP addresses, HTTP credential paths, and suspicious TLDs.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    half = n_samples // 2
    urls = []

    # ── 1. Legitimate URLs ──────────────────────────────────────────────────
    legit_brands = [
        ("google", ["google.com", "google.co.uk", "google.de", "google.fr", "google.co.jp", "youtube.com", "gmail.com", "drive.google.com"]),
        ("amazon", ["amazon.com", "amazon.co.uk", "amazon.de", "amazon.co.jp", "aws.amazon.com", "media-amazon.com"]),
        ("apple", ["apple.com", "icloud.com", "developer.apple.com", "support.apple.com"]),
        ("microsoft", ["microsoft.com", "live.com", "office.com", "outlook.com", "azure.com", "bing.com", "msn.com", "support.microsoft.com"]),
        ("paypal", ["paypal.com", "paypal.me", "paypal-community.com"]),
        ("netflix", ["netflix.com", "help.netflix.com"]),
        ("facebook", ["facebook.com", "fb.com", "fbcdn.net"]),
        ("github", ["github.com", "github.io", "docs.github.com", "raw.githubusercontent.com"]),
        ("other_top", [
            "wikipedia.org", "reddit.com", "linkedin.com", "twitter.com", "x.com",
            "stackoverflow.com", "instagram.com", "dropbox.com", "ebay.com",
            "shopify.com", "wordpress.com", "medium.com", "stackexchange.com",
            "nytimes.com", "bbc.co.uk", "cnn.com", "quora.com", "adobe.com",
            "spotify.com", "yahoo.com", "zoom.us", "cloudflare.com", "oracle.com",
            "salesforce.com", "stripe.com"
        ])
    ]

    legit_paths = [
        "", "/", "/about", "/contact", "/products", "/services", "/solutions",
        "/blog/post-123", "/user/profile/settings", "/docs/api/v2/reference",
        "/faq", "/help/article/904", "/news/2026/08/update", "/shop/cart",
        "/login", "/signup", "/auth/login", "/checkout/confirm", "/downloads/latest"
    ]

    legit_queries = [
        "", "?ref=home", "?page=1", "?lang=en", "?q=machine+learning",
        "?utm_source=google&utm_medium=cpc", "?id=102938&type=user", "?v=dQw4w9WgXcQ"
    ]

    for i in range(half):
        brand_category, domain_list = legit_brands[i % len(legit_brands)]
        domain = rng.choice(domain_list)
        path = rng.choice(legit_paths)
        query = rng.choice(legit_queries)
        scheme = "https" if rng.random() > 0.05 else "http"
        urls.append((f"{scheme}://{domain}{path}{query}", 0))

    # ── 2. Phishing URLs ────────────────────────────────────────────────────
    target_brands = ["paypal", "apple", "google", "microsoft", "amazon", "netflix", "facebook", "chase", "wellsfargo", "binance", "coinbase", "ebay", "dropbox"]
    phish_keywords = ["login", "verify", "secure", "account", "confirm", "update", "banking", "password", "auth", "credential", "recover"]
    susp_tlds = ["tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "online", "site", "website", "tech", "store", "info", "biz", "ru", "cn", "cc", "work", "click", "icu", "live", "shop", "vip", "monster", "cfd", "sbs"]
    
    ip_addresses = [
        "192.168.1.1", "192.168.1.254", "10.0.0.1", "172.16.0.1", "192.168.0.100",
        "45.33.22.11", "185.220.101.5", "198.51.100.24", "203.0.113.195"
    ]

    for i in range(half):
        pattern_type = i % 6

        if pattern_type == 0:
            # Pattern A: Brand spoofing in domain / subdomains (e.g. paypa1-secure-login.tk, login-apple-verify.ru)
            brand = rng.choice(target_brands)
            kw1 = rng.choice(phish_keywords)
            kw2 = rng.choice(phish_keywords)
            tld = rng.choice(susp_tlds)
            
            # Introduce typosquatting occasionally
            typo_brand = brand.replace("a", "4").replace("o", "0").replace("l", "1").replace("e", "3") if rng.random() > 0.5 else brand
            domain_name = f"{typo_brand}-{kw1}-{kw2}.{tld}" if rng.random() > 0.4 else f"{kw1}-{brand}.{tld}"
            sub = f"{kw2}.{brand}" if rng.random() > 0.5 else ""
            full_host = f"{sub}.{domain_name}" if sub else domain_name
            path = f"/{kw1}/step2/verify.php"
            query = f"?token={''.join(rng.choice(list('abcdef0123456789'), 16))}&user=victim@email.com"
            scheme = "http" if rng.random() > 0.2 else "https"
            urls.append((f"{scheme}://{full_host}{path}{query}", 1))

        elif pattern_type == 1:
            # Pattern B: Subdomain spoofing on unrelated domain (e.g. paypal.com.user-auth-check.com.ru)
            brand = rng.choice(target_brands)
            tld = rng.choice(susp_tlds)
            host = f"{brand}.com.security-check-login.{tld}"
            path = "/account/verify"
            scheme = "http" if rng.random() > 0.3 else "https"
            urls.append((f"{scheme}://{host}{path}", 1))

        elif pattern_type == 2:
            # Pattern C: Raw IP Address phishing (e.g. http://192.168.1.1/login/verify.html)
            ip = rng.choice(ip_addresses)
            kw = rng.choice(phish_keywords)
            path = f"/{kw}/confirm.html"
            query = f"?session={''.join(rng.choice(list('0123456789abcdef'), 12))}"
            scheme = "http" if rng.random() > 0.1 else "https"
            urls.append((f"{scheme}://{ip}{path}{query}", 1))

        elif pattern_type == 3:
            # Pattern D: Obfuscation (@ symbol, double slash, hex encoding)
            brand = rng.choice(target_brands)
            tld = rng.choice(susp_tlds)
            if rng.random() > 0.5:
                # @ symbol redirect
                urls.append((f"http://{brand}.com@{brand}-auth-check.{tld}/login", 1))
            else:
                # Double slash redirect
                urls.append((f"http://secure-update.{tld}//{brand}-login/verify", 1))

        elif pattern_type == 4:
            # Pattern E: HTTP + sensitive keyword harvesting
            brand = rng.choice(target_brands)
            tld = rng.choice(susp_tlds)
            host = f"secure-{brand}-login.{tld}"
            path = "/banking/account/update-password"
            query = "?redirect=http%3A%2F%2Fpaypa1.tk"
            urls.append((f"http://{host}{path}{query}", 1))

        else:
            # Pattern F: High randomness / entropy domain phishing
            rand_str = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), 15))
            tld = rng.choice(susp_tlds)
            kw = rng.choice(phish_keywords)
            urls.append((f"http://{rand_str}.{tld}/{kw}/index.php", 1))

    df = pd.DataFrame(urls, columns=["url", "label"])
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    logger.info("Generated synthetic dataset: %d rows (50%% phishing, 50%% legitimate)", len(df))
    return df


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    if path and path.exists():
        logger.info("Loading dataset from: %s", path)
        df = pd.read_csv(path)
        required = {"url", "label"}
        if not required.issubset(df.columns):
            raise ValueError(f"Dataset must contain columns: {required}. Found: {set(df.columns)}")
        df = df[["url", "label"]].dropna()
        df["label"] = df["label"].astype(int)
        logger.info("Dataset loaded: %d rows", len(df))
        return df

    logger.warning("No dataset found at %s — generating synthetic data.", path)
    return _generate_synthetic_dataset()


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    fe = FeatureExtractor()
    logger.info("Extracting features for %d URLs …", len(df))
    t0 = time.perf_counter()
    X  = fe.extract_batch(df["url"].tolist())
    y  = df["label"].values
    elapsed = time.perf_counter() - t0
    logger.info("Feature extraction complete in %.2fs (%.0f URLs/s)", elapsed, len(df) / elapsed)
    return X, y


def build_model() -> CalibratedClassifierCV:
    """
    Build calibrated ensemble model.
    Uses RandomForest and GradientBoosting with CalibratedClassifierCV (sigmoid)
    to output true, smooth probabilities.
    """
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=16,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.85,
        random_state=RANDOM_STATE,
    )
    
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb)],
        voting="soft",
        weights=[1.2, 1.0],
    )

    # Wrap ensemble in CalibratedClassifierCV for probability calibration
    calibrated_model = CalibratedClassifierCV(
        estimator=ensemble,
        method="sigmoid",
        cv=5,
    )
    return calibrated_model


def evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall":    round(float(recall_score(y_test, y_pred)), 4),
        "f1_score":  round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc":   round(float(roc_auc_score(y_test, y_proba)), 4),
    }

    logger.info(
        "\n-- Evaluation Metrics ----------------------------------\n"
        "  Accuracy : %s\n  Precision: %s\n  Recall   : %s\n"
        "  F1 Score : %s\n  ROC-AUC  : %s",
        metrics["accuracy"], metrics["precision"], metrics["recall"],
        metrics["f1_score"], metrics["roc_auc"],
    )
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))
    return metrics


def save_confusion_matrix(model, X_test: np.ndarray, y_test: np.ndarray, out_dir: Path) -> None:
    if not _HAS_MATPLOTLIB:
        logger.warning("Skipping confusion matrix plot (matplotlib unavailable).")
        return

    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdYlGn",
        xticklabels=["Legitimate", "Phishing"],
        yticklabels=["Legitimate", "Phishing"],
        ax=ax, linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix — PhishGuard Model", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path = out_dir / "confusion_matrix.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", save_path)


def save_artifacts(model, scaler: StandardScaler, feature_names: list[str],
                   metrics: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model,  out_dir / "model.joblib",  compress=3)
    joblib.dump(scaler, out_dir / "scaler.joblib", compress=3)

    (out_dir / "feature_names.json").write_text(
        json.dumps(feature_names, indent=2), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    logger.info("All artifacts saved to: %s", out_dir)


def train(dataset_path: Path | None = None) -> dict:
    logger.info("=" * 60)
    logger.info("PhishGuard Model Training Pipeline (Upgraded & Calibrated)")
    logger.info("=" * 60)

    # 1. Load dataset
    df = load_dataset(dataset_path)

    # 2. Extract features
    fe = FeatureExtractor()
    X, y = build_feature_matrix(df)
    feature_names = fe.FEATURE_NAMES

    # 3. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Train: %d | Test: %d", len(y_train), len(y_test))

    # 4. Scale features
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # 5. Build + train model
    model = build_model()
    logger.info("Training Calibrated Ensemble (RF + GBM) …")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    logger.info("Training complete in %.1fs", elapsed)

    # 6. Cross-validation sanity check (5-fold)
    logger.info("Running 5-fold cross-validation …")
    cv_scores = cross_val_score(
        build_model(), X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1",
        n_jobs=-1,
    )
    logger.info("CV F1 scores: %s | Mean: %.4f ± %.4f",
                np.round(cv_scores, 4), cv_scores.mean(), cv_scores.std())

    # 7. Evaluate on held-out test set
    metrics = evaluate(model, X_test, y_test)
    metrics["cv_f1_mean"] = round(float(cv_scores.mean()), 4)
    metrics["cv_f1_std"]  = round(float(cv_scores.std()), 4)
    metrics["train_size"] = int(len(y_train))
    metrics["test_size"]  = int(len(y_test))
    metrics["n_features"] = int(len(feature_names))

    # 8. Save confusion matrix & artifacts
    save_confusion_matrix(model, X_test, y_test, CFG.MODEL_DIR)
    save_artifacts(model, scaler, feature_names, metrics, CFG.MODEL_DIR)

    logger.info("=" * 60)
    logger.info("Training pipeline finished successfully.")
    logger.info("=" * 60)
    return metrics


if __name__ == "__main__":
    raw_csv = CFG.RAW_DATA_DIR / "urls.csv"
    train(dataset_path=raw_csv if raw_csv.exists() else None)
