"""
ml/feature_extractor.py — URL Feature Engineering
===================================================
Extracts 35+ hand-crafted features from a URL string.
All features are purely lexical / structural so inference is INSTANT
(no network calls, no DNS lookups at prediction time).

Feature Categories
------------------
1.  Lexical       — URL/domain length, digit/special-char counts, full host features.
2.  Structural    — depth, query params, fragment, port
3.  Security      — HTTPS, IP-in-URL, HTTP-sensitive combo, port anomalies
4.  Entropy       — Shannon entropy (high entropy ≈ random/generated domain)
5.  Brand-abuse   — Brand spoofing detection, suspicious keywords
6.  Obfuscation   — @-symbol, double-slash redirect, hex encoding

Usage
-----
    from ml.feature_extractor import FeatureExtractor
    fe = FeatureExtractor()
    features, names = fe.extract("http://paypa1-secure-login.com/verify")
"""

import math
import re
import urllib.parse as _urlparse
from typing import NamedTuple

import numpy as np
import tldextract

from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Known suspicious/phishing keywords found in domains and paths
PHISHING_KEYWORDS: frozenset[str] = frozenset(
    {
        "login", "signin", "sign-in", "logon", "log-in",
        "verify", "verification", "validate", "validation",
        "secure", "security", "safe", "safety",
        "account", "accounts", "profile", "user-update",
        "update", "confirm", "confirmation", "authentication", "auth",
        "banking", "bank", "password", "passwd", "credential", "credentials",
        "recover", "recovery", "restore", "re-verify",
        "paypal", "apple", "google", "microsoft", "amazon",
        "netflix", "facebook", "instagram", "twitter",
        "ebay", "chase", "wellsfargo", "citibank", "binance", "coinbase",
        "support", "helpdesk", "service", "customer-service",
        "free", "lucky", "winner", "prize", "claim",
        "click", "here", "urgent", "limited", "alert", "notice",
    }
)

#: Known trusted brand names and their official domain suffixes/bases
BRAND_OFFICIAL_DOMAINS: dict[str, set[str]] = {
    "google": {"google.com", "google.co.uk", "google.de", "google.fr", "google.ca", "google.it", "google.es", "google.co.jp", "youtube.com", "gmail.com", "googledrive.com"},
    "paypal": {"paypal.com", "paypal.me", "paypal-community.com"},
    "apple": {"apple.com", "icloud.com"},
    "amazon": {"amazon.com", "amazon.co.uk", "amazon.de", "amazon.co.jp", "amazon.ca", "aws.amazon.com", "media-amazon.com"},
    "microsoft": {"microsoft.com", "live.com", "office.com", "outlook.com", "azure.com", "bing.com", "msn.com", "office365.com", "microsoftonline.com"},
    "netflix": {"netflix.com"},
    "facebook": {"facebook.com", "fb.com", "fbcdn.net"},
    "instagram": {"instagram.com"},
    "twitter": {"twitter.com", "x.com", "twimg.com"},
    "linkedin": {"linkedin.com"},
    "github": {"github.com", "github.io", "githubusercontent.com"},
    "chase": {"chase.com"},
    "wellsfargo": {"wellsfargo.com"},
    "citibank": {"citibank.com", "citi.com"},
    "binance": {"binance.com"},
    "coinbase": {"coinbase.com"},
    "ebay": {"ebay.com", "ebay.co.uk"},
    "dropbox": {"dropbox.com"},
}

#: TLDs frequently abused in phishing campaigns
SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk", "ml", "ga", "cf", "gq",   # Freenom free TLDs
        "xyz", "top", "club", "online", "site", "website", "tech", "store",
        "info", "biz", "ru", "cn", "cc", "su", "work", "click", "fit",
        "icu", "live", "shop", "vip", "buzz", "rest", "kim", "bar",
        "monster", "cfd", "sbs", "bond", "autos", "boats", "cyou",
        "link", "cam", "cx", "pw", "top", "space", "fun", "icu",
    }
)

#: Regex: IPv4 address
_RE_IPV4 = re.compile(
    r"^(\d{1,3}\.){3}\d{1,3}$"
)

#: Regex: hexadecimal URL-encoded characters (e.g. %7E)
_RE_HEX = re.compile(r"%[0-9a-fA-F]{2}")

#: Regex: presence of port number in netloc
_RE_PORT = re.compile(r":(\d+)$")


# ---------------------------------------------------------------------------
# Feature result container
# ---------------------------------------------------------------------------

class ExtractionResult(NamedTuple):
    """Holds the output of one feature extraction run."""
    values: np.ndarray      # Shape (n_features,) — float64
    names: list[str]        # Feature names aligned with values


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _shannon_entropy(text: str) -> float:
    """Compute the Shannon entropy of a string."""
    if not text:
        return 0.0
    prob = [text.count(c) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in prob if p > 0)


def _count_keyword_matches(text: str) -> int:
    """Return how many phishing keywords appear in *text* (case-insensitive)."""
    text_lower = text.lower()
    return sum(1 for kw in PHISHING_KEYWORDS if kw in text_lower)


def _detect_brand_spoofing(url: str, full_host: str, registered_domain: str) -> float:
    """
    Check if a famous brand is mentioned in the URL or host, but the
    registered domain is NOT an official domain of that brand.
    """
    url_lower = url.lower()
    host_lower = full_host.lower()
    reg_lower = registered_domain.lower()

    for brand, official_domains in BRAND_OFFICIAL_DOMAINS.items():
        # Check if brand name is in the host or URL
        if brand in host_lower or brand in url_lower:
            # If the registered domain is in the official list, it's legitimate
            if any(reg_lower == official or reg_lower.endswith("." + official) for official in official_domains):
                continue
            # Brand is present but registered domain is unofficial -> Brand spoofing!
            return 1.0

    # Also check typosquatting patterns for major brands (e.g. paypa1, g00gle, app1e, micr0soft)
    typo_patterns = [
        r"paypa[1l|i]", r"g[0o]{2}gle", r"app[1l|i]e", r"m[i1|l]cr[0o]s[0o]ft",
        r"amaz[0o]n", r"netf[1l|i]x", r"faceb[0o]{2}k", r"chase-", r"wellsfarg[0o]"
    ]
    for pattern in typo_patterns:
        if re.search(pattern, host_lower):
            # Check if it matches legitimate brand registered domain
            is_legit = False
            for brand, official_domains in BRAND_OFFICIAL_DOMAINS.items():
                if any(reg_lower == official for official in official_domains):
                    is_legit = True
                    break
            if not is_legit:
                return 1.0

    return 0.0


# ---------------------------------------------------------------------------
# Feature Extractor
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """
    Extracts 35+ numerical features from a URL string.
    """

    FEATURE_NAMES: list[str] = [
        # --- Lexical ---
        "url_length",
        "domain_length",
        "full_host_length",
        "subdomain_length",
        "path_length",
        "query_length",
        "num_dots_url",
        "num_dots_domain",        # Dots in full hostname (e.g. login.paypal.com -> 2)
        "num_hyphens_url",
        "num_hyphens_domain",     # Hyphens in full hostname
        "num_underscores_url",
        "num_digits_url",
        "num_digits_domain",      # Digits in full hostname
        "num_special_chars_url",
        "num_slashes_path",
        "path_depth",
        "num_query_params",
        # --- Security / Structure ---
        "uses_https",
        "has_ip_address",
        "has_port",
        "port_number",
        "has_at_symbol",
        "has_double_slash_redirect",
        "has_hex_encoding",
        "has_fragment",
        "is_http_sensitive",      # HTTP + credential/login keywords or IP
        # --- Entropy ---
        "url_entropy",
        "domain_entropy",         # Entropy of registered domain
        "subdomain_entropy",      # Entropy of subdomain
        "path_entropy",
        # --- Brand abuse ---
        "num_phishing_keywords_url",
        "num_phishing_keywords_domain",
        "has_suspicious_tld",
        "is_brand_spoofing",      # 1.0 if brand name abused on non-official domain
        # --- Ratios ---
        "digit_to_letter_ratio",
        "uppercase_ratio",
        "special_to_total_ratio",
    ]

    def __init__(self) -> None:
        self._n_features = len(self.FEATURE_NAMES)
        logger.debug("FeatureExtractor initialised with %d features.", self._n_features)

    def extract(self, url: str) -> ExtractionResult:
        try:
            values = self._compute(url)
        except Exception as exc:
            logger.error("Feature extraction failed for %r: %s", url, exc)
            values = np.zeros(self._n_features, dtype=np.float64)

        return ExtractionResult(values=values, names=list(self.FEATURE_NAMES))

    def extract_batch(self, urls: list[str]) -> np.ndarray:
        return np.vstack([self.extract(u).values for u in urls])

    def to_dict(self, url: str) -> dict[str, float]:
        result = self.extract(url)
        return dict(zip(result.names, result.values.tolist()))

    def _compute(self, url: str) -> np.ndarray:
        parsed     = _urlparse.urlparse(url)
        ext        = tldextract.extract(url)
        netloc     = parsed.netloc or ""
        scheme     = parsed.scheme.lower()
        path       = parsed.path or ""
        query      = parsed.query or ""
        fragment   = parsed.fragment or ""
        domain     = ext.domain or ""
        subdomain  = ext.subdomain or ""
        suffix     = ext.suffix or ""

        # Strip port from netloc for host-only checks
        host_no_port = _RE_PORT.sub("", netloc)
        registered_domain = f"{domain}.{suffix}" if domain and suffix else (domain or host_no_port)
        full_host = host_no_port if host_no_port else (f"{subdomain}.{registered_domain}" if subdomain else registered_domain)

        # ── Lexical features ─────────────────────────────────────────────
        url_length          = float(len(url))
        domain_length       = float(len(registered_domain))
        full_host_length    = float(len(full_host))
        subdomain_length    = float(len(subdomain))
        path_length         = float(len(path))
        query_length        = float(len(query))
        num_dots_url        = float(url.count("."))
        num_dots_domain     = float(full_host.count("."))          # Fixed: check full_host
        num_hyphens_url     = float(url.count("-"))
        num_hyphens_domain  = float(full_host.count("-"))         # Fixed: check full_host
        num_underscores_url = float(url.count("_"))
        num_digits_url      = float(sum(c.isdigit() for c in url))
        num_digits_domain   = float(sum(c.isdigit() for c in full_host)) # Fixed: check full_host
        num_special_chars   = float(sum(not c.isalnum() and c not in "/:.-_?=#&@%" for c in url))
        num_slashes_path    = float(path.count("/"))
        path_depth          = float(len([p for p in path.split("/") if p]))
        num_query_params    = float(len(_urlparse.parse_qs(query)))

        # ── Security / Structure features ─────────────────────────────────
        uses_https               = float(scheme == "https")
        has_ip_address           = float(bool(_RE_IPV4.match(host_no_port)))
        port_match               = _RE_PORT.search(netloc)
        has_port                 = float(port_match is not None)
        port_number              = float(int(port_match.group(1))) if port_match else 0.0
        has_at_symbol            = float("@" in url)
        has_double_slash_redirect= float(url.count("//") > 1)
        has_hex_encoding         = float(bool(_RE_HEX.search(url)))
        has_fragment             = float(bool(fragment))

        # Sensitive HTTP check: plain HTTP with sensitive keywords or IP address
        kw_in_url = _count_keyword_matches(url)
        is_http_sensitive = float(scheme == "http" and (kw_in_url > 0 or has_ip_address == 1.0))

        # ── Entropy features ──────────────────────────────────────────────
        url_entropy       = _shannon_entropy(url)
        domain_entropy    = _shannon_entropy(registered_domain)
        subdomain_entropy = _shannon_entropy(subdomain)
        path_entropy      = _shannon_entropy(path)

        # ── Brand-abuse features ──────────────────────────────────────────
        # Avoid counting keyword matches on official brand domains
        is_brand_spoof = _detect_brand_spoofing(url, full_host, registered_domain)
        num_kw_url     = float(kw_in_url)
        num_kw_domain  = float(_count_keyword_matches(full_host))

        # Check if TLD is suspicious
        tld_clean = suffix.lower().split(".")[-1]
        has_susp_tld  = float(tld_clean in SUSPICIOUS_TLDS)

        # ── Ratio features ────────────────────────────────────────────────
        letters = sum(c.isalpha() for c in url) or 1
        digits  = sum(c.isdigit() for c in url)
        upper   = sum(c.isupper() for c in url)
        total   = len(url) or 1

        digit_to_letter_ratio  = digits / letters
        uppercase_ratio        = upper / total
        special_to_total_ratio = num_special_chars / total

        # ── Assemble feature vector ───────────────────────────────────────
        values = np.array([
            url_length, domain_length, full_host_length, subdomain_length,
            path_length, query_length, num_dots_url, num_dots_domain,
            num_hyphens_url, num_hyphens_domain, num_underscores_url,
            num_digits_url, num_digits_domain, num_special_chars,
            num_slashes_path, path_depth, num_query_params,
            uses_https, has_ip_address, has_port, port_number,
            has_at_symbol, has_double_slash_redirect, has_hex_encoding,
            has_fragment, is_http_sensitive,
            url_entropy, domain_entropy, subdomain_entropy, path_entropy,
            num_kw_url, num_kw_domain, has_susp_tld, is_brand_spoof,
            digit_to_letter_ratio, uppercase_ratio, special_to_total_ratio,
        ], dtype=np.float64)

        assert len(values) == self._n_features, (
            f"Feature count mismatch: expected {self._n_features}, got {len(values)}"
        )
        return values
