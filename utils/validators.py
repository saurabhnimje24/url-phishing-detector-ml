"""
utils/validators.py — URL Validation & Sanitisation
=====================================================
Validates and sanitises URLs before they reach the feature extractor
or the ML model. Keeps bad input from causing silent errors downstream.

Usage:
    from utils.validators import URLValidator
    ok, cleaned, error = URLValidator.validate("http://example.com")
"""

import re
from urllib.parse import urlparse

from utils.logger import get_logger

logger = get_logger(__name__)

# Max URL length (RFC 2616 practical limit)
MAX_URL_LENGTH = 2048

# Schemes we will accept
ALLOWED_SCHEMES = {"http", "https", "ftp"}

# Basic regex: must start with a scheme and have at least one dot in the host
_URL_RE = re.compile(
    r"^(https?|ftp)://"           # Scheme
    r"[^\s/$.?#]"                  # Non-whitespace start of host
    r"[^\s]*$",                    # Rest of URL — no whitespace
    re.IGNORECASE,
)


class URLValidator:
    """Static utility for URL validation and light sanitisation."""

    @staticmethod
    def sanitise(url: str) -> str:
        """
        Strip whitespace and normalise the URL string.

        Parameters
        ----------
        url : str
            Raw URL input from the user.

        Returns
        -------
        str
            Sanitised URL string.
        """
        if not isinstance(url, str):
            return ""
        url = url.strip()
        # Prepend http:// if the user forgot the scheme
        if url and not re.match(r"^[a-zA-Z][a-zA-Z0-9+\-.]*://", url):
            url = "http://" + url
        return url

    @staticmethod
    def validate(url: str) -> tuple[bool, str, str]:
        """
        Validate a single URL.

        Parameters
        ----------
        url : str
            URL to validate (raw user input).

        Returns
        -------
        tuple[bool, str, str]
            (is_valid, cleaned_url, error_message)
            ``error_message`` is empty string when ``is_valid`` is True.
        """
        cleaned = URLValidator.sanitise(url)

        # ── Length check ──────────────────────────────────────────────────
        if not cleaned:
            return False, "", "URL cannot be empty."

        if len(cleaned) > MAX_URL_LENGTH:
            return False, cleaned, f"URL exceeds maximum allowed length ({MAX_URL_LENGTH} characters)."

        # ── Regex pre-check ───────────────────────────────────────────────
        if not _URL_RE.match(cleaned):
            return False, cleaned, "Invalid URL format. Please include a valid scheme (http/https)."

        # ── Scheme whitelist ──────────────────────────────────────────────
        try:
            parsed = urlparse(cleaned)
        except Exception as exc:  # pragma: no cover
            logger.warning("urlparse failed for %r: %s", cleaned, exc)
            return False, cleaned, "Could not parse URL."

        if parsed.scheme.lower() not in ALLOWED_SCHEMES:
            return (
                False,
                cleaned,
                f"Unsupported scheme '{parsed.scheme}'. Allowed: {', '.join(ALLOWED_SCHEMES)}.",
            )

        # ── Hostname must be present ──────────────────────────────────────
        if not parsed.netloc:
            return False, cleaned, "URL must contain a valid hostname."

        return True, cleaned, ""

    @staticmethod
    def validate_batch(urls: list[str]) -> list[dict]:
        """
        Validate a list of URLs.

        Parameters
        ----------
        urls : list[str]
            List of raw URL strings.

        Returns
        -------
        list[dict]
            Each entry: {"url": str, "valid": bool, "cleaned": str, "error": str}
        """
        results = []
        for url in urls:
            ok, cleaned, error = URLValidator.validate(url)
            results.append({"url": url, "valid": ok, "cleaned": cleaned, "error": error})
        return results
