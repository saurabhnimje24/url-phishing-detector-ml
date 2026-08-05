"""
utils/logger.py — Structured Logging Setup
===========================================
Provides a reusable, pre-configured logger for the entire application.
All log output goes to both the console (coloured) and a rotating file.

Usage:
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Prediction completed", extra={"url": url, "label": "phishing"})
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ── ANSI colour codes for console output ─────────────────────────────────────
_COLOURS = {
    "DEBUG":    "\033[36m",   # Cyan
    "INFO":     "\033[32m",   # Green
    "WARNING":  "\033[33m",   # Yellow
    "ERROR":    "\033[31m",   # Red
    "CRITICAL": "\033[35m",   # Magenta
    "RESET":    "\033[0m",
}


class ColouredFormatter(logging.Formatter):
    """Custom formatter that adds ANSI colour to levelname in terminal output."""

    _FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    def format(self, record: logging.LogRecord) -> str:
        colour = _COLOURS.get(record.levelname, _COLOURS["RESET"])
        reset  = _COLOURS["RESET"]
        record.levelname = f"{colour}{record.levelname}{reset}"
        return logging.Formatter(self._FMT, datefmt="%Y-%m-%d %H:%M:%S").format(record)


class PlainFormatter(logging.Formatter):
    """Plain formatter (no ANSI) used for file output."""

    _FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    def format(self, record: logging.LogRecord) -> str:
        return logging.Formatter(self._FMT, datefmt="%Y-%m-%d %H:%M:%S").format(record)


# ── Internal registry — avoid duplicate handlers on repeated calls ────────────
_loggers: dict[str, logging.Logger] = {}


def get_logger(
    name: str,
    log_level: str | None = None,
    log_dir: str | Path = "logs",
) -> logging.Logger:
    """
    Return a configured logger instance.

    Parameters
    ----------
    name : str
        Logger name (typically ``__name__`` of the calling module).
    log_level : str, optional
        Override the log level (DEBUG / INFO / WARNING / ERROR / CRITICAL).
        Defaults to the LOG_LEVEL env-var, then INFO.
    log_dir : str | Path
        Directory for rotating log files.

    Returns
    -------
    logging.Logger
    """
    # Return cached logger if already set up
    if name in _loggers:
        return _loggers[name]

    level_str = log_level or os.getenv("LOG_LEVEL", "INFO")
    level = getattr(logging, level_str.upper(), logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Prevent double-logging via root logger

    # ── Console handler ───────────────────────────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    # Force UTF-8 on Windows terminals to avoid CP1252 UnicodeEncodeError
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ch.setLevel(level)
    ch.setFormatter(ColouredFormatter())
    logger.addHandler(ch)

    # ── Rotating file handler (max 5 MB × 3 backups) ─────────────────────
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(
        log_path / "phishguard.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(PlainFormatter())
    logger.addHandler(fh)

    _loggers[name] = logger
    return logger
