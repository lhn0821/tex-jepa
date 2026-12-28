"""Consistent logging format for Tex-JEPA scripts."""

from __future__ import annotations

import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """Configure the root ``texjepa`` logger with a single stdout handler."""
    logger = logging.getLogger("texjepa")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.propagate = False


def get_logger(name: str = "texjepa") -> logging.Logger:
    """Return a child logger under the configured ``texjepa`` namespace."""
    if not logging.getLogger("texjepa").handlers:
        setup_logging()
    return logging.getLogger(name if name.startswith("texjepa") else f"texjepa.{name}")
