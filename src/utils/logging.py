"""Centralised logging configuration utilities."""

from __future__ import annotations

import logging
import logging.config
from typing import Any


DEFAULT_LOGGING_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
        }
    },
    "root": {
        "level": "INFO",
        "handlers": ["console"],
    },
}


def configure_logging(config: dict[str, Any] | None = None) -> None:
    """Configure the logging subsystem.

    Parameters
    ----------
    config:
        Optional mapping to override the default configuration.
    """

    logging.config.dictConfig(config or DEFAULT_LOGGING_CONFIG)


def get_logger(name: str) -> logging.Logger:
    """Shortcut for creating a module-level logger."""

    return logging.getLogger(name)

