"""Configuration loading and logging setup."""

import logging
from pathlib import Path
from typing import Any

import yaml


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create and configure a standard stream logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load pipeline parameters from a YAML file."""
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Parameters file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
