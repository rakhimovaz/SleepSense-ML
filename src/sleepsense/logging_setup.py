"""One logging configuration for app, API and scripts (console + rotating file)."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from . import config

_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger("sleepsense")
    if root.handlers:
        return
    root.setLevel(level)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(config.LOG_DIR / "sleepsense.log", maxBytes=2_000_000, backupCount=3)
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(file_handler)
    root.addHandler(console)
