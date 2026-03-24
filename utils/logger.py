"""
Logger Configuration
=====================
Sets up structured logging. Forces UTF-8 on Windows to avoid cp949 errors.
"""

import os
import sys
import logging
from datetime import datetime, timezone

import config


def setup_logger(name: str = "volume_alt_long") -> logging.Logger:
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))

    # --- Console handler with explicit UTF-8 stream ---
    if sys.platform == "win32":
        import io
        utf8_stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )
    else:
        utf8_stdout = sys.stdout

    console_handler = logging.StreamHandler(utf8_stdout)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # --- File handler with explicit UTF-8 encoding ---
    log_file = os.path.join(
        config.LOG_DIR,
        f"bot_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log",
    )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s.%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)
    logger.addHandler(file_handler)

    # Child loggers
    for module in ["data", "strategy", "backtest", "execution"]:
        child = logging.getLogger(module)
        child.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
        if not child.handlers:
            child.addHandler(console_handler)
            child.addHandler(file_handler)

    return logger
