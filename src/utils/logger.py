"""Logging configuration and shared utilities for Football Betting Agent."""

import uuid
from datetime import datetime, timezone
from loguru import logger
from pathlib import Path
import sys


def utcnow() -> datetime:
    """Return the current UTC time as a naive datetime (no tzinfo).

    Consistent with DB column storage (TIMESTAMP WITHOUT TIME ZONE).
    Uses the non-deprecated datetime.now(timezone.utc) path internally.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _redact_from_import() -> None:
    """Redaction from the first line, for EVERY entry point. Stage 52.

    It was installed by `setup_logger` alone, which only the main CLI calls,
    so a standalone script logged unredacted through loguru's default sink --
    whose `diagnose` also prints variable values. The default sink is
    replaced by the same one without `diagnose`; a sink already configured
    by someone else is left alone.
    """
    from src.utils.redact import install_log_redaction
    install_log_redaction()
    try:
        logger.remove(0)
    except ValueError:                       # already replaced
        return
    logger.add(sys.stderr, diagnose=False)


_redact_from_import()


def setup_logger(log_level: str = "INFO", log_file: str = "logs/betting_agent.log"):
    """Configure loguru logger.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file
    """
    # Remove default handler
    logger.remove()

    # Bind a unique run ID so log lines from one execution can be grouped
    run_id = uuid.uuid4().hex[:8]
    # Stage 39 C: every record is redacted (API keys in URLs and bodies)
    # before any sink sees it.
    from src.utils.redact import _patch_record, install_crash_redaction
    logger.configure(extra={"run_id": run_id}, patcher=_patch_record)
    install_crash_redaction()

    # Add console handler with colors
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True,
        # `diagnose` prints the VALUE of every variable in a traceback, a
        # database URL among them, and the patcher never sees it.
        diagnose=False,
    )

    # Add file handler — daily rotation, 30-day retention, compressed
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | run={extra[run_id]} - {message}",
        level=log_level,
        diagnose=False,
        rotation="1 day",
        retention="30 days",
        compression="zip",
    )

    logger.info(f"Logger initialized — level={log_level}, run_id={run_id}")


def get_logger():
    """Get logger instance."""
    return logger
