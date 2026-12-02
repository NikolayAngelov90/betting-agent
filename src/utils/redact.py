"""Mask API keys wherever text can surface. Stage 39 C, 2026-12-02.

OddsPapi takes its key in the URL (`apiKey=`), and its free `/v4/account`
returns the key in the response body (`"api_key": ...`). A URL reaches text
in more places than a header does: a logged request, an exception message
(`requests` puts the URL in it), a retry notice, a stored error, a report, a
CI annotation. Every one of those goes through `redact()`.

THE MASK CARRIES NOTHING: no length, no prefix, no suffix -- `***` always.
"""
from __future__ import annotations

import os
import re

MASK = "***"

#: Environment variables whose values are secrets to mask literally, so a key
#: that surfaces outside a recognised shape (a bare value) is caught too.
SECRET_ENV = ("ODDS_PAPI_KEY", "ODDS_API_KEY", "API_FOOTBALL_KEY",
              "FOOTBALL_DATA_ORG_KEY", "TELEGRAM_BOT_TOKEN")

_PATTERNS = (
    # query parameters, raw or percent-encoded: apiKey=..., api_key=..., key=
    re.compile(r"(?i)((?:api[_-]?key|apikey|access[_-]?token|token)=)"
               r"[^&#\s'\"]+"),
    # JSON / dict fields: "api_key": "...", 'apiKey': '...'
    re.compile(r"(?i)([\"'](?:api[_-]?key|apikey)[\"']\s*:\s*[\"'])"
               r"[^\"']+"),
)


def redact(text) -> str:
    """`text` as a string, with every API key masked. Never raises."""
    try:
        s = text if isinstance(text, str) else str(text)
    except Exception:                                   # noqa: BLE001
        return MASK
    for env in SECRET_ENV:
        v = os.environ.get(env)
        if v and len(v) >= 8:
            s = s.replace(v, MASK)
    for p in _PATTERNS:
        s = p.sub(lambda m: m.group(1) + MASK, s)
    return s


def _patch_record(record) -> None:
    record["message"] = redact(record["message"])


def install_log_redaction() -> None:
    """Every loguru record is redacted before any sink sees it. A later
    `logger.configure(extra=...)` leaves the patcher in place."""
    from loguru import logger
    logger.configure(patcher=_patch_record)
