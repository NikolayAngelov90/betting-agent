"""Mask API keys wherever text can surface. Stage 39 C, 2026-12-02.

OddsPapi takes its key in the URL (`apiKey=`), and its free `/v4/account`
returns the key in the response body (`"api_key": ...`). A URL reaches text
in more places than a header does: a logged request, an exception message
(`requests` puts the URL in it), a retry notice, a stored error, a report, a
CI annotation. Every one of those goes through `redact()`.

THE MASK CARRIES NOTHING: no length, no prefix, no suffix -- `***` always.

DATABASE URLS, Stage 52 (2026-12-10). This masked API keys only, and the
production password reached a terminal through a path it did not cover.
Driven with a planted password, two more leaked: one holding an unescaped
`@`, whose remainder the driver reports as a HOST NAME, and loguru's
`diagnose` tracebacks, which print variable values. So: connection URLs are
masked by shape, the password of every database URL in the environment is
masked literally, `setup_logger` turns `diagnose` off, and an uncaught
exception is redacted too (`install_crash_redaction`).
"""
from __future__ import annotations

import os
import re
import sys
from urllib.parse import unquote

MASK = "***"

#: Environment variables whose values are secrets to mask literally, so a key
#: that surfaces outside a recognised shape (a bare value) is caught too.
SECRET_ENV = ("ODDS_PAPI_KEY", "ODDS_API_KEY", "API_FOOTBALL_KEY",
              "FOOTBALL_DATA_ORG_KEY", "TELEGRAM_BOT_TOKEN", "MODEL_HMAC_KEY",
              "ANTHROPIC_API_KEY")
#: ... and those holding a database URL, whose PASSWORD is the secret.
URL_ENV = ("DATABASE_URL", "RLS_CHECK_DATABASE_URL")

_PATTERNS = (
    # query parameters, raw or percent-encoded: apiKey=..., api_key=..., key=
    re.compile(r"(?i)((?:api[_-]?key|apikey|access[_-]?token|token)=)"
               r"[^&#\s'\"]+"),
    # JSON / dict fields: "api_key": "...", 'apiKey': '...'
    re.compile(r"(?i)([\"'](?:api[_-]?key|apikey)[\"']\s*:\s*[\"'])"
               r"[^\"']+"),
    # a database URL's password, up to the LAST `@`: a password may hold one
    re.compile(r"(?i)(\b(?:postg\w*|mysql|mongodb)(?:\+\w+)?:?//[^\s:/@'\"]*:)"
               r"[^\s'\"]*(?=@)"),
    # the driver's message for a password with an unescaped `@`: what follows
    # it is taken for the host -- `could not translate host name "rest@host"`
    re.compile(r"(?i)((?:host name|server at|host) \")[^\"\s]*(?=@)"),
)

#: Credentials recognisable by SHAPE ALONE, wherever they stand. Stage 57,
#: 2027-01-01: a search printed a GitHub token out of a git-ignored file, as
#: a bare value no rule above looks for. Also what the local secret scan
#: looks for (scripts/secret_scan.py --local).
TOKEN_SHAPES = {
    "github-token": re.compile(
        r"github_pat_\w{20,}|\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "telegram-bot-token": re.compile(
        r"(?<!\d)\d{8,10}:[A-Za-z0-9_-]{35}(?![\w-])"),
    "provider-key": re.compile(
        r"(?<![\w-])(?:sk-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{20,}"
        r"|tvly-[A-Za-z0-9_-]{16,}|sbp_[a-f0-9]{30,}|AIza[\w-]{30,}"
        r"|npg_\w{8,})"),
    "jwt": re.compile(r"eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}"),
}


def _url_secrets(url: str) -> list:
    """Every form the password of a database URL can surface in: raw, percent-
    decoded, and the pieces a driver cuts it into at a reserved character."""
    head, at, _ = url.rpartition("@")
    if not at or "://" not in head:
        return []
    raw = head.split("://", 1)[1].partition(":")[2]
    out = {raw, unquote(raw)}
    for whole in list(out):
        out.update(re.split(r"[@:/?#\[\]]", whole))
    return sorted((x for x in out if len(x) >= 5), key=len, reverse=True)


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
    for env in URL_ENV:
        for v in _url_secrets(os.environ.get(env) or ""):
            s = s.replace(v, MASK)
    for p in _PATTERNS:
        s = p.sub(lambda m: m.group(1) + MASK, s)
    for p in TOKEN_SHAPES.values():
        s = p.sub(MASK, s)
    return s


def _patch_record(record) -> None:
    record["message"] = redact(record["message"])
    # A logged traceback is formatted by the SINK, after this. When it would
    # show a secret, it is formatted here instead, redacted.
    exc = record.get("exception")
    if exc:
        import traceback
        text = "".join(traceback.format_exception(*exc))
        clean = redact(text)
        if clean != text:
            record["message"] += chr(10) + clean
            record["exception"] = None


def install_log_redaction() -> None:
    """Every loguru record is redacted before any sink sees it. A later
    `logger.configure(extra=...)` leaves the patcher in place."""
    from loguru import logger
    logger.configure(patcher=_patch_record)
    install_crash_redaction()


def install_crash_redaction() -> None:
    """An UNCAUGHT exception is printed by the interpreter, past every log
    sink. The same traceback is printed, redacted, on the same stream; the
    exit code is untouched. Idempotent."""
    if getattr(sys.excepthook, "_redacts", False):
        return

    def _hook(kind, exc, tb):
        import traceback
        sys.stderr.write(redact("".join(
            traceback.format_exception(kind, exc, tb))))

    _hook._redacts = True
    sys.excepthook = _hook
