"""One read-only API-Football account request. 2027-01-01 (Stage 56).

    python -m scripts.apifootball_status

`/status` does not count against the daily quota. Prints active or inactive,
the plan, requests used and the daily limit, or the refusal's category. Never
the key, never an account detail (the answer's `account` block is dropped).

KEY_CHECK (optional) is `<nonce>:<hmac-sha256 of the nonce under a key>`. The
script answers only `same` or `different`: whether that key is this one.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys

URL = "https://v3.football.api-sports.io/status"


def key_check(nonce: str, key: str) -> str:
    """Pure. `<nonce>:<digest>` for a key."""
    return nonce + ":" + hmac.new(key.encode(), nonce.encode(),
                                  hashlib.sha256).hexdigest()


def same_key(check: str, key: str) -> str:
    """Pure. 'same', 'different', or 'not compared'."""
    if not check or ":" not in check:
        return "not compared"
    nonce = check.split(":", 1)[0]
    return ("same" if hmac.compare_digest(check, key_check(nonce, key))
            else "different")


def summarise(answer) -> dict:
    """Pure. Only the four facts, or the refusal's category."""
    from src.scrapers.apifootball_scraper import unavailable_category
    if not isinstance(answer, dict):
        return {"state": "UNAVAILABLE", "category": unavailable_category()}
    if answer.get("errors"):
        return {"state": "UNAVAILABLE",
                "category": unavailable_category(answer["errors"])}
    r = answer.get("response")
    if not isinstance(r, dict) or not r:
        return {"state": "UNAVAILABLE", "category": unavailable_category()}
    sub, req = r.get("subscription") or {}, r.get("requests") or {}
    return {"state": "ACTIVE" if sub.get("active") else "INACTIVE",
            "plan": sub.get("plan"), "requests_used": req.get("current"),
            "daily_limit": req.get("limit_day")}


def main() -> int:
    import urllib.error
    import urllib.request
    key = (os.environ.get("API_FOOTBALL_KEY") or "").strip()
    if not key:
        print("apifootball status: UNEVALUATED, API_FOOTBALL_KEY is not set")
        return 1
    try:
        req = urllib.request.Request(URL, headers={"x-apisports-key": key})
        with urllib.request.urlopen(req, timeout=30) as r:
            out = summarise(json.load(r))
    except (urllib.error.URLError, ValueError, OSError) as e:
        print(f"apifootball status: UNEVALUATED, {type(e).__name__}")
        return 1
    print("apifootball status:", json.dumps(out))
    print("key against the offered check:",
          same_key(os.environ.get("KEY_CHECK", ""), key))
    return 0 if out["state"] == "ACTIVE" else 1


if __name__ == "__main__":
    sys.exit(main())
