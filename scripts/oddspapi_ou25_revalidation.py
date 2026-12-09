"""OddsPapi O/U 2.5 against The Odds API's Pinnacle: re-validation. Stage 51 0b.

    python -m scripts.oddspapi_ou25_revalidation

Run as registered in `docs/oddspapi-ou25-revalidation-registration.md`
(3060829, committed before any result). The stored probe `totals` rows
predate the parser fix (447375a), so the OddsPapi side is rebuilt from
`/v4/historical-odds` market 1010, at the time of The Odds API's own row.
Free calls, 5 s apart; the first refusal stops the run. Prints aggregates
only, never a price.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import time
from typing import Dict, List, Optional

from src.utils.redact import install_log_redaction, redact

MIN_GAP_S = 5.5
MARKET, OVER, UNDER = "1010", "1010", "1011"
MIN_MARKETS, MAX_MEDIAN, MAX_P95 = 40, 0.005, 0.02
RATE_RETRIES, RATE_WAIT_S = 3, 30.0


def entries(hist: dict, market: str, outcome: str) -> List[dict]:
    """Pure. The Pinnacle entry list of one outcome in a historical response."""
    from scripts.oddspapi_closing import BOOKMAKER
    mk = ((hist.get("bookmakers") or {}).get(BOOKMAKER) or {}).get(
        "markets") or {}
    return ((((mk.get(market) or {}).get("outcomes") or {}).get(outcome)
             or {}).get("players") or {}).get("0") or []


def quantile(v: List[float], q: float) -> Optional[float]:
    """Pure. Nearest-rank on the sorted values (the probe's own rule)."""
    if not v:
        return None
    s = sorted(v)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def decide(deltas: List[float]) -> dict:
    """Pure. The registered rule on the per-market |dp| values."""
    n = len(deltas)
    med, p95 = quantile(deltas, 0.5), quantile(deltas, 0.95)
    passed = (n >= MIN_MARKETS and med is not None and med <= MAX_MEDIAN
              and p95 is not None and p95 <= MAX_P95)
    return {"markets": n, "median": med, "p95": p95,
            "max": max(deltas) if deltas else None,
            "decision": "INCLUDE O/U 2.5" if passed else "1X2 ONLY"}


def main(argv=None) -> int:
    install_log_redaction()
    try:
        from dotenv import load_dotenv                  # reads .env
        load_dotenv()
    except Exception:                                   # noqa: BLE001
        pass
    from sqlalchemy import text
    from src.data.database import get_db
    from scripts.oddspapi_closing import closing_entry
    from scripts.oddspapi_probe import Client, shin_probs
    db = get_db()
    with db.get_session() as s:
        fx = s.execute(text("""
            SELECT p.match_id, MIN(p.op_fixture_id)
            FROM oddspapi_probe p JOIN matches m ON m.id = p.match_id
            WHERE p.probe_day BETWEEN '2026-12-02' AND '2026-12-09'
              AND p.match_id IS NOT NULL AND p.op_fixture_id IS NOT NULL
              AND m.home_goals IS NOT NULL AND m.away_goals IS NOT NULL
            GROUP BY p.match_id""")).fetchall()
        ref = s.execute(text("""
            SELECT match_id,
                   MAX(CASE WHEN selection = 'Over 2.5' THEN odds_value END),
                   MAX(CASE WHEN selection = 'Under 2.5' THEN odds_value END),
                   MAX(timestamp)
            FROM odds WHERE bookmaker = 'TheOddsAPI-pinnacle'
              AND market_type = 'over_under'
              AND selection IN ('Over 2.5', 'Under 2.5')
            GROUP BY match_id
            HAVING COUNT(DISTINCT selection) = 2""")).fetchall()
    refs = {r[0]: (r[1], r[2], r[3]) for r in ref}
    todo = [(mid, fid) for mid, fid in fx if mid in refs]
    counts: Dict[str, object] = {"settled_probe_matches": len(fx),
                                 "with_reference": len(todo)}
    client = Client(os.environ.get("ODDS_PAPI_KEY", ""))
    deltas: List[float] = []
    stop = False
    for mid, fid in todo:
        h = None
        for attempt in range(RATE_RETRIES + 1):
            try:
                h = client._get("/historical-odds",
                                {"fixtureId": fid, "bookmakers": "pinnacle+30"},
                                billable=False)
                break
            except Exception as e:                      # noqa: BLE001
                msg = redact(str(e))
                # A per-endpoint THROTTLE is not a refusal of the quota: the
                # first run (2026-12-09) stopped on one after a single read.
                # Wait and retry; a quota refusal still stops the run.
                if "RATE_LIMITED" in msg and attempt < RATE_RETRIES:
                    counts["throttled_retries"] = counts.get(
                        "throttled_retries", 0) + 1
                    time.sleep(RATE_WAIT_S)
                    continue
                counts["refused_or_failed"] = counts.get(
                    "refused_or_failed", 0) + 1
                if "429" in msg or "LIMIT" in msg.upper():
                    counts["stopped"] = msg[:160]
                    stop = True
                break
        if stop:
            break
        if h is None:
            continue
        ro, ru, at = refs[mid]
        eo = closing_entry(entries(h, MARKET, OVER), at)
        eu = closing_entry(entries(h, MARKET, UNDER), at)
        if eo is None or eu is None:
            counts["no_entry_at_reference_time"] = counts.get(
                "no_entry_at_reference_time", 0) + 1
            continue
        a, b = shin_probs([eo["price"], eu["price"]]), shin_probs([ro, ru])
        if not a or not b:
            counts["shin_refused"] = counts.get("shin_refused", 0) + 1
            continue
        deltas.append(abs(a[0] - b[0]))
    print(json.dumps({**counts, **decide(deltas)}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
