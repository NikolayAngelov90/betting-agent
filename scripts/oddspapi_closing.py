"""Closing Pinnacle prices for settled picks, from OddsPapi. Stage 50 A2.

    python -m scripts.oddspapi_closing --collect    # store what is missing
    python -m scripts.oddspapi_closing --report     # CLV by cohort, aggregates

MEASUREMENT ONLY. It never feeds the card, and `odds_api.closing_line_capture`
stays retired. For every settled pick and shadow pick whose fixture the probe
matched to an OddsPapi fixture (`oddspapi_probe.op_fixture_id`), it reads
`/v4/historical-odds` once per fixture and stores the LAST ACTIVE pre-kickoff
Pinnacle price for the pick's own market and outcome, in `oddspapi_closing`.
That table is private: RLS on, created through `create_tables_with_rls`.

* **Free per call,** but 5 s between calls, and refused once the monthly
  quota is exhausted. The first refusal stops the run.
* **Prices never leave the database** except as aggregates. The key never
  appears in a log: every message passes through `redact`.
* **No billable call is made,** so fixtures the probe did not match (picks
  before 2026-12-03) are counted and skipped, not looked up.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

from src.utils.redact import install_log_redaction, redact

MIN_GAP_S = 5.5
BOOKMAKER = "pinnacle+30"
ONE_X_TWO = {"home win": "101", "draw": "102", "away win": "103"}


def op_market_for(market: str, selection: str) -> Optional[Tuple[str, str]]:
    """Pure. (OddsPapi marketId, outcomeId) for one of our picks, or None.
    1X2 and the four full-time goal lines; anything else is not mapped."""
    from scripts.oddspapi_probe import GOAL_TOTALS
    m, sel = (market or "").strip(), (selection or "").strip().lower()
    if m == "1X2":
        oid = ONE_X_TWO.get(sel)
        return ("101", oid) if oid else None
    mt = re.fullmatch(r"(over|under) (\d\.5)( goals)?", sel)
    if mt:
        side, line = mt.group(1), mt.group(2)
        for mid, (ln, over_id, under_id) in GOAL_TOTALS.items():
            if ln == line:
                return (mid, over_id if side == "over" else under_id)
    return None


def closing_entry(entries: List[dict], kickoff: _dt.datetime
                  ) -> Optional[dict]:
    """Pure. The last ACTIVE entry created at or before kickoff (UTC)."""
    ko = kickoff.replace(tzinfo=_dt.timezone.utc) if kickoff.tzinfo is None \
        else kickoff
    pre = []
    for e in entries or []:
        try:
            at = _dt.datetime.fromisoformat(e["createdAt"])
        except (KeyError, ValueError, TypeError):
            continue
        if at <= ko and e.get("active", True) and (e.get("price") or 0) > 1.0:
            pre.append((at, e))
    if not pre:
        return None
    at, e = max(pre, key=lambda t: t[0])
    return {"price": float(e["price"]), "at": at.replace(tzinfo=None)}


def clv(taken: float, closing: float) -> Optional[float]:
    """Pure. Closing-line value of a taken price: taken / closing - 1."""
    if not taken or not closing or closing <= 1.0:
        return None
    return taken / closing - 1.0


def _candidates(s):
    from sqlalchemy import text
    q = """
        SELECT '{kind}' AS kind, x.id, x.match_id, {mv} AS mv, x.market,
               x.selection, x.odds, m.match_date,
               (SELECT p.op_fixture_id FROM oddspapi_probe p
                 WHERE p.match_id = x.match_id ORDER BY p.fetched_at DESC
                 LIMIT 1) AS fid
        FROM {table} x JOIN matches m ON m.id = x.match_id
        WHERE m.home_goals IS NOT NULL AND m.away_goals IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM oddspapi_closing c
                          WHERE c.pick_kind = '{kind}' AND c.pick_id = x.id)
    """
    rows = []
    for kind, table, mv in (("pick", "saved_picks", "x.model_version"),
                            ("shadow", "shadow_picks",
                             "x.live_model_version")):
        rows.extend(s.execute(text(q.format(kind=kind, table=table,
                                            mv=mv))).fetchall())
    return rows


def collect(db, client) -> dict:
    from src.data.database import create_tables_with_rls
    from src.data.models import OddsPapiClosing
    create_tables_with_rls(db.engine, tables=[OddsPapiClosing.__table__])
    counts: Dict[str, int] = {}

    def bump(k):
        counts[k] = counts.get(k, 0) + 1
    with db.get_session() as s:
        cand = _candidates(s)
    by_fixture: Dict[str, list] = {}
    for r in cand:
        if r[8] is None:
            bump("no_oddspapi_fixture")
            continue
        if op_market_for(r[4], r[5]) is None:
            bump("market_not_mapped")
            continue
        by_fixture.setdefault(r[8], []).append(r)
    last = None
    for fid, rows in by_fixture.items():
        if last is not None:
            wait = MIN_GAP_S - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        try:
            h = client._get("/historical-odds",
                            {"fixtureId": fid, "bookmakers": BOOKMAKER},
                            billable=False)
        except Exception as e:                          # noqa: BLE001
            last = time.monotonic()
            msg = redact(str(e))
            bump("refused_or_failed")
            if "429" in msg or "LIMIT" in msg.upper():
                counts["stopped"] = msg[:160]
                break
            continue
        last = time.monotonic()
        mk = ((h.get("bookmakers") or {}).get(BOOKMAKER) or {}).get(
            "markets") or {}
        out = []
        for kind, pid, mid, mv, market, sel, odds, kick, _fid in rows:
            mo = op_market_for(market, sel)
            ent = ((((mk.get(mo[0]) or {}).get("outcomes") or {})
                    .get(mo[1]) or {}).get("players") or {}).get("0") or []
            c = closing_entry(ent, kick)
            if c is None:
                bump("no_pre_kickoff_entry")
                continue
            out.append(OddsPapiClosing(
                pick_kind=kind, pick_id=pid, match_id=mid, model_version=mv,
                op_fixture_id=fid, op_market_id=mo[0], op_outcome_id=mo[1],
                taken_odds=float(odds) if odds else None,
                closing_price=c["price"], closing_at=c["at"], kickoff=kick))
        if out:
            with db.get_session() as s:
                s.add_all(out)
                s.commit()
            counts["stored"] = counts.get("stored", 0) + len(out)
    counts["fixtures_read"] = len(by_fixture)
    return counts


def report(db) -> dict:
    """CLV by cohort and kind, aggregates only."""
    from sqlalchemy import text
    with db.get_session() as s:
        rows = s.execute(text(
            "SELECT pick_kind, model_version, taken_odds, closing_price "
            "FROM oddspapi_closing")).fetchall()
    out: Dict[str, dict] = {}
    for kind, mv, taken, closing in rows:
        v = clv(taken, closing)
        if v is None:
            continue
        key = f"{kind} {(mv or '')[-6:]}"
        b = out.setdefault(key, {"n": 0, "sum": 0.0, "beat": 0})
        b["n"] += 1
        b["sum"] += v
        b["beat"] += int(v > 0)
    return {k: {"n": b["n"], "mean_clv": b["sum"] / b["n"],
                "share_beating_close": b["beat"] / b["n"]}
            for k, b in out.items()}


def main(argv=None) -> int:
    install_log_redaction()
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv                  # reads .env
        load_dotenv()
    except Exception:                                   # noqa: BLE001
        pass
    from src.data.database import get_db
    db = get_db()
    if a.collect:
        from scripts.oddspapi_probe import Client
        print(redact(f"closing: {collect(db, Client(os.environ.get('ODDS_PAPI_KEY', '')))}"))
    if a.report:
        import json
        print(json.dumps(report(db), indent=1))
    if not (a.collect or a.report):
        ap.error("choose --collect and/or --report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
