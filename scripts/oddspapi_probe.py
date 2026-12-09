"""The OddsPapi pull. Stage 39 C (2026-12-02) as a probe; s5.25 (Stage 51
step 3, 2026-12-09) as the anchor's source.

It runs BEFORE the picks step and writes Pinnacle prices to `oddspapi_probe`
(database only -- OddsPapi's terms forbid redistributing their data; reports
carry aggregates). Two readers use the same rows, so nothing is fetched
twice: the live `confident_value` rule, which takes the 1X2 rows as the
anchor for `betting.confident_value.oddspapi_anchor_leagues` (the card never
shows the price), and the agreement report below. A failed or refused pull
is recorded in `oddspapi_probe_runs` and leaves those leagues unpriced for
the day; it never fails the run.

    python -m scripts.oddspapi_probe --map      # ONE call: tournament ids
    python -m scripts.oddspapi_probe --daily    # the day's probe

THE FREE PLAN, from OddsPapi's own docs (read 2026-12-02): 250 requests a
month, reset 00:00 UTC on the 1st; one call is one request whatever its size;
`429 RATE_LIMITED` calls still count; `/v4/account` is free and unmetered;
`/v4/odds-by-tournaments` takes up to 5 tournamentIds and exactly one
bookmaker, 1 s apart; Pinnacle on self-serve is `pinnacle+30`.

BUDGET, mirroring `odds_api`: at most `DAILY_CAP` billable calls a day, and
before any billable call the free `/v4/account` is read and the run stops
unless what is left covers today's need, every remaining day at the cap, and
`MONTHLY_MARGIN`. No automatic retry: a retried 429 is a second request.

SECRETS: the key travels in the URL. Nothing here logs a URL; every error and
note passes through `src.utils.redact.redact` before it reaches a log, a row
or a CI annotation, and the account response's own `api_key` is dropped on
receipt. The script exits 0 always: a probe failure is a warning, never a red
run, never a Telegram message.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as _dt
import math
import os
import pathlib
import time
from typing import Dict, List, Optional, Tuple

from src.utils.redact import install_log_redaction, redact

BASE = "https://api.oddspapi.io/v4"
USER_AGENT = "betting-agent-measurement-probe/1.0"
BOOKMAKER = "pinnacle+30"
SPORT_SOCCER = 10
DAILY_CAP = 6
MONTHLY_MARGIN = 20
GROUP = 5
MIN_GAP_S = 1.0
MAPPING_FILE = pathlib.Path("config/oddspapi_tournaments.yaml")
#: The lines a model probability exists for (confident_value.LINES).
TOTAL_LINES = ("1.5", "2.5", "3.5", "4.5")
#: FULL-TIME GOAL totals, by OddsPapi's own marketId: line, over outcomeId,
#: under outcomeId. From `GET /v4/markets` on 2026-12-09 (marketType
#: "totals", period "fulltime", handicap 1.5/2.5/3.5/4.5); OddsPapi's ids
#: "never change and mean the same on every bookmaker". Stage 50 A1: the
#: parser used to accept ANY Pinnacle market whose path ends in `/totals`,
#: and Pinnacle's BOOKINGS totals (marketIds 10922 at 2.5, 10926 at 3.5)
#: have the identical path shape (`.../0/totals`) and outcome labels
#: (`2.5/over`). Five of the six bad totals markets in the day-7 report were
#: bookings prices, matched price for price.
GOAL_TOTALS = {"108": ("1.5", "108", "109"), "1010": ("2.5", "1010", "1011"),
               "1012": ("3.5", "1012", "1013"),
               "1014": ("4.5", "1014", "1015")}


class ProbeError(Exception):
    """A probe failure. Its message is already redacted."""


class BudgetRefused(ProbeError):
    pass


# ═══════════════════════════════ pure decisions ═════════════════════════════

def calls_needed(n_tournaments: int) -> int:
    """One `/v4/fixtures` call plus one odds call per 5 tournaments, capped."""
    if n_tournaments <= 0:
        return 0
    return min(DAILY_CAP, 1 + math.ceil(n_tournaments / GROUP))


def monthly_guard(limit: int, count: int, today: _dt.date,
                  need_today: int) -> Tuple[bool, str]:
    """Pure. Proceed only if what is left covers today, every remaining day
    at the cap, and the margin."""
    left = limit - count
    days_after = calendar.monthrange(today.year, today.month)[1] - today.day
    required = need_today + days_after * DAILY_CAP + MONTHLY_MARGIN
    ok = left >= required
    return ok, (f"left {left} of {limit}; required {required} = today "
                f"{need_today} + {days_after} days x {DAILY_CAP} + margin "
                f"{MONTHLY_MARGIN}")


def groups(ids: List[int], size: int = GROUP) -> List[List[int]]:
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def prioritise(tids_by_league: Dict[str, int], excluded: List[str],
               priced: List[str], max_tournaments: int) -> List[int]:
    """Tournaments to ask for, uncovered leagues first, then the excluded
    six, then the leagues The Odds API prices -- truncated to what fits."""
    def rank(lg):
        if lg in excluded:
            return 1
        return 2 if lg in priced else 0
    order = sorted(tids_by_league, key=lambda lg: (rank(lg), lg))
    out = []
    for lg in order:
        t = tids_by_league[lg]
        if t not in out:
            out.append(t)
    return out[:max_tournaments]


def parse_prices(fixture: dict) -> List[dict]:
    """Pinnacle prices for the markets we price, from one odds-by-tournaments
    fixture: 1X2 (marketId 101), BTTS (104), goal totals at our lines."""
    bk = (fixture.get("bookmakerOdds") or {}).get(BOOKMAKER) or {}
    active = bk.get("bookmakerIsActive")
    out = []
    for mid, m in (bk.get("markets") or {}).items():
        for oid, o in (m.get("outcomes") or {}).items():
            p = ((o.get("players") or {}).get("0")) or {}
            price = p.get("price")
            if not price:
                continue
            oc_path = str(p.get("bookmakerOutcomeId") or "")
            market = line = outcome = None
            if str(mid) == "101":
                market, line = "1x2", ""
                outcome = {"101": "home", "102": "draw", "103": "away"}.get(
                    str(oid))
            elif str(mid) == "104":
                market, line = "btts", ""
                outcome = {"104": "yes", "105": "no"}.get(str(oid))
            elif str(mid) in GOAL_TOTALS:
                ln, over_id, under_id = GOAL_TOTALS[str(mid)]
                side = {over_id: "over", under_id: "under"}.get(str(oid))
                # Defence in depth: when Pinnacle's label carries a line, it
                # must be THIS market's line; a mismatch is refused, never
                # relabelled.
                label_line = oc_path.split("/", 1)[0] if "/" in oc_path                     else None
                if side and (label_line is None
                             or _same_line(label_line, ln)):
                    market, line, outcome = "totals", ln, side
            if market and outcome:
                out.append({"market": market, "line": line,
                            "outcome": outcome, "price": float(price),
                            "active": bool(active) and bool(p.get("active")),
                            "changed_at": p.get("changedAt")})
    return out


def _same_line(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return False


def _norm(name: str) -> str:
    import re
    import unicodedata
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore")
    s = re.sub(r"[^a-z0-9 ]", " ", s.decode().lower())
    drop = {"fc", "cf", "sc", "ac", "afc", "fk", "sk", "the", "club", "de"}
    return " ".join(w for w in s.split() if w not in drop)


def match_fixture(op: dict, ours: List[dict]) -> Tuple[Optional[int], str]:
    """Pure. Our match id for one OddsPapi fixture, and how it matched:
    Flashscore id first, then both team names within 3 h of kickoff."""
    fs = ((op.get("externalProviders") or {}).get("flashscoreId"))
    if fs:
        for m in ours:
            if m.get("flashscore_id") and m["flashscore_id"] == fs:
                return m["id"], "flashscore_id"
    try:
        st = _dt.datetime.fromisoformat(
            str(op.get("startTime")).replace("Z", "+00:00")).replace(
                tzinfo=None)
    except ValueError:
        return None, "no_start_time"
    h, a = _norm(op.get("participant1Name", "")), _norm(
        op.get("participant2Name", ""))
    for m in ours:
        if abs((m["match_date"] - st).total_seconds()) > 3 * 3600:
            continue
        if _norm(m["home"]) == h and _norm(m["away"]) == a:
            return m["id"], "names"
    return None, "unmatched"


# ═══════════════════════════════ the client ═════════════════════════════════

class Client:
    """Billable calls are counted and capped BEFORE they are sent."""

    def __init__(self, key: str, session=None, sleep=time.sleep,
                 clock=time.monotonic):
        if not key:
            raise ProbeError("ODDS_PAPI_KEY is not set")
        self._key = key
        if session is None:
            import requests
            session = requests.Session()
        self._s = session
        self._sleep, self._clock = sleep, clock
        self._last = None
        self.billable = 0

    def _get(self, path: str, params: dict, billable: bool):
        if billable and self.billable >= DAILY_CAP:
            raise BudgetRefused(f"daily cap {DAILY_CAP} reached before "
                                f"{path}; not sent")
        # EVERY call is spaced, the free ones too: /v4/account answered 429
        # RATE_LIMITED when read 0.4 s after a billable call (2026-12-02).
        if self._last is not None:
            wait = MIN_GAP_S - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        if billable:
            self.billable += 1
        try:
            r = self._s.get(f"{BASE}{path}",
                            params={**params, "apiKey": self._key},
                            headers={"User-Agent": USER_AGENT}, timeout=20)
        except Exception as e:                          # noqa: BLE001
            raise ProbeError(redact(f"{path}: {type(e).__name__}: {e}"))
        finally:
            self._last = self._clock()
        if r.status_code != 200:
            raise ProbeError(redact(f"{path}: HTTP {r.status_code}: "
                                    f"{(r.text or '')[:200]}"))
        try:
            return r.json()
        except ValueError:
            raise ProbeError(f"{path}: the response is not JSON")

    def account(self) -> Tuple[int, int]:
        """Free and unmetered. Returns (request_limit, request_count); the
        response's own `api_key` is dropped here and never kept."""
        d = self._get("/account", {}, billable=False) or {}
        d.pop("api_key", None)
        cur = d.get("current_subscription_id")
        subs = [s for s in d.get("subscriptions") or []
                if s.get("is_active")]
        sub = next((s for s in subs if s.get("subscription_id") == cur),
                   subs[0] if subs else None)
        if not sub:
            raise ProbeError("no active subscription in /v4/account")
        limit, count = sub.get("request_limit"), sub.get("request_count")
        # A MISSING count is UNREADABLE, never zero: read as 0 it would tell
        # the monthly guard nothing had been spent and approve a billable call.
        if limit is None or count is None:
            raise ProbeError("request_limit/request_count missing in "
                             "/v4/account: budget UNEVALUATED, nothing spent")
        return int(limit), int(count)

    def tournaments(self):
        return self._get("/tournaments", {"sportId": SPORT_SOCCER},
                         billable=True)

    def fixtures(self, day: _dt.date):
        return self._get("/fixtures", {
            "sportId": SPORT_SOCCER, "from": f"{day}T00:00:00Z",
            "to": f"{day}T23:59:59Z"}, billable=True)

    def odds(self, tids: List[int]):
        return self._get("/odds-by-tournaments", {
            "tournamentIds": ",".join(str(t) for t in tids),
            "bookmaker": BOOKMAKER}, billable=True)


# ═══════════════════════════════ the runs ═══════════════════════════════════

def load_mapping() -> Dict[str, int]:
    import yaml
    if not MAPPING_FILE.exists():
        return {}
    d = yaml.safe_load(MAPPING_FILE.read_text(encoding="utf-8")) or {}
    return {k: int(v) for k, v in (d.get("tournaments") or {}).items()}


def _record(db, day, state, client, fixtures_ours=None, matched=None,
            rows=None, note="", acct=(None, None)):
    from src.data.models import OddsPapiProbeRun
    with db.get_session() as s:
        s.add(OddsPapiProbeRun(
            probe_day=day, state=state,
            billable_requests=client.billable if client else 0,
            request_limit=acct[0], request_count=acct[1],
            fixtures_ours=fixtures_ours, fixtures_matched=matched,
            rows_written=rows, note=redact(note)[:2000]))


def run_daily(db, client: Client, day: _dt.date, mapping: Dict[str, int],
              excluded: List[str], priced: List[str]) -> dict:
    from sqlalchemy import text

    from src.data.models import Match, OddsPapiProbe, OddsPapiProbeRun
    from src.data.database import create_tables_with_rls
    create_tables_with_rls(db.engine, tables=[
        OddsPapiProbe.__table__, OddsPapiProbeRun.__table__])
    with db.get_session() as s:
        ours = [{"id": r[0], "league": r[1], "match_date": r[2],
                 "flashscore_id": r[3], "home": r[4], "away": r[5]}
                for r in s.execute(text("""
                    SELECT m.id, m.league, m.match_date, m.flashscore_id,
                           ht.name, at.name
                    FROM matches m JOIN teams ht ON ht.id = m.home_team_id
                    JOIN teams at ON at.id = m.away_team_id
                    WHERE m.match_date >= :a AND m.match_date < :b
                      AND m.league NOT LIKE 'world/%%'"""),
                    {"a": _dt.datetime.combine(day, _dt.time()),
                     "b": _dt.datetime.combine(day, _dt.time())
                     + _dt.timedelta(days=1)})]
    leagues = sorted({m["league"] for m in ours})
    mapped = {lg: mapping[lg] for lg in leagues if lg in mapping}
    limit, count = client.account()
    tids = prioritise(mapped, excluded, priced, GROUP * (DAILY_CAP - 1))
    need = calls_needed(len(tids))
    if need == 0:
        _record(db, day, "NO_TOURNAMENTS", client, len(ours), 0, 0,
                f"leagues today {len(leagues)}, mapped {len(mapped)}",
                (limit, count))
        return {"state": "NO_TOURNAMENTS"}
    ok, why = monthly_guard(limit, count, day, need)
    if not ok:
        _record(db, day, "BUDGET_GUARD", client, len(ours), 0, 0, why,
                (limit, count))
        return {"state": "BUDGET_GUARD", "why": why}
    fx = client.fixtures(day) or []
    by_id = {f.get("fixtureId"): f for f in fx if isinstance(f, dict)}
    rows, matched_ids, methods = [], set(), {}
    for grp in groups(tids):
        for of in client.odds(grp) or []:
            meta = dict(by_id.get(of.get("fixtureId"), {}))
            meta.update({k: v for k, v in of.items() if v is not None})
            mid, how = match_fixture(meta, ours)
            methods[how] = methods.get(how, 0) + 1
            if mid:
                matched_ids.add(mid)
            try:
                st = _dt.datetime.fromisoformat(str(of.get("startTime"))
                                                .replace("Z", "+00:00")
                                                ).replace(tzinfo=None)
            except ValueError:
                st = None
            for p in parse_prices(of):
                ch = None
                if p["changed_at"]:
                    try:
                        ch = _dt.datetime.fromisoformat(
                            p["changed_at"].replace("Z", "+00:00")
                        ).replace(tzinfo=None)
                    except ValueError:
                        ch = None
                rows.append(OddsPapiProbe(
                    probe_day=day, op_fixture_id=str(of.get("fixtureId")),
                    tournament_id=of.get("tournamentId"), start_time=st,
                    match_id=mid, match_method=how, market=p["market"],
                    line=p["line"], outcome=p["outcome"], price=p["price"],
                    bookmaker_active=p["active"], changed_at=ch))
    with db.get_session() as s:
        s.add_all(rows)
    limit2, count2 = client.account()
    _record(db, day, "OK", client, len(ours), len(matched_ids), len(rows),
            f"tournaments {len(tids)}; methods {methods}", (limit2, count2))
    return {"state": "OK", "billable": client.billable, "rows": len(rows),
            "fixtures_ours": len(ours), "matched": len(matched_ids),
            "request_count": count2, "request_limit": limit2,
            "methods": methods}


def main(argv=None) -> int:
    install_log_redaction()
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", action="store_true")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--since", type=_dt.date.fromisoformat)
    ap.add_argument("--until", type=_dt.date.fromisoformat)
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:                                   # noqa: BLE001
        pass
    try:
        client = Client(os.environ.get("ODDS_PAPI_KEY", ""))
        if a.map:
            print(map_tournaments(client))
            return 0
        if a.report:
            import json

            from src.data.database import get_db
            from src.scrapers.theodds_scraper import LEAGUE_TO_THEODDS_SPORT
            from src.utils.config import Config
            cfg = Config("config/config.example.yaml")
            excluded = list(cfg.get("odds_api.excluded_leagues", []) or [])
            priced = [lg for lg in LEAGUE_TO_THEODDS_SPORT
                      if lg not in excluded]
            today = _dt.datetime.now(_dt.timezone.utc).date()
            r = report(get_db(), a.since or today, a.until or today,
                       excluded, priced)
            print(redact(json.dumps(r, indent=2, default=str)))
            return 0
        if a.daily:
            from src.data.database import get_db
            from src.scrapers.theodds_scraper import LEAGUE_TO_THEODDS_SPORT
            from src.utils.config import Config
            cfg = Config("config/config.example.yaml")
            excluded = list(cfg.get("odds_api.excluded_leagues", []) or [])
            priced = [lg for lg in LEAGUE_TO_THEODDS_SPORT
                      if lg not in excluded]
            r = run_daily(get_db(), client, _dt.datetime.now(
                _dt.timezone.utc).date(), load_mapping(), excluded, priced)
            print(redact(f"oddspapi probe: {r}"))
            return 0
        ap.error("choose --daily, --map or --report")
    except ProbeError as e:
        _record_failure(a, f"{redact(e)}")
        print(f"::warning title=OddsPapi pull::{redact(e)} -- the anchor "
              f"leagues are unpriced today; the card is otherwise unaffected")
    except Exception as e:                              # noqa: BLE001
        _record_failure(a, f"{type(e).__name__}: {redact(e)}")
        print(f"::warning title=OddsPapi pull::{type(e).__name__}: "
              f"{redact(e)} -- the anchor leagues are unpriced today; the "
              f"card is otherwise unaffected")
    return 0


def _record_failure(a, note: str) -> None:
    """A failed DAILY pull leaves a FAILED run row, so the picks step can
    name the degraded state rather than infer it from an absence. Never
    raises: a failure to record a failure must not become a second one."""
    if not getattr(a, "daily", False):
        return
    try:
        from src.data.database import get_db
        _record(get_db(), _dt.datetime.now(_dt.timezone.utc).date(),
                "FAILED", None, note=note)
    except Exception:                                   # noqa: BLE001
        pass


# ── THE REPORT: aggregates only, read from the database ─────────────────────
#
# OddsPapi's terms forbid redistributing their data, so the report carries
# counts, medians and percentiles -- never a price, never a fixture's odds.

POTENTIAL_P = 0.54
POTENTIAL_PRICE = 1.70
_OUR_SEL = {"home": "Home", "draw": "Draw", "away": "Away"}
_ORDER = {"1x2": ("home", "draw", "away"), "totals": ("over", "under"),
          "btts": ("yes", "no")}


def _q(values: List[float], q: float) -> Optional[float]:
    v = sorted(values)
    if not v:
        return None
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def shin_probs(prices: List[float]) -> Optional[List[float]]:
    """Pure. Shin probabilities from decimal PRICES (the estimator takes
    implied probabilities, 1/price -- passing prices was a real bug once)."""
    if not prices or any((x or 0) <= 1.0 for x in prices):
        return None
    from src.evaluation.devig import shin
    return shin([1.0 / x for x in prices])


def agreement(pairs: List[Tuple[List[float], List[float]]]) -> dict:
    """Pure. `pairs` = (oddspapi prices, reference prices) per market, same
    outcome order. Shin |dp| per outcome: n, median, p90, max."""
    d = []
    for a, b in pairs:
        pa, pb = shin_probs(a), shin_probs(b)
        if pa and pb and len(pa) == len(pb):
            d.extend(abs(x - y) for x, y in zip(pa, pb))
    return {"n": len(d), "median": _q(d, 0.5), "p90": _q(d, 0.9),
            "max": max(d) if d else None}


def coverage_split(ours: List[dict], matched: set, excluded: List[str],
                   priced: List[str]) -> dict:
    """Pure. Our fixtures and the matched share, three ways: leagues The Odds
    API prices, the excluded leagues, and leagues with no source."""
    out = {k: {"fixtures": 0, "matched": 0}
           for k in ("odds_api_priced", "excluded", "no_source")}
    for m in ours:
        k = ("excluded" if m["league"] in excluded else
             "odds_api_priced" if m["league"] in priced else "no_source")
        out[k]["fixtures"] += 1
        out[k]["matched"] += int(m["id"] in matched)
    return out


def potential(markets: List[dict]) -> dict:
    """Pure. ANCHOR-ONLY candidates in leagues The Odds API does not price:
    an outcome with Pinnacle Shin p >= 0.54 at a price >= 1.70. Not a pick,
    not a selection rule -- a count of what such a source could reach."""
    fixtures, outcomes = set(), 0
    for mk in markets:
        ps = shin_probs(mk["prices"])
        if not ps:
            continue
        for p, x in zip(ps, mk["prices"]):
            if p >= POTENTIAL_P and x >= POTENTIAL_PRICE:
                outcomes += 1
                fixtures.add(mk["match_id"])
    return {"fixtures": len(fixtures), "outcomes": outcomes,
            "label": "anchor-only"}


def report(db, since: _dt.date, until: _dt.date, excluded: List[str],
           priced: List[str]) -> dict:
    """Aggregates over [since, until] from `oddspapi_probe`,
    `oddspapi_probe_runs` and the stored Odds API Pinnacle prices."""
    from sqlalchemy import text
    a = _dt.datetime.combine(since, _dt.time())
    b = _dt.datetime.combine(until, _dt.time()) + _dt.timedelta(days=1)
    span = {"s": since, "u": until}
    with db.get_session() as s:
        runs = s.execute(text(
            "SELECT probe_day, state, billable_requests, request_count, "
            "request_limit, fixtures_ours, fixtures_matched "
            "FROM oddspapi_probe_runs "
            "WHERE probe_day >= :s AND probe_day <= :u "
            "ORDER BY recorded_at"), span).fetchall()
        rows = s.execute(text(
            "SELECT match_id, op_fixture_id, match_method, market, line, "
            "outcome, price, bookmaker_active, fetched_at "
            "FROM oddspapi_probe "
            "WHERE probe_day >= :s AND probe_day <= :u "
            "ORDER BY fetched_at"), span).fetchall()
        ours = [{"id": r[0], "league": r[1]} for r in s.execute(text(
            "SELECT id, league FROM matches "
            "WHERE match_date >= :a AND match_date < :b "
            "AND league NOT LIKE :w"), {"a": a, "b": b, "w": "world/%"})]
        ref = s.execute(text(
            "SELECT match_id, market_type, selection, odds_value, timestamp "
            "FROM odds WHERE bookmaker = :bk AND match_id IN ("
            "SELECT DISTINCT match_id FROM oddspapi_probe "
            "WHERE probe_day >= :s AND probe_day <= :u "
            "AND match_id IS NOT NULL)"),
            dict(span, bk="TheOddsAPI-pinnacle")).fetchall()
    league = {m["id"]: m["league"] for m in ours}
    latest, methods = {}, {}
    for mid, fid, how, mk, ln, oc, px, _active, at in rows:
        methods.setdefault(how, set()).add(fid)
        if mid is not None:
            latest[(mid, mk, ln or "", oc)] = (px, at)
    inactive = sum(1 for r in rows if r[7] is False)
    refd = {(m, mt, sel): (v, t) for m, mt, sel, v, t in ref}
    pairs, gaps = {"1x2": [], "totals": []}, []
    mids = {k[0] for k in latest}
    for mid in mids:
        o = [latest.get((mid, "1x2", "", oc)) for oc in _ORDER["1x2"]]
        r = [refd.get((mid, "1X2", _OUR_SEL[oc])) for oc in _ORDER["1x2"]]
        if all(o) and all(r):
            pairs["1x2"].append(([x[0] for x in o], [x[0] for x in r]))
            gaps.append(abs((o[0][1] - r[0][1]).total_seconds()) / 60)
        for ln in TOTAL_LINES:
            o = [latest.get((mid, "totals", ln, oc)) for oc in _ORDER["totals"]]
            r = [refd.get((mid, "over_under", f"{oc.title()} {ln}"))
                 for oc in _ORDER["totals"]]
            if all(o) and all(r):
                pairs["totals"].append(([x[0] for x in o], [x[0] for x in r]))
    by_market = {}
    for (mid, mk, ln, oc), (px, _at) in latest.items():
        if league.get(mid) in priced:
            continue
        by_market.setdefault((mid, mk, ln), {})[oc] = px
    markets = [{"match_id": k[0], "prices": [v[o] for o in _ORDER[k[1]]]}
               for k, v in by_market.items()
               if k[1] in _ORDER and all(o in v for o in _ORDER[k[1]])]
    last = runs[-1] if runs else None
    states = {}
    for r in runs:
        states[r[1]] = states.get(r[1], 0) + 1
    return {
        "window": f"{since}..{until}", "days_run": len(runs),
        "states": states,
        "matching": {"ours": sum(r[5] or 0 for r in runs),
                     "matched": sum(r[6] or 0 for r in runs),
                     "by_method": {k: len(v) for k, v in methods.items()}},
        "coverage": coverage_split(ours, mids, excluded, priced),
        "agreement": {k: agreement(v) for k, v in pairs.items()},
        "capture_gap_min_median": _q(gaps, 0.5),
        "bookmaker_inactive_rows": inactive,
        "potential": potential(markets),
        "budget": {"billable": sum(r[2] or 0 for r in runs),
                   "request_count": last[3] if last else None,
                   "request_limit": last[4] if last else None},
        "closing_line": "UNEVALUATED: historical-odds not yet collected",
    }


def map_tournaments(client: Client, ts=None) -> str:
    """ONE billable call. Writes `config/oddspapi_tournaments.yaml` with the
    tournament IDS of our configured leagues -- ids only, no OddsPapi data
    beyond the mapping -- and returns a summary with the unmatched."""
    import yaml

    from src.utils.config import Config
    cfg = Config("config/config.example.yaml")
    ours = list(cfg.get("scraping.flashscore_leagues", []) or [])
    for lg in cfg.get("odds_api.excluded_leagues", []) or []:
        if lg not in ours:
            ours.append(lg)
    ts = ts if ts is not None else (client.tournaments() or [])
    index = {}
    for t in ts:
        index.setdefault((t.get("categorySlug"), t.get("tournamentSlug")),
                         t.get("tournamentId"))
    mapping, unmatched = {}, []
    for lg in ours:
        country, slug = lg.split("/", 1)
        cands = [(country, slug)] + [
            (c, s) for (c, s) in ALIASES.get(lg, [])]
        tid = next((index[c] for c in cands if c in index), None)
        if tid is None:
            unmatched.append(lg)
        else:
            mapping[lg] = int(tid)
    MAPPING_FILE.write_text(yaml.safe_dump({
        "fetched": str(_dt.datetime.now(_dt.timezone.utc).date()),
        "source": "GET /v4/tournaments?sportId=10 (one call); ids only",
        "tournaments": dict(sorted(mapping.items()))}, sort_keys=False),
        encoding="utf-8")
    return (f"mapped {len(mapping)} of {len(ours)}; unmatched "
            f"{unmatched}; billable calls {client.billable}")


#: Our league key -> OddsPapi (categorySlug, tournamentSlug) candidates,
#: where the two naming schemes differ.
ALIASES: Dict[str, List[Tuple[str, str]]] = {
    "europe/champions-league": [("international-clubs",
                                 "uefa-champions-league")],
    "europe/europa-league": [("international-clubs", "uefa-europa-league")],
    # resolved 2026-12-02 from the one saved /v4/tournaments list
    "portugal/primeira-liga": [("portugal", "liga-portugal")],
    "belgium/jupiler-pro-league": [("belgium", "pro-league")],
    "turkey/super-lig": [("turkiye", "super-lig")],
    "romania/liga-1": [("romania", "superliga")],
    "bulgaria/efbet-league": [("bulgaria", "parva-liga")],
    "spain/laliga2": [("spain", "laliga-2")],
    "europe/europa-conference-league": [
        ("international-clubs", "uefa-conference-league"),
        ("international-clubs", "uefa-europa-conference-league")],
}


if __name__ == "__main__":
    raise SystemExit(main())
