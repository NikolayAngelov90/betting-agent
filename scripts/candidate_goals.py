"""Both teams to score and O/U 1.5 from OddsPapi: the candidate's measurement.

    python -m scripts.candidate_goals --collect [--day YYYY-MM-DD]
    python -m scripts.candidate_goals --close
    python -m scripts.candidate_goals --progress

Registered in docs/btts-ou15-candidate-registration.md (36595ce), before the
first row. Runs AFTER the card (.github/workflows/candidate-goals.yml) and
writes only `candidate_goals_picks`, a private table. Nothing in the picks
path reads it, it is never sent, and the selection harness never hashes it.

THIS REPOSITORY'S LOGS ARE PUBLIC, and OddsPapi's prices may never be passed
on. So this prints counts and the checks' aggregate states only, never a
price. Exit 0 always: a measurement failure is a warning, never a red run.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import time
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils.redact import install_log_redaction, redact

MARKETS = {                       # ours: (probe market, line, our order, ids)
    "btts": ("btts", "", ("yes", "no"), ("BTTS Yes", "BTTS No"),
             "104", ("104", "105")),
    "ou15": ("totals", "1.5", ("over", "under"),
             ("Over 1.5 Goals", "Under 1.5 Goals"), "108", ("108", "109")),
}
#: Other feeds' stored sets that mean the slot is already anchored.
OTHER_ANCHORS = ("Pinnacle", "TheOddsAPI-pinnacle")
OTHER_SETS = {"btts": ("btts", ("Yes", "No")),
              "ou15": ("over_under", ("Over 1.5", "Under 1.5"))}
VALIDATION_FROM = _dt.date(2026, 12, 10)       # the post-447375a parser
TARGETS = {"validation": 400, "shadow": 100, "timing": 100}
SLOPE_HALF_WIDTH, TIMING_MEDIAN = 0.3, 0.03
ONE_PULL = _dt.timedelta(seconds=120)


# ── pure ─────────────────────────────────────────────────────────────────

def one_pull(rows: Sequence[Tuple], before) -> Dict[str, float]:
    """`rows` = (outcome, price, fetched_at, op_fixture, active). The latest
    pull at or before `before`: one OddsPapi fixture, one fetch, every leg
    active; {} otherwise -- a suspended leg is never replaced by an older
    pull."""
    rows = sorted((r for r in rows if r[2] <= before), key=lambda r: r[2])
    if not rows:
        return {}
    last_at, fixture = rows[-1][2], rows[-1][3]
    legs = {}
    for outcome, price, at, fx, active in rows:
        if fx == fixture and last_at - at <= ONE_PULL:
            legs[outcome] = (price, active)
    if any(not a or not p or p <= 1.0 for p, a in legs.values()):
        return {}
    return {k: float(p) for k, (p, _a) in legs.items()}


def would_be(candidates: List[dict], live_p: Optional[float], p_min: float,
             floor: float) -> Tuple[Optional[dict], str]:
    """The fixture's would-be pick and why. `candidates` = legs with `p` and
    `price`. Returns (leg, "PICK") or (None, reason)."""
    ok = [c for c in candidates if c["price"] >= floor and c["p"] >= p_min]
    if not ok:
        return None, "NONE_QUALIFIED"
    best = max(ok, key=lambda c: c["p"])
    if live_p is not None and live_p >= best["p"]:
        return None, "BEATEN_BY_LIVE_PICK"
    return best, "PICK"


def check_state(n: int, target: int, passed: Optional[bool]) -> str:
    """COLLECTING below the target, whatever the figures say."""
    if n < target:
        return "COLLECTING"
    return "PASS" if passed else "FAIL"


def won(selection: str, hg: int, ag: int) -> int:
    return {"BTTS Yes": int(hg > 0 and ag > 0),
            "BTTS No": int(not (hg > 0 and ag > 0)),
            "Over 1.5 Goals": int(hg + ag >= 2),
            "Under 1.5 Goals": int(hg + ag < 2)}[selection]


# ── Stage 53 §4's validation tests, carried here unchanged ───────────────
# The goals-track study is archived on its unmerged branch; the candidate
# keeps only the pure tests it is registered on.

MIN_FIXTURES = 100
OU15_TOL, BTTS_TOL, SHARE_CONSISTENT = 0.05, 0.07, 0.90
OVERROUND_BAND, SHARE_IN_BAND = (0.015, 0.075), 0.95


def poisson_tail(lam: float, k: int) -> float:
    """P(X >= k) for X ~ Poisson(lam)."""
    return 1.0 - sum(math.exp(-lam) * lam ** i / math.factorial(i)
                     for i in range(k))


def implied_total(p_over25: float) -> float:
    """The Poisson total λ_T with P(T >= 3) = p_over25 (bisection)."""
    lo, hi = 0.01, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if poisson_tail(mid, 3) < p_over25:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def skellam_diff(lh: float, la: float, n: int = 12) -> float:
    """P(home > away) − P(away > home) under independent Poisson."""
    ph = [math.exp(-lh) * lh ** i / math.factorial(i) for i in range(n)]
    pa = [math.exp(-la) * la ** j / math.factorial(j) for j in range(n)]
    return sum(ph[i] * pa[j] * ((i > j) - (j > i))
               for i in range(n) for j in range(n))


def split_total(total: float, target_diff: float) -> Tuple[float, float]:
    """λ_home + λ_away = total with the Skellam difference = target_diff."""
    lo, hi = 0.0005, 0.9995
    for _ in range(60):
        mid = (lo + hi) / 2
        if skellam_diff(total * mid, total * (1 - mid)) < target_diff:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2
    return total * s, total * (1 - s)


def overround(prices: Sequence[float]) -> float:
    return sum(1.0 / p for p in prices) - 1.0


def poisson_binomial_interval(ps: Sequence[float], draws: int = 100_000,
                              seed: int = 20261211) -> Tuple[int, int]:
    import numpy as np
    rng = np.random.default_rng(seed)
    hits = (rng.random((draws, len(ps))) < np.asarray(ps)).sum(1)
    return int(np.percentile(hits, 2.5)), int(np.percentile(hits, 97.5))


def calibration_slope(ps: Sequence[float], ys: Sequence[int]
                      ) -> Tuple[float, Tuple[float, float]]:
    """Logistic regression of the outcome on logit(p): slope and its 95%
    Wald interval."""
    import numpy as np
    x = np.log(np.asarray(ps) / (1 - np.asarray(ps)))
    b, ci = glm_fit(np.c_[np.ones(len(x)), x], ys, "binomial")
    return float(b[1]), (float(ci[1][0]), float(ci[1][1]))


def glm_fit(X, y, family: str, offset=None, iters: int = 50):
    """Binomial (logit) or Poisson (log) regression by IRLS: coefficients
    and their Wald 95% intervals. Here so the study needs no statsmodels."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b + off
        if family == "binomial":
            mu = 1 / (1 + np.exp(-eta))
            w = np.clip(mu * (1 - mu), 1e-10, None)
        else:
            mu = np.exp(eta)
            w = np.clip(mu, 1e-10, None)
        z = eta - off + (y - mu) / w
        xtw = X.T * w
        new = np.linalg.solve(xtw @ X, xtw @ z)
        if np.max(np.abs(new - b)) < 1e-10:
            b = new
            break
        b = new
    eta = X @ b + off
    w = (lambda m: m * (1 - m))(1 / (1 + np.exp(-eta))) if family == "binomial" \
        else np.exp(eta)
    se = np.sqrt(np.diag(np.linalg.inv((X.T * w) @ X)))
    return b, np.c_[b - 1.96 * se, b + 1.96 * se]


def decide(recs: Dict[str, dict]) -> dict:
    from scripts.oddspapi_probe import shin_probs
    out = {}
    for name in ("btts", "ou15"):
        ps, ys, over, cons = [], [], [], []
        for r in recs.values():
            if name not in r:
                continue
            pr = r[name]
            p = shin_probs(pr)
            if not p:
                continue
            total = r["hg"] + r["ag"]
            y = (int(r["hg"] > 0 and r["ag"] > 0) if name == "btts"
                 else int(total >= 2))
            ps.append(p[0])
            ys.append(y)
            over.append(overround(pr))
            if "ou25" in r and shin_probs(r["ou25"]):
                lam = implied_total(shin_probs(r["ou25"])[0])
                if name == "ou15":
                    cons.append(abs(poisson_tail(lam, 2) - p[0]))
                elif "1x2" in r and shin_probs(r["1x2"]):
                    q = shin_probs(r["1x2"])
                    lh, la = split_total(lam, q[0] - q[2])
                    implied = (1 - math.exp(-lh)) * (1 - math.exp(-la))
                    cons.append(abs(implied - p[0]))
        n = len(ps)
        res = {"fixtures": n}
        if n < MIN_FIXTURES:
            res.update(verdict="NOT EVALUABLE", why=f"{n} < {MIN_FIXTURES}")
            out[name] = res
            continue
        lo, hi = poisson_binomial_interval(ps)
        slope, (slo, shi) = calibration_slope(ps, ys)
        tol = OU15_TOL if name == "ou15" else BTTS_TOL
        share_c = (sum(c <= tol for c in cons) / len(cons)) if cons else None
        share_b = sum(OVERROUND_BAND[0] <= o <= OVERROUND_BAND[1]
                      for o in over) / n
        a = lo <= sum(ys) <= hi and slo <= 1.0 <= shi
        b = share_c is not None and share_c >= SHARE_CONSISTENT
        c = share_b >= SHARE_IN_BAND
        res.update(
            realised=sum(ys), predicted=round(sum(ps), 1),
            interval_95=[lo, hi], slope=round(slope, 3),
            slope_ci95=[round(slo, 3), round(shi, 3)],
            consistent_share=None if share_c is None else round(share_c, 3),
            consistency_n=len(cons), overround_in_band=round(share_b, 3),
            a_calibration=a, b_consistency=b, c_overround=c,
            verdict="ELIGIBLE" if a and b and c else "NOT ELIGIBLE")
        out[name] = res
    return out



# ── collect ──────────────────────────────────────────────────────────────

def collect(db, cfg, day: _dt.date) -> dict:
    from sqlalchemy import text

    from scripts.oddspapi_probe import shin_probs
    from src.data.database import create_tables_with_rls
    from src.data.models import CandidateGoalsPick
    from src.models.model_version import model_version
    create_tables_with_rls(db.engine, tables=[CandidateGoalsPick.__table__])
    configured = list(cfg.get("scraping.flashscore_leagues", []) or [])
    p_min = float(cfg.get("betting.confident_value.p_min", 0.54))
    floor = float(cfg.get("betting.confident_value.min_price", 1.70))
    counts: Dict[str, int] = {}
    with db.get_session() as s:
        run = s.execute(text("""
            SELECT recorded_at FROM pick_runs
            WHERE pick_date = :d AND outcome <> 'ALREADY_RAN_TODAY'
            ORDER BY recorded_at DESC LIMIT 1"""), {"d": day}).fetchone()
        if run is None:
            return {"state": "NO_PICKS_RUN", "day": str(day)}
        run_at = run[0]
        probe = s.execute(text("""
            SELECT p.match_id, p.market, p.line, p.outcome, p.price,
                   p.fetched_at, p.op_fixture_id, p.bookmaker_active,
                   m.match_date
            FROM oddspapi_probe p JOIN matches m ON m.id = p.match_id
            WHERE p.probe_day = :d AND m.league = ANY(:c)
              AND m.match_date > :r
              AND (p.market = 'btts' OR (p.market = 'totals' AND p.line = '1.5'))
        """), {"d": day, "c": configured, "r": run_at}).fetchall()
        mids = sorted({r[0] for r in probe})
        anchored = set()
        for mid, mt, sel in s.execute(text("""
                SELECT match_id, market_type, selection FROM odds
                WHERE match_id = ANY(:ids) AND bookmaker = ANY(:b)
                  AND timestamp <= :r AND odds_value > 1.0"""),
                {"ids": mids, "b": list(OTHER_ANCHORS), "r": run_at}):
            anchored.add((mid, mt, sel))
        live = {mid: p for mid, p in s.execute(text("""
            SELECT match_id, MAX(predicted_probability) FROM saved_picks
            WHERE pick_date = :d AND disposition IS NULL
            GROUP BY match_id"""), {"d": day})}
        existing = {mid for (mid,) in s.execute(text(
            "SELECT match_id FROM candidate_goals_picks WHERE pick_date = :d"),
            {"d": day})}
    by_fixture: Dict[int, dict] = {}
    for mid, mk, ln, oc, pr, at, fx, act, ko in probe:
        f = by_fixture.setdefault(mid, {"kickoff": ko, "rows": {}})
        name = "btts" if mk == "btts" else "ou15"
        f["rows"].setdefault(name, []).append((oc, pr, at, fx, act))
    version = model_version(cfg)
    rows = []
    for mid, f in sorted(by_fixture.items()):
        if mid in existing:
            counts["already_stored"] = counts.get("already_stored", 0) + 1
            continue
        cands = []
        for name, (_pm, _ln, order, sels, _m, _o) in MARKETS.items():
            mt, keys = OTHER_SETS[name]
            if all((mid, mt, k) in anchored for k in keys):
                counts[f"{name}_anchored_by_another_feed"] = \
                    counts.get(f"{name}_anchored_by_another_feed", 0) + 1
                continue
            pull = one_pull(f["rows"].get(name, []), run_at)
            prices = [pull.get(o) for o in order]
            if not all(prices):
                continue
            ps = shin_probs(prices)
            if not ps:
                continue
            at = max(r[2] for r in f["rows"][name] if r[2] <= run_at)
            for sel, p, price in zip(sels, ps, prices):
                cands.append({"market": name, "sel": sel, "p": p,
                              "price": price, "at": at})
        leg, why = would_be(cands, live.get(mid), p_min, floor)
        counts[why] = counts.get(why, 0) + 1
        if leg:
            rows.append(CandidateGoalsPick(
                pick_date=day, match_id=mid, market=leg["market"],
                selection=leg["sel"], probability=float(leg["p"]),
                price=float(leg["price"]), pulled_at=leg["at"],
                kickoff=f["kickoff"], model_version=version,
                live_pick_probability=(float(live[mid]) if mid in live
                                       else None)))
    if rows:
        with db.get_session() as s:
            s.add_all(rows)
            s.commit()
    return {"state": "OK", "day": str(day), "fixtures": len(by_fixture),
            **counts}


# ── close ────────────────────────────────────────────────────────────────

def close(db, client) -> dict:
    from sqlalchemy import text

    from scripts.oddspapi_closing import BOOKMAKER, closing_entry
    from scripts.oddspapi_probe import shin_probs
    with db.get_session() as s:
        todo = s.execute(text("""
            SELECT c.id, c.market, c.selection, c.kickoff,
                   (SELECT p.op_fixture_id FROM oddspapi_probe p
                     WHERE p.match_id = c.match_id
                     ORDER BY p.fetched_at DESC LIMIT 1)
            FROM candidate_goals_picks c JOIN matches m ON m.id = c.match_id
            WHERE c.closing_state IS NULL AND m.home_goals IS NOT NULL"""
        )).fetchall()
    counts: Dict[str, int] = {"to_close": len(todo)}
    last = 0.0
    for cid, market, sel, ko, fid in todo:
        state, price, at, prob = "NO_FIXTURE", None, None, None
        if fid:
            wait = 5.5 - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.monotonic()
            try:
                h = client._get("/historical-odds",
                                {"fixtureId": fid, "bookmakers": BOOKMAKER},
                                billable=False)
            except Exception as e:                      # noqa: BLE001
                msg = redact(str(e))
                counts["refused"] = counts.get("refused", 0) + 1
                if "429" in msg or "LIMIT" in msg.upper():
                    break                    # the rest wait for the next run
                continue
            _pm, _ln, _order, sels, market_id, outs = MARKETS[market]
            oid = outs[sels.index(sel)]
            mk = ((h.get("bookmakers") or {}).get(BOOKMAKER) or {}).get(
                "markets") or {}
            ent = ((((mk.get(market_id) or {}).get("outcomes") or {})
                    .get(oid) or {}).get("players") or {}).get("0") or []
            other = outs[1 - sels.index(sel)]
            ent2 = ((((mk.get(market_id) or {}).get("outcomes") or {})
                     .get(other) or {}).get("players") or {}).get("0") or []
            c1, c2 = closing_entry(ent, ko), closing_entry(ent2, ko)
            if c1 and c2:
                state, price, at = "FOUND", c1["price"], c1["at"]
                pair = shin_probs([c1["price"], c2["price"]])
                prob = pair[0] if pair else None
            else:
                state = "NONE"
        with db.get_session() as s:
            s.execute(text("""
                UPDATE candidate_goals_picks SET closing_state = :st,
                       closing_price = :p, closing_at = :a,
                       closing_probability = :q WHERE id = :i"""),
                {"st": state, "p": price, "a": at,
                 "q": prob if state == "FOUND" else None, "i": cid})
            s.commit()
        counts[state] = counts.get(state, 0) + 1
    return counts


# ── progress (aggregates only) ───────────────────────────────────────────

def validation_records(db) -> Dict[str, dict]:
    """Check 1's population, in Stage 53 §4's record shape: per settled fixture
    the day's latest pull before kickoff for 1X2, BTTS, O/U 1.5 and 2.5."""
    from sqlalchemy import text
    with db.get_session() as s:
        rows = s.execute(text("""
            SELECT p.match_id, p.market, p.line, p.outcome, p.price,
                   p.fetched_at, p.op_fixture_id, p.bookmaker_active,
                   m.match_date, m.home_goals, m.away_goals
            FROM oddspapi_probe p JOIN matches m ON m.id = p.match_id
            WHERE p.probe_day >= :f AND m.home_goals IS NOT NULL
              AND m.away_goals IS NOT NULL"""),
            {"f": VALIDATION_FROM}).fetchall()
    order = {"1x2": ("home", "draw", "away"), "btts": ("yes", "no"),
             "ou15": ("over", "under"), "ou25": ("over", "under")}
    grouped: Dict[int, dict] = {}
    for mid, mk, ln, oc, pr, at, fx, act, ko, hg, ag in rows:
        name = ("1x2" if mk == "1x2" else "btts" if mk == "btts" else
                "ou15" if (mk, ln) == ("totals", "1.5") else
                "ou25" if (mk, ln) == ("totals", "2.5") else None)
        if not name:
            continue
        g = grouped.setdefault(mid, {"hg": int(hg), "ag": int(ag), "ko": ko,
                                     "rows": {}})
        g["rows"].setdefault(name, []).append((oc, pr, at, fx, act))
    out = {}
    for mid, g in grouped.items():
        rec = {"hg": g["hg"], "ag": g["ag"]}
        for name, rws in g["rows"].items():
            pull = one_pull(rws, g["ko"])
            prices = [pull.get(o) for o in order[name]]
            if all(prices):
                rec[name] = prices
        out[str(mid)] = rec
    return out


def progress(db) -> dict:
    """The four checks' states. Aggregates only."""
    from sqlalchemy import text

    out = {"registration": "36595ce"}
    v = decide(validation_records(db))
    out["1_validation"] = {}
    for name in ("btts", "ou15"):
        r = v.get(name, {})
        n = r.get("fixtures", 0)
        lo_hi = r.get("slope_ci95")
        narrow = (lo_hi is not None and r.get("slope") is not None
                  and max(r["slope"] - lo_hi[0], lo_hi[1] - r["slope"])
                  <= SLOPE_HALF_WIDTH)
        out["1_validation"][name] = {
            "n": n, "target": TARGETS["validation"],
            "state": check_state(n, TARGETS["validation"],
                                 r.get("verdict") == "ELIGIBLE" and narrow),
            "a_calibration": r.get("a_calibration"),
            "b_consistency": r.get("b_consistency"),
            "c_overround": r.get("c_overround"),
            "slope_narrow_enough": narrow if lo_hi else None}
    with db.get_session() as s:
        picks = s.execute(text("""
            SELECT c.selection, c.probability, c.closing_probability,
                   m.home_goals, m.away_goals
            FROM candidate_goals_picks c JOIN matches m ON m.id = c.match_id
        """)).fetchall() if "candidate_goals_picks" in _tables(db) else []
    settled = [r for r in picks if r[3] is not None and r[4] is not None]
    hits = sum(won(r[0], int(r[3]), int(r[4])) for r in settled)
    shadow = {"stored": len(picks), "n": len(settled),
              "target": TARGETS["shadow"]}
    if len(settled) >= TARGETS["shadow"]:
        lo, hi = poisson_binomial_interval([r[1] for r in settled])
        shadow.update(hits=hits, interval_95=[lo, hi],
                      predicted=round(sum(r[1] for r in settled), 1))
        shadow["state"] = check_state(len(settled), TARGETS["shadow"],
                                      lo <= hits <= hi)
    else:
        shadow["state"] = "COLLECTING"
    out["2_shadow"] = shadow
    dps = [abs(r[1] - r[2]) for r in settled if r[2] is not None]
    timing = {"n": len(dps), "target": TARGETS["timing"]}
    if len(dps) >= TARGETS["timing"]:
        timing["median_abs_dp"] = round(median(dps), 4)
    timing["state"] = check_state(len(dps), TARGETS["timing"],
                                  bool(dps) and median(dps) <= TIMING_MEDIAN)
    out["3_timing"] = timing
    out["4_client_text_guard"] = {
        "state": "AT_IMPLEMENTATION",
        "why": "the guard is written with the code that ships the markets"}
    return out


def _tables(db) -> set:
    from sqlalchemy import inspect
    return set(inspect(db.engine).get_table_names())


def main(argv=None) -> int:
    install_log_redaction()
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--close", action="store_true")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--day", type=_dt.date.fromisoformat)
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv               # reads .env
        load_dotenv()
        load_dotenv(".env.local")
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import os

        from src.data.database import get_db
        from src.utils.config import Config
        db = get_db()
        cfg = Config("config/config.example.yaml")
        if a.collect:
            day = a.day or _dt.datetime.now(_dt.timezone.utc).date()
            print("collect:", json.dumps(collect(db, cfg, day)))
        if a.close:
            from scripts.oddspapi_probe import Client
            print("close:", json.dumps(close(
                db, Client(os.environ.get("ODDS_PAPI_KEY", "")))))
        if a.progress:
            print("progress:", json.dumps(progress(db), default=str))
    except Exception as e:                              # noqa: BLE001
        # RED, not a warning: a measurement that silently stops collecting
        # would report COLLECTING for ever. This workflow is not the card's,
        # so its red costs the card nothing.
        print(f"::error title=Candidate measurement::{type(e).__name__}: "
              f"{redact(e)} -- measurement only; the card is unaffected")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
