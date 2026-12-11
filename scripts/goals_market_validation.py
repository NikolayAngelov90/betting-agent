"""OddsPapi's both-teams-to-score and O/U 1.5 prices: the Stage 53 §4 validation.

    python -m scripts.goals_market_validation --collect PRIVATE_DIR
    python -m scripts.goals_market_validation --decide PRIVATE_DIR

Registered in docs/goals-track-registration.md §4 (53f452b), before any
result. `--collect` rebuilds each settled probe fixture's Pinnacle prices from
the free `/v4/historical-odds` (5 s apart; the first quota refusal stops it)
at the probe's own fetch time, and writes them to a PRIVATE folder, never the
repository: OddsPapi's prices are never published. `--decide` prints
aggregates only.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

from src.utils.redact import install_log_redaction, redact

MARKETS = {                  # marketId: (name, outcome ids in our order)
    "101": ("1x2", ("101", "102", "103")),
    "104": ("btts", ("104", "105")),
    "108": ("ou15", ("108", "109")),
    "1010": ("ou25", ("1010", "1011")),
}
MIN_FIXTURES = 100
OU15_TOL, BTTS_TOL, SHARE_CONSISTENT = 0.05, 0.07, 0.90
OVERROUND_BAND, SHARE_IN_BAND = (0.015, 0.075), 0.95


# ── pure ─────────────────────────────────────────────────────────────────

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
    from scripts.goals_track_study import glm_fit
    x = np.log(np.asarray(ps) / (1 - np.asarray(ps)))
    b, ci = glm_fit(np.c_[np.ones(len(x)), x], ys, "binomial")
    return float(b[1]), (float(ci[1][0]), float(ci[1][1]))


def entry_at(entries: List[dict], at) -> Optional[float]:
    """The last ACTIVE price created at or before `at` (naive UTC)."""
    from scripts.oddspapi_closing import closing_entry
    e = closing_entry(entries, at)
    return e["price"] if e else None


# ── collect (network) ────────────────────────────────────────────────────

def collect(out: pathlib.Path) -> dict:
    import os
    from sqlalchemy import text

    from scripts.oddspapi_closing import BOOKMAKER
    from scripts.oddspapi_probe import Client
    from src.data.database import get_db
    with get_db().get_session() as s:
        rows = s.execute(text("""
            SELECT p.match_id, MIN(p.op_fixture_id), MIN(p.fetched_at),
                   m.home_goals, m.away_goals
            FROM oddspapi_probe p JOIN matches m ON m.id = p.match_id
            WHERE p.match_id IS NOT NULL AND m.home_goals IS NOT NULL
              AND m.away_goals IS NOT NULL
            GROUP BY p.match_id, m.home_goals, m.away_goals""")).fetchall()
    client = Client(os.environ.get("ODDS_PAPI_KEY", ""))
    got, counts = {}, {"settled_probe_fixtures": len(rows)}
    last, stop = 0.0, False
    for mid, fid, at, hg, ag in rows:
        h = None
        for attempt in range(4):
            wait = 5.5 - (time.monotonic() - last)  # the endpoint's own spacing
            if wait > 0:
                time.sleep(wait)
            last = time.monotonic()
            try:
                h = client._get("/historical-odds",
                                {"fixtureId": fid, "bookmakers": BOOKMAKER},
                                billable=False)
                break
            except Exception as e:                      # noqa: BLE001
                msg = redact(str(e))
                if "RATE_LIMITED" in msg and attempt < 3:
                    counts["throttled_retries"] = counts.get(
                        "throttled_retries", 0) + 1
                    time.sleep(30)
                    continue
                counts["refused"] = counts.get("refused", 0) + 1
                if "429" in msg or "LIMIT" in msg.upper():
                    counts["stopped"] = msg[:120]
                    stop = True
                break
        if stop:
            break
        if h is None:
            continue
        mk = ((h.get("bookmakers") or {}).get(BOOKMAKER) or {}).get(
            "markets") or {}
        rec = {"hg": int(hg), "ag": int(ag)}
        for market_id, (name, outs) in MARKETS.items():
            prices = [entry_at(((((mk.get(market_id) or {}).get("outcomes")
                                  or {}).get(o) or {}).get("players") or {})
                               .get("0") or [], at) for o in outs]
            if all(prices):
                rec[name] = prices
        got[str(mid)] = rec
    out.mkdir(parents=True, exist_ok=True)
    (out / "goals-market-validation-prices.json").write_text(
        json.dumps(got), encoding="utf-8")
    counts["fixtures_read"] = len(got)
    return counts


# ── decide (aggregates only) ─────────────────────────────────────────────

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


def main(argv=None) -> int:
    install_log_redaction()
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect")
    ap.add_argument("--decide")
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
        load_dotenv(".env.local")
    except Exception:                                   # noqa: BLE001
        pass
    if a.collect:
        print(json.dumps(collect(pathlib.Path(a.collect)), indent=1))
    if a.decide:
        recs = json.loads((pathlib.Path(a.decide) /
                           "goals-market-validation-prices.json")
                          .read_text(encoding="utf-8"))
        print(json.dumps(decide(recs), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
