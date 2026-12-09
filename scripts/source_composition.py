"""Price-source composition: never mix compositions silently. Stage 50 D.

    python -m scripts.source_composition [--cohort MODEL_VERSION]

For a cohort, per pick and shadow pick, which sources produced the
probability anchor and the taken price: the anchor's FEED (provider) and the
bookmaker set the taken median came from. Derived on the REPORTING side,
from the odds rows stored before the pick was made. From s5.25 (Stage 51
step 4) the picks run RECORDS both at pick time (`anchor_source`,
`taken_source`) and each day's price-source state (`pick_runs.price_sources`);
the record is read where it exists, and a pick made before it is derived.

* **Flags** a provider that STARTS or STOPS returning data within the cohort.
* **Splits** the cohort's figures by composition, so two compositions are
  never pooled without saying so.

Generic: a provider is whatever `cv.feed_of` (or a registered prefix) names,
so OddsPapi joins when the bundle adds it as an anchor.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

#: Bookmaker-name prefixes of providers that are not already a `cv` feed.
EXTRA_PROVIDERS = {"OddsPapi": "oddspapi"}


def provider_of(bookmaker: str) -> str:
    """Pure. The provider (feed) a bookmaker row came from."""
    for prefix, name in EXTRA_PROVIDERS.items():
        if (bookmaker or "").startswith(prefix):
            return name
    from src.betting import confident_value as cv
    return cv.feed_of(bookmaker or "")


def provider_events(daily: Dict[_dt.date, set]) -> List[dict]:
    """Pure. `daily`: {day: providers that returned data that day}. Every
    provider that STARTS (absent, then present) or STOPS (present, then
    absent) between consecutive cohort days. The first day only sets the
    baseline."""
    out = []
    days = sorted(daily)
    for prev, cur in zip(days, days[1:]):
        a, b = daily[prev], daily[cur]
        for p in sorted(b - a):
            out.append({"provider": p, "event": "started", "day": str(cur)})
        for p in sorted(a - b):
            out.append({"provider": p, "event": "stopped", "day": str(cur)})
    return out


def composition_key(anchor_feed: Optional[str], books: Iterable[str]) -> str:
    """Pure. A stable label: the anchor's provider and the providers of the
    taken price's bookmaker set."""
    provs = sorted({provider_of(b) for b in books})
    return f"anchor={anchor_feed or 'none'};taken={'+'.join(provs) or 'none'}"


def recorded_key(anchor: Optional[str], taken: Optional[str]
                 ) -> Optional[str]:
    """Pure. The label of a composition RECORDED at pick time, in
    `composition_key`'s form, or None when neither source was recorded."""
    if not anchor and not taken:
        return None
    return f"anchor={anchor or 'none'};taken={taken or 'none'}"


def degraded_days(runs: Iterable[Tuple]) -> Dict[str, str]:
    """Pure. `runs`: (pick_date, price_sources) in recorded order. The days
    whose LAST recorded state names a degraded price source."""
    last = {}
    for day, state in runs:
        if state:
            last[str(day)] = str(state)
    return {d: s for d, s in last.items() if "DEGRADED" in s}


def split_by_composition(rows: Sequence[dict]) -> Dict[str, dict]:
    """Pure. `rows`: {"composition", "won" (0/1 or None), "odds"}. Per
    composition: picks, settled, hits, hit rate, average odds, return."""
    acc: Dict[str, dict] = defaultdict(lambda: {"picks": 0, "settled": 0,
                                                "hits": 0, "odds_sum": 0.0,
                                                "ret_sum": 0.0})
    for r in rows:
        a = acc[r["composition"]]
        a["picks"] += 1
        if r.get("won") in (0, 1) and r.get("odds"):
            a["settled"] += 1
            a["hits"] += r["won"]
            a["odds_sum"] += r["odds"]
            a["ret_sum"] += r["won"] * r["odds"] - 1.0
    out = {}
    for k, a in acc.items():
        n = a["settled"]
        out[k] = {"picks": a["picks"], "settled": n,
                  "hit_rate": a["hits"] / n if n else None,
                  "avg_odds": a["odds_sum"] / n if n else None,
                  "return": a["ret_sum"] / n if n else None}
    return out


def mixed(split: Dict[str, dict]) -> bool:
    """Pure. More than one composition in the cohort."""
    return len([k for k, v in split.items() if v["picks"]]) > 1


# ── database side ───────────────────────────────────────────────────────────

def cohort_report(db, cohort: str) -> dict:
    from sqlalchemy import text

    from src.agent.betting_agent import FootballBettingAgent
    from src.betting import confident_value as cv
    grade = FootballBettingAgent._grade_selection
    # The recorded columns exist from the first s5.25 run; before it this
    # report still reads, deriving every composition.
    from sqlalchemy import inspect as _inspect
    insp = _inspect(db.engine)
    has = {t: {c["name"] for c in insp.get_columns(t)}
           for t in ("saved_picks", "shadow_picks", "pick_runs")}

    def _src(table):
        return ("x.anchor_source, x.taken_source"
                if "anchor_source" in has[table]
                else "CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR)")
    with db.get_session() as s:
        picks = s.execute(text(f"""
            SELECT 'pick', x.id, x.match_id, x.market, x.selection, x.odds,
                   x.created_at, x.pick_date, m.home_goals, m.away_goals,
                   {_src("saved_picks")}
            FROM saved_picks x JOIN matches m ON m.id = x.match_id
            WHERE x.model_version = :v AND x.disposition IS NULL
            UNION ALL
            SELECT 'shadow', x.id, x.match_id, x.market, x.selection, x.odds,
                   x.created_at, x.pick_date, m.home_goals, m.away_goals,
                   {_src("shadow_picks")}
            FROM shadow_picks x JOIN matches m ON m.id = x.match_id
            WHERE x.live_model_version = :v"""), {"v": cohort}).fetchall()
        runs = s.execute(text("""
            SELECT pick_date, price_sources FROM pick_runs
            WHERE model_version = :v ORDER BY recorded_at"""),
            {"v": cohort}).fetchall() if "price_sources" in \
            has["pick_runs"] else []
        mids = sorted({p[2] for p in picks})
        odds = s.execute(text("""
            SELECT match_id, bookmaker, market_type, selection, odds_value,
                   timestamp FROM odds
            WHERE match_id = ANY(:ids) AND odds_value > 1.0
              AND timestamp IS NOT NULL"""), {"ids": mids}).fetchall() \
            if mids else []
    by_match = defaultdict(list)
    for mid, bm, mt, sel, v, ts in odds:
        by_match[mid].append((bm, mt, sel, v, ts))
    daily: Dict[_dt.date, set] = defaultdict(set)
    rows = {"pick": [], "shadow": []}
    for (kind, pid, mid, market, sel, price, created, pday, hg, ag,
         rec_anchor, rec_taken) in picks:
        pre = [r for r in by_match.get(mid, ()) if r[4] < created]
        for r in pre:
            if r[4].date() == created.date():
                daily[pday].add(provider_of(r[0]))
        key = recorded_key(rec_anchor, rec_taken)
        # OddsPapi's rows are never in `odds`, so its presence is read from
        # the record.
        daily[pday].update(p for p in (rec_anchor, *(rec_taken or "")
                                       .split("+")) if p)
        sets, _ref = cv.build_sets(pre)
        slots = cv.slots(sets)
        feed, books = None, []
        for (mk, _ln, _sd), sl in slots.items():
            if mk == ("1X2" if market == "1X2" else "over_under") \
                    or market.lower().startswith(mk.lower()):
                feed, books = sl["feed"], list(sl["prices_by_book"])
                break
        won = None
        if hg is not None and ag is not None:
            res = grade(sel, int(hg), int(ag))
            won = 1 if res == "win" else (0 if res == "loss" else None)
        rows[kind].append({"composition": key or composition_key(feed, books),
                           "won": won, "odds": price})
    split = {k: split_by_composition(v) for k, v in rows.items()}
    return {"cohort": cohort, "provider_events": provider_events(daily),
            "degraded_days": degraded_days(runs),
            "split": split, "mixed": {k: mixed(v) for k, v in split.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=None)
    a = ap.parse_args(argv)
    from scripts.sharp_anchor import _load_env
    _load_env()                          # reads .env and .env.local
    from src.data.database import get_db
    from src.models.model_version import model_version
    from src.utils.config import Config
    cohort = a.cohort or model_version(Config("config/config.example.yaml"))
    rep = cohort_report(get_db(), cohort)
    for ev in rep["provider_events"]:
        print(f"::warning title=price source changed within the cohort::"
              f"{ev['provider']} {ev['event']} on {ev['day']} ({cohort})")
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
