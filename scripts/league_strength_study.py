"""League strength in cross-league matches, run as registered. Stage 50 B2.

REGISTERED BEFORE ANY RESULT, in docs/league-strength-study-registration.md
(commit b336ad4). Components, populations, seasons, candidates, metrics, the
decision rule and the guards are fixed there.

    python -m scripts.league_strength_study --out results.json

Read-only. Results rest partly on provider prices (E-c, P-c), so they go to
the private reports folder, never to the repository.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

REGISTRATION_COMMIT = "b336ad4"
#: Stage 51 0a: the combination E-a + E-b + P-b (E-ab, P-ab), registered in
#: docs/league-strength-combination-registration.md before any result.
COMBINATION_REGISTRATION = "a01f0f9"
#: The Stage 50 cut, kept so the populations are identical.
STREAM_UNTIL = _dt.date(2026, 12, 8)
#: The held-out backtest window for the live-effect step (registration §5).
BACKTEST_FROM, BACKTEST_UNTIL = _dt.date(2026, 9, 1), _dt.date(2026, 11, 30)
K, HA, BASE, REG = 32.0, 65.0, 1500.0, 0.33
ETA_N0, RIDGE_LAMBDA, EC_MIN = 20.0, 20.0, 30
TEST_SEASONS = (2023, 2024, 2025, 2026)
CAL_LEAGUES = {"sweden/allsvenskan", "norway/eliteserien",
               "finland/veikkausliiga"}
UEFA = ("europe/champions-league", "europe/europa-league",
        "europe/europa-conference-league")
BOOT, SEED, CLIP = 4000, 20261209, 1e-6


# ═══════════════════════════ pure helpers ══════════════════════════════════

def season_of(d: _dt.date) -> int:
    return d.year if d.month >= 7 else d.year - 1


def expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def elo_probs(r_home: float, r_away: float) -> List[float]:
    """The deployed Elo's 1X2 (home advantage added to the home rating)."""
    h, a = r_home + HA, r_away
    diff = h - a
    e = expected(h, a)
    draw = max(0.15, 0.28 - abs(diff) / 2000.0)
    rem = 1.0 - draw
    return [rem * e, draw, rem * (1.0 - e)]


def actual_and_mult(hg: int, ag: int) -> Tuple[float, float]:
    act = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
    return act, math.log(max(abs(hg - ag), 1) + 1)


def ll_rps(p: List[float], winner: int) -> Tuple[float, float]:
    y = [1.0 if i == winner else 0.0 for i in range(3)]
    ll = -math.log(max(p[winner], CLIP))
    c1 = p[0] - y[0]
    c2 = p[0] + p[1] - y[0] - y[1]
    return ll, (c1 * c1 + c2 * c2) / 2.0


def ridge_offsets(rows: List[Tuple[str, str, float]],
                  lam: float = RIDGE_LAMBDA) -> Dict[str, float]:
    """Pure. o minimising sum (r - (o_h - o_a))^2 + lam * sum o^2."""
    leagues = sorted({x for r in rows for x in r[:2]})
    if not leagues:
        return {}
    idx = {l: i for i, l in enumerate(leagues)}
    A = np.zeros((len(rows), len(leagues)))
    y = np.zeros(len(rows))
    for k, (lh, la, r) in enumerate(rows):
        A[k, idx[lh]] += 1.0
        A[k, idx[la]] -= 1.0
        y[k] = r
    o = np.linalg.solve(A.T @ A + lam * np.eye(len(leagues)), A.T @ y)
    return {l: float(o[i]) for l, i in idx.items()}


def boot(vals: List[float], draws: int = BOOT, seed: int = SEED):
    if not vals:
        return None, [None, None]
    v = np.asarray(vals)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(1)
    return float(v.mean()), [float(np.percentile(m, 2.5)),
                             float(np.percentile(m, 97.5))]


# ═══════════════════════════ the Elo pass ══════════════════════════════════

def domestic(counts: Dict[str, int]) -> Optional[str]:
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] \
        if counts else None


def is_domestic_league(lg: str) -> bool:
    return bool(lg) and not lg.startswith(("europe/", "world/", "other/"))


def elo_pass(matches, configured: set, m0a: Dict[int, List[float]]):
    """E0, E-a, E-b and E-c together, over the whole stream, pre-match
    predictions recorded for the evaluated populations."""
    r0, ra, rb, rab = {}, {}, {}, {}
    off_b, n_b = defaultdict(float), defaultdict(int)
    off_ab, n_ab = defaultdict(float), defaultdict(int)
    dom_counts: Dict[int, Counter] = defaultdict(Counter)
    priced_rows: List[Tuple[str, str, float]] = []
    out = []
    prev_year = None
    last_date = None
    for m in matches:
        d = m["date"]
        # E0: calendar-year global regression, as deployed
        if prev_year is not None and d.year > prev_year:
            for t in list(r0):
                r0[t] = r0[t] * (1 - REG) + BASE * REG
            for t in list(rb):
                rb[t] = rb[t] * (1 - REG) + BASE * REG
        prev_year = d.year
        # E-a (and E-ab): per-league season boundaries, toward the league mean
        if last_date is not None:
            for bd in _boundaries(last_date, d):
                season_regress(ra, bd, dom_counts)
                season_regress(rab, bd, dom_counts)
        last_date = d
        h, a, lg = m["home"], m["away"], m["league"]
        dh, da = domestic(dom_counts[h]), domestic(dom_counts[a])
        cross = (lg in UEFA and dh is not None and da is not None
                 and dh != da)
        within = lg in configured and not lg.startswith("europe/")
        g0h, g0a = r0.get(h, BASE), r0.get(a, BASE)
        gah, gaa = ra.get(h, BASE), ra.get(a, BASE)
        gbh, gba = rb.get(h, BASE), rb.get(a, BASE)
        gch, gca = rab.get(h, BASE), rab.get(a, BASE)
        ob = (off_b[dh] - off_b[da]) if cross else 0.0
        oab = (off_ab[dh] - off_ab[da]) if cross else 0.0
        rec = None
        held = d >= BACKTEST_FROM
        if (cross or within or held) and m["hg"] is not None:
            winner = 0 if m["hg"] > m["ag"] else (1 if m["hg"] == m["ag"]
                                                    else 2)
            rec = {"mid": m["id"], "date": d, "season": season_of(d),
                   "pop": ("cross" if cross else "within" if within
                           else "other"), "winner": winner,
                   "league": lg, "dom": (dh, da),
                   "E0": elo_probs(g0h, g0a), "E-a": elo_probs(gah, gaa),
                   "E-b": elo_probs(gbh + ob, gba), "delta_b": ob,
                   "E-ab": elo_probs(gch + oab, gca), "delta_ab": oab}
            if cross:
                prior = [x for x in priced_rows]
                if len(prior) >= EC_MIN:
                    off_c = ridge_offsets(prior)
                    oc = off_c.get(dh, 0.0) - off_c.get(da, 0.0)
                    rec["E-c"] = elo_probs(g0h + oc, g0a)
                    rec["delta_c"] = oc
            out.append(rec)
        # updates (post-match)
        act, mult = actual_and_mult(m["hg"], m["ag"])
        for R, gh, ga, o in ((r0, g0h, g0a, 0.0), (ra, gah, gaa, 0.0),
                             (rb, gbh, gba, ob), (rab, gch, gca, oab)):
            e = expected(gh + HA + o, ga)
            R[h] = gh + K * mult * (act - e)
            R[a] = ga + K * mult * ((1 - act) - (1 - e))
        if cross:
            e = expected(gbh + HA + ob, gba)
            off_b[dh] += 400.0 / (ETA_N0 + n_b[dh]) * (act - e)
            off_b[da] -= 400.0 / (ETA_N0 + n_b[da]) * (act - e)
            n_b[dh] += 1
            n_b[da] += 1
            e = expected(gch + HA + oab, gca)
            off_ab[dh] += 400.0 / (ETA_N0 + n_ab[dh]) * (act - e)
            off_ab[da] -= 400.0 / (ETA_N0 + n_ab[da]) * (act - e)
            n_ab[dh] += 1
            n_ab[da] += 1
            p = m0a.get(m["id"])
            if p:
                d_mkt = 400.0 * math.log10(max(p[0], CLIP) / max(p[2], CLIP)) - HA
                priced_rows.append((dh, da, d_mkt - (g0h - g0a)))
        if is_domestic_league(lg):
            dom_counts[h][lg] += 1
            dom_counts[a][lg] += 1
    return out


def season_regress(ratings: Dict[int, float], bd: _dt.date,
                   dom_counts) -> None:
    """E-a's regression at one season boundary `bd`, in place: each team of a
    league whose season turns at `bd` moves toward its league's mean by REG;
    teams with no known domestic league move toward BASE at 1 July."""
    cal = bd.month == 1
    by_lg = defaultdict(list)
    for t in ratings:
        lg = domestic(dom_counts[t])
        if lg is None:
            if not cal:
                by_lg[None].append(t)
            continue
        if (lg in CAL_LEAGUES) == cal:
            by_lg[lg].append(t)
    for lg, teams in by_lg.items():
        mean = (BASE if lg is None
                else sum(ratings[t] for t in teams) / len(teams))
        for t in teams:
            ratings[t] = ratings[t] * (1 - REG) + mean * REG


def _boundaries(a: _dt.date, b: _dt.date) -> List[_dt.date]:
    out = []
    for y in range(a.year, b.year + 1):
        for mo in (1, 7):
            bd = _dt.date(y, mo, 1)
            if a < bd <= b:
                out.append(bd)
    return sorted(out)


# ═══════════════════════════ the Poisson pass ══════════════════════════════

def poisson_pass(recs: List[dict]) -> Dict[int, dict]:
    """P0 every Monday; expected goals kept so P-b/P-c can scale them."""
    from src.models.poisson_model import PoissonModel
    model = PoissonModel()
    by_week = defaultdict(list)
    for r in recs:
        mon = r["date"] - _dt.timedelta(days=r["date"].weekday())
        by_week[mon].append(r)
    out = {}
    for mon in sorted(by_week):
        model.fit(as_of_date=_dt.datetime.combine(mon, _dt.time.min))
        known = set(model._team_strengths)
        for r in by_week[mon]:
            h, a = r["teams"]
            if h not in known or a not in known:
                continue
            lh, la = model._expected_goals(h, a, league=r["league"])
            out[r["mid"]] = {"lh": lh, "la": la, "league": r["league"],
                             "p": _matrix_1x2(model, lh, la, r["league"])}
    return out, model


def _matrix_1x2(model, lh, la, league) -> List[float]:
    mx = model._score_matrix(lh, la, league=league)
    hw = float(np.tril(mx, -1).sum())
    dr = float(np.trace(mx))
    aw = float(np.triu(mx, 1).sum())
    s = hw + dr + aw
    return [hw / s, dr / s, aw / s]


def fit_beta(rows: List[Tuple[float, float, float, str, int]], model) -> float:
    """MLE of beta in lh*exp(b*D), la*exp(-b*D) on training cross matches."""
    from scipy.optimize import minimize_scalar
    if len(rows) < 20:
        return 0.0

    def nll(b):
        s = 0.0
        for lh, la, D, lg, w in rows:
            p = _matrix_1x2(model, lh * math.exp(b * D), la * math.exp(-b * D),
                            lg)
            s -= math.log(max(p[w], CLIP))
        return s
    return float(minimize_scalar(nll, bounds=(-0.02, 0.02),
                                 method="bounded").x)


# ═══════════════════════════ run ═══════════════════════════════════════════

def m0a_for_uefa() -> Dict[int, List[float]]:
    from sqlalchemy import text

    from src.data.database import get_db
    from src.evaluation.devig import shin
    with get_db().get_session() as s:
        rows = s.execute(text("""
            SELECT o.match_id, o.selection, o.odds_value, o.timestamp
            FROM odds o JOIN matches m ON m.id = o.match_id
            WHERE m.league = ANY(:u) AND o.market_type = '1X2'
              AND o.bookmaker IN ('Pinnacle', 'TheOddsAPI-pinnacle')
              AND o.timestamp < m.match_date AND o.odds_value > 1.0"""),
            {"u": list(UEFA)}).fetchall()
    latest = {}
    for mid, sel, v, ts in rows:
        k = (mid, sel)
        if k not in latest or ts > latest[k][1]:
            latest[k] = (float(v), ts)
    out = {}
    for mid in {k[0] for k in latest}:
        pr = [latest.get((mid, s)) for s in ("Home", "Draw", "Away")]
        if all(pr):
            p = shin([1.0 / x[0] for x in pr])
            if p:
                out[mid] = list(p)
    return out


def summarise(recs, poi, betas) -> dict:
    res = {}
    for pop in ("cross", "within"):
        for season in TEST_SEASONS + ("pooled",):
            sel = [r for r in recs if r["pop"] == pop and r["season"] in
                   (TEST_SEASONS if season == "pooled" else (season,))]
            if not sel:
                continue
            block = {"n": len(sel)}
            pairs = [("E-a", "E0"), ("E-b", "E0"), ("E-c", "E0"),
                     ("P-b", "P0"), ("P-c", "P0"),
                     ("E-ab", "E0"), ("P-ab", "P0"),
                     ("E-ab", "E-b"), ("P-ab", "P-b")]
            preds = {}
            for r in sel:
                pr = {k: r.get(k) for k in ("E0", "E-a", "E-b", "E-c", "E-ab")}
                q = poi.get(r["mid"])
                if q:
                    pr["P0"] = q["p"]
                    b = betas.get(r["season"], {})
                    for name, dkey in (("P-b", "delta_b"), ("P-c", "delta_c"),
                                       ("P-ab", "delta_ab")):
                        D = r.get(dkey)
                        bb = b.get(name, 0.0)
                        if D is None:
                            continue
                        if D == 0.0:
                            pr[name] = q["p"]
                        else:
                            pr[name] = q.setdefault("scaled", {}).get(
                                (name, round(D, 6), bb)) or _scaled(q, D, bb)
                preds[r["mid"]] = (pr, r["winner"])
            for name in ("E0", "E-a", "E-b", "E-c", "E-ab", "P0", "P-b",
                         "P-c", "P-ab"):
                lls = [ll_rps(p[name], w) for p, w in preds.values()
                       if p.get(name)]
                if lls:
                    block[name] = {"n": len(lls),
                                   "ll": boot([x[0] for x in lls])[0],
                                   "rps": boot([x[1] for x in lls])[0]}
            for cand, base in pairs:
                d = [ll_rps(p[cand], w)[0] - ll_rps(p[base], w)[0]
                     for p, w in preds.values() if p.get(cand) and p.get(base)]
                if d:
                    mean, ci = boot(d)
                    sd = float(np.std(d, ddof=1)) if len(d) > 1 else None
                    block[f"{cand} - {base}"] = {
                        "mean": mean, "ci95": ci, "n": len(d), "sd": sd,
                        "mde": 2.8 * sd / math.sqrt(len(d)) if sd else None}
            res[f"{pop} {season}"] = block
    return res


_MODEL = None


def _scaled(q, D, b):
    return _matrix_1x2(_MODEL, q["lh"] * math.exp(b * D),
                       q["la"] * math.exp(-b * D), q["league"])


def pred_from_lambdas(model, lh: float, la: float, league) -> dict:
    """A predict()-style dict from expected goals, through the model's own
    score matrix (Dixon-Coles corrected), for every family the rule uses."""
    mx = model._score_matrix(lh, la, league=league)
    n = mx.shape[0]
    out = {"home_win": float(np.tril(mx, -1).sum()),
           "draw": float(np.trace(mx)), "away_win": float(np.triu(mx, 1).sum())}
    tot = defaultdict(float)
    for i in range(n):
        for j in range(n):
            tot[i + j] += mx[i, j]
    for line in (1.5, 2.5, 3.5, 4.5):
        out[f"over_{line}"] = float(sum(v for k, v in tot.items() if k > line))
    hm, am = mx.sum(1), mx.sum(0)
    out["btts_yes"] = float(1 - hm[0] - am[0] + mx[0, 0])
    for line in (0.5, 1.5):
        out[f"home_over_{line}"] = float(1 - hm[:int(line) + 1].sum())
        out[f"away_over_{line}"] = float(1 - am[:int(line) + 1].sum())
    return out


def backtest(recs, betas) -> dict:
    """The live effect on the held-out window: the deployed rule and weights,
    only the Elo and Poisson sources swapped per arm."""
    from scripts.confident_backtest import load
    from src.agent.betting_agent import FootballBettingAgent
    from src.betting import confident_value as cv
    from src.data.market_vocabulary import canonical
    from src.models.poisson_model import PoissonModel
    from src.utils.config import Config
    grade = FootballBettingAgent._grade_selection
    cfg = Config("config/config.example.yaml")
    rule, w = cv.rule_from_config(cfg), cv.weights_from_config(cfg)
    d = load(True, BACKTEST_FROM, BACKTEST_UNTIL)
    by_mid = {r["mid"]: r for r in recs}
    model = PoissonModel()
    by_week = defaultdict(list)
    for mid, m in d["matches"].items():
        k = m["kickoff"].date()
        by_week[k - _dt.timedelta(days=k.weekday())].append(mid)
    pois = {}
    bb, bc = betas[2026]["P-b"], betas[2026]["P-c"]
    bab = betas[2026].get("P-ab", 0.0)
    for mon in sorted(by_week):
        model.fit(as_of_date=_dt.datetime.combine(mon, _dt.time.min))
        known = set(model._team_strengths)
        for mid in by_week[mon]:
            m = d["matches"][mid]
            if m["home"] not in known or m["away"] not in known:
                continue
            lh, la = model._expected_goals(m["home"], m["away"],
                                           league=m["league"])
            r = by_mid.get(mid, {})
            Db, Dc = r.get("delta_b", 0.0) or 0.0, r.get("delta_c")
            Dab = r.get("delta_ab", 0.0) or 0.0
            pois[mid] = {
                "P0": pred_from_lambdas(model, lh, la, m["league"]),
                "P-b": pred_from_lambdas(model, lh * math.exp(bb * Db),
                                         la * math.exp(-bb * Db), m["league"]),
                "P-ab": pred_from_lambdas(model, lh * math.exp(bab * Dab),
                                          la * math.exp(-bab * Dab),
                                          m["league"]),
                "P-c": (pred_from_lambdas(model, lh * math.exp(bc * Dc),
                                          la * math.exp(-bc * Dc), m["league"])
                        if Dc is not None else None)}
    arms = {"current (E0+P0)": ("E0", "P0"), "E-a + P0": ("E-a", "P0"),
            "E-b + P-b": ("E-b", "P-b"), "E-c + P-c": ("E-c", "P-c"),
            "E-ab + P-ab": ("E-ab", "P-ab")}
    picks = {k: {} for k in arms}
    for mid, sets in d["sets"].items():
        m, r, q = d["matches"][mid], by_mid.get(mid), pois.get(mid)
        priced = cv.slots(sets)
        for arm, (ek, pk) in arms.items():
            e = (r.get(ek) or r.get("E0")) if r else None
            pq = ((q.get(pk) or q["P0"]) if q else None)
            preds = {"elo": ({"home_win": e[0], "draw": e[1], "away_win": e[2]}
                             if e else None), "poisson": pq}
            legs = cv.legs_for_fixture(mid, priced, preds, w)
            for leg in cv.select(legs, rule):
                canon = canonical(leg.key[0], leg.key[3])
                res = grade(canon[1], m["hg"], m["ag"]) if canon else None
                picks[arm][mid] = (leg.key, leg.taken, leg.p,
                                   1 if res == "win" else (0 if res == "loss"
                                                           else None))
    base = picks["current (E0+P0)"]
    out = {}
    for arm, pk in picks.items():
        settled = [v for v in pk.values() if v[3] is not None]
        hits = [v[3] for v in settled]
        rets = [v[3] * v[1] - 1 for v in settled]
        h, hci = boot(hits)
        rt, rci = boot(rets)
        changed = sum(1 for mid in set(pk) | set(base)
                      if (pk.get(mid) or (None,))[0] != (base.get(mid) or (None,))[0])
        out[arm] = {"picks": len(pk), "settled": len(settled),
                    "changed_vs_current": changed,
                    "predicted": (sum(v[2] for v in settled) / len(settled)
                                  if settled else None),
                    "hit": h, "hit_ci95": hci, "return": rt,
                    "return_ci95": rci}
    return out


def main(argv=None) -> int:
    global _MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from scripts.sharp_anchor import _load_env
    _load_env()                          # reads .env and .env.local
    import yaml

    from src.data.database import get_db
    from src.data.match_history import get_completed_matches
    cfg = yaml.safe_load(open("config/config.example.yaml", encoding="utf-8"))
    configured = set(cfg["scraping"]["flashscore_leagues"])
    stream = [{"id": m.id, "date": m.match_date.date(), "league": m.league,
               "home": m.home_team_id, "away": m.away_team_id,
               "hg": m.home_goals, "ag": m.away_goals}
              for m in get_completed_matches(get_db())
              if m.match_date.date() <= STREAM_UNTIL]
    m0a = m0a_for_uefa()
    recs = elo_pass(stream, configured, m0a)
    teams = {m["id"]: (m["home"], m["away"]) for m in stream}
    for r in recs:
        r["teams"] = teams[r["mid"]]
    want = [r for r in recs if r["season"] >= 2022]
    poi, model = poisson_pass(want)
    _MODEL = model
    betas = {}
    for s in TEST_SEASONS:
        train = [r for r in recs if r["pop"] == "cross" and r["season"] < s
                 and r["mid"] in poi]
        betas[s] = {}
        for name, dkey in (("P-b", "delta_b"), ("P-c", "delta_c"),
                           ("P-ab", "delta_ab")):
            rows = [(poi[r["mid"]]["lh"], poi[r["mid"]]["la"], r[dkey],
                     r["league"], r["winner"]) for r in train
                    if r.get(dkey) is not None]
            betas[s][name] = fit_beta(rows, model)
    counts = {
        "stream": len(stream), "evaluated": len(recs),
        "cross_by_season": dict(Counter(r["season"] for r in recs
                                        if r["pop"] == "cross")),
        "cross_with_E-c": sum(1 for r in recs if "E-c" in r),
        "uefa_priced_m0a": len(m0a),
        "poisson_rated": len(poi),
    }
    out = {"registration": REGISTRATION_COMMIT,
           "combination_registration": COMBINATION_REGISTRATION,
           "counts": counts,
           "betas": betas, "results": summarise(recs, poi, betas),
           "backtest_live_effect": backtest(recs, betas)}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
