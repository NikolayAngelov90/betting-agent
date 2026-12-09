"""Model-weights study, run exactly as registered. Stage 49, 2026-12-09.

REGISTERED BEFORE ANY RESULT, in docs/model-weights-study-registration.md
(commit 88d358f). Periods, models, the pool, metrics, arms, the decision rule
and the leakage guards are fixed there; nothing here may tune on test months.

    python -m scripts.model_weights_study --out results.json [--cache DIR]

Read-only against the database. Prices and statistics never leave this
process except as aggregates in the output.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REGISTRATION_COMMIT = "88d358f"
FROM = _dt.date(2026, 3, 1)
UNTIL = _dt.date(2026, 11, 27)          # exclusive: last day with stats 11-26
TEST_MONTHS = ((2026, 9), (2026, 10), (2026, 11))
TRAIN_FROM = (2026, 4)
HALF_LIFE_DAYS = 540.0
MIN_PRIOR = 5
MIN_TRAIN_SETS = 300
BOOT = 4000
SEED = 20261209
CLIP = 1e-6
STATS_MODELS = ("dc", "elo", "xg", "sot")
FAMILIES = ("1X2", "over_under", "btts", "team_goals")
#: second and third tiers; everything else (first divisions, UEFA) is "top"
REST_TIER = {"england/championship", "england/league-one",
             "england/league-two", "spain/laliga2", "germany/2-bundesliga",
             "italy/serie-b", "france/ligue-2", "netherlands/eerste-divisie"}


# ═══════════════════════════ pure helpers ══════════════════════════════════

def tier(league: str) -> str:
    return "rest" if league in REST_TIER else "top"


def poisson_pred(lh: float, la: float, max_goals: int = 12) -> dict:
    """Pure. A predict()-style dict from independent Poisson rates."""
    gh = [math.exp(-lh) * lh ** k / math.factorial(k)
          for k in range(max_goals + 1)]
    ga = [math.exp(-la) * la ** k / math.factorial(k)
          for k in range(max_goals + 1)]
    hw = dr = aw = 0.0
    tot = defaultdict(float)
    for i, pi in enumerate(gh):
        for j, pj in enumerate(ga):
            p = pi * pj
            if i > j:
                hw += p
            elif i == j:
                dr += p
            else:
                aw += p
            tot[i + j] += p
    s = hw + dr + aw
    out = {"home_win": hw / s, "draw": dr / s, "away_win": aw / s}
    for line in (1.5, 2.5, 3.5, 4.5):
        out[f"over_{line}"] = sum(v for k, v in tot.items() if k > line)
    out["btts_yes"] = (1 - gh[0]) * (1 - ga[0])
    for line in (0.5, 1.5):
        out[f"home_over_{line}"] = 1 - sum(gh[:int(line) + 1])
        out[f"away_over_{line}"] = 1 - sum(ga[:int(line) + 1])
    return out


def fit_rates(rows: List[Tuple], asof: _dt.datetime,
              iters: int = 40) -> Tuple[dict, dict, float, float, dict]:
    """Pure. Weighted Poisson attack/defence on a rate (goals, xG or SOT).

    `rows`: (date, home, away, y_home, y_away), all strictly before `asof`.
    Weights halve every HALF_LIFE_DAYS. Returns (attack, defence, mu, home
    advantage, matches seen per team)."""
    if not rows:
        return {}, {}, 0.0, 1.0, {}
    w = [0.5 ** ((asof - r[0]).days / HALF_LIFE_DAYS) for r in rows]
    teams = {t for r in rows for t in (r[1], r[2])}
    seen = defaultdict(int)
    for r in rows:
        seen[r[1]] += 1
        seen[r[2]] += 1
    att = {t: 1.0 for t in teams}
    dfn = {t: 1.0 for t in teams}
    sw = sum(w)
    mu = sum(wi * (r[3] + r[4]) for wi, r in zip(w, rows)) / (2 * sw)
    hadv = (sum(wi * r[3] for wi, r in zip(w, rows))
            / max(sum(wi * r[4] for wi, r in zip(w, rows)), 1e-9))
    for _ in range(iters):
        num_a, den_a = defaultdict(float), defaultdict(float)
        for wi, (_d, h, a, yh, ya) in zip(w, rows):
            num_a[h] += wi * yh
            den_a[h] += wi * mu * hadv * dfn[a]
            num_a[a] += wi * ya
            den_a[a] += wi * mu * dfn[h]
        att = {t: num_a[t] / den_a[t] if den_a[t] > 0 else 1.0 for t in teams}
        num_d, den_d = defaultdict(float), defaultdict(float)
        for wi, (_d, h, a, yh, ya) in zip(w, rows):
            num_d[a] += wi * yh
            den_d[a] += wi * mu * hadv * att[h]
            num_d[h] += wi * ya
            den_d[h] += wi * mu * att[a]
        dfn = {t: num_d[t] / den_d[t] if den_d[t] > 0 else 1.0 for t in teams}
        ma = sum(att.values()) / len(att)
        md = sum(dfn.values()) / len(dfn)
        att = {t: v / ma for t, v in att.items()}
        dfn = {t: v / md for t, v in dfn.items()}
        mu *= ma * md
    return att, dfn, mu, hadv, dict(seen)


def log_pool(sources: Sequence[Sequence[float]],
             weights: Sequence[float]) -> List[float]:
    """Pure. Logarithmic opinion pool, renormalised."""
    n = len(sources[0])
    logs = [sum(w * math.log(max(s[i], CLIP)) for s, w in zip(sources, weights))
            for i in range(n)]
    m = max(logs)
    ex = [math.exp(x - m) for x in logs]
    z = sum(ex)
    return [x / z for x in ex]


def fit_log_pool(obs: List[dict], names: Sequence[str],
                 fixed: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Weights >= 0 minimising training log-loss of the winner. `fixed`
    names weights held constant (the operator arm's market share)."""
    from scipy.optimize import minimize
    fixed = fixed or {}
    free = [n for n in names if n not in fixed]
    # (N, K, C): every observation of one family has the same outcome count
    L = np.log(np.clip(np.array([[o["src"][n] for n in names] for o in obs],
                                dtype=float), CLIP, 1.0))
    win = np.array([o["winner"] for o in obs])
    rows = np.arange(len(obs))

    def nll(x):
        wv = np.array([fixed[n] if n in fixed else x[free.index(n)]
                       for n in names])
        s = np.einsum("k,nkc->nc", wv, L)
        s = s - s.max(1, keepdims=True)
        return float(-np.mean(s[rows, win] - np.log(np.exp(s).sum(1))))

    x0 = np.full(len(free), 1.0 / max(len(names), 1))
    r = minimize(nll, x0, method="L-BFGS-B",
                 bounds=[(0.0, 5.0)] * len(free))
    out = dict(fixed)
    out.update({n: float(v) for n, v in zip(free, r.x)})
    return out


def metrics(p: Sequence[float], winner: int, ordered: bool) -> dict:
    """Pure. log-loss, Brier, and RPS when the outcomes are ordered."""
    y = [1.0 if i == winner else 0.0 for i in range(len(p))]
    out = {"ll": -math.log(max(p[winner], CLIP)),
           "brier": sum((a - b) ** 2 for a, b in zip(p, y))}
    if ordered:
        cp = cy = 0.0
        rps = 0.0
        for i in range(len(p) - 1):
            cp += p[i]
            cy += y[i]
            rps += (cp - cy) ** 2
        out["rps"] = rps / (len(p) - 1)
    return out


def calibration(pairs: List[Tuple[float, int]]) -> dict:
    """Pure. Logistic recalibration y ~ a + b*logit(p): (intercept, slope)."""
    if len(pairs) < 20:
        return {"intercept": None, "slope": None, "n": len(pairs)}
    x = np.array([math.log(max(p, CLIP) / max(1 - p, CLIP)) for p, _ in pairs])
    y = np.array([float(t) for _, t in pairs])
    a, b = 0.0, 1.0
    for _ in range(50):
        z = a + b * x
        q = 1 / (1 + np.exp(-z))
        g = np.array([np.sum(y - q), np.sum((y - q) * x)])
        wq = q * (1 - q)
        H = np.array([[np.sum(wq), np.sum(wq * x)],
                      [np.sum(wq * x), np.sum(wq * x * x)]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        a, b = a + step[0], b + step[1]
        if abs(step).max() < 1e-9:
            break
    return {"intercept": float(a), "slope": float(b), "n": len(pairs)}


def boot_mean_by_group(values: Dict[int, List[float]], draws: int = BOOT,
                       seed: int = SEED) -> Tuple[float, List[float]]:
    """Pure. Mean of all values, and a 95% interval resampling GROUPS."""
    keys = sorted(values)
    if not keys:
        return float("nan"), [float("nan"), float("nan")]
    sums = np.array([sum(values[k]) for k in keys])
    cnts = np.array([len(values[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(draws, len(keys)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return (float(sums.sum() / cnts.sum()),
            [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))])


# ═══════════════════════════ data and models ═══════════════════════════════

def stats_rows():
    """Completed matches with goals, xG and SOT, configured leagues only."""
    from scripts.sharp_anchor import _load_env
    _load_env()
    from sqlalchemy import text

    from src.data.database import get_db
    db = get_db()
    assert db.is_postgres
    with db.get_session() as s:
        return [tuple(r) for r in s.execute(text("""
            SELECT id, match_date, league, home_team_id, away_team_id,
                   home_goals, away_goals, home_xg, away_xg,
                   home_shots_on_target, away_shots_on_target
            FROM matches
            WHERE home_goals IS NOT NULL AND away_goals IS NOT NULL
              AND league NOT LIKE 'world/%' AND league NOT LIKE 'other/%'
              AND match_date >= '2025-06-01' AND match_date < :u
            ORDER BY match_date, id"""),
            {"u": _dt.datetime.combine(UNTIL, _dt.time.min)}).fetchall()]


def rate_model_preds(matches: dict, hist: List[Tuple], kind: str) -> Tuple[dict, dict]:
    """Weekly walk-forward xG-Poisson or SOT ratings. Returns (preds by match
    id, counts). A team with < MIN_PRIOR prior rated matches -> None."""
    by_week = defaultdict(list)
    for mid, m in matches.items():
        d = m["kickoff"].date()
        monday = _dt.datetime.combine(d - _dt.timedelta(days=d.weekday()),
                                      _dt.time.min)
        by_week[monday].append(mid)
    preds, counts = {}, defaultdict(int)
    for monday in sorted(by_week):
        prior = [r for r in hist if r[1] < monday]
        if kind == "xg":
            rows = [(r[1], r[3], r[4], r[7], r[8]) for r in prior
                    if r[7] is not None and r[8] is not None]
        else:
            rows = [(r[1], r[3], r[4], r[9], r[10]) for r in prior
                    if r[9] is not None and r[10] is not None]
        att, dfn, mu, hadv, seen = fit_rates(rows, monday)
        conv = {}
        if kind == "sot":
            num, den = defaultdict(float), defaultdict(float)
            for r in prior:
                if r[9] is None or r[10] is None:
                    continue
                w = 0.5 ** ((monday - r[1]).days / HALF_LIFE_DAYS)
                num[r[2]] += w * (r[5] + r[6])
                den[r[2]] += w * (r[9] + r[10])
            conv = {lg: num[lg] / den[lg] for lg in den if den[lg] > 0}
        for mid in by_week[monday]:
            m = matches[mid]
            h, a = m["home"], m["away"]
            if seen.get(h, 0) < MIN_PRIOR or seen.get(a, 0) < MIN_PRIOR:
                counts["unrated_insufficient_history"] += 1
                continue
            lh = mu * hadv * att[h] * dfn[a]
            la = mu * att[a] * dfn[h]
            if kind == "sot":
                c = conv.get(m["league"])
                if c is None:
                    counts["unrated_no_league_conversion"] += 1
                    continue
                lh, la = lh * c, la * c
            preds[mid] = poisson_pred(lh, la)
            counts["rated"] += 1
    return preds, dict(counts)


def build_obs(d: dict, models: dict) -> Tuple[List[dict], dict]:
    """One graded observation per priced, modelled set (the backtest's own
    grading), with every source's probabilities for that set."""
    from src.agent.betting_agent import FootballBettingAgent
    from src.betting import confident_value as cv
    from src.data.market_vocabulary import canonical
    from src.evaluation.devig import shin
    grade = FootballBettingAgent._grade_selection
    obs, counts = [], defaultdict(int)
    for mid, sets in d["sets"].items():
        m = d["matches"][mid]
        for (market, line, side), sl in cv.slots(sets).items():
            fam = cv.family_of(market, line)
            if fam is None or (fam == "over_under" and line != "2.5"):
                continue
            won = []
            for key in sl["keys"]:
                canon = canonical(market, key)
                res = grade(canon[1], m["hg"], m["ag"]) if canon else None
                won.append(None if res not in ("win", "loss")
                           else (1 if res == "win" else 0))
            if len(won) == 2 and sum(w is None for w in won) == 1:
                known = won[0] if won[0] is not None else 1 - won[1]
                won = [known, 1 - known]
            if any(w is None for w in won) or sum(won) != 1:
                counts["ungradeable"] += 1
                continue
            m0b = shin([1.0 / x for x in sl["taken"]])
            if m0b is None:
                counts["m0b_refused"] += 1
                continue
            src = {"m0a": list(sl["fair"]), "m0b": list(m0b)}
            for name in STATS_MODELS:
                if name == "elo" and fam != "1X2":
                    continue
                src[name] = cv.model_set(market, line, side, sl["keys"],
                                         models[name].get(mid))
            obs.append({"mid": mid, "family": fam, "slot": (market, line, side),
                        "keys": sl["keys"], "taken": sl["taken"],
                        "fair": sl["fair"], "books": sl["books"],
                        "feed": sl["feed"], "won": won,
                        "winner": won.index(1), "src": src,
                        "month": (m["kickoff"].year, m["kickoff"].month),
                        "date": m["kickoff"].date(), "league": m["league"]})
            counts["sets"] += 1
    return obs, dict(counts)


def pool_names(fam: str, with_market: bool = True) -> List[str]:
    stats = [n for n in STATS_MODELS if not (n == "elo" and fam != "1X2")]
    return (["m0a"] if with_market else []) + stats


def complete(o: dict, names: Sequence[str]) -> bool:
    return all(o["src"].get(n) is not None for n in names)


# ═══════════════════════════ the study ═════════════════════════════════════

def evaluate(obs: List[dict]) -> dict:
    """Walk-forward weights per family and test month; per-set metrics for
    every predictor on the common subset; paired differences."""
    out = {"weights": {}, "families": {}, "training_skipped": []}
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    calib = defaultdict(lambda: defaultdict(list))
    held = []                         # (o, predictor probabilities)
    for fam in FAMILIES:
        names = pool_names(fam)
        stats = pool_names(fam, with_market=False)
        for ym in TEST_MONTHS:
            train = [o for o in obs if o["family"] == fam
                     and TRAIN_FROM <= o["month"] < ym and complete(o, names)]
            test = [o for o in obs if o["family"] == fam
                    and o["month"] == ym and complete(o, names)]
            if len(train) < MIN_TRAIN_SETS or not test:
                out["training_skipped"].append(
                    {"family": fam, "month": f"{ym[0]}-{ym[1]:02d}",
                     "train": len(train), "test": len(test)})
                continue
            w_fit = fit_log_pool(train, names)
            w_stats = fit_log_pool(train, stats)
            tot = sum(w_stats.values()) or 1.0
            w_op = {"m0a": 0.20}
            w_op.update({k: 0.80 * v / tot for k, v in w_stats.items()})
            out["weights"][f"{fam} {ym[0]}-{ym[1]:02d}"] = {
                "fitted": w_fit, "operator": w_op, "train_sets": len(train),
                "test_sets": len(test)}
            for o in test:
                ps = {
                    "M0a": o["src"]["m0a"], "M0b": o["src"]["m0b"],
                    "fitted": log_pool([o["src"][n] for n in names],
                                       [w_fit[n] for n in names]),
                    "operator": log_pool([o["src"][n] for n in names],
                                         [w_op[n] for n in names]),
                }
                for n in stats:
                    ps[n] = o["src"][n]
                ordered = fam == "1X2"
                for name, p in ps.items():
                    mt = metrics(p, o["winner"], ordered)
                    for k, v in mt.items():
                        per[(fam, "all")][name][k].append((o["mid"], v))
                        per[(fam, tier(o["league"]))][name][k].append(
                            (o["mid"], v))
                    for i, pi in enumerate(p):
                        calib[fam][name].append((pi, o["won"][i]))
                held.append((o, ps, w_fit, w_op))
    for (fam, tr), preds in per.items():
        block = {}
        for name, mets in preds.items():
            block[name] = {}
            for k, vals in mets.items():
                g = defaultdict(list)
                for mid, v in vals:
                    g[mid].append(v)
                mean, ci = boot_mean_by_group(g)
                block[name][k] = {"mean": mean, "ci95": ci, "n": len(vals)}
        diffs = {}
        base_ll = {n: {(mid, i): v for i, (mid, v) in
                       enumerate(preds[n]["ll"])} for n in preds}
        for a in ("fitted", "operator") + tuple(
                n for n in STATS_MODELS if n in preds):
            for b in ("M0a", "M0b"):
                if a not in base_ll:
                    continue
                g = defaultdict(list)
                d_all = []
                for key, va in base_ll[a].items():
                    vb = base_ll[b][key]
                    g[key[0]].append(va - vb)
                    d_all.append(va - vb)
                mean, ci = boot_mean_by_group(g)
                sd = float(np.std(d_all, ddof=1)) if len(d_all) > 1 else None
                diffs[f"{a} - {b}"] = {
                    "mean": mean, "ci95": ci, "n_sets": len(d_all),
                    "n_fixtures": len(g), "sd": sd,
                    "mde_80pct": (2.8 * sd / math.sqrt(len(d_all))
                                  if sd else None)}
        block["paired_logloss"] = diffs
        if tr == "all":
            block["calibration"] = {n: calibration(v)
                                    for n, v in calib[fam].items()}
        out["families"][f"{fam} / {tr}"] = block
    return out, held


def arms(obs: List[dict], held: list) -> dict:
    """The four registered arms through the confident_value rule, on the
    held-out common subset; market-only also on the full priced set."""
    from src.betting import confident_value as cv
    from src.utils.config import Config
    cfg = Config("config/config.example.yaml")
    rule = cv.rule_from_config(cfg)
    live_w = cv.weights_from_config(cfg)

    def legs_with(o, p):
        out = []
        for i, key in enumerate(o["keys"]):
            sel = cv.pipeline_selection(o["slot"][0], key)
            if sel is None:
                continue
            out.append((cv.Leg(fixture=o["mid"], family=o["family"],
                               key=(*o["slot"], key), taken=o["taken"][i],
                               p=p[i], agree=False, fair=o["fair"][i],
                               books=o["books"], feed=o["feed"],
                               selection=sel), o["won"][i]))
        return out

    def run(rows):
        by_fix = defaultdict(list)
        for o, p in rows:
            by_fix[o["mid"]].extend(legs_with(o, p))
        picks = []
        for mid, lw in by_fix.items():
            won_of = {id(l): w for l, w in lw}
            chosen = cv.select([l for l, _ in lw], rule)
            for c in chosen:
                picks.append((c, won_of[id(c)]))
        n = len(picks)
        if n == 0:
            return {"picks": 0}
        g_hit = {i: [w] for i, (_c, w) in enumerate(picks)}
        g_ret = {i: [w * c.taken - 1.0] for i, (c, w) in enumerate(picks)}
        hit, hit_ci = boot_mean_by_group(g_hit)
        ret, ret_ci = boot_mean_by_group(g_ret)
        pred = sum(c.p for c, _ in picks) / n
        return {"picks": n, "predicted": pred, "hit": hit, "hit_ci95": hit_ci,
                "predicted_inside_hit_ci": hit_ci[0] <= pred <= hit_ci[1],
                "avg_odds": sum(c.taken for c, _ in picks) / n,
                "return": ret, "return_ci95": ret_ci}

    rows = {"current": [], "market-only": [], "fitted": [], "operator": []}
    for o, ps, _wf, _wo in held:
        srcs = {"market": o["src"]["m0a"], "elo": o["src"].get("elo"),
                "poisson": o["src"].get("dc")}
        cur = cv.pool(srcs, live_w.get(o["family"], {"market": 1.0}))
        rows["current"].append((o, cur))
        rows["market-only"].append((o, ps["M0a"]))
        rows["fitted"].append((o, ps["fitted"]))
        rows["operator"].append((o, ps["operator"]))
    res = {k: run(v) for k, v in rows.items()}
    full = [(o, o["src"]["m0a"]) for o in obs if o["month"] in TEST_MONTHS]
    res["market-only, full priced set"] = run(full)
    return res


def features_stage(obs: List[dict], held: list, hist: List[Tuple]) -> dict:
    """Second-stage 1X2 features as added terms on the fitted log pool."""
    from scipy.optimize import minimize
    by_team = defaultdict(list)                      # team -> [(date, ...)]
    for r in hist:
        mid, d, lg, h, a, hg, ag, hx, ax = r[:9]
        by_team[h].append((d, mid, h, a, hg, ag, hx, ax))
        by_team[a].append((d, mid, h, a, hg, ag, hx, ax))

    def prior(team, before, n):
        rows = [x for x in by_team.get(team, []) if x[0] < before]
        return rows[-n:]

    def pts(row, team):
        _d, _m, h, a, hg, ag, _hx, _ax = row
        mine, theirs = (hg, ag) if team == h else (ag, hg)
        return 3 if mine > theirs else (1 if mine == theirs else 0)

    def feat(o, kick, h, a):
        f = {}
        xh = [x for x in prior(h, kick, 999) if x[6] is not None][-6:]
        xa = [x for x in prior(a, kick, 999) if x[6] is not None][-6:]
        if len(xh) >= 3 and len(xa) >= 3:
            def perf(rows, t):
                return sum((x[4] - x[6]) if x[2] == t else (x[5] - x[7])
                           for x in rows) / len(rows)
            f["xg_overperformance"] = perf(xh, h) - perf(xa, a)
        meet = [x for x in prior(h, kick, 999) if x[2] == h and x[3] == a][-5:]
        if meet:
            f["h2h"] = sum(pts(x, h) for x in meet) / len(meet)
        lh, la = prior(h, kick, 1), prior(a, kick, 1)
        if lh and la:
            f["rest_days"] = (kick - lh[-1][0]).days - (kick - la[-1][0]).days
        fh, fa = prior(h, kick, 5), prior(a, kick, 5)
        if len(fh) == 5 and len(fa) == 5:
            f["form"] = (sum(pts(x, h) for x in fh)
                         - sum(pts(x, a) for x in fa)) / 5
        return f

    rows1 = [(o, ps) for o, ps, _w, _wo in held if o["family"] == "1X2"]
    out = {}
    for name in ("xg_overperformance", "h2h", "rest_days", "form"):
        res = {}
        lls_base, lls_feat = defaultdict(list), defaultdict(list)
        for ym in TEST_MONTHS:
            names = pool_names("1X2")
            train = [o for o in obs if o["family"] == "1X2"
                     and TRAIN_FROM <= o["month"] < ym and complete(o, names)]
            if len(train) < MIN_TRAIN_SETS:
                continue
            w = fit_log_pool(train, names)
            X, Off, Y = [], [], []
            for o in train:
                fe = feat(o, _kick(o), *_teams(o))
                if name not in fe:
                    continue
                X.append(fe[name])
                Off.append(np.log(np.clip(log_pool(
                    [o["src"][n] for n in names], [w[n] for n in names]),
                    CLIP, 1)))
                Y.append(o["winner"])
            if len(X) < 100:
                continue
            X, Off, Y = np.array(X), np.array(Off), np.array(Y)

            def nll(b):
                s = Off + np.outer(X, [b[0], 0.0, b[1]])
                s = s - s.max(1, keepdims=True)
                return -np.mean(s[np.arange(len(Y)), Y]
                                - np.log(np.exp(s).sum(1)))
            beta = minimize(nll, [0.0, 0.0], method="L-BFGS-B").x
            for o, ps in rows1:
                if o["month"] != ym:
                    continue
                fe = feat(o, _kick(o), *_teams(o))
                if name not in fe:
                    continue
                base = np.log(np.clip(ps["fitted"], CLIP, 1))
                s = base + fe[name] * np.array([beta[0], 0.0, beta[1]])
                p = np.exp(s - s.max())
                p = p / p.sum()
                lls_base[o["mid"]].append(-math.log(max(ps["fitted"][o["winner"]], CLIP)))
                lls_feat[o["mid"]].append(-math.log(max(p[o["winner"]], CLIP)))
            res[f"{ym[0]}-{ym[1]:02d} beta(home,away)"] = [float(beta[0]),
                                                          float(beta[1])]
        g = {k: [a - b for a, b in zip(lls_feat[k], lls_base[k])]
             for k in lls_base}
        mean, ci = boot_mean_by_group(g)
        res["logloss_feature_minus_fitted"] = {"mean": mean, "ci95": ci,
                                               "n": sum(len(v) for v in g.values())}
        out[name] = res
    return out


_KICK, _TEAMS = {}, {}


def _kick(o):
    return _KICK[o["mid"]]


def _teams(o):
    return _TEAMS[o["mid"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args(argv)
    # The environment is loaded HERE, inside main(), never at import
    # (tests/test_dialect_is_asserted.py).
    from scripts.sharp_anchor import _load_env
    _load_env()                          # reads .env and .env.local
    from scripts.confident_backtest import (elo_probabilities, load,
                                            poisson_probabilities)
    cache = os.path.join(a.cache, "mws_inputs.pkl") if a.cache else None
    if cache and os.path.exists(cache):
        with open(cache, "rb") as fh:
            d, models, hist, mcounts = pickle.load(fh)
    else:
        d = load(True, FROM, UNTIL)
        hist = stats_rows()
        dc, dc_meta = poisson_probabilities(d["matches"])
        elo = elo_probabilities(d["matches"])["corrected"]
        xg, xg_c = rate_model_preds(d["matches"], hist, "xg")
        sot, sot_c = rate_model_preds(d["matches"], hist, "sot")
        models = {"dc": dc, "elo": elo, "xg": xg, "sot": sot}
        mcounts = {"dc": dc_meta, "xg": xg_c, "sot": sot_c,
                   "elo_rated": len(elo), "fixtures": len(d["matches"])}
        if cache:
            os.makedirs(a.cache, exist_ok=True)
            with open(cache, "wb") as fh:
                pickle.dump((d, models, hist, mcounts), fh)
    for mid, m in d["matches"].items():
        _KICK[mid] = m["kickoff"]
        _TEAMS[mid] = (m["home"], m["away"])
    obs, ocounts = build_obs(d, models)
    unrated = {n: sum(1 for o in obs if o["month"] in TEST_MONTHS
                      and n in o["src"] and o["src"][n] is None)
               for n in STATS_MODELS}
    test_sets = sum(1 for o in obs if o["month"] in TEST_MONTHS)
    ev, held = evaluate(obs)
    result = {
        "registration": REGISTRATION_COMMIT,
        "model_counts": mcounts, "observation_counts": ocounts,
        "test_sets_all_priced": test_sets,
        "test_sets_unrated_by_model": unrated,
        "evaluation": ev,
        "arms": arms(obs, held),
        "features": features_stage(obs, held, hist),
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=str)
    print(f"written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
