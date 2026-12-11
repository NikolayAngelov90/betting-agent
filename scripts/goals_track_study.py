"""The goals track, run as registered. Stage 53 B.

    python -m scripts.goals_track_study --out PRIVATE_DIR

REGISTERED BEFORE ANY RESULT in docs/goals-track-registration.md (53f452b).
Every setting below is that document's; the section numbers refer to it.
Read-only against the database. Results rest on API-Football's statistics and
prices, so they go to the private reports folder, never the repository.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import pathlib
from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REGISTRATION = "53f452b"
SEED, BOOT = 20261211, 4000
CAL_FROM, CAL_UNTIL = _dt.date(2025, 7, 1), _dt.date(2026, 3, 1)
ML_FROM = _dt.date(2025, 1, 1)
DEV_FROM, DEV_UNTIL = _dt.date(2026, 3, 1), _dt.date(2026, 9, 1)
HELD_FROM, HELD_UNTIL = _dt.date(2026, 9, 1), _dt.date(2026, 12, 1)
XG_FROM = _dt.date(2026, 4, 1)
HALF_LIVES = (120, 240, 365, 540)
ALPHA, HOME_INIT = 1.0, 0.25
BETA_OFFSET = 0.0026015                      # the live P-ab scale (§2.1)
RHO_GRID = np.round(np.arange(-0.20, 0.2001, 0.005), 3)
MAXG = 10
HGB = dict(loss="poisson", max_iter=300, learning_rate=0.05,
           max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
           random_state=SEED)
BAND, BAND_170, P_MIN, VALUE, GUARD = (1.50, 3.00), (1.70, 3.00), 0.50, 1.05, 0.20
UEFA = ("europe/champions-league", "europe/europa-league",
        "europe/europa-conference-league")
MARKETS = ("ou15", "ou25", "ou35", "btts")


# ═══════════════════════════ pure helpers ══════════════════════════════════

def dc_matrices(lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """Dixon-Coles score matrices, goals 0..MAXG, rows home, cols away,
    renormalised."""
    from scipy.stats import poisson
    g = np.arange(MAXG + 1)
    ph = poisson.pmf(g[None, :], lh[:, None])
    pa = poisson.pmf(g[None, :], la[:, None])
    m = ph[:, :, None] * pa[:, None, :]
    m[:, 0, 0] *= 1 - lh * la * rho
    m[:, 0, 1] *= 1 + lh * rho
    m[:, 1, 0] *= 1 + la * rho
    m[:, 1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum(axis=(1, 2), keepdims=True)


def market_probs(m: np.ndarray) -> Dict[str, np.ndarray]:
    """P(over 1.5 / 2.5 / 3.5) and P(both score) from score matrices."""
    g = np.arange(MAXG + 1)
    tot = g[:, None] + g[None, :]
    out = {}
    for name, line in (("ou15", 1.5), ("ou25", 2.5), ("ou35", 3.5)):
        out[name] = (m * (tot > line)).sum(axis=(1, 2))
    out["btts"] = m[:, 1:, 1:].sum(axis=(1, 2))
    return out


def outcome(name: str, hg: int, ag: int) -> int:
    t = hg + ag
    return {"ou15": int(t > 1.5), "ou25": int(t > 2.5), "ou35": int(t > 3.5),
            "btts": int(hg > 0 and ag > 0)}[name]


def logloss(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_mean(v, draws: int = BOOT, seed: int = SEED):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None, [None, None]
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(1)
    return float(v.mean()), [float(np.percentile(m, 2.5)),
                             float(np.percentile(m, 97.5))]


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


def calibration(p, y) -> dict:
    """Intercept and slope of a logistic regression of y on logit(p), with
    Wald 95% intervals; and 10 equal-count bins."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    out = {"n": int(len(p)), "mean_p": float(p.mean()),
           "mean_y": float(y.mean())}
    if len(p) >= 30 and 0 < y.sum() < len(y):
        b, ci = glm_fit(np.c_[np.ones(len(p)), np.log(p / (1 - p))], y,
                        "binomial")
        out.update(intercept=float(b[0]),
                   intercept_ci95=[float(ci[0][0]), float(ci[0][1])],
                   slope=float(b[1]),
                   slope_ci95=[float(ci[1][0]), float(ci[1][1])])
    order = np.argsort(p)
    out["bins"] = [[float(p[i].mean()), float(y[i].mean()), int(len(i))]
                   for i in np.array_split(order, 10) if len(i)]
    return out


def poisson_binomial_interval(ps, draws: int = 100_000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    ps = np.asarray(ps, float)
    hits = np.zeros(draws, dtype=np.int64)
    for i in range(0, len(ps), 200):          # memory-bounded
        hits += (rng.random((draws, len(ps[i:i + 200]))) < ps[i:i + 200]).sum(1)
    return int(np.percentile(hits, 2.5)), int(np.percentile(hits, 97.5))


# ═══════════════════════════ data ══════════════════════════════════════════

def load_stream():
    from sqlalchemy import text

    from src.data.database import get_db
    with get_db().get_session() as s:
        rows = s.execute(text("""
            SELECT id, match_date, league, home_team_id, away_team_id,
                   home_goals, away_goals, home_xg, away_xg,
                   home_shots_on_target, away_shots_on_target
            FROM matches
            WHERE home_goals IS NOT NULL AND away_goals IS NOT NULL
              AND league NOT LIKE 'world/%' AND match_date >= '2021-01-01'
              AND training_exclusion_reason IS NULL
            ORDER BY match_date, id""")).fetchall()
    return [{"id": r[0], "dt": r[1], "date": r[1].date(), "league": r[2],
             "home": r[3], "away": r[4], "hg": int(r[5]), "ag": int(r[6]),
             "hxg": r[7], "axg": r[8], "hsot": r[9], "asot": r[10]}
            for r in rows]


def offsets(stream) -> Dict[int, float]:
    """Δ = o_home − o_away for every cross-league match, pre-match, from the
    live E-ab Elo (the Stage 51 study's own pass)."""
    from scripts import league_strength_study as ls
    s2 = [{"id": m["id"], "date": m["date"], "league": m["league"],
           "home": m["home"], "away": m["away"], "hg": m["hg"],
           "ag": m["ag"]} for m in stream]
    recs = ls.elo_pass(s2, set(), {})
    return ({r["mid"]: r["delta_ab"] for r in recs if r["pop"] == "cross"},
            {r["mid"]: r for r in recs})


# ═══════════════════════════ §2.1 the goal model ════════════════════════════

class GoalGLM:
    """log λ = b(comp) + h·home + a(team) − d(opp) + offset, weighted Poisson
    with an L2 penalty on a and d, fitted by L-BFGS on a sparse design."""

    def __init__(self, stream, delta: Dict[int, float], target: str = "goals"):
        from scipy import sparse
        self.target = target
        comps = sorted({m["league"] for m in stream})
        teams = sorted({m["home"] for m in stream} | {m["away"] for m in stream})
        self.ci = {c: i for i, c in enumerate(comps)}
        self.ti = {t: i for i, t in enumerate(teams)}
        C, T = len(comps), len(teams)
        self.C, self.T = C, T
        n = len(stream)
        rows, cols, vals = [], [], []
        y = np.full(2 * n, np.nan)
        off = np.zeros(2 * n)
        dates = np.empty(2 * n, dtype="datetime64[D]")
        for k, m in enumerate(stream):
            c = self.ci[m["league"]]
            for side, (t, o, g, xg) in enumerate((
                    (m["home"], m["away"], m["hg"], m["hxg"]),
                    (m["away"], m["home"], m["ag"], m["axg"]))):
                r = 2 * k + side
                rows += [r, r, r] + ([r] if side == 0 else [])
                cols += [c, C + 1 + self.ti[t], C + 1 + T + self.ti[o]] + (
                    [C] if side == 0 else [])
                vals += [1.0, 1.0, 1.0] + ([1.0] if side == 0 else [])
                if target == "goals":
                    y[r] = g
                elif xg is not None and (m["axg"] if side == 0 else m["hxg"]) is not None:
                    y[r] = float(xg)
                d = delta.get(m["id"], 0.0)
                off[r] = (BETA_OFFSET * d) if side == 0 else (-BETA_OFFSET * d)
                dates[r] = np.datetime64(m["date"])
        self.X = sparse.csr_matrix((vals, (rows, cols)),
                                   shape=(2 * n, C + 1 + 2 * T))
        self.y, self.off, self.dates = y, off, dates
        self.pen = np.r_[np.zeros(C + 1), np.ones(2 * T)]
        self.coef = None

    def fit(self, before: _dt.date, half_life: float) -> np.ndarray:
        from scipy.optimize import minimize
        age = (np.datetime64(before) - self.dates).astype(float)
        sel = (age > 0) & (age <= 5 * half_life) & ~np.isnan(self.y)
        X, y, off = self.X[sel], self.y[sel], self.off[sel]
        w = np.exp(-math.log(2) * age[sel] / half_life)
        x0 = self.coef if self.coef is not None else np.r_[
            np.full(self.C, math.log(max(np.nanmean(self.y), 0.1))), HOME_INIT,
            np.zeros(2 * self.T)]

        def f(b):
            eta = X @ b + off
            mu = np.exp(np.clip(eta, -20, 20))
            val = (w * (mu - y * eta)).sum() + 0.5 * ALPHA * (self.pen * b * b).sum()
            grad = X.T @ (w * (mu - y)) + ALPHA * self.pen * b
            return val, grad
        r = minimize(f, x0, jac=True, method="L-BFGS-B",
                     options={"maxiter": 500})
        self.coef = r.x
        return r.x

    def parts(self, coef, m) -> Tuple[float, float, float, float, float, float]:
        """λ_home, λ_away and a/d of both teams for one match."""
        C, T = self.C, self.T
        b = coef[self.ci[m["league"]]] if m["league"] in self.ci else math.log(1.3)
        h = coef[C]
        ah, dh = coef[C + 1 + self.ti[m["home"]]], -coef[C + 1 + T + self.ti[m["home"]]]
        aa, da = coef[C + 1 + self.ti[m["away"]]], -coef[C + 1 + T + self.ti[m["away"]]]
        return ah, dh, aa, da, b, h


def weekly(glm: GoalGLM, stream, delta, half_life: float,
           start: _dt.date, end: _dt.date) -> Dict[int, dict]:
    """Out-of-sample λ for every match in [start, end): the fit of the Monday
    on or before its date, on the matches before that Monday."""
    by_week = defaultdict(list)
    for m in stream:
        if start <= m["date"] < end:
            by_week[m["date"] - _dt.timedelta(days=m["date"].weekday())].append(m)
    out = {}
    glm.coef = None
    for mon in sorted(by_week):
        coef = glm.fit(mon, half_life)
        for m in by_week[mon]:
            ah, dh, aa, da, b, h = glm.parts(coef, m)
            d = delta.get(m["id"], 0.0)
            out[m["id"]] = {
                "lh": math.exp(b + h + ah - da + BETA_OFFSET * d),
                "la": math.exp(b + aa - dh - BETA_OFFSET * d),
                "ah": ah, "dh": dh, "aa": aa, "da": da,
                "rated": (m["home"] in glm.ti and m["away"] in glm.ti)}
    return out


def poisson_loglik(lam: Dict[int, dict], stream) -> float:
    from scipy.stats import poisson
    s = 0.0
    for m in stream:
        q = lam.get(m["id"])
        if q:
            s += poisson.logpmf(m["hg"], q["lh"]) + poisson.logpmf(m["ag"], q["la"])
    return float(s)


def fit_rho(lam: Dict[int, dict], stream) -> float:
    ms = [m for m in stream if m["id"] in lam]
    lh = np.array([lam[m["id"]]["lh"] for m in ms])
    la = np.array([lam[m["id"]]["la"] for m in ms])
    hg = np.clip([m["hg"] for m in ms], 0, MAXG)
    ag = np.clip([m["ag"] for m in ms], 0, MAXG)
    best = None
    for rho in RHO_GRID:
        mx = dc_matrices(lh, la, float(rho))
        ll = np.log(np.clip(mx[np.arange(len(ms)), hg, ag], 1e-12, None)).sum()
        if best is None or ll > best[1]:
            best = (float(rho), float(ll))
    return best[0]


# ═══════════════════════════ §2.2 features and the ML layer ════════════════

BASE = ["lam", "lam_opp", "att_vs_def", "opp_att_vs_def", "pts5", "pts10",
        "gf5", "ga5", "gf10", "ga10", "gfd", "gad", "o_pts5", "o_pts10",
        "o_gf5", "o_ga5", "o_gf10", "o_ga10", "o_gfd", "o_gad", "rest",
        "o_rest", "home"]
HYP = ["strength_gap", "form_gap"]
AUG = ["xgf10", "xga10", "sotf10", "sota10", "o_xgf10", "o_xga10",
       "o_sotf10", "o_sota10", "lam_xg", "lam_xg_opp"]


def team_features(stream) -> Dict[Tuple[int, int], dict]:
    """Pre-match form for (match, team), from matches strictly before the
    match's date."""
    hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=40))
    out = {}
    by_date = defaultdict(list)
    for m in stream:
        by_date[m["date"]].append(m)
    for d in sorted(by_date):
        for m in by_date[d]:
            for t in (m["home"], m["away"]):
                h = list(hist[t])
                f = {}
                for n in (5, 10):
                    last = h[-n:]
                    f[f"pts{n}"] = np.mean([x[3] for x in last]) if last else np.nan
                    f[f"gf{n}"] = np.mean([x[1] for x in last]) if last else np.nan
                    f[f"ga{n}"] = np.mean([x[2] for x in last]) if last else np.nan
                if h:
                    w = np.array([0.5 ** ((len(h) - 1 - i) / 5) for i in range(len(h))])
                    f["gfd"] = float((w * [x[1] for x in h]).sum() / w.sum())
                    f["gad"] = float((w * [x[2] for x in h]).sum() / w.sum())
                    f["rest"] = min((d - h[-1][0]).days, 30)
                else:
                    f["gfd"] = f["gad"] = np.nan
                    f["rest"] = 30
                for key, i, j in (("xg", 4, 5), ("sot", 6, 7)):
                    with_s = [x for x in h if x[i] is not None and x[j] is not None][-10:]
                    ok = len(with_s) >= 3
                    f[f"{key}f10"] = np.mean([x[i] for x in with_s]) if ok else np.nan
                    f[f"{key}a10"] = np.mean([x[j] for x in with_s]) if ok else np.nan
                f["xg_n"] = len([x for x in h if x[4] is not None and
                                 (d - x[0]).days <= 120])
                out[(m["id"], t)] = f
        for m in by_date[d]:
            hp = 3 if m["hg"] > m["ag"] else (1 if m["hg"] == m["ag"] else 0)
            ap = 3 if m["ag"] > m["hg"] else (1 if m["hg"] == m["ag"] else 0)
            hist[m["home"]].append((d, m["hg"], m["ag"], hp, _f(m["hxg"]),
                                    _f(m["axg"]), _f(m["hsot"]), _f(m["asot"])))
            hist[m["away"]].append((d, m["ag"], m["hg"], ap, _f(m["axg"]),
                                    _f(m["hxg"]), _f(m["asot"]), _f(m["hsot"])))
    return out


def _f(x):
    return None if x is None else float(x)


def ml_rows(ms, lam, lam_xg, tf) -> Tuple[List[dict], np.ndarray]:
    """Two rows per match (home, away): every feature, and the goals."""
    rows, y = [], []
    for m in ms:
        q = lam[m["id"]]
        qx = lam_xg.get(m["id"])
        fh, fa = tf[(m["id"], m["home"])], tf[(m["id"], m["away"])]
        r_h, r_a = q["ah"] - q["dh"], q["aa"] - q["da"]
        for side in (0, 1):
            me, op = (fh, fa) if side == 0 else (fa, fh)
            row = {"lam": math.log(q["lh"] if side == 0 else q["la"]),
                   "lam_opp": math.log(q["la"] if side == 0 else q["lh"]),
                   "att_vs_def": (q["ah"] - q["da"]) if side == 0 else (q["aa"] - q["dh"]),
                   "opp_att_vs_def": (q["aa"] - q["dh"]) if side == 0 else (q["ah"] - q["da"]),
                   "home": 1 - side, "rest": me["rest"], "o_rest": op["rest"],
                   "strength_gap": abs(r_h - r_a),
                   "form_gap": abs(np.nan_to_num(fh["pts5"]) - np.nan_to_num(fa["pts5"])),
                   "lam_xg": (math.log(qx["lh"] if side == 0 else qx["la"]) if qx else np.nan),
                   "lam_xg_opp": (math.log(qx["la"] if side == 0 else qx["lh"]) if qx else np.nan)}
            for k in ("pts5", "pts10", "gf5", "ga5", "gf10", "ga10", "gfd", "gad",
                      "xgf10", "xga10", "sotf10", "sota10"):
                row[k] = me[k]
                row["o_" + k] = op[k]
            rows.append(row)
            y.append(m["hg"] if side == 0 else m["ag"])
    return rows, np.asarray(y, float)


def matrix_of(rows: List[dict], feats: Sequence[str]) -> np.ndarray:
    return np.array([[r.get(f, np.nan) for f in feats] for r in rows], float)


def walk_forward_ml(train_pool, test_months, lam, lam_xg, tf, feats) -> Dict[int, Tuple[float, float]]:
    """λ_home, λ_away from the booster, per test match, refitted monthly on
    rows before the month."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = {}
    for mstart, mend in test_months:
        tr = [m for m in train_pool if ML_FROM <= m["date"] < mstart and m["id"] in lam]
        te = [m for m in train_pool if mstart <= m["date"] < mend and m["id"] in lam]
        if not tr or not te:
            continue
        rows, y = ml_rows(tr, lam, lam_xg, tf)
        model = HistGradientBoostingRegressor(**HGB).fit(matrix_of(rows, feats), y)
        rt, _ = ml_rows(te, lam, lam_xg, tf)
        pred = model.predict(matrix_of(rt, feats))
        for k, m in enumerate(te):
            out[m["id"]] = (float(pred[2 * k]), float(pred[2 * k + 1]))
    return out


def months(a: _dt.date, b: _dt.date):
    out, d = [], a
    while d < b:
        nxt = (d.replace(day=28) + _dt.timedelta(days=4)).replace(day=1)
        out.append((d, min(nxt, b)))
        d = nxt
    return out


def probs_for(lams: Dict[int, Tuple[float, float]], rho: float) -> Dict[int, Dict[str, float]]:
    ids = sorted(lams)
    if not ids:
        return {}
    lh = np.array([lams[i][0] for i in ids])
    la = np.array([lams[i][1] for i in ids])
    mp = market_probs(dc_matrices(lh, la, rho))
    return {i: {k: float(mp[k][n]) for k in MARKETS} | {"lh": float(lh[n]), "la": float(la[n])}
            for n, i in enumerate(ids)}


def market_loss(probs, stream_by_id, ids, name) -> np.ndarray:
    return logloss([probs[i][name] for i in ids],
                   [outcome(name, stream_by_id[i]["hg"], stream_by_id[i]["ag"]) for i in ids])


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    mean, ci = boot_mean(a - b)
    return {"n": int(len(a)), "mean": mean, "ci95": ci}


# ═══════════════════════════ §6 selection ═══════════════════════════════════

SEL_TO_MARKET = {"Over 1.5 Goals": ("ou15", True), "Under 1.5 Goals": ("ou15", False),
                 "Over 2.5 Goals": ("ou25", True), "Under 2.5 Goals": ("ou25", False),
                 "Over 3.5 Goals": ("ou35", True), "Under 3.5 Goals": ("ou35", False),
                 "BTTS Yes": ("btts", True), "BTTS No": ("btts", False)}


def goal_legs(priced: dict, p: Dict[str, float], eligible: set) -> List[dict]:
    """Every priced goals leg of one fixture: model p, market p, price."""
    from src.betting import confident_value as cv
    out = []
    for (market, line, side), sl in priced.items():
        for i, key in enumerate(sl["keys"]):
            sel = cv.pipeline_selection(market, key)
            if sel not in SEL_TO_MARKET:
                continue
            name, yes = SEL_TO_MARKET[sel]
            if name not in eligible:
                continue
            mp = p[name] if yes else 1 - p[name]
            out.append({"sel": sel, "market": name, "yes": yes, "p": mp,
                        "fair": sl["fair"][i], "price": sl["taken"][i],
                        "feed": sl["feed"]})
    return out


def select(legs: List[dict], band, guard: bool) -> Tuple[Optional[dict], int]:
    """The rule (§6). Returns the pick and the number of legs the guard
    skipped."""
    skipped, ok = 0, []
    for leg in legs:
        if not (band[0] <= leg["price"] <= band[1]):
            continue
        if leg["p"] < P_MIN or leg["p"] * leg["price"] < VALUE:
            continue
        if guard and abs(leg["p"] - leg["fair"]) > GUARD:
            skipped += 1
            continue
        ok.append(leg)
    return (max(ok, key=lambda x: x["p"]) if ok else None), skipped


def summarise_picks(picks: List[dict]) -> dict:
    if not picks:
        return {"picks": 0}
    won = np.array([x["won"] for x in picks], float)
    ret = np.array([x["won"] * x["price"] - 1 for x in picks], float)
    h, hci = boot_mean(won)
    r, rci = boot_mean(ret)
    by = defaultdict(int)
    for x in picks:
        by[x["sel"]] += 1
    lo, hi = poisson_binomial_interval([x["p"] for x in picks])
    return {"picks": len(picks), "by_selection": dict(by),
            "predicted": float(np.mean([x["p"] for x in picks])),
            "hit": h, "hit_ci95": hci, "avg_price": float(np.mean([x["price"] for x in picks])),
            "return": r, "return_ci95": rci,
            "hits": int(won.sum()), "hits_95_interval_under_model": [lo, hi],
            "calibrated": bool(lo <= won.sum() <= hi)}


# ═══════════════════════════ run ═══════════════════════════════════════════

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--eligible-extra", default="",
                    help="markets that passed §4, comma-separated (btts,ou15)")
    a = ap.parse_args(argv)
    from scripts.sharp_anchor import _load_env
    _load_env()                          # reads .env and .env.local
    import yaml
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("config/config.example.yaml", encoding="utf-8"))
    configured = set(cfg["scraping"]["flashscore_leagues"])
    eval_leagues = configured | set(UEFA)
    eligible = {"ou25", "ou35"} | {x for x in a.eligible_extra.split(",") if x}
    R = {"registration": REGISTRATION, "eligible_markets": sorted(eligible)}

    stream = load_stream()
    by_id = {m["id"]: m for m in stream}
    delta, elo_recs = offsets(stream)
    R["counts"] = {"stream": len(stream), "cross_league": len(delta)}
    glm = GoalGLM(stream, delta, "goals")
    cal = [m for m in stream if CAL_FROM <= m["date"] < CAL_UNTIL
           and m["league"] in eval_leagues]

    # §2.1 the half-life, then ρ, on the calibration period
    ll = {}
    for hl in HALF_LIVES:
        lam = weekly(glm, stream, delta, hl, CAL_FROM, CAL_UNTIL)
        ll[hl] = poisson_loglik(lam, cal)
        print(f"half-life {hl}: calibration log-lik {ll[hl]:.1f}", flush=True)
    hl = max(ll, key=ll.get)
    R["half_life"] = {"chosen": hl, "loglik": ll}
    lam = weekly(glm, stream, delta, hl, ML_FROM, HELD_UNTIL)
    rho = fit_rho({k: v for k, v in lam.items()
                   if CAL_FROM <= by_id[k]["date"] < CAL_UNTIL
                   and by_id[k]["league"] in eval_leagues}, cal)
    R["rho"] = rho
    print(f"chosen half-life {hl}, rho {rho}", flush=True)

    # the xG goal model (for the augmentation only)
    glm_xg = GoalGLM(stream, delta, "xg")
    lam_xg = weekly(glm_xg, stream, delta, hl, _dt.date(2026, 3, 9), HELD_UNTIL)
    tf = team_features(stream)
    pool = [m for m in stream if m["league"] in eval_leagues
            and m["id"] in lam and m["date"] >= ML_FROM]
    test_months = months(DEV_FROM, HELD_UNTIL)

    # §2.3 decisions on development
    variants = {"glm": None, "base": BASE, "base+hyp": BASE + HYP}
    preds = {}
    for name, feats in variants.items():
        if feats is None:
            lams = {k: (v["lh"], v["la"]) for k, v in lam.items()
                    if DEV_FROM <= by_id[k]["date"] < HELD_UNTIL}
        else:
            lams = walk_forward_ml(pool, test_months, lam, lam_xg, tf, feats)
        preds[name] = probs_for(lams, rho)
        print(f"variant {name}: {len(preds[name])} predictions", flush=True)
    dev_ids = sorted(i for i in preds["base"] if DEV_FROM <= by_id[i]["date"] < DEV_UNTIL
                     and i in preds["glm"] and i in preds["base+hyp"])

    def dev_loss(v):
        return (market_loss(preds[v], by_id, dev_ids, "ou25")
                + market_loss(preds[v], by_id, dev_ids, "ou35")) / 2
    hyp_test = paired(dev_loss("base+hyp"), dev_loss("base"))
    keep_hyp = hyp_test["ci95"][1] is not None and hyp_test["ci95"][1] < 0
    ml_vs_glm = paired(dev_loss("base+hyp" if keep_hyp else "base"), dev_loss("glm"))
    use_ml = ml_vs_glm["mean"] <= 0
    goals_feats = BASE + (HYP if keep_hyp else [])
    primary = ("base+hyp" if keep_hyp else "base") if use_ml else "glm"
    R["decisions"] = {"hypothesis_features": {"kept": keep_hyp, **hyp_test},
                      "ml_vs_glm": {"use_ml": use_ml, **ml_vs_glm},
                      "primary": primary, "dev_fixtures": len(dev_ids)}
    print("decisions:", json.dumps(R["decisions"]), flush=True)

    # the owner's hypothesis, directly (§2.3)
    rows = []
    for i in dev_ids:
        m, q = by_id[i], lam[i]
        fh, fa = tf[(i, m["home"])], tf[(i, m["away"])]
        rows.append((m["hg"] + m["ag"], math.log(q["lh"] + q["la"]),
                     abs((q["ah"] - q["dh"]) - (q["aa"] - q["da"])),
                     abs(np.nan_to_num(fh["pts5"]) - np.nan_to_num(fa["pts5"]))))
    arr = np.array(rows)
    b, ci = glm_fit(np.c_[np.ones(len(arr)), arr[:, 2:]], arr[:, 0], "poisson",
                    offset=arr[:, 1])
    R["hypothesis_regression"] = {
        "n": len(rows),
        "strength_gap": {"coef": float(b[1]), "ci95": [float(ci[1][0]), float(ci[1][1])]},
        "form_gap": {"coef": float(b[2]), "ci95": [float(ci[2][0]), float(ci[2][1])]}}

    # §5 the augmentation, measured
    aug = walk_forward_ml(pool, months(XG_FROM, HELD_UNTIL), lam, lam_xg, tf, goals_feats + AUG)
    goals_only = walk_forward_ml(pool, months(XG_FROM, HELD_UNTIL), lam, lam_xg, tf, goals_feats) \
        if primary != "glm" else {k: (v["lh"], v["la"]) for k, v in lam.items()
                                 if XG_FROM <= by_id[k]["date"] < HELD_UNTIL}
    pa, pg = probs_for(aug, rho), probs_for(goals_only, rho)
    common = sorted(set(pa) & set(pg))
    cover = [i for i in common if min(tf[(i, by_id[i]["home"])]["xg_n"],
                                      tf[(i, by_id[i]["away"])]["xg_n"]) >= 3]
    xg = {"fixtures": len(common), "with_xg_for_both": len(cover),
          "coverage_by_month": {}}
    for ms, me in months(XG_FROM, HELD_UNTIL):
        n_all = [i for i in common if ms <= by_id[i]["date"] < me]
        xg["coverage_by_month"][str(ms)[:7]] = [len(n_all), len([i for i in cover if i in set(n_all)])]
    for pop, ids in (("all", common), ("xg_for_both", cover)):
        xg[pop] = {}
        for name in MARKETS:
            if len(ids) < 30:
                continue
            la_, lg_ = market_loss(pa, by_id, ids, name), market_loss(pg, by_id, ids, name)
            ys = [outcome(name, by_id[i]["hg"], by_id[i]["ag"]) for i in ids]
            xg[pop][name] = {"augmented_minus_goals_only": paired(la_, lg_),
                             "calibration_goals_only": calibration([pg[i][name] for i in ids], ys),
                             "calibration_augmented": calibration([pa[i][name] for i in ids], ys)}
    R["xg_augmentation"] = xg
    print("xG measured", flush=True)

    # §2.4 simulation check, held-out fixtures of the primary model
    pp = preds[primary]
    held_all = sorted(i for i in pp if HELD_FROM <= by_id[i]["date"] < HELD_UNTIL)
    rng = np.random.default_rng(SEED)
    lh = np.array([pp[i]["lh"] for i in held_all])
    la = np.array([pp[i]["la"] for i in held_all])
    mx = dc_matrices(lh, la, rho)
    an = market_probs(mx)
    flat = mx.reshape(len(held_all), -1)
    cum = flat.cumsum(1)
    sim_err, within = [], []
    g = np.arange(MAXG + 1)
    for k in range(len(held_all)):
        d = np.minimum(np.searchsorted(cum[k], rng.random(10_000)), flat.shape[1] - 1)
        hh, aa = d // (MAXG + 1), d % (MAXG + 1)
        sim = {"ou15": (hh + aa > 1).mean(), "ou25": (hh + aa > 2).mean(),
               "ou35": (hh + aa > 3).mean(), "btts": ((hh > 0) & (aa > 0)).mean()}
        for name in MARKETS:
            p = an[name][k]
            se = math.sqrt(max(p * (1 - p), 1e-12) / 10_000)
            sim_err.append(abs(sim[name] - p))
            within.append(abs(sim[name] - p) <= 3 * se)
    R["simulation"] = {"fixtures": len(held_all), "draws": 10_000,
                       "max_abs_diff": float(max(sim_err)) if sim_err else None,
                       "share_within_3se": float(np.mean(within)) if within else None}

    # §6 evaluation on priced fixtures
    from scripts.confident_backtest import load
    from src.betting import confident_value as cv
    d = load(True, DEV_FROM, HELD_UNTIL)
    priced_ids = [i for i in d["sets"] if d["matches"][i]["league"] in configured and i in pp]
    slots = {i: cv.slots(d["sets"][i]) for i in priced_ids}
    for period, (lo_, hi_) in (("development", (DEV_FROM, DEV_UNTIL)),
                               ("held_out", (HELD_FROM, HELD_UNTIL))):
        ids = [i for i in priced_ids if lo_ <= d["matches"][i]["kickoff"].date() < hi_]
        per_market = {}
        for name in MARKETS:
            rows_ = []
            for i in ids:
                for (market, line, side), sl in slots[i].items():
                    for j, key in enumerate(sl["keys"]):
                        sel = cv.pipeline_selection(market, key)
                        if SEL_TO_MARKET.get(sel) == (name, True):
                            rows_.append((pp[i][name], sl["fair"][j],
                                          outcome(name, by_id[i]["hg"], by_id[i]["ag"])))
            if len(rows_) >= 30:
                pm, pk, ys = (np.array(x) for x in zip(*rows_))
                per_market[name] = {"fixtures": len(rows_),
                                    "model_minus_market_logloss": paired(logloss(pm, ys), logloss(pk, ys)),
                                    "model_logloss": float(logloss(pm, ys).mean()),
                                    "market_logloss": float(logloss(pk, ys).mean()),
                                    "calibration_model": calibration(pm, ys),
                                    "calibration_market": calibration(pk, ys)}
        arms = {"goals_rule": (BAND, True), "goals_rule_no_guard": (BAND, False),
                "goals_rule_floor_170": (BAND_170, True)}
        out_arms, guard_skips = {}, {}
        for arm, (band, guard) in arms.items():
            picks, skips = [], 0
            for i in ids:
                pick, s = select(goal_legs(slots[i], pp[i], eligible), band, guard)
                skips += s
                if pick:
                    name, yes = SEL_TO_MARKET[pick["sel"]]
                    y = outcome(name, by_id[i]["hg"], by_id[i]["ag"])
                    m_ = by_id[i]
                    fh, fa = tf[(i, m_["home"])], tf[(i, m_["away"])]
                    picks.append(pick | {
                        "mid": i, "won": int(y == int(yes)),
                        "lh": pp[i]["lh"], "la": pp[i]["la"],
                        "home_gf10": fh["gf10"], "home_ga10": fh["ga10"],
                        "away_gf10": fa["gf10"], "away_ga10": fa["ga10"]})
            out_arms[arm] = summarise_picks(picks) | {"guard_skips": skips}
            if arm == "goals_rule":
                guard_skips = skips
                (out_dir / f"goals-picks-{period}.json").write_text(
                    json.dumps(picks, default=str), encoding="utf-8")
        R.setdefault("evaluation", {})[period] = {"priced_fixtures": len(ids),
                                                  "per_market": per_market,
                                                  "arms": out_arms}
        print(f"{period}: {len(ids)} priced fixtures; goals rule {out_arms['goals_rule'].get('picks')} picks", flush=True)

    # §6 confident_value as live in s5.25, on the same fixtures
    R["confident_value_arm"] = confident_value_arm(d, elo_recs, priced_ids, cfg)

    # §6 the go-live verdict and the recalibration
    held = R["evaluation"]["held_out"]["arms"]["goals_rule"]
    verdict = {"calibrated": held.get("calibrated"), "picks": held.get("picks"),
               "hits": held.get("hits"), "interval": held.get("hits_95_interval_under_model"),
               "predicted_hit": held.get("predicted"), "realised_hit": held.get("hit")}
    if held.get("picks") and not held.get("calibrated"):
        verdict["overstatement_points"] = (held["predicted"] - held["hit"]) * 100
        verdict["recalibrated"] = recalibrated(pp, slots, by_id, d, priced_ids, eligible)
    R["go_live"] = verdict
    (out_dir / "goals-track-results.json").write_text(json.dumps(R, indent=1, default=str),
                                                      encoding="utf-8")
    print("written", flush=True)
    return 0


def recalibrated(pp, slots, by_id, d, priced_ids, eligible) -> dict:
    """§6: per market, logistic (intercept, slope on logit) fitted on the
    development period's priced fixtures; applied to held-out; re-selected."""
    dev = [i for i in priced_ids if d["matches"][i]["kickoff"].date() < DEV_UNTIL]
    held = [i for i in priced_ids if d["matches"][i]["kickoff"].date() >= HELD_FROM]
    coefs = {}
    for name in MARKETS:
        p = np.clip([pp[i][name] for i in dev], 1e-6, 1 - 1e-6)
        y = [outcome(name, by_id[i]["hg"], by_id[i]["ag"]) for i in dev]
        b, _ci = glm_fit(np.c_[np.ones(len(p)), np.log(p / (1 - p))], y,
                         "binomial")
        coefs[name] = [float(b[0]), float(b[1])]

    def adj(q):
        out = dict(q)
        for name in MARKETS:
            a, b = coefs[name]
            p = min(max(q[name], 1e-6), 1 - 1e-6)
            out[name] = 1 / (1 + math.exp(-(a + b * math.log(p / (1 - p)))))
        return out
    picks = []
    for i in held:
        pick, _ = select(goal_legs(slots[i], adj(pp[i]), eligible), BAND, True)
        if pick:
            name, yes = SEL_TO_MARKET[pick["sel"]]
            picks.append(pick | {"won": int(outcome(name, by_id[i]["hg"], by_id[i]["ag"]) == int(yes))})
    return {"coefficients": coefs, "held_out": summarise_picks(picks)}


def confident_value_arm(d, elo_recs, priced_ids, cfg_raw) -> dict:
    """The live s5.25 rule (E-ab + P-ab, deployed weights) on the same priced
    fixtures, as the Stage 51 backtest computed it."""
    from scripts import league_strength_study as ls
    from src.agent.betting_agent import FootballBettingAgent
    from src.betting import confident_value as cv
    from src.data.market_vocabulary import canonical
    from src.models.poisson_model import PoissonModel
    from src.utils.config import Config
    grade = FootballBettingAgent._grade_selection
    cfg = Config("config/config.example.yaml")
    rule, w = cv.rule_from_config(cfg), cv.weights_from_config(cfg)
    model = PoissonModel()
    by_week = defaultdict(list)
    for mid in priced_ids:
        k = d["matches"][mid]["kickoff"].date()
        by_week[k - _dt.timedelta(days=k.weekday())].append(mid)
    out = {"development": [], "held_out": []}
    for mon in sorted(by_week):
        model.fit(as_of_date=_dt.datetime.combine(mon, _dt.time.min))
        known = set(model._team_strengths)
        for mid in by_week[mon]:
            m = d["matches"][mid]
            r = elo_recs.get(mid) or {}
            pq = None
            if m["home"] in known and m["away"] in known:
                lh, la = model._expected_goals(m["home"], m["away"], league=m["league"])
                D = r.get("delta_ab", 0.0) or 0.0
                pq = ls.pred_from_lambdas(model, lh * math.exp(BETA_OFFSET * D),
                                          la * math.exp(-BETA_OFFSET * D), m["league"])
            e = r.get("E-ab")
            preds = {"elo": ({"home_win": e[0], "draw": e[1], "away_win": e[2]} if e else None),
                     "poisson": pq}
            legs = cv.legs_for_fixture(mid, cv.slots(d["sets"][mid]), preds, w)
            for leg in cv.select(legs, rule):
                canon = canonical(leg.key[0], leg.key[3])
                res = grade(canon[1], m["hg"], m["ag"]) if canon else None
                if res in ("win", "loss"):
                    period = "development" if m["kickoff"].date() < DEV_UNTIL else "held_out"
                    out[period].append({"sel": leg.selection, "p": leg.p,
                                        "price": leg.taken, "won": int(res == "win")})
    return {k: summarise_picks(v) for k, v in out.items()}


if __name__ == "__main__":
    raise SystemExit(main())
