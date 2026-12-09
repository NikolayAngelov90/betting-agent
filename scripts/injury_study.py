"""Injuries measured before any producer is rebuilt. Stage 50 C2.

REGISTERED BEFORE ANY RESULT, in docs/injury-study-registration.md
(commit 9f548fb). Read-only. The observations come from API-Football, so
results go to the private reports folder, never to the repository.

    python -m scripts.injury_study --out results.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
from collections import defaultdict
from statistics import median
from typing import Dict, List, Optional, Tuple

import numpy as np

REGISTRATION_COMMIT = "9f548fb"
FROM, UNTIL = _dt.date(2026, 8, 28), _dt.date(2026, 11, 30)
TEST_MONTHS = ((2026, 10), (2026, 11))
TRAIN_FROM = (2026, 9)
MAX_AGE_DAYS, USUAL_DAYS, USUAL_MIN = 3, 30, 3
MIN_TRAIN, BOOT, SEED, CLIP = 300, 4000, 20261209, 1e-6
FEATURES = ("out_diff", "out_change_diff", "out_home_away")


def snapshot_utc(day: _dt.date) -> _dt.datetime:
    """10:30 Europe/Sofia on `day`, as naive UTC."""
    from zoneinfo import ZoneInfo
    local = _dt.datetime.combine(day, _dt.time(10, 30),
                                 tzinfo=ZoneInfo("Europe/Sofia"))
    return local.astimezone(_dt.timezone.utc).replace(tzinfo=None)


def team_state(obs_by_day: Dict[_dt.date, set], snap: _dt.datetime,
               match_day: _dt.date) -> Optional[dict]:
    """Pure. `obs_by_day`: {observation day: set of player ids seen before
    the snapshot}. Latest day within MAX_AGE_DAYS; usual = median count over
    the prior USUAL_DAYS (at least USUAL_MIN days) before that latest day."""
    days = sorted(d for d in obs_by_day if d <= snap.date())
    if not days:
        return None
    last = days[-1]
    if (match_day - last).days > MAX_AGE_DAYS:
        return None
    out = len(obs_by_day[last])
    prior = [len(obs_by_day[d]) for d in days[:-1]
             if (last - d).days <= USUAL_DAYS]
    usual = median(prior) if len(prior) >= USUAL_MIN else None
    return {"out": out, "usual": usual}


def features(sh: dict, sa: dict) -> Dict[str, List[float]]:
    f = {"out_diff": [sh["out"] - sa["out"]],
         "out_home_away": [sh["out"], sa["out"]]}
    if sh["usual"] is not None and sa["usual"] is not None:
        f["out_change_diff"] = [(sh["out"] - sh["usual"])
                                - (sa["out"] - sa["usual"])]
    return f


def fit_layer(X: np.ndarray, off: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multinomial layer: logit_i = log q_i + x . b_i, draw the reference.
    Returns B with shape (n_features, 3), column 1 (draw) zero."""
    from scipy.optimize import minimize
    k = X.shape[1]

    def unpack(v):
        B = np.zeros((k, 3))
        B[:, 0], B[:, 2] = v[:k], v[k:]
        return B

    def nll(v):
        s = off + X @ unpack(v)
        s = s - s.max(1, keepdims=True)
        return float(-np.mean(s[np.arange(len(y)), y]
                              - np.log(np.exp(s).sum(1))))
    return unpack(minimize(nll, np.zeros(2 * k), method="L-BFGS-B").x)


def apply_layer(B: np.ndarray, x: List[float], q: List[float]) -> List[float]:
    s = np.log(np.clip(np.array(q), CLIP, 1)) + np.array(x) @ B
    p = np.exp(s - s.max())
    return list(p / p.sum())


def metrics(p, w):
    y = [1.0 if i == w else 0.0 for i in range(3)]
    ll = -math.log(max(p[w], CLIP))
    brier = sum((a - b) ** 2 for a, b in zip(p, y))
    c1, c2 = p[0] - y[0], p[0] + p[1] - y[0] - y[1]
    return ll, brier, (c1 * c1 + c2 * c2) / 2


def boot(vals, draws=BOOT, seed=SEED):
    v = np.asarray(vals)
    if not len(v):
        return None, [None, None]
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(1)
    return float(v.mean()), [float(np.percentile(m, 2.5)),
                             float(np.percentile(m, 97.5))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from scripts.sharp_anchor import _load_env
    _load_env()                          # reads .env and .env.local
    from sqlalchemy import text

    from scripts.confident_backtest import load
    from scripts.model_weights_study import build_obs
    from src.data.database import get_db
    d = load(True, FROM, UNTIL)
    obs, _c = build_obs(d, {"dc": {}, "elo": {}, "xg": {}, "sot": {}})
    obs = [o for o in obs if o["family"] == "1X2"]
    with get_db().get_session() as s:
        rows = s.execute(text(
            "SELECT team_id, player_id, observed_at FROM injury_observations"
        )).fetchall()
    by_team = defaultdict(list)
    for t, p, at in rows:
        by_team[t].append((at, p))
    counts = defaultdict(int)
    data = []
    for o in obs:
        m = d["matches"][o["mid"]]
        snap = snapshot_utc(m["kickoff"].date())
        st = []
        for team in (m["home"], m["away"]):
            per_day = defaultdict(set)
            for at, pid in by_team.get(team, ()):
                if at < snap:
                    per_day[at.date()].add(pid)
            st.append(team_state(per_day, snap, m["kickoff"].date()))
        if st[0] is None or st[1] is None:
            counts["no_state_for_a_team"] += 1
            continue
        counts["with_state"] += 1
        data.append((o, features(st[0], st[1])))
    out = {"registration": REGISTRATION_COMMIT, "counts": dict(counts),
           "priced_1x2_matches": len(obs), "results": {}}
    for feat in FEATURES:
        for ref in ("m0a", "m0b"):
            diffs, base_m, lay_m, skipped = [], [], [], []
            for ym in TEST_MONTHS:
                train = [(o, f) for o, f in data if feat in f
                         and TRAIN_FROM <= o["month"] < ym]
                test = [(o, f) for o, f in data if feat in f
                        and o["month"] == ym]
                if len(train) < MIN_TRAIN or not test:
                    skipped.append({"month": f"{ym[0]}-{ym[1]:02d}",
                                    "train": len(train), "test": len(test)})
                    continue
                X = np.array([f[feat] for _o, f in train], dtype=float)
                off = np.log(np.clip(np.array([o["src"][ref] for o, _f in
                                               train]), CLIP, 1))
                y = np.array([o["winner"] for o, _f in train])
                B = fit_layer(X, off, y)
                for o, f in test:
                    q = o["src"][ref]
                    p = apply_layer(B, f[feat], q)
                    mb, ml = metrics(q, o["winner"]), metrics(p, o["winner"])
                    base_m.append(mb)
                    lay_m.append(ml)
                    diffs.append(ml[0] - mb[0])
            entry = {"skipped": skipped, "n_test": len(diffs)}
            if diffs:
                mean, ci = boot(diffs)
                sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None
                entry.update({
                    "logloss_layer_minus_ref": {"mean": mean, "ci95": ci},
                    "sd": sd,
                    "mde": 2.8 * sd / math.sqrt(len(diffs)) if sd else None,
                    "ref": {"ll": float(np.mean([x[0] for x in base_m])),
                            "brier": float(np.mean([x[1] for x in base_m])),
                            "rps": float(np.mean([x[2] for x in base_m]))},
                    "layer": {"ll": float(np.mean([x[0] for x in lay_m])),
                              "brier": float(np.mean([x[1] for x in lay_m])),
                              "rps": float(np.mean([x[2] for x in lay_m]))}})
            out["results"][f"{feat} on {ref}"] = entry
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
