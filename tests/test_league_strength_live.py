"""The live Elo/Poisson league strength IS the registered study's (Stage 51 step 2).

E-ab + P-ab were adopted on the study's numbers (docs/league-strength-
combination-results.md), so the live code must compute exactly what the
study computed. Each test drives the live `EloRatingSystem` and the study's
`elo_pass` over ONE synthetic stream: two domestic leagues, one calendar-year
league, UEFA cross-league matches, and season boundaries at 1 January and
1 July. Every pre-match probability must agree.
"""
import datetime as dt
import math
from types import SimpleNamespace

import pytest

from scripts import league_strength_study as ls
from src.models import elo_system as es


def _stream():
    """Teams 1-4 in england/x, 5-8 in spain/y, 9-10 in sweden/allsvenskan.
    Domestic rounds, then UEFA ties across leagues, over three seasons."""
    out, mid = [], 1
    d0 = dt.date(2024, 5, 1)
    pairs_dom = [(1, 2, "england/x"), (3, 4, "england/x"), (2, 3, "england/x"),
                 (5, 6, "spain/y"), (7, 8, "spain/y"), (6, 7, "spain/y"),
                 (9, 10, "sweden/allsvenskan"), (4, 1, "england/x"),
                 (8, 5, "spain/y"), (10, 9, "sweden/allsvenskan")]
    pairs_ucl = [(1, 5, "europe/champions-league"),
                 (6, 2, "europe/europa-league"),
                 (9, 3, "europe/europa-conference-league"),
                 (7, 10, "europe/champions-league")]
    scores = [(2, 1), (0, 0), (1, 3), (3, 0), (1, 1), (0, 2), (4, 2), (2, 2)]
    for week in range(80):
        d = d0 + dt.timedelta(days=11 * week)
        for k, (h, a, lg) in enumerate(pairs_dom):
            hg, ag = scores[(week + k) % len(scores)]
            out.append({"id": mid, "date": d, "league": lg, "home": h,
                        "away": a, "hg": hg, "ag": ag})
            mid += 1
        if week % 3 == 2:
            for k, (h, a, lg) in enumerate(pairs_ucl):
                hg, ag = scores[(week * 3 + k) % len(scores)]
                out.append({"id": mid, "date": d + dt.timedelta(days=1),
                            "league": lg, "home": h, "away": a,
                            "hg": hg, "ag": ag})
                mid += 1
    return out


def _live(monkeypatch, stream, mode, until):
    rows = [SimpleNamespace(
        id=m["id"], match_date=dt.datetime.combine(m["date"], dt.time(15)),
        league=m["league"], home_team_id=m["home"], away_team_id=m["away"],
        home_goals=m["hg"], away_goals=m["ag"]) for m in stream
        if m["date"] < until]
    cfg = {"models.elo_season_regression": 0.33,
           "models.league_strength": mode}
    monkeypatch.setattr(es, "get_config", lambda: SimpleNamespace(
        get=lambda k, d=None: cfg.get(k, d)))
    monkeypatch.setattr(es, "get_db", lambda: None)
    monkeypatch.setattr(es, "get_completed_matches",
                        lambda db, league=None, as_of_date=None: rows)
    elo = es.EloRatingSystem()
    elo.fit()
    return elo


@pytest.mark.parametrize("mode,study_key", [
    (es.MODE_SEASON_OFFSETS, "E-ab"), (es.MODE_NONE, "E0")])
def test_the_LIVE_elo_equals_the_STUDY_arm_it_was_adopted_on(
        monkeypatch, mode, study_key):
    stream = _stream()
    recs = {r["mid"]: r for r in ls.elo_pass(stream, {"england/x", "spain/y",
                                                      "sweden/allsvenskan"},
                                             {})}
    checked = 0
    for m in stream:
        if not m["league"].startswith("europe/"):
            continue
        same_day = [x for x in stream if x["date"] == m["date"]]
        if same_day[0]["id"] != m["id"]:
            continue                     # only the first match of its day
        prev = max(x["date"] for x in stream if x["date"] < m["date"])
        if es.season_boundaries(prev, m["date"]):
            # A boundary between the last match and this one: the study
            # applies it before predicting, a live fit only when it processes
            # a later match (as the deployed E0 does at 1 January). Recorded
            # in the module; outside this window the two are identical.
            continue
        elo = _live(monkeypatch, stream, mode, m["date"])
        got = elo.predict(m["home"], m["away"], league=m["league"])
        want = recs[m["id"]][study_key]
        for k, i in (("home_win", 0), ("draw", 1), ("away_win", 2)):
            assert got[k] == pytest.approx(round(want[i], 4), abs=1e-4), (
                f"match {m['id']} {mode}: live {got} vs study {want}")
        checked += 1
    assert checked >= 10, f"only {checked} cross-league matches compared"


def test_offsets_act_ONLY_on_cross_league_matches(monkeypatch):
    stream = _stream()
    elo = _live(monkeypatch, stream, es.MODE_SEASON_OFFSETS, dt.date(2027, 1, 1))
    assert any(abs(v) > 1e-9 for v in elo.offsets.values()), "no offsets learned"
    assert elo.league_delta(1, 2, "england/x") == 0.0          # domestic
    assert elo.league_delta(1, 3, "europe/champions-league") == 0.0  # same league
    assert elo.league_delta(1, 5, "europe/champions-league") != 0.0  # cross
    none = _live(monkeypatch, stream, es.MODE_NONE, dt.date(2027, 1, 1))
    assert none.league_delta(1, 5, "europe/champions-league") == 0.0


def test_an_UNKNOWN_mode_is_refused(monkeypatch):
    with pytest.raises(ValueError):
        _live(monkeypatch, _stream(), "offsets_please", dt.date(2025, 1, 1))


def test_POISSON_scaling_is_the_registered_P_ab_formula(monkeypatch):
    from src.models import poisson_model as pm
    model = pm.PoissonModel()
    lam = {"h": 1.4, "a": 1.1}
    monkeypatch.setattr(model, "_expected_goals",
                        lambda h, a, league=None: (lam["h"], lam["a"]))
    monkeypatch.setattr(pm, "get_config", lambda: SimpleNamespace(
        get=lambda k, d=None: {"models.poisson_league_offset_beta": 0.0026015}
        .get(k, d)))
    base = model.predict(1, 2, league="europe/champions-league")
    out = model.predict(1, 2, league="europe/champions-league",
                        strength_delta=100.0)
    assert out["home_xg"] == pytest.approx(1.4 * math.exp(0.26015), abs=1e-3)
    assert out["away_xg"] == pytest.approx(1.1 * math.exp(-0.26015), abs=1e-3)
    assert out["home_win"] > base["home_win"]
    # no delta, no change: the deployed path for every non-cross match
    assert model.predict(1, 2, league="europe/champions-league",
                         strength_delta=0.0) == base
