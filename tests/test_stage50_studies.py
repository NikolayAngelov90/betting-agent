"""The league-strength and injury studies' pure parts. Stage 50 B2/C2.

Both studies read the database and run once, as registered; these check the
arithmetic they rest on. Pure, non-gating.
"""
import datetime as dt
import math

import numpy as np
import pytest

from scripts import injury_study as inj
from scripts import league_strength_study as ls


def test_elo_probs_match_the_deployed_formula():
    p = ls.elo_probs(1500, 1500)
    e = 1 / (1 + 10 ** (-65 / 400))
    draw = max(0.15, 0.28 - 65 / 2000)
    assert p == pytest.approx([(1 - draw) * e, draw, (1 - draw) * (1 - e)])
    assert sum(p) == pytest.approx(1.0)


def test_goal_difference_multiplier_and_result():
    assert ls.actual_and_mult(2, 0) == (1.0, pytest.approx(math.log(3)))
    assert ls.actual_and_mult(1, 1) == (0.5, pytest.approx(math.log(2)))


def test_season_boundaries_are_1_January_and_1_July():
    got = ls._boundaries(dt.date(2025, 12, 20), dt.date(2026, 7, 2))
    assert got == [dt.date(2026, 1, 1), dt.date(2026, 7, 1)]
    assert ls.season_of(dt.date(2026, 6, 30)) == 2025
    assert ls.season_of(dt.date(2026, 7, 1)) == 2026


def test_ridge_offsets_recover_a_STRONGER_league_and_shrink():
    rows = [("A", "B", 100.0)] * 50 + [("B", "A", -100.0)] * 50
    o = ls.ridge_offsets(rows)
    # the rows say o_A - o_B = 100; ridge (lambda 20 over 100 rows) shrinks
    # it a little toward zero
    assert 85 < o["A"] - o["B"] < 100
    few = ls.ridge_offsets([("A", "B", 100.0)])
    assert few["A"] - few["B"] < 10       # one match is shrunk hard


def test_ll_rps_basics():
    ll, rps = ls.ll_rps([0.5, 0.3, 0.2], 0)
    assert ll == pytest.approx(math.log(2))
    assert rps == pytest.approx(((0.5 - 1) ** 2 + (0.8 - 1) ** 2) / 2)


def test_the_INJURY_snapshot_is_10_30_Sofia_in_UTC_across_DST():
    assert inj.snapshot_utc(dt.date(2026, 10, 10)) == dt.datetime(
        2026, 10, 10, 7, 30)                         # EEST, UTC+3
    assert inj.snapshot_utc(dt.date(2026, 11, 10)) == dt.datetime(
        2026, 11, 10, 8, 30)                         # EET, UTC+2


def test_team_state_uses_the_latest_day_within_3_days_and_a_usual_count():
    snap = dt.datetime(2026, 11, 10, 8, 30)
    by_day = {dt.date(2026, 11, 1): {1, 2}, dt.date(2026, 11, 3): {1, 2, 3},
              dt.date(2026, 11, 5): {1}, dt.date(2026, 11, 9): {1, 2, 3, 4}}
    st = inj.team_state(by_day, snap, dt.date(2026, 11, 10))
    assert st == {"out": 4, "usual": 2}
    stale = {dt.date(2026, 11, 1): {1}}
    assert inj.team_state(stale, snap, dt.date(2026, 11, 10)) is None


def test_KNOWN_WRONG_the_layer_learns_a_real_effect_and_not_noise():
    rng = np.random.default_rng(3)
    n = 3000
    x = rng.normal(size=(n, 1))
    q = np.tile([0.45, 0.27, 0.28], (n, 1))
    logits = np.log(q) + np.hstack([0.8 * x, np.zeros((n, 1)), -0.8 * x])
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=pi) for pi in p])
    B = inj.fit_layer(x, np.log(q), y)
    assert B[0, 0] > 0.5 and B[0, 2] < -0.5 and B[0, 1] == 0.0
    noise = rng.normal(size=(n, 1))
    Bn = inj.fit_layer(noise, np.log(q), y)
    assert abs(Bn[0, 0]) < 0.15 and abs(Bn[0, 2]) < 0.15
