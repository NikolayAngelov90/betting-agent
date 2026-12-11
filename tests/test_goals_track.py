"""The goals track's pure pieces (Stage 53 B, registered 53f452b).

The study itself reads production; these hold the arithmetic it decides on:
the Dixon-Coles matrix and the markets it gives, the selection rule, the
calibration interval, and the validation's inversions. Synthetic data only.
"""
import math

import numpy as np
import pytest

from scripts import goals_market_validation as gv
from scripts import goals_track_study as g


def test_the_DC_matrix_is_a_distribution_and_RHO_ZERO_is_independent_Poisson():
    from scipy.stats import poisson
    m = g.dc_matrices(np.array([1.4, 0.6]), np.array([1.1, 2.3]), 0.0)
    assert np.allclose(m.sum(axis=(1, 2)), 1)
    assert m[0, 2, 1] == pytest.approx(
        poisson.pmf(2, 1.4) * poisson.pmf(1, 1.1), rel=1e-3)


def test_negative_RHO_moves_mass_INTO_the_draws_0_0_and_1_1():
    a = g.dc_matrices(np.array([1.3]), np.array([1.1]), 0.0)[0]
    b = g.dc_matrices(np.array([1.3]), np.array([1.1]), -0.1)[0]
    assert b[0, 0] > a[0, 0] and b[1, 1] > a[1, 1] and b[1, 0] < a[1, 0]


def test_the_MARKETS_follow_from_the_matrix():
    lh, la = 1.5, 1.2
    p = g.market_probs(g.dc_matrices(np.array([lh]), np.array([la]), 0.0))
    total = lh + la
    assert p["ou25"][0] == pytest.approx(gv.poisson_tail(total, 3), abs=1e-4)
    assert p["btts"][0] == pytest.approx(
        (1 - math.exp(-lh)) * (1 - math.exp(-la)), abs=1e-4)
    assert p["ou15"][0] > p["ou25"][0] > p["ou35"][0]


@pytest.mark.parametrize("name, hg, ag, y", [
    ("ou25", 2, 1, 1), ("ou25", 1, 1, 0), ("ou15", 1, 1, 1),
    ("ou35", 2, 2, 1), ("btts", 3, 0, 0), ("btts", 1, 1, 1)])
def test_OUTCOMES(name, hg, ag, y):
    assert g.outcome(name, hg, ag) == y


def _leg(p, price, fair, sel="Over 2.5 Goals"):
    return {"sel": sel, "market": "ou25", "yes": True, "p": p,
            "price": price, "fair": fair, "feed": "theodds"}


def test_the_RULE_band_floor_value_and_highest_probability():
    legs = [_leg(0.60, 1.80, 0.55, "Over 2.5 Goals"),      # value 1.08: ok
            _leg(0.62, 1.60, 0.60, "Under 3.5 Goals"),     # value 0.99: no
            _leg(0.55, 2.00, 0.50, "Over 1.5 Goals"),      # value 1.10: ok
            _leg(0.70, 1.45, 0.68, "Under 2.5 Goals"),     # below the band
            _leg(0.49, 2.40, 0.40, "BTTS Yes")]            # below P_MIN
    pick, skipped = g.select(legs, g.BAND, guard=True)
    assert pick["sel"] == "Over 2.5 Goals" and skipped == 0
    assert g.select(legs, g.BAND_170, guard=True)[0]["sel"] == "Over 2.5 Goals"
    assert g.select([_leg(0.55, 1.60, 0.50)], g.BAND_170, True)[0] is None


def test_the_MARKET_GUARD_skips_and_COUNTS_a_leg_far_from_the_market():
    leg = _leg(0.80, 1.90, 0.55)                           # 0.25 away
    assert g.select([leg], g.BAND, guard=True) == (None, 1)
    assert g.select([leg], g.BAND, guard=False)[0] is leg


def test_the_CALIBRATION_interval_holds_a_calibrated_count_and_not_an_overstated_one():
    ps = [0.55] * 400
    lo, hi = g.poisson_binomial_interval(ps, draws=20_000)
    assert lo < 220 < hi
    assert not lo <= 180 <= hi                              # 45% realised


def test_the_IMPLIED_TOTAL_inverts_the_Poisson_tail():
    for lam in (1.8, 2.6, 3.4):
        assert gv.implied_total(gv.poisson_tail(lam, 3)) == pytest.approx(lam, abs=1e-6)


def test_the_SPLIT_reproduces_the_total_and_the_win_difference():
    lh, la = gv.split_total(2.7, 0.25)
    assert lh + la == pytest.approx(2.7)
    assert gv.skellam_diff(lh, la) == pytest.approx(0.25, abs=1e-6)
    assert lh > la


def test_the_OVERROUND():
    assert gv.overround([1.90, 1.90]) == pytest.approx(2 / 1.9 - 1)


def test_the_IRLS_fit_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    X = np.c_[np.ones(4000), x]
    yb = (rng.random(4000) < 1 / (1 + np.exp(-(0.3 + 1.2 * x)))).astype(float)
    b, ci = g.glm_fit(X, yb, "binomial")
    assert ci[0][0] < 0.3 < ci[0][1] and ci[1][0] < 1.2 < ci[1][1]
    yp = rng.poisson(np.exp(0.2 - 0.5 * x + np.log(2.0)))
    b, ci = g.glm_fit(X, yp, "poisson", offset=np.full(4000, np.log(2.0)))
    assert ci[0][0] < 0.2 < ci[0][1] and ci[1][0] < -0.5 < ci[1][1]
