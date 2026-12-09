"""The model-weights study's pure parts. Stage 49, 2026-12-09.

The study itself reads the database and runs once, as registered
(docs/model-weights-study-registration.md). These check the arithmetic it
rests on. Pure; `scripts.model_weights_study` imports nothing from `src` at
load, so this file does not gate.
"""
import datetime as dt
import math

import pytest

from scripts import model_weights_study as mws


def test_poisson_pred_is_a_proper_distribution_and_symmetric():
    p = mws.poisson_pred(1.4, 1.4)
    assert math.isclose(p["home_win"] + p["draw"] + p["away_win"], 1.0,
                        abs_tol=1e-9)
    assert math.isclose(p["home_win"], p["away_win"], abs_tol=1e-12)
    assert 0 < p["over_2.5"] < 1 and 0 < p["btts_yes"] < 1
    assert p["home_over_0.5"] == pytest.approx(1 - math.exp(-1.4))


def test_log_pool_reduces_to_one_source_and_SHARPENS_with_weight_above_one():
    a, b = [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]
    assert mws.log_pool([a, b], [1.0, 0.0]) == pytest.approx(a)
    sharp = mws.log_pool([a, b], [2.0, 0.0])
    assert sharp[0] > a[0] and math.isclose(sum(sharp), 1.0)


def test_fit_log_pool_puts_the_weight_on_the_INFORMATIVE_source():
    """Known-wrong control: a source equal to the truth must win the weight
    over pure noise."""
    import random
    rng = random.Random(1)
    obs = []
    for _ in range(600):
        p = rng.uniform(0.2, 0.8)
        truth = [p, 1 - p]
        winner = 0 if rng.random() < p else 1
        noise = rng.uniform(0.2, 0.8)
        obs.append({"src": {"good": truth, "bad": [noise, 1 - noise]},
                    "winner": winner})
    w = mws.fit_log_pool(obs, ["good", "bad"])
    assert w["good"] > 0.6 and w["bad"] < 0.2


def test_fit_rates_recovers_a_STRONGER_attack():
    d0 = dt.datetime(2026, 9, 1)
    rows = []
    for k in range(40):
        d = d0 + dt.timedelta(days=k)
        rows.append((d, "A", "B", 3.0, 1.0))
        rows.append((d, "B", "A", 1.0, 3.0))
    att, dfn, mu, hadv, seen = mws.fit_rates(rows, d0 + dt.timedelta(days=60))
    # With two teams attack and defence are not separately identified (A
    # scoring 3 fits a strong A attack OR a weak B defence); the PREDICTED
    # rates are, so those are what is checked.
    a_vs_b = mu * hadv * att["A"] * dfn["B"]
    b_vs_a = mu * att["B"] * dfn["A"]
    assert a_vs_b == pytest.approx(3.0, rel=0.05)
    assert b_vs_a == pytest.approx(1.0, rel=0.05)
    assert seen["A"] == 80


def test_metrics_and_calibration_basics():
    m = mws.metrics([0.5, 0.3, 0.2], 0, ordered=True)
    assert m["ll"] == pytest.approx(math.log(2))
    assert m["brier"] == pytest.approx(0.38)
    assert m["rps"] == pytest.approx(((0.5 - 1) ** 2 + (0.8 - 1) ** 2) / 2)
    import random
    rng = random.Random(2)
    pairs = []
    for _ in range(4000):
        p = rng.uniform(0.05, 0.95)
        pairs.append((p, 1 if rng.random() < p else 0))
    c = mws.calibration(pairs)
    assert abs(c["slope"] - 1) < 0.15 and abs(c["intercept"]) < 0.15


def test_tiers_follow_the_registration():
    assert mws.tier("england/championship") == "rest"
    assert mws.tier("england/premier-league") == "top"
    assert mws.tier("europe/champions-league") == "top"
