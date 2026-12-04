"""A models-cache miss cannot change the live card's picks. Stage 47.

When the `betting-models` cache misses, the ML models are retrained (4.0-6.5
min in CI); only if that retrain also fails are they ABSENT at picks time.
The live `confident_value` rule reads market, Elo and Poisson only, so its
picks cannot move. What moves is descriptive: the agreement line, which counts
an ML vote when one exists.

This drives the live selection method `_recommendations_for_fixture` on the
deployed config, with and without the ML outputs, and requires the same picks.
It exercises the card path, so it GATES. Pure: no network, no clock, no
working tree.
"""
import copy
import pathlib

from tests.test_zero_pick_states import OVER35, PRED, _agent, _cfg, _odds_data

#: The same fixture's predictions WITH the ML models fitted. Their vote is
#: chosen to DISAGREE with Poisson, and the ensemble moves with it, so an
#: ML influence on the live rule would show.
PRED_WITH_ML = copy.deepcopy(PRED)
PRED_WITH_ML["ml"] = {"ml_average": {"home_win": 0.20, "draw": 0.25,
                                     "away_win": 0.55, "over_3.5": 0.30}}
PRED_WITH_ML["ensemble"] = dict(PRED["ensemble"], home_win=0.33,
                                away_win=0.39, **{"over_3.5": 0.47})


def _picks(pred):
    agent = _agent(_cfg(), OVER35)                 # the deployed config
    agent._should_force_pick = lambda league, cov: False
    agent._standard_shadow = {}
    agent._save_standard_shadow = lambda *a, **k: None
    recs, confident = agent._recommendations_for_fixture(
        pred, _odds_data(OVER35), "A vs B", {}, home_team_name="A",
        away_team_name="B", match_id=7, league="england/premier-league",
        kickoff=None, home_id=None, away_id=None, coverage_score=0.95,
        low_coverage=False)
    assert confident is True, "anchor: the deployed mode is confident_value"
    return recs


def _live(recs):
    return [(r.match_id, r.market, r.selection, r.odds,
             r.predicted_probability) for r in recs]


def test_the_LIVE_picks_are_IDENTICAL_with_and_without_the_ML_models():
    with_ml, without_ml = _picks(PRED_WITH_ML), _picks(PRED)
    # the anchor: the fixture produces a live pick at all
    assert _live(without_ml) and without_ml[0].selection == "Over 3.5 Goals"
    assert _live(with_ml) == _live(without_ml), (
        "the ML models changed a LIVE confident_value pick -- a models-cache "
        "miss could now alter the client card")


def test_CONTROL_the_ML_vote_DOES_reach_the_descriptive_agreement_field():
    """Proves the two prediction sets really differ where ML is read, so the
    equality above is not vacuous: the agreement check counts the ML vote on
    1X2 (the line the card prints as "Models: ... agree")."""
    calc = _agent(_cfg(), OVER35).value_calculator
    with_ml = calc._check_model_agreement(PRED_WITH_ML, "home_win",
                                          "Home Win")
    without_ml = calc._check_model_agreement(PRED, "home_win", "Home Win")
    assert with_ml != without_ml
    assert "ML" in str(with_ml) and "ML" not in str(without_ml).replace(
        "Elo", "")


def test_the_DEGRADED_notice_names_each_absent_model():
    from src.agent.betting_agent import ml_absence_notice

    class _M:
        def __init__(self, fitted):
            self.is_fitted = fitted

    class _P:
        def __init__(self, ml, goals):
            self.ml_models, self.goals_model = _M(ml), _M(goals)

    assert ml_absence_notice(_P(True, True)) is None
    assert ml_absence_notice(None) is None
    both = ml_absence_notice(_P(False, False))
    assert "1X2 ML and goals ML" in both and "DEGRADED" in both
    assert "picks are unaffected" in both
    one = ml_absence_notice(_P(True, False))
    assert one.startswith("goals ML model(s) absent")


def test_the_PICKS_run_states_the_notice_before_it_evaluates():
    src = pathlib.Path("src/agent/betting_agent.py").read_text(
        encoding="utf-8")
    picks = src[src.index('elif command == "--picks":'):]
    picks = picks[:picks.index('elif command == "--settle":')]
    assert "ml_absence_notice(" in picks
    assert "::warning title=ML models absent::" in picks
    assert picks.index("ml_absence_notice(") < picks.index(
        "agent.get_daily_picks("), "the notice must precede the evaluation"
