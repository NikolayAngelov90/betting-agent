"""The composition record: which provider anchored and priced every pick.

Stage 51 step 4 (s5.25). Stage 50's guard DERIVED it on the reporting side;
the picks run records it now, on picks and shadow picks, and the weekly
report splits the current cohort by it. Driven on scratch SQLite with
synthetic prices.
"""
import datetime as dt
from datetime import datetime, timedelta

import pytest

import src.data.database as db_mod
from scripts import confident_backtest as cb
from scripts import source_composition as sc
from src.data.models import Base, Match, Odds, ShadowPick, Team
from tests.test_zero_pick_states import PRED, _agent, _cfg, _odds_data

T = datetime(2026, 12, 10, 8, 30)
KO = T + timedelta(hours=7)


@pytest.fixture
def mgr(tmp_path):
    m = db_mod.DatabaseManager(config=type(
        "C", (), {"database": {"sqlite_path": str(tmp_path / "c.db")}})())
    Base.metadata.create_all(m.engine)
    assert not m.is_postgres
    with m.get_session() as s:
        s.add_all([Team(id=1, name="A"), Team(id=2, name="B")])
        s.flush()
        s.add(Match(id=7, home_team_id=1, away_team_id=2, match_date=KO,
                    league="england/premier-league"))
        s.commit()
    return m


def _book(name, home=2.10):
    return [(name, "1X2", "Home", home, T), (name, "1X2", "Draw", 3.5, T),
            (name, "1X2", "Away", 3.6, T)]


def _store(mgr, rows):
    with mgr.get_session() as s:
        for bm, mt, sel, v, t in rows:
            s.add(Odds(match_id=7, bookmaker=bm, market_type=mt,
                       selection=sel, odds_value=v, timestamp=t))
        s.commit()


def test_a_LIVE_pick_records_its_anchor_and_taken_sources():
    rows = _book("TheOddsAPI-pinnacle") + _book("TheOddsAPI-betfair", 2.12)
    a = _agent(_cfg({"betting.confident_value.p_min": 0.30}), rows)
    recs, _ = a._select_recommendations(
        PRED, _odds_data(rows), "A vs B", {}, home_team_name="A",
        away_team_name="B", match_id=7, league="england/premier-league",
        kickoff=KO)
    assert recs and recs[0].anchor_source == "theodds"
    assert recs[0].taken_source == "theodds"


def test_a_SHADOW_pick_is_STORED_with_its_sources(mgr):
    """The standard rule's price is a median over EVERY feed's books, so both
    providers are named; the anchor is the one feed with a Pinnacle."""
    rows = _book("TheOddsAPI-pinnacle") + _book("Bet365", 2.2)
    _store(mgr, rows)
    a = _agent(_cfg(), rows)
    a.db = mgr
    del a._odds_rows_with_time              # the real read, from `mgr`
    a._standard_shadow = {7: [a.value_calculator._build_pick(
        PRED, PRED["ensemble"], {}, "A vs B", 7, "england/premier-league",
        _odds_data(rows), "1X2", "Home Win", 0.55, "home_win", 2.15,
        home_team_name="A", away_team_name="B")]}
    assert a._save_standard_shadow(dt.date(2026, 12, 10)) == 1
    with mgr.get_session() as s:
        row = s.query(ShadowPick.selection, ShadowPick.anchor_source,
                      ShadowPick.taken_source).one()
    assert tuple(row) == ("Home Win", "theodds", "apifootball+theodds")


def test_an_UNANCHORED_or_UNREADABLE_fixture_records_NOTHING_and_never_raises():
    a = _agent(_cfg(), _book("Bet365"))     # no Pinnacle in the feed
    assert a._composition_for(7, "Home Win") == (None, "apifootball")
    dc = _agent(_cfg(), [("Bet365", "double_chance", "Double Chance 1X",
                          1.4, T)])         # not a live-rule market
    assert dc._composition_for(7, "Double Chance 1X") == (None, "apifootball")

    def _down(*_a, **_k):
        raise RuntimeError("down")
    a._odds_rows_with_time = _down
    assert a._composition_for(7, "Home Win") == (None, None)


# ── the report reads the record ──────────────────────────────────────────

def test_the_RECORDED_label_has_the_DERIVED_one_s_form():
    assert sc.recorded_key("theodds", "theodds") == sc.composition_key(
        "theodds", ["TheOddsAPI-pinnacle"])
    assert sc.recorded_key("oddspapi", "oddspapi") == \
        "anchor=oddspapi;taken=oddspapi"
    assert sc.recorded_key(None, None) is None, "not recorded: derive it"
    assert sc.recorded_key(None, "theodds") == "anchor=none;taken=theodds"


def test_DEGRADED_days_are_the_LAST_state_of_each_day():
    D = dt.date
    assert sc.degraded_days([
        (D(2026, 12, 10), "oddspapi=DEGRADED:NO_PULL"),
        (D(2026, 12, 10), "oddspapi=OK"),            # a later run recovered
        (D(2026, 12, 11), "oddspapi=DEGRADED:BUDGET_GUARD"),
        (D(2026, 12, 12), None)]) == {
            "2026-12-11": "oddspapi=DEGRADED:BUDGET_GUARD"}


def _measure(cohort, today, start):
    return {"cohort": cohort, "live": {"n": 1}}


def test_the_WEEKLY_block_splits_the_CURRENT_cohort_by_composition():
    asked = []
    split = {"split": {"pick": {"anchor=oddspapi;taken=oddspapi": {}}}}
    r = cb.prospective_by_cohort(
        today=dt.date(2026, 12, 14), measure=_measure,
        disagreements=lambda since: {}, candidate=lambda: {}, news=lambda: {},
        composition=lambda v: asked.append(v) or split)
    assert asked == [cb.COHORTS_REPORTED[-1][1]], "the current cohort, once"
    assert r["weekly"]["composition"] == split


def test_an_UNREADABLE_composition_never_fails_the_report():
    def _boom(_v):
        raise RuntimeError("x")
    r = cb.prospective_by_cohort(today=dt.date(2026, 12, 14),
                                 measure=_measure,
                                 disagreements=lambda since: {},
                                 candidate=lambda: {}, news=lambda: {},
                                 composition=_boom)
    assert r["weekly"]["composition"] == {"state": "UNEVALUATED",
                                          "why": "RuntimeError"}
