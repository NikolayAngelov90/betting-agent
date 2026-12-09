"""OddsPapi's Pinnacle as the 1X2 anchor where no other feed prices. s5.25.

Stage 51 step 3. DRIVEN on scratch SQLite through the methods the picks path
calls, with SYNTHETIC prices. The first version of this step passed every
unit test and would have anchored nothing: `get_daily_picks` drops a fixture
with no row in `odds` before the rule sees it. `_split_priced` is that filter,
and it is driven here.
"""
import datetime as dt
from datetime import datetime, timedelta

import pytest

import src.data.database as db_mod
from src.betting import confident_value as cv
from src.data.models import (Base, Match, Odds, OddsPapiProbe,
                             OddsPapiProbeRun, Team)
from tests.test_zero_pick_states import PRED, _agent, _cfg

KO = datetime(2026, 12, 6, 15, 0)
PULL = datetime(2026, 12, 6, 8, 40)
ANCHORED, PRICED = "austria/bundesliga", "england/premier-league"
PRICES = {"home": 1.75, "draw": 3.90, "away": 5.20}


@pytest.fixture
def mgr(tmp_path):
    m = db_mod.DatabaseManager(config=type(
        "C", (), {"database": {"sqlite_path": str(tmp_path / "a.db")}})())
    Base.metadata.create_all(m.engine)
    assert not m.is_postgres
    with m.get_session() as s:
        s.add_all([Team(id=1, name="A"), Team(id=2, name="B")])
        s.flush()
        for mid, lg in ((7, ANCHORED), (8, PRICED), (9, ANCHORED)):
            s.add(Match(id=mid, home_team_id=1, away_team_id=2, league=lg,
                        match_date=KO, is_fixture=True))
        s.commit()
    return m


def _pull(mgr, mid, at=PULL, prices=PRICES, inactive=(), fixture="op1"):
    with mgr.get_session() as s:
        for oc, px in prices.items():
            s.add(OddsPapiProbe(
                probe_day=at.date(), fetched_at=at, op_fixture_id=fixture,
                match_id=mid, market="1x2", line="", outcome=oc, price=px,
                bookmaker_active=oc not in inactive))
        s.commit()


def _live(mgr, over=None):
    a = _agent(_cfg(over), [])
    a.db = mgr
    return a


# ── the rule: a fallback, never a re-anchor ───────────────────────────────

def _rows(book, home=1.75):
    return [(book, "1X2", "Home", home, PULL), (book, "1X2", "Draw", 3.9, PULL),
            (book, "1X2", "Away", 5.2, PULL)]


def test_a_slot_the_ODDS_API_anchors_is_NEVER_re_anchored():
    sets, _ = cv.build_sets(_rows("TheOddsAPI-pinnacle", 1.72)
                            + _rows("OddsPapi-pinnacle", 1.75))
    sl = cv.slots(sets)[("1X2", None, None)]
    assert sl["feed"] == "theodds" and sl["taken"][0] == 1.72
    assert "OddsPapi-pinnacle" not in sl["prices_by_book"]


def test_with_no_other_anchor_ODDSPAPI_prices_the_slot():
    sets, _ = cv.build_sets(_rows("OddsPapi-pinnacle"))
    sl = cv.slots(sets)[("1X2", None, None)]
    assert sl["feed"] == "oddspapi" and sl["taken"][0] == 1.75


# ── the rows: one pull, all legs active, before kickoff, not stale ────────

def test_the_LATEST_pull_is_used_whole(mgr):
    _pull(mgr, 7, at=PULL - timedelta(hours=3),
          prices={"home": 1.60, "draw": 4.1, "away": 6.0})
    _pull(mgr, 7)
    rows = _live(mgr)._oddspapi_anchor_rows(7, KO)
    assert {r[2]: r[3] for r in rows} == {"Home": 1.75, "Draw": 3.90,
                                          "Away": 5.20}


def test_a_SUSPENDED_leg_is_not_replaced_by_an_OLDER_pull(mgr):
    _pull(mgr, 7, at=PULL - timedelta(hours=3))
    _pull(mgr, 7, inactive=("draw",))
    assert _live(mgr)._oddspapi_anchor_rows(7, KO) == []


@pytest.mark.parametrize("at", [KO + timedelta(minutes=1),
                                KO - timedelta(hours=25)])
def test_a_pull_AFTER_kickoff_or_a_DAY_OLD_prices_nothing(mgr, at):
    _pull(mgr, 7, at=at)
    assert _live(mgr)._oddspapi_anchor_rows(7, KO) == []


# ── the slate filter ──────────────────────────────────────────────────────

def test_the_SLATE_FILTER_keeps_a_fixture_only_OddsPapi_prices(mgr):
    """7: anchored league, pulled. 8: The Odds API league, pulled, no row in
    `odds`. 9: anchored league, not pulled."""
    _pull(mgr, 7)
    _pull(mgr, 8, fixture="op2")
    assert _live(mgr)._split_priced([7, 8, 9]) == ([7], 1, [PRICED, ANCHORED])


def test_the_SLATE_FILTER_without_anchor_leagues_is_the_old_one(mgr):
    _pull(mgr, 7)
    with mgr.get_session() as s:
        s.add(Odds(match_id=8, bookmaker="TheOddsAPI-x", market_type="1X2",
                   selection="Home", odds_value=2.0, timestamp=PULL))
        s.add(Odds(match_id=9, bookmaker="Flashscore", market_type="1X2",
                   selection="Home", odds_value=2.0, timestamp=PULL))
        s.commit()
    off = {"betting.confident_value.oddspapi_anchor_leagues": []}
    assert _live(mgr, off)._split_priced([7, 8, 9]) == (
        [8], 0, [ANCHORED, ANCHORED])


def test_the_anchor_is_OFF_under_the_standard_rule(mgr):
    _pull(mgr, 7)
    a = _live(mgr, {"betting.selection_mode": "standard"})
    assert a._split_priced([7]) == ([], 0, [ANCHORED])


# ── the pick ──────────────────────────────────────────────────────────────

def _recommend(agent, league=ANCHORED, mid=7):
    return agent._recommendations_for_fixture(
        PRED, [], "A vs B", {}, home_team_name="A", away_team_name="B",
        match_id=mid, league=league, kickoff=KO, home_id=None, away_id=None,
        coverage_score=0.95, low_coverage=False)


def test_the_PICK_records_its_source_and_names_no_price(mgr):
    _pull(mgr, 7)
    a = _live(mgr, {"betting.confident_value.p_min": 0.50})
    a._standard_shadow = {}
    recs, confident = _recommend(a)
    assert confident and len(recs) == 1
    r = recs[0]
    assert (r.anchor_source, r.taken_source) == ("oddspapi", "oddspapi")
    assert r.odds == 1.75, "the internal measurement price"
    assert not r.contrarian_value
    for text in ("1.75", "3.90", "5.20", "at taken"):
        assert text not in r.reasoning, r.reasoning
    assert "oddspapi" in r.reasoning
    # the standard-rule shadow's population is unchanged: it has no
    # bookmaker price here and must not fall back to ESTIMATED odds
    assert a._standard_shadow == {}


def test_CONTROL_the_same_rows_price_NOTHING_outside_the_anchor_leagues(mgr):
    _pull(mgr, 8)
    a = _live(mgr, {"betting.confident_value.p_min": 0.50})
    recs, _ = _recommend(a, league=PRICED, mid=8)
    assert recs == []


# ── the degraded state ────────────────────────────────────────────────────

@pytest.mark.parametrize("state, want", [
    ("OK", "oddspapi=OK"), ("BUDGET_GUARD", "oddspapi=DEGRADED:BUDGET_GUARD"),
    ("FAILED", "oddspapi=DEGRADED:FAILED"),
    (None, "oddspapi=DEGRADED:NO_PULL")])
def test_the_DAY_S_STATE_is_named_and_written_to_the_run_summary(
        mgr, tmp_path, monkeypatch, state, want):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    day = dt.date(2026, 12, 6)
    if state:
        with mgr.get_session() as s:
            s.add(OddsPapiProbeRun(probe_day=day, state=state))
            s.commit()
    assert _live(mgr).price_source_states(day) == want
    text = summary.read_text(encoding="utf-8") if summary.exists() else ""
    assert ("DEGRADED" in text) is (state != "OK")


def test_an_UNREADABLE_database_is_DEGRADED_never_an_exception():
    class _Broken:
        def get_session(self):
            raise RuntimeError("down")
    a = _agent(_cfg(), [])
    a.db = _Broken()
    assert a.price_source_states(dt.date(2026, 12, 6)) == \
        "oddspapi=DEGRADED:UNREADABLE_RuntimeError"
    assert a._oddspapi_anchor_rows(7, KO) == []


def test_no_anchor_leagues_means_NO_state():
    a = _agent(_cfg({"betting.confident_value.oddspapi_anchor_leagues": []}),
               [])
    assert a.price_source_states(dt.date(2026, 12, 6)) is None


# ── the deployed list ─────────────────────────────────────────────────────

def test_the_DEPLOYED_list_is_exactly_the_leagues_the_Odds_API_does_not_price():
    """Derived, so a league dropped from or added to The Odds API's pricing
    cannot leave the anchor list behind."""
    import yaml
    from scripts.oddspapi_probe import load_mapping
    from src.scrapers.theodds_scraper import LEAGUE_TO_THEODDS_SPORT
    cfg = yaml.safe_load(open("config/config.example.yaml", encoding="utf-8"))
    excluded = set(cfg["odds_api"]["excluded_leagues"])
    want = {lg for lg in cfg["scraping"]["flashscore_leagues"]
            if lg not in LEAGUE_TO_THEODDS_SPORT or lg in excluded}
    got = cfg["betting"]["confident_value"]["oddspapi_anchor_leagues"]
    assert len(got) == len(set(got)) and set(got) == want
    assert want <= set(load_mapping()), "an anchor league has no tournament id"
