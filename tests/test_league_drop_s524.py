"""s5.24: The Odds API prices the card alone, inside 400 credits/month.

The operator's decisions of 2026-11-29, after API-Football's suspension:
closing-line capture is retired (switchable), and only as many leagues are
dropped from Odds API PRICING as fit the 400-credit pool, ranked by s5.23
picks lost per credit saved. Discovery, settlement and the shadow are
untouched. Driven where it can be: the league selection on scratch SQLite,
the closing-line switch through the script's own `main`.
"""
import datetime as dt
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from src.scrapers.theodds_scraper import LEAGUE_TO_THEODDS_SPORT

DEPLOYED = yaml.safe_load(open("config/config.example.yaml",
                               encoding="utf-8"))["odds_api"]

#: THE BASIS, recorded with its population. `measured` 2026-11-29 from the
#: fixture record 2026-10-30..11-28 (24 days with fixtures in mapped leagues;
#: the November international break is inside it), one request per league per
#: fixture-day at 2 credits; picks are s5.23, 2026-11-15..11-28 (14 days,
#: n=102, grain=pick, priced 90/102 by API-Football).
BASIS = {
    "refresh_all_mapped": 518, "closing_lines_november": 92, "pool": 400,
    "dropped": {"england/league-two": (14, 0), "norway/eliteserien": (20, 0),
                "poland/ekstraklasa": (24, 1), "austria/bundesliga": (20, 1),
                "denmark/superliga": (20, 1), "sweden/allsvenskan": (20, 1)},
    "picks_14d": 102, "no_odds_api_coverage_picks_14d": 2,
}
NO_COVERAGE = ("romania/liga-1", "bulgaria/efbet-league",
               "finland/veikkausliiga")


def test_the_DEPLOYED_drop_is_the_recorded_list_and_FITS_the_pool():
    assert list(DEPLOYED["excluded_leagues"]) == list(BASIS["dropped"])
    saved = sum(c for c, _p in BASIS["dropped"].values())
    assert saved == 118
    assert BASIS["refresh_all_mapped"] - saved <= BASIS["pool"], (
        "the drop does not fit the pool")
    # and it is the SMALLEST such drop: without its last league it misses
    last = list(BASIS["dropped"].values())[-1][0]
    assert BASIS["refresh_all_mapped"] - (saved - last) > BASIS["pool"]
    assert DEPLOYED["safety_margin_credits"] == 50
    assert DEPLOYED["closing_line_capture"] is False


def test_every_dropped_league_is_a_REAL_saving_and_none_is_UNCOVERED():
    """A league The Odds API never fetches saves nothing by being dropped."""
    for lg in DEPLOYED["excluded_leagues"]:
        assert lg in LEAGUE_TO_THEODDS_SPORT, f"{lg} saves no credit"
    assert set(DEPLOYED["excluded_leagues"]) & set(NO_COVERAGE) == set()
    for lg in ("romania/liga-1",):
        assert lg not in LEAGUE_TO_THEODDS_SPORT, "anchor: Romania is uncovered"


def test_PICKS_PER_DAY_before_and_after_on_the_recorded_basis():
    """Attribution by league on the AF-priced fortnight -- an upper bound on
    an Odds-API-only yield, stated as such."""
    lost = sum(p for _c, p in BASIS["dropped"].values())
    before = (BASIS["picks_14d"] - BASIS["no_odds_api_coverage_picks_14d"]) / 14
    after = (BASIS["picks_14d"] - BASIS["no_odds_api_coverage_picks_14d"]
             - lost) / 14
    assert (round(before, 2), round(after, 2)) == (7.14, 6.86)


# ── the league selection, driven ─────────────────────────────────────────────

def _db_with_today(tmp_path, monkeypatch, leagues):
    from src.data.database import DatabaseManager
    from src.data.models import Match, Team
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "drop.db")}))
    db.create_tables()
    noon = dt.datetime.combine(_DAY, dt.time(15, 0))
    with db.get_session() as s:
        s.add_all([Team(id=1, name="A"), Team(id=2, name="B")])
        for i, lg in enumerate(leagues, start=1):
            s.add(Match(id=i, home_team_id=1, away_team_id=2, league=lg,
                        match_date=noon, is_fixture=True))
    return db


#: A FIXED DAY, NOT THE CLOCK: this file gates the card, and a test that
#: reads `date.today()` twice can straddle midnight.
_DAY = dt.date(2026, 12, 1)


class _FixedDate(dt.date):
    @classmethod
    def today(cls):
        return _DAY


def _selected(db, excluded):
    import src.scrapers.theodds_scraper as tos
    from src.scrapers.theodds_scraper import TheOddsScraper
    s = TheOddsScraper.__new__(TheOddsScraper)
    s.db = db
    s.config = SimpleNamespace(get=lambda k, d=None: {
        "odds_api.excluded_leagues": excluded}.get(k, d))
    with patch.object(tos, "date", _FixedDate):
        return sorted(s._leagues_with_today_fixtures())


def test_DRIVEN_the_dropped_leagues_are_NOT_FETCHED_and_the_rest_ARE(
        tmp_path, monkeypatch):
    leagues = ["england/premier-league", "england/league-two",
               "sweden/allsvenskan", "italy/serie-a", "romania/liga-1"]
    db = _db_with_today(tmp_path, monkeypatch, leagues)
    assert _selected(db, DEPLOYED["excluded_leagues"]) == [
        "england/premier-league", "italy/serie-a"]


def test_KNOWN_WRONG_an_EMPTY_list_restores_every_covered_league(
        tmp_path, monkeypatch):
    """The restoration path: `excluded_leagues: []` fetches them all again,
    and an uncovered league stays out because it was never covered."""
    leagues = ["england/premier-league", "england/league-two",
               "sweden/allsvenskan", "romania/liga-1"]
    db = _db_with_today(tmp_path, monkeypatch, leagues)
    assert _selected(db, []) == ["england/league-two",
                                 "england/premier-league",
                                 "sweden/allsvenskan"]


# ── closing-line capture, retired and switchable ─────────────────────────────

class _Constructed(Exception):
    pass


def _run_capture(enabled, monkeypatch):
    import scripts.refresh_and_capture as rc
    cfg = SimpleNamespace(get=lambda k, d=None: {
        "odds_api.closing_line_capture": enabled}.get(k, d))
    monkeypatch.setattr(rc, "_load_env", lambda: None)
    monkeypatch.setattr("sys.argv", ["refresh_and_capture"])
    with patch("src.utils.config.get_config", return_value=cfg), \
            patch("src.scrapers.theodds_scraper.TheOddsScraper",
                  side_effect=_Constructed("a refresh was started")), \
            patch("src.data.database.get_db",
                  side_effect=_Constructed("the database was opened")):
        rc.main()


def test_DRIVEN_RETIRED_capture_spends_NOTHING(monkeypatch, capsys):
    _run_capture(False, monkeypatch)
    assert "closing-line capture RETIRED" in capsys.readouterr().out


def test_KNOWN_WRONG_the_switch_ON_starts_a_refresh(monkeypatch):
    """The control: with the switch on, the same driver reaches the refresh
    -- so the test above passes because the switch stops it, not because the
    driver never gets there."""
    with pytest.raises(_Constructed):
        _run_capture(True, monkeypatch)
