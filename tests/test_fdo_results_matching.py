"""football-data.org results are matched by TEAM ID, league and day. 2027-01-01.

The results pass compared names with a string ratio (>= 0.80). "Man City" v
"Manchester City" is 0.70, so Everton v Man City, FC Porto v Nacional and
Maritimo v Braga stayed unscored while this source held their scores, and
nothing said so. Hermetic: SQLite only, names from tests/fixtures.
"""
import asyncio
import json
import pathlib
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest
from loguru import logger
from sqlalchemy import text

from src.data.database import DatabaseManager
from src.data.models import Match, MatchScoreReport, Team
from src.scrapers.footballdata_competitions import COMPETITION_MAP
from src.scrapers.footballdataorg_scraper import (FootballDataOrgScraper,
                                                  find_fdo_team)

CLUBS = json.loads(pathlib.Path("tests/fixtures/fdo_clubs_2026_27.json")
                   .read_text("utf-8"))
CODE = {v: k for k, v in COMPETITION_MAP.items()}
DAY = date(2026, 12, 29)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.delenv("DATABASE_URL", raising=False)
    path = tmp_path_factory.mktemp("fdo") / "r.db"
    mgr = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(path)}))
    assert not mgr.is_postgres, "test DB must be SQLite, not production Postgres"
    mgr.create_tables()
    with mgr.engine.begin() as c:
        c.execute(text("CREATE TABLE IF NOT EXISTS team_former_names ("
                       "name TEXT PRIMARY KEY, team_id INTEGER NOT NULL)"))
        c.execute(text("INSERT INTO team_former_names VALUES (:n, :t)"),
                  [{"n": n, "t": t} for n, t in CLUBS["former_names"]])
    with mgr.get_session() as s:
        s.add_all([Team(id=i, name=n, league=lg)
                   for i, n, lg in CLUBS["stored"]])
    yield mgr
    mp.undo()


def _club(name):
    return next({"name": n, "shortName": sh}
                for _l, n, sh, _i in CLUBS["clubs"] if n == name)


def _run(db, league, home, away, hg, ag, seed=True, day=DAY, teams=None):
    """Seed the fixture, feed one FINISHED match, return (updated, row, log)."""
    with db.get_session() as s:
        s.query(MatchScoreReport).delete()      # the score hook's rows
        s.query(Match).delete()
        if seed:
            h, a = (teams or [find_fdo_team(s, t, league).id for t in (home, away)])
            s.add(Match(home_team_id=h, away_team_id=a, league=league,
                        match_date=datetime.combine(day, datetime.min.time())
                        + timedelta(hours=20), is_fixture=True))
    sc = FootballDataOrgScraper.__new__(FootballDataOrgScraper)
    sc.enabled, sc.db = True, db

    async def fetch(_d):
        return [{"status": "FINISHED", "competition": {"code": CODE[league]},
                 "homeTeam": home, "awayTeam": away,
                 "score": {"duration": "REGULAR",
                           "fullTime": {"home": hg, "away": ag}}}]
    sc.fetch_matches = fetch
    lines = []
    sink = logger.add(lambda m: lines.append(str(m)), level="WARNING")
    try:
        n = asyncio.run(sc.update_results(dates=[day]))
    finally:
        logger.remove(sink)
    with db.get_session() as s:
        row = [(m.home_goals, m.away_goals, m.is_fixture)
               for m in s.query(Match).all()]
    return n, row, "".join(lines)


@pytest.mark.parametrize("league, home, away, home_id, away_id", [
    ("england/premier-league", "Everton FC", "Manchester City FC", 24, 34),
    ("portugal/primeira-liga", "FC Porto", "CD Nacional", 146, 138),
    ("portugal/primeira-liga", "CS Marítimo", "Sporting Clube de Braga", 610, 142),
])
def test_the_THREE_missed_matches_are_scored(db, league, home, away, home_id, away_id):
    n, row, log = _run(db, league, _club(home), _club(away), 0, 2,
                       teams=(home_id, away_id))
    assert (n, row) == (1, [(0, 2, False)]) and "match no stored" not in log


def test_EVERY_current_club_in_the_covered_leagues_resolves_to_its_row(db):
    assert len(CLUBS["clubs"]) >= 190 and len({c[0] for c in CLUBS["clubs"]}) == 9
    wrong = []
    with db.get_session() as s:
        for league, name, short, tid in CLUBS["clubs"]:
            t = find_fdo_team(s, {"name": name, "shortName": short}, league)
            if t is None or t.id != tid:
                wrong.append((name, tid, t and t.id))
    assert wrong == []


def test_an_UNSTORED_finished_match_is_COUNTED_and_WARNED_and_creates_no_team(db):
    with db.get_session() as s:
        before = s.query(Team).count()
    n, row, log = _run(db, "england/premier-league",
                       {"name": "Nowhere Town FC", "shortName": "Nowhere"},
                       _club("Everton FC"), 1, 1, seed=False)
    assert (n, row) == (0, [])
    assert "1 FINISHED match(es)" in log and "Nowhere Town FC vs Everton FC" in log
    with db.get_session() as s:
        assert s.query(Team).count() == before, "the results path created a club"


def test_the_SWAPPED_fixture_and_ANOTHER_DAY_are_not_matches(db):
    """Team ids in the wrong roles, or the right ones a day away, never take
    the score."""
    ev, mc = _club("Everton FC"), _club("Manchester City FC")
    n, row, log = _run(db, "england/premier-league", ev, mc, 0, 0, teams=(34, 24))
    assert n == 0 and row == [(None, None, True)] and "1 FINISHED" in log


def test_an_ALREADY_SCORED_match_is_neither_rewritten_nor_reported_unmatched(db):
    ev, mc = _club("Everton FC"), _club("Manchester City FC")
    _run(db, "england/premier-league", ev, mc, 0, 0)
    sc = FootballDataOrgScraper.__new__(FootballDataOrgScraper)
    sc.enabled, sc.db = True, db
    assert sc._apply_score("england/premier-league", ev, mc, DAY, 5, 5) == 0
    with db.get_session() as s:
        assert [(m.home_goals, m.away_goals) for m in s.query(Match)] == [(0, 0)]


def test_the_FLASHSCORE_results_step_trusts_its_own_marker_ONLY():
    """One score written by another source must not make the step skip the
    league's other matches (12-29..12-31)."""
    from src.agent.betting_agent import FootballBettingAgent as A

    class _DB:
        def get_session(self):
            raise AssertionError("the DB fallback was consulted")
    a = A.__new__(A)
    a.db = _DB()
    a._SCRAPED_LEAGUES_FILE = pathlib.Path("does-not-exist.json")
    assert a._get_recently_scraped_leagues(60, db_fallback=False) == set()
    src = pathlib.Path("src/agent/betting_agent.py").read_text("utf-8")
    body = src.split("async def scrape_results(", 1)[1].split("async def ", 1)[0]
    assert "minutes=60, db_fallback=False" in body
