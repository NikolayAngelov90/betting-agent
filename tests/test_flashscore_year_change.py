"""A Flashscore result that shows a day and no time. 2027-01-01 (Stage 57).

Flashscore drops the kickoff time from a row whose year is not the current
one ("31.12.2026"), so on 1 January all 696 December results were refused.
Such a row now scores the ONE stored fixture with those teams, league and day,
and never creates a match or a team, moves a kickoff or rewrites a score.
Hermetic: SQLite and stub elements.
"""
from datetime import date, datetime
from types import SimpleNamespace

import pytest
from loguru import logger

from src.data.database import DatabaseManager
from src.data.models import Match, Team
from src.scrapers import flashscore_scraper as fsm
from src.scrapers.flashscore_scraper import FlashscoreScraper

LG = "portugal/primeira-liga"
NYE = datetime(2026, 12, 31, 12, 0)


class _El:
    """A result row: its text, two scores, and no link."""

    def __init__(self, text, hg=3, ag=1):
        self.text, self._scores = text, (hg, ag)

    def find_elements(self, _by, sel):
        return ([SimpleNamespace(text=str(x)) for x in self._scores]
                if sel == "event__score" else [])

    def find_element(self, _by, _sel):
        raise LookupError("no link")


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    mgr = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "fs.db")}))
    assert not mgr.is_postgres, "test DB must be SQLite, not production Postgres"
    mgr.create_tables()
    with mgr.get_session() as s:
        s.add_all([Team(id=1, name="FC Porto", league=LG),
                   Team(id=2, name="Nacional", league=LG)])
    return mgr


@pytest.fixture
def fs(monkeypatch):
    f = FlashscoreScraper.__new__(FlashscoreScraper)
    f._unparseable_dates = 0
    monkeypatch.setattr(f, "_parse_team_names",
                        lambda el: ("FC Porto", "Nacional"), raising=False)
    return f


@pytest.fixture
def new_year(monkeypatch):
    """Today is 1 January 2027, for the day parser."""
    class _D(date):
        @classmethod
        def today(cls):
            return date(2027, 1, 1)
    monkeypatch.setattr(fsm, "date", _D)


def _store(db, *rows):
    """rows: (id, kickoff, home_id, away_id, hg, ag). Noon kickoffs keep the
    local calendar day equal to the UTC one wherever the test runs."""
    with db.get_session() as s:
        s.add_all([Match(id=i, match_date=ko, league=LG, home_team_id=h,
                         away_team_id=a, home_goals=hg, away_goals=ag,
                         is_fixture=hg is None) for i, ko, h, a, hg, ag in rows])


def _row(db, mid):
    with db.get_session() as s:
        m = s.get(Match, mid)
        return m.home_goals, m.away_goals, m.is_fixture, m.match_date


def _score(db, fs, text):
    """Parse one row and score by day; (state, warnings)."""
    got, lines = fs._parse_match_element(_El(text)), []
    sink = logger.add(lambda m: lines.append(str(m)), level="WARNING")
    try:
        with db.get_session() as s:
            state = fs._score_by_day(s, got, LG)
    finally:
        logger.remove(sink)
    return state, "".join(lines)


@pytest.mark.parametrize("text", ["31.12.2026\nFC Porto\nNacional\n3\n1",
                                  "31.12.\nFC Porto\nNacional\n3\n1"])
def test_31_DECEMBER_seen_on_1_JANUARY_is_scored_and_the_KICKOFF_is_kept(
        db, fs, new_year, text):
    _store(db, (10, NYE, 1, 2, None, None))
    got = fs._parse_match_element(_El(text))
    assert got["match_date"] is None and got["match_day"] == date(2026, 12, 31)
    assert _score(db, fs, text)[0] == "scored"
    assert _row(db, 10) == (3, 1, False, NYE)


def test_the_SAME_PAIRING_twice_in_a_season_takes_the_one_of_THAT_day(
        db, fs, new_year):
    """The same fixture on another day, and the reverse one on this day."""
    _store(db, (10, NYE, 1, 2, None, None),
           (11, datetime(2026, 9, 1, 12, 0), 1, 2, None, None),
           (12, datetime(2026, 12, 31, 13, 0), 2, 1, None, None))
    assert _score(db, fs, "31.12.2026")[0] == "scored"
    assert [_row(db, i)[0] for i in (10, 11, 12)] == [3, None, None]


def test_TWO_stored_fixtures_that_fit_write_NOTHING_and_are_NAMED(
        db, fs, new_year):
    _store(db, (10, NYE, 1, 2, None, None),
           (11, datetime(2026, 12, 31, 13, 0), 1, 2, None, None))
    state, log = _score(db, fs, "31.12.2026")
    assert state == "ambiguous" and "[10, 11]" in log and "nothing written" in log
    assert _row(db, 10)[0] is None and _row(db, 11)[0] is None


def test_it_never_CREATES_a_match_or_a_team_nor_REWRITES_a_score(
        db, fs, new_year, monkeypatch):
    assert _score(db, fs, "31.12.2026")[0] == "no_fixture"
    monkeypatch.setattr(fs, "_parse_team_names", lambda el: ("Nowhere", "Nacional"))
    assert _score(db, fs, "31.12.2026")[0] == "no_fixture"
    with db.get_session() as s:
        assert (s.query(Match).count(), s.query(Team).count()) == (0, 2)
    monkeypatch.setattr(fs, "_parse_team_names", lambda el: ("FC Porto", "Nacional"))
    _store(db, (10, NYE, 1, 2, 2, 2))
    state, log = _score(db, fs, "31.12.2026")
    assert state == "score_differs" and "never rewritten" in log
    assert _row(db, 10)[:2] == (2, 2)


@pytest.mark.parametrize("text", ["02.01. 20:30", "02.01.2027 20:30"])
def test_an_ORDINARY_in_year_row_keeps_its_kickoff_path(fs, monkeypatch, text):
    class _DT(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 5, 9, 0)
    monkeypatch.setattr(fsm, "datetime", _DT)
    got = fs._parse_match_element(_El(text + "\nFC Porto\nNacional"))
    assert got["match_day"] is None
    assert got["match_date"] == datetime(2027, 1, 2, 20, 30)


def test_a_row_with_NEITHER_is_still_refused(fs):
    assert fs._parse_match_element(_El("FC Porto\nNacional")) is None
    assert fs._unparseable_dates == 1


def test_the_DAY_parser():
    p, t = FlashscoreScraper._parse_result_day, date(2027, 1, 1)
    assert p("30.12.2026", t) == date(2026, 12, 30)
    assert p("30.12.", t) == date(2026, 12, 30), "the year that is not ahead"
    assert p("30.12. 20:45", t) is None, "a time belongs to the kickoff path"
    assert p("30.12.2026 20:45", t) is None
    assert p("05.03.2027", t) is None, "a finished match is never in the future"
    assert p("29.02.", date(2030, 1, 1)) is None and p("3 - 1", t) is None
