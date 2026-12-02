"""Each source's reported score is kept. Stage 39 D, 2026-12-02.

Grading reads `matches` and the last writer wins; a wrong first score left no
trace. `src.data.score_reports` now records every source's score after its
commit, in its own transaction. Driven on scratch SQLite: a report per source,
a disagreement counted with the source that graded, a failed report that
cannot touch the score, and grading that never reads the table.
"""
import datetime as dt
import pathlib
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from src.data import score_reports as sr


@pytest.fixture
def db(tmp_path, monkeypatch):
    from src.data.database import DatabaseManager
    from src.data.models import Match, Team
    monkeypatch.delenv("DATABASE_URL", raising=False)
    mgr = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "scores.db")}))
    mgr.create_tables()
    recent = dt.datetime.utcnow() - dt.timedelta(days=1)
    with mgr.get_session() as s:
        s.add_all([Team(id=1, name="A"), Team(id=2, name="B")])
        s.add(Match(id=1, home_team_id=1, away_team_id=2, league="x/y",
                    match_date=recent))
        s.add(Match(id=2, home_team_id=1, away_team_id=2, league="x/y",
                    match_date=recent - dt.timedelta(days=400)))
    return mgr


def _write(db, mid, hg, ag, source):
    from src.data.models import Match
    token = sr.SCORE_SOURCE.set(source)
    try:
        with db.get_session() as s:
            m = s.get(Match, mid)
            m.home_goals, m.away_goals = hg, ag
    finally:
        sr.SCORE_SOURCE.reset(token)


def _reports(db):
    with db.get_session() as s:
        return [tuple(r) for r in s.execute(text(
            "SELECT match_id, source, home_goals, away_goals "
            "FROM match_score_reports ORDER BY id"))]


def test_each_SOURCE_s_score_is_RECORDED_after_its_commit(db):
    _write(db, 1, 2, 1, "flashscore")
    _write(db, 1, 2, 1, "flashscore")          # same report: one row
    _write(db, 1, 2, 1, "football-data.org")
    assert _reports(db) == [(1, "flashscore", 2, 1),
                            (1, "football-data.org", 2, 1)]


def test_a_DISAGREEMENT_is_counted_with_the_source_that_GRADED(db):
    _write(db, 1, 2, 1, "flashscore")
    _write(db, 1, 1, 1, "football-data.org")   # last writer: graded 1-1
    d = sr.disagreements(db, dt.date(2020, 1, 1))
    assert d["disagreements"] == 1 and d["fixtures_reported"] == 1
    f = d["fixtures"][1]
    assert f["graded"] == (1, 1)
    assert f["graded_by"] == ["football-data.org"]
    assert f["reports"] == {"flashscore": [(2, 1)],
                            "football-data.org": [(1, 1)]}


def test_AGREEING_sources_are_not_a_disagreement(db):
    _write(db, 1, 2, 1, "flashscore")
    _write(db, 1, 2, 1, "football-data.org")
    assert sr.disagreements(db, dt.date(2020, 1, 1))["disagreements"] == 0


def test_a_FAILED_report_CANNOT_touch_the_score(db):
    """Drop the table: the report fails, the score is still written."""
    from src.data.models import Match
    with db.engine.begin() as c:
        c.execute(text("DROP TABLE match_score_reports"))
    _write(db, 1, 3, 0, "flashscore")
    with db.get_session() as s:
        m = s.get(Match, 1)
        assert (m.home_goals, m.away_goals) == (3, 0)


def test_a_HISTORICAL_backfill_is_NOT_a_report(db):
    _write(db, 2, 1, 0, "historical")
    assert _reports(db) == []


def test_GRADING_never_reads_the_table():
    src = pathlib.Path("src/agent/betting_agent.py").read_text(encoding="utf-8")
    assert "def settle_predictions" in src, "anchor: grading was read"
    assert src.count("match_score_reports") == 0
    assert src.count("MatchScoreReport") == 0


def test_the_SOURCE_falls_back_to_the_stack_and_then_to_unknown():
    assert sr.SCORE_SOURCE.get() is None
    assert sr._source_from_stack() == "unknown"
    assert set(sr.SOURCES.values()) >= {"flashscore", "football-data.org"}
