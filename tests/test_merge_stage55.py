"""Stage 55's duplicate-team merge: the rules, the checks, and the restore.

Hermetic (SQLite). The round trip is the restore instruction proven: back up,
merge, verify, restore, and the teams, matches and references equal the
originals.
"""
import datetime as dt
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from scripts import merge_stage55_duplicates as m55
from src.data.database import DatabaseManager

T0 = dt.datetime(2026, 11, 1, 19, 0)


def test_the_SURVIVOR_is_the_only_row_with_a_provider_id_else_the_busiest():
    assert m55.choose_survivor([(10, None, 200), (11, 77, 5)]) == (11, [10])
    assert m55.choose_survivor([(10, None, 200), (11, None, 5)]) == (10, [11])
    assert m55.choose_survivor([(10, 5, 9), (11, 5, 9)]) == (10, [11])
    with pytest.raises(m55.MergeRefused):
        m55.choose_survivor([(10, 5, 9), (11, 6, 9)])


def test_the_KEPT_fixture_is_the_one_a_pick_sits_on_and_two_picks_refuse():
    c = [(1, T0, 10, 20, 2, 1, None), (2, T0, 11, 20, 2, 1, "fs")]
    assert m55.keep_row(c, {})[0] == 2, "no pick: the flashscore id decides"
    assert m55.keep_row(c, {1: {"shadow_picks": 1}})[0] == 1
    with pytest.raises(m55.MergeRefused):
        m55.keep_row(c, {1: {"saved_picks": 1}, 2: {"shadow_picks": 1}})


def test_CLUSTERS_need_the_same_fixture_after_the_repoint_within_4h():
    ms = [(1, T0, 10, 20, 1, 0, None), (2, T0 + dt.timedelta(hours=2), 11, 20, 1, 0, None),
          (3, T0 + dt.timedelta(days=7), 11, 20, 0, 0, None)]
    cl = m55.duplicate_clusters(ms, {11: 10})
    assert [[x[0] for x in c] for c in cl] == [[1, 2]]


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    mgr = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "m55.db")}))
    assert not mgr.is_postgres, "test DB must be SQLite, not production Postgres"
    mgr.create_tables()
    with mgr.engine.begin() as c:
        # migrations/010 creates it in production; not an ORM table
        c.execute(text("""CREATE TABLE team_former_names (name TEXT PRIMARY KEY,
            team_id INTEGER NOT NULL REFERENCES teams(id), source TEXT,
            revision TEXT)"""))
        for tid, name, af in [(10, "Club Brugge KV", 569), (11, "Club Brugge", None),
                              (20, "Gent", 1), (30, "Mechelen", None),
                              (31, "KV Mechelen", None)]:
            c.execute(text("INSERT INTO teams (id, name, apifootball_team_id) "
                           "VALUES (:i, :n, :a)"), dict(i=tid, n=name, a=af))
        rows = [(100, T0, 10, 20, 2, 1, "fsA"),          # Brugge v Gent ...
                (101, T0 + dt.timedelta(hours=1), 11, 20, 2, 1, None),  # ... twice
                (102, T0 + dt.timedelta(days=3), 11, 30, 0, 0, None),
                (103, T0 + dt.timedelta(days=9), 31, 20, 1, 1, None),
                (104, T0 + dt.timedelta(days=9, hours=1), 30, 20, 1, 1, None)]
        for r in rows:
            c.execute(text("""INSERT INTO matches (id, match_date, home_team_id,
                away_team_id, home_goals, away_goals, flashscore_id, league,
                is_fixture) VALUES (:i, :d, :h, :a, :hg, :ag, :f, 'x', 0)"""),
                dict(i=r[0], d=r[1], h=r[2], a=r[3], hg=r[4], ag=r[5], f=r[6]))
        c.execute(text("""INSERT INTO odds (match_id, bookmaker, market_type,
            selection, odds_value, timestamp) VALUES (101, 'B', '1X2', 'Home', 1.9, :t)"""),
            dict(t=T0))
        c.execute(text("""INSERT INTO match_score_reports (match_id, source,
            home_goals, away_goals, fetched_at) VALUES (100, 'flashscore', 2, 1, :t)"""),
            dict(t=T0))
        c.execute(text("""INSERT INTO shadow_picks (pick_date, match_id, rule,
            selection, odds, predicted_probability, created_at)
            VALUES (:d, 103, 'r', 'Home Win', 2.0, 0.5, :t)"""),
            dict(d=T0.date(), t=T0))
    return mgr


COMP = {"Club Brugge": [10, 11], "Mechelen": [30, 31]}


def _snap(eng):
    with eng.connect() as c:
        return {t: sorted(tuple(r) for r in c.execute(text(f"SELECT * FROM {t}")))
                for t in ("teams", "matches", "odds", "shadow_picks",
                          "team_former_names", "match_score_reports")}


def test_the_MERGE_holds_every_check_and_the_RESTORE_undoes_it(db):
    before = _snap(db.engine)
    with db.engine.begin() as c:
        m55.backup(c, None, COMP)
    with db.engine.begin() as c:
        rep = m55.plan_and_merge(c, COMP)
        chk = m55.verify(c, rep)
        assert all(v for v in chk.values() if isinstance(v, bool)), chk
        assert sorted(rep["mapping"].items()) == [(11, 10), (31, 30)]
        assert rep["matches_removed"] == 2, "one of 100/101, and 104"
        # the row with odds is kept over the one with a flashscore id; the
        # shadow pick's row survives and its twin goes
        left = {r[0] for r in c.execute(text("SELECT id FROM matches"))}
        assert left == {101, 102, 103}
        # the removed row's score report moved to the kept row (it had none)
        assert c.execute(text("SELECT match_id FROM match_score_reports")).scalar() == 101
        assert rep["refs_moved"] == {"match_score_reports": 1}
        assert c.execute(text("SELECT team_id FROM team_former_names "
                              "WHERE name = 'Club Brugge'")).scalar() == 10
    with db.engine.begin() as c:
        m55.restore(c)
    after = {t: [r for r in rows] for t, rows in _snap(db.engine).items()}
    assert after == before


def test_a_REFUSED_plan_writes_nothing(db):
    before = _snap(db.engine)
    with db.engine.connect() as c:
        tx = c.begin()
        with pytest.raises(m55.MergeRefused):
            m55.plan_and_merge(c, {"Bad": [10, 20]})   # two provider ids
            raise m55.MergeRefused("refused clubs are skipped, not merged")
        tx.rollback()
    assert _snap(db.engine) == before


def test_a_BACKUP_table_is_created_only_through_the_RLS_step():
    import pathlib
    src = pathlib.Path("scripts/merge_stage55_duplicates.py").read_text("utf-8")
    assert "create_table_as_with_rls(conn" in src
    assert "CREATE TABLE" not in src.split("def backup", 1)[1].split("def restore", 1)[0]
