"""`create_tables_with_rls`: RLS on exactly the tables a call created.

Stage 44, 2026-12-03. This exercises `src/data/database.py`, which is on the
card path, so it gates. It needs no network, clock or working tree: SQLite
in a temp directory, and the PostgreSQL branch observed by recording the
statements instead of sending them.
"""
import pytest
from sqlalchemy import create_engine, inspect

from src.data import database as dbm
from src.data.models import Base


def test_rls_statements_are_one_ALTER_per_table_SORTED():
    assert dbm.rls_statements(["pick_runs", "api_budget", "pick_runs"]) == [
        'ALTER TABLE public."api_budget" ENABLE ROW LEVEL SECURITY',
        'ALTER TABLE public."pick_runs" ENABLE ROW LEVEL SECURITY']
    assert dbm.rls_statements([]) == []


@pytest.mark.parametrize("bad", ["Picks", "x; DROP TABLE matches", "a-b",
                                 "", '"q"'])
def test_rls_statements_REFUSE_a_name_that_is_not_a_plain_identifier(bad):
    with pytest.raises(ValueError):
        dbm.rls_statements([bad])


def test_on_SQLITE_it_creates_the_tables_and_returns_them_with_no_RLS(
        tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'a.db'}")
    created = dbm.create_tables_with_rls(eng)
    assert created == sorted(Base.metadata.tables)
    assert "pick_runs" in created and "shadow_picks" in created
    # a second call creates nothing, so it does nothing
    assert dbm.create_tables_with_rls(eng) == []


class _Recorder:
    """Stands in for `engine.begin()` on the PostgreSQL branch."""

    def __init__(self):
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, stmt):
        self.sent.append(str(stmt))


def _as_postgres(eng, monkeypatch):
    """Reads as PostgreSQL, and records what the step sends AFTER
    `create_all` (which itself uses `engine.begin()` for its DDL, and must
    still create the tables for real)."""
    rec = _Recorder()
    phase = {"after_create_all": False}
    real_begin, real_create_all = eng.begin, Base.metadata.create_all

    def create_all(*a, **k):
        real_create_all(*a, **k)
        phase["after_create_all"] = True

    monkeypatch.setattr(eng.dialect, "name", "postgresql")
    monkeypatch.setattr(eng, "begin", lambda: rec if phase["after_create_all"]
                        else real_begin())
    monkeypatch.setattr(Base.metadata, "create_all", create_all)
    return rec


def test_on_POSTGRES_it_enables_RLS_on_EXACTLY_the_tables_it_created(
        tmp_path, monkeypatch):
    eng = create_engine(f"sqlite:///{tmp_path / 'b.db'}")
    # two tables exist already; the call must not touch them
    Base.metadata.create_all(eng, tables=[Base.metadata.tables["teams"],
                                          Base.metadata.tables["matches"]])
    rec = _as_postgres(eng, monkeypatch)
    created = dbm.create_tables_with_rls(
        eng, tables=[Base.metadata.tables[t] for t in
                     ("teams", "matches", "pick_runs", "shadow_picks")])
    assert created == ["pick_runs", "shadow_picks"]
    assert rec.sent == [
        'ALTER TABLE public."pick_runs" ENABLE ROW LEVEL SECURITY',
        'ALTER TABLE public."shadow_picks" ENABLE ROW LEVEL SECURITY']


def test_KNOWN_WRONG_on_POSTGRES_existing_tables_get_NOTHING(
        tmp_path, monkeypatch):
    eng = create_engine(f"sqlite:///{tmp_path / 'c.db'}")
    Base.metadata.create_all(eng)
    rec = _as_postgres(eng, monkeypatch)
    assert dbm.create_tables_with_rls(eng) == []
    assert rec.sent == []          # no DDL at all on an existing schema
    assert set(inspect(eng).get_table_names()) >= set(Base.metadata.tables)


def test_DatabaseManager_create_tables_goes_through_the_step(monkeypatch):
    seen = []
    monkeypatch.setattr(dbm, "create_tables_with_rls",
                        lambda engine, tables=None: seen.append(engine) or [])

    class _M(dbm.DatabaseManager):
        def __init__(self):
            self.engine = object()

        def _migrate_missing_columns(self):
            pass

        def _migrate_missing_indexes(self):
            pass

        def _drop_removed_tables(self):
            pass

    m = _M()
    m.create_tables()
    assert seen == [m.engine]
