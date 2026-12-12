"""football-data.org resolves to the EXISTING team before creating one.
2026-12-12.

The importer passed football-data.org's full official name alone, so a club
it names "Sporting Clube de Portugal" while every other source says
"Sporting CP" became a second team row (764 beside 147), and every European
fixture of that club was then stored twice. Its historical path also took the
first team whose name shared 12 leading characters ("Sporting Clu..."), which
could not tell Sporting CP from Braga. Hermetic: SQLite only.
"""
from types import SimpleNamespace

import pytest

from src.data.database import DatabaseManager
from src.data.models import Team
from src.scrapers.footballdataorg_scraper import TEAM_NAME_MAP, resolve_fdo_team


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    mgr = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "fdo_teams.db")}))
    assert not mgr.is_postgres, "test DB must be SQLite, not production Postgres"
    mgr.create_tables()
    return mgr


def _seed(db, *names):
    with db.get_session() as s:
        rows = [Team(name=n, league="portugal/primeira-liga") for n in names]
        s.add_all(rows)
        s.commit()
        return {t.name: t.id for t in rows}


def _count(db):
    with db.get_session() as s:
        return s.query(Team).count()


def test_the_SHORT_NAME_finds_the_existing_row_and_nothing_is_created(db):
    ids = _seed(db, "Royal Antwerp", "Club Brugge KV")
    before = _count(db)
    with db.get_session() as s:
        t = resolve_fdo_team(s, {"name": "Koninklijke Antwerp Voetbal",
                                 "shortName": "Royal Antwerp"})
        assert t.id == ids["Royal Antwerp"]
        s.commit()
    assert _count(db) == before, "no second row for a club that exists"


def test_SPORTING_resolves_to_Sporting_CP_never_to_Braga(db):
    """The two officially named Portuguese clubs that share 12 leading
    characters each reach their own established row."""
    ids = _seed(db, "Braga", "Sporting CP", "Benfica")
    assert TEAM_NAME_MAP["Sporting Clube de Portugal"] == "Sporting CP"
    with db.get_session() as s:
        sp = resolve_fdo_team(s, {"name": "Sporting Clube de Portugal",
                                  "shortName": "Sporting CP"})
        br = resolve_fdo_team(s, {"name": "Sporting Clube de Braga",
                                  "shortName": "Braga"})
        be = resolve_fdo_team(s, {"name": "Sport Lisboa e Benfica",
                                  "shortName": "Benfica"})
        assert (sp.id, br.id, be.id) == (
            ids["Sporting CP"], ids["Braga"], ids["Benfica"])
    assert _count(db) == 3


def test_a_club_NO_source_knows_is_created_ONCE_under_its_full_name(db):
    with db.get_session() as s:
        a = resolve_fdo_team(s, {"name": "Brand New Club FC", "shortName": "Brand New"})
        s.commit()
        b = resolve_fdo_team(s, {"name": "Brand New Club FC", "shortName": "Brand New"})
        assert a.id == b.id and a.name == "Brand New Club FC"
    assert _count(db) == 1


def test_the_PREFIX_GUESS_is_gone_from_the_importer():
    """It took the lowest id among names sharing 12 leading characters."""
    import pathlib
    src = pathlib.Path("src/scrapers/footballdataorg_scraper.py").read_text("utf-8")
    assert "def resolve_fdo_team" in src, "anchor: the resolver is here"
    assert "_find_team_by_prefix(session" not in src
    assert src.count("= resolve_fdo_team(session") == 4, (
        "both sides of the fixture path and of the historical path")


def test_the_RESULTS_pass_looks_back_THREE_days():
    """2026-12-12: a one-day lookback lost every 2026-12-09 Champions League
    score football-data.org had not yet marked finished at the next run."""
    import pathlib

    from src.agent import betting_agent as ba
    assert ba.FDO_RESULTS_LOOKBACK_DAYS == 3
    src = pathlib.Path("src/agent/betting_agent.py").read_text("utf-8")
    assert "update_results(\n                days_back=FDO_RESULTS_LOOKBACK_DAYS)" in src

