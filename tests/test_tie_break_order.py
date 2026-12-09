"""The `match_date` tie-break: kickoff, then match id ASCENDING (Stage 51 step 1).

Registered in docs/findings-inventory.md §8, direction decided 2026-12-03.
A query that takes "the last N matches" ordered by kickoff alone lets the
engine's physical row order decide which of a group sharing one kickoff are
in. Every such site now carries `Match.id` ascending as its second key, so
the order is a property of the code, not of the heap.
"""
import ast
import pathlib
from datetime import datetime
from types import SimpleNamespace

import pytest

SRC = pathlib.Path("src")

#: The 16 sites of §8 (15 in its table, plus flashscore's earliest-match
#: `.first()`), by file. A new `match_date` ordering anywhere in src/ must
#: carry the id key too: the ratchet below fails on it, whatever the file.
SITES = {
    "src/agent/betting_agent.py": 1,
    "src/features/feature_engineer.py": 5,
    "src/features/h2h_features.py": 1,
    "src/features/team_features.py": 3,
    "src/scrapers/apifootball_scraper.py": 3,
    "src/scrapers/flashscore_scraper.py": 3,
}


def _order_by_calls(path: pathlib.Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "order_by"):
            yield node, ast.unparse(node)


def test_EVERY_match_date_ordering_in_src_carries_the_id_key_second():
    bad = []
    for p in SRC.rglob("*.py"):
        for node, text in _order_by_calls(p):
            args = [ast.unparse(a) for a in node.args]
            if not args or "Match.match_date" not in args[0]:
                continue
            if len(args) < 2 or args[1] != "Match.id.asc()":
                bad.append(f"{p}:{node.lineno}: {text}")
    assert not bad, ("ordered by kickoff with no id ASC tie-break:\n"
                     + "\n".join(bad))


def test_the_REGISTERED_sites_are_all_present():
    """The §8 inventory is the census: losing a site silently would hide a
    regression of the ratchet's coverage, not just of the order."""
    for f, n in SITES.items():
        got = sum(1 for node, _ in _order_by_calls(pathlib.Path(f))
                  if node.args and "Match.match_date" in ast.unparse(node.args[0])
                  and len(node.args) > 1
                  and ast.unparse(node.args[1]) == "Match.id.asc()")
        assert got >= n, f"{f}: {got} tie-broken site(s), registered {n}"


def test_the_ratchet_CATCHES_a_site_without_the_key(tmp_path):
    """Known-wrong control: a kickoff-only ordering is reported."""
    p = tmp_path / "x.py"
    p.write_text("q.order_by(Match.match_date.desc()).limit(5)\n",
                 encoding="utf-8")
    calls = [ast.unparse(n.args[1]) if len(n.args) > 1 else None
             for n, _ in _order_by_calls(p)]
    assert calls == [None]


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from src.data.database import DatabaseManager
    mgr = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "tie.db")}))
    assert not mgr.is_postgres, "test DB must be SQLite, not production"
    mgr.create_tables()
    return mgr


def test_H2H_keeps_the_LOWER_id_of_two_meetings_sharing_the_cut_kickoff(
        db, monkeypatch):
    """Two meetings at one kickoff, limit 1: the lower id is the one kept.
    id 10: A beat B 3-0; id 20: B beat A 0-3 (A at home in both). Inserted
    high id first, so insertion order disagrees with the registered order."""
    from src.data.models import Match, Team
    from src.features import h2h_features as hf
    ko = datetime(2026, 1, 10, 15, 0)
    with db.get_session() as s:
        a, b = Team(name="TieA", league="t/l"), Team(name="TieB", league="t/l")
        s.add_all([a, b])
        s.flush()
        ida, idb = a.id, b.id
        for mid, hg, ag in ((20, 0, 3), (10, 3, 0)):
            s.add(Match(id=mid, home_team_id=ida, away_team_id=idb,
                        match_date=ko, league="t/l", home_goals=hg,
                        away_goals=ag, is_fixture=False))
    monkeypatch.setattr(hf, "get_db", lambda: db)
    out = hf.H2HFeatures().get_h2h_features(ida, idb, limit=1)
    assert out["h2h_total_meetings"] == 1, out
    assert out["h2h_home_wins"] == 1 and out["h2h_away_wins"] == 0, (
        f"the meeting kept was not the lower id: {out}")
