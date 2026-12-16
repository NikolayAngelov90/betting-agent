"""Every table this repository creates in `public` gets row level security.

Stage 44, 2026-12-03. Supabase's advisor flagged `rls_disabled_in_public`
(critical): nine tables created in recent stages had RLS off while the API
roles held full privileges. They came from two paths:
* migrations 006, 009 and 010 (`CREATE TABLE`, no `ENABLE ROW LEVEL SECURITY`);
* `Base.metadata.create_all` at runtime (pick_runs, shadow_picks,
  oddspapi_probe, oddspapi_probe_runs, match_score_reports; the ORM models of
  pick_observations, odds_snapshots and injury_observations as well).
Both paths are checked here, by reading files as TEXT. Nothing from `src` is
imported, so this file never gates a card.
"""
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MIGRATIONS = ROOT / "migrations"

#: Migrations up to this number predate the rule. Their tables may get RLS
#: from a LATER file (011 and 012 do it). Every newer migration must enable
#: RLS in the SAME file that creates the table.
LAST_LEGACY_MIGRATION = 12

_CREATE = re.compile(r"\bCREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                     r"(?:public\.)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?", re.I)
_ENABLE = re.compile(r"\bALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?"
                     r"(?:public\.)?\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s+"
                     r"ENABLE\s+ROW\s+LEVEL\s+SECURITY", re.I)


def _strip_sql_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.S)
    return re.sub(r"--[^\n]*", "", sql)


def migration_files(directory=MIGRATIONS) -> dict:
    """{number: sql text} for every forward migration (rollbacks excluded)."""
    out = {}
    for p in sorted(pathlib.Path(directory).glob("*.sql")):
        if p.name.endswith(".rollback.sql"):
            continue
        m = re.match(r"(\d+)_", p.name)
        if m:
            out[int(m.group(1))] = (p.name,
                                    _strip_sql_comments(p.read_text(
                                        encoding="utf-8")))
    return out


def migration_mismatches(files: dict) -> list:
    """Every CREATE TABLE with no matching ENABLE ROW LEVEL SECURITY: in the
    same file, or for a legacy migration in the same or a later one."""
    out = []
    enabled_in = {n: {t.lower() for t in _ENABLE.findall(sql)}
                  for n, (_name, sql) in files.items()}
    for n, (name, sql) in sorted(files.items()):
        for table in _CREATE.findall(sql):
            t = table.lower()
            window = ([k for k in files if k >= n]
                      if n <= LAST_LEGACY_MIGRATION else [n])
            if not any(t in enabled_in[k] for k in window):
                where = ("this file" if n > LAST_LEGACY_MIGRATION
                         else "this or a later file")
                out.append(f"{name}: CREATE TABLE {t} has no ENABLE ROW "
                           f"LEVEL SECURITY in {where}")
    return out


# ── THE RUNTIME PATH ────────────────────────────────────────────────────────

#: The one function allowed to call `create_all` against a database that can
#: be production.
RLS_STEP = ("src/data/database.py", "def create_tables_with_rls(")
#: The second sanctioned step (2026-12-16): a table created FROM A QUERY
#: (the Stage 55 backups) gets RLS and loses the API roles in the same place.
RLS_STEP_AS = ("src/data/database.py", "def create_table_as_with_rls(")
#: Table creation that can never reach PostgreSQL, each with its reason.
SQLITE_ONLY = {
    "scripts/selection_harness.py": (
        "the offline harness builds its replay database in SQLite inside a "
        "--network none container; it can never reach `public` on Postgres"),
}
_RUNTIME_CREATE = re.compile(
    r"\.create_all\(|__table__\.create\(|CREATE\s+TABLE", re.I)


def runtime_mismatches(sources: dict) -> list:
    """`sources`: {repo-relative path: text}. Every table-creation call
    outside the RLS step and the SQLite-only list."""
    out = []
    step_path, step_def = RLS_STEP
    for rel, text in sorted(sources.items()):
        if rel in SQLITE_ONLY:
            continue
        lines = text.splitlines()
        step_body = set()
        for sp, sd in (RLS_STEP, RLS_STEP_AS):
            if rel == sp and sd in text:
                start = next(i for i, l in enumerate(lines) if sd in l)
                end = next((i for i in range(start + 1, len(lines))
                            if re.match(r"(def |class |\S)", lines[i])),
                           len(lines))
                step_body |= set(range(start, end))
        for i, line in enumerate(lines):
            code = line.split("#", 1)[0]
            if not _RUNTIME_CREATE.search(code):
                continue
            if code.lstrip().startswith(('"', "'", "`")) \
                    or '"""' in line or "`" in code:
                continue                       # prose in a docstring
            if i in step_body:
                continue
            out.append(f"{rel}:{i + 1}: {line.strip()[:80]}")
    return out


def _repo_sources() -> dict:
    out = {}
    for top in ("src", "scripts"):
        for p in (ROOT / top).rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            out[p.relative_to(ROOT).as_posix()] = p.read_text(
                encoding="utf-8")
    return out


def test_every_MIGRATION_table_gets_ROW_LEVEL_SECURITY():
    files = migration_files()
    # the anchors: the migrations are there, including the lock-down
    assert any(name.startswith("011_") for name, _s in files.values())
    assert sum(len(_CREATE.findall(s)) for _n, s in files.values()) >= 5
    problems = migration_mismatches(files)
    assert problems == [], "\n".join(problems)


def test_every_RUNTIME_table_creation_goes_through_the_RLS_STEP():
    sources = _repo_sources()
    step_path, step_def = RLS_STEP
    # the anchors: the step exists, and both production callers use it
    assert step_def in sources[step_path]
    assert RLS_STEP_AS[1] in sources[RLS_STEP_AS[0]]
    assert "ENABLE ROW LEVEL SECURITY" in sources[step_path]
    assert "create_tables_with_rls(self.engine)" in sources[step_path]
    assert "create_tables_with_rls(db.engine" in \
        sources["scripts/oddspapi_probe.py"]
    for rel in SQLITE_ONLY:
        assert rel in sources, f"stale exemption: {rel} no longer exists"
    problems = runtime_mismatches(sources)
    assert problems == [], "\n".join(problems)


# ── KNOWN-WRONG CONTROLS ────────────────────────────────────────────────────

def test_KNOWN_WRONG_a_NEW_migration_without_RLS_is_REPORTED():
    files = migration_files()
    files[13] = ("013_new_table.sql",
                 "CREATE TABLE IF NOT EXISTS new_table (id int);")
    assert migration_mismatches(files) == [
        "013_new_table.sql: CREATE TABLE new_table has no ENABLE ROW LEVEL "
        "SECURITY in this file"]
    # and enabling it in a LATER file does not count for a new migration
    files[14] = ("014_fix.sql",
                 "ALTER TABLE new_table ENABLE ROW LEVEL SECURITY;")
    assert len(migration_mismatches(files)) == 1
    # in the same file it does
    files[13] = ("013_new_table.sql",
                 "CREATE TABLE new_table (id int);\n"
                 "ALTER TABLE public.new_table ENABLE ROW LEVEL SECURITY;")
    assert migration_mismatches(files) == []


def test_KNOWN_WRONG_without_the_LOCK_DOWN_the_nine_era_tables_are_REPORTED():
    files = {n: v for n, v in migration_files().items() if n not in (11, 12)}
    reported = {p.split("CREATE TABLE ")[1].split(" ")[0]
                for p in migration_mismatches(files)}
    assert reported == {"api_budget", "pick_observations", "odds_snapshots",
                        "injury_observations", "team_former_names"}


@pytest.mark.parametrize("planted", [
    "Base.metadata.create_all(engine)\n",
    "    Match.__table__.create(engine)\n",
    "conn.execute(text(\"CREATE TABLE IF NOT EXISTS x (id int)\"))\n",
])
def test_KNOWN_WRONG_a_RUNTIME_create_outside_the_step_is_REPORTED(planted):
    sources = _repo_sources()
    sources["scripts/planted.py"] = "import x\n" + planted
    problems = runtime_mismatches(sources)
    assert any(p.startswith("scripts/planted.py:2") for p in problems), \
        problems
