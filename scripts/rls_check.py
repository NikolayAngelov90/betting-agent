"""Row-level security on every public table, and nothing granted to the API roles.

Stage 44, 2026-12-03. Supabase's advisor flagged `rls_disabled_in_public`
(critical). Nine public tables created in recent stages had RLS disabled while
`anon`/`authenticated` held full table privileges. The operator locked the
schema down on 2026-12-03 (migrations/011_lock_public_schema_rls.sql); this
check is what notices a recurrence.

    python -m scripts.rls_check        # read-only; exit 1 on a finding

READ-ONLY: one transaction, `SET TRANSACTION READ ONLY`, catalog reads only.
It prints table names and verdicts, never the connection string, its host or
its user: a connection failure is reported by exception TYPE alone, because a
driver's message can carry the host.

The URL comes from `RLS_CHECK_DATABASE_URL`, else `DATABASE_URL`. The test
suite strips `DATABASE_URL` at import (tests/conftest.py), so the `live`
reminder that runs this is handed the same secret under the first name.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

#: The Supabase API roles. A role that does not exist holds nothing.
API_ROLES = ("anon", "authenticated")
#: Every table privilege `has_table_privilege` knows.
PRIVILEGES = "SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER"

PASS, FAIL, UNEVALUATED = "PASS", "FAIL", "UNEVALUATED"

_ROLES_SQL = "SELECT rolname FROM pg_roles WHERE rolname = ANY(:roles)"
#: Ordinary and partitioned tables in `public`. RLS applies to these.
_TABLES_SQL = """
    SELECT c.oid, c.relname, c.relrowsecurity
    FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p')
    ORDER BY c.relname
"""
_PRIV_SQL = "SELECT has_table_privilege(:role, :oid, :privs)"


def findings(tables: List[dict]) -> List[str]:
    """Pure. `tables`: `{"name", "rls", "granted": {role: bool}}` per table.
    Every table without RLS, and every API role holding any privilege."""
    out = []
    for t in tables:
        if not t["rls"]:
            out.append(f"{t['name']}: row level security is DISABLED")
        for role, held in sorted(t["granted"].items()):
            if held:
                out.append(f"{t['name']}: role {role!r} holds a table "
                           f"privilege")
    return out


def read_catalog(conn) -> List[dict]:
    """The public tables with their RLS flag and the API roles' privileges,
    read inside the caller's (read-only) transaction."""
    from sqlalchemy import text
    present = {r[0] for r in conn.execute(text(_ROLES_SQL),
                                          {"roles": list(API_ROLES)})}
    out = []
    for oid, name, rls in conn.execute(text(_TABLES_SQL)).fetchall():
        granted = {}
        for role in API_ROLES:
            granted[role] = bool(role in present and conn.execute(
                text(_PRIV_SQL),
                {"role": role, "oid": int(oid), "privs": PRIVILEGES}).scalar())
        out.append({"name": name, "rls": bool(rls), "granted": granted})
    return out


def check(url: Optional[str] = None) -> Dict:
    """`{"state", "tables", "findings", "why"}`. Never raises, never prints
    the URL. No URL, or a database that cannot be read, is UNEVALUATED."""
    url = (url if url is not None else
           os.environ.get("RLS_CHECK_DATABASE_URL")
           or os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        return {"state": UNEVALUATED, "tables": [], "findings": [],
                "why": "no database URL in RLS_CHECK_DATABASE_URL or "
                       "DATABASE_URL"}
    if not url.startswith(("postgresql", "postgres")):
        return {"state": UNEVALUATED, "tables": [], "findings": [],
                "why": "the URL is not PostgreSQL; RLS exists only there"}
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(url, pool_pre_ping=False)
        try:
            with engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                tables = read_catalog(conn)
                conn.rollback()
        finally:
            engine.dispose()
    except Exception as exc:                            # noqa: BLE001
        # The TYPE only: a driver message can name the host.
        return {"state": UNEVALUATED, "tables": [], "findings": [],
                "why": f"the catalog could not be read "
                       f"({type(exc).__name__})"}
    if not tables:
        return {"state": UNEVALUATED, "tables": [], "findings": [],
                "why": "no table found in schema public -- not a database "
                       "this check knows"}
    found = findings(tables)
    return {"state": FAIL if found else PASS, "tables": tables,
            "findings": found, "why": ""}


def main(argv=None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:                                   # noqa: BLE001
        pass
    r = check()
    if r["state"] == UNEVALUATED:
        print(f"RLS CHECK UNEVALUATED: {r['why']}")
        return 2
    n = len(r["tables"])
    if r["state"] == PASS:
        print(f"RLS CHECK PASS: {n} public tables, RLS on every one, no "
              f"privilege held by {', '.join(API_ROLES)}")
        return 0
    print(f"RLS CHECK FAIL: {len(r['findings'])} finding(s) over {n} public "
          f"tables")
    for f in r["findings"]:
        print(f"  {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
