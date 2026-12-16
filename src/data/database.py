"""Database manager for Football Betting Agent."""

import os
from pathlib import Path
from contextlib import contextmanager

from sqlalchemy import create_engine, event, text, inspect
from sqlalchemy.orm import sessionmaker, Session

from src.data.models import Base
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger()


# ── EVERY TABLE THE CODE CREATES GETS ROW LEVEL SECURITY. Stage 44, 2026-12-03.
#
# Supabase's advisor flagged `rls_disabled_in_public` (critical): nine tables
# that `create_all` and three migrations had created in recent stages had RLS
# off, while `anon`/`authenticated` held full privileges, so the data API
# could read and write them with the public anon key. The operator locked the
# schema down (migrations/011_lock_public_schema_rls.sql). This closes the
# runtime path that created them: `create_all` only ever runs through
# `create_tables_with_rls`, which enables RLS on exactly the tables THAT CALL
# created, in the same step.
#
# It never touches data, and on a table that already existed it does nothing:
# the set is the tables present after `create_all` minus those present before
# it. PostgreSQL only; SQLite has no RLS. The pipeline connects as the table
# owner and RLS is not forced, so the pipeline's own reads and writes are
# unaffected.

_SAFE_TABLE_NAME = r"[a-z_][a-z0-9_]*"


def rls_statements(table_names) -> list:
    """Pure. One `ALTER TABLE ... ENABLE ROW LEVEL SECURITY` per name, in
    sorted order. Refuses (ValueError) a name that is not a plain lower-case
    identifier: it is interpolated into DDL."""
    import re
    out = []
    for name in sorted(set(table_names)):
        if not re.fullmatch(_SAFE_TABLE_NAME, name or ""):
            raise ValueError(f"refusing to build DDL for table name {name!r}")
        out.append(f'ALTER TABLE public."{name}" ENABLE ROW LEVEL SECURITY')
    return out


def create_tables_with_rls(engine, tables=None) -> list:
    """`Base.metadata.create_all(engine, tables=tables)`, then RLS on every
    table that call created (PostgreSQL only). Returns the created names,
    sorted. The ONLY place `create_all` may run on a database that can be
    production (tests/test_rls_on_every_table.py)."""
    before = set(inspect(engine).get_table_names())
    Base.metadata.create_all(engine, tables=tables)
    created = sorted(set(inspect(engine).get_table_names()) - before)
    if created and engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            for stmt in rls_statements(created):
                conn.execute(text(stmt))
        logger.info(f"Row level security enabled on new table(s): "
                    f"{', '.join(created)}")
    return created


def create_table_as_with_rls(conn, name: str, select_sql: str) -> None:
    """`CREATE TABLE <name> AS <select_sql>`, then RLS on it and the API
    roles revoked (PostgreSQL), in the caller's transaction. The ONE place a
    table may be created from a query (the Stage 55 backups); like
    `create_tables_with_rls`, a table never exists without RLS.
    Refuses a name that is not a plain lower-case identifier."""
    import re
    if not re.fullmatch(_SAFE_TABLE_NAME, name or ""):
        raise ValueError(f"refusing to build DDL for table name {name!r}")
    conn.execute(text(f"CREATE TABLE {name} AS {select_sql}"))
    if conn.dialect.name == "postgresql":
        for stmt in rls_statements([name]):
            conn.execute(text(stmt))
        conn.execute(text(f'REVOKE ALL ON public."{name}" FROM anon, authenticated'))


def _register_numpy_psycopg2_adapters():
    """Teach psycopg2 how to serialize numpy scalar types.

    Model code produces numpy scalars (e.g. ``round(prob, 4)`` returns an
    ``np.float64``). ``np.float64`` *subclasses* ``float``, so psycopg2 routes
    it through its float adapter, which renders the value with ``repr()``.
    Under numpy 2.x ``repr(np.float64(2.75))`` is the string ``'np.float64(2.75)'``
    — so the literal ``np.float64(2.75)`` ends up in the SQL and Postgres reads
    ``np.`` as ``schema.function`` → ``InvalidSchemaName: schema "np" does not
    exist``. That silently aborted every briefing CHANGE write (the pick was
    never switched). Registering explicit adapters makes any numpy scalar render
    as a plain numeric/boolean literal, everywhere, for good.

    Guarded: psycopg2 is only present when a PostgreSQL driver is installed
    (pure-SQLite local dev may not have it), so failures here are non-fatal.
    """
    try:
        import numpy as np
        from psycopg2.extensions import register_adapter, AsIs, Float

        register_adapter(np.float64, lambda v: Float(float(v)))
        register_adapter(np.float32, lambda v: Float(float(v)))
        register_adapter(np.int64, lambda v: AsIs(int(v)))
        register_adapter(np.int32, lambda v: AsIs(int(v)))
        register_adapter(np.int16, lambda v: AsIs(int(v)))
        register_adapter(np.bool_, lambda v: AsIs("true" if bool(v) else "false"))
    except Exception as e:  # pragma: no cover - depends on optional deps
        logger.warning(f"numpy/psycopg2 adapter registration skipped: {e}")


_register_numpy_psycopg2_adapters()


class DatabaseManager:
    """Manages database connections, sessions, and operations."""

    def __init__(self, config=None):
        self.config = config or get_config()
        self.engine = self._create_engine()
        # expire_on_commit=False: get_session() commits on every context exit,
        # which by default EXPIRES all loaded objects — so any ORM row read inside
        # a `with` block and then touched after it would re-fetch (or, once the
        # session is closed, raise/return stale data). That detached-instance trap
        # has bitten this codebase twice. Keeping attributes populated after commit
        # removes the footgun; sessions here are short-lived so staleness isn't a
        # concern. Code that needs fresh data still re-queries inside a new session.
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)
        # Stage 39 D: record each source's reported score after its commit,
        # in a separate transaction; grading and the score write unchanged.
        from src.data import score_reports as _score_reports
        _score_reports.install()

    @property
    def is_postgres(self) -> bool:
        return self.engine.dialect.name == "postgresql"

    def _create_engine(self):
        db_config = self.config.database

        # 1. Prefer DATABASE_URL env var (works for both local + CI)
        database_url = db_config.get("url") or os.environ.get("DATABASE_URL")

        if database_url:
            if "supabase" in database_url:
                provider = "Supabase"
            elif "neon" in database_url:
                provider = "Neon"
            else:
                provider = "PostgreSQL"
            logger.info(f"Using PostgreSQL database ({provider})")
            return create_engine(
                database_url, echo=False,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                pool_recycle=300,
            )

        # 2. SQLite — AND IT IS NO LONGER A SILENT FALLBACK.
        #
        # THREE CONFIDENT WRONG ANSWERS, all measured, all agreeing with the
        # standing hypothesis — which is the class that gets published:
        #
        #   the Part C empty-window query          "no overlap"
        #   the density probe's predecessor        a fabricated zero
        #   2026-10-18, pipeline_loss_alert.py     "card NEVER DISCOVERED"
        #                                          for ELEVEN days, while the
        #                                          database held 101 fixtures
        #                                          for 10-17 alone
        #
        # Each had the same cause: an entry point that did not load `.env`, so
        # `DATABASE_URL` was absent, so this branch handed it an EMPTY SQLITE
        # FILE and logged the substitution at INFO. The remedy each time was
        # "remember to load .env", and a convention has now failed three times
        # in the same direction.
        #
        #     A fallback that substitutes a different population is not a
        #     fallback, it is a silent answer to a different question.
        #
        # So it refuses. Tests legitimately use SQLite — `tests/conftest.py`
        # strips `DATABASE_URL` on purpose — and declare it with the opt-in,
        # exactly as they already do for the HMAC default key.
        if not os.environ.get("BETTING_AGENT_ALLOW_SQLITE"):
            raise RuntimeError(
                "NO DATABASE_URL, and the SQLite fallback is REFUSED." + chr(10) + chr(10) + 
                "An empty SQLite file answers every query with a plausible "
                "zero, and this substitution has produced three confident "
                "wrong answers (see the comment above for the list). It is "
                "refused rather than logged because the log said so all "
                "three times." + chr(10) + chr(10) + 
                "IF YOU MEANT PRODUCTION: load the environment first. Every "
                "entry point that reads production data does this INSIDE "
                "its main(), never at import - see "
                "scripts/cohort_status.py." + chr(10) + chr(10) + 
                "IF YOU MEANT SQLITE: set BETTING_AGENT_ALLOW_SQLITE=1. "
                "tests/conftest.py sets it, which is why the suite is "
                "unaffected.")
        db_path = Path(db_config.get("sqlite_path", "data/football_betting.db"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{db_path}"
        logger.info(f"Using SQLite database: {db_path}")

        engine = create_engine(
            url, echo=False,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            # Stage 13 Step 1c. SQLite defaults foreign_keys to OFF, per
            # connection. Without this the schema's ON DELETE CASCADE on
            # pick_observations.pick_id — described in models.py as the
            # "backstop" for non-ORM delete paths — did not exist anywhere
            # except production Postgres. Tests, CI and local runs, i.e. the
            # environments whose FK weakness justified choosing ORM-side
            # cascade in the first place, were enforcing nothing at all.
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    def create_tables(self):
        """Create all tables defined in models, and add any missing columns/indexes."""
        create_tables_with_rls(self.engine)
        self._migrate_missing_columns()
        self._migrate_missing_indexes()
        self._drop_removed_tables()
        logger.info("Database tables created successfully")

    # Allowlist of tables that were removed from models and should be dropped.
    # Only names in this set will be processed — never user/dynamic input.
    _REMOVED_TABLES = frozenset(["predictions"])

    def _drop_removed_tables(self):
        """Drop tables that no longer have corresponding models."""
        import re
        inspector = inspect(self.engine)
        existing = inspector.get_table_names()
        for table in self._REMOVED_TABLES:
            if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
                logger.warning(f"Skipping invalid table name in _REMOVED_TABLES: {table!r}")
                continue
            if table in existing:
                with self.engine.begin() as conn:
                    cascade = " CASCADE" if self.is_postgres else ""
                    conn.execute(text(f'DROP TABLE IF EXISTS "{table}"{cascade}'))
                logger.info(f"Dropped removed table: {table}")

    def _migrate_missing_columns(self):
        """Auto-add columns that exist in models but not in the DB.

        Only adds NULLABLE columns, OR NOT NULL columns that carry a server-
        side default (so existing rows can be back-filled atomically).
        Anything else requires a real migration script and is skipped with a
        WARNING — silently adding a NOT NULL column without a default would
        fail on tables that already have rows.
        """
        inspector = inspect(self.engine)
        for table_name, table in Base.metadata.tables.items():
            if table_name not in inspector.get_table_names():
                continue

            existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
            for col in table.columns:
                if col.name in existing_cols:
                    continue

                has_server_default = col.server_default is not None
                if not col.nullable and not has_server_default:
                    logger.warning(
                        f"Migration: skipping {table_name}.{col.name} — column is "
                        f"NOT NULL without a server default. Write an explicit "
                        f"migration that backfills existing rows before adding "
                        f"the constraint."
                    )
                    continue

                col_type = col.type.compile(self.engine.dialect)
                nullable_clause = "" if col.nullable else " NOT NULL"
                default_clause = ""
                if has_server_default and hasattr(col.server_default, "arg"):
                    default_clause = f" DEFAULT {col.server_default.arg}"
                sql = (
                    f"ALTER TABLE {table_name} ADD COLUMN "
                    f"{col.name} {col_type}{default_clause}{nullable_clause}"
                )
                try:
                    with self.engine.begin() as conn:
                        conn.execute(text(sql))
                    logger.info(
                        f"Migration: added column {table_name}.{col.name} "
                        f"({col_type}{nullable_clause}{default_clause})"
                    )
                except Exception as e:
                    logger.warning(f"Column {table_name}.{col.name} migration skipped: {e}")

    def _migrate_missing_indexes(self):
        """Create any indexes defined in models that don't yet exist in the DB."""
        inspector = inspect(self.engine)
        for table_name, table in Base.metadata.tables.items():
            if table_name not in inspector.get_table_names():
                continue
            existing_indexes = {idx["name"] for idx in inspector.get_indexes(table_name)}
            for idx in table.indexes:
                if idx.name and idx.name not in existing_indexes:
                    try:
                        idx.create(self.engine)
                        logger.info(f"Migration: created index {idx.name} on {table_name}")
                    except Exception as e:
                        logger.warning(f"Index {idx.name} creation skipped: {e}")

    def prune_old_odds(self, keep_days: int = 400, batch_size: int = 500,
                       max_batches: int = 200):
        """Delete odds for matches older than keep_days, in bounded batches.

        Keeps all odds for matches within the retention window and any match
        that has an associated saved_pick (so we never lose betting history).

        Why batched. The previous version was one unbounded DELETE whose plan
        was a sequential scan of the whole odds table:

            Delete on odds  (actual time=1770.371..1770.375 rows=0)
              ->  Hash Join
                    ->  Seq Scan on odds  (actual rows=214683)
            Execution Time: 1773.721 ms

        It scanned 214,683 of 317,657 rows to delete ZERO, every day, inside
        daily_update(). At 100x volume that is a ~3-4 minute scan, and on the
        days it does match it deletes millions of rows in a single transaction —
        a long RowExclusiveLock, a WAL spike, and bloat for autovacuum to chase.

        Now: victim match ids are resolved once off match_date (indexed by
        ix_matches_match_date), then odds are deleted by primary key in
        committed batches, so lock duration is bounded regardless of volume.

        NOT EXISTS rather than NOT IN — the NULL-safe idiom, and it lets the
        planner use an anti-join instead of materialising every picked match id.
        """
        from datetime import timedelta
        from sqlalchemy import select
        from src.data.models import Odds, Match, SavedPick
        from src.utils.logger import utcnow

        cutoff = utcnow() - timedelta(days=keep_days)
        total = 0
        last_match_id = 0

        for _ in range(max_batches):
            with self.get_session() as session:
                # Drive off `matches`, never off `odds`.
                #
                # The obvious rewrite — select victim ODDS rows filtered by a
                # match subquery — plans badly: PostgreSQL performs the
                # saved_picks anti-join over a full sequential scan of odds
                # first, which measured 2,175 ms, WORSE than the original. This
                # shape anti-joins 29k old matches against 1k picks off
                # matches_pkey instead: 14 ms.
                #
                # The id cursor guarantees progress. Without it, a batch of old
                # matches that happen to have no odds left would delete 0 rows
                # and the loop would re-select the same matches forever.
                victim_match_ids = [
                    row[0]
                    for row in session.query(Match.id)
                    .filter(
                        Match.match_date < cutoff,
                        Match.id > last_match_id,
                        ~select(SavedPick.id)
                        .where(SavedPick.match_id == Match.id)
                        .exists(),
                    )
                    .order_by(Match.id.asc())
                    .limit(batch_size)
                    .all()
                ]
                if not victim_match_ids:
                    break
                last_match_id = victim_match_ids[-1]
                deleted = (
                    session.query(Odds)
                    .filter(Odds.match_id.in_(victim_match_ids))
                    .delete(synchronize_session=False)
                )
            total += deleted
        else:
            logger.warning(
                f"Odds prune stopped at the {max_batches}-batch cap "
                f"({total:,} rows deleted) — will continue on the next run"
            )

        if total:
            logger.info(
                f"Pruned {total:,} old odds rows (matches before {cutoff.date()})"
            )
        return total

    def drop_tables(self):
        """Drop all tables. Use with caution."""
        Base.metadata.drop_all(self.engine)
        logger.warning("All database tables dropped")

    def health_check(self) -> bool:
        """Verify the database connection is alive."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False

    @contextmanager
    def get_session(self):
        """Provide a transactional session scope.

        Usage:
            with db.get_session() as session:
                session.add(team)
        """
        session: Session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def add(self, session: Session, obj):
        """Add a single object to the session."""
        session.add(obj)
        return obj

    def add_all(self, session: Session, objects: list):
        """Add multiple objects to the session."""
        session.add_all(objects)
        return objects

    def get_by_id(self, session: Session, model, obj_id: int):
        """Get a record by its primary key."""
        return session.get(model, obj_id)

    def get_all(self, session: Session, model, limit: int = None):
        """Get all records of a model, with optional limit."""
        query = session.query(model)
        if limit:
            query = query.limit(limit)
        return query.all()

    def query(self, session: Session, model):
        """Return a query object for the given model."""
        return session.query(model)


# Global database manager instance (thread-safe lazy init)
import threading
_db_manager = None
_db_lock = threading.Lock()


def get_db() -> DatabaseManager:
    """Get global database manager instance (thread-safe)."""
    global _db_manager
    if _db_manager is None:
        with _db_lock:
            if _db_manager is None:
                _db_manager = DatabaseManager()
    return _db_manager


def init_db():
    """Initialize database: create engine and all tables.

    For SQLite: if the cached DB file is malformed, it is deleted and recreated.
    For PostgreSQL: tables are created if they don't exist.

    When the env var TABLES_CREATED=1 is set (CI: set after the first invocation),
    create_tables() is skipped to avoid redundant Neon cold-start + DDL overhead.
    """
    import os as _os
    global _db_manager
    db = get_db()
    if _os.environ.get("TABLES_CREATED") == "1":
        logger.info("Skipping create_tables — TABLES_CREATED env var set")
        return db
    try:
        db.create_tables()
    except Exception as e:
        if not db.is_postgres and (
            "malformed" in str(e).lower() or "corrupt" in str(e).lower()
        ):
            logger.warning(f"Cached database is corrupt ({e}). Deleting and recreating.")
            db_path = Path(db.config.database.get("sqlite_path", "data/football_betting.db"))
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(db_path) + suffix)
                if p.exists():
                    p.unlink()
                    logger.warning(f"Removed: {p}")
            _db_manager = None
            db = get_db()
            db.create_tables()
        else:
            raise
    logger.info("Database initialized")
    return db
