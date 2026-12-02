"""Record each source's reported score. Stage 39 D, 2026-12-02.

Scores reach `matches` from fourteen write sites in five scrapers, and the
last writer wins. Rather than touch each site on the capture path, this hooks
the session:

  * AFTER FLUSH it collects every `Match` whose score changed to a full
    result, attributed to the scraper on the call stack (or to
    `SCORE_SOURCE`, a ContextVar a caller or a test may set);
  * AFTER COMMIT it inserts them as `MatchScoreReport` rows in its OWN
    transaction, inside a try/except.

So a reporting failure -- a missing table, a constraint, a dead connection --
can never roll back or block the score write itself, and grading, which reads
`matches` only, is unchanged. Only matches within `RECENT_DAYS` of the write
are reported: a historical backfill is not a source reporting a result.
"""
from __future__ import annotations

import contextvars
import datetime as _dt
import sys
from typing import Optional

from loguru import logger

#: Set this to name the source explicitly; the stack is the fallback.
SCORE_SOURCE: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "score_source", default=None)

#: Module stem -> source name, for the stack fallback.
SOURCES = {
    "flashscore_scraper": "flashscore",
    "footballdataorg_scraper": "football-data.org",
    "apifootball_scraper": "api-football",
    "historical_loader": "historical",
}

RECENT_DAYS = 7


def _now() -> _dt.datetime:
    """Naive UTC, as the columns store it."""
    return _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)
_PENDING = "score_reports_pending"
_installed = False


def _source_from_stack() -> str:
    f = sys._getframe(1)
    while f is not None:
        stem = f.f_code.co_filename.replace("\\", "/").rsplit("/", 1)[-1]
        stem = stem[:-3] if stem.endswith(".py") else stem
        if stem in SOURCES:
            return SOURCES[stem]
        f = f.f_back
    return "unknown"


#: Matches whose score was ASSIGNED, with the source at assignment time.
#: Every assignment counts -- a second source re-reporting the stored score
#: is the agreement a disagreement count is measured against, and an
#: unchanged value leaves no attribute history to find at flush.
import weakref as _weakref
_TOUCHED: "_weakref.WeakKeyDictionary" = _weakref.WeakKeyDictionary()


def _on_set(target, value, oldvalue, initiator):
    try:
        _TOUCHED[target] = SCORE_SOURCE.get() or _source_from_stack()
    except Exception:                                   # noqa: BLE001
        pass
    return value


def _collect(session, flush_context) -> None:
    try:
        if not _TOUCHED:
            return
        now = _now()
        # ONLY THIS SESSION'S CHANGED OBJECTS -- O(changed), not O(every
        # Match ever assigned). An assignment marks the object dirty even
        # when the value is unchanged, so a same-score re-report is seen.
        for obj in list(session.new) + list(session.dirty):
            source = _TOUCHED.pop(obj, None)
            if source is None:
                continue
            if obj.home_goals is None or obj.away_goals is None:
                continue
            md = obj.match_date
            if md is not None and abs((now - md).days) > RECENT_DAYS:
                continue
            session.info.setdefault(_PENDING, []).append(
                (obj.id, source, int(obj.home_goals), int(obj.away_goals)))
    except Exception as e:                              # noqa: BLE001
        logger.warning(f"score report collection skipped: {e}")


def _write(session) -> None:
    pending = session.info.pop(_PENDING, None)
    if not pending:
        return
    try:
        from sqlalchemy import insert, select
        from src.data.models import MatchScoreReport
        t = MatchScoreReport.__table__
        engine = session.get_bind()
        with engine.begin() as conn:
            for mid, source, hg, ag in pending:
                if mid is None:
                    continue
                exists = conn.execute(select(t.c.id).where(
                    t.c.match_id == mid, t.c.source == source,
                    t.c.home_goals == hg, t.c.away_goals == ag)).first()
                if exists:
                    continue
                conn.execute(insert(t).values(
                    match_id=mid, source=source, home_goals=hg,
                    away_goals=ag, fetched_at=_now()))
    except Exception as e:                              # noqa: BLE001
        logger.warning(f"score reports not written ({type(e).__name__}); "
                       f"the score itself is unaffected")


def _discard(session) -> None:
    session.info.pop(_PENDING, None)


def install() -> None:
    """Attach the two hooks to every SQLAlchemy Session. Idempotent."""
    global _installed
    if _installed:
        return
    from sqlalchemy import event
    from sqlalchemy.orm import Session
    from src.data.models import Match
    event.listen(Match.home_goals, "set", _on_set, retval=True)
    event.listen(Match.away_goals, "set", _on_set, retval=True)
    event.listen(Session, "after_flush", _collect)
    event.listen(Session, "after_commit", _write)
    event.listen(Session, "after_rollback", _discard)
    _installed = True


def disagreements(db, since: _dt.date) -> dict:
    """For the weekly report: fixtures whose sources reported different
    scores since `since`, and which score grading used (the `matches` row)."""
    from sqlalchemy import text
    with db.get_session() as s:
        rows = s.execute(text("""
            SELECT r.match_id, r.source, r.home_goals, r.away_goals,
                   m.home_goals, m.away_goals
            FROM match_score_reports r JOIN matches m ON m.id = r.match_id
            WHERE r.fetched_at >= :since ORDER BY r.match_id, r.fetched_at"""),
            {"since": since}).fetchall()
    by_match = {}
    for mid, src, hg, ag, mhg, mag in rows:
        e = by_match.setdefault(mid, {"reports": {}, "graded": (mhg, mag)})
        e["reports"].setdefault(src, set()).add((hg, ag))
    out = {}
    for mid, e in by_match.items():
        scores = set().union(*e["reports"].values())
        if len(scores) > 1:
            graded_by = [s for s, v in e["reports"].items()
                         if e["graded"] in v]
            out[mid] = {"reports": {s: sorted(v) for s, v in e["reports"].items()},
                        "graded": e["graded"], "graded_by": graded_by}
    return {"fixtures_reported": len(by_match), "disagreements": len(out),
            "fixtures": out}
