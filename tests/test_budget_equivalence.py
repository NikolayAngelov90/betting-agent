"""Budget accounting is UNCHANGED by the H1 deletion. Stage 40, Step 3.

THE CLAIM. Removing H1's reservation from `odds_quota` changes no credit
spend and no stop decision on the frozen days (11-28, 11-29, 12-02) or on
the next card's day (12-03). It is not argued from the code ("the
reservation is 0 outside the window"); it is MEASURED: this file drives the
real `OddsApiQuota` through a grid of ledger states and claims, and compares
every number with a table recorded from the code BEFORE the deletion
(`docs/selection-harness/budget_equivalence.json`, recorded at 3800a50).

WHAT A ROW IS. Per (day, month-to-date credits already spent, requests
asked): what `remaining()` and `max_requests()` report before the claim,
how many requests the claim GRANTS (the spend decision; 0 is the stop),
and the ledger and `remaining()` after. Plus a three-claim run where the
per-run ceiling stops it, and the ledger-unavailable path (fail-open for
normal pricing).

Pure apart from a throwaway SQLite ledger; every call passes `today=`, so
the result does not depend on the clock.
"""
import datetime as dt
import json
import pathlib

import src.data.database as db_mod
from src.data.models import Base
from src.data.odds_quota import OddsApiQuota

RECORD = pathlib.Path("docs/selection-harness/budget_equivalence.json")
DAYS = (dt.date(2026, 11, 28), dt.date(2026, 11, 29), dt.date(2026, 12, 2),
        dt.date(2026, 12, 3))
LEDGER = (0, 120, 300, 340, 346, 349, 350, 400)
ASKED = (0, 1, 3, 12, 24, 200)


def _mgr(path):
    mgr = db_mod.DatabaseManager(
        config=type("C", (), {"database": {"sqlite_path": str(path)}})())
    Base.metadata.create_all(mgr.engine)
    return mgr


def table(tmp: pathlib.Path) -> dict:
    """Every number the budget decides, over the grid. Deterministic."""
    rows = []
    n = 0
    for day in DAYS:
        for used0 in LEDGER:
            for asked in ASKED:
                n += 1
                q = OddsApiQuota(_mgr(tmp / f"g{n}.db"), monthly_budget=400,
                                 safety_margin=50)
                q.reconcile(used0, today=day)
                before = (q.used(today=day), q.remaining(today=day),
                          q.max_requests(today=day))
                granted = q.claim_requests(asked, today=day)
                rows.append({"day": day.isoformat(), "used0": used0,
                             "asked": asked, "used": before[0],
                             "remaining": before[1], "max_requests": before[2],
                             "granted": granted,
                             "used_after": q.used(today=day),
                             "remaining_after": q.remaining(today=day)})
    runs = []
    for day in DAYS:
        n += 1
        q = OddsApiQuota(_mgr(tmp / f"r{n}.db"), monthly_budget=400,
                         safety_margin=50, max_credits_per_run=24)
        q.reconcile(100, today=day)
        grants = [q.claim_requests(k, today=day) for k in (5, 5, 5)]
        q.release_requests(1, today=day)
        runs.append({"day": day.isoformat(), "grants": grants,
                     "spent_this_run": q.spent_this_run,
                     "used": q.used(today=day)})
    # the ledger-unavailable path: no api_budget table at all
    n += 1
    bare = db_mod.DatabaseManager(config=type(
        "C", (), {"database": {"sqlite_path": str(tmp / f"bare{n}.db")}})())
    q = OddsApiQuota(bare, monthly_budget=400, safety_margin=50)
    unavailable = {"available": q.available(),
                   "granted": q.claim_requests(7, today=DAYS[-1]),
                   "spent_this_run": q.spent_this_run}
    return {"rows": rows, "runs": runs, "unavailable": unavailable}


def test_BUDGET_DECISIONS_are_IDENTICAL_to_the_pre_deletion_record(tmp_path):
    got = table(tmp_path)
    exp = json.loads(RECORD.read_text(encoding="utf-8"))
    assert len(got["rows"]) == len(exp["rows"]) == 4 * 8 * 6
    diff = [(e, g) for e, g in zip(exp["rows"], got["rows"]) if e != g]
    assert not diff, f"{len(diff)} budget decision(s) moved, first: {diff[0]}"
    assert got["runs"] == exp["runs"], "a run's spend or stop moved"
    assert got["unavailable"] == exp["unavailable"]


def test_the_RECORD_is_not_vacuous():
    """The grid must contain every kind of decision, or equality proves
    little: full grants, partial grants (the walk-down), refusals (the stop),
    and the per-run ceiling cutting a run short."""
    exp = json.loads(RECORD.read_text(encoding="utf-8"))
    rows = exp["rows"]
    assert any(r["asked"] and r["granted"] == r["asked"] for r in rows)
    assert any(0 < r["granted"] < r["asked"] for r in rows)
    assert any(r["asked"] and r["granted"] == 0 for r in rows)
    assert any(sum(x["grants"]) < 15 for x in exp["runs"])
    assert exp["recorded_at_commit"] == "3800a50"


if __name__ == "__main__":       # records the table (run on the OLD code)
    import sys
    import tempfile
    t = table(pathlib.Path(tempfile.mkdtemp()))
    t["recorded_at_commit"] = sys.argv[1]
    RECORD.write_text(json.dumps(t, indent=1) + "\n", encoding="utf-8")
    print(f"recorded {len(t['rows'])} rows, {len(t['runs'])} runs")
