"""The cohort freeze and the bump-approval guard. The owner's decision of
2026-12-16 (docs/findings-inventory.md section 22).

A COHORT BUMP NEEDS ITS APPROVAL ON FILE. CODE_REVISION and every tracked key
feed the fingerprint, so a change to either moves (revision, fingerprint).
That pair must appear in the inventory on a line of the form

    **Bump approval:** `s5.27` / `8ce3bf`, 2026-12-16, owner approval: ...

and a bump dated before the freeze ends (2027-01-31) must say
`freeze exception` and name the owner's approval of it. Pure: reads files,
never the clock or a database.
"""
import datetime as dt
import pathlib
import re

import pytest

from scripts.confident_backtest import FREEZE, freeze_status
from tests.conftest import anchored

APPROVAL = re.compile(
    r"\*\*Bump approval:\*\*\s*`(s\d+\.\d+)`\s*/\s*`([0-9a-f]{6})`,\s*"
    r"(\d{4}-\d{2}-\d{2}),\s*(.+)")


def approvals(inventory: str):
    return [(m.group(1), m.group(2), dt.date.fromisoformat(m.group(3)), m.group(4))
            for m in APPROVAL.finditer(inventory)]


def approval_problems(inventory: str, revision: str, fingerprint: str) -> list:
    """Why (revision, fingerprint) has no valid approval on file. Pure."""
    rows = [r for r in approvals(inventory) if r[:2] == (revision, fingerprint)]
    if not rows:
        return [f"no **Bump approval:** line for `{revision}` / `{fingerprint}`"]
    out = []
    for _rev, _fp, day, basis in rows:
        low = basis.lower()
        if "owner" not in low:
            out.append(f"{revision}/{fingerprint}: the approval names no owner decision")
        if (revision != FREEZE["revision"] and day < FREEZE["until"]
                and "freeze exception" not in low):
            out.append(f"{revision}/{fingerprint} dated {day} falls inside the "
                       f"freeze (until {FREEZE['until']}) and is not a freeze exception")
    return out


def _current():
    from src.models.model_version import CODE_REVISION, model_version
    from src.utils.config import Config
    fp = model_version(Config("config/config.example.yaml")).rsplit(".", 1)[1]
    return CODE_REVISION, fp


INVENTORY = pathlib.Path("docs/findings-inventory.md")


def _inventory():
    return anchored(INVENTORY.read_text(encoding="utf-8"),
                    "## 22. The cohort freeze", "findings-inventory.md")


def test_the_CURRENT_cohort_has_its_owner_approval_on_file():
    text = _inventory()
    assert len(approvals(text)) >= 1, "the inventory carries approval lines"
    rev, fp = _current()
    assert approval_problems(text, rev, fp) == []


def test_the_FREEZE_holds_the_cohort_it_froze():
    rev, fp = _current()
    assert (FREEZE["revision"], FREEZE["fingerprint"]) == ("s5.27", "8ce3bf")
    assert (FREEZE["min_settled"], FREEZE["until"]) == (200, dt.date(2027, 1, 31))
    if (rev, fp) != (FREEZE["revision"], FREEZE["fingerprint"]):
        text = _inventory()
        assert approval_problems(text, rev, fp) == [], (
            "the frozen cohort changed without an approved freeze exception")


# ── known-wrong controls ────────────────────────────────────────────────────

BASE = ("**Bump approval:** `s5.27` / `8ce3bf`, 2026-12-16, owner approval: "
        "the merge rule.\n")


def test_KNOWN_WRONG_a_bump_with_NO_entry_is_REPORTED():
    assert approval_problems(BASE, "s5.28", "abc123") == [
        "no **Bump approval:** line for `s5.28` / `abc123`"]


def test_KNOWN_WRONG_a_TRACKED_KEY_change_moves_the_fingerprint_and_is_REPORTED():
    """Same revision, different fingerprint: a tracked key moved."""
    assert approval_problems(BASE, "s5.27", "fff000")


def test_KNOWN_WRONG_a_bump_INSIDE_the_freeze_needs_a_FREEZE_EXCEPTION():
    plain = BASE + ("**Bump approval:** `s5.28` / `abc123`, 2027-01-05, owner "
                    "approval: a repair.\n")
    assert any("not a freeze exception" in p
               for p in approval_problems(plain, "s5.28", "abc123"))
    ok = BASE + ("**Bump approval:** `s5.28` / `abc123`, 2027-01-05, freeze "
                 "exception, owner approval: cards were lost, cannot wait.\n")
    assert approval_problems(ok, "s5.28", "abc123") == []
    after = BASE + ("**Bump approval:** `s5.28` / `abc123`, 2027-02-03, owner "
                    "approval: the planned bundle.\n")
    assert approval_problems(after, "s5.28", "abc123") == []


def test_KNOWN_WRONG_an_entry_naming_NO_owner_decision_is_REPORTED():
    t = "**Bump approval:** `s5.28` / `abc123`, 2027-02-03, decided by a script.\n"
    assert any("names no owner" in p for p in approval_problems(t, "s5.28", "abc123"))


# ── the weekly freeze block ─────────────────────────────────────────────────

def test_the_FREEZE_ends_only_when_BOTH_conditions_hold():
    early = freeze_status("s5.27", 250, dt.date(2027, 1, 10))
    assert early["state"] == "FROZEN" and early["days_left"] == 21
    few = freeze_status("s5.27", 120, dt.date(2027, 2, 15))
    assert few["state"] == "FROZEN" and few["remaining_settled"] == 80
    done = freeze_status("s5.27", 200, dt.date(2027, 1, 31))
    assert done["state"] == "BUMP_MAY_BE_PLANNED"
    assert freeze_status("s5.28", 5, dt.date(2027, 3, 1))["state"] == "NOT_THE_FROZEN_COHORT"


def test_the_WEEKLY_report_carries_the_freeze():
    from scripts import confident_backtest as cb

    def _m(cohort, today, start):
        return {"cohort": cohort, "live": {"n": 37}}
    r = cb.prospective_by_cohort(today=dt.date(2026, 12, 21), measure=_m,
                                 disagreements=lambda since: {},
                                 composition=lambda v: {}, candidate=lambda: {},
                                 news=lambda: {})
    f = r["weekly"]["freeze"]
    assert (f["cohort"], f["settled"], f["remaining_settled"], f["state"]) == (
        "s5.27", 37, 163, "FROZEN")


# ── the backups' retention, a calendar reminder ─────────────────────────────

BACKUPS_KEPT_UNTIL = dt.date(2027, 1, 15)


@pytest.mark.calendar
def test_the_s55_BACKUPS_are_due_for_a_drop_proposal():
    """FAILS FROM 2027-01-15, by design: the backup_s55_* tables were kept 30
    days after the merge. When this goes red, PROPOSE dropping them to the
    owner (the local dump in the private reports folder stays). Do not move
    the date to silence it; the owner decides."""
    today = dt.date.today()
    if today >= BACKUPS_KEPT_UNTIL:
        pytest.fail("backup_s55_* reached 2027-01-15: propose dropping them "
                    "to the owner (the local dump stays)")
