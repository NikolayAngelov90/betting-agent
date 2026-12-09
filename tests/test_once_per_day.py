"""One card per day, DRIVEN. Stage 34, 2026-11-21.

The card is published by an external dispatch at 10:30 Europe/Sofia with a
late fallback cron behind it; either can start `daily-picks`, and GitHub
queues a second run behind the first. These tests drive the REAL code -- the
workflow's `once` gate (`scripts/once_per_day.main`), the real `--picks` CLI
path in `betting_agent.main`, and `pick_runs` written to and read from a real
SQLite database -- and count what reached the client. A stand-in agent supplies
the day's picks; everything that decides whether to send is the production
code.

THE WORKFLOW'S ORDER IS REPRODUCED, NOT ASSUMED: `daily-picks.yml`'s
concurrency group is workflow-level and never cancels, so a second run starts
only after the first has finished. Each `_workflow_run` below is one whole run:
the gate first, and the picks path only if the gate let it through.
"""
import asyncio
import datetime as dt
import pathlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from scripts import once_per_day
from src.data import pick_runs as pr


@pytest.fixture
def db(tmp_path, monkeypatch):
    from src.data.database import DatabaseManager
    monkeypatch.delenv("DATABASE_URL", raising=False)
    mgr = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "once.db")}))
    assert not mgr.is_postgres
    mgr.create_tables()
    return mgr


class _Client:
    """Every client message the run sent: the card, or the zero-pick line."""

    def __init__(self):
        self.messages = []

    async def send_daily_picks(self, picks, **kw):
        self.messages.append(("card" if picks else
                              f"line:{kw.get('no_picks_outcome')}", len(picks)))


def _agent(db, client, *, picks=1, fail=False, errors=0, stage="EVALUATED"):
    a = MagicMock()
    a.db = db
    a.shutdown = AsyncMock()
    a.telegram = client
    a.telegram.enabled = True
    a.config = SimpleNamespace(get=lambda k, d=None: {
        "betting.selection_mode": "confident_value",
        "notifications.suppress_picks_summary": False}.get(k, d))
    # A REAL BetRecommendation: the send reads `match_id` (0 skips the
    # injury lookup) and the console listing after it reads the rest.
    from src.betting.value_calculator import BetRecommendation
    made = [BetRecommendation(
        match="A vs B", match_id=0, market="1X2", selection="Home Win",
        odds=1.75, predicted_probability=0.55, expected_value=-0.04,
        confidence=0.55, kelly_stake_percentage=0.0, recommended_stake=0.0,
        reasoning="r", risk_level="low", league="spain/laliga2")
        for _ in range(picks)]

    async def _get_daily_picks(**kw):
        if fail:
            raise RuntimeError("planted crash before any outcome is recorded")
        a.last_pick_run = {"stage": stage, "slate": 5, "fixtures": 5,
                           "errors": errors}
        return made, made, []
    a.get_daily_picks = _get_daily_picks
    a.get_stats = MagicMock(return_value={})
    return a


def _picks_path(agent):
    """The real `--picks` CLI path, as the workflow's picks step runs it."""
    from src.agent.betting_agent import main
    with patch("src.agent.betting_agent.FootballBettingAgent",
               return_value=agent), \
         patch("src.agent.betting_agent._configure_cli_runtime"), \
         patch("sys.argv", ["betting_agent", "--picks", "--force"]):
        asyncio.run(main())


def _workflow_run(db, client, today, capsys=None, event="workflow_dispatch",
                  now=None, **agent_kw):
    """One whole `daily-picks` run: the `once` gate, then -- only if the gate
    let it through -- the picks path. Returns whether the gate stopped it.

    THE EVENT AND THE CLOCK ARE PINNED, NEVER INHERITED (Stage 35). Both
    layers read `GITHUB_EVENT_NAME` and the UTC clock to recognise a late
    fallback; this file gates the card, and inside a real Actions run those
    are the run's own. Unpinned, a test here would read live state."""
    now = now or dt.datetime.combine(today, dt.time(18, 0),
                                     tzinfo=dt.timezone.utc)
    out_file = pathlib.Path(db.config.database["sqlite_path"]).with_suffix(
        ".out")
    out_file.write_text("", encoding="utf-8")
    with patch.dict("os.environ", {"GITHUB_OUTPUT": str(out_file),
                                   "GITHUB_EVENT_NAME": event}),             patch.object(pr, "_utcnow", lambda: now):
        once_per_day.main(db=db, today=today, event=event, now=now)
        already = "already_ran=true" in out_file.read_text(encoding="utf-8")
        if not already:
            try:
                _picks_path(_agent(db, client, **agent_kw))
            except RuntimeError:
                pass                 # the planted crash: the run failed
    return already


def _outcomes(db, today):
    from src.data.models import PickRun
    with db.get_session() as s:
        return [r.outcome for r in s.query(PickRun)
                .filter(PickRun.pick_date == today)
                .order_by(PickRun.recorded_at).all()]


TODAY = dt.date.today()


# ── THE FOUR CONTROLS ────────────────────────────────────────────────────────

def test_DISPATCH_then_SCHEDULE_one_card(db):
    client = _Client()
    assert _workflow_run(db, client, TODAY) is False      # the 10:30 dispatch
    assert _workflow_run(db, client, TODAY) is True       # the fallback cron
    assert client.messages == [("card", 1)], client.messages
    assert _outcomes(db, TODAY) == [pr.PICKS_MADE, pr.ALREADY_RAN_TODAY]


def test_SCHEDULE_only_one_card(db):
    """A missed dispatch: the fallback alone produces the day's card."""
    client = _Client()
    assert _workflow_run(db, client, TODAY) is False
    assert client.messages == [("card", 1)]
    assert _outcomes(db, TODAY) == [pr.PICKS_MADE]


def test_TWO_DISPATCHES_one_card(db):
    client = _Client()
    _workflow_run(db, client, TODAY)
    _workflow_run(db, client, TODAY)
    _workflow_run(db, client, TODAY)                      # and a third start
    assert client.messages == [("card", 1)], client.messages
    assert _outcomes(db, TODAY).count(pr.ALREADY_RAN_TODAY) == 2


@pytest.mark.parametrize("first", ["crash", "incomplete"])
def test_a_FAILED_first_run_leaves_the_day_open_and_the_second_SENDS(db,
                                                                     first):
    """A crash before any outcome is written, and a run that recorded
    INCOMPLETE (errors, no pick): neither completes the day."""
    client = _Client()
    if first == "crash":
        _workflow_run(db, client, TODAY, fail=True)
    else:
        _workflow_run(db, client, TODAY, picks=0, errors=2)
    assert client.messages == [], "the failed run reached the client"
    assert _workflow_run(db, client, TODAY) is False, (
        "the gate closed a day that no run completed")
    assert client.messages == [("card", 1)]


# ── AND THE CASES AROUND THEM ────────────────────────────────────────────────

def test_a_ZERO_PICK_day_is_COMPLETED_too_and_the_line_is_not_sent_twice(db):
    client = _Client()
    _workflow_run(db, client, TODAY, picks=0)
    _workflow_run(db, client, TODAY, picks=0)
    assert client.messages == [("line:NONE_QUALIFIED", 0)], client.messages
    assert _outcomes(db, TODAY) == [pr.NONE_QUALIFIED, pr.ALREADY_RAN_TODAY]


def test_a_GATE_that_FAILS_OPEN_is_caught_by_the_IN_RUN_guard(db, capsys):
    """The `once` job errors (fail open); the picks step still refuses."""
    client = _Client()
    _workflow_run(db, client, TODAY)
    _picks_path(_agent(db, client))                       # gate bypassed
    assert client.messages == [("card", 1)], client.messages
    assert "ALREADY RAN TODAY" in capsys.readouterr().out
    assert _outcomes(db, TODAY)[-1] == pr.ALREADY_RAN_TODAY


def test_YESTERDAY_does_not_close_TODAY(db):
    """A completed row for yesterday leaves today open."""
    client = _Client()
    pr.record(db, pick_date=TODAY - dt.timedelta(days=1),
              selection_mode="confident_value", outcome=pr.PICKS_MADE,
              fixtures_on_slate=5, fixtures_evaluated=5, analysis_errors=0,
              picks_saved=3)
    assert _workflow_run(db, client, TODAY) is False
    assert client.messages == [("card", 1)]


def test_the_LOSS_ALERTS_literal_equals_the_modules():
    from scripts import pipeline_loss_alert as pla
    assert pla.NOT_A_DAY_OUTCOME == pr.NOT_A_DAY_OUTCOME

def test_the_gate_FAILS_OPEN_on_an_unreadable_database(tmp_path, capsys):
    broken = SimpleNamespace(get_session=lambda: (_ for _ in ()).throw(
        RuntimeError("database down")))
    out = tmp_path / "out"
    with patch.dict("os.environ", {"GITHUB_OUTPUT": str(out)}):
        rc = once_per_day.main(db=broken, today=TODAY)
    written = out.read_text(encoding="utf-8")
    assert "already_ran=false" in written, written
    assert rc == 0 and "FAILING OPEN" in capsys.readouterr().out


def test_a_column_PRODUCTION_DOES_NOT_HAVE_YET_cannot_reopen_the_day(
        db, tmp_path, monkeypatch):
    """Stage 51. Between a merge that adds a `pick_runs` column and the run
    that migrates it, the gate read the whole MODEL row, errored, and failed
    open: a second full run on a finished day. DRIVEN with the newest column
    physically absent: the day stays closed and the no-op is recorded."""
    from sqlalchemy import inspect, text

    from scripts import once_per_day as opd
    from src.data.models import PickRun
    day = dt.date(2026, 12, 9)
    with db.engine.begin() as c:
        c.execute(text("ALTER TABLE pick_runs DROP COLUMN price_sources"))
    cols = [c["name"] for c in inspect(db.engine).get_columns("pick_runs")]
    # exact: the model's own columns, less the one just dropped
    assert sorted(cols + ["price_sources"]) == sorted(
        c.name for c in PickRun.__table__.columns)
    assert pr.record(db, pick_date=day, selection_mode="confident_value",
                     outcome=pr.NONE_QUALIFIED, fixtures_on_slate=21,
                     fixtures_evaluated=20, analysis_errors=0, picks_saved=0)
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert opd.main(db=db, today=day, event="schedule",
                    now=dt.datetime(2026, 12, 9, 19, 0,
                                    tzinfo=dt.timezone.utc)) == 0
    said = out.read_text(encoding="utf-8")
    assert "already_ran=" in said, "anchor: the gate wrote its decision"
    assert said.strip() == "already_ran=true"
    with db.engine.connect() as c:
        got = [r[0] for r in c.execute(text(
            "SELECT outcome FROM pick_runs ORDER BY id"))]
    assert got == [pr.NONE_QUALIFIED, pr.ALREADY_RAN_TODAY]


def test_ALREADY_RAN_never_COMPLETES_a_day():
    assert pr.ALREADY_RAN_TODAY not in pr.COMPLETED
    assert pr.ALREADY_RAN_TODAY in pr.NOT_A_DAY_OUTCOME


def test_ALREADY_RAN_is_never_the_DAYS_outcome_for_any_reader():
    """The three readers that take the latest row per day as the day's
    outcome skip it -- otherwise a no-op run would overwrite the answer."""
    for path in ("scripts/pipeline_loss_alert.py", "scripts/first_run_check.py",
                 "scripts/confident_backtest.py"):
        src = pathlib.Path(path).read_text(encoding="utf-8")
        assert "ALREADY_RAN_TODAY" in src, f"{path} does not skip it"


# ── THE WORKFLOW CARRIES IT ──────────────────────────────────────────────────

def test_the_WORKFLOW_skips_the_whole_job_on_ALREADY_RAN_and_fails_open():
    wf = yaml.safe_load(pathlib.Path(".github/workflows/daily-picks.yml")
                        .read_text(encoding="utf-8"))
    main_job = wf["jobs"]["daily-picks"]
    assert list(wf["jobs"])[0] == "daily-picks", "the main job moved"
    assert main_job["needs"] == "once"
    cond = main_job["if"]
    assert "needs.once.outputs.already_ran != 'true'" in cond
    assert "!cancelled()" in cond, (
        "without it a FAILED gate would skip the job and lose the card")
    once = wf["jobs"]["once"]
    assert once["outputs"]["already_ran"] == "${{ steps.once.outputs.already_ran }}"
    assert any("scripts.once_per_day" in (s.get("run") or "")
               for s in once["steps"])
    # runs never overlap: workflow-level group, never cancelled
    assert wf["concurrency"] == {"group": "daily-picks",
                                 "cancel-in-progress": False}


# ── THE LATE FALLBACK: YESTERDAY'S SLOT AFTER MIDNIGHT. Stage 35. ────────────
#
# The fallback's lateness reached 684 min on 2026-11-23 (11:00 -> 22:24 UTC);
# midnight is 780 min after 11:00. A slot that lands after it reads the NEW
# date as open and, unguarded, publishes that day's card at one in the morning
# -- after which the 10:30 dispatch finds the day done and stops.

def _at(hh, mm):
    return dt.datetime.combine(TODAY, dt.time(hh, mm), tzinfo=dt.timezone.utc)


def test_a_LATE_FALLBACK_after_midnight_publishes_NOTHING(db):
    client = _Client()
    assert _workflow_run(db, client, TODAY, event="schedule",
                         now=_at(0, 40)) is True
    assert client.messages == [], client.messages
    assert _outcomes(db, TODAY) == [], (
        "a late fallback is about yesterday's slot; it must not write a row "
        "for a day that has not run")
    # and the day is still open for the dispatch, which publishes it
    assert _workflow_run(db, client, TODAY, now=_at(8, 30)) is False
    assert client.messages == [("card", 1)], client.messages


def test_KNOWN_WRONG_without_the_rule_the_late_fallback_PUBLISHES(db,
                                                                 monkeypatch):
    """The harm, reproduced: the 00:40 run sends the card and the dispatch
    is stopped."""
    monkeypatch.setattr(pr, "late_fallback", lambda *a, **k: False)
    client = _Client()
    assert _workflow_run(db, client, TODAY, event="schedule",
                         now=_at(0, 40)) is False
    assert _workflow_run(db, client, TODAY, now=_at(8, 30)) is True
    assert client.messages == [("card", 1)]
    assert _outcomes(db, TODAY) == [pr.PICKS_MADE, pr.ALREADY_RAN_TODAY]


def test_the_IN_RUN_guard_stops_a_late_fallback_when_the_gate_FAILED_OPEN(db):
    client = _Client()
    with patch.dict("os.environ", {"GITHUB_EVENT_NAME": "schedule"}),             patch.object(pr, "_utcnow", lambda: _at(0, 40)):
        _picks_path(_agent(db, client))
    assert client.messages == [] and _outcomes(db, TODAY) == []


@pytest.mark.parametrize("event, hh, mm, why", [
    ("schedule", 20, 58, "the fallback on its own day, after 11:00"),
    ("schedule", 11, 0, "the fallback exactly on its nominal minute"),
    ("workflow_dispatch", 8, 30, "the 10:30 dispatch, before 11:00 UTC"),
    ("workflow_dispatch", 2, 0, "a manual dispatch: someone chose the time"),
])
def test_a_run_that_is_NOT_a_late_fallback_still_PUBLISHES(db, event, hh, mm,
                                                          why):
    client = _Client()
    assert _workflow_run(db, client, TODAY, event=event,
                         now=_at(hh, mm)) is False, why
    assert client.messages == [("card", 1)], why


def test_the_FALLBACK_minute_is_the_WORKFLOW_cron():
    wf = yaml.safe_load(pathlib.Path(".github/workflows/daily-picks.yml")
                        .read_text(encoding="utf-8"))
    crons = [c["cron"] for c in wf[True]["schedule"]]
    assert crons == ["0 11 * * *"], crons
    minute, hour = crons[0].split()[:2]
    assert int(hour) * 60 + int(minute) == pr.FALLBACK_CRON_UTC_MIN


# ── A LOST CARD IS RED, DRIVEN END TO END. Stage 37. ───────────────────────

@pytest.mark.parametrize("stage, picks, want, red", [
    (pr.STAGE_NO_PRICED_FIXTURES, 0, pr.NO_PRICED_FIXTURES, True),  # 11-29
    ("EVALUATED", 0, pr.NONE_QUALIFIED, False),
    ("EVALUATED", 1, pr.PICKS_MADE, False),
])
def test_DRIVEN_the_picks_path_PUBLISHES_the_day_and_the_COLOUR_follows(
        db, stage, picks, want, red):
    """The real `--picks` path records the day and writes `pick_outcome`;
    the workflow's own colour script then reads what was written. 11-29's
    state ends the run red; a day where nothing qualified stays green."""
    from tests.test_red_run_policy import _run
    client = _Client()
    _workflow_run(db, client, TODAY, picks=picks, stage=stage)
    out = pathlib.Path(db.config.database["sqlite_path"]).with_suffix(
        ".out").read_text(encoding="utf-8")
    got = [l.split("=", 1)[1] for l in out.splitlines()
           if l.startswith("pick_outcome=")]
    assert got == [want], out
    code, log = _run({"PICK_OUTCOME": got[0]})
    assert (code != 0) is red, (want, code, log)



@pytest.mark.parametrize("ref_state, red", [
    ("NO_SCHEDULED_FIXTURES", False),  # the reference confirms an empty day
    ("OK", True),                      # it has fixtures: discovery failed
    ("FETCH_FAILED", True),            # it could not confirm
])
def test_DRIVEN_an_EMPTY_slate_asks_the_REFERENCE_and_the_COLOUR_follows(
        db, monkeypatch, ref_state, red):
    """2026-12-02. The real `--picks` path records NO_FIXTURES, asks the
    reference through its own seam (`reference_earliest`, Stage 33's), and
    the workflow's colour script decides from both outputs."""
    import scripts.schedule_deadline as sd
    from tests.test_red_run_policy import _run
    asked = []
    monkeypatch.setattr(sd, "reference_earliest",
                        lambda day, **k: asked.append(day) or
                        {"state": ref_state})
    _workflow_run(db, _Client(), TODAY, picks=0, stage=pr.STAGE_NO_FIXTURES)
    out = pathlib.Path(db.config.database["sqlite_path"]).with_suffix(
        ".out").read_text(encoding="utf-8")
    got = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
    assert got.get("pick_outcome") == pr.NO_FIXTURES, out
    assert got.get("pick_reference") == ref_state, out
    assert asked == [TODAY], "the reference was not asked about today"
    code, log = _run({"PICK_OUTCOME": got["pick_outcome"],
                      "PICK_REFERENCE": got["pick_reference"]})
    assert (code != 0) is red, (ref_state, code, log)


def test_a_day_WITH_fixtures_never_asks_the_reference(db, monkeypatch):
    import scripts.schedule_deadline as sd
    monkeypatch.setattr(sd, "reference_earliest", lambda *a, **k: (
        _ for _ in ()).throw(AssertionError("asked on a priced day")))
    _workflow_run(db, _Client(), TODAY, picks=1)
