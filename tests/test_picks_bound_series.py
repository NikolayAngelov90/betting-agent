"""The parallel-regime picks series, driven on its REAL path — 2026-10-22.

WHY THIS FILE EXISTS. `parallel_regime_picks_series()` shipped in `c2eef6d`
calling a function that did not exist:

    started = as_datetime(r.get("createdAt"))
    NameError: name 'as_datetime' is not defined

Every `ci-audit` run on that commit died with it — three runs, and the audit's
own crash banner was correct: NOTHING was audited. The 2,312-test gating suite
passed, because the only test that reached `main()` had stubbed `_sh` to return
`""`, so the function took its UNEVALUATED early return and the loop below it
was never executed by anything.

    A test that drives only the error branch certifies the error branch.

So: the happy path, with runs that MUST be counted and runs that must NOT be,
each for a different reason, and the timestamp helper on its own.
"""

import datetime as dt
import json

import pytest

import scripts.ci_audit as ci


@pytest.fixture(autouse=True)
def _no_cache():
    """The series memoises per `limit`. Without this, the first test's fake
    runs answer every later test."""
    ci._PICKS_SERIES_CACHE.clear()
    yield
    ci._PICKS_SERIES_CACHE.clear()


# ── the helper that did not exist ──────────────────────────────────────────

@pytest.mark.parametrize("raw,expect", [
    ("2026-10-22T03:00:13Z", dt.datetime(2026, 10, 22, 3, 0, 13,
                                         tzinfo=dt.timezone.utc)),
    ("2026-10-22T03:00:13+00:00", dt.datetime(2026, 10, 22, 3, 0, 13,
                                              tzinfo=dt.timezone.utc)),
])
def test_the_timestamp_helper_PARSES_what_github_sends(raw, expect):
    assert ci._as_datetime(raw) == expect


@pytest.mark.parametrize("raw", [None, "", "not-a-time", "2026-13-99T00:00:00Z"])
def test_the_timestamp_helper_returns_NONE_rather_than_RAISING(raw):
    """`completedAt` is ABSENT on a step that never finished. A raise here
    takes the whole audit down, which is exactly what happened."""
    assert ci._as_datetime(raw) is None


# ── the series, on runs that count ─────────────────────────────────────────

def _fake_sh(runs, step_times, descendants=("cccb0e6", "deadbee"),
             removal_descendants=(), conclusions=None):
    """A `_sh` that answers the commands the series issues.

    Stage 32: `git rev-list X..HEAD` answers PER COMMIT -- the parallel
    regime's start and the review-removal commit that ends it have different
    descendants -- and each picks step carries a `conclusion`, `success`
    unless `conclusions` says otherwise."""
    conclusions = conclusions or {}

    def _sh(*args):
        if args[:3] == ("gh", "run", "list"):
            return json.dumps(runs)
        if args[:2] == ("git", "rev-list"):
            rng = args[2]
            if rng.startswith(ci.REVIEW_REMOVED_SINCE):
                return chr(10).join(removal_descendants)
            return chr(10).join(descendants)
        if args[:3] == ("gh", "run", "view"):
            run_id = args[3]
            done = step_times.get(run_id)
            if done is None:
                return json.dumps({"jobs": []})
            return json.dumps({"jobs": [{"steps": [
                {"name": ci.PICKS_STEP_NAME, "completedAt": done,
                 "conclusion": conclusions.get(run_id, "success")}]}]})
        return ""
    return _sh


def test_a_SCHEDULED_WEEKDAY_run_ON_THE_NEW_COMMIT_is_counted(monkeypatch):
    """The path the NameError lived on. 2026-10-22 is a Thursday."""
    runs = [{"databaseId": 1, "createdAt": "2026-10-22T03:00:00Z",
             "event": "schedule", "headSha": "deadbeef1234"}]
    monkeypatch.setattr(ci, "_sh", _fake_sh(
        runs, {"1": "2026-10-22T03:35:06Z"}))
    s = ci.parallel_regime_picks_series()
    assert s["n"] == 1, s
    assert s["members"] == [1]
    assert s["max"] == pytest.approx(35.1, abs=0.05)
    assert s["mean"] == pytest.approx(35.1, abs=0.05)
    assert s["sd"] == 0.0, "one point has no spread"
    assert s["mean_plus_3sd"] == pytest.approx(35.1, abs=0.05)
    assert s.get("state") != "UNEVALUATED"


def test_SEVERAL_runs_give_a_MEAN_and_a_SPREAD(monkeypatch):
    runs = [{"databaseId": i, "createdAt": f"2026-10-2{d}T03:00:00Z",
             "event": "schedule", "headSha": "deadbeef"}
            for i, d in ((1, 0), (2, 1), (3, 2))]      # Tue, Wed, Thu
    monkeypatch.setattr(ci, "_sh", _fake_sh(runs, {
        "1": "2026-10-20T03:30:00Z",    # 30
        "2": "2026-10-21T03:40:00Z",    # 40
        "3": "2026-10-22T03:50:00Z",    # 50
    }))
    s = ci.parallel_regime_picks_series()
    assert s["n"] == 3
    assert s["mean"] == pytest.approx(40.0)
    assert s["max"] == pytest.approx(50.0)
    assert s["sd"] > 0, "three distinct values must have a spread"
    assert s["mean_plus_3sd"] > s["mean"]


# ── the series, on runs that must NOT count, each for its own reason ───────

@pytest.mark.parametrize("run,step,why", [
    ({"databaseId": 9, "createdAt": "2026-10-22T03:00:00Z",
      "event": "workflow_dispatch", "headSha": "deadbeef"},
     "2026-10-22T03:35:00Z",
     "a DISPATCHED run skips the scheduler lateness the bound exists to cover"),
    ({"databaseId": 9, "createdAt": "2026-10-24T03:00:00Z",
      "event": "schedule", "headSha": "deadbeef"},
     "2026-10-24T03:35:00Z",
     "2026-10-24 is a Saturday and the bound is a WEEKDAY population"),
    ({"databaseId": 9, "createdAt": "2026-10-22T03:00:00Z",
      "event": "schedule", "headSha": "0ldc0mmit999"},
     "2026-10-22T03:35:00Z",
     "the commit does not contain the parallel review, so it is the OLD "
     "regime and regimes are not pooled"),
    ({"databaseId": 9, "createdAt": "2026-10-22T03:00:00Z",
      "event": "schedule", "headSha": ""},
     "2026-10-22T03:35:00Z",
     "an empty headSha cannot be placed in either regime"),
    ({"databaseId": 9, "createdAt": "2026-10-22T03:00:00Z",
      "event": "schedule", "headSha": "deadbeef"},
     None,
     "the picks step never completed, so the run has no time-to-picks"),
])
def test_the_runs_that_must_NOT_be_counted(monkeypatch, run, step, why):
    monkeypatch.setattr(ci, "_sh", _fake_sh(
        [run], {} if step is None else {"9": step}))
    s = ci.parallel_regime_picks_series()
    assert s["n"] == 0, f"counted a run it must not: {why}"
    assert s["members"] == []
    assert s["mean_plus_3sd"] is None, (
        "an empty series must report None, never 0.0 -- a zero bound would "
        "read as a perfect margin")


def test_an_EMPTY_series_is_n0_and_an_UNREADABLE_gh_is_UNEVALUATED(monkeypatch):
    """The distinction that cost the most to get right: `""` would otherwise
    read as n=0, which is the state this series is legitimately in."""
    monkeypatch.setattr(ci, "_sh", _fake_sh([], {}))
    empty = ci.parallel_regime_picks_series()
    assert empty["n"] == 0 and empty.get("state") != "UNEVALUATED"

    ci._PICKS_SERIES_CACHE.clear()
    monkeypatch.setattr(ci, "_sh", lambda *a: "")
    unread = ci.parallel_regime_picks_series()
    assert unread["n"] is None
    assert unread["state"] == "UNEVALUATED"
    assert "UNKNOWN" in unread["reason"]


# ── KNOWN-WRONG CONTROL ────────────────────────────────────────────────────

def test_KNOWN_WRONG_the_formatter_would_have_CRASHED_on_a_real_series():
    """The regression, stated as the shape rather than the symbol.

    `format_picks_bound_status` is handed the dict the series returns. Before
    the fix the series could not PRODUCE a populated dict at all -- it raised
    first -- so the formatter's n>0 branch had never run against real output.
    Drive it.
    """
    out = ci.format_picks_bound_status({
        "n": 3, "mean": 40.0, "sd": 8.16, "mean_plus_3sd": 64.5, "max": 50.0,
        "regime": ci.PICKS_BOUND_NEW_POPULATION, "needed": 10,
        "to_ten_weeks": 1.4, "to_ten_date": "2026-11-01", "members": [1, 2, 3],
    })
    assert "n=3" in out and "mean=40.0" in out
    assert "mean+3sd=64.5" in out
    assert str(ci.FULL_CARD_PICKS_MAX) in out, (
        "the block must keep naming the constant the margin actually uses")
    assert "!!" not in out, "a status block is not a finding"


def test_KNOWN_WRONG_a_name_that_does_not_exist_is_caught_at_IMPORT():
    """Why the NameError survived the suite: nothing called the function.

    `compile` with the module's own source would not have caught it either --
    a NameError is a RUNTIME error. The defence is the test above this one,
    not a static check, and saying so here stops the next person reaching for
    a linter and believing it covered them.
    """
    import pathlib
    src = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    compile(src, "scripts/ci_audit.py", "exec")      # passes BEFORE the fix
    assert "def _as_datetime(" in src, (
        "the helper the two call sites need is gone again")
    assert "as_datetime(r.get" not in src.replace("_as_datetime(r.get", ""), (
        "a call to the UNPREFIXED name is back")



# ── Stage 32 Part D: the membership rule and the regime split ──────────────

@pytest.mark.parametrize("conclusion", ["skipped", "failure", "cancelled",
                                        None])
def test_a_picks_step_that_did_not_SUCCEED_is_NOT_a_run(monkeypatch,
                                                        conclusion):
    """Three of the twelve runs behind 64.59 were SKIPPED steps -- the test
    gate failed, the picks step never ran, and it still carried a
    `completedAt` a few seconds later (7.05, 5.05, 5.72 min)."""
    runs = [{"databaseId": 1, "createdAt": "2026-10-27T03:00:00Z",
             "event": "schedule", "headSha": "deadbeef"}]
    monkeypatch.setattr(ci, "_sh", _fake_sh(
        runs, {"1": "2026-10-27T03:07:03Z"},
        conclusions={"1": conclusion}))
    s = ci.parallel_regime_picks_series()
    assert s["n"] == 0, f"a {conclusion} picks step was counted as a run"


def test_KNOWN_WRONG_the_same_run_SUCCEEDING_is_counted(monkeypatch):
    runs = [{"databaseId": 1, "createdAt": "2026-10-27T03:00:00Z",
             "event": "schedule", "headSha": "deadbeef"}]
    monkeypatch.setattr(ci, "_sh", _fake_sh(
        runs, {"1": "2026-10-27T03:30:00Z"}))
    assert ci.parallel_regime_picks_series()["n"] == 1


def test_the_REVIEW_REMOVAL_ends_one_regime_and_starts_the_next(monkeypatch):
    """A run on a commit containing 3c1133e belongs to the NO-REVIEW series
    and not to the parallel one. Regimes are not pooled."""
    runs = [{"databaseId": 1, "createdAt": "2026-11-12T03:00:00Z",
             "event": "schedule", "headSha": "deadbeef"},
            {"databaseId": 2, "createdAt": "2026-11-13T03:00:00Z",
             "event": "schedule", "headSha": "4fcdd83aaaa"}]
    sh = _fake_sh(runs, {"1": "2026-11-12T03:19:27Z",
                         "2": "2026-11-13T03:19:50Z"},
                  descendants=("cccb0e6", "deadbee", "4fcdd83"),
                  removal_descendants=("4fcdd83",))
    monkeypatch.setattr(ci, "_sh", sh)
    par = ci.parallel_regime_picks_series()
    rem = ci.removal_regime_picks_series()
    assert par["members"] == [1] and rem["members"] == [2]
    assert (par["since"], par["until"]) == (ci.PARALLEL_REVIEW_SINCE,
                                            ci.REVIEW_REMOVED_SINCE)
    assert (rem["since"], rem["until"]) == (ci.REVIEW_REMOVED_SINCE, None)
    assert ci.REVIEW_REMOVED_SINCE == "3c1133e"


@pytest.mark.parametrize("binding, n, state", [
    (70.0, 1, "CLEAR"),
    (56.0, 1, "ACKNOWLEDGED"),
    (56.0, 9, "ACKNOWLEDGED"),
    (56.0, 10, "LAPSED"),
    (56.0, None, "UNEVALUATED"),
    (60.0 - 35.2, 1, "ACKNOWLEDGED"),
    (60.0 - 35.3, 1, "EXCEEDS"),
    (-10.0, 1, "EXCEEDS"),
])
def test_the_ACKNOWLEDGEMENT_holds_on_its_MECHANISM_and_has_NO_DATE(
        binding, n, state):
    ack = ci.weekday_margin_shortfall_is_acknowledged(binding, n)
    assert ack["state"] == state, ack
    c = ci.DURATION_TERM_CONSERVATISM
    assert c["conservatism_min"] == pytest.approx(85.54 - 50.34)
    assert set(c).isdisjoint({"review", "review_date", "expires", "until"}), (
        "an acknowledgement with a DATE fires on a day when nothing happened")
    assert "re-derive" in c["clearing_action"]


def test_the_CONSERVATISM_is_the_figure_the_TEST_puts_in_its_duration_term():
    """85.54 is not typed from memory: it is mean+3sd of the series the
    weekday-margin test reads."""
    import statistics
    du = ci.MARGIN_RUN_DURATIONS_BY_DAYTYPE["weekday"]
    m3 = statistics.mean(du) + 3 * statistics.pstdev(du)
    assert m3 == pytest.approx(
        ci.DURATION_TERM_CONSERVATISM["test_duration_term_mean_plus_3sd"],
        abs=0.01)
    assert ci.PARALLEL_REGIME_CORRECTED["mean_plus_3sd"] == pytest.approx(
        ci.DURATION_TERM_CONSERVATISM["best_estimate_mean_plus_3sd"])


# ── Stage 33 Part C: the AUDIT's margin finding, on its mechanism ──────────

def test_the_AUDIT_CONSERVATISM_is_DERIVED_from_its_stored_runs():
    """Not typed: mean+3sd of the 13 stored runs, with and without each
    run's own review minutes, against the live constant."""
    import statistics
    runs = ci.PARALLEL_REGIME_RUNS_TTP_AND_REVIEW
    assert len(runs) == 13
    m3 = lambda v: statistics.mean(v) + 3 * statistics.pstdev(v)  # noqa
    c = ci.AUDIT_DURATION_CONSERVATISM
    assert c["corrected_membership_mean_plus_3sd"] == pytest.approx(50.34)
    assert c["corrected_review_removed_mean_plus_3sd"] == pytest.approx(46.90)
    # the SUPERSEDED term's conservatism (2026-11-29): a record now
    assert c["conservatism_min"] == pytest.approx(
        ci.PICKS_BOUND_PARALLEL_SUPERSEDED["mean_plus_3sd"] - m3([t - r for _d, t, r in runs]))
    assert c["conservatism_min"] == pytest.approx(17.69, abs=0.005)
    # the review took 0.00-2.73 min on these runs -- NOT 5-21
    assert max(r for _d, _t, r in runs) < 3.0


def _cons():
    return ci.AUDIT_DURATION_CONSERVATISM["conservatism_min"]


@pytest.mark.parametrize("over, n, state", [
    (-0.001, 1, "ACKNOWLEDGED"),     # just inside what the mechanism covers
    (+0.001, 1, "EXCEEDS"),          # just past it: lateness grew
    (-5.0, 9, "ACKNOWLEDGED"),
    (-5.0, 10, "LAPSED"),            # the no-review series can be re-derived
    (-5.0, None, "UNEVALUATED"),
])
def test_DRIVEN_both_ways_at_the_BOUNDARY(over, n, state):
    """`over` is the shortfall minus the coverage: negative is covered,
    positive is not. The comparison is UNROUNDED -- on 2026-11-14 the two
    agreed to 0.016 min."""
    binding = ci.MARGIN_ALARM_MIN - (_cons() + over)
    ack = ci.audit_margin_shortfall_is_acknowledged(binding, n)
    assert ack["state"] == state, ack


def test_a_CLEARING_margin_needs_no_acknowledgement():
    assert ci.audit_margin_shortfall_is_acknowledged(
        ci.MARGIN_ALARM_MIN + 1, 1)["state"] == "CLEAR"


def test_the_2026_11_14_reading_is_ACKNOWLEDGED_and_one_second_more_is_NOT():
    """+12.3225 against 30 on 2026-11-14: covered by 0.016 min."""
    assert ci.audit_margin_shortfall_is_acknowledged(12.3225, 1)[
        "state"] == "ACKNOWLEDGED"
    assert ci.audit_margin_shortfall_is_acknowledged(12.30, 1)[
        "state"] == "EXCEEDS"
    assert ci.audit_margin_shortfall_is_acknowledged(12.12, 1)[
        "state"] == "EXCEEDS", "the 2026-11-13 reading was 0.19 short"


def test_the_AUDIT_reddens_on_every_state_but_ACKNOWLEDGED():
    """From the AST: the `margin.schedule` finding is keyed -- and so can
    redden -- only in the `else` of `if mech["state"] == "ACKNOWLEDGED"`.
    ANCHORED: the finding key is found exactly once.

    Since 2026-11-16 that branch lives in `schedule_margin_report`, which
    also decides the marker (the second mark-follows-the-alarm instance);
    `main` calls it and extends `_keyed` with what it returns."""
    import ast
    import pathlib
    src = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keyed = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") == "append" and n.args
             and isinstance(n.args[0], ast.Tuple) and n.args[0].elts
             and isinstance(n.args[0].elts[0], ast.Constant)
             and n.args[0].elts[0].value == "margin.schedule"]
    assert len(keyed) == 1
    guards = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and (ast.get_source_segment(src, n.test) or "")
              == 'mech["state"] == "ACKNOWLEDGED"']
    assert len(guards) == 1
    in_else = {id(c) for stmt in guards[0].orelse for c in ast.walk(stmt)}
    assert id(keyed[0]) in in_else
    # and what it keys reaches the audit's findings
    assert "_keyed.extend(_sm_keyed)" in src


# ── A DISPATCHED RUN PUBLISHES THE CARD FROM `DISPATCH_SINCE`. Stage 35. ────
#
# The series admitted `event == "schedule"` alone. From 2026-11-21 the card is
# published by a dispatch and the scheduled run is the fallback the gate
# stops, with no picks step to time -- so the no-review series stood at n=6
# while four dispatched days passed, its "about" date slid 11-26 -> 11-28 ->
# 12-01, and it could never reach the n=10 its re-derivation waits for.

def _removal_run(rid, iso, event):
    return {"databaseId": rid, "createdAt": iso, "event": event,
            "headSha": "deadbeef"}


def test_a_DISPATCHED_weekday_run_after_DISPATCH_SINCE_is_COUNTED(monkeypatch):
    """2026-11-23 is a Monday: the dispatch at 08:30:43, picks 08:58:42."""
    runs = [_removal_run(1, "2026-11-23T08:30:43Z", "workflow_dispatch")]
    monkeypatch.setattr(ci, "_sh", _fake_sh(
        runs, {"1": "2026-11-23T08:58:42Z"},
        removal_descendants=("deadbee",)))
    s = ci.removal_regime_picks_series()
    assert s["n"] == 1 and s["members"] == [1], s
    assert s["max"] == pytest.approx(27.98, abs=0.01)


def test_KNOWN_WRONG_the_same_dispatch_BEFORE_DISPATCH_SINCE_is_a_RERUN(
        monkeypatch):
    """The pair: identical but for its date, and it must stay out."""
    runs = [_removal_run(1, "2026-11-17T08:30:43Z", "workflow_dispatch")]
    monkeypatch.setattr(ci, "_sh", _fake_sh(
        runs, {"1": "2026-11-17T08:58:42Z"},
        removal_descendants=("deadbee",)))
    assert ci.removal_regime_picks_series()["n"] == 0
    assert ci._publishes_the_card(
        {"event": "workflow_dispatch",
         "createdAt": ci.DISPATCH_SINCE.isoformat() + "T08:30:00Z"}) is True
    assert ci._publishes_the_card(
        {"event": "push", "createdAt": "2026-11-23T08:30:00Z"}) is False


def test_the_FALLBACK_the_GATE_STOPPED_has_no_time_to_picks(monkeypatch):
    """A scheduled run whose picks job was skipped carries no picks step;
    it is admitted by the rule and contributes nothing."""
    runs = [_removal_run(2, "2026-11-23T22:24:23Z", "schedule")]
    monkeypatch.setattr(ci, "_sh", _fake_sh(
        runs, {}, removal_descendants=("deadbee",)))
    assert ci.removal_regime_picks_series()["n"] == 0
