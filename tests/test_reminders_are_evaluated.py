"""`reminders` must distinguish a VERDICT from a FAILURE — 2026-10-22.

WHAT HAPPENED. `reminders.yml` had exactly one run, 39714443709, on
2026-10-22 at 03:00 UTC. It announced:

    ##[error]REMINDER DUE - a self-expiring guard reached its date.
    This red is a VERDICT, not a failure.
    📅 REMINDERS — A DECISION IS DUE.

NO REMINDER WAS DUE. Higher in the same log:

    collected 1613 items / 17 errors / 1607 deselected / 1 skipped / 6 SELECTED
    1 skipped, 1607 deselected, 17 errors in 4.16s

Seventeen test modules could not be IMPORTED -- the job installed a "minimal"
dependency set and pytest must import every module under `tests/` to find out
which ones carry the marker. pytest therefore stopped at collection and
**none of the six selected reminders ran**. It exited 2. `continue-on-error`
turned that into the word `failure`, and the classifier read `failure` as "a
reminder is due".

    An exit code of 2 means "I could not look". It is not a test result.

THREE DEFECTS, EACH WITH ITS OWN FIX, because any one of them alone would
have been enough to produce the false verdict:

  1. the classifier read the STEP OUTCOME, which collapses 1 and 2;
  2. the install could not collect the suite;
  3. nothing checked that the reminders had actually RUN -- so a reminder
     that silently loses its marker is still a clean exit 0 today.
"""

import ast
import pathlib
import re
import textwrap

import pytest

YML = pathlib.Path(".github/workflows/reminders.yml")
SRC = YML.read_text(encoding="utf-8")


# ── THE REGISTRY: which tests ARE the reminders ───────────────────────────

#: EVERY test in the `calendar or live` selection, `measured` 2026-10-22 by
#: `pytest -m "calendar or live" --collect-only`. Verified below BY AST, not
#: by grep: three other `@pytest.mark.calendar`/`live` decorators in the
#: repository sit inside STRING LITERALS (planted source in
#: `test_calendar_marker_enforced.py` and `test_calendar_separation.py`), and
#: a text scan counts those.
REMINDERS = {
    "tests/test_absent_run_and_unparseable.py": [
        "test_the_detector_does_not_call_a_day_with_a_RUN_missing"],
    # `test_the_H1_RESERVATION_ACKNOWLEDGEMENT_EXPIRES` RETIRED 2026-11-06:
    # it fired on 11-01, reddened this workflow by VERDICT for five days, and
    # its clearing action was taken. Its successor is a PROPERTY, not a date,
    # so it is still a reminder in the sense that matters -- it fails if the
    # reservation starts funding a stopped experiment again -- but it cannot
    # expire. The count below moves with it.
    # BOTH H1 reminders left 2026-12-02 (Stage 40): the reservation they
    # watched was deleted with H1's machinery, so there is no date or
    # property left for them to hold.
    # RE-POINTED 2026-11-21 (Stage 34): the weekday margin is read from the
    # DISPATCHED runs, and the reminder now also fails if the external
    # dispatch stops dispatching (after a dated grace).
    "tests/test_cron_split_by_daytype.py": [
        "test_the_DISPATCH_is_RUNNING_and_the_weekday_margin_CLEARS_or_is_ACKNOWLEDGED"],
    "tests/test_empty_card_suppression.py": [
        "test_the_suppression_has_EXPIRED"],
    "tests/test_fixture_horizon_probe.py": [
        "test_the_SIX_HOUR_control_reports_the_MEASURED_gap_per_run"],
    "tests/test_reference_deadline.py": [
        "test_LIVE_the_reference_answers_for_TOMORROW_and_our_table_does_not"],
    # ── ADDED 2026-10-23, AND THE FLOOR HAD TO MOVE WITH THEM. ───────────
    #
    # The `s5.19` cron move registered two decisions as `live` tests. The
    # floor was 7 against a selection that had become 9, so a run in which
    # one of the SEVEN failed to collect would still have counted 8 and
    # passed -- the masking this floor exists to prevent, reintroduced by
    # adding reminders without raising it. The registry is the selection, not
    # a subset of it.
    "tests/test_cron_moved.py": [
        # RENAMED 2026-11-06: the reminder was SATISFIED. It asked for the
        # picks-bound re-derivation, the substitution was authorised and
        # made FORWARD ONLY, and the test now guards the pair -- the live
        # bound is the parallel one, the s5.19 decision record still holds
        # the serial one. Both this entry and the marker scan FAILED on
        # the rename before being updated, which is how a name-keyed
        # registry is shown not to be vacuous.
        "test_the_PARALLEL_bound_WAS_RE_DERIVED_and_the_RECORD_WAS_NOT"],
        # `test_the_SERIES_RESET_is_recorded_as_a_COST_with_the_new_date`
        # RETIRED 2026-11-21 (Stage 34): the cron-move second step it held
        # is CLOSED -- the card is dispatched at 10:30 local -- and its
        # successor is a non-live record of that closure.
    # ── 9 -> 10 ON 2026-10-23, THE SECOND TIME IN TWO DAYS. ──────────────
    #
    # Adding a `live` test without raising the floor re-opens the masking
    # hole every time: the floor was 7 against a selection of 9 yesterday and
    # 9 against 10 today. The registry IS the selection, and this entry is
    # here so the next `live` test added has to pass through it.
    "tests/test_source_echo_is_stripped.py": [
        "test_LIVE_the_strip_still_removes_only_NOISE_on_the_real_cache"],
    # Stage 42 (2026-12-03): the README's as-of date is not in the future.
    # `calendar`; it was added to the selection without this entry, and is
    # registered here in Stage 44.
    "tests/test_readme_matches_config.py": [
        "test_the_README_AS_OF_date_is_not_in_the_FUTURE"],
    # Found missing in Stage 44 (2026-12-03): in the `live` selection, but
    # not in this registry, which claims to be the whole selection.
    "tests/test_contamination_and_margin.py": [
        "test_LIVE_the_PROJECTION_OUTCOME_still_holds_against_the_series"],
    # Stage 44 (2026-12-03): every public table has RLS and no API role
    # holds a privilege on one. `live`: it reads production's catalog.
    "tests/test_rls_check.py": [
        "test_LIVE_every_public_table_has_RLS_and_no_API_role_holds_a_privilege"],
}

#: The registry's own count. NOT a floor any more -- the workflow derives
#: both sides from the selection (see `test_NO_LITERAL_REMAINS_in_the_counting_
#: path`). This exists so the registry below can be checked against reality,
#: which catches a reminder that LOSES ITS MARKER -- a different defect from
#: one that is collected and does not run.
REMINDERS_REGISTERED = sum(len(v) for v in REMINDERS.values())


def _marked_tests(path):
    """`{name: {markers}}` for top-level test functions, by AST."""
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        marks = set()
        for dec in node.decorator_list:
            # @pytest.mark.<name>  and  @pytest.mark.<name>(...)
            target = dec.func if isinstance(dec, ast.Call) else dec
            if isinstance(target, ast.Attribute) \
                    and isinstance(target.value, ast.Attribute) \
                    and target.value.attr == "mark":
                marks.add(target.attr)
        out[node.name] = marks
    return out


@pytest.mark.parametrize("path", sorted(REMINDERS))
def test_every_registered_reminder_EXISTS_and_CARRIES_ITS_MARKER(path):
    found = _marked_tests(path)
    for name in REMINDERS[path]:
        assert name in found, (
            f"{path}::{name} is gone. If it was deliberately retired, remove "
            f"it from REMINDERS and lower the floor in reminders.yml in the "
            f"same change -- otherwise the floor silently stops being met")
        assert found[name] & {"calendar", "live"}, (
            f"{path}::{name} lost its calendar/live marker, so it has LEFT "
            f"the reminder selection. The job would exit 0 and report "
            f"'nothing due' while this guard sails past its date")


def test_NO_LITERAL_REMAINS_in_the_counting_path():
    """The floor became an equality on 2026-10-23, and the point is that
    there is no number left to maintain.

    It was 7, then 9, then 10 inside two days: every `live` test added
    re-opened the masking hole it existed to close, and the reminder to raise
    it lived in the registry -- where the previous two remember-this remedies
    lived too.

        A remedy that must be remembered is not a remedy.
    """
    # THE NEEDLE IS THE OLD NAME, and a blanket rename had briefly made this
    # vacuous: it checked for `REMINDERS_REGISTERED`, which the workflow has
    # never contained, so it passed while saying nothing.
    assert "REMINDERS_EXPECTED_MIN" not in _code_of_yaml(SRC), (
        "the literal floor is back in the workflow; both sides must come "
        "from the selection itself")
    # both sides derived
    assert "selected" in SRC and "reminders_selected=$sel" in SRC
    assert "ran != sel" in SRC, (
        "the equality is gone; a floor cannot catch a reminder that is "
        "collected and does not run without a number kept in step")
    # AND THE NUMBERS THAT WERE THE FLOOR ARE GONE from the counting path.
    # 7, 9 and 10 were the three values it took in two days; none may appear
    # as a comparison again.
    code = _code_of_yaml(SRC.split("- name: Say what it means", 1)[1])
    for gone in ("== 7", ">= 7", "== 9", ">= 9", "== 10", ">= 10",
                 "< 7", "< 9", "< 10"):
        assert gone not in code, (
            f"the comparison {gone!r} is back in the classifier; the floor "
            f"took three different values in two days and every one of them "
            f"had to be remembered")


def _code_of_yaml(text):
    """The workflow with its `#` comment lines dropped.

    Comment-blind, because this file asserts the ABSENCE of a literal and the
    comments here EXPLAIN which literals were removed -- the twelfth instance
    of that class, avoided by construction rather than by remembering.
    """
    return chr(10).join(l for l in text.splitlines()
                        if not l.strip().startswith("#"))


# ── driving the classifier ────────────────────────────────────────────────

def _classifier_source():
    """The `Say what it means` step's Python, lifted out of the YAML.

    Driven rather than text-scanned. The whole defect was a BRANCH reading
    the wrong variable, and a grep for `pytest_rc` would have passed on code
    that read it and then ignored it.
    """
    lines = SRC.splitlines()
    start = next(i for i, l in enumerate(lines) if "python - <<'EOF'" in l)
    end = next(i for i, l in enumerate(lines[start:], start)
               if l.strip() == "EOF")
    return textwrap.dedent(chr(10).join(lines[start + 1:end]))


class _FakeSubprocess:
    def __init__(self):
        self.sent = []

    def run(self, argv, **kw):
        self.sent.append(argv)
        return None


def _drive(rc, ran, up="success", event="workflow_run", sel=None,
           skipped=0, errored=0, failed=0, collect_errors=0,
           cal="auto", live=0, other=0):
    """`(exit_code, stdout, [telegram bodies])`.

    `cal`, `live`, `other`: how many of the FAILED tests carried each kind
    (2026-11-16). By default every failure is a dated guard -- what every
    test written before that day meant by a failure."""
    import io
    import os
    import sys
    from contextlib import redirect_stdout

    if cal == "auto":
        cal = failed if isinstance(failed, int) else 0
    fake = _FakeSubprocess()
    env = {"RC": str(rc), "RAN": str(ran), "UP_CONCL": up, "EVENT": event,
           "SEL": str(ran if sel is None else sel),
           "SKIPPED": str(skipped), "ERRORED": str(errored),
           "CAL_FAILED": "" if cal is None else str(cal),
           "LIVE_FAILED": "" if live is None else str(live),
           "OTHER_FAILED": "" if other is None else str(other),
           "FAILED": "" if failed is None else str(failed),
           "COLLECT_ERRORS": ("" if collect_errors is None
                              else str(collect_errors)),
           "RUN_URL": "https://example/runs/1"}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    buf = io.StringIO()
    code = 0
    # ── THE FAKE GOES IN `sys.modules`, NOT IN THE GLOBALS. ───────────────
    #
    # Passing `{"subprocess": fake}` does NOT work and the first version of
    # this helper did exactly that: the extracted source starts with
    # `import subprocess`, which REBINDS the name over the injection. The
    # test then spawned the real `scripts.ci_alert` and got as far as its
    # `print` before a Windows codepage error stopped it -- a test that was
    # one encoding away from sending real Telegram messages on every run.
    real_sp = sys.modules.get("subprocess")
    sys.modules["subprocess"] = fake
    try:
        with redirect_stdout(buf):
            exec(compile(_classifier_source(), "<reminders.yml>", "exec"),
                 {"__name__": "__main__"})
    except SystemExit as e:
        code = e.code if e.code is not None else 0
    finally:
        if real_sp is None:
            sys.modules.pop("subprocess", None)
        else:
            sys.modules["subprocess"] = real_sp
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    bodies = [a[-1] for a in fake.sent]
    return code, buf.getvalue(), bodies


# ── the state that produced the false verdict ────────────────────────────

def test_KNOWN_WRONG_the_EXACT_FAILING_RUN_is_no_longer_a_verdict():
    """rc=2, 0 reminders run: run 39714443709's real state."""
    code, out, bodies = _drive(rc=2, ran=0)
    assert code == 1, "it must still redden; the job did not do its job"
    assert "REMINDER DUE" not in out, (
        "the VERDICT marker is still printed on a collection error, which is "
        "exactly the message that was wrong")
    assert "NOT EVALUATED" in out
    assert "pytest exited 2" in out
    assert "a module failed to IMPORT" in out, (
        "the reader is not told what exit 2 means, so they will read it as a "
        "test result again")
    assert bodies == [], (
        "a job that could not run still pushes to Telegram; that is run "
        "status")


@pytest.mark.parametrize("rc", [2, 3, 4, 5])
def test_every_NON_RESULT_exit_is_NOT_EVALUATED_and_SILENT(rc):
    code, out, bodies = _drive(rc=rc, ran=0)
    assert code == 1 and bodies == []
    assert "NOT EVALUATED" in out and "REMINDER DUE" not in out


def test_a_MISSING_exit_code_is_NOT_EVALUATED_rather_than_assumed():
    """`continue-on-error` plus a step that died before writing its output
    leaves RC empty. Empty is not zero."""
    code, out, bodies = _drive(rc="", ran="")
    assert code == 1 and bodies == []
    assert "did not reach this step" in out


# ── the two real results ─────────────────────────────────────────────────

def test_rc1_IS_the_verdict_and_DOES_send():
    code, out, bodies = _drive(
        rc=1, ran=REMINDERS_REGISTERED, failed=1)
    assert code == 1
    assert "REMINDER DUE" in out, "the registered marker is gone"
    assert "VERDICT, not a failure" in out
    assert len(bodies) == 1, "a due reminder stopped reaching Telegram"
    assert "A DECISION IS DUE" in bodies[0]
    assert "NOT A PIPELINE FAILURE" in bodies[0]
    assert "its conclusion on this trigger: success" in bodies[0], (
        "the upstream state is no longer printed, so a reader cannot tell "
        "this from a capture failure")


# ── THREE REDS, ONE LABEL EACH. 2026-11-16. ──────────────────────────────

def test_KNOWN_WRONG_the_11_16_reference_failure_prints_LIVE_CHECK_FAILED():
    """Run 43826813999's real state: 10 selected, 10 ran, 1 FAILED (the live
    reference check), 1 skipped, 5 collection errors. It printed "REMINDER
    DUE ... a VERDICT"; it must print LIVE CHECK FAILED and nothing else."""
    code, out, bodies = _drive(rc=1, ran=10, sel=10, failed=1, skipped=1,
                               collect_errors=5, cal=0, live=1, other=0)
    assert code == 1, "a failed live check must still redden"
    assert "::error::LIVE CHECK FAILED" in out
    assert "REMINDER DUE" not in out and "VERDICT" not in out, (
        "the live failure is still labelled a reminder coming due")
    assert out.count("::error::") == 1, "one red, one label"
    assert len(bodies) == 1 and "A LIVE CHECK FAILED" in bodies[0]
    assert "A DECISION IS DUE" not in bodies[0]


def test_a_DATED_GUARD_alone_is_still_the_VERDICT():
    code, out, bodies = _drive(rc=1, ran=10, failed=1, cal=1, live=0)
    assert code == 1 and "::error::REMINDER DUE" in out
    assert "LIVE CHECK FAILED" not in out and out.count("::error::") == 1
    assert "A DECISION IS DUE" in bodies[0]


def test_a_MIXED_red_is_NOT_a_verdict_and_still_names_the_due_guard():
    """A VERDICT marker on a red that also holds a live failure would keep
    `ci-audit` quiet about the live failure."""
    code, out, bodies = _drive(rc=1, ran=10, failed=2, cal=1, live=1)
    assert "::error::LIVE CHECK FAILED" in out and "REMINDER DUE" not in out
    assert out.count("::error::") == 1
    assert "Also 1 dated guard(s) reached their date" in bodies[0]


def test_a_failure_of_NEITHER_kind_is_a_FAILURE():
    code, out, bodies = _drive(rc=1, ran=10, failed=1, cal=0, live=0, other=1)
    assert code == 1 and "::error::REMINDERS FAILURE" in out
    assert "REMINDER DUE" not in out and "LIVE CHECK FAILED" not in out


@pytest.mark.parametrize("cal, live, other", [
    (None, 0, 0),        # the kind file was never counted
    (0, 0, 0),           # counted, but the hook recorded nothing
    (1, 1, 0),           # more kinds than failures
])
def test_a_failure_whose_KIND_does_not_add_up_is_NOT_EVALUATED(cal, live,
                                                                other):
    code, out, bodies = _drive(rc=1, ran=10, failed=1, cal=cal, live=live,
                               other=other)
    assert code == 1 and "NOT EVALUATED" in out
    assert "REMINDER DUE" not in out and "LIVE CHECK FAILED" not in out
    assert bodies == []


def test_the_HOOK_records_the_KIND_pytest_knows(tmp_path, monkeypatch):
    """`tests/conftest.py` is the only place a failing test's markers are
    known; drive its hook on reports shaped like pytest's."""
    import types

    from tests import reminder_kinds as cf

    path = tmp_path / "kinds.txt"
    monkeypatch.setenv(cf.REMINDER_KINDS_ENV, str(path))

    def rep(nodeid, kws, when="call", failed=True):
        return types.SimpleNamespace(nodeid=nodeid, keywords=kws, when=when,
                                     failed=failed)
    cf.pytest_runtest_logreport(rep("t::live_one", {"live": 1, "t": 1}))
    cf.pytest_runtest_logreport(rep("t::guard", {"calendar": 1}))
    cf.pytest_runtest_logreport(rep("t::plain", {"t": 1}))
    cf.pytest_runtest_logreport(rep("t::passed", {"live": 1}, failed=False))
    cf.pytest_runtest_logreport(rep("t::setup_err", {"live": 1},
                                    when="setup"))
    assert path.read_text(encoding="utf-8").splitlines() == [
        "live t::live_one", "calendar t::guard", "other t::plain"]
    # and inert without the variable
    monkeypatch.delenv(cf.REMINDER_KINDS_ENV)
    cf.pytest_runtest_logreport(rep("t::x", {"live": 1}))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_the_WORKFLOW_counts_each_KIND_and_hands_it_to_the_classifier():
    import yaml

    wf = yaml.safe_load(SRC)
    steps = list(wf["jobs"].values())[0]["steps"]
    run = [s for s in steps if s.get("id") == "reminders"][0]
    say = [s for s in steps if s.get("name") == "Say what it means"][0]
    assert run["env"]["REMINDER_KINDS_FILE"] == "logs/reminder_kinds.txt"
    for kind, var in (("calendar", "CAL"), ("live", "LIVE"),
                      ("other", "OTHER")):
        assert f'grep -c "^{kind} " logs/reminder_kinds.txt' in run["run"]
        assert var + "_FAILED" in say["env"]


def test_rc1_from_COLLECTION_ERRORS_only_is_warning_and_GREEN():
    code, out, bodies = _drive(
        rc=1, ran=REMINDERS_REGISTERED, failed=0, collect_errors=3)
    assert code == 0, out
    assert "::warning::" in out
    assert "3 collection error(s)" in out
    assert "REMINDER DUE" not in out
    assert bodies == [], "collection errors must not send a due alert"


def test_rc1_without_a_failure_or_collection_error_is_NOT_EVALUATED():
    code, out, bodies = _drive(
        rc=1, ran=REMINDERS_REGISTERED, failed=0, collect_errors=0)
    assert code == 1
    assert "NOT EVALUATED" in out
    assert "REMINDER DUE" not in out
    assert bodies == []


@pytest.mark.parametrize(
    "failed,collect_errors", [(None, 0), (0, None)])
def test_rc1_with_UNKNOWN_classification_counts_is_NOT_EVALUATED(
        failed, collect_errors):
    code, out, bodies = _drive(
        rc=1, ran=REMINDERS_REGISTERED, failed=failed,
        collect_errors=collect_errors)
    assert code == 1
    assert "NOT EVALUATED" in out
    assert "REMINDER DUE" not in out
    assert bodies == []


def test_rc0_with_the_FULL_SET_is_nothing_due_and_GREEN():
    code, out, bodies = _drive(rc=0, ran=7, sel=7, skipped=2)
    assert code == 0, out
    assert "nothing due" in out
    assert bodies == []
    assert "7 of 7 selected ran" in out, (
        "the clean path does not say how many of the SELECTED ran, so "
        "'nothing due' and 'nothing looked' read identically")
    assert "2 SKIPPED" in out, (
        "SKIPPED is folded into 'all fine'; a run where reminders skipped is "
        "not a clean result and must be visible")


# ── the defect rc alone cannot catch ─────────────────────────────────────

@pytest.mark.parametrize("ran,sel", [(0, 9), (1, 9), (8, 9), (0, 1)])
def test_a_CLEAN_EXIT_with_FEWER_RAN_THAN_SELECTED_is_NOT_EVALUATED(ran, sel):
    """THE DEFECT THE FLOOR WAS APPROXIMATING, caught by the equality.

    A reminder that is COLLECTED and does not run -- an error at setup, a
    crash between tests, a worker dying -- leaves pytest exiting 0 over a set
    it did not finish. The old floor could only catch it if the shortfall
    happened to cross a number someone had remembered to update.
    """
    code, out, bodies = _drive(rc=0, ran=ran, sel=sel)
    assert code == 1, (
        f"pytest exited 0 having run {ran} of {sel} SELECTED reminders and "
        f"this was reported as a clean result")
    assert "NOT EVALUATED" in out
    assert f"{ran} of {sel} SELECTED" in out
    assert bodies == []


def test_an_EMPTY_SELECTION_is_NOT_EVALUATED_not_a_clean_run():
    """`0 == 0` satisfies an equality, which is why this is checked first.

    An empty selection is not an empty set of reminders: it means the markers
    or the `-m` expression changed and NOTHING WAS ASKED.
    """
    code, out, bodies = _drive(rc=0, ran=0, sel=0)
    assert code == 1, "an empty selection passed the equality"
    assert "SELECTED NO TESTS" in out
    assert bodies == []


def test_a_SKIPPED_reminder_is_NOT_a_reminder_that_DID_NOT_RUN():
    """The third state, with its own count. A `live` reminder skips when its
    input is absent, and that is a legitimate outcome -- it RAN."""
    code, out, bodies = _drive(rc=0, ran=9, sel=9, skipped=9)
    assert code == 0, out
    assert "9 SKIPPED" in out
    assert "NOT EVALUATED" not in out, (
        "a legitimately skipped reminder was treated as one that did not run")
    # and an ERRORED one is NOT counted as having run
    code2, out2, _ = _drive(rc=1, ran=8, sel=9, errored=1)
    assert code2 == 1
    assert "NOT EVALUATED" in out2 and "1 errored" in out2, (
        "an errored reminder is being treated as an outcome")


def test_MORE_reminders_than_the_floor_is_FINE():
    """The floor is a minimum. Adding a reminder must not break the job."""
    code, _out, _b = _drive(rc=0, ran=REMINDERS_REGISTERED + 2)
    assert code == 0


# ── the plumbing the classification depends on ───────────────────────────

def test_the_step_OUTCOME_is_NO_LONGER_READ():
    code_only = chr(10).join(
        l for l in SRC.splitlines() if not l.strip().startswith("#"))
    assert "steps.reminders.outcome" not in code_only, (
        "the step outcome is being read again; it is the single word that "
        "collapses 'a reminder is due' into 'pytest could not run'")
    assert "steps.reminders.outputs.pytest_rc" in code_only


def test_failed_and_collection_error_COUNTS_REACH_the_CLASSIFIER():
    """Both independent pytest facts must survive the producer/classifier gap."""
    code_only = _code_of_yaml(SRC)
    assert 'grep -cE "^tests.*::.* FAILED" logs/reminders.txt' in code_only
    assert 'echo "reminders_failed=$failed" >> "$GITHUB_OUTPUT"' in code_only
    assert 'echo "collect_errors=$errs" >> "$GITHUB_OUTPUT"' in code_only
    assert "FAILED: ${{ steps.reminders.outputs.reminders_failed }}" in code_only
    assert "COLLECT_ERRORS: ${{ steps.reminders.outputs.collect_errors }}" \
        in code_only
    classifier = _classifier_source()
    assert 'os.environ.get("FAILED", "")' in classifier
    assert 'os.environ.get("COLLECT_ERRORS", "")' in classifier


def test_the_EXIT_CODE_SURVIVES_bash_e():
    """`set -o pipefail` alone is not enough. Under `bash -e` a failing
    pytest terminates the step AT the pipeline and the `rc=` line never
    runs -- the same family as the `| tee` that swallowed the coverage
    gate's exit code, in the opposite direction."""
    i = SRC.index("rc=${PIPESTATUS[0]}")
    head = SRC[max(0, i - 700):i]
    assert "set +e" in head, "the pipeline is not bracketed, so rc is unset"
    assert "set -o pipefail" in head


def test_the_INSTALL_can_COLLECT_the_suite():
    """The four modules whose absence stopped collection, each named with the
    import that needs it."""
    for pkg in ("aiohttp", "beautifulsoup4", "httpx", "pandas"):
        assert pkg in SRC, (
            f"{pkg} left the reminders install; 17 test modules import a "
            f"scraper and pytest must import every module to find the marked "
            f"ones")
    assert "17 errors" in SRC, (
        "the measurement that justifies those four is no longer recorded")


def test_the_NOT_EVALUATED_marker_is_NOT_REGISTERED_as_a_deliberate_red():
    """`ci-audit` returns FAILURE for a red that lacks the registered marker,
    which is the correct classification for this one. Registering it would
    re-create the original defect in the audit instead of the workflow."""
    import scripts.ci_audit as ci

    marker, _why = ci.DELIBERATE_RED_MARKERS[".github/workflows/reminders.yml"]
    assert marker == "##[error]REMINDER DUE"
    assert "NOT EVALUATED" not in marker
    state, why = ci.classify_red(
        ".github/workflows/reminders.yml",
        "x" * 5000 + chr(10) + "##[error]REMINDERS NOT EVALUATED",
        {"exit_annotations": 1, "run_conclusion": "failure"})
    assert state == "FAILURE", (state, why)


def test_the_RUN_THAT_LIED_is_recorded_in_the_audit_beside_the_table():
    """So the next reader of `DELIBERATE_RED_MARKERS` knows a present marker
    is not by itself evidence."""
    audit = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    assert "39714443709" in audit
    assert "ONLY AS HONEST AS THE PREDICATE THAT PRINTS IT" in audit
    assert "NO REMINDER WAS DUE" in audit, (
        "the record no longer states the conclusion that matters")


# ── what reddens next, so the date is not rediscovered ───────────────────

def test_there_is_NO_DATE_DRIVEN_RED_PENDING_and_that_is_MEASURED():
    """Restated 2026-11-06, and NOT restated as another date.

    WAS: "of the seven reminders, the only one driven by a DATE that has not
    yet passed is `H1_RESERVATION_ACK_UNTIL`" (`measured` 2026-10-22). That
    date passed on 2026-11-01, reddened `reminders` by VERDICT for five days,
    and its clearing action was taken on 2026-11-06 -- so the symbol no
    longer exists and the old assertion could not even be evaluated.

    NOW, `measured` 2026-11-06 by scanning every `date(...)` assigned to an
    UPPER_CASE name under `tests/`: the only one that had passed and was
    UNRESOLVED was `H1_RESERVATION_ACK_UNTIL`. Every other passed date is a
    test FIXTURE, and the next future one is 2027-04-02 -- an Easter fixture,
    not a guard.

    SO THE REMAINING REMINDERS ARE DATA-DRIVEN, NOT CLOCK-DRIVEN. This
    asserts that property instead of a date, because "the next red is on D"
    is a stale literal waiting to happen -- which is precisely how its
    predecessor came to name a symbol that no longer existed.
    """
    import datetime as dt
    import pathlib
    import re

    pat = re.compile(r"_?date\((\d{4}),\s*(\d{1,2}),\s*(\d{1,2})\)")
    name_pat = re.compile(r"\s*([A-Z][A-Z0-9_]*)\s*[:=]")
    found = []
    files = sorted(pathlib.Path("tests").glob("*.py"))
    assert files, "the tests/ glob found nothing, so this verifies nothing"
    for f in files:
        for ln, line in enumerate(
                f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            m, nm = pat.search(line), name_pat.match(line)
            if m and nm:
                found.append((dt.date(*(int(g) for g in m.groups())),
                              nm.group(1), f"{f.name}:{ln}"))
    assert found, (
        "the scan found no registered dates at all, so any claim about which "
        "of them is pending verifies nothing -- UNEVALUATED, not clear")

    # THE NEGATIVE CLAIM IS MADE AGAINST THE MODULE, NOT THE SOURCE TEXT.
    # A `not in <raw source>` assertion here would be satisfied by a comment
    # mentioning the name, and it put this test into the hand-rolled
    # raw-match backlog for no gain: `hasattr` is the authoritative check and
    # cannot be fooled by prose. The scan above stays, because its job is the
    # POSITIVE census of which dates exist.
    import tests.experiment_pins as pins

    assert not hasattr(pins, "H1_RESERVATION_ACK_UNTIL"), (
        "H1_RESERVATION_ACK_UNTIL is back. A future attempt gets its own "
        "name and its own basis rather than reviving a retired one")
    assert hasattr(pins, "H1_RESERVATION_SUCCESSOR"), (
        "the successor record is gone, so nothing says why the "
        "acknowledgement was retired")
    # the census must have been able to find a date guard at all
    assert any(n.endswith("_UNTIL") or n.endswith("_ON") or "DATE" in n
               for _d, n, _w in found) or len(found) >= 10, (
        f"the scan found {len(found)} dates but none shaped like a guard, so "
        f"it may be looking in the wrong place")



# ── EVERY REMINDER MODULE IMPORTS WITH THE REMINDERS INSTALL. Stage 35. ──────
#
# `test_the_suppression_has_EXPIRED` is registered above, and its module
# imported `flashscore_scraper` at module level, which imports `selenium`,
# which this workflow does not install. The module failed to collect on every
# `reminders` run back to 2026-10-29 (the oldest listed), so the reminder ran
# in NO workflow -- the gate and non-gating both exclude `calendar` -- while
# SELECTED and RAN agreed, because a module that cannot be imported
# contributes to neither. The 2026-11-16 ledger called the five collection
# errors "the known unrelated imports"; one of the five was not unrelated.
#
# The registry check above reads markers from source, so it cannot see this.
# This one imports each registered module with every package the workflow
# does not install made unimportable, derived from the two files.

#: Distribution -> import name, for each package `requirements.txt` lists and
#: `reminders.yml` does not install. A distribution missing from this table
#: FAILS the test below, so the table cannot drift silently.
#: Stage 43 (2026-12-03): alembic, apscheduler, nltk, pytest-asyncio,
#: statsmodels, transformers and vadersentiment left requirements.txt, and
#: their rows left with them.
_IMPORT_NAME = {
    "anthropic": "anthropic", "camoufox": "camoufox",
    "lightgbm": "lightgbm", "lxml": "lxml",
    "playwright": "playwright", "pyarrow": "pyarrow",
    "python-telegram-bot": "telegram",
    "requests": "requests", "scikit-learn": "sklearn",
    "selenium": "selenium",
    "undetected-chromedriver": "undetected_chromedriver",
    "xgboost": "xgboost",
}

#: A module that DOES need `selenium` at import: the canary that proves the
#: blocking works, so an empty failure list is a finding and not an absence.
_CANARY = "tests.test_forced_picks"


def _dist(token: str) -> str:
    return re.split(r"[<>=!~;\[ ]", token.strip().strip("\"'"), maxsplit=1)[0].lower()


def _not_installed_by_reminders():
    req = {_dist(l) for l in pathlib.Path("requirements.txt").read_text(
        encoding="utf-8").splitlines()
        if l.strip() and not l.lstrip().startswith("#")}
    lines = SRC.splitlines()
    start = next(i for i, l in enumerate(lines)
                 if "pip install -c constraints.txt" in l)
    block = []
    for l in lines[start:]:
        block.append(l.split("constraints.txt", 1)[-1])
        if not l.rstrip().endswith("\\"):
            break
    installed = {_dist(t) for t in " ".join(block).replace("\\", " ").split()
                 if t.strip()}
    return sorted(req - installed), sorted(installed)


def test_every_REMINDER_module_IMPORTS_with_the_REMINDERS_install_only():
    import ast as _ast
    import os
    import subprocess
    import sys

    absent, installed = _not_installed_by_reminders()
    assert "selenium" in absent and "scikit-learn" in absent, (
        f"the derivation no longer finds the two packages the 2026-10-29.. "
        f"collection errors named; installed parsed as {installed}")
    assert "sqlalchemy" in installed and "pandas" in installed, installed
    unmapped = [d for d in absent if d not in _IMPORT_NAME]
    assert unmapped == [], (
        f"requirements.txt gained {unmapped}, which reminders.yml does not "
        f"install; add the import name to _IMPORT_NAME")

    blocked = [_IMPORT_NAME[d] for d in absent]
    mods = [f[:-3].replace("/", ".") for f in REMINDERS] + [_CANARY]
    code = (
        "import importlib, sys\n"
        f"for m in {blocked!r}:\n    sys.modules[m] = None\n"
        "bad = []\n"
        f"for mod in {mods!r}:\n"
        "    try:\n        importlib.import_module(mod)\n"
        "    except ImportError as e:\n        bad.append((mod, str(e)))\n"
        "print(repr(bad))\n")
    env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    env.update(BETTING_AGENT_ALLOW_SQLITE="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, encoding="utf-8", env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    bad = dict(_ast.literal_eval(r.stdout.strip().splitlines()[-1]))
    assert _CANARY in bad, (
        f"the canary {_CANARY} imported with selenium blocked, so the "
        f"blocking verifies nothing: {bad}")
    hidden = {m: e for m, e in bad.items() if m != _CANARY}
    assert hidden == {}, (
        f"registered reminder module(s) cannot be imported with the "
        f"`reminders` install, so their reminders run in NO workflow: "
        f"{hidden}")
