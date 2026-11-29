"""Two margins, not one — the structural fact and the actionable one.

    2026-10-21. Rule 3: every margin prints its basis and its coverage, and
    the pair is never reduced to the optimistic half.

WHY THE SPLIT. `min(reference, floor)` always returned the floor, because the
floor IS the observed earliest kickoff over all 30 configured leagues. So one
number reported a structural statement about the pipeline's duration while
looking like a day-specific deadline. Measured 2026-10-21: floor 09:30 against
today's actual earliest kickoff of 15:30 — six hours pessimistic.

    STRUCTURAL   vs the floor. True every day, no action clears it.
    ACTIONABLE   vs the day's earliest kickoff per the reference. A manual
                 dispatch answers this one, so by CLR-2 it is the one that
                 may alarm.
"""

import datetime as dt

import pytest

import scripts.schedule_deadline as sd

WEEKDAY = dt.date(2026, 10, 22)       # a Thursday
CRON = 0
DELAYS = [200.0, 240.0, 260.0, 280.0, 300.0, 220.0, 230.0, 250.0]
DURATIONS = [30.0, 40.0, 42.0, 45.0, 50.0, 60.0, 35.0, 38.0]


def _ref(minute=None, state="OK"):
    return {"min": minute, "state": state, "league": "europe/champions-league",
            "leagues_present": ["europe/champions-league"],
            "leagues_absent": ["england/premier-league"]}


def test_BOTH_margins_are_returned_and_both_name_their_coverage():
    m = sd.two_margins(WEEKDAY, _ref(16 * 60 + 45), CRON, DELAYS, DURATIONS)
    assert set(m) >= {"structural", "actionable", "residual", "alarms_on"}
    for key in ("structural", "actionable"):
        a = m[key]
        assert a["coverage"], f"{key} has no coverage statement"
        assert a["deadline_basis"], f"{key} has no basis"
        assert a["kind"] == key.upper()
    # the two coverages are DIFFERENT, which is the whole point
    assert m["structural"]["coverage"] != m["actionable"]["coverage"]
    assert "30" in m["structural"]["coverage"]
    assert "9 of 30" in m["actionable"]["coverage"]


def test_the_ALARM_is_on_the_ACTIONABLE_margin():
    """CLR-2: an alarm fires on the quantity its clearing action changes, and
    a dispatch changes only the day-specific one."""
    m = sd.two_margins(WEEKDAY, _ref(16 * 60 + 45), CRON, DELAYS, DURATIONS)
    assert m["alarms_on"] == "actionable"
    assert m["structural"]["acknowledged"]["review"], (
        "the structural breach has no dated review")
    assert m["structural"]["acknowledged"]["action"], (
        "the structural breach names no action")


def test_the_REGISTERED_MINIMUM_is_NOT_edited():
    """Rule: a pre-registered threshold is not refitted to a later
    measurement."""
    assert sd.MIN_ACCEPTABLE_MARGIN_MIN == 60
    m = sd.two_margins(WEEKDAY, _ref(16 * 60 + 45), CRON, DELAYS, DURATIONS)
    assert m["structural"]["min_margin"] == 60
    assert m["actionable"]["min_margin"] == 60


def test_an_ABSENT_reference_is_UNEVALUATED_not_a_clear_margin():
    """THE THIRD STATE. "The reference saw nothing" is not "the margin is
    fine", and the structural half must still be reported."""
    m = sd.two_margins(WEEKDAY, _ref(None, "NO_FIXTURE"), CRON, DELAYS,
                       DURATIONS)
    assert m["actionable"]["verdict"] == "UNEVALUATED"
    assert "NOT a clear margin" in m["actionable"]["reason"]
    assert m["structural"]["verdict"] in ("ALARM", "CLEAR"), (
        "the structural margin went missing when the reference did")
    out = sd.format_two_margins(m)
    assert "STRUCTURAL" in out and "UNEVALUATED" in out


def test_KNOWN_WRONG_a_day_whose_EARLIEST_is_an_UNCOVERED_league():
    """THE CONTROL, drawn from the case that motivated the split.

    2026-10-21: the reference reported 16:45 (champions-league) and the card's
    true earliest kickoff was 15:30, carried by a league the reference does
    not cover. The ACTIONABLE margin is WRONG on such a day — optimistic by
    the residual — and the STRUCTURAL margin must still be reported, so the
    pair is never silently reduced to the optimistic half.
    """
    REPORTED, TRUE = 16 * 60 + 45, 15 * 60 + 30
    m = sd.two_margins(WEEKDAY, _ref(REPORTED), CRON, DELAYS, DURATIONS)
    honest = sd.two_margins(WEEKDAY, _ref(TRUE), CRON, DELAYS, DURATIONS)

    # the actionable margin is OPTIMISTIC by exactly the residual
    over = m["actionable"]["binding"] - honest["actionable"]["binding"]
    assert abs(over - (REPORTED - TRUE)) < 1e-6
    assert over == pytest.approx(75.0), (
        f"the known case is 75 minutes optimistic, got {over}")

    # and the structural half is UNCHANGED by the reference being wrong,
    # which is what makes it the safety claim
    assert m["structural"]["binding"] == honest["structural"]["binding"]
    out = sd.format_two_margins(m)
    assert "STRUCTURAL" in out, "the pair was reduced to the optimistic half"
    assert "UPPER BOUND" in out, (
        "the actionable margin is printed without saying it is an upper bound")


def test_the_RESIDUAL_is_stated_and_it_EXCEEDS_the_threshold():
    """The unsafe direction, handled explicitly rather than assumed away.

    The directive expected the residual to be ~15 minutes and the threshold to
    exceed it. MEASURED, IT DOES NOT: the 15 minutes was the SELF-ANCHORED
    FLOOR's exposure, a different quantity which is now zero by construction.
    The reference's own residual had never been measured. Simulated
    2026-10-21 over n=605 days, it is 75m at the median and exceeds 60m on
    51.6% of days — so an actionable margin clearing 60 is NECESSARY, NOT
    SUFFICIENT, and this test pins that rather than letting it be forgotten.
    """
    r = sd.REFERENCE_RESIDUAL
    assert r["n_days"] == 605
    assert r["p50"] == 75
    assert r["over_60"] / r["n_days"] > 0.5, (
        "the residual no longer exceeds 60m on most days - re-measure, and if "
        "it has genuinely fallen below the threshold, say so and re-state "
        "whether the actionable margin can carry the safety claim alone")
    assert r["exceeds_threshold"] is True
    assert r["p50"] > sd.MIN_ACCEPTABLE_MARGIN_MIN, (
        "the median residual no longer exceeds the registered minimum")
    assert "simulated" in r["provenance"] and "2026-10-21" in r["provenance"]
    out = sd.format_two_margins(
        sd.two_margins(WEEKDAY, _ref(16 * 60 + 45), CRON, DELAYS, DURATIONS))
    assert "NECESSARY, NOT SUFFICIENT" in out
    assert "does NOT exceed the residual" in out


def test_the_EXPOSURE_term_is_still_printed_at_ZERO():
    """A term that disappears when satisfied cannot be seen to have been
    satisfied. The FLOOR's exposure is zero by construction and stays visible;
    it is a different quantity from the REFERENCE's residual above."""
    assert sd.COVERAGE_EXPOSURE["weekday"]["p99"] == 0
    assert sd.EFFECTIVE_MIN_MARGIN == {"weekday": 60, "weekend": 60}
    assert sd.REFERENCE_RESIDUAL["p99"] != sd.COVERAGE_EXPOSURE["weekday"]["p99"], (
        "the two residuals have been conflated; they measure different things")


# ══════════ THE DURATION TERM MEASURES TIME-TO-PICKS ══════════════════════
#
#     2026-10-21. Rule 7: a figure measures what it claims to.

import pathlib
import statistics

import scripts.ci_audit as _ci


def test_the_duration_term_is_TIME_TO_PICKS_not_the_FULL_RUN():
    """The margin asks whether the CARD is saved before the earliest kickoff.

    Everything after the picks step is yesterday's business -- the Flashscore
    results scrape, the late settle, the alerts, the cache saves -- and none
    of it can affect whether today's card beats today's kickoff. The term used
    to charge the card for all of it.
    """
    ttp = _ci.MARGIN_RUN_DURATIONS_BY_DAYTYPE
    full = _ci.MARGIN_RUN_DURATIONS_FULL_BY_DAYTYPE
    for dtype in ("weekday", "weekend"):
        a, b = ttp[dtype], full[dtype]
        m3 = lambda v: statistics.mean(v) + 3 * statistics.pstdev(v)
        assert m3(a) < m3(b), (
            f"{dtype}: the margin's series is no longer tighter than the "
            f"full-run series, so it is measuring the full run again")
        assert max(a) < max(b), f"{dtype}: the maxima no longer differ"
    # the weekday correction, pinned with its figures
    assert abs(m3_ := (statistics.mean(ttp["weekday"])
                       + 3 * statistics.pstdev(ttp["weekday"]))) > 0
    assert 84.0 < m3_ < 87.0, (
        f"the weekday time-to-picks bound moved to {m3_:.1f}; re-measure and "
        f"re-state the structural acknowledgement's figure with it")


def test_the_SUPERSEDED_series_is_RETAINED():
    """A correction that deletes what it corrected cannot be checked."""
    full = _ci.MARGIN_RUN_DURATIONS_FULL_BY_DAYTYPE
    assert len(full["weekday"]) >= 70 and len(full["weekend"]) >= 30
    src = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    assert "WRONG quantity for the margin" in src, (
        "the retained series does not say it is the wrong one for this use, "
        "so the next reader may take it for the current figure")


DAY_TYPES = ("weekday", "weekend")


def test_the_ACKNOWLEDGEMENT_is_KEYED_BY_DAY_TYPE():
    """RESTATED 2026-11-06. It was ONE unkeyed figure covering both.

    The structural floor is 30 minutes earlier at the weekend
    (OBSERVED_EARLIEST_LOCAL_MIN 720 vs 750), so the same lateness produces a
    materially different deficit -- and the single -7.4 figure had been
    measured on a WEDNESDAY and applied to Sundays.
    """
    assert set(sd.STRUCTURAL_ACK) == set(DAY_TYPES), (
        f"the acknowledgement is not keyed by day type: "
        f"{sorted(sd.STRUCTURAL_ACK)}")
    for d in DAY_TYPES:
        e = sd.STRUCTURAL_ACK[d]
        for field in ("since", "measured", "measured_at", "binding",
                      "jitter", "why", "action", "review", "lag_n"):
            assert e.get(field) is not None, f"{d} has no {field}"


def test_the_ACKNOWLEDGEMENT_carries_the_MEASURED_figure_at_FULL_PRECISION():
    """A figure in an acknowledgement is the one thing a reader trusts without
    checking, so it must not be a DISPLAYED value.

    Recorded three times now: -19.8 was computed against a duration term that
    measured the wrong quantity; -7.0 was a loose transcription of 60 - 52.6;
    and on 2026-11-06 I pinned the printed -30.1 and the predicate refused the
    live -39.306530 on its first exposure.
    """
    for d in DAY_TYPES:
        e = sd.STRUCTURAL_ACK[d]
        assert e["measured_at"] != round(e["measured_at"], 1), (
            f"{d}: the reading {e['measured_at']} is stored at display "
            f"precision, which is how a floor comes to refuse its own "
            f"reading")
        assert e["binding"] == pytest.approx(
            e["measured_at"] - e["jitter"]), (
            f"{d}: the floor is not the reading minus the jitter")
        assert e["binding"] < e["measured_at"], (
            f"{d}: a floor at or above the reading re-alarms on the next "
            f"arriving point")


def test_the_BINDING_TERM_IS_NAMED_and_it_is_the_LATENESS():
    """The cause, with its n and its shape: if the lag distribution moved,
    the record must say so and say whether it is unimodal under this cron."""
    wd = sd.STRUCTURAL_ACK["weekday"]
    # THE CURRENT FIGURES, WITH THE CURRENT n. The entry first carried the
    # n=10 readings (332.3/40.7) beside a `lag_n` of 11 -- an inconsistency
    # inside one record, restated 2026-11-06. Asserting the superseded
    # numbers would have passed on the historical note alone, which is how a
    # restatement gets to look like a measurement.
    for frag in ("337.4", "42.1", "389.75", "UNIMODAL", "n=11"):
        assert frag in wd["why"], (
            f"the weekday acknowledgement does not record {frag!r}, so the "
            f"binding term is not identified at its current n")
    assert wd["lag_n"] == 11, (
        f"lag_n is {wd['lag_n']} but the why-text says n=11; one record must "
        f"not carry two sample sizes")
    assert "40.35" in wd["why"] or "26.5" in wd["why"], (
        "the duration term is not stated beside the lateness, so a reader "
        "cannot see which one dominates")


def test_VARIANCE_BEFORE_MEAN_is_SUPERSEDED_but_NOT_DELETED():
    """Rule 4, and the other half of it: a measured lesson is not deleted
    because it stopped being the lever.

    Parallelising the review cut the sd 18.4 -> 10.8 and bought +30.5 min
    against +3.5 for the retrain move. That ordering claim is still true. It
    is no longer the ACTION, because the binding term is a 332-minute
    lateness that a 30-minute saving cannot close.
    """
    for d in DAY_TYPES:
        sup = sd.STRUCTURAL_ACK[d]["superseded_action"]
        for fig in ("+30.5", "18.4", "10.8", "+3.5", "+4.0", "n=72"):
            assert fig in sup, f"{d}: {fig} is no longer recorded anywhere"
        assert sd.STRUCTURAL_ACK[d]["superseded_binding"] == pytest.approx(
            -7.4), "the figure this replaced is not recorded"
        assert "INSTRUMENTATION ERROR" in \
            sd.STRUCTURAL_ACK[d]["superseded_why"], (
            "the record no longer says that most of the original shortfall "
            "was a measurement error rather than slow code")
        act = sd.STRUCTURAL_ACK[d]["action"]
        assert "manual" in act.lower() or "dispatch" in act.lower(), (
            f"{d}: the live action does not name a lever that moves a "
            f"lateness term")


def test_it_ALARMS_ON_DETERIORATION_per_day_type_and_the_drive_is_EXPLICIT():
    today = dt.date(2026, 11, 6)
    for d in DAY_TYPES:
        floor = sd.STRUCTURAL_ACK[d]["binding"]
        for covered in (floor, floor + 0.01, floor + 10, 0.0, 5.0):
            assert sd.structural_breach_is_acknowledged(covered, d, today), (
                f"{d}: deficit {covered:+.2f} is no worse than the "
                f"acknowledged {floor:+.2f} and must be COVERED")
        for alarms in (floor - 0.01, floor - 10, -500.0):
            assert sd.structural_breach_is_acknowledged(
                alarms, d, today) == {}, (
                f"{d}: deficit {alarms:+.2f} is WORSE than {floor:+.2f} and "
                f"must alarm -- deterioration is an event")


def test_KNOWN_WRONG_a_WEEKEND_figure_is_not_covered_by_the_WEEKDAY_entry():
    """The conflation, driven. This is what one unkeyed figure permitted."""
    today = dt.date(2026, 11, 6)
    weekend_reading = sd.STRUCTURAL_ACK["weekend"]["measured_at"]
    assert sd.structural_breach_is_acknowledged(
        weekend_reading, "weekday", today) == {}, (
        "the weekend reading is absorbed by the weekday acknowledgement, "
        "which is the conflation the keying exists to remove")
    assert sd.structural_breach_is_acknowledged(
        weekend_reading, "weekend", today), (
        "the weekend reading is not covered by its OWN entry")


def test_it_EXPIRES_and_the_REVIEW_DATE_is_actually_COMPARED():
    """A deferral with a date nothing reads is not a deferral."""
    for d in DAY_TYPES:
        e = sd.STRUCTURAL_ACK[d]
        review = dt.date.fromisoformat(e["review"])
        assert sd.structural_breach_is_acknowledged(
            e["binding"], d, review), (
            f"{d}: it expires ON the review date; the date itself is covered")
        assert sd.structural_breach_is_acknowledged(
            e["binding"], d, review + dt.timedelta(days=1)) == {}, (
            f"{d}: the acknowledgement outlived its review date")


def test_a_MISSING_DAY_TYPE_absorbs_NOTHING():
    """The predicate's new refusal, and it must not be skippable."""
    today = dt.date(2026, 11, 6)
    assert sd.structural_breach_is_acknowledged(-500.0, None, today) == {}
    assert sd.structural_breach_is_acknowledged(-500.0, "", today) == {}
    assert sd.structural_breach_is_acknowledged(
        -500.0, "holiday", today) == {}


def test_an_UNPARSEABLE_or_MISSING_review_date_absorbs_NOTHING(monkeypatch):
    """An acknowledgement that cannot be dated is not one.

    DRIVEN THROUGH THE KEYED SHAPE. The previous version deep-copied the flat
    dict and set a TOP-LEVEL "review", which on a keyed dict changed nothing
    the predicate reads -- it then passed because a missing day type returns
    {} anyway. A test that passes for the wrong reason is worse than one that
    fails.
    """
    today = dt.date(2026, 11, 6)
    good = sd.STRUCTURAL_ACK["weekday"]
    assert sd.structural_breach_is_acknowledged(
        good["binding"], "weekday", today), (
        "the predicate cannot cover a healthy entry, so nothing below is "
        "verified")
    for bad in (None, "", "soon", "2026-13-45", "21/11/2026"):
        monkeypatch.setitem(sd.STRUCTURAL_ACK, "weekday",
                            dict(good, review=bad))
        assert sd.structural_breach_is_acknowledged(
            good["binding"], "weekday", today) == {}, (
            f"review={bad!r} still absorbed the breach")


def test_the_REGISTERED_MINIMUM_is_UNEDITED_and_the_EXPOSURE_PRINTS_AT_ZERO():
    """The acknowledgement answers "has this been seen and recorded", not "is
    it acceptable". It must not have moved the bar instead."""
    assert sd.MIN_ACCEPTABLE_MARGIN_MIN == 60
    assert sd.EFFECTIVE_MIN_MARGIN == {"weekday": 60, "weekend": 60}
    assert sd.COVERAGE_EXPOSURE["weekday"]["p99"] == 0
    # a term that disappears when satisfied cannot be seen to have been
    # satisfied, so it must still be in the rendered output at zero
    out = sd.format_reference_deadline(
        sd.combined_deadline(WEEKDAY, _ref(16 * 60 + 45)))
    assert "p99=0m" in out, (
        "the exposure term vanished from the rendered deadline; at zero it "
        "must still print, or nobody can see it was satisfied")


def test_the_AUDIT_consults_the_predicate_rather_than_printing_unconditionally():
    """RE-POINTED 2026-11-07, and the CLAIM is unchanged.

    The audit must CONSULT an acknowledgement rather than print it, or a
    reading that has stopped being covered still reports "does NOT alarm".
    That claim is the same; the predicate it names is not.

    `structural_breach_is_acknowledged` was the predicate until the
    acknowledgement was re-specified against the EXPOSURE -- the structural
    deficit is negative by construction against a three-year-minimum floor,
    so it cannot be acknowledged at all. The audit now calls
    `exposure_is_acknowledged`, and the structural figure is still PRINTED
    beside it because a term that vanishes when absorbed cannot be seen to
    have been absorbed.

    SO THIS TEST ASSERTS A PREDICATE IS CONSULTED, NOT WHICH ONE -- but it
    names the live one, because "some function is called" is not a check.
    """
    import ast
    import inspect
    import textwrap

    import scripts.ci_audit as _ci
    src = inspect.getsource(_ci.main)

    # ── CALLS, FROM THE AST. NOT A TEXT MATCH. ──────────────────────────
    #
    # The claim is "the audit CALLS a predicate", and a text match cannot
    # tell a call from a mention in a comment or a printed string -- which
    # is the error this file's own week kept finding elsewhere. Worse, the
    # negative half ("the retired predicate is NOT wired") is a negative
    # raw-source assertion, whose failure mode is the vacuous pass the
    # `code_of` ratchet exists to refuse: rename `main` and it reports
    # clean. Collecting called names instead makes both halves positive
    # statements about the call graph.
    called = set()
    for node in ast.walk(ast.parse(textwrap.dedent(src))):
        if isinstance(node, ast.Call):
            fn = node.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if name:
                called.add(name)

    # ONE EQUALITY, NOT A PAIR OF `in`/`not in`. Stated this way the
    # assertion says exactly WHICH predicate is wired, and it is a positive
    # claim about the call graph -- a `not in` beside a source read is the
    # shape the raw-match ratchet counts, and it cannot tell `not in called`
    # from `not in src`. Two predicates on one condition is how ONE unkeyed
    # figure came to cover both day types, so the set must be exact.
    PREDICATES = {"exposure_is_acknowledged",
                  "structural_breach_is_acknowledged"}
    wired = called & PREDICATES
    assert wired == {"exposure_is_acknowledged"}, (
        f"`main` wires {sorted(wired) or 'NO'} acknowledgement predicate(s). "
        f"It must call exactly `exposure_is_acknowledged`: with none it "
        f"prints the acknowledgement without checking whether it still "
        f"holds, and a deteriorated exposure reports 'does NOT alarm'; with "
        f"both, the retired margin predicate -- whose quantity cannot be "
        f"acknowledged at all -- is consulted beside its successor. Calls "
        f"seen: {sorted(called)[:12]}")

    assert "NO LONGER" in src, (
        "there is no branch for an acknowledgement that stopped covering")
    # and the structural figure must still be printed, absorbed or not
    assert "structural margin" in src and "STRUCTURAL MARGIN" in src, (
        "the structural margin is no longer printed on both branches. It is "
        "the safety term; absorbing it is not the same as hiding it")


# ═════ THE PICKS BOUND: NOT RE-DERIVED, AND THE RULE IS ENFORCED ══════════
#
#     2026-10-21. Rules 1 and 2: regimes are not pooled, and a constant
#     carries its n and its regime with a small n stated as small.


def test_the_PICKS_BOUND_now_describes_the_PARALLEL_regime():
    """RESTATED 2026-11-06, when the substitution was authorised and made.

    It read: the constant has NOT been re-derived and still describes the
    SERIAL regime (n=0 post-change runs on 2026-10-21). The series filled to
    n=12 and the bound was substituted FORWARD. What this test demanded of
    any mover -- "state the new n and the REGIME, and confirm it is not
    pooled" -- is what it now checks.
    """
    # 2026-11-29: the parallel figures are the SUPERSEDED record; the live
    # constants are the no-review regime's (Stage 36 Part B).
    assert _ci.PICKS_BOUND_PARALLEL_SUPERSEDED["max"] == pytest.approx(40.35)
    assert _ci.PICKS_BOUND_PARALLEL_SUPERSEDED["mean_plus_3sd"] == pytest.approx(64.59)
    assert (_ci.FULL_CARD_PICKS_MAX, _ci.FULL_CARD_PICKS_3SD) == (40.30, 48.25)

    # THE REGIME IS NAMED, THE n IS STATED, AND IT IS NOT POOLED
    src = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    i = src.index("# ── SUBSTITUTED AGAIN 2026-11-29")
    head = " ".join(src[max(0, i - 2200):i].replace("#", " ").split())
    for frag in ("parallel", "ALL-CARD", "n=12", "2026-11-06", "40.35",
                 "64.59", "NOT pooled", "cccb0e6"):
        assert frag in head, (
            f"the substitution does not state {frag!r} beside the constant")

    # and the SERIAL figures survive, in the decision record, not here
    rec = _ci.PICKS_BOUND_AT_S519_DECISION
    assert rec["max"] == 88.1 and rec["n"] == 4, (
        "the serial figures are gone; the s5.19 argument was made on them")
    assert "SERIAL" in rec["regime"]
    assert rec["superseded_by"]["max"] == pytest.approx(_ci.PICKS_BOUND_PARALLEL_SUPERSEDED["max"])


def test_a_RE_DERIVATION_on_a_SMALL_n_is_refused_by_a_STATED_MINIMUM():
    """Replacing an n=4 constant with an n=5 one is not progress, and this
    project measured why: the weekday lateness series moved mean+3sd
    417.5 -> 428.9 on a SINGLE new point, and the margin went +40 -> +37.
    """
    assert _ci.MIN_N_TO_REDERIVE_PICKS_BOUND >= 10, (
        f"the minimum n fell to {_ci.MIN_N_TO_REDERIVE_PICKS_BOUND}; a 3sd "
        f"bound on single digits is not a bound")
    src = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    assert "417.5 -> 428.9" in src, (
        "the measured instability that justifies the minimum is no longer "
        "recorded beside it")


def test_the_FEASIBLE_ROUTE_is_recorded_and_says_NOT_TO_POOL():
    """Full-card weekdays arrive at 0.4/week (6 of 73 days, measured
    2026-10-21), so n=10 full-card runs is ~25 weeks. The route that works is
    all-card time-to-picks, which arrives at ~5/week."""
    plan = _ci.REDERIVE_PICKS_BOUND_PLAN
    assert "ALL-CARD" in plan, "the plan does not name the feasible population"
    assert "do NOT" in plan and "pool" in plan, (
        "the plan does not forbid pooling the serial and parallel regimes")
    assert "max and mean+3sd" in plan, (
        "the plan does not require BOTH figures to be reported")
    assert "MIN_N_TO_REDERIVE_PICKS_BOUND" in plan, (
        "the plan does not reference the minimum it has to clear")
    src = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    assert "0.4" in src and "25 weeks" in src, (
        "the measured full-card rate that makes the full-card route "
        "infeasible is no longer recorded")
