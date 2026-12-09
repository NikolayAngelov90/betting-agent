"""A missing FALLBACK scheduled run is a warning when the card was delivered.

Stage 48, 2026-12-04, the operator's decision. CI Audit run 47300178703 went
red because GitHub never created the 2026-12-02 fallback run, on a day the
10:30 dispatched run had delivered the card. The fallback exists only for
days the dispatch fails, so a missing fallback is:
* a WARNING, recorded, when that day's dispatched run delivered the card;
* RED when the day has no delivered card, including when that cannot be told.

Pure: the run list is passed in; no `gh` call is made.
"""
import datetime as dt
import pathlib

import scripts.ci_audit as ci

D = dt.date(2026, 12, 2)
CHECKED = {"state": "CHECKED", "missing": [D], "pending": None,
           "window_days": 14}


def _run(day, conclusion, hour=8):
    return {"createdAt": f"{day.isoformat()}T{hour:02d}:30:43Z",
            "conclusion": conclusion, "databaseId": 1}


def test_the_2026_12_02_shape_is_a_WARNING_and_not_an_alarm():
    delivered = ci.dispatched_delivery([D], runs=[_run(D, "success")])
    assert delivered == {D: True}
    assert ci.classify_missing_fallback([D], delivered) == {"warn": [D],
                                                            "red": []}
    text = ci.format_missing_runs(CHECKED, delivered)
    assert "::warning::" in text and ci.FALLBACK_SKIP_MARK in text
    assert "::error::" not in text


def test_KNOWN_WRONG_the_DISPATCHED_run_ALSO_FAILED_is_RED():
    delivered = ci.dispatched_delivery([D], runs=[_run(D, "failure")])
    assert delivered == {D: False}
    assert ci.classify_missing_fallback([D], delivered)["red"] == [D]
    text = ci.format_missing_runs(CHECKED, delivered)
    assert "::error::1 scheduled run(s) NEVER EXISTED" in text
    assert ci.FALLBACK_SKIP_MARK not in text


def test_NO_dispatched_run_that_day_is_RED():
    other = dt.date(2026, 12, 1)
    delivered = ci.dispatched_delivery([D], runs=[_run(other, "success")])
    assert delivered == {D: None}
    assert ci.classify_missing_fallback([D], delivered)["red"] == [D]


def test_an_UNREADABLE_run_list_is_RED_never_a_pass():
    assert ci.classify_missing_fallback([D], {})["red"] == [D]
    assert "::error::" in ci.format_missing_runs(CHECKED, None)


def test_a_retry_that_SUCCEEDED_after_a_failure_counts_as_delivered():
    runs = [_run(D, "failure", 8), _run(D, "success", 9)]
    assert ci.dispatched_delivery([D], runs=runs) == {D: True}


def test_a_window_with_BOTH_kinds_splits_them():
    d2 = dt.date(2026, 11, 30)
    delivered = {D: True, d2: False}
    m = dict(CHECKED, missing=[d2, D])
    split = ci.classify_missing_fallback(m["missing"], delivered)
    assert split == {"warn": [D], "red": [d2]}
    text = ci.format_missing_runs(m, delivered)
    assert "::warning::" in text and f"NEVER EXISTED in the last 14d: {d2}" \
        in text


def test_the_AUDIT_alarms_only_on_the_RED_days():
    src = pathlib.Path("scripts/ci_audit.py").read_text(encoding="utf-8")
    block = src[src.index("_missing = missing_scheduled_runs()"):]
    block = block[:block.index("_unparseable = unparseable_workflow_runs()")]
    assert "dispatched_delivery(" in block
    assert "classify_missing_fallback(" in block
    assert "if _red:" in block and "alarmed.append(" in block
