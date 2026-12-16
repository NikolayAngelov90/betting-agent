"""s5.24 is NOT pooled with s5.23 — the operator's decision of 2026-12-02.

s5.24 kept the rule and changed which fixtures can be priced, so the two
cohorts are different populations under one rule. Every running total of the
registered measurement reports them SIDE BY SIDE, each with its own n, hit
rate, average odds, return, predicted hit rate, shadow pairing and
registered sample. Held two ways: driven (each cohort is measured by its own
call and no figure sums them), and static (every query the measurement makes
binds exactly ONE model_version), with a planted pooled query as the control.
"""
import ast
import datetime as dt
import inspect
import re

import pytest

from scripts import confident_backtest as cb


def _fake_measure(calls):
    def measure(cohort, today, start):
        calls.append((cohort, start))
        n = {"stage5_baseline_20260807.5bca73": 101,
             "stage5_baseline_20260807.7a2a20": 3,
             "stage5_baseline_20260807.c2768a": 7,
             "stage5_baseline_20260807.975cd4": 2,
             "stage5_baseline_20260807.8ce3bf": 4}[cohort]
        return {"cohort": cohort, "live": {"n": n},
                "picks_per_priced_fixture": {"rate": 0.3 if n > 50 else 0.045},
                "separation": cb.separation_progress(n, start, today)}
    return measure


def test_DRIVEN_each_cohort_is_measured_ON_ITS_OWN_and_reported_SIDE_BY_SIDE():
    calls = []
    r = cb.prospective_by_cohort(composition=lambda v: {}, candidate=lambda: {}, news=lambda: {},
                                 today=dt.date(2026, 12, 17),
                                 measure=_fake_measure(calls),
                                 disagreements=lambda since: {
                                     "disagreements": 0})
    assert [c for c, _s in calls] == [
        "stage5_baseline_20260807.5bca73", "stage5_baseline_20260807.7a2a20",
        "stage5_baseline_20260807.c2768a", "stage5_baseline_20260807.975cd4",
        "stage5_baseline_20260807.8ce3bf"]
    assert len(set(c for c, _s in calls)) == len(calls), "a cohort measured twice"
    assert [c is None for c, _s in calls] == [False] * 5, (
        "a measurement with no cohort pools all")
    assert list(r["cohorts"]) == ["s5.23", "s5.24", "s5.25", "s5.26", "s5.27"]
    assert (r["cohorts"]["s5.23"]["live"]["n"],
            r["cohorts"]["s5.24"]["live"]["n"]) == (101, 3)
    assert r["pooled"] is False
    # no figure anywhere in the report is a sum of two or three cohorts
    nums = re.findall(r"\b\d+\b", repr(r))
    assert "101" in nums, "anchor: the matcher sees the n's"
    assert "3" in nums
    assert not {"103", "104", "105", "106", "107", "108", "110", "111", "112",
                "113", "114", "115", "117"} & set(nums), (
        "a pooled n appears")
    # each cohort's registered sample is its OWN, from its own start
    for lbl, _v, start in cb.COHORTS_REPORTED:
        sep = r["cohorts"][lbl]["separation"]
        assert sep["targets"]["ceiling_53.7@50%"]["need"] == 865
        assert sep["days"] == (dt.date(2026, 12, 17) - start).days + 1


def test_no_CONCLUSION_before_the_first_full_week_closes():
    calls = []
    early = cb.prospective_by_cohort(composition=lambda v: {}, candidate=lambda: {}, news=lambda: {},
                                 today=dt.date(2026, 12, 21),
                                     measure=_fake_measure(calls),
                                     disagreements=lambda since: {
                                         "disagreements": 2, "since": since})
    assert early["weekly"]["conclusion"] is None
    assert "first full week" in early["weekly"]["why_no_conclusion"]
    w = early["weekly"]
    # the CURRENT cohort against the one before it, never an older one
    assert (w["s5.27_picks_per_priced_fixture"],
            w["s5.26_picks_per_priced_fixture"]) == (0.045, 0.045)
    assert not [k for k in w if k.startswith(("s5.23", "s5.24", "s5.25"))]
    assert w["s5.27_reaches_registered_sample"], "no projected date"


def _pooled_queries(src: str):
    """SQL strings that read a pick table without binding ONE cohort."""
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if re.search(r"\bFROM\s+(saved_picks|shadow_picks|pick_runs)\b",
                         s, re.I):
                if not re.search(r"\b(live_)?model_version\s*=\s*:\w+", s):
                    bad.append(" ".join(s.split())[:80])
    return bad


def test_every_query_the_MEASUREMENT_makes_binds_ONE_cohort():
    src = inspect.getsource(cb.prospective)
    assert re.search(r"FROM saved_picks", src), "anchor: the queries were read"
    # the checker FIRES on this very source once the binding is removed
    unbound = re.sub(r"\b(live_)?model_version\s*=\s*:\w+", "TRUE", src)
    assert len(_pooled_queries(unbound)) >= 1, (
        "anchor: the checker sees queries")
    assert _pooled_queries(src) == []


def test_KNOWN_WRONG_a_POOLED_query_is_CAUGHT():
    planted = ('def f():\n    q = """SELECT result FROM saved_picks WHERE '
               'model_version IN (:a, :b)"""\n')
    assert _pooled_queries(planted) != []


def test_the_REPORTED_cohorts_are_the_PINNED_ones():
    from tests.experiment_pins import (FROZEN_MODEL_VERSION,
                                       PREVIOUS_MODEL_VERSION)
    versions = [v for _l, v, _s in cb.COHORTS_REPORTED]
    assert versions[-2:] == [PREVIOUS_MODEL_VERSION, FROZEN_MODEL_VERSION]
    assert len(versions) == len(set(versions))


def test_the_WEEKLY_block_carries_the_SCORE_DISAGREEMENTS():
    """Stage 39 D: counted over the 7 days before the report."""
    seen = []
    r = cb.prospective_by_cohort(composition=lambda v: {}, candidate=lambda: {}, news=lambda: {}, today=dt.date(2026, 12, 9), measure=_fake_measure([]),
        disagreements=lambda since: seen.append(since) or {"disagreements": 1})
    assert seen == [dt.date(2026, 12, 2)]
    assert r["weekly"]["score_disagreements"] == {"disagreements": 1}
