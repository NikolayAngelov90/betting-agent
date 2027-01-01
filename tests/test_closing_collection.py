"""Closing prices are collected, and a stop is raised. 2027-01-01 (Stage 56).

`scripts/oddspapi_closing.py --collect` was called by no workflow from
2026-12-09, and nothing said so. Also the outage alarm in the daily audit and
the status check's output. Synthetic prices only.
"""
import datetime as dt
import pathlib

import pytest

from scripts import apifootball_status as st
from scripts import ci_audit
from scripts import oddspapi_closing as oc
from tests.conftest import anchored

NOW = dt.datetime(2027, 1, 10, 13, 0)


def _ago(days):
    return NOW - dt.timedelta(days=days)


def test_a_STOPPED_collection_is_REPORTED_and_a_QUIET_spell_is_not():
    # one settled pick kicked off after the last collected price, 4 days ago
    assert "1 settled pick(s)" in oc.collection_gap(_ago(6), [_ago(4), _ago(1)], NOW)
    assert "ever" in oc.collection_gap(None, [_ago(4)], NOW)
    # collected yesterday; or nothing settled since; or only recent picks
    assert oc.collection_gap(_ago(1), [_ago(4)], NOW) is None
    assert oc.collection_gap(_ago(9), [_ago(12)], NOW) is None
    assert oc.collection_gap(_ago(9), [_ago(2)], NOW) is None
    assert oc.collection_gap(None, [], NOW) is None


def test_the_SUMMARY_is_an_aggregate_with_its_interval():
    s = oc.summarise([0.02, -0.01, 0.05, 0.02])
    assert s["n"] == 4 and s["mean_clv"] == pytest.approx(0.02)
    assert s["ci95"][0] < 0.02 < s["ci95"][1] and s["share_beating_close"] == 0.75
    assert oc.summarise([0.1])["ci95"] is None


def test_the_WORKFLOW_runs_the_collector_AFTER_the_card_and_shares_the_provider():
    wf = anchored(pathlib.Path(".github/workflows/closing-prices.yml")
                  .read_text("utf-8"), "workflow_run:", "closing-prices.yml")
    assert "- Daily Betting Picks" in wf and "--collect" in wf
    other = pathlib.Path(".github/workflows/candidate-goals.yml").read_text("utf-8")
    assert "group: oddspapi-after-card" in wf and "group: oddspapi-after-card" in other
    picks = anchored(pathlib.Path(".github/workflows/daily-picks.yml")
                     .read_text("utf-8"), "name: Daily Betting Picks", "daily-picks.yml")
    assert "oddspapi_closing" not in picks, "never on the card's path"


@pytest.mark.live
def test_LIVE_closing_prices_are_still_being_collected():
    from sqlalchemy import create_engine

    from tests.live_credentials import require_env
    url = require_env("RLS_CHECK_DATABASE_URL", "the closing-price collection")
    try:
        gap = oc.live_gap(create_engine(url), dt.datetime.now(dt.timezone.utc)
                          .replace(tzinfo=None))
    except Exception as e:                              # noqa: BLE001
        pytest.fail(f"UNEVALUATED, not clear: {type(e).__name__}", pytrace=False)
    assert gap is None, (f"{gap}. CLEARING ACTION: read the last "
                         f"closing-prices.yml run, fix it, dispatch it.")


# ── the outage alarm ────────────────────────────────────────────────────────

LINE = "API-Football UNAVAILABLE for this run: [{}] account or key refused"


def test_the_AUDIT_reads_the_outage_and_its_category():
    assert ci_audit.extract(LINE.format("account_suspended"))[
        "af_unavailable"] == "account_suspended"
    assert "af_unavailable" not in ci_audit.extract(
        "API-Football update complete (60 requests used)")
    # unrecorded, it reddens the audit
    assert ci_audit.classify_finding("apifootball.unavailable", None)[0] \
        in ci_audit.FINDING_STATES_THAT_REDDEN


# ── the status check ────────────────────────────────────────────────────────

def test_the_STATUS_says_four_facts_and_never_the_account():
    out = st.summarise({"errors": [], "response": {
        "account": {"firstname": "A", "email": "a@b.c"},
        "subscription": {"plan": "Free", "active": True, "end": "x"},
        "requests": {"current": 3, "limit_day": 100}}})
    assert out == {"state": "ACTIVE", "plan": "Free", "requests_used": 3,
                   "daily_limit": 100}
    assert st.summarise({"errors": {"access": "Your account is suspended"},
                         "response": []}) == {
        "state": "UNAVAILABLE", "category": "account_suspended"}
    assert st.summarise(None)["state"] == "UNAVAILABLE"


def test_the_KEY_CHECK_answers_same_or_different_only():
    chk = st.key_check("n1", "key-one")
    assert "key-one" not in chk
    assert (st.same_key(chk, "key-one"), st.same_key(chk, "key-two"),
            st.same_key("", "key-one")) == ("same", "different", "not compared")
