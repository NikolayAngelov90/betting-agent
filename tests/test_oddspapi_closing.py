"""Closing prices for settled picks (Stage 50 A2): the pure parts.

The collector reads `/v4/historical-odds` and writes a private table; these
check the mapping, the closing-entry rule and CLV. Every price here is
synthetic.
"""
import datetime as dt

from scripts import oddspapi_closing as oc

KO = dt.datetime(2026, 12, 5, 17, 30)


def _e(minutes_before, price, active=True):
    at = (KO - dt.timedelta(minutes=minutes_before)).replace(
        tzinfo=dt.timezone.utc)
    return {"createdAt": at.isoformat(), "price": price, "active": active}


def test_our_picks_map_to_OddsPapi_markets():
    assert oc.op_market_for("1X2", "Home Win") == ("101", "101")
    assert oc.op_market_for("1X2", "Draw") == ("101", "102")
    assert oc.op_market_for("1X2", "Away Win") == ("101", "103")
    assert oc.op_market_for("Over 2.5", "Over 2.5 Goals") == ("1010", "1010")
    assert oc.op_market_for("Under 3.5", "Under 3.5 Goals") == ("1012", "1013")
    assert oc.op_market_for("Over 1.5", "Over 1.5") == ("108", "108")


def test_KNOWN_WRONG_unmapped_markets_are_None_never_a_guess():
    assert oc.op_market_for("BTTS", "Yes") is None
    assert oc.op_market_for("Home Over 1.5", "Home Over 1.5 Goals") is None
    assert oc.op_market_for("Over 2.25", "Over 2.25 Goals") is None


def test_the_CLOSING_entry_is_the_last_ACTIVE_one_at_or_before_kickoff():
    entries = [_e(600, 1.90), _e(30, 1.85), _e(5, 1.80, active=False),
               _e(-10, 1.60)]                       # after kickoff: ignored
    c = oc.closing_entry(entries, KO)
    assert c["price"] == 1.85
    assert c["at"] == KO - dt.timedelta(minutes=30)


def test_no_pre_kickoff_entry_is_None():
    assert oc.closing_entry([_e(-5, 1.9)], KO) is None
    assert oc.closing_entry([], KO) is None


def test_CLV_is_taken_over_closing_minus_one():
    assert abs(oc.clv(1.80, 1.70) - (1.80 / 1.70 - 1)) < 1e-12
    assert oc.clv(1.70, 1.80) < 0
    assert oc.clv(None, 1.7) is None and oc.clv(1.7, 1.0) is None
