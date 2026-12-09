"""Price-source composition: the flag and the split. Stage 50 D. Pure."""
import datetime as dt

from scripts import source_composition as sc

D = dt.date


def test_a_provider_that_STOPS_mid_cohort_is_flagged():
    daily = {D(2026, 11, 27): {"apifootball", "theodds"},
             D(2026, 11, 28): {"apifootball", "theodds"},
             D(2026, 11, 29): {"theodds"}}
    assert sc.provider_events(daily) == [
        {"provider": "apifootball", "event": "stopped", "day": "2026-11-29"}]


def test_a_provider_that_STARTS_mid_cohort_is_flagged():
    daily = {D(2026, 12, 10): {"theodds"},
             D(2026, 12, 11): {"theodds", "oddspapi"}}
    assert sc.provider_events(daily) == [
        {"provider": "oddspapi", "event": "started", "day": "2026-12-11"}]


def test_KNOWN_WRONG_a_STABLE_cohort_raises_no_flag():
    daily = {D(2026, 12, 1): {"theodds"}, D(2026, 12, 2): {"theodds"},
             D(2026, 12, 3): {"theodds"}}
    assert sc.provider_events(daily) == []


def test_providers_are_read_from_bookmaker_names():
    assert sc.provider_of("TheOddsAPI-pinnacle") == "theodds"
    assert sc.provider_of("OddsPapi-pinnacle") == "oddspapi"
    assert sc.composition_key("theodds", ["TheOddsAPI-pinnacle",
                                          "TheOddsAPI-betfair"]) == \
        "anchor=theodds;taken=theodds"


def test_the_SPLIT_keeps_compositions_apart_and_says_when_mixed():
    rows = [{"composition": "anchor=apifootball;taken=apifootball",
             "won": 1, "odds": 1.8},
            {"composition": "anchor=theodds;taken=theodds", "won": 0,
             "odds": 1.75},
            {"composition": "anchor=theodds;taken=theodds", "won": 1,
             "odds": 1.9},
            {"composition": "anchor=theodds;taken=theodds", "won": None,
             "odds": 1.7}]
    split = sc.split_by_composition(rows)
    assert split["anchor=apifootball;taken=apifootball"]["settled"] == 1
    t = split["anchor=theodds;taken=theodds"]
    assert (t["picks"], t["settled"], t["hit_rate"]) == (3, 2, 0.5)
    assert abs(t["return"] - ((0 * 1.75 - 1) + (1 * 1.9 - 1)) / 2) < 1e-12
    assert sc.mixed(split) is True
    one = sc.split_by_composition(rows[1:])
    assert sc.mixed(one) is False
