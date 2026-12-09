"""The OddsPapi measurement probe. Stage 39 C. NOT capture-critical.

Measurement only: it never feeds the card. These tests drive its budget,
pacing, parsing, matching and placement without the network or the
database -- imports stay off the capture path on purpose.
"""
import datetime as dt
from types import SimpleNamespace

import pytest
import yaml

import scripts.oddspapi_probe as op


def test_the_DAILY_need_is_fixtures_plus_one_call_per_five_and_CAPPED():
    assert [op.calls_needed(n) for n in (0, 1, 5, 6, 25, 40)] == [
        0, 2, 2, 3, 6, 6]


@pytest.mark.parametrize("count, day, ok", [
    (0, dt.date(2026, 12, 1), True),     # 250 >= 6 + 30*6 + 20 = 206
    (60, dt.date(2026, 12, 1), False),   # 190 < 206
    (7, dt.date(2026, 12, 3), True),     # 243 >= 6 + 28*6 + 20 = 194
    (230, dt.date(2026, 12, 31), False),  # 20 < 6 + 0 + 20
    (224, dt.date(2026, 12, 31), True),   # 26 >= 26
])
def test_the_MONTHLY_guard_keeps_the_margin(count, day, ok):
    got, why = op.monthly_guard(250, count, day, 6)
    assert got is ok, why


def test_uncovered_leagues_are_asked_for_FIRST_and_the_list_is_TRUNCATED():
    tids = {"romania/liga-1": 1, "england/league-two": 2,
            "england/premier-league": 3, "bulgaria/efbet-league": 4}
    order = op.prioritise(tids, excluded=["england/league-two"],
                          priced=["england/premier-league"],
                          max_tournaments=3)
    assert order == [4, 1, 2]
    assert op.groups(list(range(12))) == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9],
                                          [10, 11]]


class _Session:
    def __init__(self, body=None):
        self.calls = []
        self.body = body if body is not None else []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params), dict(headers)))
        return SimpleNamespace(status_code=200, text="",
                               json=lambda: self.body)


def test_the_CLIENT_caps_billable_calls_BEFORE_sending_and_spaces_them():
    now = [0.0]
    waits = []
    s = _Session()
    c = op.Client("k", session=s, sleep=lambda w: waits.append(w),
                  clock=lambda: now[0])
    for _ in range(op.DAILY_CAP):
        c.odds([1])
    with pytest.raises(op.BudgetRefused):
        c.odds([1])
    assert len(s.calls) == op.DAILY_CAP, "the refused call was sent"
    assert len(waits) == op.DAILY_CAP - 1 and min(waits) >= 0.99
    url, params, headers = s.calls[0]
    assert params["bookmaker"] == "pinnacle+30"
    assert headers["User-Agent"].startswith("betting-agent")


def test_ACCOUNT_is_free_and_DROPS_the_key_it_returns():
    body = {"api_key": "secret", "current_subscription_id": "s1",
            "subscriptions": [{"subscription_id": "s1", "is_active": True,
                               "request_limit": 250, "request_count": 7}]}
    s = _Session(body)
    c = op.Client("k", session=s, sleep=lambda w: None)
    assert c.account() == (250, 7)
    assert c.billable == 0, "/v4/account is free and must not count"
    # a MISSING count is unreadable, not zero spent
    del body["subscriptions"][0]["request_count"]
    with pytest.raises(op.ProbeError):
        c.account()


def test_PARSE_reads_1x2_btts_and_our_total_lines_only():
    def o(price, path=""):
        return {"players": {"0": {"price": price, "active": True,
                                  "bookmakerOutcomeId": path,
                                  "changedAt": "2026-12-03T08:00:00Z"}}}
    fx = {"bookmakerOdds": {"pinnacle+30": {"bookmakerIsActive": True,
          "markets": {
              "101": {"outcomes": {"101": o(2.1), "102": o(3.4),
                                   "103": o(3.6)}},
              "104": {"outcomes": {"104": o(1.8), "105": o(2.0)}},
              "1010": {"bookmakerMarketId": "x/totals",
                       "outcomes": {"1010": o(1.9, "2.5/over"),
                                    "1011": o(1.95, "2.5/under")}},
              "1099": {"bookmakerMarketId": "x/totals",
                       "outcomes": {"1": o(1.5, "0.75/over")}},
          }}}}
    got = {(p["market"], p["line"], p["outcome"]) for p in
           op.parse_prices(fx)}
    assert got == {("1x2", "", "home"), ("1x2", "", "draw"),
                   ("1x2", "", "away"), ("btts", "", "yes"),
                   ("btts", "", "no"), ("totals", "2.5", "over"),
                   ("totals", "2.5", "under")}


def test_MATCHING_by_flashscore_id_then_by_names_and_kickoff():
    ours = [{"id": 7, "flashscore_id": "abc", "home": "Liverpool FC",
             "away": "Man United", "match_date": dt.datetime(2026, 12, 3, 20)},
            {"id": 8, "flashscore_id": None, "home": "Rapid Wien",
             "away": "Sturm Graz", "match_date": dt.datetime(2026, 12, 3, 18)}]
    assert op.match_fixture({"externalProviders": {"flashscoreId": "abc"}},
                            ours) == (7, "flashscore_id")
    assert op.match_fixture({"startTime": "2026-12-03T18:30:00Z",
                             "participant1Name": "SK Rapid Wien",
                             "participant2Name": "Sturm Graz"},
                            ours) == (8, "names")
    assert op.match_fixture({"startTime": "2026-12-03T18:30:00Z",
                             "participant1Name": "Somebody",
                             "participant2Name": "Else"},
                            ours) == (None, "unmatched")


def test_the_WORKFLOW_runs_the_PULL_BEFORE_the_card_and_it_can_never_redden():
    """s5.25 (Stage 51 step 3): the pull moved BEFORE the picks step, because
    its rows anchor the leagues The Odds API does not price. Exactly ONE
    OddsPapi step (the post-card probe folded into it), so nothing is
    fetched twice; and a failure still never reddens or halts the run."""
    wf = yaml.safe_load(open(".github/workflows/daily-picks.yml",
                             encoding="utf-8"))
    steps = wf["jobs"]["daily-picks"]["steps"]
    names = [s.get("name", "") for s in steps]
    i_picks = next(i for i, s in enumerate(steps) if s.get("id") == "picks")
    op_steps = [i for i, n in enumerate(names) if "OddsPapi" in n]
    assert len(op_steps) == 1, f"OddsPapi is pulled {len(op_steps)} times"
    i_pull = op_steps[0]
    assert i_pull < i_picks, "the pull runs after the card it must anchor"
    pull = steps[i_pull]
    assert pull.get("continue-on-error") is True
    assert 0 < int(pull.get("timeout-minutes", 0)) <= 10
    assert str(pull.get("if")) == "always()", (
        "the pull must run whatever the update did, or the anchor leagues "
        "lose their price on any update hiccup")
    assert pull["env"]["ODDS_PAPI_KEY"] == "${{ secrets.ODDS_PAPI_KEY }}"
    assert "TELEGRAM" not in str(pull), "the pull can reach Telegram"
    colour = next(s for s in steps if "picks (incl. review)" in
                  str(s.get("run", "")))
    assert "oddspapi" not in str(colour.get("env", {})).lower()


# ── the report: aggregates only ──────────────────────────────────────────────

def test_SHIN_takes_PRICES_and_converts_them_once():
    ps = op.shin_probs([2.0, 3.5, 4.0])
    assert ps and abs(sum(ps) - 1) < 1e-9
    assert ps[0] > ps[1] > ps[2], "favourite first: prices were not inverted"
    assert op.shin_probs([1.0, 2.0]) is None, "a price of 1.0 is unreadable"


def test_AGREEMENT_is_zero_on_identical_prices_and_positive_otherwise():
    same = op.agreement([([2.0, 3.5, 4.0], [2.0, 3.5, 4.0])])
    assert same["n"] == 3 and same["max"] < 1e-9
    diff = op.agreement([([2.0, 3.5, 4.0], [2.2, 3.4, 3.6])])
    assert diff["n"] == 3 and diff["median"] > 0.005
    assert op.agreement([])["median"] is None, "no pairs is not zero"


def test_COVERAGE_is_split_THREE_ways():
    ours = [{"id": 1, "league": "a/x"}, {"id": 2, "league": "b/y"},
            {"id": 3, "league": "c/z"}, {"id": 4, "league": "a/x"}]
    got = op.coverage_split(ours, {1, 3}, excluded=["b/y"], priced=["a/x"])
    assert got == {"odds_api_priced": {"fixtures": 2, "matched": 1},
                   "excluded": {"fixtures": 1, "matched": 0},
                   "no_source": {"fixtures": 1, "matched": 1}}


def test_POTENTIAL_needs_BOTH_the_probability_and_the_price():
    fav_short = {"match_id": 1, "prices": [1.40, 4.8, 8.0]}   # p high, price low
    fav_long = {"match_id": 2, "prices": [1.75, 3.9, 5.2]}    # p >= .54, >= 1.70
    level = {"match_id": 3, "prices": [2.6, 3.2, 2.8]}        # p < .54
    got = op.potential([fav_short, fav_long, level])
    assert got == {"fixtures": 1, "outcomes": 1, "label": "anchor-only"}


# ── STAGE 50 A1: TOTALS BY MARKET ID, NEVER BY PATH. The real shapes. ──────
#
# Recorded 2026-12-09 from one `/odds-by-tournaments` call (shapes only, no
# prices kept): Pinnacle's goals totals and its BOOKINGS totals share the path
# shape `line/<id>/<id>/<id>/<id>/<id>/0/totals` and the outcome labels
# `2.5/over` / `2.5/under`; first-half totals end `.../1/totals`. Only
# OddsPapi's marketId tells them apart (1010 goals 2.5, 10922 bookings 2.5,
# 10926 bookings 3.5, 10258 first-half 1.5, 10170 goals 2.25 Asian).
# Every PRICE below is synthetic: OddsPapi prices are never committed.

REAL_PATH_FT = "line/29/1980/1626291706/56152425451/0/totals"
REAL_PATH_H1 = "line/29/1980/1626291706/56152425451/1/totals"


def _fx(markets):
    return {"bookmakerOdds": {"pinnacle+30": {
        "bookmakerIsActive": True, "markets": markets}}}


def _o(price, label):
    return {"players": {"0": {"price": price, "active": True,
                              "bookmakerOutcomeId": label,
                              "changedAt": "2026-12-09T08:00:00Z"}}}


def _totals(fx):
    return {(p["line"], p["outcome"], p["price"])
            for p in op.parse_prices(fx) if p["market"] == "totals"}


def test_KNOWN_WRONG_BOOKINGS_2_5_with_the_GOALS_path_shape_is_NOT_a_goals_total():
    fx = _fx({"10922": {"bookmakerMarketId": REAL_PATH_FT,
                        "outcomes": {"10922": _o(1.55, "2.5/over"),
                                     "10923": _o(2.45, "2.5/under")}}})
    assert _totals(fx) == set()


def test_KNOWN_WRONG_BOOKINGS_3_5_FIRST_HALF_and_ASIAN_lines_are_refused():
    fx = _fx({
        "10926": {"bookmakerMarketId": REAL_PATH_FT,
                  "outcomes": {"10926": _o(1.61, "3.5/over"),
                               "10927": _o(2.31, "3.5/under")}},
        "10258": {"bookmakerMarketId": REAL_PATH_H1,
                  "outcomes": {"10258": _o(2.6, "1.5/over"),
                               "10259": _o(1.5, "1.5/under")}},
        "10170": {"bookmakerMarketId": REAL_PATH_FT,
                  "outcomes": {"10170": _o(1.8, "2.25/over"),
                               "10171": _o(2.0, "2.25/under")}}})
    assert _totals(fx) == set()


def test_GOALS_2_5_is_labelled_beside_a_BOOKINGS_2_5_in_the_same_fixture():
    fx = _fx({
        "10922": {"bookmakerMarketId": REAL_PATH_FT,
                  "outcomes": {"10922": _o(1.55, "2.5/over"),
                               "10923": _o(2.45, "2.5/under")}},
        "1010": {"bookmakerMarketId": REAL_PATH_FT,
                 "outcomes": {"1010": _o(1.97, "2.5/over"),
                              "1011": _o(1.93, "2.5/under")}}})
    assert _totals(fx) == {("2.5", "over", 1.97), ("2.5", "under", 1.93)}


def test_a_LABEL_whose_line_DISAGREES_with_the_market_id_is_refused():
    fx = _fx({"1010": {"bookmakerMarketId": REAL_PATH_FT,
                       "outcomes": {"1010": _o(1.97, "3.5/over"),
                                    "1011": _o(1.93, "3.5/under")}}})
    assert _totals(fx) == set()


def test_the_FOUR_goal_lines_map_to_their_registered_ids():
    assert {k: v[0] for k, v in op.GOAL_TOTALS.items()} == {
        "108": "1.5", "1010": "2.5", "1012": "3.5", "1014": "4.5"}
    assert set(v[0] for v in op.GOAL_TOTALS.values()) == set(op.TOTAL_LINES)
