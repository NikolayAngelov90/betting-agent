"""API-Football unavailable: the run degrades, it does not break. Stage 37.

2026-11-29: the account was suspended ("Your account is suspended, check on
https://dashboard.api-football.com."), the operator will not pay and will not
open another account, so the pipeline runs WITHOUT the source. These controls
are DRIVEN with the provider stubbed at `fetch_json` -- nothing here touches
the network -- and count every request the scraper would have sent:

  * a suspension, an HTTP 200 with an empty body, and one with an
    undecodable body each STOP the source after the request that found it;
  * the finding crosses into the run's later Python steps (one marker per
    run), and the next run asks again;
  * `update()` completes end to end on scratch SQLite: no raise, no row
    written, one request;
  * `confident_value` uses The Odds API's anchor where it exists and makes
    no leg where it does not.
"""
import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

from src.betting import confident_value as cv
from src.scrapers import apifootball_scraper as af

SUSPENDED = {"get": "fixtures", "parameters": {},
             "errors": {"access": "Your account is suspended, check on "
                                  "https://dashboard.api-football.com."},
             "results": 0, "paging": {"current": 1, "total": 1},
             "response": []}
EMPTY_ANSWER = {"get": "fixtures", "parameters": {}, "errors": [],
                "results": 0, "paging": {"current": 1, "total": 1},
                "response": []}


class _Provider:
    """Stands in for `fetch_json`. Counts what reached it."""

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    async def __call__(self, url, params=None, headers=None):
        self.calls += 1
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def _scraper(answer, monkeypatch, run="1001"):
    monkeypatch.setenv("GITHUB_RUN_ID", run)
    # The real gap between requests is seconds; a stub needs none, and this
    # file gates the card.
    monkeypatch.setattr(af, "_AF_MIN_REQUEST_GAP_S", 0.0)
    s = af.APIFootballScraper.__new__(af.APIFootballScraper)
    s.api_key, s.enabled = "k", True
    s._quota_exhausted = s._account_suspended = s._plan_restricted = False
    s._requests_today, s._daily_limit, s._budget = 0, 100, None
    s._rate_limit_retries, s._next_request_at = 0, 0.0
    s.fetch_json = _Provider(answer)
    return s


def _five_calls(s):
    async def go():
        return [await s._api_get("/fixtures", {"date": "2026-11-29"})
                for _ in range(5)]
    return asyncio.run(go())


def _content_type_error():
    from aiohttp import ContentTypeError
    return ContentTypeError(SimpleNamespace(real_url="u"), (), status=200,
                            message="Attempt to decode JSON with unexpected "
                                    "mimetype: text/html")


@pytest.mark.parametrize("answer, label", [
    (SUSPENDED, "suspended"),
    (None, "HTTP 200, empty body"),
    ({"message": "ok"}, "HTTP 200, a body without `response`"),
    ("CTE", "HTTP 200, an undecodable body"),
])
def test_the_source_STOPS_after_the_request_that_found_it(monkeypatch, capsys,
                                                         answer, label):
    s = _scraper(_content_type_error() if answer == "CTE" else answer,
                 monkeypatch)
    assert _five_calls(s) == [None] * 5, label
    assert s.fetch_json.calls == 1, (
        f"{label}: {s.fetch_json.calls} requests for 5 calls -- the source "
        f"must stop after the one that found it")
    out = capsys.readouterr().out
    assert out.count("::error title=API-Football unavailable::") == 1, out
    assert af.unavailable_this_run() is not None, "the run marker was not written"


@pytest.mark.parametrize("answer, label", [
    (EMPTY_ANSWER, "a real answer with no fixtures"),
    ("NET", "a network error, which may be transient"),
])
def test_KNOWN_WRONG_what_must_NOT_stop_the_source(monkeypatch, capsys,
                                                   answer, label):
    """A valid empty answer is data, and a network error is not a verdict on
    the account: both keep asking, as before Stage 37."""
    from aiohttp import ClientConnectionError
    s = _scraper(ClientConnectionError("reset") if answer == "NET" else answer,
                 monkeypatch)
    _five_calls(s)
    assert s.fetch_json.calls == 5, label
    assert "::error title=API-Football unavailable::" not in \
        capsys.readouterr().out
    assert af.unavailable_this_run() is None


def test_the_run_s_LATER_steps_send_NOTHING_and_the_NEXT_run_asks_again(
        monkeypatch):
    first = _scraper(SUSPENDED, monkeypatch, run="2002")
    _five_calls(first)
    assert first.fetch_json.calls == 1
    later_step = _scraper(EMPTY_ANSWER, monkeypatch, run="2002")
    assert _five_calls(later_step) == [None] * 5
    assert later_step.fetch_json.calls == 0, (
        "a later step of the SAME run sent a request after the suspension "
        "was found")
    next_run = _scraper(EMPTY_ANSWER, monkeypatch, run="2003")
    _five_calls(next_run)
    assert next_run.fetch_json.calls == 5, (
        "the next run must ask again, or a reinstatement is never seen")


def test_DRIVEN_update_COMPLETES_with_ONE_request_and_writes_NOTHING(
        tmp_path, monkeypatch):
    """The whole API-Football update on scratch SQLite, provider suspended:
    it returns, it sent one request, and it wrote no match and no price."""
    from src.data.database import DatabaseManager
    from src.data.models import Match, Odds
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("API_FOOTBALL_KEY", "k")
    monkeypatch.setenv("GITHUB_RUN_ID", "3003")
    db = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "af.db")}))
    db.create_tables()
    monkeypatch.setattr(af, "get_db", lambda: db)
    monkeypatch.setattr(af, "_AF_MIN_REQUEST_GAP_S", 0.0)
    s = af.APIFootballScraper()
    s.fetch_json = _Provider(SUSPENDED)
    asyncio.run(s.update())
    assert s.fetch_json.calls == 1, s.fetch_json.calls
    with db.get_session() as sess:
        assert (sess.query(Match).count(), sess.query(Odds).count()) == (0, 0)


# ── selection without API-Football ───────────────────────────────────────────

T0 = datetime(2026, 11, 29, 8, 0, 0)


def _rows(book, home=2.10, draw=3.50, away=3.60, over=1.90, under=1.95):
    return [(book, "1X2", "Home", home, T0), (book, "1X2", "Draw", draw, T0),
            (book, "1X2", "Away", away, T0),
            (book, "over_under", "Over 2.5", over, T0),
            (book, "over_under", "Under 2.5", under, T0)]


def test_confident_value_USES_the_Odds_API_anchor_where_it_exists():
    rows = (_rows("TheOddsAPI-pinnacle") + _rows("TheOddsAPI-unibet_eu")
            + _rows("TheOddsAPI-williamhill"))
    priced = cv.slots(cv.build_sets(rows)[0])
    assert priced, "no slot from three Odds API books with their anchor"
    assert {sl["feed"] for sl in priced.values()} == {"theodds"}
    assert {sl["books"] for sl in priced.values()} == {3}


def test_confident_value_makes_NO_leg_where_NO_anchor_exists():
    """The same books without their Pinnacle: no anchor, so no slot, so no
    pick -- and no error. Nothing is approximated from a non-anchor book."""
    rows = _rows("TheOddsAPI-unibet_eu") + _rows("TheOddsAPI-williamhill")
    assert cv.slots(cv.build_sets(rows)[0]) == {}
    with_anchor = rows + _rows("TheOddsAPI-pinnacle")
    assert cv.slots(cv.build_sets(with_anchor)[0]) != {}, (
        "the control: the anchor alone turns the slot on")


# ── 2027-01-01: the category, the run summary, a refused key ────────────────

@pytest.mark.parametrize("errors, word", [
    (SUSPENDED["errors"], "account_suspended"),
    ({"token": "Error/Missing application key. Go to ..."}, "invalid_key"),
    ({"requests": "You have reached the request limit for the day"}, "daily_quota"),
    ({"access": "no"}, "access_refused"), ({"bug": "x"}, "other"),
    (None, "no_usable_answer"), ([], "no_usable_answer")])
def test_the_CATEGORY_of_a_refusal(errors, word):
    assert af.unavailable_category(errors) == word


def test_an_OUTAGE_names_its_CATEGORY_in_the_run_summary_and_the_audited_line(
        monkeypatch, capsys, tmp_path):
    from loguru import logger

    from scripts import ci_audit
    summary = tmp_path / "s.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    lines = []
    sink = logger.add(lambda m: lines.append(str(m)), level="ERROR")
    try:
        _five_calls(_scraper(SUSPENDED, monkeypatch, run="3001"))
    finally:
        logger.remove(sink)
    assert summary.read_text("utf-8").count("UNAVAILABLE: account_suspended") == 1
    # the audit reads the line the scraper really writes
    assert ci_audit.extract("".join(lines))["af_unavailable"] == "account_suspended"


@pytest.mark.parametrize("errors", [{"token": "Error/Missing application key."},
                                    {"requests": "limit for the day"}])
def test_a_REFUSED_KEY_and_a_USED_QUOTA_stop_at_the_first_answer(monkeypatch, errors):
    """`token` fell through to a branch that kept asking."""
    s = _scraper(dict(SUSPENDED, errors=errors), monkeypatch, run="3002")
    _five_calls(s)
    assert s.fetch_json.calls == 1


def test_the_RATE_and_the_DAILY_CAP_stay_inside_the_free_plan():
    """10 requests a minute and 100 a day, with the reserve kept back."""
    import inspect
    assert af._AF_MIN_REQUEST_GAP_S >= 6.0
    assert af.APIFootballScraper.BUDGET_RESERVE == 9
    assert "self._daily_limit = 100" in inspect.getsource(af.APIFootballScraper.__init__)
