"""Late results in the settlement report. 2026-12-12.

A pick from before yesterday whose score arrived late (the UEFA backfill
after the API-Football suspension) used to be dropped from the message
whenever any of yesterday's picks settled. It now appears in its own
section, dated by the day its match was played, with its own summary line,
after yesterday's batch, which is unchanged.
"""
import asyncio
import datetime as dt

TODAY = dt.date.today()
YESTERDAY = TODAY - dt.timedelta(days=1)


def _pick(name, pick_date, result="win", match_date=None, league="europe/europa-league"):
    return {"match_name": name, "selection": "Home Win", "odds": 1.80,
            "result": result, "score": "2-1", "stake": 0.5,
            "pick_date": pick_date, "match_date": match_date,
            "league": league, "anchor_source": "theodds",
            "home_xg": None, "away_xg": None}


def _text(settled, pending=()):
    from src.reporting import telegram_bot as tb
    n = object.__new__(tb.TelegramNotifier)
    n.config, n.enabled, n.chat_id = None, True, "client"
    sent = []

    async def _cap(text, *a, **k):
        sent.append(text)
    n._send_chunked = _cap
    asyncio.run(n.send_settlement_report(list(settled), None,
                                         pending_picks=list(pending)))
    return "\n".join(sent)


def test_LATE_picks_appear_AFTER_yesterday_s_and_are_never_dropped():
    three_ago = TODAY - dt.timedelta(days=3)
    text = _text([_pick("Yesterday FC vs B", YESTERDAY, league="spain/laliga"),
                  _pick("Rennes vs Zagreb", three_ago, "loss",
                        dt.datetime.combine(three_ago, dt.time(17, 45)))])
    assert f"Settlement Report - {YESTERDAY:%d %b %Y}" in text
    head, late = text.split("Late results", 1)
    assert "Yesterday FC vs B" in head and "Rennes vs Zagreb" not in head
    assert "Rennes vs Zagreb" in late and "Yesterday FC vs B" not in late
    assert f"Played {three_ago:%a %d %b %Y}" in late
    # each batch carries its own summary
    assert "Hit rate 1/1" in head and "Hit rate 0/1" in late


def test_ONLY_late_picks_say_that_none_of_yesterday_s_settled():
    old = TODAY - dt.timedelta(days=2)
    text = _text([_pick("Rennes vs Zagreb", old)])
    assert f"Settlement Report - {YESTERDAY:%d %b %Y}" in text
    assert "None of" in text and "Late results" in text
    assert "Recent" not in text


def test_NO_late_picks_leave_the_message_as_it_was():
    text = _text([_pick("Yesterday FC vs B", YESTERDAY)])
    assert "Yesterday FC vs B" in text and "Late results" not in text
    assert "None of" not in text


def test_the_MATCH_DAY_is_Kyiv_s_and_falls_back_to_the_pick_date():
    from src.reporting.telegram_bot import _is_late, _match_day
    late_ko = {"match_date": dt.datetime(2026, 12, 10, 22, 30),
               "pick_date": dt.date(2026, 12, 10)}
    assert _match_day(late_ko) == dt.date(2026, 12, 11), "00:30 in Kyiv"
    assert _match_day({"pick_date": dt.date(2026, 12, 10)}) == dt.date(2026, 12, 10)
    y = dt.date(2026, 12, 12)
    assert _is_late({"pick_date": dt.date(2026, 12, 10)}, y)
    assert _is_late({"pick_date": "2026-12-10"}, y)
    assert not _is_late({"pick_date": y}, y)
    assert not _is_late({"pick_date": None}, y)
