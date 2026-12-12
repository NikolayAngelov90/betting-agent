"""THE §9 CLIENT-TEXT GUARD (Stage 51 step 3; docs/findings-inventory.md §9).

No client-facing text may contain a value sourced from OddsPapi: not the
price, and nothing that gives it back exactly (the EV beside the confidence,
the Kelly stake, an average odds or a return over a set holding such a pick).

Every client formatter is driven with a PLANTED price, 7.77, which occurs
nowhere else in the fixture: the daily card, the settlement report (its
summary line, per-pick lines, pending lines and the overall-record block)
and the no-picks line. Each test carries its CONTROL: the same pick anchored
by The Odds API DOES show the plant, so a formatter that stopped rendering
prices at all could not pass by accident.

Gating by node (scripts/capture_critical.GATE_BY_NODE): the reporting layer
is outside the import-graph capture path, and this is the card.
"""
import asyncio
from types import SimpleNamespace

import pytest

NL = chr(10)
PLANT = 7.77
CONF = 0.61
#: Every rendering of the plant or of a figure that returns it exactly.
EV = CONF * PLANT - 1.0
KELLY = 3.3


def _forbidden():
    return [f"{PLANT:.2f}", f"{PLANT:.1f}", "777", f"{EV:.1%}", f"{EV:.0%}",
            f"{KELLY:.1f}%", f"{PLANT - 1.0:+.1%}", f"{PLANT - 1.0:.2f}",
            f"{CONF * PLANT:.1f}x", f"{CONF * PLANT:.2f}"]


def _rec(anchor):
    from src.betting.value_calculator import BetRecommendation
    r = BetRecommendation(
        match="Rapid vs Sturm", match_id=901, market="1X2",
        selection="Home Win", odds=PLANT, predicted_probability=CONF,
        expected_value=EV, confidence=CONF, kelly_stake_percentage=KELLY,
        recommended_stake=KELLY, reasoning="x", risk_level="medium",
        league="austria/bundesliga")
    r.anchor_source = anchor
    r.taken_source = anchor
    r.card_agreement, r.card_models_for = "majority", "Elo"
    r.contrarian_value = round(CONF * PLANT, 2)      # probability x price
    return r


def _card(monkeypatch, rec):
    from src.reporting import telegram_bot as tb
    monkeypatch.setattr(tb, "_picks_sent_today", lambda: False)
    n = object.__new__(tb.TelegramNotifier)
    n.config, n.enabled = None, True
    msg = n._build_daily_picks_message([rec], force=True, paper_mode=True)
    return msg[0] if isinstance(msg, tuple) else msg


def _settled(anchor, result="win"):
    import datetime as dt
    return {"match_name": "Rapid vs Sturm", "selection": "Home Win",
            "odds": PLANT, "result": result, "score": "2-0", "stake": KELLY,
            "pick_date": dt.date.today() - dt.timedelta(days=1),
            "league": "austria/bundesliga", "anchor_source": anchor,
            "home_xg": None, "away_xg": None}


def _settlement(monkeypatch, settled, pending=(), experiment=None):
    from src.reporting import telegram_bot as tb
    n = object.__new__(tb.TelegramNotifier)
    n.config, n.enabled, n.chat_id = None, True, "client"
    sent = []

    async def _cap(text, *a, **k):
        sent.append(text)
    n._send_chunked = _cap
    asyncio.run(n.send_settlement_report(list(settled), None,
                                         pending_picks=list(pending),
                                         experiment=experiment))
    return "\n".join(sent)


def _assert_clean(text, where):
    hits = [f for f in _forbidden() if f in text]
    assert not hits, f"{where} carries an OddsPapi-sourced value: {hits}"


# ── the card ──────────────────────────────────────────────────────────────

def test_the_CARD_shows_the_FLOOR_and_no_OddsPapi_value(monkeypatch):
    text = _card(monkeypatch, _rec("oddspapi"))
    assert "Rapid vs Sturm" in text, "anchor: the pick is on the card"
    assert "min 1.70" in text
    _assert_clean(text, "the card")


def test_CONTROL_the_same_pick_from_The_Odds_API_DOES_show_the_plant(
        monkeypatch):
    text = _card(monkeypatch, _rec("theodds"))
    assert f"{PLANT:.2f}" in text and "min 1.70" not in text
    assert f"{CONF * PLANT:.1f}x" in text, "the contrarian line shows p x price"


# ── the public Actions log ────────────────────────────────────────────────

def test_the_PICKS_STEP_S_CONSOLE_shows_no_OddsPapi_value():
    """The repository is public, so its Actions logs are."""
    from src.agent.betting_agent import _public_ev, console_price_lines
    text = NL.join(console_price_lines(_rec("oddspapi"), "  (opened 7.77)"))
    assert "min 1.70" in text
    _assert_clean(text, "the picks step's console")
    assert _public_ev(_rec("oddspapi")) == "internal"
    control = NL.join(console_price_lines(_rec("theodds")))
    assert f"{PLANT:.2f}" in control and f"{KELLY:.1f}%" in control


def test_the_picks_step_prints_no_price_OUTSIDE_the_masked_lines():
    """Source guard: in the agent, a pick's price, EV or stake reaches a log
    only through `console_price_lines` / `_public_ev`, the standard rule's
    forced-pick line (it never sees an OddsPapi fixture) or a line that asks
    `is_internally_priced` first."""
    import pathlib
    import re
    src = pathlib.Path("src/agent/betting_agent.py").read_text(
        encoding="utf-8")
    hits = re.findall(r"f[\"'][^\n]*\{(?:pick|rec|best|dp|r|p|loser|winner)"
                      r"\.(?:odds|expected_value|kelly_stake_percentage)\b[^\n]*",
                      src)
    allowed = ("@ {best.odds:.2f} (EV",             # _forced_pick (standard)
               "@ {dp.odds:.2f} (Kelly",            # behind the check
               "{pick.expected_value:.4f}",         # _public_ev
               "Bet: {pick.selection} @",           # console_price_lines
               "EV: {pick.expected_value:.1%} | Conf",
               "Stake: {pick.kelly_stake_percentage:.1f}%")
    stray = [h for h in hits if not any(a in h for a in allowed)]
    assert hits and not stray, stray


# ── a resent card ─────────────────────────────────────────────────────────

def test_a_RESENT_card_keeps_the_pick_s_source():
    """`--resend` rebuilds the pick from the database; without its source the
    card would print the internal price."""
    import pathlib
    src = pathlib.Path("src/reporting/pick_resend.py").read_text(
        encoding="utf-8")
    assert "sp.anchor_source" in src
    assert "anchor_source = r.anchor_source" in src


# ── the settlement ────────────────────────────────────────────────────────

def test_the_SETTLEMENT_shows_no_OddsPapi_value_anywhere(monkeypatch):
    other = dict(_settled("theodds", "loss"), match_name="Wien vs Linz",
                 odds=2.00, stake=1.5)
    text = _settlement(monkeypatch, [_settled("oddspapi"), other],
                       pending=[_settled("oddspapi", None)])
    assert "Rapid vs Sturm" in text and "min 1.70" in text
    assert "Priced internally (min 1.70): hit rate 1/1" in text
    # the summary's odds and return are The Odds API pick's alone
    assert "average odds 2.00" in text and "return -100.0%" in text
    _assert_clean(text, "the settlement")


def test_CONTROL_the_SETTLEMENT_shows_the_plant_for_a_The_Odds_API_pick(
        monkeypatch):
    text = _settlement(monkeypatch, [_settled("theodds")])
    assert f"@ {PLANT:.2f}" in text


def test_the_LATE_RESULTS_section_shows_no_OddsPapi_value(monkeypatch):
    """2026-12-12: picks from before yesterday that settle late get their own
    section. It renders through the same guarded helpers; drive it."""
    import datetime as dt
    late = dict(_settled("oddspapi"),
                pick_date=dt.date.today() - dt.timedelta(days=3))
    text = _settlement(monkeypatch, [late])
    assert "Late results" in text and "Rapid vs Sturm" in text
    assert "min 1.70" in text
    _assert_clean(text, "the late-results section")
    control = _settlement(monkeypatch, [dict(late, anchor_source="theodds")])
    assert "Late results" in control and f"@ {PLANT:.2f}" in control


def test_the_OVERALL_RECORD_counts_internal_picks_apart_with_no_price():
    from src.reporting.experiment_record import ExperimentRecord, client_block
    rec = ExperimentRecord(current_cohort="x")
    rec.settled, rec.wins, rec.losses = 10, 6, 4
    rec.avg_odds, rec.pl_units = 1.95, -0.2
    rec.first_date = rec.last_date = None
    rec.internal_wins, rec.internal_losses = 1, 0
    text = "\n".join(client_block(rec, html=False))
    assert "Plus 1 wins – 0 losses on picks priced internally" in text
    _assert_clean(text, "the overall record")


def test_the_OVERALL_RECORD_query_EXCLUDES_internal_picks_from_its_prices():
    """The SQL the block reads: both price aggregates filter the internal
    anchor out, and a separate count reads it back (source-level, because
    the queries use Postgres FILTER clauses)."""
    import pathlib
    src = pathlib.Path("src/reporting/experiment_record.py").read_text(
        encoding="utf-8")
    assert src.count("COALESCE(anchor_source, '') <> 'oddspapi'") >= 2
    assert "AND anchor_source = 'oddspapi'" in src


# ── the no-picks line ─────────────────────────────────────────────────────

def test_the_NO_PICKS_line_carries_no_price():
    from src.reporting.telegram_bot import no_picks_line
    for outcome in ("NONE_QUALIFIED", "NO_FIXTURES", "NO_PRICED_FIXTURES"):
        line = no_picks_line(outcome) or ""
        _assert_clean(line, f"the no-picks line ({outcome})")


# ── the source guard ──────────────────────────────────────────────────────

def test_every_client_PRICE_rendering_is_behind_the_internal_check():
    """A new formatter line that prints `odds` must sit behind
    `is_internally_priced`; this counts the price renderings in the client
    formatters and fails when one appears that the guard above did not
    drive."""
    import pathlib
    import re
    src = pathlib.Path("src/reporting/telegram_bot.py").read_text(
        encoding="utf-8")
    renders = re.findall(r"@ \{(?:pick\.odds|pick\['odds'\])", src)
    assert len(renders) == 2, (
        f"{len(renders)} client price renderings, the guard drives 2 (the "
        f"card line and _price_part): drive the new one with the plant")


def test_the_PUBLIC_paper_report_leaves_internal_picks_OUT():
    """It prints averages and returns by group to a public Actions log; a
    group of one pick gives that pick's price back."""
    import pathlib
    src = pathlib.Path("scripts/paper_trading_report.py").read_text(
        encoding="utf-8")
    assert 'r.anchor_source != "oddspapi"' in src
    assert "SavedPick.anchor_source" in src
