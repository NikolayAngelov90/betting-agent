"""The paper-trading record, for REPORTING only.

WHY THIS EXISTS RATHER THAN A CHANGE TO `live_only()`. That predicate gates the
LEARNERS as well as the report. Widening it to admit paper picks would let the
frozen experiment retrain its own subject — which is the whole reason paper
picks are marked. **Reporting a paper outcome is not the same as learning from
one**, and Stage 14 already drew that line when it left `get_stats` un-gated for
`valid_evidence` because the wagers were real.

So this is a SEPARATE series. `live_only()` is not touched and must not be.

WHAT IT REPLACES. `get_stats()["all_time"]` reads the pre-paper-trading LIVE
record: **1,074 settled picks at 51.676%, last pick 2026-08-10.** It froze when
paper trading began and was reported daily as though it were current. It now
lives in the README with its measurement date, and the daily message counts from
the experiment instead.

THREE THINGS THE OLD BLOCK DID NOT DO, and each is a correction to a specific
way the number misled:

  1. **THE COHORT SPAN IS NAMED.** The paper record crosses six `model_version`
     fingerprints. Pooling them is precisely what `model_version` exists to
     prevent — a single win rate across six configurations measures none of
     them. The message prints `n across k cohorts` so nobody reads it as one
     system's record.
  2. **EVERY RATE CARRIES ITS n**, and the CURRENT cohort's n is printed
     separately, with a caveat DERIVED from that n rather than asserted. The
     first version hardcoded "the current cohort's n is small enough that its
     rate is noise"; four days later n was 262 and the sentence was false. A
     claim that stops following from the data beside it is the same defect as
     the frozen all-time this block replaced.
  3. **CLV LEADS, THE RECORD FOLLOWS.** Stage 16 established that win-rate and
     ROI segments are all p > 0.15 and that CLV is the instrument this
     experiment turns on. A message headlining win rate invites exactly the
     reasoning four audits have corrected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.utils.logger import get_logger

logger = get_logger()


@dataclass
class Series:
    """One CLV attribution series: n, mean, interval, and its cluster count."""

    label: str
    n: int = 0
    fixtures: int = 0
    mean: Optional[float] = None
    lo: Optional[float] = None
    hi: Optional[float] = None

    @property
    def has_interval(self) -> bool:
        return self.lo is not None and self.hi is not None


@dataclass
class ExperimentRecord:
    """The paper record: CLV first, the settled record second, both with n."""

    model: Series = field(default_factory=lambda: Series("MODEL"))
    final: Series = field(default_factory=lambda: Series("FINAL"))
    settled: int = 0
    wins: int = 0
    losses: int = 0
    cohorts: int = 0
    first_date: Optional[object] = None
    last_date: Optional[object] = None
    current_cohort: str = ""
    current_n: int = 0
    current_wins: int = 0
    current_losses: int = 0
    # ECONOMICS. A win rate alone is not interpretable: it moves with price.
    # 60% at 1.55 and 52% at 1.89 can be the same outcome or the reverse, and
    # the first version of this block gave no way to tell -- the figure it
    # replaced at least carried its ROI.
    avg_odds: Optional[float] = None
    pl_units: Optional[float] = None
    current_avg_odds: Optional[float] = None
    current_pl_units: Optional[float] = None
    live_avg_odds: Optional[float] = None
    live_win_rate: Optional[float] = None
    #: s5.25: settled picks whose price is INTERNAL (OddsPapi-anchored). They
    #: are outside every figure above, which carry prices, and are shown to a
    #: client as wins and losses only.
    internal_wins: int = 0
    internal_losses: int = 0

    @property
    def flat_roi(self) -> Optional[float]:
        d = self.wins + self.losses
        return (self.pl_units / d) if (d and self.pl_units is not None) else None

    @property
    def current_flat_roi(self) -> Optional[float]:
        d = self.current_wins + self.current_losses
        return (self.current_pl_units / d) if (d and self.current_pl_units is not None) else None

    @property
    def price_mix_gap(self) -> Optional[float]:
        """Paper avg odds minus live avg odds. Negative = shorter prices."""
        if self.avg_odds is None or self.live_avg_odds is None:
            return None
        return self.avg_odds - self.live_avg_odds

    @property
    def win_rate(self) -> Optional[float]:
        d = self.wins + self.losses
        return self.wins / d if d else None

    @property
    def current_win_rate(self) -> Optional[float]:
        d = self.current_wins + self.current_losses
        return self.current_wins / d if d else None


def build(db, current_model_version: str = "") -> Optional[ExperimentRecord]:
    """Compute the paper record. Returns None if it cannot be measured.

    None is NOT an empty record: the caller must be able to tell "the experiment
    has no settled picks yet" from "this could not be computed", and print
    accordingly. The same distinction `coverage_checks` draws between `[]` and
    `None`.
    """
    try:
        from sqlalchemy import text
        rec = ExperimentRecord(current_cohort=current_model_version or "")

        with db.get_session() as s:
            row = s.execute(text("""
                SELECT count(*) FILTER (WHERE result IS NOT NULL) settled,
                       count(*) FILTER (WHERE result = 'win')  w,
                       count(*) FILTER (WHERE result = 'loss') l,
                       count(DISTINCT model_version)           cohorts,
                       -- THE PERIOD IS FILTERED TO THE SAME POPULATION AS
                       -- THE COUNT. 2026-11-04.
                       --
                       -- These two were `min(pick_date), max(pick_date)`,
                       -- UNFILTERED, while `settled` above filters to
                       -- `result IS NOT NULL`. So the message paired a
                       -- SETTLED count with an ALL-PAPER period: measured
                       -- today, 1,645 settled picks against a period ending
                       -- 2026-11-04, which 13 UNSETTLED picks had widened by
                       -- a day without entering the count.
                       --
                       -- A client cannot check that and will not know to
                       -- ask, which is why the mixed-population rule bites
                       -- harder in client-facing text than anywhere else.
                       min(pick_date) FILTER (WHERE result IS NOT NULL),
                       max(pick_date) FILTER (WHERE result IS NOT NULL),
                       avg(odds) FILTER (WHERE result IS NOT NULL),
                       sum(CASE WHEN result='win'  THEN odds - 1
                                WHEN result='loss' THEN -1 ELSE 0 END)
                FROM saved_picks
                WHERE is_paper IS TRUE AND disposition IS NULL
                  AND COALESCE(anchor_source, '') <> 'oddspapi'
            """)).fetchone()
            # s5.25: the internally priced picks, counted apart (see the
            # dataclass).
            ir = s.execute(text("""
                SELECT count(*) FILTER (WHERE result = 'win'),
                       count(*) FILTER (WHERE result = 'loss')
                FROM saved_picks
                WHERE is_paper IS TRUE AND disposition IS NULL
                  AND anchor_source = 'oddspapi'
            """)).fetchone()
            if ir:
                rec.internal_wins, rec.internal_losses = int(ir[0] or 0), int(ir[1] or 0)
            if not row or not row[0]:
                return None
            (rec.settled, rec.wins, rec.losses, rec.cohorts,
             rec.first_date, rec.last_date, _ao, _pl) = row
            rec.avg_odds = float(_ao) if _ao is not None else None
            rec.pl_units = float(_pl) if _pl is not None else None

            # The CLOSED live series, for the price-mix comparison only.
            # A paper win rate above the live one invites "the model improved";
            # if the paper series simply sits at shorter prices, it did not.
            lv = s.execute(text("""
                SELECT count(*), avg(odds),
                       count(*) FILTER (WHERE result='win'),
                       count(*) FILTER (WHERE result='loss')
                FROM saved_picks
                WHERE (is_paper IS FALSE OR is_paper IS NULL)
                  AND disposition IS NULL AND result IS NOT NULL
            """)).fetchone()
            if lv and lv[0]:
                rec.live_avg_odds = float(lv[1]) if lv[1] is not None else None
                _d = lv[2] + lv[3]
                rec.live_win_rate = (lv[2] / _d) if _d else None

            if current_model_version:
                cur = s.execute(text("""
                    SELECT count(*) FILTER (WHERE result IS NOT NULL),
                           count(*) FILTER (WHERE result = 'win'),
                           count(*) FILTER (WHERE result = 'loss'),
                           avg(odds) FILTER (WHERE result IS NOT NULL),
                           sum(CASE WHEN result='win'  THEN odds - 1
                                    WHEN result='loss' THEN -1 ELSE 0 END)
                    FROM saved_picks
                    WHERE is_paper IS TRUE AND disposition IS NULL
                      AND model_version = :mv
                      AND COALESCE(anchor_source, '') <> 'oddspapi'
                """), {"mv": current_model_version}).fetchone()
                if cur:
                    (rec.current_n, rec.current_wins, rec.current_losses,
                     _cao, _cpl) = cur
                    rec.current_avg_odds = float(_cao) if _cao is not None else None
                    rec.current_pl_units = float(_cpl) if _cpl is not None else None

            # CLV, per attribution series. Clustered by FIXTURE, because two
            # picks on one match respond to the same information — the design
            # effect Stage 8 measured and Stage 16 confirmed at deff = 1.00.
            # `disposition` is filtered PER SERIES, not globally. A
            # 'consolidated' row was never a bet, so it leaves FINAL — but it
            # remains the frozen model's own record of the price it took, so it
            # STAYS IN MODEL. That rule is stated once in
            # `paper_trading_report._Pick`: "Kept in the MODEL series, excluded
            # from FINAL." Filtering it out of both here silently shrank MODEL
            # from 102 to 101 the first time a pick was consolidated.
            obs = s.execute(text("""
                SELECT po.attribution, po.taken_odds, po.closing_odds,
                       sp.match_id, sp.disposition
                FROM pick_observations po
                JOIN saved_picks sp ON sp.id = po.pick_id
                WHERE po.closing_odds IS NOT NULL
                  AND po.taken_odds IS NOT NULL
                  AND po.taken_odds > 1.0 AND po.closing_odds > 1.0
                  AND sp.is_paper IS TRUE
            """)).fetchall()

        by: Dict[str, List] = {}
        for attribution, taken, closing, match_id, disposition in obs:
            if disposition is not None and attribution == "final":
                continue
            # Price CLV, the same quantity `clv.compute` returns: how much
            # better the taken price was than the close.
            by.setdefault(attribution, []).append(
                (float(taken) / float(closing) - 1.0, match_id))

        from src.evaluation.clv import _boot, _effective_n
        for key, series in (("model", rec.model), ("final", rec.final)):
            pairs = by.get(key, [])
            if not pairs:
                continue
            vals = [v for v, _ in pairs]
            clusters = [c for _, c in pairs]
            series.n = len(vals)
            series.n, series.fixtures, _, _ = _effective_n(clusters)
            series.mean = sum(vals) / len(vals)
            try:
                series.lo, series.hi = _boot(vals, clusters)
            except Exception:
                series.lo = series.hi = None

        # ANNOUNCES ITSELF UNCONDITIONALLY, including when it finds little.
        # A block that logs only when it has something to say is
        # indistinguishable from a block that stopped running — the defect this
        # ledger has now catalogued five times. `ci_audit` greps this line.
        logger.info(
            f"EXPERIMENT RECORD: n={rec.settled} cohorts={rec.cohorts} "
            f"current={rec.current_cohort or '?'}({rec.current_n}) "
            f"clv_model_n={rec.model.n} clv_final_n={rec.final.n}")
        return rec
    except Exception as exc:
        logger.warning(
            f"EXPERIMENT RECORD could not be built ({exc}) — the report will "
            "say so rather than omitting the block silently.")
        return None


#: Words that belong to the project and not to a client. The settlement is
#: read by people who are not Niki, so the block below is checked against
#: this list rather than against a reviewer's memory.
NL = chr(10)

OPERATOR_VOCABULARY = (
    "cohort", "CLV", "MODEL:", "FINAL:", "Stage", "p >", "p &gt;",
    "fingerprint", "population", "gate", "capture", "configuration",
    "pre-paper", "is_paper", "experiment",
)


def client_block(rec, html: bool = True):
    """The overall record, in client language, for the SETTLEMENT message.

    TWO CLIENT MESSAGES, BY DECISION: the picks card and the settlement. The
    overall figure used to be a THIRD send (`send_performance_report`); it is
    a block in the settlement now, so a reader gets the day's results and the
    running total in one place.

    AND IT IS NOT `format_block`. That one is written for this project --
    "Experiment: CLV", "MODEL", "FINAL", "Stage 16", "p > 0.15", "3 cohorts
    are 3 different configurations". A client reading those learns nothing
    and may reasonably conclude money is at stake. `format_block` stays for
    the operator path.

    WHAT A NON-NIKI READER MUST BE ABLE TO TELL: that these are simulated
    bets. So the paper statement is plain, unhedged, and not a parenthetical:
    the start date and the settled count are there to make the figure
    interpretable, and the cohort count is NOT, because a client cannot act
    on it.
    """
    b = (lambda t: f"<b>{t}</b>") if html else (lambda t: t)
    i = (lambda t: f"<i>{t}</i>") if html else (lambda t: t)

    if rec is None or rec.win_rate is None:
        return [f"{NL}{b('─── Overall record ───')}",
                i("No settled results yet.")]

    out = [f"{NL}{b('─── Overall record ───')}"]
    # EVERY NUMBER RECONCILES. `settled` counts `result IS NOT NULL`, which
    # includes VOIDS -- 53 of 1,645 measured 2026-11-04 -- so "929 wins, 663
    # losses from 1,645 settled" left 53 unaccounted for anyone who added the
    # two. A client cannot ask what the difference is, so it is shown.
    #
    # The percentage is of DECIDED picks, which is the right convention (a
    # void returns the stake) and is now stated rather than implied.
    voids = max(0, rec.settled - rec.wins - rec.losses)
    decided = rec.wins + rec.losses
    tail = f" – {voids} void" if voids else ""
    out.append(
        f"{rec.wins} wins – {rec.losses} losses{tail}, "
        f"from {rec.settled} settled picks")
    # A WIN RATE NEVER APPEARS WITHOUT ITS PRICE AND ITS RETURN.
    rate = f"{rec.win_rate:.1%} of the {decided} decided"
    if rec.flat_roi is not None:
        out.append(
            f"{rate} · return {rec.flat_roi:+.1%} on level stakes · "
            f"average price {rec.avg_odds:.2f}")
    else:
        out.append(rate)
    # BOTH ENDS, FROM THE SAME POPULATION AS THE COUNT. A single "since"
    # left the end implied as "now", which is not what the figure covers:
    # the last SETTLED pick can be a day or more behind today. Naming both
    # makes the pairing checkable by the reader and by a test.
    a = _pretty_date(rec.first_date) if rec.first_date else None
    b = _pretty_date(rec.last_date) if rec.last_date else None
    if a and b and a != b:
        span = f", {a} – {b}"
    elif a:
        span = f", {a}"
    else:
        span = ""
    if rec.internal_wins or rec.internal_losses:
        out.append(
            f"Plus {rec.internal_wins} wins – {rec.internal_losses} losses on "
            f"picks priced internally (shown as a minimum price), not in the "
            f"figures above")
    out.append(i(
        f"Simulated results{span} — no real money has been staked."))

    # THE RENDERER CHECKS ITS OWN OUTPUT, and this is also what consumes
    # `OPERATOR_VOCABULARY` in production rather than only in a test.
    #
    # It LOGS rather than raises: a settlement that refuses to send because
    # one word slipped through leaves the client with nothing, which is worse
    # than the word. The test asserts the absence; this catches a path the
    # test does not render.
    leaked = [w for w in OPERATOR_VOCABULARY
              if w.lower() in " ".join(out).lower()]
    if leaked:
        logger.error(
            f"CLIENT BLOCK LEAKED OPERATOR VOCABULARY: {leaked}. This "
            f"message is read by people who are not the operator; those "
            f"words tell them nothing and may imply money is at stake.")
    return out


def _pretty_date(iso: str) -> str:
    """`2026-08-11` as `11 Aug 2026`. A client is not reading ISO dates."""
    try:
        import datetime as _dt
        return _dt.date.fromisoformat(str(iso)).strftime("%d %b %Y").lstrip("0")
    except Exception:
        return str(iso)


def format_block(rec: Optional[ExperimentRecord], html: bool = True) -> List[str]:
    """Render the block. CLV first, the settled record below it as context."""
    b = (lambda t: f"<b>{t}</b>") if html else (lambda t: t)
    i = (lambda t: f"<i>{t}</i>") if html else (lambda t: t)

    if rec is None:
        return [f"\n{b('─── Experiment ───')}",
                i("record unavailable — not computed this run, which is not the "
                  "same as empty")]

    out = [f"\n{b('─── Experiment: CLV ───')}"]
    for s in (rec.model, rec.final):
        if not s.n:
            out.append(f"{s.label}: no closing prices captured yet")
            continue
        ci = (f" 95% CI [{s.lo:+.2%}, {s.hi:+.2%}]" if s.has_interval
              else "  (CI needs ≥5 fixtures)")
        out.append(f"{b(s.label)}: {s.mean:+.2%} "
                   f"(n={s.n} picks / {s.fixtures} fixtures){ci}")
    out.append(i("CLV above is THE MEASUREMENT; the record below is context. "
                 "Stage 16: win-rate AND ROI segments alike come in at "
                 "p &gt; 0.15, so neither decides anything on its own."))

    out.append(f"\n{b('─── Experiment: settled record ───')}")
    if rec.win_rate is None:
        out.append("no settled paper picks yet")
        return out

    span = ""
    if rec.first_date and rec.last_date:
        span = f", {rec.first_date} → {rec.last_date}"

    # A WIN RATE ALONE IS NOT INTERPRETABLE, so it never appears alone.
    econ = ""
    if rec.flat_roi is not None:
        econ = (f" · flat ROI {rec.flat_roi:+.2%} · {rec.pl_units:+.1f}u"
                f" · avg odds {rec.avg_odds:.2f}")
    # THE POPULATION IS NAMED IN THE MESSAGE, not just in the query.
    #
    # Every figure in this block comes from `is_paper IS TRUE AND disposition
    # IS NULL`. A client-facing percentage whose population lives only in the
    # SQL is the mixed-population ratio again, and now other people read it.
    # `is_paper` is collinear with TIME here — live ends 2026-08-10, paper
    # starts 08-11 — so "paper" is also what makes the date span meaningful.
    out.append(
        f"{rec.wins}W-{rec.losses}L ({rec.win_rate:.1%}) "
        f"across n={rec.settled} PAPER picks in {rec.cohorts} cohorts{span}"
        f"{econ}")
    out.append(i("Population: PAPER TRADING ONLY — no live wager has ever "
                 "been placed. Live picks ended 2026-08-10 and are excluded, "
                 "so this series is not comparable to the pre-paper record "
                 "above it."))
    if rec.current_n:
        cwr = (f"{rec.current_win_rate:.1%}" if rec.current_win_rate is not None
               else "n/a")
        cecon = ""
        if rec.current_flat_roi is not None:
            cecon = (f" · flat ROI {rec.current_flat_roi:+.2%} · "
                     f"{rec.current_pl_units:+.1f}u · avg odds "
                     f"{rec.current_avg_odds:.2f}")
        out.append(
            f"current cohort {rec.current_cohort[-6:] or '?'}: "
            f"{rec.current_wins}W-{rec.current_losses}L ({cwr}) "
            f"n={rec.current_n}{cecon}")

    # THE PRICE-MIX CAVEAT, printed only when the data warrants it.
    #
    # A paper win rate above the closed live one invites "the model improved".
    # MEASURED 2026-09-09: paper 58.5% at avg odds 1.646 against live 51.7% at
    # 1.939 — the paper series sits at MATERIALLY SHORTER PRICES, and its flat
    # ROI (-4.27%) is WORSE than the live series' (-3.84%). The win rate rose
    # because the prices fell, not because the model got better.
    if (rec.price_mix_gap is not None and rec.live_win_rate is not None
            and rec.win_rate is not None
            and rec.win_rate > rec.live_win_rate
            and rec.price_mix_gap < -0.05):
        out.append(i(
            f"⚠ The higher win rate is a PRICE-MIX effect, not an improvement: "
            f"paper avg odds {rec.avg_odds:.2f} against the closed live "
            f"series' {rec.live_avg_odds:.2f} "
            f"({rec.live_win_rate:.1%} at the longer prices). Shorter prices "
            f"win more often and pay less. Compare ROI, not win rate."))
    # THE CAVEAT IS DERIVED, NOT ASSERTED.
    #
    # It first read "the current cohort's n is small enough that its rate is
    # noise" as a fixed sentence. Four days later n was 262 and the sentence was
    # simply false — a claim that had stopped following from the data it sat
    # beside, which is the same defect as the frozen all-time this block
    # replaced. The threshold is Stage 16's: 17 observations suffice to exclude
    # a decision-relevant effect, so below that a rate genuinely is noise.
    note = (f"{rec.cohorts} cohorts are {rec.cohorts} different configurations, "
            "and a single rate across them measures none of them.")
    if rec.current_n and rec.current_n < 17:
        note += (f" The current cohort holds n={rec.current_n}; that rate is "
                 "noise and should be read as noise.")
    elif rec.current_n:
        note += (f" The current cohort's n={rec.current_n} is the only one of "
                 "these figures that describes the configuration running now.")
    out.append(i(note))
    return out
