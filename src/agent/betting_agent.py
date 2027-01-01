"""Main Football Betting Agent orchestrator."""

import asyncio
import json
import math
import numpy as np
from datetime import datetime, date, timedelta
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict

from src.scrapers.flashscore_scraper import FlashscoreScraper
from src.scrapers.apifootball_scraper import APIFootballScraper
from src.scrapers.footballdataorg_scraper import FootballDataOrgScraper
from src.scrapers.theodds_scraper import TheOddsScraper
from src.features.feature_engineer import FeatureEngineer
from src.models.ensemble import EnsemblePredictor
from src.betting.value_calculator import ValueBettingCalculator, BetRecommendation
from src.betting.gate_registry import is_enabled as _gate_enabled
from src.reporting.telegram_bot import (
    TelegramNotifier,
    _cold_streak_alerted_today,
    _mark_cold_streak_alerted,
)
from src.data.models import Match, Team, Odds, SavedPick
from src.data.sql_helpers import id_in
from src.data.database import get_db, init_db
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logger, utcnow

logger = get_logger()


def _insert_pick_if_absent(session, values: dict):
    """INSERT a saved pick unless its dedup key already exists.

    Returns the new row id, or None when a row with the same
    (match_id, selection, pick_date) was already there — including when a
    concurrent worker inserted it a moment ago.

    Both PostgreSQL and SQLite support ON CONFLICT DO NOTHING ... RETURNING, so
    one code path covers production and dev. If the unique index is missing
    (migration 002 not applied, or rolled back) the insert simply always
    succeeds, which is the pre-existing behaviour.
    """
    from sqlalchemy.dialects import postgresql, sqlite

    dialect = session.bind.dialect.name if session.bind is not None else ""
    insert = postgresql.insert if dialect == "postgresql" else sqlite.insert

    stmt = (
        insert(SavedPick.__table__)
        .values(**values)
        .on_conflict_do_nothing(
            index_elements=["match_id", "selection", "pick_date"]
        )
        .returning(SavedPick.__table__.c.id)
    )
    return session.execute(stmt).scalar()


def _public_ev(pick) -> str:
    """A pick's EV for a log line, or `internal` when its price is."""
    from src.reporting.telegram_bot import is_internally_priced
    return ("internal" if is_internally_priced(pick)
            else f"{pick.expected_value:.4f}")


def console_price_lines(pick, op_str: str = "") -> List[str]:
    """The price, EV and stake lines the picks step prints for one pick.

    THIS REPOSITORY IS PUBLIC, SO ITS ACTIONS LOGS ARE. An OddsPapi-anchored
    pick's price is internal (their terms forbid passing it on), so the
    console shows its floor and its confidence, and neither the EV nor the
    Kelly stake, each of which gives the price back.
    tests/test_oddspapi_client_text_guard.py plants a price here too.
    """
    from src.reporting.telegram_bot import (is_internally_priced,
                                            price_floor_text)
    if is_internally_priced(pick):
        return [f"    Bet: {pick.selection} - {price_floor_text()}",
                f"    Conf: {pick.confidence:.1%} | Risk: {pick.risk_level}"]
    return [f"    Bet: {pick.selection} @ {pick.odds:.2f}{op_str}",
            f"    EV: {pick.expected_value:.1%} | Conf: "
            f"{pick.confidence:.1%} | Risk: {pick.risk_level}",
            f"    Stake: {pick.kelly_stake_percentage:.1f}% of bankroll"]


class PickObservationsUnavailable(RuntimeError):
    """Migration 006 has not been applied, so attribution cannot be recorded."""


#: Set once the table has been seen in this process. The preflight is a
#: per-run check, not a per-pick one.
_PICK_OBSERVATIONS_READY = False


def _require_pick_observations(db) -> None:
    """Abort the run unless `pick_observations` exists. Stage 10.3, section 1.

    Refusing to start is the right failure. Without this table a pick can be
    saved with no MODEL attribution, and that loss is silent AND permanent: the
    Claude review overwrites `saved_picks.odds`, and the odds table keeps one
    row per (match, bookmaker, market, selection) which every refresh
    overwrites — so the model's taken price cannot be reconstructed afterwards.
    A day of picks that look fine but can never be attributed is worse than a
    day with no picks.
    """
    global _PICK_OBSERVATIONS_READY
    if _PICK_OBSERVATIONS_READY:
        return

    from sqlalchemy import inspect as _sa_inspect

    try:
        present = _sa_inspect(db.engine).has_table("pick_observations")
    except Exception as e:                       # pragma: no cover - defensive
        raise PickObservationsUnavailable(
            f"Could not verify the pick_observations table ({e}). Apply "
            f"migrations/006_pick_observations.sql before generating picks."
        ) from e

    if not present:
        raise PickObservationsUnavailable(
            "Table 'pick_observations' is missing — migration 006 has not been "
            "applied to this database. Picks cannot be saved, because the "
            "frozen model's taken price would be lost the moment the Claude "
            "review rewrites the pick, and it cannot be reconstructed later. "
            "Apply migrations/006_pick_observations.sql and re-run."
        )
    _PICK_OBSERVATIONS_READY = True


def _write_pick_observations(session, pick_id: int, *, market: str,
                             selection: str, taken_odds: float, taken_at):
    """Create the 'model' and 'final' observations for a newly saved pick.

    Stage 10, sections 5-7. Called from `_save_picks` at the moment of insert,
    which is BEFORE the Claude KEEP/CHANGE review can touch anything. Both rows
    start identical because at that instant the model's pick IS the final pick;
    The 'final' row equals the 'model' row: the review that could move it
    was deleted with `match_briefing.py` in Stage 36.

    **Raises on failure, by design (Stage 10.3).** It previously wrapped the
    inserts in a SAVEPOINT and swallowed errors so a bookkeeping problem could
    not cost a pick. Stage 10.1 measured what that actually bought: picks
    committed with no observations, including a batch where one pick was
    attributable and the next silently was not. Such a pick is indistinguishable
    in the report from one that was never measurable, so the experiment quietly
    loses rows it believes it never had.

    No savepoint now. These inserts belong to the caller's transaction, so a
    failure propagates out of `_save_picks`'s `with db.get_session()` block,
    which rolls the whole batch back: no partial picks, no orphaned
    observations.
    """
    from src.data.models import PickObservation

    for attribution in ("model", "final"):
        session.add(PickObservation(
            pick_id=pick_id, attribution=attribution,
            market=market, selection=selection,
            taken_odds=float(taken_odds), taken_at=taken_at,
            closing_status="pending",
        ))
    # Surface constraint violations here rather than at the caller's commit,
    # where the failing pick would no longer be identifiable.
    session.flush()


def _sync_create_features(feature_engineer, match_id, as_of_date):
    """Run create_features synchronously in a thread (for ML training).

    create_features is async but with for_training=True all internal work
    is synchronous DB queries.  Running via run_in_executor lets multiple
    matches query the DB in parallel threads instead of blocking the
    event loop sequentially.
    """
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(
            feature_engineer.create_features(
                match_id, as_of_date=as_of_date, for_training=True
            )
        )
    finally:
        loop.close()



def _live_only():
    """SQL predicate selecting picks that count as the LIVE record.

    Stage 7, section 15. ``is_paper`` was written by Stage 5 but never READ, so
    enabling paper mode would have pooled measurement-only picks into live ROI,
    the Telegram performance report, and — worse — into the loops that change
    future predictions. That would let the experiment's own output rewrite the
    model it is measuring, making the 100/200/500-pick evidence uninterpretable.

    Applied at every site that either REPORTS live performance or CHANGES what
    the frozen model will do next. Paper picks remain fully visible to the
    experiment tooling (paper_trading_report, CLV, Claude added-value).

    NULL counts as live: production backfilled all 1,070 existing rows to false,
    but a column added without a default on another deployment would read NULL
    and must not silently vanish from the live record.
    """
    from sqlalchemy import and_ as _and
    from sqlalchemy import or_ as _or

    # Stage 13 Step 1b: a superseded pick was never a bet. The consolidation
    # branch marks it `disposition='consolidated'` instead of deleting it (so
    # its MODEL observation survives), which means it is now visible to every
    # query that used to never see it. It must not reach ROI, the EV-threshold
    # calibrator or the weight learner — its sibling on the same match carries
    # the actual stake, and counting both would double-weight one bet.
    return _and(
        _or(SavedPick.is_paper.is_(False), SavedPick.is_paper.is_(None)),
        SavedPick.disposition.is_(None),
    )


@dataclass
class MatchAnalysis:
    """Complete analysis result for a single match."""
    match_id: int
    match_name: str
    match_date: datetime
    league: str
    features: Dict
    predictions: Dict
    recommendations: List[BetRecommendation]
    injury_report: Dict


#: The STANDARD rule's ranking: EV x confidence x agreement bonus x
#: contrarian bonus, made total by (match_id, selection). Contrarian picks
#: (the model disagrees with the market) get a boost when backed by strong
#: model agreement. Module level since Stage 32 so `finalize_picks` and the
#: stored standard-rule shadow rank by ONE definition.
_AGREEMENT_BONUS = {"unanimous": 1.15, "solo": 1.05, "majority": 1.0,
                    "split": 0.85, "unknown": 0.95}


def _contrarian_bonus(r):
    """1.0 for normal, up to 1.10 for contrarian + unanimous."""
    cv = getattr(r, "contrarian_value", 0) or 0
    if cv >= 1.3 and r.model_agreement == "unanimous":
        return 1.10
    if cv >= 1.3 and r.model_agreement == "majority":
        return 1.05
    return 1.0


def standard_rank_key(r):
    # The score alone is not a total order: ties are common, and Python's
    # sort is stable, so (match_id, selection) makes the ranking total and
    # therefore reproducible across fixture iteration order and sharding.
    score = (r.expected_value * r.confidence
             * _AGREEMENT_BONUS.get(r.model_agreement, 1.0)
             * _contrarian_bonus(r))
    return (-score, r.match_id, r.selection)


# ── A MODELS-CACHE MISS DEGRADES THE SHADOW, NEVER THE CARD. Stage 47. ──
#
# The ML models live in the `betting-models` cache. When it misses, the
# `--train` step retrains them (4.0-6.5 min in CI, n=4 since 2026-11-21);
# only if that retrain also fails are they absent when the picks run starts.
# The live `confident_value` rule reads market, Elo and Poisson only
# (`_recommendations_for_fixture`), and Elo and Poisson are computed whether
# or not ML is fitted (`EnsemblePredictor.predict_match`), so the live picks
# and `pick_runs` cannot change. What does change is DESCRIPTIVE: the shadow
# standard rule and the card's "Models: ... agree" line run without an ML
# vote. Measured by the selection harness with an empty data/models/ on
# all three frozen days: live selections and pick_runs identical; the card
# differs only in that line. So the run says so, instead of degrading
# silently.
def ml_absence_notice(predictor) -> Optional[str]:
    """Pure. The degraded-run notice when an ML model is not fitted, else
    None. `predictor` may be None (then nothing is said)."""
    if predictor is None:
        return None
    missing = [label for label, attr in (("1X2 ML", "ml_models"),
                                         ("goals ML", "goals_model"))
               if not getattr(getattr(predictor, attr, None), "is_fitted",
                              False)]
    if not missing:
        return None
    return (f"{' and '.join(missing)} model(s) absent at picks time (a "
            f"models-cache miss whose retrain did not complete). The live "
            f"confident_value rule reads market, Elo and Poisson only, so "
            f"its picks are unaffected. DEGRADED: the shadow standard rule "
            f"and the card's 'Models: ... agree' line run without ML.")


#: Days football-data.org's results pass looks back. 2026-12-12: it was 1,
#: and its free plan's scores are "delayed" by an unstated amount: on
#: 2026-12-10 it updated 0 of the nine 2026-12-09 Champions League results it
#: returns as finished today, and the next run no longer asked for that day.
#: Three days costs two more calls (~12 s at its 6.1 s spacing).
FDO_RESULTS_LOOKBACK_DAYS = 3


class FootballBettingAgent:
    """Main agent that orchestrates all components for betting predictions.

    Coordinates data collection, feature engineering, prediction models,
    and value betting calculations.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = get_config()

        # Setup logging
        log_cfg = self.config.logging
        setup_logger(
            log_level=log_cfg.get("level", "INFO"),
            log_file=log_cfg.get("log_file", "logs/betting_agent.log"),
        )

        # Initialize components
        self.db = init_db()
        self.scraper = FlashscoreScraper(self.config)
        self.apifootball = APIFootballScraper(self.config)
        self.footballdataorg = FootballDataOrgScraper(self.config)
        self.theodds = TheOddsScraper(self.config)
        self.feature_engineer = FeatureEngineer()
        self.predictor = EnsemblePredictor(self.config)
        self.value_calculator = ValueBettingCalculator(self.config)
        self.telegram = TelegramNotifier(self.config)

        # Track leagues scraped within this process lifetime (for dedup
        # between settle and daily_update even when no new results are found).
        self._scraped_leagues: set = set()
        # Per-run memo for analyze_fixture: get_daily_picks analyzes every fixture,
        # then the Claude pick-review re-analyzes each saved pick — reusing the
        # cached MatchAnalysis avoids running feature engineering + prediction
        # twice per match. Cleared at the start of get_daily_picks so each run is
        # fresh; keyed by match_id.
        self._analysis_cache: dict = {}

        # Reset stale ml=0.0 calibration on a fresh database. The cached
        # calibration.json may carry ml=0.0 from the old proxy-formula bug;
        # when the DB has no settled picks yet there is no basis for zeroing ML.
        self._reset_stale_ml_calibration()

        logger.info("Football Betting Agent initialized")

    def _reset_stale_ml_calibration(self) -> None:
        """Reset ml calibration factor to 1.0 when the DB has no settled picks.

        Handles the "warm cache, cold DB" scenario: ML models are loaded from
        cache but the database is fresh (no pick history). In this case any
        ml=0.0 in calibration.json is stale (left by the old proxy-formula bug)
        and must not suppress ML predictions on a brand-new database.
        """
        if self.predictor.calibration_factors.get("ml", 1.0) != 0.0:
            return
        if not self.predictor.ml_models.is_fitted:
            return
        try:
            with self.db.get_session() as session:
                # evidence-gate: NOT GATED (repairs) - a sentinel asking "is
                # this a brand-new database", not a learner. It repairs a stale
                # ml=0.0 constant; excluding three picks cannot change whether
                # the count is zero.
                settled = session.query(SavedPick).filter(
                    SavedPick.result.isnot(None)
                ).count()
            if settled == 0:
                self.predictor.calibration_factors["ml"] = 1.0
                logger.info(
                    "Fresh database detected: reset stale ml=0.0 calibration "
                    "to 1.0 (no settled picks to justify exclusion)"
                )
                cal_path = Path("data/models/calibration.json")
                try:
                    existing = json.loads(cal_path.read_text()) if cal_path.exists() else {}
                    existing["ml"] = 1.0
                    cal_path.write_text(json.dumps(existing, indent=2))
                    logger.info("Saved corrected calibration (ml=1.0) to disk")
                except Exception as _save_err:
                    logger.warning(f"Could not save corrected calibration: {_save_err}")
        except Exception as _e:
            logger.warning(f"Stale calibration reset skipped: {_e}")

    _SCRAPED_LEAGUES_FILE = Path("data/scraped_leagues.json")

    def _get_recently_scraped_leagues(self, minutes: int = 30,
                                      db_fallback: bool = True) -> set:
        """Return leagues scraped within the last N minutes.

        `db_fallback=False` trusts the marker file alone. The results step
        passes it: the fallback calls a league "scraped" when ANY of its
        scored rows was updated recently, by any source.

        Marker file format (per-league timestamps so a single global timestamp
        no longer treats all leagues as fresh whenever ANY league is scraped):
            {"leagues": {"<league>": "<iso-timestamp>", ...}}
        """
        result: set = set()

        # 1. Marker file (reliable cross-process, written by _mark_league_scraped)
        try:
            if self._SCRAPED_LEAGUES_FILE.exists():
                data = json.loads(self._SCRAPED_LEAGUES_FILE.read_text())
                cutoff = utcnow() - timedelta(minutes=minutes)
                # New format: {"leagues": {league: iso_ts}}
                leagues_field = data.get("leagues", {})
                if isinstance(leagues_field, dict):
                    for league, iso_ts in leagues_field.items():
                        try:
                            ts = datetime.fromisoformat(iso_ts)
                            if ts >= cutoff:
                                result.add(league)
                        except Exception:
                            continue
                else:
                    # Legacy format: {"timestamp": ..., "leagues": [...]} —
                    # one global timestamp.  Honour it once on read so we don't
                    # silently break callers during the upgrade window.
                    ts_str = data.get("timestamp", "")
                    if ts_str:
                        try:
                            ts = datetime.fromisoformat(ts_str)
                            if ts >= cutoff:
                                result.update(leagues_field or [])
                        except Exception:
                            pass
        except Exception:
            pass

        if not db_fallback:
            return result

        # 2. DB timestamp fallback
        cutoff = utcnow() - timedelta(minutes=minutes)
        try:
            with self.db.get_session() as session:
                recent = (
                    session.query(Match.league)
                    .filter(
                        Match.updated_at >= cutoff,
                        Match.home_goals.isnot(None),
                        Match.league.isnot(None),
                    )
                    .distinct()
                    .all()
                )
                result.update(r[0] for r in recent if r[0])
        except Exception:
            pass

        return result

    def _mark_league_scraped(self, league: str):
        """Record a successfully scraped league in a marker file.

        Stores per-league timestamps so each league's freshness is tracked
        independently. Migrates legacy {"timestamp": ..., "leagues": [...]}
        format on first write.
        """
        self._scraped_leagues.add(league)
        try:
            now_iso = utcnow().isoformat()
            data: dict = {}
            if self._SCRAPED_LEAGUES_FILE.exists():
                try:
                    data = json.loads(self._SCRAPED_LEAGUES_FILE.read_text())
                except Exception:
                    data = {}
            leagues_field = data.get("leagues", {})
            if isinstance(leagues_field, list):
                # Legacy: convert list → dict using the legacy global timestamp,
                # then we'll overwrite this league with NOW below.
                legacy_ts = data.get("timestamp") or now_iso
                leagues_field = {l: legacy_ts for l in leagues_field}
            elif not isinstance(leagues_field, dict):
                leagues_field = {}
            leagues_field[league] = now_iso
            self._SCRAPED_LEAGUES_FILE.parent.mkdir(parents=True, exist_ok=True)
            self._SCRAPED_LEAGUES_FILE.write_text(
                json.dumps({"leagues": leagues_field}, indent=2)
            )
        except Exception:
            pass

    async def daily_update(self, skip_ml_retrain: bool = False, skip_flashscore_results: bool = False):
        """Run the full daily data collection cycle.

        Args:
            skip_flashscore_results: When True, skip the Flashscore browser results
                scraping block entirely.  Use this in CI so the time-critical
                fixtures/odds/picks path isn't blocked by a 20-min Chrome session.
                Scores for all leagues are already covered by API-Football's
                yesterday-fixtures fetch.  Run --update-results in a separate CI
                step after picks to backfill Flashscore stats/coverage.
        """
        logger.info("Starting daily update cycle")

        # 0. Prune old odds to keep DB size under control (Neon 500MB free tier)
        try:
            self.db.prune_old_odds(keep_days=400)
        except Exception as e:
            logger.warning(f"Odds pruning failed (non-fatal): {e}")

        # 1. The football-data.co.uk CSV loader was DELETED in Stage 43
        # (2026-12-03): the provider's terms forbid automated use. It had
        # stood down on every run since the DB passed 2,000 results.

        # 1b. football-data.org: fixtures + results for 9 top leagues (free, no quota).
        # Runs before Flashscore so it can fill gaps when Chrome scraping fails.
        # Covers: PL, BL1, La Liga, Serie A, Ligue 1, CL, Eredivisie, Primeira Liga, ELC.
        try:
            fdo_results = await self.footballdataorg.update_results(
                days_back=FDO_RESULTS_LOOKBACK_DAYS)
            fdo_fixtures = await self.footballdataorg.sync_fixtures(days_ahead=0)
            logger.info(
                f"football-data.org: {fdo_results} scores updated, "
                f"{fdo_fixtures} new fixtures added"
            )
        except Exception as e:
            logger.warning(f"football-data.org update failed (non-critical): {e}")

        # 2. Flashscore results + fixtures (no API quota — primary fixture source)
        # Results and fixtures are scraped independently so a results timeout does
        # not prevent today's fixtures from being loaded.
        # Each section has a hard time budget to prevent runaway Chrome processes
        # from blowing the CI timeout.
        import time as _timer
        leagues = self.config.get("scraping.flashscore_leagues", [])

        if skip_flashscore_results:
            logger.info(
                "Flashscore results scraping skipped (--skip-flashscore-results). "
                "Scores are covered by API-Football; run --update-results after picks "
                "for full Flashscore coverage."
            )

        _RESULTS_BUDGET_S = 1500  # 25 minutes for results (~60s/league, covers all 27 leagues)
        # 5 minutes for fixtures. Stage 19 removed the `_important` filter, so
        # this deadline is now the ONLY bound on the loop — priority leagues run
        # first and the rest are cut off here. Measured 2026-08-26: ~12s/league,
        # so ~25 of 30 are reached; `spain/laliga` is 2nd in config order.
        _FIXTURES_BUDGET_S = 300

        # Skip leagues that were already scraped by settle_predictions() within
        # this CI run. Uses _scraped_leagues (set explicitly during settle) +
        # DB timestamp fallback for cross-process runs.
        _recently_scraped = self._scraped_leagues | self._get_recently_scraped_leagues(minutes=30)
        if _recently_scraped:
            logger.info(
                f"Skipping {len(_recently_scraped)} leagues already scraped by settle: "
                f"{', '.join(sorted(_recently_scraped))}"
            )

        # Reorder leagues: prioritize those with today's fixtures or pending
        # picks (needed for settlement).  Non-priority leagues are scraped only
        # if time budget allows — this prevents 20+ leagues × 60s from blowing
        # the daily-update step timeout.
        _today_leagues: set = set()
        _pending_leagues: set = set()
        try:
            with self.db.get_session() as session:
                _day_start = datetime.combine(date.today(), datetime.min.time())
                _day_end = _day_start + timedelta(days=1)
                _today_rows = (
                    session.query(Match.league)
                    .filter(
                        Match.is_fixture == True,
                        Match.match_date >= _day_start,
                        Match.match_date < _day_end,
                        Match.league.isnot(None),
                    )
                    .distinct()
                    .all()
                )
                _today_leagues = {r[0] for r in _today_rows if r[0]}

                # Leagues with unsettled picks (need fresh results for settlement)
                _pending_rows = (
                    session.query(Match.league)
                    .join(SavedPick, SavedPick.match_id == Match.id)
                    .filter(
                        SavedPick.result.is_(None),
                        Match.league.isnot(None),
                    )
                    .distinct()
                    .all()
                )
                _pending_leagues = {r[0] for r in _pending_rows if r[0]}
        except Exception:
            pass

        _important = _today_leagues | _pending_leagues
        _priority = [l for l in leagues if l in _important]
        _rest = [l for l in leagues if l not in _important]
        # AC1: extend with DB-derived leagues not in static config (e.g. added mid-run by API-Football)
        _ordered_leagues = self._merge_flashscore_targets(_priority + _rest, _today_leagues | _pending_leagues)
        if _priority:
            logger.info(
                f"Prioritized {len(_priority)} leagues (fixtures/pending picks): "
                f"{', '.join(_priority)}"
            )

        if not skip_flashscore_results:
            try:
                _results_deadline = _timer.monotonic() + _RESULTS_BUDGET_S
                for league in _ordered_leagues:
                    if _timer.monotonic() > _results_deadline:
                        logger.warning("Flashscore results: time budget exhausted, skipping remaining leagues")
                        break
                    if league in _recently_scraped:
                        continue
                    try:
                        await asyncio.wait_for(
                            self.scraper.scrape_league_results(league, skip_stats=True),
                            timeout=60,
                        )
                        self._mark_league_scraped(league)
                    except asyncio.TimeoutError:
                        logger.warning(f"Flashscore results timeout for {league}, continuing")
                        try:
                            self.scraper.close_driver()  # reset Chrome for next league
                        except Exception:
                            pass
                    except Exception as e:
                        logger.debug(f"Flashscore results error for {league}: {e}")
                logger.info("Flashscore results update complete")
            except Exception as e:
                logger.error(f"Flashscore results update failed: {e}")
            finally:
                try:
                    self.scraper.close_driver()
                except Exception:
                    pass

        # Fixtures (today's upcoming matches) — only scrape leagues that have
        # today's fixtures OR are priority (pending picks).  Skipping leagues
        # with 0 fixtures avoids ~5-7s per wasted page load × 20+ leagues.
        _fs_skip = set(self.config.get("scraping.flashscore_skip_leagues", []))
        _fs_skip_fixtures_only = set(
            self.config.get("scraping.flashscore_skip_fixtures_leagues", [])
        )
        _fs_skip_fixtures = _fs_skip | _fs_skip_fixtures_only
        # STAGE 19. This used to read `if l in _important`, which is CIRCULAR:
        # `_important` is `_today_leagues | _pending_leagues`, and
        # `_today_leagues` can only be populated by a fixture scrape. A league
        # therefore qualified for fixture scraping only if it was ALREADY known
        # to have fixtures — so once discovery stopped, the set could only
        # shrink, and it did: 12 leagues on 2026-08-10, 3 on 2026-08-26.
        #
        # MEASURED 2026-08-27: `_today_leagues` was EMPTY and `_important` held
        # exactly {europe/champions-league, portugal/primeira-liga} — both from
        # unsettled picks. `spain/laliga` was NOT in it, on a day it has two
        # fixtures, so it would not have been attempted at all.
        #
        # `_ordered_leagues` is already `_priority + _rest`, so the important
        # leagues are still scraped FIRST. The `_FIXTURES_BUDGET_S` deadline
        # below already bounds the work — the same guard the results loop
        # relies on, which has always iterated every league. This makes the two
        # paths symmetric instead of one silently narrower than the other.
        _fixture_leagues = [
            l for l in _ordered_leagues
            if l not in _fs_skip_fixtures
        ]
        _skipped_fixture_leagues = len(_ordered_leagues) - len(_fixture_leagues)
        if _fs_skip_fixtures:
            logger.info(
                f"Flashscore fixtures: skipping {sorted(_fs_skip_fixtures)} "
                f"(flashscore_skip_leagues + flashscore_skip_fixtures_leagues)"
            )
        if _skipped_fixture_leagues:
            logger.info(
                f"Fixtures: scraping {len(_fixture_leagues)} leagues with fixtures/pending, "
                f"skipping {_skipped_fixture_leagues} without"
            )
        _league_fixture_results: dict = {}
        try:
            _fixtures_deadline = _timer.monotonic() + _FIXTURES_BUDGET_S
            for league in _fixture_leagues:
                if _timer.monotonic() > _fixtures_deadline:
                    logger.warning("Flashscore fixtures: time budget exhausted, skipping remaining leagues")
                    break
                try:
                    result = await asyncio.wait_for(
                        self.scraper.scrape_league_fixtures(league), timeout=90,
                    )
                    if result is not None:
                        _league_fixture_results[league] = result
                except asyncio.TimeoutError:
                    logger.warning(f"Flashscore fixture timeout for {league}, continuing")
                    try:
                        self.scraper.close_driver()  # reset Chrome for next league
                    except Exception:
                        pass
                except Exception as e:
                    logger.debug(f"Flashscore fixture error for {league}: {e}")
            logger.info("Flashscore fixtures update complete")
        except Exception as e:
            logger.error(f"Flashscore fixtures update failed: {e}")
        finally:
            try:
                self.scraper.close_driver()
            except Exception:
                pass

        try:
            await self._check_empty_fixture_leagues(_league_fixture_results, _fixture_leagues)
        except Exception as e:
            logger.warning(f"Empty-league Telegram alert failed (non-fatal): {e}")

        # 2b. API-Football (fixtures, xG, advanced stats, odds).
        # Before spending quota: flag today's fixtures that CANNOT be analyzed
        # (non-national league + a team with zero completed matches — the exact
        # class analyze_fixture skips). Odds + injuries skip them, preserving
        # budget for the coverage backfill that would actually fix those teams.
        # (2026-07-09: 23/26 unanalyzable qualifying fixtures ate ~95 requests
        # and left the backfill a budget of 2.) Fixtures created seconds later
        # inside update() aren't flagged — fixtures normally exist a day ahead.
        try:
            self.apifootball.skip_analysis_match_ids = self._unanalyzable_today()
        except Exception as _sk_e:
            logger.debug(f"skip-set computation failed (non-fatal): {_sk_e}")
            self.apifootball.skip_analysis_match_ids = set()
        try:
            await asyncio.wait_for(self.apifootball.update(), timeout=1080)  # 18 min cap
            logger.info("API-Football update complete")
        except asyncio.TimeoutError:
            logger.warning("API-Football update timed out after 10 minutes")
        except Exception as e:
            logger.error(f"API-Football update failed: {e}")


        if getattr(self.apifootball, "_account_suspended", False):
            try:
                await self.telegram.send_alert(
                    "🚨 API-Football unavailable ("
                    + getattr(self.apifootball, "_unavailable_category",
                              "found earlier in this run")
                    + ") — fixtures, xG, odds, and injury "
                    "data are unavailable. Check account at dashboard.api-football.com"
                )
            except Exception as _tg_err:
                logger.warning(f"Failed to send API suspension Telegram alert: {_tg_err}")
        elif getattr(self.apifootball, "_xg_all_failed", False):
            try:
                await self.telegram.send_alert(
                    "⚠️ xG backfill: all API-Football stats requests failed this run. "
                    "xG features will use zero values until next successful run."
                )
            except Exception as _tg_err:
                logger.warning(f"Failed to send xG failure Telegram alert: {_tg_err}")

        # 2c. The Odds API — supplemental odds for leagues with today's fixtures.
        # Free tier: 500 credits/month (~1 credit/league call). Only calls leagues
        # that actually have fixtures today to minimise credit burn.

        # Warn BEFORE the update if last-known credits are already low — this way
        # operators see the alert even if today's update exhausts the last few credits.
        from src.scrapers.theodds_scraper import _load_persisted_credits, _CREDITS_LOW_THRESHOLD
        _pre_credits = _load_persisted_credits()
        if _pre_credits is not None and _pre_credits < _CREDITS_LOW_THRESHOLD:
            _pre_warn = (
                f"⚠️ TheOddsAPI credits low (from last run): {_pre_credits} remaining. "
                f"Odds coverage will degrade when quota is exhausted."
            )
            logger.warning(_pre_warn)
            try:
                await self.telegram.send_alert(_pre_warn)
            except Exception:
                pass

        try:
            theodds_written = await asyncio.wait_for(self.theodds.update(), timeout=300)
            logger.info(f"The Odds API update complete: {theodds_written} odds rows written")
            _remaining = getattr(self.theodds, "_remaining_requests", None)
            if _remaining is not None and _remaining < _CREDITS_LOW_THRESHOLD:
                _warn_msg = (
                    f"⚠️ TheOddsAPI credits low: {_remaining} remaining this month. "
                    f"Odds coverage will degrade when quota is exhausted."
                )
                logger.warning(_warn_msg)
                # Avoid double-alerting if pre-update warning already fired for same count
                if _pre_credits is None or abs(_remaining - _pre_credits) > 5:
                    try:
                        await self.telegram.send_alert(_warn_msg)
                    except Exception as _tg_err:
                        logger.warning(f"Failed to send TheOddsAPI credit warning: {_tg_err}")
        except asyncio.TimeoutError:
            logger.warning("The Odds API update timed out after 5 minutes")
        except Exception as e:
            logger.warning(f"The Odds API update failed (non-critical): {e}")

        # 2d. Flashscore per-match stats enrichment — DISABLED.
        # API-Football (BUDGET_XG=30) is the primary stats source now and covers
        # shots/possession/xG via fast API calls (~0.5s/match). Flashscore browser
        # scraping (~12s/match) is unreliable due to Cloudflare blocking in CI.
        self.scraper.close_driver()

        # 4. Injury data: the producer was DELETED in Stage 40 (2026-12-02).
        #    API-Football, its only source, has been suspended since
        #    2026-11-29, and since Stage 36 nothing that selects reads it.

        # 5. Fit/update prediction models
        try:
            self.predictor.fit()
            self.feature_engineer.elo_ratings = self.predictor.elo.ratings
            logger.info("Models fitted")
        except Exception as e:
            logger.error(f"Model fitting failed: {e}")

        # 6a. Retrain ML models if stale.
        # When --skip-ml-retrain is passed (CI), defer to a dedicated --train step
        # with its own timeout so scraping + training don't compete for time.
        try:
            max_age = self.config.get("models.ml_retrain_days", 3)
            if self._ml_models_stale(max_age_days=max_age):
                stale_info = getattr(self.predictor.ml_models, "trained_at", "never")
                if skip_ml_retrain:
                    logger.info(f"ML models stale (last trained: {stale_info}) — deferred to --train step")
                else:
                    logger.info(f"ML models stale (last trained: {stale_info}) — retraining")
                    await asyncio.wait_for(
                        self.train_ml_models(max_samples=2000),
                        timeout=720,  # 12 min cap
                    )
                    logger.info("ML models retrained")
            else:
                logger.info("ML models fresh — skipping retrain")
        except asyncio.TimeoutError:
            logger.warning("ML retrain timed out after 12 minutes — skipping")
        except Exception as e:
            logger.warning(f"ML retrain failed: {e}")

        # 6b. Targeted backfill for low-coverage teams in today's AND tomorrow's
        # fixtures. Tomorrow's fixtures already exist (created a day ahead), so
        # backfilling their teams today spreads the API quota across two days and
        # the data is ready when the fixture is actually analyzed — qualifying
        # rounds bring many unknown minnows at once (12 on 2026-07-08).
        try:
            _today = date.today()
            _start = datetime.combine(_today, datetime.min.time())
            _end = _start + timedelta(days=2)
            with self.db.get_session() as _sess:
                _fixtures = _sess.query(
                    Match.home_team_id, Match.away_team_id,
                ).filter(
                    Match.is_fixture == True,
                    Match.match_date >= _start,
                    Match.match_date < _end,
                ).all()
                _low_cov_team_ids = set()
                for _m in _fixtures:
                    cov = self.predictor.check_coverage(_m.home_team_id, _m.away_team_id)
                    if not cov["home_poisson"] or not cov["home_elo"]:
                        _low_cov_team_ids.add(_m.home_team_id)
                    if not cov["away_poisson"] or not cov["away_elo"]:
                        _low_cov_team_ids.add(_m.away_team_id)
            if _low_cov_team_ids:
                # 25-request cap: enough for ~8 team-seasons a day while leaving
                # plenty of the 100/day quota for odds + injuries + settlement.
                _backfill_budget = min(25, self.apifootball.remaining_budget())
                logger.info(
                    f"Found {len(_low_cov_team_ids)} low-coverage teams in today's/"
                    f"tomorrow's fixtures — triggering targeted backfill "
                    f"(budget: {_backfill_budget})"
                )
                if _backfill_budget > 0:
                    _budget_before = self.apifootball.remaining_budget()
                    _bf_seasons = self.config.get("models.backfill_seasons", (2022, 2023, 2024))
                    _bf_min = self.config.get("models.backfill_min_matches", 10)
                    await self.apifootball.backfill_team_history(
                        min_matches=_bf_min,
                        seasons=_bf_seasons,
                        max_budget=_backfill_budget,
                        min_remaining_budget=0,
                        target_team_ids=_low_cov_team_ids,
                    )
                    _reqs_used = _budget_before - self.apifootball.remaining_budget()
                    if _reqs_used > 0:
                        self.predictor.fit()
                        self.feature_engineer.elo_ratings = self.predictor.elo.ratings
                        logger.info(f"Models re-fitted after backfill ({_reqs_used} requests used)")
                    else:
                        logger.info("Backfill made no API calls — skipping re-fit")
        except Exception as e:
            logger.warning(f"Low-coverage backfill failed: {e}")

        # Invalidate the league baselines cache so the picks step uses the
        # freshly ingested historical data, not stats from before --update ran.
        try:
            self.feature_engineer.clear_league_cache()
        except Exception as _e:
            logger.debug(f"clear_league_cache failed: {_e}")

        # Stage 21 follow-up — UNPRICED is indistinguishable from UNWANTED.
        #
        # A fixture with no odds produces no pick, and so does a fixture nobody
        # wanted to bet: identical in every output the pipeline emits.
        #
        # PLACED LAST, AND THAT POSITION WAS EARNED. It first sat immediately
        # after `API-Football update complete`, which looked like "after the
        # odds path" and was not: on 2026-08-31 it alarmed on match 50969 at
        # 09:22:51 and 86 odds rows landed at 09:23:01 — false eleven seconds
        # later, on a fixture that went on to be picked. Odds arrive from
        # several paths (API-Football, TheOddsAPI, the low-coverage backfill),
        # so the only defensible position is after all of them.
        #
        # Self-calibrating against the fixture's OWN same-league same-day peers,
        # so there is no threshold and no maintained league list. Never raises.
        try:
            from src.data.coverage_checks import report_unpriced_fixtures
            _today = date.today()
            with self.db.get_session() as _cov_session:
                report_unpriced_fixtures(
                    _cov_session, _today, _today + timedelta(days=2))
        except Exception as _cov_e:
            # WARNING, not DEBUG. `report_unpriced_fixtures` already announces
            # its own failure ("CHECK DID NOT RUN"), but that line cannot be
            # emitted if the call never reached it — an import error or a
            # session failure lands here instead, and at DEBUG the run would
            # look clean while the check had not executed. A fallback must
            # record that it fired.
            logger.warning(
                f"UNPRICED FIXTURE CHECK DID NOT RUN — it raised before "
                f"reporting ({_cov_e}). This run has NO evidence either way "
                f"about unpriced fixtures. Not a clean result.")

        # ING-1 step 1: a fixture attributed to the wrong team row.
        #
        # RUN HERE, AFTER INGESTION AND BEFORE ANYTHING READS A FIXTURE AS
        # EVIDENCE. This is the only point in that chain where a fix is cheap —
        # once the identity-writing path has read a contaminated fixture, the
        # wrong id is stored, and clearing it returns the row to this state with
        # the evidence intact (CLR-1).
        try:
            from src.data.fixture_plausibility import (
                report_implausible_attributions)
            with self.db.get_session() as _plaus_session:
                report_implausible_attributions(_plaus_session)
        except Exception as _plaus_e:
            # Same reason as above: the check announces its own failure, but
            # only if the call reached it. A fallback must record that it fired.
            logger.warning(
                f"IMPLAUSIBLE ATTRIBUTION CHECK DID NOT RUN — it raised before "
                f"reporting ({_plaus_e}). This run has NO evidence either way "
                f"about fixture attribution. Not a clean result.")

        logger.info("Daily update cycle complete")

    def _unanalyzable_today(self) -> set:
        """Match IDs of today's fixtures that analysis will certainly skip.

        A non-national fixture is skipped by analyze_fixture when either team
        has NO historical data at all. Detecting that from the DB (zero
        completed matches for the team) is model-independent and cheap, so the
        odds/injury fetchers can avoid spending quota on those fixtures.
        National-team fixtures are never flagged (WC: every match analyzed).
        """
        from sqlalchemy import or_ as _or
        from src.models.poisson_model import NATIONAL_TEAM_LEAGUES
        _start = datetime.combine(date.today(), datetime.min.time())
        _end = _start + timedelta(days=1)
        skip: set = set()
        with self.db.get_session() as session:
            fixtures = session.query(
                Match.id, Match.league, Match.home_team_id, Match.away_team_id,
            ).filter(
                Match.is_fixture == True,  # noqa: E712
                Match.match_date >= _start,
                Match.match_date < _end,
            ).all()
            club = [m for m in fixtures if (m.league or "") not in NATIONAL_TEAM_LEAGUES]

            # One aggregate for every team, not one COUNT per team.
            #
            # The old loop issued a round trip per distinct team. Measured on
            # production: ~4.3 ms execution plus ~50 ms pooler latency each, so
            # at 100x volume (~26,400 teams) it was ~24 minutes of pure latency
            # inside a step budgeted 65 — to compute one boolean per fixture.
            # Grouping is O(1) round trips regardless of team count.
            team_ids = {tid for m in club
                        for tid in (m.home_team_id, m.away_team_id) if tid}
            counts: dict = {tid: 0 for tid in team_ids}
            if team_ids:
                from sqlalchemy import func as _func
                # Two grouped aggregates — home appearances and away appearances
                # — summed per team. A team is never both sides of one match, so
                # the sum is exactly `count(home = tid OR away = tid)`, which is
                # what the per-team query computed. Both use the same partial
                # indexes the old query did (ix_match_home/away_team_fixture_date).
                for column in (Match.home_team_id, Match.away_team_id):
                    for tid, n in session.query(
                        column, _func.count(Match.id),
                    ).filter(
                        Match.is_fixture == False,  # noqa: E712
                        Match.home_goals.isnot(None),
                        Match.training_exclusion_reason.is_(None),  # s5.3
                        id_in(session, column, team_ids),
                    ).group_by(column).all():
                        if tid in counts:
                            counts[tid] += n
            for m in club:
                if counts.get(m.home_team_id, 0) == 0 or counts.get(m.away_team_id, 0) == 0:
                    skip.add(m.id)
        if skip:
            logger.info(
                f"Flagged {len(skip)}/{len(fixtures)} of today's fixtures as "
                f"unanalyzable (zero-history team) — odds/injury quota will skip them"
            )
        return skip

    def _select_recommendations(self, predictions, odds_data, match_name,
                                context, *, home_team_name, away_team_name,
                                match_id, league, kickoff=None,
                                home_id=None, away_id=None):
        """`(recommendations, confident_mode)` for one fixture.

        Stage 31 Part E. ONE SWITCH, READ IN ONE PLACE.

        `betting.selection_mode: standard` (the default; an absent key means
        the same) returns `find_value_bets(...)` with the arguments it has
        always had, so the picks are byte-identical to the code before this
        method existed -- a test drives that equality.

        `confident_value` returns at most ONE pick: the leg with the highest
        BLENDED probability among those whose taken price is at least
        `betting.confident_value.min_price` and whose blended probability is
        at least `betting.confident_value.p_min`. An empty list is a valid
        answer and is not an error. The ensemble's own outputs are still
        computed by the caller and are recorded on the pick.

        The rule itself lives in `src.betting.confident_value`, which the
        backtest reads too. Nothing about it is implemented here.
        """
        from src.betting import confident_value as _cv
        if _cv.mode_of(self.config) != _cv.MODE_CONFIDENT_VALUE:
            return self.value_calculator.find_value_bets(
                predictions, odds_data, match_name, context,
                home_team_name=home_team_name, away_team_name=away_team_name,
                match_id=match_id, league=league,
            ), False

        rows = self._odds_rows_with_time(match_id, kickoff)
        if self._anchor_league(league):
            rows = list(rows) + self._oddspapi_anchor_rows(match_id, kickoff)
        sets, _refused = _cv.build_sets(rows)
        priced = _cv.slots(sets)
        # Poisson has an OPINION only on teams its fit has seen. The backtest
        # drops the source for an unseen team instead of taking the
        # league-average number `predict()` would return, and so does this.
        poisson_pred = predictions.get("poisson")
        known = getattr(getattr(getattr(self, "predictor", None), "poisson",
                                None), "_team_strengths", None)
        if known is not None and home_id is not None and away_id is not None \
                and (home_id not in known or away_id not in known):
            poisson_pred = None
        legs = _cv.legs_for_fixture(
            match_id, priced,
            {"elo": predictions.get("elo"), "poisson": poisson_pred},
            _cv.weights_from_config(self.config))
        rule = _cv.rule_from_config(self.config)
        chosen = _cv.select(legs, rule)

        ensemble = predictions.get("ensemble", {})
        recommendations = []
        for leg in chosen:
            market, market_key = _cv.PICKABLE[leg.selection]
            rec = self.value_calculator._build_pick(
                predictions, ensemble, context or {}, match_name, match_id,
                league, odds_data, market, leg.selection, leg.p, market_key,
                leg.taken, home_team_name=home_team_name,
                away_team_name=away_team_name)
            # Stage 48: the card's agreement line from EXACTLY the live
            # rule's model inputs, including its decision to drop Poisson for
            # a team its fit has not seen.
            if poisson_pred is None:
                _card = self.value_calculator.card_agreement_for(
                    predictions, market_key, leg.selection, poisson=None)
                rec.card_agreement = _card["card_agreement"]
                rec.card_models_for = _card["card_models_for"]
            # What the RULE saw, kept beside what the ensemble said: the
            # anchor's fair probability and book count that priced the leg,
            # and the ensemble's own probability for the same selection.
            rec.market_probability = round(leg.fair, 4)
            rec.market_books = leg.books
            # Stage 51 step 4, the COMPOSITION RECORD: which provider anchored
            # the probability and which providers' books made the taken price.
            # An `oddspapi` anchor also marks the taken price as the INTERNAL
            # measurement price: the card and the settlement never show it.
            rec.anchor_source = leg.feed or None
            rec.taken_source = "+".join(leg.providers) or None
            if leg.feed in _cv.FALLBACK_FEEDS:
                # `probability * odds`: beside the confidence it IS the price
                rec.contrarian_value = 0.0
            _ens = ensemble.get(market_key)
            rec.reasoning = (
                f"[confident_value] blended p={leg.p:.3f} at taken "
                f"{leg.taken:.2f}; anchor fair {leg.fair:.3f} "
                f"({leg.books} books, {leg.feed}); agreement="
                f"{'yes' if leg.agree else 'no'}; ensemble p="
                + (f"{_ens:.3f}" if isinstance(_ens, (int, float)) else "n/a")
                + ". " + (rec.reasoning or ""))
            if leg.feed in _cv.FALLBACK_FEEDS:
                # The picks step PRINTS the reasoning and the log is public:
                # an OddsPapi-anchored pick's names no price and no figure
                # computed from one, so `_build_pick`'s own text goes too.
                rec.reasoning = (
                    f"[confident_value] blended p={leg.p:.3f}; anchored on "
                    f"{leg.feed} (price internal, at or above the "
                    f"{rule.lo:.2f} floor); agreement="
                    f"{'yes' if leg.agree else 'no'}")
            recommendations.append(rec)
        logger.info(
            f"confident_value: {match_name} -> {len(legs)} pickable leg(s), "
            f"{len(recommendations)} pick(s) at price>={rule.lo:.2f}, "
            f"p>={rule.p_min:.2f}")
        return recommendations, True

    def _odds_rows_with_time(self, match_id: int, kickoff=None) -> list:
        """`(bookmaker, market_type, selection, odds_value, timestamp)` for a
        fixture, PRE-KICKOFF rows only.

        Read only by the `confident_value` mode, which needs the timestamp to
        tell one snapshot from two; the standard path never calls this, so it
        costs the default mode no query. A row with no timestamp is dropped:
        a price that cannot be placed in a snapshot cannot be compared with
        the anchor.
        """
        with self.db.get_session() as session:
            rows = session.query(
                Odds.bookmaker, Odds.market_type, Odds.selection,
                Odds.odds_value, Odds.timestamp,
            ).filter_by(match_id=match_id).all()
        return [(r.bookmaker, r.market_type, r.selection, r.odds_value,
                 r.timestamp) for r in rows
                if r.timestamp is not None
                and (kickoff is None or r.timestamp < kickoff)]

    def _anchor_league(self, league) -> bool:
        """The league is anchored on OddsPapi when no other feed prices it.
        Only under the `confident_value` mode, the one rule that has an
        anchor."""
        if not league or self.config.get(
                "betting.selection_mode", None) != "confident_value":
            return False
        return league in set(self.config.get(
            "betting.confident_value.oddspapi_anchor_leagues", []) or [])

    #: s5.25 (Stage 51 step 3). The OddsPapi pull runs BEFORE the picks step
    #: and writes `oddspapi_probe`; its 1X2 Pinnacle rows reach the rule here,
    #: under this bookmaker name, for the anchor leagues only.
    ODDSPAPI_BOOKMAKER = "OddsPapi-pinnacle"
    #: A named newline (heredoc-proof), as telegram_bot.NL.
    NL_SUMMARY = chr(10)
    _OP_SELECTION = {"home": "Home", "draw": "Draw", "away": "Away"}
    #: A pull older than this before kickoff is not today's price.
    OP_MAX_AGE = timedelta(hours=24)

    def _split_priced(self, fixture_ids: List[int]):
        """`(priced ids, how many only OddsPapi prices, the league of each
        unpriced fixture)`, the order of `fixture_ids` kept. Priced means a
        real bookmaker row in `odds` (Flashscore's display odds do not
        count) or, in an OddsPapi-anchored league, the day's OddsPapi 1X2
        set."""
        priced, oddspapi_only, unpriced = [], 0, []
        with self.db.get_session() as session:
            for fid in fixture_ids:
                if session.query(Odds).filter(
                        Odds.match_id == fid,
                        Odds.bookmaker != "Flashscore").count() > 0:
                    priced.append(fid)
                    continue
                m = session.query(Match.league, Match.match_date).filter(
                    Match.id == fid).first()
                league, kickoff = (m[0], m[1]) if m else (None, None)
                if self._anchor_league(league) and \
                        self._oddspapi_anchor_rows(fid, kickoff):
                    priced.append(fid)
                    oddspapi_only += 1
                else:
                    unpriced.append(league)
        return priced, oddspapi_only, unpriced

    def price_source_states(self, day) -> Optional[str]:
        """`"oddspapi=OK"` or `"oddspapi=DEGRADED:<why>"` for the day, or None
        when no league is anchored on OddsPapi. A DEGRADED pull leaves those
        leagues unpriced for the day; it is written to the run summary and to
        `pick_runs.price_sources`, and it never fails the run. Never raises."""
        leagues = self.config.get(
            "betting.confident_value.oddspapi_anchor_leagues", []) or []
        if not leagues:
            return None
        try:
            from src.data.models import OddsPapiProbeRun
            with self.db.get_session() as session:
                row = session.query(OddsPapiProbeRun.state).filter(
                    OddsPapiProbeRun.probe_day == day).order_by(
                    OddsPapiProbeRun.recorded_at.desc(),
                    OddsPapiProbeRun.id.desc()).first()
            state = row[0] if row else "NO_PULL"
        except Exception as exc:                      # noqa: BLE001
            state = f"UNREADABLE_{type(exc).__name__}"
        out = "oddspapi=OK" if state == "OK" else f"oddspapi=DEGRADED:{state}"
        if state != "OK":
            logger.warning(f"OddsPapi pull {state}: the {len(leagues)} anchor "
                           f"league(s) are UNPRICED today; the card is "
                           f"unaffected otherwise")
            import os as _os
            path = _os.environ.get("GITHUB_STEP_SUMMARY")
            if path:
                try:
                    with open(path, "a", encoding="utf-8") as fh:
                        fh.write(self.NL_SUMMARY + f"**OddsPapi DEGRADED ({state})** -- the "
                                 f"{len(leagues)} OddsPapi-anchored league(s) "
                                 f"are unpriced today. Not a failed run."
                                 + self.NL_SUMMARY)
                except OSError:
                    pass
        return out

    def _oddspapi_anchor_rows(self, match_id: int, kickoff=None) -> list:
        """OddsPapi's Pinnacle 1X2 set for a fixture, as odds-shaped rows.

        From the LATEST pull before kickoff only, and within `OP_MAX_AGE` of
        it: one OddsPapi fixture, one fetch, all three legs active. A leg the
        latest pull shows suspended makes the fixture unpriced; an older
        pull's price never stands in for it. Never raises: an unreadable
        table means the league is unpriced today, which is the degraded
        state, not a failed run."""
        try:
            from src.data.models import OddsPapiProbe
            with self.db.get_session() as session:
                q = session.query(
                    OddsPapiProbe.outcome, OddsPapiProbe.price,
                    OddsPapiProbe.fetched_at, OddsPapiProbe.op_fixture_id,
                    OddsPapiProbe.bookmaker_active,
                ).filter(OddsPapiProbe.match_id == match_id,
                         OddsPapiProbe.market == "1x2")
                if kickoff is not None:
                    q = q.filter(OddsPapiProbe.fetched_at < kickoff,
                                 OddsPapiProbe.fetched_at
                                 >= kickoff - self.OP_MAX_AGE)
                rows = q.order_by(OddsPapiProbe.fetched_at.asc(),
                                  OddsPapiProbe.id.asc()).all()
        except Exception as exc:                      # noqa: BLE001
            logger.warning(f"OddsPapi anchor rows unreadable for match "
                           f"{match_id}: {type(exc).__name__}")
            return []
        if not rows:
            return []
        last_at, op_fixture = rows[-1][2], rows[-1][3]
        one_pull = timedelta(seconds=120)      # confident_value's snapshot
        legs = {}
        for outcome, price, at, fixture, active in rows:
            sel = self._OP_SELECTION.get(outcome)
            if (sel and fixture == op_fixture and last_at - at <= one_pull
                    and active and price and price > 1.0):
                legs[sel] = (float(price), at)
        if len(legs) != 3:
            return []
        return [(self.ODDSPAPI_BOOKMAKER, "1X2", sel, pr, at)
                for sel, (pr, at) in sorted(legs.items())]

    def _recommendations_for_fixture(self, predictions, odds_data, match_name,
                                     context, *, home_team_name,
                                     away_team_name, match_id, league,
                                     kickoff, home_id, away_id,
                                     coverage_score, low_coverage):
        """`(recommendations, confident_mode)` for one analysed fixture.

        Stage 32 Part A. Everything `analyze_fixture` does to turn
        predictions into picks, in one place, so the two promises the
        operator asked for are DRIVEN rather than read off the source:

          * `confident_value` makes NO forced pick. A fixture where nothing
            clears the price and the probability floor gets no pick; refilling
            it would put back exactly the picks the rule declined.
          * `confident_value` does NOT apply `excluded_markets`. The rule was
            backtested without it, so it runs without it.

        Under `standard` this is `find_value_bets` and then, if that found
        nothing, the forced pick -- byte for byte what it was.
        """
        recommendations, confident = self._select_recommendations(
            predictions, odds_data, match_name, context,
            home_team_name=home_team_name, away_team_name=away_team_name,
            match_id=match_id, league=league, kickoff=kickoff,
            home_id=home_id, away_id=away_id,
        )
        if not recommendations and not confident:
            best = self._forced_pick(
                predictions, odds_data, match_name, context,
                home_team_name=home_team_name, away_team_name=away_team_name,
                match_id=match_id, league=league,
                coverage_score=coverage_score, low_coverage=low_coverage)
            if best:
                recommendations = [best]
        if confident:
            # Stage 32 Part B: THE STANDARD RULE KEEPS BEING COMPUTED. Its
            # candidates for this fixture -- `find_value_bets`, then the
            # forced pick if that found nothing, exactly as `standard` would
            # -- are stashed for `_save_standard_shadow`, which stores the
            # top one in `shadow_picks`. NEVER returned, saved as a pick or
            # sent: `recommendations` above is the only thing the caller
            # gets. Failure here must not cost the real pick, so it is caught.
            try:
                # s5.25: a fixture ONLY OddsPapi prices has no bookmaker row,
                # so the standard rule has nothing to price it with and would
                # fall back to ESTIMATED odds. Until s5.25 the pre-filter kept
                # such fixtures from it; it still never sees them.
                if self._anchor_league(league) and not any(
                        o.get("bookmaker") not in (None, "", "Flashscore")
                        for o in (odds_data or [])):
                    return recommendations, confident
                shadow = self.value_calculator.find_value_bets(
                    predictions, odds_data, match_name, context,
                    home_team_name=home_team_name,
                    away_team_name=away_team_name,
                    match_id=match_id, league=league,
                )
                if not shadow:
                    best = self._forced_pick(
                        predictions, odds_data, match_name, context,
                        home_team_name=home_team_name,
                        away_team_name=away_team_name,
                        match_id=match_id, league=league,
                        coverage_score=coverage_score,
                        low_coverage=low_coverage, shadow=True)
                    shadow = [best] if best else []
                if not hasattr(self, "_standard_shadow"):
                    self._standard_shadow = {}
                self._standard_shadow[match_id] = list(shadow)
            except Exception as _sh_e:                # noqa: BLE001
                logger.warning(
                    f"standard-rule shadow not computed for {match_name}: "
                    f"{_sh_e}")
        return recommendations, confident

    def _forced_pick(self, predictions, odds_data, match_name, context, *,
                     home_team_name, away_team_name, match_id, league,
                     coverage_score, low_coverage, shadow=False):
        """The STANDARD rule's forced pick for a fixture with no value bet,
        or None. Extracted VERBATIM from `analyze_fixture` (Stage 32 Part A)
        so that "flag on -> zero forced picks" can be driven rather than read
        off the source; the caller decides whether a forced pick is allowed.

        When a fixture produces no value bet, still save the single best
        bettable selection so the match gets a tracked pick -- for two fixture
        classes:
          1. National-team competitions (WC): EVERY match gets a pick
             (betting.wc_pick_every_match).
          2. Club fixtures where the model actually KNOWS the teams --
             coverage >= betting.club_pick_min_coverage (default 0.75; 0
             disables). Prevents whole no-pick days (2026-07-08: 7 qualifying
             fixtures, 0 picks) without betting blind on minnows the model has
             never seen.
        """
        from src.models.poisson_model import NATIONAL_TEAM_LEAGUES
        _is_national = league in NATIONAL_TEAM_LEAGUES
        if not self._should_force_pick(league, coverage_score):
            return None
        # On low-coverage WC fixtures the model is essentially blind, so let
        # the MARKET pick the favourite (maximise win rate) instead of chasing
        # the model's noisy EV.
        # Club forced-pick quality floors. Both are outcome-derived gates
        # fitted on 41 settled picks; neither survived walk-forward validation
        # (club_pick_min_ev's excluded cohort returned +4.3% in the holdout and
        # the gate cost 1.95pp of overall holdout ROI; club_pick_min_blend cost
        # 0.46pp). They are declared in gate_registry and default to OFF -- set
        # betting.gates.* to re-enable. WC pick-every-match was never floored.
        _blend_floor = 0.0
        if not _is_national and _gate_enabled(self.config, "club_pick_min_blend"):
            _blend_floor = float(
                self.config.get("betting.club_pick_min_blend", 0.55) or 0)
        _ev_floor = None
        if not _is_national and _gate_enabled(self.config, "club_pick_min_ev"):
            _ev_cfg = self.config.get("betting.club_pick_min_ev", -0.05)
            _ev_floor = None if _ev_cfg is None else float(_ev_cfg)
        best = self.value_calculator.find_best_bet(
            predictions, odds_data, match_name, context,
            home_team_name=home_team_name, away_team_name=away_team_name,
            match_id=match_id, league=league,
            prefer_market=bool(low_coverage),
            min_blend_prob=_blend_floor,
            min_forced_ev=_ev_floor,
        )
        if best:
            best.is_forced = True  # one-per-match guard in _save_picks
            _basis = "market favourite (thin data)" if low_coverage else "model EV"
            _kind = ("WC pick-every-match" if _is_national
                     else f"Club pick (coverage {coverage_score:.0%})")
            if shadow:
                _kind = "[standard-rule shadow, NOT a pick] " + _kind
            logger.info(
                f"{_kind}: {match_name} → {best.selection} "
                f"@ {best.odds:.2f} (EV {best.expected_value:+.1%}, "
                f"conf {best.confidence:.0%}; {_basis})"
            )
        return best

    def _should_force_pick(self, league: str, coverage_score: float) -> bool:
        """Whether a fixture with NO value pick still gets a forced tracked pick.

        National-team competitions (WC): every match, per betting.wc_pick_every_match.
        Club fixtures: only when the model has decent data on both teams —
        coverage_score >= betting.club_pick_min_coverage (0 disables). Keeps
        well-known matchups from producing empty days while minnows the model
        has never seen stay no-bet.
        """
        from src.models.poisson_model import NATIONAL_TEAM_LEAGUES
        if league in NATIONAL_TEAM_LEAGUES:
            return bool(self.config.get("betting.wc_pick_every_match", True))
        try:
            min_cov = float(self.config.get("betting.club_pick_min_coverage", 0.75) or 0)
        except (TypeError, ValueError):
            return False
        return min_cov > 0 and coverage_score >= min_cov

    async def analyze_fixture(self, match_id: int) -> MatchAnalysis:
        """Run complete analysis on a single fixture.

        Args:
            match_id: Match database ID

        Returns:
            MatchAnalysis with predictions and recommendations
        """
        if not hasattr(self, "_analysis_cache"):
            self._analysis_cache = {}
        cached = self._analysis_cache.get(match_id)
        if cached is not None:
            return cached
        logger.info(f"Analyzing match {match_id}")

        with self.db.get_session() as session:
            match = session.get(Match, match_id)
            if not match:
                raise ValueError(f"Match {match_id} not found")

            home_team = session.get(Team, match.home_team_id)
            away_team = session.get(Team, match.away_team_id)
            home_team_name = home_team.name
            away_team_name = away_team.name
            match_name = f"{home_team_name} vs {away_team_name}"
            match_date = match.match_date
            league = match.league or ""
            home_id = match.home_team_id
            away_id = match.away_team_id

            # Odds: prefer the preload cache. get_daily_picks calls
            # preload_batch with exactly these fixture ids immediately before
            # analysing them, so re-querying here re-downloaded every odds row
            # for every fixture a second time in the same process. The cached
            # rows come from the same columns of the same table, so the dicts
            # below are identical either way.
            _cached_odds = (
                (self.feature_engineer._preload_cache or {}).get("odds", {})
                if getattr(self, "feature_engineer", None) else {}
            )
            if match_id in _cached_odds:
                odds_data = [
                    {
                        "market_type": o["market_type"],
                        "selection": o["selection"],
                        "odds_value": o["odds_value"],
                        "bookmaker": o["bookmaker"],
                        "opening_odds": o["opening_odds"],
                    }
                    for o in _cached_odds[match_id]
                ]
            else:
                odds_records = session.query(
                    Odds.market_type, Odds.selection, Odds.odds_value,
                    Odds.bookmaker, Odds.opening_odds,
                ).filter_by(match_id=match_id).all()
                odds_data = [
                    {
                        "market_type": o.market_type,
                        "selection": o.selection,
                        "odds_value": o.odds_value,
                        "bookmaker": o.bookmaker,
                        "opening_odds": o.opening_odds,
                    }
                    for o in odds_records
                ]

        # Coverage gate — skip fixtures where at least one team has no data
        # from any model (no Poisson strengths AND no Elo rating).
        # score-based check (< 0.50) was an edge case: two teams with only Elo
        # ratings scored exactly 0.50 and slipped through despite 0% historical data.
        #
        # EXCEPTION — national-team competitions (WC): a pick and a briefing must
        # exist for EVERY match. The Poisson/Elo models degrade gracefully for
        # unknown teams (league-average regression / default rating), so we
        # proceed with bland predictions, flag them as low-coverage, and let the
        # briefing LLM's web research carry the final decision.
        coverage = self.predictor.check_coverage(home_id, away_id)
        home_has_data = coverage["home_poisson"] or coverage["home_elo"]
        away_has_data = coverage["away_poisson"] or coverage["away_elo"]
        low_coverage = not home_has_data or not away_has_data
        from src.models.poisson_model import NATIONAL_TEAM_LEAGUES
        if low_coverage:
            missing = []
            if not home_has_data:
                missing.append("home")
            if not away_has_data:
                missing.append("away")
            if league not in NATIONAL_TEAM_LEAGUES:
                logger.info(
                    f"Skipping {match_name}: no historical data for {'/'.join(missing)} team "
                    f"(coverage {coverage['score']:.0%})"
                )
                return MatchAnalysis(
                    match_id=match_id, match_name=match_name, match_date=match_date,
                    league=league, features={}, predictions={}, recommendations=[],
                    injury_report={},
                )
            logger.warning(
                f"Low coverage for {match_name} ({'/'.join(missing)} team, "
                f"{coverage['score']:.0%}) — proceeding anyway (WC: every match "
                f"gets a pick + briefing; model output flagged as weak prior)"
            )
        elif league not in NATIONAL_TEAM_LEAGUES and coverage["score"] < 0.5:
            # Both teams have SOME history but it's thin/stale (e.g. a club league
            # just resumed after the WC pause) — predictions regress to the mean,
            # so selections rarely clear the confidence floor and the league
            # produces few/no picks. Surface it so the thinness is visible rather
            # than hiding inside per-match value rejections. Self-heals as results
            # accumulate; a one-off --backfill-history speeds it up.
            logger.warning(
                f"Thin model coverage for {match_name} (league {league}, "
                f"score {coverage['score']:.0%}) — predictions will be low-"
                f"confidence until the league accumulates more results"
            )

        # Generate features
        features = await self.feature_engineer.create_features(match_id)
        if low_coverage:
            features["model_low_coverage"] = 1
        feature_vector = self.feature_engineer.create_feature_vector(features)
        feature_names = self.feature_engineer.get_feature_names(features)

        # Get predictions
        predictions = self.predictor.predict(home_id, away_id, feature_vector,
                                             feature_names=feature_names,
                                             league=league)

        # The injury report's producer was deleted in Stage 40; the field
        # stays on MatchAnalysis, empty, as on the zero-coverage path.
        injury_report = {}

        # Build context for reasoning
        context = self._build_context(features, injury_report)
        # Expose pick-level calibration factors so value_calculator can raise the EV
        # floor for markets that systematically overestimate goal probability.
        if hasattr(self.predictor, "pick_calibration") and self.predictor.pick_calibration:
            context["pick_calibration"] = self.predictor.pick_calibration

        # The selection, in ONE method a test can drive (Stage 32 Part A):
        # the mode decides the rule, and only the STANDARD rule may force a
        # pick onto a fixture with none. See `_recommendations_for_fixture`.
        recommendations, _confident = self._recommendations_for_fixture(
            predictions, odds_data, match_name, context,
            home_team_name=home_team_name, away_team_name=away_team_name,
            match_id=match_id, league=league, kickoff=match_date,
            home_id=home_id, away_id=away_id,
            coverage_score=coverage["score"], low_coverage=low_coverage)

        for rec in recommendations:
            rec.match_date = match_date

        result = MatchAnalysis(
            match_id=match_id,
            match_name=match_name,
            match_date=match_date,
            league=league,
            features=features,
            predictions=predictions,
            recommendations=recommendations,
            injury_report=injury_report,
        )
        self._analysis_cache[match_id] = result
        return result

    def _merge_flashscore_targets(self, static_leagues: list, db_leagues: set) -> list:
        """Return static config leagues extended with any DB-derived leagues not already listed.

        Static list order is preserved (AC4). New leagues are appended alphabetically.
        """
        static_set = set(static_leagues)
        extras = sorted(slug for slug in db_leagues if slug not in static_set)
        for slug in extras:
            logger.info(f"Added dynamic Flashscore target: {slug} (fixtures/pending picks, not in static config)")
        return list(static_leagues) + extras

    async def _check_empty_fixture_leagues(
        self, league_results: dict, attempted_leagues: list = None
    ) -> None:
        """Warn when tier-1 leagues return 0 fixtures or timed out during scraping.

        For major leagues (PL, Bundesliga, La Liga, Serie A, Ligue 1) a zero-fixture
        result is almost always a scraper failure rather than a genuine rest day, so we:
        - Log a WARNING (not INFO)
        - Check the DB for already-stored fixtures for that league today
        - Send a Telegram alert so operators know picks may be incomplete
        """
        _TIER1 = {
            "england/premier-league", "germany/bundesliga", "spain/laliga",
            "italy/serie-a", "france/ligue-1", "netherlands/eredivisie",
            "portugal/primeira-liga", "turkey/super-lig",
        }
        off_season = set(self.config.get("scraping.off_season_leagues", []))
        today_start = datetime.combine(date.today(), datetime.min.time())
        today_end = today_start + timedelta(days=1)

        # Leagues that were attempted but not in results at all (timed out)
        attempted = set(attempted_leagues or [])
        timed_out = attempted - set(league_results.keys())

        # Leagues that returned 0 fixtures (scrape completed but empty)
        zero_result = {
            league for league, fixtures in league_results.items()
            if len(fixtures) == 0 and league not in off_season
        }

        problem_leagues = (timed_out | zero_result) - off_season
        if not problem_leagues:
            return

        tier1_problems = problem_leagues & _TIER1
        non_tier1 = problem_leagues - _TIER1

        if non_tier1:
            logger.info(f"Flashscore: 0 fixtures / timeout for: {', '.join(sorted(non_tier1))}")

        if not tier1_problems:
            return

        # For tier-1 problems: check how many fixtures exist in DB for today
        db_counts = {}
        try:
            with self.db.get_session() as session:
                for league in tier1_problems:
                    n = session.query(Match).filter(
                        Match.league == league,
                        Match.is_fixture == True,
                        Match.match_date >= today_start,
                        Match.match_date < today_end,
                    ).count()
                    db_counts[league] = n
        except Exception:
            pass

        # Separate true scraping failures (DB has fixtures but Flashscore missed them)
        # from no-match days (both Flashscore AND DB return 0 — not a failure).
        # Timeouts are always failures regardless of DB count.
        true_failures = []   # needs Telegram alert
        no_match_days = []   # just log INFO, no alert spam

        for league in sorted(tier1_problems):
            db_n = db_counts.get(league, 0)
            if league in timed_out:
                reason = "timeout"
                true_failures.append((league, reason, db_n))
                logger.warning(
                    f"Flashscore tier-1 timeout for {league} "
                    f"— {db_n} fixtures in DB from API-Football"
                )
            elif db_n > 0:
                reason = "0 fixtures returned"
                true_failures.append((league, reason, db_n))
                logger.warning(
                    f"Flashscore tier-1 failure for {league}: 0 fixtures returned "
                    f"— {db_n} fixtures already in DB from API-Football"
                )
            else:
                no_match_days.append(league)
                logger.info(
                    f"Flashscore: 0 fixtures for tier-1 league {league} "
                    f"— no matches scheduled today (DB also empty)"
                )

        if no_match_days:
            logger.info(
                f"Flashscore: no matches today for {len(no_match_days)} tier-1 league(s): "
                + ", ".join(no_match_days)
            )

        if not true_failures:
            return  # all zeros were genuine no-match days, no alert needed

        reasons = [
            f"  • {lg}: {reason} ({db_n} fixtures in DB for today)"
            for lg, reason, db_n in true_failures
        ]
        alert = (
            f"⚠️ Flashscore scrape failed for {len(true_failures)} tier-1 league(s):\n"
            + "\n".join(reasons)
            + "\nPicks may be missing venue/referee enrichment; API-Football fixtures used as fallback."
        )
        try:
            await self.telegram.send_alert(alert)
        except Exception as _te:
            logger.warning(f"Could not send tier-1 fixture failure alert: {_te}")

    async def get_daily_picks(self, target_date: date = None,
                              max_picks_per_match: int = None,
                              leagues: List[str] = None,
                              force: bool = False,
                              shard: int = None,
                              shards: int = None) -> List[BetRecommendation]:
        """Get high-confidence value betting picks for a specific date.

        EV and confidence thresholds are read from config (betting.min_expected_value /
        betting.min_confidence) by the ValueBettingCalculator — no need to pass them here.

        Args:
            target_date: Date to get picks for (defaults to today)
            max_picks_per_match: Cap on picks per match. None reads
                `betting.max_picks_per_match` from config (default 1, Stage 13
                Part C: one pick per match, and it must be the best one).
            leagues: Optional list of league keys to restrict picks to
            force: If True, skip idempotency check and regenerate even if today's picks exist

        Returns:
            Tuple of (picks, new_picks, dropped_picks)
        """
        target = target_date or date.today()
        # Stage 32 Part A: WHAT THIS RUN CONCLUDED, set at every return. Read
        # by `main()` to record the day (`src/data/pick_runs.py`), so the
        # loss alert can tell "evaluated, nothing qualified" from "never got
        # that far". None until a return point sets it.
        from src.data import pick_runs as _pr
        self.last_pick_run = None
        self._standard_shadow = {}

        # Stage 10.3 — preflight the attribution table BEFORE anything else.
        #
        # Placed here rather than in _save_picks deliberately: everything
        # between this line and the save spends API-Football quota on fixtures,
        # injuries and features. Discovering the table is missing after that
        # work would waste a day's budget to produce picks we then refuse to
        # store. Checked once per run, not once per pick.
        _require_pick_observations(self.db)

        # Fresh analysis memo for this pick run (reused by the Claude review).
        if not hasattr(self, "_analysis_cache"):
            self._analysis_cache = {}
        self._analysis_cache.clear()

        # Reload calibration from disk if it was updated by a recent --train/--tune.
        # This ensures picks always use the freshest model weights without a restart.
        _cal_path = Path("data/models/calibration.json")
        if _cal_path.exists():
            try:
                _cal = json.loads(_cal_path.read_text())
                if _cal != self.predictor.calibration_factors:
                    self.predictor.calibration_factors.update(_cal)
                    logger.info(f"Reloaded calibration factors from disk: {_cal}")

                # Apply Poisson/Elo floors using last-tuned accuracies so that
                # a failed or skipped tune run can't leave a suppressed floor value
                # persisted across the pick cycle.
                _acc_path = Path("data/models/model_accuracies.json")
                if _acc_path.exists():
                    try:
                        _accs = json.loads(_acc_path.read_text())
                        _ensemble_acc = _accs.get("ensemble", 0.0)
                        for _mdl in ("poisson", "elo"):
                            _mdl_acc = _accs.get(_mdl, 0.0)
                            if (
                                _mdl_acc > _ensemble_acc + 0.05
                                and self.predictor.calibration_factors.get(_mdl, 1.0) < 1.0
                            ):
                                self.predictor.calibration_factors[_mdl] = 1.0
                                logger.info(
                                    f"Load-time {_mdl.capitalize()} floor applied: "
                                    f"{_mdl} {_mdl_acc:.1%} > ensemble {_ensemble_acc:.1%} "
                                    f"(+5pp) — calibration restored to 1.0"
                                )
                    except Exception as _fe:
                        logger.warning(f"Could not apply load-time model floor: {_fe}")
            except Exception as _ce:
                logger.warning(f"Could not reload calibration: {_ce}")

        # Idempotency guard — skip if today's picks already exist (AC1 Story 8.3)
        if not force:
            with self.db.get_session() as _isess:
                _existing = _isess.query(SavedPick).filter(
                    SavedPick.pick_date == target
                ).count()
            if _existing > 0:
                logger.info(
                    f"Today's picks already generated ({_existing} picks). "
                    f"Use --force to regenerate."
                )
                self.last_pick_run = {"stage": _pr.STAGE_ALREADY_GENERATED,
                                      "fixtures": None, "errors": 0}
                return [], [], []

        league_label = f" (leagues: {', '.join(leagues)})" if leagues else ""
        logger.info(f"Getting daily picks for {target}{league_label}")

        with self.db.get_session() as session:
            day_start = datetime.combine(target, datetime.min.time())
            # WC 2026 is in North America (UTC-4 to UTC-7). Late evening matches
            # (e.g. 9 PM ET = 01:00 UTC) fall on the next UTC calendar day.
            # Extend the pick window to 30 hours so those fixtures are included.
            _wc_leagues = {"world/fifa-world-cup"}
            _configured_leagues = set(self.config.get("scraping.flashscore_leagues", []))
            _wc_only = bool(_wc_leagues & _configured_leagues)
            day_end = day_start + timedelta(hours=30 if _wc_only else 24)
            # Only include matches that haven't kicked off yet — skip finished
            # matches and those already in progress (match_date is kickoff time).
            # DB stores UTC datetimes so compare against UTC, not local time.
            now = utcnow()
            query = session.query(Match).filter(
                Match.is_fixture == True,
                Match.match_date >= day_start,
                Match.match_date < day_end,
                Match.match_date > now,
            )
            if leagues:
                query = query.filter(Match.league.in_(leagues))
            else:
                # Restrict to configured leagues only — fixtures from non-configured
                # leagues (created by API-Football's LEAGUE_ID_MAP) waste analysis
                # time and API budget without having Flashscore enrichment.
                _configured = self.config.get("scraping.flashscore_leagues", [])
                if _configured:
                    query = query.filter(Match.league.in_(_configured))
            fixtures = query.all()

            # Diagnostic: log how many fixtures per league for tracing missing matches
            league_counts: dict = {}
            for f in fixtures:
                league_counts[f.league] = league_counts.get(f.league, 0) + 1
            logger.info(
                f"Fixture query: {len(fixtures)} matches for {target} "
                f"(now={now.strftime('%H:%M')} UTC), "
                f"by league: {dict(sorted(league_counts.items()))}"
            )

            # Deduplicate fixtures: Flashscore and football-data.org may create
            # separate Match records for the same game (e.g. "Man City" vs
            # "Manchester City"). Keep the record with more odds or with
            # flashscore_id (better enrichment data).
            from src.utils.team_names import team_names_similar as _nm
            # seen_list: [(match_id, home_name, away_name, league, match_date, afid)]
            seen_list: list = []
            dedup_ids: list = []

            def _hours_apart(dt1, dt2):
                """Absolute time difference in hours (handles midnight wrap)."""
                return abs((dt1 - dt2).total_seconds()) / 3600

            for f in fixtures:
                ht = session.get(Team, f.home_team_id)
                at = session.get(Team, f.away_team_id)
                h_name = ht.name if ht else ""
                a_name = at.name if at else ""
                # Same fixture if the API-Football id matches (reliable even when
                # the two rows carry different dates — the scraper briefly stored
                # one fixture under two dates), OR same league + kickoff within 2h
                # + both team names match (cross-source rows with no shared afid).
                dup_idx = None
                for idx, (e_id, e_home, e_away, e_league, e_dt, e_afid) in enumerate(seen_list):
                    same_afid = f.apifootball_id is not None and f.apifootball_id == e_afid
                    same_fixture = (
                        e_league == f.league and _hours_apart(e_dt, f.match_date) <= 2
                        and _nm(h_name, e_home) and _nm(a_name, e_away)
                    )
                    if same_afid or same_fixture:
                        dup_idx = idx
                        break
                if dup_idx is not None:
                    # Keep the one with more odds data
                    existing_id = seen_list[dup_idx][0]
                    new_odds = session.query(Odds).filter_by(match_id=f.id).count()
                    old_odds = session.query(Odds).filter_by(match_id=existing_id).count()
                    if new_odds > old_odds:
                        dedup_ids.remove(existing_id)
                        dedup_ids.append(f.id)
                        seen_list[dup_idx] = (f.id, h_name, a_name, f.league, f.match_date, f.apifootball_id)
                        logger.debug(f"Dedup: replaced fixture {existing_id} with {f.id} ({h_name}, more odds)")
                    else:
                        logger.debug(f"Dedup: skipping duplicate fixture {f.id} ({h_name}, fewer odds)")
                else:
                    seen_list.append((f.id, h_name, a_name, f.league, f.match_date, f.apifootball_id))
                    dedup_ids.append(f.id)

            fixture_ids = dedup_ids
            if len(dedup_ids) < len(fixtures):
                logger.info(f"Deduplicated {len(fixtures)} → {len(dedup_ids)} fixtures")

        if not fixture_ids:
            logger.info(f"No fixtures found for {target}")
            self.last_pick_run = {"stage": _pr.STAGE_NO_FIXTURES,
                                  "slate": 0, "fixtures": 0, "errors": 0}
            return [], [], []

        # ── API-Football odds fallback ─────────────────────────────────────────
        # For fixtures that have NO real bookmaker odds (zero odds, or only
        # "Flashscore" display odds), try API-Football if they have an
        # apifootball_id and we have budget remaining (free tier = 100/day).
        if self.apifootball.enabled:
            _apifb_budget_remaining = min(self.apifootball.remaining_budget(), 40)

            # Over 1.5 is never provided by TheOdds API so we fall back to AF
            # for it — but only for top leagues where market liquidity is high
            # and AF odds quality is reliable.  Skipping lower divisions saves
            # ~25 requests/day (from ~39 to ~12) on busy fixtures days.
            _over15_leagues = set(self.config.get(
                "betting.over15_priority_leagues",
                [
                    "england/premier-league",
                    "england/championship",
                    "spain/laliga",
                    "germany/bundesliga",
                    "italy/serie-a",
                    "france/ligue-1",
                    "netherlands/eredivisie",
                    "portugal/primeira-liga",
                    "belgium/jupiler-pro-league",
                    "turkey/super-lig",
                    "scotland/premiership",
                    "europe/champions-league",
                    "europe/europa-league",
                    "europe/europa-conference-league",
                ],
            ))

            with self.db.get_session() as session:
                # Tier-1: matches with zero real bookmaker odds (highest priority)
                apifb_fallback = []
                # Tier-2: matches that have TheOddsAPI 1X2/2.5 odds but are
                # missing Over 1.5 (TheOddsAPI never provides that line).
                # Limited to priority leagues to preserve the 100/day AF quota.
                apifb_missing_over15 = []
                for fid in fixture_ids:
                    m = session.get(Match, fid)
                    if m and m.apifootball_id:
                        ht = m.home_team.name if m.home_team else str(m.home_team_id)
                        at = m.away_team.name if m.away_team else str(m.away_team_id)
                        # Count only REAL bookmaker odds (exclude "Flashscore" display odds)
                        real_odds = session.query(Odds).filter(
                            Odds.match_id == fid,
                            Odds.bookmaker != "Flashscore",
                        ).count()
                        if real_odds == 0:
                            apifb_fallback.append((fid, m.apifootball_id, ht, at))
                        elif m.league in _over15_leagues:
                            # Has some odds but check if Over 1.5 is missing
                            has_over15 = session.query(Odds).filter(
                                Odds.match_id == fid,
                                Odds.market_type == "over_under",
                                Odds.selection == "Over 1.5",
                            ).count()
                            if not has_over15:
                                apifb_missing_over15.append((fid, m.apifootball_id, ht, at))

                # Combine: zero-odds tier first, then missing-Over-1.5 tier
                apifb_fallback = apifb_fallback + apifb_missing_over15
            if apifb_fallback:
                capped = apifb_fallback[:_apifb_budget_remaining]
                logger.info(
                    f"Fetching API-Football odds for {len(capped)}/{len(apifb_fallback)} fixtures "
                    f"({len(apifb_fallback) - len(apifb_missing_over15)} no-odds + "
                    f"{len(apifb_missing_over15)} missing Over 1.5) "
                    f"(budget: {_apifb_budget_remaining} requests left)"
                )
                import time as _timer
                _FALLBACK_ODDS_BUDGET_S = 600  # 10-minute hard cap
                _fallback_deadline = _timer.monotonic() + _FALLBACK_ODDS_BUDGET_S
                for match_id, fixture_id, home, away in capped:
                    if _timer.monotonic() > _fallback_deadline:
                        logger.warning(
                            f"Fallback odds time budget exhausted "
                            f"({_FALLBACK_ODDS_BUDGET_S // 60} min)"
                        )
                        break
                    try:
                        odds_data = await self.apifootball._fetch_fixture_odds(fixture_id)
                        if odds_data:
                            count = self.apifootball._save_fixture_odds(match_id, odds_data)
                            logger.info(f"API-Football fallback: saved {count} odds for {home} vs {away}")
                        else:
                            logger.debug(f"No API-Football odds for fixture {fixture_id} ({home} vs {away})")
                    except Exception as exc:
                        logger.warning(f"API-Football fallback failed for fixture {fixture_id}: {exc}")

        # Data coverage report — flag under-covered fixtures and leagues
        # A league counts as "covered" when Flashscore scrapes its results.
        # The football-data.co.uk CSV maps that also counted here went with
        # their loader in Stage 43 (2026-12-03); every league they named is
        # also a Flashscore league, so the warning below is unchanged.
        all_hist_leagues = set(self.config.get("scraping.flashscore_leagues", []))

        with self.db.get_session() as session:
            low_coverage = []
            uncovered_leagues = set()
            for fid in fixture_ids:
                m = session.get(Match, fid)
                if not m:
                    continue
                cov = self.predictor.check_coverage(m.home_team_id, m.away_team_id)
                if cov["score"] < 1.0:
                    ht = session.get(Team, m.home_team_id)
                    at = session.get(Team, m.away_team_id)
                    name = f"{ht.name if ht else m.home_team_id} vs {at.name if at else m.away_team_id}"
                    low_coverage.append((name, cov["score"], m.league))
                if m.league and m.league not in all_hist_leagues:
                    uncovered_leagues.add(m.league)
            if low_coverage:
                logger.warning(
                    f"Data coverage gaps in {len(low_coverage)}/{len(fixture_ids)} fixtures:"
                )
                for name, score, league in low_coverage:
                    logger.warning(f"  {name}: coverage {score:.0%} [{league}]")
            if uncovered_leagues:
                logger.warning(
                    f"Leagues with fixtures but NO historical data source: "
                    f"{', '.join(sorted(uncovered_leagues))}. "
                    f"Add them to scraping.flashscore_leagues to improve predictions."
                )

        # Value threshold auto-calibration: hot streak → relax, cold streak → tighten.
        #
        # Shards must not run this. It writes data/models/ev_threshold.json, so N
        # shards would race on the same file, and the alert below would fire N
        # times. They read the persisted value instead (loaded at startup), which
        # is the same number this call would compute — --settle already
        # recalibrates it via learn_from_settled().
        self._recent_roi = None
        self._recent_roi_n = 0
        _is_shard = bool(shards and shards > 1)
        if _is_shard:
            logger.info(
                f"Shard {shard}/{shards}: using the persisted EV threshold "
                f"({self.value_calculator.min_ev:.1%}); calibration runs in --collect"
            )
        else:
            self._auto_calibrate_ev_threshold()
        # Alert operators when the model is in a sustained cold streak (ROI < -15%).
        # Guard: only send once per day (same alert fires from --settle AND --picks).
        _cal_roi = getattr(self, "_recent_roi", None)
        if _cal_roi is not None and _cal_roi < -0.15:
            # Build per-market breakdown so operators can diagnose which markets are losing
            _mkt_breakdown = ""
            try:
                lookback = self.config.get("models.ev_calibration_lookback", 40)
                with self.db.get_session() as _cs:
                    _recent_picks = (
                        _cs.query(SavedPick)
                        .filter(SavedPick.result.isnot(None),
                                # evidence-gate: NOT GATED (resolves) - a
                                # cold-streak alert on real money. The
                                # losses happened whatever informed them.
                                SavedPick.result != "void", _live_only())
                        .order_by(SavedPick.pick_date.desc(), SavedPick.id.desc())
                        .limit(lookback)
                        .all()
                    )
                    _mkt_roi: dict = {}
                    for _p in _recent_picks:
                        if not _p.odds or _p.odds <= 1.0:
                            continue
                        _mkt = _p.market or "Unknown"
                        _profit = (_p.odds - 1) if _p.result == "win" else -1.0
                        _mkt_roi.setdefault(_mkt, []).append(_profit)
                    _parts = []
                    for _mkt, _profits in sorted(_mkt_roi.items()):
                        _r = sum(_profits) / len(_profits)
                        _parts.append(f"{_mkt}: {_r:+.0%} ({len(_profits)})")
                    if _parts:
                        _mkt_breakdown = "\nBy market: " + " | ".join(_parts)
            except Exception:
                pass
            _cold_msg = (
                f"⚠️ Cold streak alert: ROI={_cal_roi:+.1%} over last "
                f"{getattr(self, '_recent_roi_n', '?')} settled picks — "
                f"model is underperforming. EV threshold tightened to "
                f"{self.value_calculator.min_ev:.1%}. Monitor picks closely."
                f"{_mkt_breakdown}"
            )
            if not _cold_streak_alerted_today():
                logger.warning(_cold_msg)
                try:
                    await self.telegram.send_alert(_cold_msg)
                    _mark_cold_streak_alerted()
                except Exception:
                    pass
            else:
                logger.info(
                    f"Cold streak already alerted today (ROI={_cal_roi:+.1%}, "
                    f"EV threshold={self.value_calculator.min_ev:.1%}) — skipping duplicate Telegram"
                )

        # Pre-filter: skip fixtures with no real bookmaker odds.
        # Feature engineering costs ~1s × 146 DB queries on Neon.  Fixtures with
        # zero odds can never produce an EV bet — skip them before analysis to avoid
        # wasting the full 45-minute CI budget on a large Sunday fixture slate.
        #
        # s5.25 (Stage 51 step 3): in an OddsPapi-anchored league a fixture
        # with no row in `odds` is priced when the day's OddsPapi pull holds
        # its 1X2 set. Without this the filter dropped every such fixture
        # before the rule could see its anchor.
        _slate = len(fixture_ids)
        fixture_ids, _oddspapi_only, _unpriced_leagues = \
            self._split_priced(fixture_ids)
        if _oddspapi_only:
            logger.info(f"{_oddspapi_only} fixture(s) priced by the OddsPapi "
                        f"anchor alone (1X2)")
        if _unpriced_leagues:
            logger.info(
                f"Skipping {len(_unpriced_leagues)} fixtures with no real "
                f"bookmaker odds ({len(fixture_ids)} remaining for analysis)"
            )

        # Partition AFTER every filter, so each shard sees the same candidate
        # slate and takes a disjoint slice of it. Keyed on match_id so a match —
        # and therefore the per-match pick cap and the correlation filter, both
        # of which reason within a single match — never straddles two shards.
        if shards and shards > 1:
            _before = len(fixture_ids)
            fixture_ids = [fid for fid in fixture_ids if fid % shards == (shard - 1)]
            logger.info(
                f"Shard {shard}/{shards}: analysing {len(fixture_ids)} of "
                f"{_before} fixtures"
            )

        if not fixture_ids:
            logger.info("No fixtures with bookmaker odds for analysis")
            self.last_pick_run = {
                "stage": (_pr.STAGE_SHARD if shards and shards > 1
                          else _pr.STAGE_NO_PRICED_FIXTURES),
                "slate": _slate, "fixtures": 0, "errors": 0,
                # every unpriced fixture is in a league ONLY OddsPapi prices:
                # with a degraded pull this is an OddsPapi failure, which may
                # not redden the run (see the colour step)
                "oddspapi_only_slate": bool(_unpriced_leagues) and all(
                    self._anchor_league(lg) for lg in _unpriced_leagues)}
            return [], [], []

        # Bulk-preload all DB data for the fixture loop in a single batch.
        # preload_batch() catches its own exceptions and sets _preload_cache = None
        # on failure, so the per-fixture fallback path activates automatically.
        self.feature_engineer.preload_batch(fixture_ids)

        # Warn operators when ML is excluded from today's ensemble (Story 7.3)
        await self._check_ml_zero_weight()

        # Analyze fixtures with bounded concurrency — feature engineering and
        # prediction involve synchronous DB queries that block the event loop,
        # so a semaphore limits how many run at once.  Default 5 keeps weekend
        # 70-fixture runs within CI timeout; override via ANALYSIS_CONCURRENCY.
        import os as _os
        _CONCURRENCY = int(_os.environ.get("ANALYSIS_CONCURRENCY", "5"))
        _SEM = asyncio.Semaphore(_CONCURRENCY)

        async def _analyze_with_sem(mid):
            async with _SEM:
                return await self.analyze_fixture(mid)

        logger.info(f"Analyzing {len(fixture_ids)} fixtures (concurrency={_CONCURRENCY})...")
        analyses = await asyncio.gather(
            *(_analyze_with_sem(mid) for mid in fixture_ids),
            return_exceptions=True,
        )
        self.feature_engineer._preload_cache = None  # free memory after analysis

        all_recommendations = []
        _skipped_coverage = 0
        _analysis_errors = 0
        for mid, result in zip(fixture_ids, analyses):
            if isinstance(result, Exception):
                logger.error(f"Error analyzing match {mid}: {result}")
                _analysis_errors += 1
                continue
            if not result.predictions:
                _skipped_coverage += 1  # analyze_fixture bailed on zero coverage
            all_recommendations.extend(result.recommendations)
        if _skipped_coverage:
            logger.info(
                f"Coverage summary: {_skipped_coverage}/{len(fixture_ids)} fixtures "
                f"skipped for missing historical data (no pick possible) — expected "
                f"for qualifying-round minnows; --backfill-history can close gaps"
            )

        # Everything from here on is PORTFOLIO-level: it ranks, caps and
        # trims across the whole day's candidates, so it must see all of
        # them. When this process is one shard of several it returns the
        # candidates instead, and the collect step runs the global phase
        # once over the union. Extracted rather than duplicated so the
        # sharded and unsharded paths cannot drift apart.
        self.last_pick_run = {
            "stage": (_pr.STAGE_SHARD if shards and shards > 1
                      else _pr.STAGE_EVALUATED),
            "slate": _slate, "fixtures": len(fixture_ids),
            "errors": _analysis_errors}
        if shards and shards > 1:
            logger.info(
                f"Shard {shard}/{shards}: {len(all_recommendations)} candidate "
                f"recommendation(s) — deferring the portfolio phase to --collect"
            )
            return all_recommendations, [], []

        _cap = (max_picks_per_match if max_picks_per_match is not None
                else int(self.config.get("betting.max_picks_per_match", 1)))
        result = self.finalize_picks(all_recommendations, target,
                                     max_picks_per_match=_cap)
        # Stage 32 Part B: AFTER the real picks are saved, and only if the
        # mode computed a shadow. It cannot affect them: they are already
        # written, and it never raises.
        self._save_standard_shadow(target, _cap)
        return result

    def _save_standard_shadow(self, target, cap: int = 1) -> int:
        """Store the STANDARD rule's top pick per fixture in `shadow_picks`.

        Ranked by `standard_rank_key`, the key `finalize_picks` uses, and
        capped at `cap` per match. What it does NOT reproduce, stated: the
        fixture-identity grouping of twin rows and the picks already saved
        earlier today, both of which `finalize_picks` applies to the real
        picks. The exposure cap is 0 (disabled) in the deployed config and the
        correlation filter only acts on two picks for one match, which a cap
        of 1 never holds. Returns the number of rows written; never raises.
        """
        shadow = getattr(self, "_standard_shadow", None) or {}
        if not shadow:
            return 0
        try:
            from src.data.models import ShadowPick
            from src.models.model_version import model_version as _mv
            version = _mv(self.config)
            written = 0
            with self.db.get_session() as s:
                existing = {mid for (mid,) in s.query(ShadowPick.match_id)
                            .filter(ShadowPick.pick_date == target,
                                    ShadowPick.rule == "standard").all()}
                for mid, recs in sorted(shadow.items()):
                    if mid in existing or not recs:
                        continue
                    for r in sorted(recs, key=standard_rank_key)[:max(cap, 1)]:
                        _anchor, _taken = self._composition_for(
                            int(mid), r.selection)
                        s.add(ShadowPick(
                            pick_date=target, match_id=int(mid),
                            rule="standard", market=r.market,
                            selection=r.selection, odds=float(r.odds),
                            predicted_probability=float(
                                r.predicted_probability),
                            expected_value=float(r.expected_value),
                            confidence=float(r.confidence),
                            model_agreement=r.model_agreement or "",
                            is_forced=bool(getattr(r, "is_forced", False)),
                            live_model_version=version,
                            anchor_source=_anchor, taken_source=_taken))
                        written += 1
                s.commit()
            logger.info(f"standard-rule shadow: {written} pick(s) stored for "
                        f"{target} (not sent, not staked)")
            return written
        except Exception as exc:                      # noqa: BLE001
            logger.warning(f"standard-rule shadow not stored: {exc}")
            return 0

    def _composition_for(self, match_id: int, selection: str):
        """(anchor provider, taken-price providers) for a STANDARD-rule pick,
        from the fixture's stored odds rows, at save time.

        The anchor is the feed whose Pinnacle anchors the priced slot holding
        `selection`, None when no anchored slot does. The standard rule's
        taken price is the median over EVERY bookmaker row of its selection,
        whatever the feed, so its sources are all of theirs. Never raises."""
        anchor, taken = None, None
        try:
            from src.betting import confident_value as _cv
            from src.data.market_vocabulary import canonical
            rows = self._odds_rows_with_time(match_id)
            # `canonical`, not `pipeline_selection`: the standard rule also
            # picks Double Chance and Draw No Bet, which the live rule's
            # PICKABLE list does not hold.
            provs = {_cv.feed_of(bm) for bm, market, sel, _v, _t in rows
                     if bm and bm != "Flashscore"
                     and (canonical(market, sel) or ("", ""))[1] == selection}
            taken = "+".join(sorted(provs)) or None
            sets, _r = _cv.build_sets(rows)
            for (market, _line, _side), sl in _cv.slots(sets).items():
                if any(_cv.pipeline_selection(market, k) == selection
                       for k in sl["keys"]):
                    anchor = sl["feed"]
                    break
        except Exception as exc:                      # noqa: BLE001
            logger.debug(f"composition for {match_id}: {exc}")
        return anchor, taken

    def finalize_picks(self, all_recommendations, target,
                       max_picks_per_match: int = 1):
        """Apply the portfolio-level phase and persist the result.

        Ranking, the per-match cap, correlation filtering and the daily
        exposure cap are all properties of the DAY, not
        of any one fixture. Running them per shard would give each shard its
        own `betting.max_total_kelly_pct`, so four shards would stake 4x the
        configured daily exposure. This runs exactly once, over every
        candidate, whether the analysis was sharded or not.

        Args:
            all_recommendations: Candidates from one or more analysis passes.
            target: The pick date.
            max_picks_per_match: Cap on picks kept per match. Per-match, so it
                is unaffected by sharding (a match never straddles shards) —
                but it is applied here so both paths share one implementation.

        Returns:
            (final_picks, newly_saved_picks, picks_dropped_by_the_exposure_cap)
        """
        # Sort order: EV × confidence × agreement bonus × contrarian bonus --
        # `standard_rank_key`, module level since Stage 32 so the stored
        # standard-rule shadow ranks by the SAME key and cannot drift from it.

        # Log contrarian picks for visibility. This repository's Actions logs
        # are PUBLIC: an OddsPapi-anchored pick has contrarian_value 0 (see
        # `_select_recommendations`), so its price never reaches this line.
        for r in all_recommendations:
            cv = getattr(r, "contrarian_value", 0) or 0
            if cv >= 1.3:
                logger.info(
                    f"Contrarian pick: {r.match} {r.selection} — model "
                    f"{r.predicted_probability:.0%} vs market "
                    f"{1/r.odds:.0%} ({cv:.1f}x divergence, {r.model_agreement})"
                )

        # The score alone is not a total order — ties are common (identical EV
        # and confidence across fixtures), and Python's sort is stable, so the
        # winner used to be decided by whichever order analysis happened to
        # produce. That made the day's picks depend on fixture iteration order,
        # and under sharding it changed them systematically (shard file order
        # instead of fixture order). (match_id, selection) makes the ranking
        # total and therefore reproducible.
        _rank_key = standard_rank_key

        all_recommendations.sort(key=_rank_key)

        # Limit picks per match: keep only the top N by confidence per match.
        # First deduplicate identical (match, selection) pairs, then group by
        # match and keep the highest-confidence picks from each group.
        seen_pick_keys: set = set()
        deduped = []
        for rec in all_recommendations:
            # Stage 8: key on the normalized identity, not the display name.
            # `rec.match` is a rendered string ("Estrela vs Sporting CP"); two
            # fixture rows for one game render identically and would collapse a
            # legitimate pick, while one fixture whose team name changed between
            # shards would render differently and slip a duplicate through. The
            # DB's unique index is (match_id, selection, pick_date), so keying
            # on anything else here means the in-memory gate and the storage
            # gate disagree about what "the same pick" is. `market` joins them
            # because a selection string is only unique within its market.
            key = (rec.match_id, rec.market, rec.selection)
            if key in seen_pick_keys:
                logger.debug(
                    f"PICK_REJECTED reason=duplicate_exact match_id={rec.match_id} "
                    f"market={rec.market} selection={rec.selection}")
                continue
            seen_pick_keys.add(key)
            deduped.append(rec)

        limited = deduped
        if max_picks_per_match:
            from collections import Counter, defaultdict
            # Pre-populate from already-saved picks for today so re-running --picks
            # doesn't accumulate more than max_picks_per_match across multiple runs.
            existing_counts: dict = Counter()
            # s5.9 — THE CAP IS ABOUT FIXTURES, AND match_id IDENTIFIES A ROW.
            #
            # On 2026-08-30 one real fixture (Deportivo v Valencia) carried two
            # rows, 50920 from API-Football and 50927 from Flashscore, and
            # therefore two independent pick slots. Both were used. The cap
            # could not see it, because it grouped by row.
            #
            # `resolve_fixture_groups` maps every row of one fixture onto a
            # single canonical id, so the grouping below asks the question the
            # guarantee is actually about. It refuses on identity evidence
            # (a shared provider club id at a shared kickoff minute, which is
            # an impossibility argument rather than a threshold), never on the
            # absence of it. See src/data/fixture_identity.py.
            from src.data.fixture_identity import resolve_fixture_groups
            with self.db.get_session() as _sess:
                _existing = _sess.query(SavedPick.match_id).filter(
                    SavedPick.pick_date == target
                ).all()
                _saved_ids = [_mid for (_mid,) in _existing]
                # Saved ids go in too: a pick saved earlier today on the TWIN
                # must consume this fixture's slot, which is the cross-run half
                # of the guarantee.
                _fixture_of = resolve_fixture_groups(
                    _sess, [r.match_id for r in deduped] + _saved_ids)
                for _mid in _saved_ids:
                    existing_counts[_fixture_of.get(_mid, _mid)] += 1

            # Group picks by FIXTURE, sort each group by the system's own
            # ranking, then keep only the top N (minus already-saved).
            by_match: dict = defaultdict(list)
            for rec in deduped:
                by_match[_fixture_of.get(rec.match_id, rec.match_id)].append(rec)

            limited = []
            for match_id, group in by_match.items():
                # Stage 13 Part C — ONE definition of "best".
                #
                # This used to sort by confidence alone while the final ordering
                # used EV x confidence x agreement x contrarian. With a cap of 2
                # that inconsistency was survivable; with a cap of 1 it decides
                # which single pick represents the match, so the survivor could
                # be a high-confidence, low-EV pick while the pick the system
                # would actually rank first was discarded. `_rank_key` is the
                # system's own ordering — use it here too, so "the best one"
                # means the same thing at every stage of selection.
                group.sort(key=_rank_key)
                already = existing_counts.get(match_id, 0)
                slots = max(0, max_picks_per_match - already)
                if slots < len(group):
                    skipped = group[slots:]
                    # TWO MECHANISMS SHARE THIS SITE AND THEY ARE NOT THE SAME
                    # EVENT. The s5.3 cap drops a second candidate on ONE row;
                    # the s5.9 fixture key drops a candidate because two ROWS
                    # were found to be one fixture. On 2026-09-04 the first
                    # fired and was very nearly recorded as the second — s5.9's
                    # first live catch has not happened yet, and when it does it
                    # must not be indistinguishable from the ordinary cap.
                    _rows_in_group = len({r.match_id for r in group})
                    _reason = ("duplicate_rows_one_fixture" if _rows_in_group > 1
                               else "per_match_cap")
                    for s in skipped:
                        logger.info(
                            f"PICK_REJECTED reason=same_fixture_limit "
                            f"cause={_reason} rows_in_fixture={_rows_in_group} "
                            f"match_id={s.match_id} market={s.market} "
                            f"selection={s.selection} conf={s.confidence:.4f} "
                            f"cap={max_picks_per_match} already_saved={already}"
                        )
                limited.extend(group[:slots])

            # Stage 13 Part C: the same key again. This previously dropped
            # the contrarian factor, making the final order disagree with the
            # pre-dedup order for exactly the picks the contrarian signal was
            # built to surface.
            limited.sort(key=_rank_key)
        all_recommendations = limited

        # Market correlation filter: when a match has 2 correlated picks
        # (e.g. Home Win + Over 2.5), keep only the higher-EV one to avoid
        # over-concentrating risk on correlated outcomes.
        all_recommendations = self._filter_correlated_picks(all_recommendations)

        # (The briefing-final FREEZE that stood here was DELETED in Stage 36,
        # 2026-11-25, with `match_briefing.py`, the only writer of the
        # `data/briefings_sent.json` it read. Its CI cache restore went at
        # s5.23, so in production it found no file and filtered nothing.)

        # Daily exposure limit: cap total Kelly stake across all picks to
        # prevent over-betting even when many value picks are found.
        max_daily_exposure = self.config.get("betting.max_total_kelly_pct", 40.0)
        dropped_picks_cap: List[BetRecommendation] = []
        if max_daily_exposure > 0 and all_recommendations:
            # Already sorted by EV×conf×agreement — trim from the bottom
            total_exposure = sum(r.kelly_stake_percentage for r in all_recommendations)
            if total_exposure > max_daily_exposure:
                all_recommendations, dropped_picks_cap = self._apply_exposure_cap(
                    all_recommendations, max_daily_exposure
                )
                logger.info(
                    f"Daily exposure cap: {total_exposure:.1f}% → "
                    f"{sum(r.kelly_stake_percentage for r in all_recommendations):.1f}% "
                    f"(dropped {len(dropped_picks_cap)} lowest-ranked picks, "
                    f"cap={max_daily_exposure:.0f}%)"
                )

        # Stage 36: the criteria the DEPLOYED mode used. This read "(EV
        # threshold: 5.0%)" under `confident_value` too, whose picks carry
        # negative EV by design and are chosen on price and probability.
        if (self.config.get("betting.selection_mode", None)
                or "standard") == "confident_value":
            _criteria = (
                f"confident_value: price floor "
                f"{float(self.config.get('betting.confident_value.min_price', 0)):.2f}, "
                f"p_min "
                f"{float(self.config.get('betting.confident_value.p_min', 0)):.2f}")
        else:
            _criteria = f"EV threshold: {self.value_calculator.min_ev:.1%}"
        logger.info(
            f"Found {len(all_recommendations)} picks for {target} ({_criteria})"
        )

        # Save picks; get back only the ones new this run (for Telegram deduplication)
        new_picks = self._save_picks(all_recommendations, target)

        return all_recommendations, new_picks, dropped_picks_cap

    def _apply_exposure_cap(
        self, recommendations: List[BetRecommendation], max_pct: float
    ) -> tuple:
        """Trim recommendations to the daily Kelly exposure cap.

        Returns (capped, dropped) where capped sums to ≤ max_pct.
        Each dropped pick is logged at INFO with match, market, odds, and Kelly stake.
        The first pick is never dropped (scaled down to max_pct if it alone exceeds cap).
        """
        capped: List[BetRecommendation] = []
        running = 0.0
        for rec in recommendations:
            if running + rec.kelly_stake_percentage > max_pct:
                if not capped:
                    rec.kelly_stake_percentage = round(max_pct, 2)
                    capped.append(rec)
                break
            running += rec.kelly_stake_percentage
            capped.append(rec)
        dropped = recommendations[len(capped):]
        for dp in dropped:
            from src.reporting.telegram_bot import (is_internally_priced,
                                                    price_floor_text)
            _at = (price_floor_text() if is_internally_priced(dp) else
                   f"@ {dp.odds:.2f} (Kelly {dp.kelly_stake_percentage:.2f}%)")
            logger.info(
                f"Dropped by exposure cap: {dp.match} — {dp.market} {_at}")
        return capped, dropped

    def _save_picks(self, picks: List[BetRecommendation], pick_date: date) -> List[BetRecommendation]:
        """Save picks to database for result tracking.

        Returns the list of picks that were *newly* saved this run so the caller
        can send only fresh picks to Telegram and avoid re-notifying for picks
        that were already sent in an earlier run on the same day.
        """
        if not picks:
            return []

        from src.models.poisson_model import NATIONAL_TEAM_LEAGUES

        # Paper-trading mode: picks are still generated, still settled and still
        # measured, but they are flagged as measurement-only and excluded from
        # the live ROI record. This is the mode to run in while the CLV series
        # accumulates — Stage 4's conclusion is that no production weight change
        # is justified until it has 200-500 valid closing lines.
        # getattr: _save_picks is exercised by tests against a bare agent that
        # has no config, and paper mode must never be the reason a save fails.
        _cfg = getattr(self, "config", None)
        _paper_mode = bool(
            _cfg.get("betting.paper_trading_mode", False) if _cfg else False)

        # Computed once per save batch, not per pick: it is a hash over config
        # and identical for every pick in the run.
        from src.models.model_version import model_version as _mv
        _model_version = _mv(_cfg) if _cfg else "unknown"
        if _paper_mode and picks:
            logger.info(
                f"PAPER TRADING: saving {len(picks)} pick(s) flagged is_paper=True "
                f"— recorded for measurement, not offered as recommendations"
            )

        # Stage 10.3 — hard guard at the persistence boundary. get_daily_picks
        # already preflighted, but _save_picks is the last point before rows
        # exist and must not depend on its caller having checked. Cached, so
        # this is a no-op after the first call in a run.
        _require_pick_observations(self.db)

        new_picks: List[BetRecommendation] = []
        with self.db.get_session() as session:
            for pick in picks:
                # WC "pick every match" = EXACTLY ONE pick per match per day.
                # A later run (e.g. the backup after the primary briefing failed
                # on the Pro session limit and the match wasn't frozen) would
                # otherwise regenerate a DIFFERENT forced selection — the
                # (match, selection) dedup below lets it through, producing two
                # tracked picks + a double-pick footer (Norway vs Senegal:
                # Home Win + Over 2.5). Enforce one-per-match for national-team
                # leagues regardless of selection.
                # Same guard for coverage-gated club forced picks: a later run
                # would otherwise regenerate a different forced selection (odds
                # move) and slip past the (match, selection) dedup below.
                if (pick.league in NATIONAL_TEAM_LEAGUES
                        or getattr(pick, "is_forced", False)):
                    dup = session.query(SavedPick).filter(
                        SavedPick.match_id == pick.match_id,
                        SavedPick.pick_date == pick_date,
                    ).first()
                    if dup:
                        continue

                # Skip if already saved (same match + selection + date)
                existing = session.query(SavedPick).filter(
                    SavedPick.match_id == pick.match_id,
                    SavedPick.selection == pick.selection,
                    SavedPick.pick_date == pick_date,
                ).first()
                if not existing:
                    # Secondary guard: same match name (catches duplicate match rows)
                    existing = session.query(SavedPick).filter(
                        SavedPick.match_name == pick.match,
                        SavedPick.selection == pick.selection,
                        SavedPick.pick_date == pick_date,
                    ).first()
                if existing:
                    continue

                values = dict(
                    match_id=pick.match_id,
                    pick_date=pick_date,
                    match_name=pick.match,
                    league=pick.league,
                    market=pick.market,
                    selection=pick.selection,
                    odds=float(pick.odds),
                    predicted_probability=float(pick.predicted_probability),
                    expected_value=float(pick.expected_value),
                    confidence=float(pick.confidence),
                    kelly_stake_percentage=float(pick.kelly_stake_percentage),
                    risk_level=pick.risk_level,
                    used_fallback_odds=pick.used_fallback_odds,
                    model_agreement=getattr(pick, "model_agreement", None),
                    # Snapshot the MODEL's original pick — Claude's review may later
                    # overwrite market/selection/predicted_probability, but these
                    # stay put so we can measure the review's true added value.
                    model_market=pick.market,
                    model_selection=pick.selection,
                    model_probability=float(pick.predicted_probability),
                    # What the MARKET said at prediction time. Recorded so the
                    # question "was the model's edge real?" becomes a lookup
                    # rather than a reconstruction from odds rows that later get
                    # overwritten — the reconstruction Stage 4 had to perform,
                    # and which failed for 194 of 1,018 settled picks.
                    market_probability=(
                        float(pick.market_probability)
                        if getattr(pick, "market_probability", None) else None
                    ),
                    market_books=getattr(pick, "market_books", None) or None,
                    anchor_source=getattr(pick, "anchor_source", None),
                    taken_source=getattr(pick, "taken_source", None),
                    is_paper=_paper_mode,
                    # Stage 5: stamp the exact configuration that produced this
                    # prediction, so cohorts from different model versions are
                    # never silently pooled.
                    model_version=_model_version,
                    closing_capture_status="pending",
                    pre_claude_ev=float(pick.expected_value),
                    created_at=utcnow(),
                )

                # INSERT ... ON CONFLICT DO NOTHING against ix_saved_picks_dedup.
                # The checks above are a fast path, not a guarantee: they are a
                # read-then-write that two concurrent workers both pass. RETURNING
                # tells us whether this call actually created the row, so
                # new_picks stays exactly "picks this process saved" and Telegram
                # does not re-notify for a pick another worker just wrote.
                inserted_id = _insert_pick_if_absent(session, values)
                if inserted_id is None:
                    logger.warning(
                        f"Pick already saved by a concurrent writer, skipping: "
                        f"{pick.match} / {pick.selection}"
                    )
                    continue
                new_picks.append(pick)

                # Stage 10 — write BOTH attribution observations now, while the
                # pick is still exactly what the frozen model produced.
                #
                # This ordering is the whole point. The Claude review runs after
                # get_daily_picks and rewrites market/selection/odds on the row;
                # `_apply_decision` assigns `primary.odds = float(new.odds)` and
                # the model's taken price ceases to exist anywhere. Recording it
                # here is not an optimisation, it is the only moment it can be
                # recorded at all — the odds table keeps one row per
                # (match, bookmaker, market, selection) and overwrites it on
                # every refresh, so there is no history to recover it from.
                #
                # At this instant model and final are identical by construction,
                # so both rows carry the same values. A later CHANGE updates the
                # 'final' row only.
                _write_pick_observations(
                    session, inserted_id,
                    market=values["market"], selection=values["selection"],
                    taken_odds=values["odds"], taken_at=values["created_at"],
                )


            session.commit()
            logger.info(f"Saved {len(new_picks)} new picks to database (skipped {len(picks) - len(new_picks)} duplicates)")
        return new_picks

    async def scrape_results(self, budget_seconds: int = 3300):
        """Scrape Flashscore results for all configured leagues.

        Intended to run as a separate CI step AFTER picks so the time-critical
        fixtures/odds/picks path is not blocked.  Covers all leagues with a
        48-minute budget, giving the ensemble full historical coverage for
        tomorrow's predictions.

        Ordering:
          1. Leagues with unsettled picks (settlement-critical)
          2. All remaining domestic/mid-size leagues
          3. Large slow tournaments (UCL/UEL/ECL) last — these have the most
             match rows and consistently take 3-5 min each in CI
        """
        import time as _timer

        logger.info("Starting Flashscore results scrape (all leagues)")
        leagues = self.config.get("scraping.flashscore_leagues", [])
        # THE MARKER ONLY, 2027-01-01. With the DB fallback, one score written
        # by football-data.org in `--update` made this step skip the WHOLE
        # league for 60 minutes, in silence: england/premier-league and
        # portugal/primeira-liga were skipped on 12-29..12-31, exactly the
        # leagues whose other matches were still unscored.
        _recently_scraped = self._scraped_leagues | self._get_recently_scraped_leagues(
            minutes=60, db_fallback=False)
        if _recently_scraped:
            logger.info(f"scrape_results: {len(_recently_scraped)} league(s) already "
                        f"scraped in this run: {', '.join(sorted(_recently_scraped))}")

        # Priority: leagues with pending picks first (important for settlement)
        _pending_leagues: set = set()
        try:
            with self.db.get_session() as session:
                _pending_rows = (
                    session.query(Match.league)
                    .join(SavedPick, SavedPick.match_id == Match.id)
                    .filter(SavedPick.result.is_(None), Match.league.isnot(None))
                    .distinct()
                    .all()
                )
                _pending_leagues = {r[0] for r in _pending_rows if r[0]}
        except Exception:
            pass

        # Leagues that consistently render 100-400+ rows on the first page and
        # take 3-7 min per run in CI.  Deprioritized to end of queue (when no
        # pending picks) AND given a higher minimum-budget gate so they are
        # skipped rather than started when remaining budget is too low to finish.
        # Austria/Denmark added after run #93 showed them at 367s/408s.
        _SLOW_LEAGUES = {
            "europe/champions-league",
            "europe/europa-league",
            "europe/europa-conference-league",
            "austria/bundesliga",
            "denmark/superliga",
            # Nordic summer leagues return the full ~90-match season on the
            # results page; re-upserting all of them each run took ~18 min per
            # league on high-latency Postgres. Cap to the most-recent 25 — the
            # season backlog is already stored and new results always land in
            # that slice. (Observed 2026-07-06.)
            "sweden/allsvenskan",
            "norway/eliteserien",
        }
        # Skip leagues excluded from all Flashscore scraping
        _fs_skip_results = set(self.config.get("scraping.flashscore_skip_leagues", []))
        # Also skip leagues excluded specifically from results scraping (e.g. ECL timeout)
        _fs_skip_results_only = set(self.config.get("scraping.flashscore_skip_results_leagues", []))
        _fs_skip_results |= _fs_skip_results_only
        if _fs_skip_results:
            leagues = [l for l in leagues if l not in _fs_skip_results]
            logger.info(f"scrape_results: skipping {sorted(_fs_skip_results)} (flashscore_skip_leagues + flashscore_skip_results_leagues)")

        _priority = [l for l in leagues if l in _pending_leagues]
        _rest_normal = [l for l in leagues if l not in _pending_leagues and l not in _SLOW_LEAGUES]
        _rest_slow   = [l for l in leagues if l not in _pending_leagues and l in _SLOW_LEAGUES]
        _ordered = _priority + _rest_normal + _rest_slow

        if _priority:
            logger.info(f"scrape_results priority order: {len(_priority)} pending-pick leagues first, "
                        f"{len(_rest_slow)} slow tournaments last")

        # Minimum budget required before even attempting a league.
        # Slow leagues (400-500s typical) need more runway or they'll breach
        # the CI step wall.  Normal leagues need ~150s for Chrome spin-up.
        # If remaining budget is below the gate, skip rather than start.
        _MIN_BUDGET = {
            "slow": 550,   # slow leagues: 500s typical + 50s safety margin
            "normal": 150, # normal leagues: ~80s typical + 70s safety margin
        }

        scraped, skipped = 0, 0
        _pending_failed: set = set()  # pending-pick leagues that failed/timed out
        deadline = _timer.monotonic() + budget_seconds
        loop = asyncio.get_event_loop()
        try:
            for league in _ordered:
                remaining_s = deadline - _timer.monotonic()
                min_needed = _MIN_BUDGET["slow"] if league in _SLOW_LEAGUES else _MIN_BUDGET["normal"]
                if remaining_s < min_needed:
                    logger.warning(
                        f"Skipping {league}: only {remaining_s:.0f}s budget left "
                        f"(needs ≥{min_needed}s) — "
                        f"{len(_ordered) - scraped - skipped} leagues not reached"
                    )
                    # Any pending leagues we didn't even start
                    for remaining_league in _ordered[_ordered.index(league):]:
                        if remaining_league in _pending_leagues:
                            _pending_failed.add(remaining_league)
                    break
                if league in _recently_scraped:
                    skipped += 1
                    continue
                # asyncio.wait_for is a best-effort guard; with run_in_executor
                # the Chrome thread may outlive the asyncio timeout.
                # The real protection is the budget gate above.
                _per_league_cap = 450 if league in _SLOW_LEAGUES else 280
                # Slow tournaments (UCL/UEL/ECL/Austria/Denmark) can return 100+
                # results.  The synchronous DB upsert loop has no await points so
                # asyncio.wait_for cannot interrupt it mid-loop.  Limiting to the
                # 25 most-recent matches keeps wall time under ~180s even on high-
                # latency Neon days (25 × ~7s = ~175s).
                _max_results = 25 if league in _SLOW_LEAGUES else None
                _league_start = _timer.monotonic()
                try:
                    await asyncio.wait_for(
                        self.scraper.scrape_league_results(
                            league, skip_stats=True, max_results=_max_results
                        ),
                        timeout=_per_league_cap,
                    )
                    self._mark_league_scraped(league)
                    scraped += 1
                    _elapsed = _timer.monotonic() - _league_start
                    logger.info(
                        f"[update-results] {league}: {_elapsed:.0f}s "
                        f"({deadline - _timer.monotonic():.0f}s budget remaining)"
                    )
                except asyncio.TimeoutError:
                    _elapsed = _timer.monotonic() - _league_start
                    logger.warning(
                        f"Flashscore results timeout for {league} after {_elapsed:.0f}s "
                        f"(cap={_per_league_cap}s), continuing"
                    )
                    if league in _pending_leagues:
                        _pending_failed.add(league)
                    # Run close_driver in an executor so it can't block the event loop
                    # (driver.quit() and camoufox teardown can themselves take 30-60s).
                    try:
                        await asyncio.wait_for(
                            loop.run_in_executor(None, self.scraper.close_driver),
                            timeout=30,
                        )
                    except Exception:
                        pass
                except Exception as e:
                    logger.debug(f"Flashscore results error for {league}: {e}")
                    if league in _pending_leagues:
                        _pending_failed.add(league)
        finally:
            try:
                await asyncio.wait_for(
                    loop.run_in_executor(None, self.scraper.close_driver),
                    timeout=30,
                )
            except Exception:
                pass

        logger.info(f"Flashscore results scrape complete: {scraped} scraped, {skipped} skipped (already done)")

        # Alert when leagues with unsettled picks could not be scraped — picks
        # in those leagues will remain stuck in 'pending' until the next run.
        if _pending_failed:
            _alert = (
                f"⚠️ Flashscore results: failed to scrape {len(_pending_failed)} league(s) "
                f"with pending picks — settlement may be delayed.\n"
                f"Affected: {', '.join(sorted(_pending_failed))}"
            )
            logger.warning(_alert)
            try:
                await self.telegram.send_alert(_alert)
            except Exception as _tg_err:
                logger.warning(f"Could not send results-failure Telegram alert: {_tg_err}")

    @staticmethod
    def _grade_selection(sel: str, hg: int, ag: int):
        """Grade one selection against a REGULATION score.

        Returns 'win' / 'loss' / 'void' (Draw No Bet refunds on a draw), or None
        when the selection name is unrecognised — the caller then leaves the pick
        pending rather than silently defaulting to a loss (which once mis-settled
        7 picks). Shared by the final-pick and the model's-original grading.
        """
        total = hg + ag
        btts = hg > 0 and ag > 0
        outcomes = {
            "Home Win": hg > ag, "Draw": hg == ag, "Away Win": hg < ag,
            "Over 1.5 Goals": total > 1.5, "Under 1.5 Goals": total < 1.5,
            "Over 2.5 Goals": total > 2.5, "Under 2.5 Goals": total < 2.5,
            "Over 3.5 Goals": total > 3.5, "Under 3.5 Goals": total < 3.5,
            "Over 4.5 Goals": total > 4.5, "Under 4.5 Goals": total < 4.5,
            "BTTS Yes": btts, "BTTS No": not btts,
            "Home Over 0.5": hg >= 1, "Away Over 0.5": ag >= 1,
            "Home Over 1.5": hg >= 2, "Away Over 1.5": ag >= 2,
            "Double Chance 1X": hg >= ag,   # home win or draw
            "Double Chance X2": ag >= hg,   # away win or draw
            "Double Chance 12": hg != ag,   # home or away win
        }
        if sel in outcomes:
            return "win" if outcomes[sel] else "loss"
        if sel == "DNB Home":
            return "void" if hg == ag else ("win" if hg > ag else "loss")
        if sel == "DNB Away":
            return "void" if hg == ag else ("win" if ag > hg else "loss")
        return None

    async def settle_predictions(self):
        """Fetch recent results and settle pending picks.

        Uses Flashscore as the PRIMARY results source (no API quota) so that
        settlement works even when the API-Football daily limit is exhausted.
        API-Football is attempted afterwards as a secondary enrichment only.

        Returns:
            List of dicts with settled pick details for reporting.
        """
        # 1. Find all leagues with pending picks and how far back to look.
        days_back = 2
        leagues_with_pending: list = []
        try:
            with self.db.get_session() as session:
                pending_all = (
                    session.query(SavedPick)
                    .filter(SavedPick.result.is_(None))
                    .all()
                )
                if not pending_all:
                    logger.info("No pending picks to settle")
                    return []

                seen_leagues: set = set()
                for pick in pending_all:
                    match = session.get(Match, pick.match_id)
                    if match and match.league and match.league not in seen_leagues:
                        leagues_with_pending.append(match.league)
                        seen_leagues.add(match.league)

                oldest = min(
                    pending_all,
                    key=lambda p: p.pick_date if p.pick_date else date.today(),
                )
                if oldest.pick_date:
                    oldest_date = (
                        oldest.pick_date
                        if isinstance(oldest.pick_date, date)
                        else date.fromisoformat(str(oldest.pick_date))
                    )
                    delta = (date.today() - oldest_date).days
                    days_back = max(days_back, delta + 1)
                    days_back = min(days_back, 7)
        except Exception:
            pass

        logger.info(
            f"Settling picks: {days_back} days back, "
            f"{len(leagues_with_pending)} leagues with pending picks"
        )

        # 2. Settle uses DB results only — --update runs before --settle in the
        # workflow, so API-Football + football-data.org have already populated
        # yesterday's scores.  Flashscore is scraped post-picks via --update-results.
        logger.info(
            f"Settling against DB results (no inline scraping — run --update-results after picks)"
        )

        # 2a. For stale pending picks (match date >24h ago, still no result in DB),
        # try a one-off API-Football fetch for the missing date(s).  This recovers
        # results for leagues where Flashscore scraping consistently fails
        # (e.g. portugal/primeira-liga).
        try:
            stale_dates: set = set()
            with self.db.get_session() as _sess:
                for _pick in _sess.query(SavedPick).filter(SavedPick.result.is_(None)):
                    _match = _sess.get(Match, _pick.match_id)
                    if _match and _match.home_goals is None and _match.match_date:
                        _match_naive = (
                            _match.match_date.replace(tzinfo=None)
                            if getattr(_match.match_date, "tzinfo", None)
                            else _match.match_date
                        )
                        if _match_naive < utcnow() - timedelta(hours=24):
                            _d = _match.match_date.date() if hasattr(_match.match_date, "date") else _match.match_date
                            stale_dates.add(_d)
            if stale_dates:
                # Quota guard: this fetch shares the 100/day API-Football budget
                # with --update's odds fetch. Don't drain it for old results —
                # skip when the remaining budget is low, and fetch at most the 2
                # most-recent stale dates (older results rarely arrive late and
                # aren't worth starving today's odds).
                _remaining = self.apifootball.remaining_budget()
                _MIN_BUDGET = 25
                if _remaining < _MIN_BUDGET:
                    logger.warning(
                        f"Settle: {len(stale_dates)} stale date(s) but only "
                        f"{_remaining} API requests left (<{_MIN_BUDGET}) — "
                        f"skipping stale-result fetch to preserve odds budget"
                    )
                else:
                    _to_fetch = sorted(stale_dates, reverse=True)[:2]
                    logger.info(
                        f"Settle: {len(stale_dates)} stale date(s) with no result — "
                        f"fetching {len(_to_fetch)} most-recent from API-Football: "
                        f"{_to_fetch} (budget {_remaining})"
                    )
                    for _d in _to_fetch:
                        await self.apifootball._fetch_fixtures_by_date(_d)
        except Exception as _exc:
            logger.warning(f"Settle: API-Football stale-result pre-fetch failed: {_exc}")

        settled = []

        with self.db.get_session() as session:
            # Bounded. This was an unlimited fetch, which is a growth trap: when
            # upstream results arrive late the backlog grows, the step takes
            # longer, times out, settles nothing, and the next run inherits a
            # bigger backlog. Oldest-first with a cap means a backlog drains
            # steadily over successive runs instead of wedging the step.
            _PENDING_BATCH = int(self.config.get("betting.settle_batch_size", 2000))
            pending = (
                session.query(SavedPick)
                .filter(SavedPick.result.is_(None))
                .order_by(SavedPick.pick_date.asc(), SavedPick.id.asc())
                .limit(_PENDING_BATCH)
                .all()
            )
            from sqlalchemy import func as _sa_func
            _pending_total = session.query(_sa_func.count(SavedPick.id)).filter(
                SavedPick.result.is_(None)
            ).scalar() or 0
            if _pending_total > len(pending):
                logger.warning(
                    f"Settle: {_pending_total:,} pending picks, processing the "
                    f"oldest {len(pending):,} this run "
                    f"(betting.settle_batch_size={_PENDING_BATCH})"
                )

            # Also re-evaluate recently settled picks where the stored score
            # differs from the current match score — catches cases where the
            # scraper first captured a live/partial score, settled the pick,
            # and a later scrape wrote the correct final score.
            from datetime import timedelta as _td2
            correction_window = utcnow() - _td2(days=3)
            already_settled = (
                session.query(SavedPick)
                .filter(
                    # evidence-gate: NOT GATED (resolves) - settlement grades a wager
                    # that was really placed at a real price. Whether the model was
                    # well-informed is a separate question, and excluding these would
                    # silently drop three real settled bets from the ROI record.
                    SavedPick.result.isnot(None),
                    SavedPick.settled_at >= correction_window,
                    SavedPick.actual_home_goals.isnot(None),
                )
                .all()
            )
            # Prime the identity map with one batched fetch instead of a
            # primary-key round trip per pick. At 100x the 3-day correction
            # window is ~40,000 picks; at ~50 ms RTT that loop alone was ~33
            # minutes in a step budgeted 15. session.get() below is then an
            # identity-map hit, so the surrounding logic is untouched.
            _correction_ids = {sp.match_id for sp in already_settled if sp.match_id}
            _pending_ids = {p.match_id for p in pending if p.match_id}
            _all_match_ids = _correction_ids | _pending_ids
            if _all_match_ids:
                session.query(Match).filter(
                    id_in(session, Match.id, _all_match_ids)
                ).all()

            needs_correction = []
            for sp in already_settled:
                m = session.get(Match, sp.match_id)
                if (m and m.home_goals is not None
                        and (m.home_goals != sp.actual_home_goals
                             or m.away_goals != sp.actual_away_goals)):
                    logger.warning(
                        f"Score mismatch on settled pick ID={sp.id} "
                        f"({sp.match_name} {sp.selection}): "
                        f"settled with {sp.actual_home_goals}-{sp.actual_away_goals}, "
                        f"match now shows {m.home_goals}-{m.away_goals} — re-settling"
                    )
                    needs_correction.append(sp)
            # Combine: pending first, then corrections
            all_picks_to_process = list(pending) + needs_correction

            if not all_picks_to_process:
                logger.info("No pending picks to settle")
                return settled

            for pick in all_picks_to_process:
                match = session.get(Match, pick.match_id)

                # Skip picks for matches that haven't started yet — the match record
                # still has is_fixture=True and no goals. Don't fall through to the
                # fuzzy fallback which could find yesterday's completed match.
                # Exception: if the match is >3h past its scheduled kickoff, is_fixture=True
                # just means the result was never fetched — let those fall through.
                if match and match.is_fixture:
                    _mdt = match.match_date
                    if _mdt is None:
                        continue
                    _mdt_naive = _mdt.replace(tzinfo=None) if getattr(_mdt, "tzinfo", None) else _mdt
                    if _mdt_naive > utcnow() - timedelta(hours=3):
                        continue  # Genuinely upcoming or just kicked off

                # Fallback: if the primary match_id has no result, scan same league+date
                # by team-name similarity (handles cross-source name mismatches)
                if (not match or match.home_goals is None or match.away_goals is None) and pick.match_name:
                    parts = pick.match_name.split(" vs ", 1)
                    if len(parts) == 2 and pick.match_id:
                        ref_match = session.get(Match, pick.match_id)
                        ref_date = ref_match.match_date if ref_match else None
                        if ref_date:
                            from datetime import timedelta as _td
                            # Narrow window: 4h back (UTC offset tolerance) + 12h forward
                            # (score reporting delay).  ±24h was too wide — it reached
                            # yesterday's completed matches and settled today's unplayed picks.
                            window_start = ref_date - _td(hours=4)
                            window_end = ref_date + _td(hours=12)
                            # Filter by league (from pick) to avoid false cross-league matches
                            _league_filter = [Match.league == pick.league] if pick.league else []
                            candidates = (
                                session.query(Match)
                                .filter(
                                    Match.is_fixture == False,
                                    Match.home_goals.isnot(None),  # training-exclusion: NOT GATED (resolves) - the score happened and the wager was gradeable
                                    Match.match_date >= window_start,
                                    Match.match_date <= window_end,
                                    *_league_filter,
                                )
                                .all()
                            )
                            from src.utils.team_names import team_names_similar
                            h_name, a_name = parts[0].strip(), parts[1].strip()
                            for cand in candidates:
                                ch = session.get(Team, cand.home_team_id)
                                ca = session.get(Team, cand.away_team_id)
                                if ch and ca and team_names_similar(ch.name, h_name) and team_names_similar(ca.name, a_name):
                                    match = cand
                                    break
                if not match or match.home_goals is None or match.away_goals is None:
                    continue  # Match not completed yet

                # Settle on the 90-MINUTE (regulation) score. Bookmakers settle
                # 1X2 / Over-Under / BTTS / Team-Goals on 90 minutes only — extra
                # time and penalties (WC knockouts from the Round of 32 on) do NOT
                # count. match.home_goals/away_goals include extra-time goals for
                # AET fixtures; regulation_home_goals/away_goals hold the 90' score.
                # Fall back to the full score for group games (no ET, regulation
                # not separately stored).
                if (match.regulation_home_goals is not None
                        and match.regulation_away_goals is not None):
                    hg = match.regulation_home_goals
                    ag = match.regulation_away_goals
                    if hg != match.home_goals or ag != match.away_goals:
                        logger.info(
                            f"Settling {pick.match_name} on 90-min score {hg}-{ag} "
                            f"(final incl. extra time was {match.home_goals}-{match.away_goals})"
                        )
                else:
                    hg = match.home_goals
                    ag = match.away_goals
                total = hg + ag
                btts = hg > 0 and ag > 0

                # Determine actual outcome for the selection.
                # Unknown selections must NOT silently default to "loss" — that
                # masked a real bug in the past where 7 picks were wrongly settled.
                graded = self._grade_selection(pick.selection, hg, ag)
                if graded is None:
                    logger.error(
                        f"Cannot settle pick id={pick.id}: unknown selection "
                        f"{pick.selection!r} for {pick.match_name}. Pick left pending — "
                        f"add a settlement branch for this market or correct the "
                        f"selection name."
                    )
                    continue  # leave result = None so we don't poison stats

                pick.result = graded
                # Grade the MODEL's original pick too (equals the final on a KEEP),
                # so Claude's added value — final win-rate vs what the model alone
                # would have done — is a measured fact. Unknown/absent → leave NULL.
                if pick.model_selection:
                    pick.model_result = self._grade_selection(pick.model_selection, hg, ag)
                # Store the FINAL score (incl. ET) in actual_* — this is what the
                # score-mismatch re-settlement check compares against match.home_goals;
                # storing the regulation score here would make every AET match look
                # mismatched and re-settle forever. `won` was decided on regulation.
                pick.actual_home_goals = match.home_goals
                pick.actual_away_goals = match.away_goals
                pick.settled_at = utcnow()

                settled.append({
                    "match_name": pick.match_name,
                    "selection": pick.selection,
                    "odds": pick.odds,
                    "result": pick.result,
                    "score": f"{hg}-{ag}",
                    "stake": pick.kelly_stake_percentage,
                    "pick_date": pick.pick_date,
                    # Reporting only: a late result is dated by its match.
                    "match_date": match.match_date,
                    "league": pick.league,
                    # s5.25: an 'oddspapi' anchor marks `odds` as internal.
                    "anchor_source": getattr(pick, "anchor_source", None),
                    "home_xg": match.home_xg,
                    "away_xg": match.away_xg,
                })

            # Stuck-pick sweep: a pick whose match is >10 days old and still has
            # no result will never settle (result was never found) and silently
            # inflates the pending count forever. Void it (result='void' is
            # excluded from win/loss stats) so pending reflects only live picks.
            _STUCK_DAYS = 10
            _stuck_cutoff = date.today() - timedelta(days=_STUCK_DAYS)
            _voided = 0
            for _p in session.query(SavedPick).filter(SavedPick.result.is_(None)).all():
                _pd = _p.pick_date
                if isinstance(_pd, str):
                    try:
                        _pd = date.fromisoformat(_pd)
                    except Exception:
                        _pd = None
                if _pd and _pd < _stuck_cutoff:
                    _p.result = "void"
                    _p.settled_at = utcnow()
                    _voided += 1
                    logger.warning(
                        f"Stuck-pick void: {_p.match_name} | {_p.selection} "
                        f"(pick_date {_p.pick_date}, never settled in {_STUCK_DAYS}d)"
                    )
            if _voided:
                logger.warning(f"Voided {_voided} stuck pick(s) older than {_STUCK_DAYS} days")

            session.commit()

        for s in settled:
            if s["result"] == "win":
                result_icon = "✅"
            elif s["result"] == "void":
                result_icon = "➖"
            else:
                result_icon = "❌"
            logger.info(
                f"Settled {result_icon} {s['match_name']} | {s['selection']} "
                f"@ {s['odds']:.2f} → {s['result'].upper()} [{s['score']}] "
                f"(stake {s['stake']:.1f}%, {s['league']})"
            )
        logger.info(f"Settled {len(settled)} picks")
        return settled

    def get_claude_added_value(self, days: int = 60) -> Dict:
        """Measure Claude's TRUE added value on the picks it changed.

        For settled, reviewed picks, compares the FINAL pick's win rate against
        what the MODEL originally wanted (model_result). On CHANGE picks these are
        different selections, so the gap = how much the review actually helped.
        This is the number that answers "could the model stand alone without
        Claude?". Voids excluded. Returns {} when too little data.
        """
        lookback = date.today() - timedelta(days=days)
        with self.db.get_session() as session:
            rows = session.query(SavedPick).filter(
                SavedPick.review_action == "CHANGE",
                SavedPick.result.isnot(None), SavedPick.result != "void",
                SavedPick.model_result.isnot(None), SavedPick.model_result != "void",
                SavedPick.pick_date >= lookback,
                # Stage 13 (s5.3). This site was NOT in the hand enumeration of
                # _live_only() call sites — it never called it. The structural
                # scan found it. It measures whether the review beats the model,
                # so a pick whose features described a different club cannot be
                # allowed to answer that question.
                _valid_evidence(),
                # ...and it was measuring PAPER picks alongside live ones. See
                # the s5.3 entry: a pre-existing leak in the paper/live
                # isolation, found by the same scan.
                _live_only(),
            ).all()
            pairs = [(p.result, p.model_result) for p in rows]
        if len(pairs) < 10:
            return {}

        def _wr(vals):
            n = sum(1 for v in vals if v in ("win", "loss"))
            return (sum(1 for v in vals if v == "win") / n) if n else 0.0

        final_wr = _wr([f for f, _ in pairs])
        model_wr = _wr([m for _, m in pairs])
        return {
            "n_change": len(pairs),
            "final_win_rate": round(final_wr, 3),
            "model_orig_win_rate": round(model_wr, 3),
            "delta_pp": round((final_wr - model_wr) * 100, 1),
        }

    def get_stats(self) -> Dict:
        """Calculate prediction statistics over different time periods."""
        now = date.today()

        with self.db.get_session() as session:
            # Column-projected: this reads the whole saved_picks table on every
            # --stats / --report, and the analysis below touches six columns.
            # review_reason alone (VARCHAR 500) dominated the old payload.
            # Paper picks are measurement-only and must never enter the live
            # record — see _live_only().
            all_picks = session.query(
                SavedPick.result, SavedPick.odds, SavedPick.kelly_stake_percentage,
                SavedPick.pick_date, SavedPick.market,
                SavedPick.predicted_probability, SavedPick.used_fallback_odds,
            # evidence-gate: NOT GATED (resolves) - the settled record.
            # These wagers happened; whether the model was well-informed
            # is a different question, answered by evidence_status.
            ).filter(_live_only()).all()

            if not all_picks:
                return {"total": 0}

            settled = [p for p in all_picks if p.result is not None]
            pending = [p for p in all_picks if p.result is None]

            def calc_stats(picks_list):
                if not picks_list:
                    return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "roi": 0.0}

                wins = sum(1 for p in picks_list if p.result == "win")
                losses = sum(1 for p in picks_list if p.result == "loss")
                total = wins + losses
                win_rate = wins / total if total > 0 else 0.0

                # Simulate ROI with Kelly stakes. Exclude 'void' (Draw No Bet
                # pushes) — the stake is refunded, so it contributes 0 profit AND
                # 0 staked; counting it as a full-stake loss (the old `else` path)
                # understated ROI once DNB shipped.
                decided = [p for p in picks_list if p.result in ("win", "loss")]
                total_staked = sum(p.kelly_stake_percentage for p in decided)
                total_profit = sum(
                    p.kelly_stake_percentage * (p.odds - 1) if p.result == "win"
                    else -p.kelly_stake_percentage
                    for p in decided
                )
                roi = total_profit / total_staked if total_staked > 0 else 0.0

                # Average odds
                avg_odds_wins = (
                    np.mean([p.odds for p in picks_list if p.result == "win"])
                    if wins > 0 else 0.0
                )
                avg_odds_losses = (
                    np.mean([p.odds for p in picks_list if p.result == "loss"])
                    if losses > 0 else 0.0
                )

                return {
                    "total": total,
                    "wins": wins,
                    "losses": losses,
                    "win_rate": round(win_rate, 4),
                    "roi": round(roi, 4),
                    "avg_odds_wins": round(float(avg_odds_wins), 2),
                    "avg_odds_losses": round(float(avg_odds_losses), 2),
                }

            # By time period
            yesterday = now - timedelta(days=1)
            week_ago = now - timedelta(days=7)
            month_ago = now - timedelta(days=30)

            yesterday_picks = [p for p in settled if p.pick_date == yesterday]
            week_picks = [p for p in settled if p.pick_date >= week_ago]
            month_picks = [p for p in settled if p.pick_date >= month_ago]

            # By market type
            markets = {}
            for p in settled:
                markets.setdefault(p.market, []).append(p)

            # Model coverage summary (encapsulated — no private-attr access)
            _cov = self.predictor.coverage_summary()
            poisson_teams = _cov["poisson_teams"]
            elo_teams = _cov["elo_teams"]
            ml_fitted = _cov["ml_fitted"]

            # Fallback vs real odds breakdown
            real_odds_settled = [p for p in settled if not getattr(p, "used_fallback_odds", False)]
            fallback_settled = [p for p in settled if getattr(p, "used_fallback_odds", False)]

            # Stale picks health check — pending picks older than 48h
            stale_cutoff = now - timedelta(days=2)
            stale_picks = [p for p in pending if p.pick_date and p.pick_date < stale_cutoff]

            # Per-league breakdown
            leagues = {}
            for p in settled:
                lg = getattr(p, "league", None) or "unknown"
                leagues.setdefault(lg, []).append(p)

            # Calibration: predicted probability vs actual win rate by bucket
            calibration = {}
            for bucket_lo in range(45, 95, 10):  # 45-55, 55-65, ..., 85-95
                bucket_hi = bucket_lo + 10
                label = f"{bucket_lo}-{bucket_hi}%"
                bucket_picks = [
                    p for p in settled
                    if p.result != "void"      # pushes have no win/loss outcome
                    and p.predicted_probability is not None
                    and bucket_lo / 100 <= p.predicted_probability < bucket_hi / 100
                ]
                if bucket_picks:
                    wins = sum(1 for p in bucket_picks if p.result == "win")
                    calibration[label] = {
                        "predicted_avg": round(np.mean([p.predicted_probability for p in bucket_picks]), 3),
                        "actual_win_rate": round(wins / len(bucket_picks), 3),
                        "count": len(bucket_picks),
                    }

            # Brier score: mean squared error of predicted probabilities vs outcomes
            brier_samples = [
                (p.predicted_probability, 1.0 if p.result == "win" else 0.0)
                for p in settled
                if p.result != "void" and p.predicted_probability is not None
            ]
            brier_score = None
            if brier_samples:
                brier_score = round(
                    float(np.mean([(pred - actual) ** 2 for pred, actual in brier_samples])), 4
                )

            # Model-vs-market divergence: predicted_prob - 1/odds.
            #
            # This was reported as "avg_clv" and shown in --stats / --report as
            # Closing Line Value. It is NOT CLV. CLV compares the price you TOOK
            # against the CLOSING price; this compares our own probability against
            # the price we took, so it measures how much the model DISAGREES with
            # the market, not how much it beat it. The distinction matters: the
            # metric read +6.3% while realised flat ROI was -3.6%, i.e. it was
            # reporting the model's self-declared edge as if it were validated.
            #
            # Genuine CLV requires a stored closing line — see
            # SavedPick.closing_odds and docs/predictive-audit-2026-08-07.md §11.
            divergence_values = [
                p.predicted_probability - (1.0 / p.odds)
                for p in settled
                if p.predicted_probability is not None and p.odds and p.odds > 1.0
            ]
            avg_divergence = (round(float(np.mean(divergence_values)), 4)
                              if divergence_values else None)

            # Genuine CLV, computed only from picks that have a closing price.
            clv_pairs = [
                (p.odds, p.closing_odds) for p in settled
                if p.odds and p.odds > 1.0
                and getattr(p, "closing_odds", None) and p.closing_odds > 1.0
            ]
            if clv_pairs:
                clv_vals = [taken / close - 1.0 for taken, close in clv_pairs]
                avg_clv = round(float(np.mean(clv_vals)), 4)
                clv_beat_rate = round(
                    sum(1 for v in clv_vals if v > 0) / len(clv_vals), 4)
                clv_note = None
            else:
                avg_clv = None
                clv_beat_rate = None
                clv_note = ("UNAVAILABLE — no closing line stored for any settled "
                            "pick. Run scripts/capture_closing_lines.py before "
                            "kickoff to start collecting it.")

            stats = {
                "all_time": calc_stats(settled),
                "last_7_days": calc_stats(week_picks),
                "last_30_days": calc_stats(month_picks),
                "yesterday": calc_stats(yesterday_picks),
                "pending": len(pending),
                "by_market": {m: calc_stats(picks) for m, picks in markets.items()},
                "by_league": {lg: calc_stats(picks) for lg, picks in leagues.items()},
                "model_coverage": {
                    "poisson_teams": poisson_teams,
                    "elo_teams": elo_teams,
                    "ml_fitted": ml_fitted,
                },
                "odds_source": {
                    "real_odds": calc_stats(real_odds_settled),
                    "fallback_odds": calc_stats(fallback_settled),
                },
                "stale_picks": len(stale_picks),
                "calibration": calibration,
                "brier_score": brier_score,
                # Renamed 2026-08-07: this is model-vs-market divergence, not CLV.
                "avg_model_market_divergence": avg_divergence,
                "avg_clv": avg_clv,
                "clv_beat_rate": clv_beat_rate,
                "clv_note": clv_note,
                "clv_sample": len(clv_pairs),
            }

            return stats

    def rolling_backtest(self, window_days: int = 30) -> None:
        """Print per-window (monthly by default) performance over all settled picks.

        Groups settled picks into rolling windows and reports win rate, ROI,
        and average EV per window so drift or improvement over time is visible.
        """
        with self.db.get_session() as session:
            all_picks = session.query(
                SavedPick.pick_date, SavedPick.result, SavedPick.odds,
                SavedPick.kelly_stake_percentage, SavedPick.expected_value,
                SavedPick.market,
            ).filter(
                SavedPick.result.isnot(None), _live_only(), _valid_evidence()
            ).order_by(SavedPick.pick_date).all()
            if not all_picks:
                print("No settled picks found.")
                return
            rows = [
                {
                    "date": p.pick_date,
                    "result": p.result,
                    "odds": p.odds or 0.0,
                    "kelly": p.kelly_stake_percentage or 0.0,
                    "ev": p.expected_value or 0.0,
                    "market": p.market or "",
                }
                for p in all_picks
            ]

        # Group into calendar-month windows
        from collections import defaultdict
        by_month: dict = defaultdict(list)
        for row in rows:
            d = row["date"]
            key = f"{d.year}-{d.month:02d}" if d else "unknown"
            by_month[key].append(row)

        header = f"{'Month':<10} {'Picks':>6} {'W':>5} {'L':>5} {'Win%':>7} {'ROI%':>8} {'AvgOdds':>9} {'AvgEV%':>8}"
        print("\nRolling backtest — per-month performance")
        print("=" * len(header))
        print(header)
        print("-" * len(header))

        cumulative_staked = 0.0
        cumulative_profit = 0.0
        for month in sorted(by_month.keys()):
            picks = by_month[month]
            wins = sum(1 for p in picks if p["result"] == "win")
            losses = sum(1 for p in picks if p["result"] == "loss")
            total = wins + losses
            win_rate = wins / total if total else 0.0
            # ROI over decided picks only — 'void' (DNB push) refunds the stake.
            decided = [p for p in picks if p["result"] in ("win", "loss")]
            staked = sum(p["kelly"] for p in decided)
            profit = sum(
                p["kelly"] * (p["odds"] - 1) if p["result"] == "win" else -p["kelly"]
                for p in decided
            )
            roi = profit / staked if staked else 0.0
            avg_odds = sum(p["odds"] for p in picks) / len(picks) if picks else 0.0
            avg_ev = sum(p["ev"] for p in picks) / len(picks) if picks else 0.0
            cumulative_staked += staked
            cumulative_profit += profit
            print(
                f"{month:<10} {total:>6} {wins:>5} {losses:>5} "
                f"{win_rate:>7.1%} {roi:>8.1%} {avg_odds:>9.2f} {avg_ev:>7.1%}"
            )

        print("-" * len(header))
        cum_roi = cumulative_profit / cumulative_staked if cumulative_staked else 0.0
        total_wins = sum(1 for r in rows if r["result"] == "win")
        total_losses = sum(1 for r in rows if r["result"] == "loss")
        total_decided = total_wins + total_losses   # exclude void pushes
        print(
            f"{'ALL TIME':<10} {total_decided:>6} {total_wins:>5} {total_losses:>5} "
            f"{total_wins/total_decided if total_decided else 0:>7.1%} {cum_roi:>8.1%}"
        )

    async def tune_ensemble_weights(self):
        """Adjust ensemble weights based on recent prediction accuracy.

        Optimized: batch-loads all match data in one query, runs Poisson/Elo
        predictions in-memory (no per-pick DB round-trips or ML feature
        engineering). Completes in seconds instead of tens of minutes.
        """
        with self.db.get_session() as session:
            month_ago = date.today() - timedelta(days=30)
            rows = session.query(
                SavedPick.id, SavedPick.match_id, SavedPick.market,
                SavedPick.selection,
                SavedPick.actual_home_goals, SavedPick.actual_away_goals,
                SavedPick.pick_date,
            ).filter(
                SavedPick.result.isnot(None),
                SavedPick.pick_date >= month_ago,
                # Paper picks must not move ensemble weights: the frozen model
                # would drift while model_version stayed constant.
                _live_only(), _valid_evidence(),
            ).all()
            # Extract all needed attributes inside session to avoid detached-instance errors
            settled = [
                {
                    "pick_id": p.id,
                    "match_id": p.match_id,
                    "market": p.market,
                    "selection": p.selection,
                    "actual_home_goals": p.actual_home_goals,
                    "actual_away_goals": p.actual_away_goals,
                    "match_date": p.pick_date,
                }
                for p in rows
            ]

        if len(settled) < 10:
            logger.info(f"Not enough settled picks for tuning ({len(settled)}, need 10+)")
            return

        logger.info(f"Tuning on {len(settled)} settled picks")

        # ── Leak-resistant refit ─────────────────────────────────────────────
        # Refit Poisson/Elo using ONLY data older than the oldest settled pick,
        # so the accuracy we measure below isn't inflated by Poisson strengths
        # that already saw those outcomes. This is a one-time cost; after
        # tuning we restore the full-data fit so live prediction sees the
        # latest information.
        oldest_pick_date = min(
            (p["match_date"] for p in settled if p["match_date"]),
            default=None,
        )
        if oldest_pick_date is not None:
            try:
                logger.info(
                    f"Refitting Poisson/Elo on data before {oldest_pick_date} "
                    f"to avoid leakage during tuning"
                )
                self.predictor.fit(as_of_date=oldest_pick_date)
            except Exception as e:
                logger.warning(f"Leak-resistant refit failed, using current fit: {e}")

        # Batch-load all match data in one query to avoid per-pick DB round-trips
        match_ids = list({p["match_id"] for p in settled})
        match_data = {}  # match_id -> (home_team_id, away_team_id, league)
        with self.db.get_session() as session:
            matches = session.query(
                Match.id, Match.home_team_id, Match.away_team_id, Match.league,
            ).filter(id_in(session, Match.id, match_ids)).all()
            for m in matches:
                match_data[m.id] = (m.home_team_id, m.away_team_id, m.league or "")

        # Filter to 1X2 picks with valid match data and compute actual results
        outcomes = []  # list of (pick, home_id, away_id, league, actual_result)
        for pick in settled:
            if pick["market"] != "1X2":
                continue
            md = match_data.get(pick["match_id"])
            if not md:
                continue
            home_id, away_id, league = md
            hg, ag = pick["actual_home_goals"], pick["actual_away_goals"]
            if hg is None or ag is None:
                continue
            if hg > ag:
                actual = "home_win"
            elif hg == ag:
                actual = "draw"
            else:
                actual = "away_win"
            outcomes.append((pick, home_id, away_id, league, actual))

        if not outcomes:
            logger.info("No 1X2 outcomes to tune on")
            return

        # Cap total outcomes to the N most recent picks so the full loop stays
        # well inside the 10-minute CI timeout.  Poisson/Elo predictions are
        # in-memory but iterating 70+ outcomes + the leak-resistant refit was
        # already consuming most of the budget.  _ML_EVAL_CAP picks within that
        # window get real ML feature evaluation.
        _TUNE_PICK_CAP = 40
        _ML_EVAL_CAP = 15
        if len(outcomes) > _TUNE_PICK_CAP:
            outcomes = outcomes[-_TUNE_PICK_CAP:]
            logger.info(f"  Tuning: capped to most recent {_TUNE_PICK_CAP} 1X2 outcomes")

        # Preload team history for the ML-evaluated picks so create_features()
        # uses the cache instead of per-pick DB queries.
        ml_eval_start = max(0, len(outcomes) - _ML_EVAL_CAP) if self.predictor.ml_models.is_fitted else len(outcomes)
        if self.predictor.ml_models.is_fitted and ml_eval_start < len(outcomes):
            _ml_match_ids = [outcomes[i][0]["match_id"] for i in range(ml_eval_start, len(outcomes))]
            try:
                self.feature_engineer.preload_batch(
                    _ml_match_ids, cap_per_team=200, cutoff_days=0
                )
                logger.debug(f"  Tuning preload: {len(self.feature_engineer._preload_cache.get('team_history', {}))} teams cached for ML eval")
            except Exception as _pre_err:
                logger.debug(f"  Tuning preload failed (falling back to per-pick queries): {_pre_err}")

        # Single pass: accuracy + calibration data + weight-learner updates
        model_correct = {"poisson": 0, "elo": 0, "ml": 0}
        model_total = {"poisson": 0, "elo": 0, "ml": 0}
        model_predictions: dict = {"poisson": [], "elo": [], "ml": []}
        model_logloss: dict = {"poisson": [], "elo": [], "ml": []}
        ensemble_correct = 0
        ensemble_total = 0
        bayesian = self.predictor.bayesian_weights
        sel_map = {"Home Win": "home_win", "Draw": "draw", "Away Win": "away_win"}
        keys_1x2 = ["home_win", "draw", "away_win"]

        from src.models.bayesian_weights import observation_key as _obs_key

        def _nll(p: float) -> float:
            """Negative log-likelihood of the actual outcome, clipped."""
            return -math.log(min(max(float(p), 1e-6), 1.0))

        # ML look-ahead guard. Poisson/Elo were refit as-of the oldest settled
        # pick above, so every match below is genuinely out-of-sample for them.
        # The ML pickles were NOT refit — they are whatever `--train` last
        # produced, and if that was after a match then that match was in its
        # training set. Feeding such a pick to the weight learner would hand ML
        # a look-ahead advantage in the very comparison that sets its weight
        # (audit finding L1). Only matches strictly after `trained_at` count.
        _ml_trained_at = None
        _ml_ta_raw = getattr(self.predictor.ml_models, "trained_at", None)
        if _ml_ta_raw:
            try:
                _ml_dt = datetime.fromisoformat(_ml_ta_raw)
                _ml_trained_at = (_ml_dt.date() if hasattr(_ml_dt, "date") else _ml_dt)
            except Exception:
                _ml_trained_at = None
        _ml_skipped_leak = 0

        for i, (pick, home_id, away_id, league, actual) in enumerate(outcomes):
            if i % 50 == 0:
                logger.info(f"  Tuning: {i}/{len(outcomes)} 1X2 picks processed")

            _delta = self.predictor.elo.league_delta(home_id, away_id, league)
            poisson_pred = self.predictor.poisson.predict(
                home_id, away_id, league=league, strength_delta=_delta)
            elo_pred = self.predictor.elo.predict(home_id, away_id, league=league)

            # --- Accuracy ---
            for model_name, pred in [("poisson", poisson_pred), ("elo", elo_pred)]:
                best = max(keys_1x2, key=lambda k: pred.get(k, 0))
                model_total[model_name] += 1
                if best == actual:
                    model_correct[model_name] += 1

            # --- ML accuracy on a capped subset (fitted models only) ---
            ml_pred = None
            if i >= ml_eval_start:
                try:
                    feats = await self.feature_engineer.create_features(
                        pick["match_id"],
                        as_of_date=pick["match_date"],
                        for_training=True,
                    )
                    if feats:
                        vec = self.feature_engineer.create_feature_vector(feats)
                        names = self.feature_engineer.get_feature_names(feats)
                        ml_predictions = self.predictor.ml_models.predict(
                            vec, feature_names=names
                        )
                        ml_pred = ml_predictions.get("ml_average")
                except Exception as _ml_err:
                    logger.debug(f"ML eval failed for pick: {_ml_err}")

            days_ago = (date.today() - pick["match_date"]).days if pick["match_date"] else 0
            obs = _obs_key(pick_id=pick.get("pick_id"), match_id=pick["match_id"],
                           market=pick["market"], selection=pick["selection"])

            if ml_pred:
                ml_best = max(keys_1x2, key=lambda k: ml_pred.get(k, 0))
                model_total["ml"] += 1
                if ml_best == actual:
                    model_correct["ml"] += 1
                model_predictions["ml"].append(
                    (ml_pred.get(ml_best, 0.33), 1 if ml_best == actual else 0)
                )
                _ml_loss = _nll(ml_pred.get(actual, 1e-6))
                model_logloss["ml"].append(_ml_loss)
                # Only feed the learner matches the ML model could NOT have seen.
                _ml_oos = (
                    _ml_trained_at is None
                    or pick["match_date"] is None
                    or pick["match_date"] > _ml_trained_at
                )
                if _ml_oos:
                    bayesian.update(league, "ml", _ml_loss, days_ago,
                                    market="1X2", obs_key=obs)
                else:
                    _ml_skipped_leak += 1

            # --- Calibration data ---
            p_best_key = max(keys_1x2, key=lambda k: poisson_pred.get(k, 0))
            model_predictions["poisson"].append(
                (poisson_pred.get(p_best_key, 0.33), 1 if p_best_key == actual else 0)
            )
            e_best_key = max(keys_1x2, key=lambda k: elo_pred.get(k, 0))
            model_predictions["elo"].append(
                (elo_pred.get(e_best_key, 0.33), 1 if e_best_key == actual else 0)
            )

            # --- Ensemble accuracy ---
            if sel_map.get(pick["selection"]) == actual:
                ensemble_correct += 1
            ensemble_total += 1

            # --- Weight-learner updates: 1X2 log-loss ------------------------
            # Log-loss, not argmax-correctness. A proper scoring rule is what
            # ensemble weights should optimise; accuracy is blind to calibration
            # and — because the draw is almost never any model's argmax — blind
            # to a third of the outcome space.
            _p_loss = _nll(poisson_pred.get(actual, 1e-6))
            _e_loss = _nll(elo_pred.get(actual, 1e-6))
            model_logloss["poisson"].append(_p_loss)
            model_logloss["elo"].append(_e_loss)
            bayesian.update(league, "poisson", _p_loss, days_ago,
                            market="1X2", obs_key=obs)
            bayesian.update(league, "elo", _e_loss, days_ago,
                            market="1X2", obs_key=obs)

            # --- Weight-learner updates: goals log-loss ----------------------
            # This lands ONLY in the "goals" scope. Under the old learner the
            # same call also wrote the market-agnostic league and global buckets,
            # so over/under accuracy moved the 1X2 weights and Poisson accrued
            # twice Elo's observation count (audit: 872 vs 436).
            hg, ag = pick["actual_home_goals"], pick["actual_away_goals"]
            if hg is not None and ag is not None:
                actual_over25 = (hg + ag) > 2.5
                _p_o25 = poisson_pred.get("over_2.5", 0.5)
                bayesian.update(
                    league, "poisson",
                    _nll(_p_o25 if actual_over25 else 1.0 - _p_o25),
                    days_ago, market="goals", obs_key=obs,
                )

        logger.info(f"  Tuning: {len(outcomes)}/{len(outcomes)} 1X2 picks processed")
        if _ml_skipped_leak:
            logger.info(
                f"  Weight learner: skipped {_ml_skipped_leak} ML observation(s) on "
                f"matches at/before the model's trained_at ({_ml_trained_at}) — "
                f"they were in its training set, so they are not out-of-sample"
            )

        # Mean 1X2 log-loss per model — the quantity the weight learner now
        # optimises, logged so the weights it produces are explicable.
        _ll_summary = {
            m: round(sum(v) / len(v), 4) for m, v in model_logloss.items() if v
        }
        if _ll_summary:
            logger.info(f"Mean 1X2 log-loss (lower is better): {_ll_summary}")

        # Release tuning preload cache — it's only needed for this loop
        self.feature_engineer._preload_cache = None

        # Calculate accuracy per model
        accuracies = {}
        for model in ["poisson", "elo", "ml"]:
            if model_total[model] > 0:
                accuracies[model] = model_correct[model] / model_total[model]
            else:
                accuracies[model] = 0.0

        if sum(accuracies.values()) == 0:
            logger.info("No accuracy data to tune weights")
            return

        if ensemble_total > 0:
            accuracies["ensemble"] = ensemble_correct / ensemble_total

        # Normalize to get new weights (exclude ensemble from weight calc)
        base_models = {k: v for k, v in accuracies.items() if k != "ensemble"}
        total_acc = sum(base_models.values())
        if total_acc == 0:
            logger.info("No accuracy data to tune weights (all models 0)")
            return

        # ML weight: when ML models are fitted, the loop above evaluated a
        # capped sample (last 80 picks) and accuracies["ml"] holds a real
        # accuracy. If for some reason no samples ran (e.g. all feature builds
        # failed) we fall back to a proxy derived from Poisson/Elo accuracy
        # so ML still contributes a non-zero weight.
        ml_is_proxy = False
        if self.predictor.ml_models.is_fitted and accuracies["ml"] == 0.0:
            avg_pe = (accuracies["poisson"] + accuracies["elo"]) / 2
            accuracies["ml"] = avg_pe * 0.6  # slight discount vs proven models
            base_models["ml"] = accuracies["ml"]
            total_acc = sum(base_models.values())
            ml_is_proxy = True  # proxy value — gate must not apply threshold check

        # Diagnostic snapshot of model accuracies — Bayesian per-league weights
        # are the sole runtime weights, so this dict is for logging/CLI display only.
        new_weights = {
            "poisson": round(base_models["poisson"] / total_acc, 3),
            "elo": round(base_models["elo"] / total_acc, 3),
            "xgboost": round((base_models["ml"] / total_acc) * 0.6, 3),
            "random_forest": round((base_models["ml"] / total_acc) * 0.4, 3),
        }
        logger.info(f"Aggregate model accuracies (1X2): {accuracies}")
        logger.info(f"Diagnostic weight ratios (not used at runtime): {new_weights}")

        # Model Confidence Calibration from data collected above.
        # Floors at 0.85 (max 15% weight reduction) and requires ≥5 samples/bin
        # to avoid noisy estimates from sparse data.  New factors are blended
        # 70/30 with the previous run's factors (EMA) to prevent jumpy adjustments
        # when a single bad streak skews a bin.
        try:
            cal_path = Path("data/models/calibration.json")
            # Load previous factors for EMA smoothing
            prev_cal: dict = {}
            try:
                if cal_path.exists():
                    prev_cal = json.loads(cal_path.read_text())
            except Exception:
                pass

            cal_factors = {}
            for model, data in model_predictions.items():
                if len(data) < 15:
                    cal_factors[model] = 1.0
                    continue
                bins = [(0.33, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 1.01)]
                total_error = 0.0
                n_bins_used = 0
                for lo, hi in bins:
                    in_bin = [(p, h) for p, h in data if lo <= p < hi]
                    if len(in_bin) < 5:  # require ≥5 samples for a reliable bin estimate
                        continue
                    mean_pred = sum(p for p, _ in in_bin) / len(in_bin)
                    mean_hit = sum(h for _, h in in_bin) / len(in_bin)
                    total_error += abs(mean_pred - mean_hit)
                    n_bins_used += 1
                if n_bins_used > 0:
                    avg_cal_error = total_error / n_bins_used
                    # Floor at 0.85 — cap max weight reduction at 15% so sparse
                    # data can't drive models to near-zero influence.
                    raw_factor = round(max(0.85, 1.0 - avg_cal_error), 3)
                    # EMA: blend 70% new estimate with 30% previous to dampen
                    # run-to-run volatility from small sample noise.
                    prev = prev_cal.get(model, raw_factor)
                    cal_factors[model] = round(0.7 * raw_factor + 0.3 * prev, 3)
                else:
                    cal_factors[model] = 1.0

            self._apply_ml_calibration_gate(accuracies, cal_factors, prev_cal, ml_is_proxy=ml_is_proxy)

            # Poisson weight floor: when Poisson clearly outperforms the ensemble
            # (>5pp gap), protect it from calibration discount.  Without this floor,
            # a short-run calibration error can inadvertently suppress the best
            # individual model while ML (or other noisy models) dominate.
            poisson_acc = accuracies.get("poisson", 0.0)
            ensemble_acc = accuracies.get("ensemble", 0.0)
            if poisson_acc > ensemble_acc + 0.05 and cal_factors.get("poisson", 1.0) < 1.0:
                cal_factors["poisson"] = 1.0
                logger.info(
                    f"Poisson floor applied: Poisson {poisson_acc:.1%} > "
                    f"ensemble {ensemble_acc:.1%} (+5pp) — calibration restored to 1.0"
                )

            # Elo weight floor: same logic as Poisson — protect Elo when it clearly
            # outperforms the blended ensemble.
            elo_acc = accuracies.get("elo", 0.0)
            if elo_acc > ensemble_acc + 0.05 and cal_factors.get("elo", 1.0) < 1.0:
                cal_factors["elo"] = 1.0
                logger.info(
                    f"Elo floor applied: Elo {elo_acc:.1%} > "
                    f"ensemble {ensemble_acc:.1%} (+5pp) — calibration restored to 1.0"
                )

            # Alert operators via Telegram when ML is excluded (AC1 of Story 4.2)
            if cal_factors.get("ml", 1.0) == 0.0:
                ml_acc = accuracies.get("ml", 0.0)
                try:
                    await self.telegram.send_alert(
                        f"⚠️ ML training produced a below-threshold model "
                        f"(accuracy {ml_acc:.1%}). "
                        f"ML excluded from ensemble — check training data quality."
                    )
                except Exception as _tg_err:
                    logger.warning(f"Failed to send ML training failure Telegram alert: {_tg_err}")

            cal_path.parent.mkdir(parents=True, exist_ok=True)
            cal_path.write_text(json.dumps(cal_factors, indent=2))
            self.predictor.calibration_factors.update(cal_factors)
            logger.info(f"Calibration factors: {cal_factors}")

            # Persist model accuracies so get_daily_picks() can apply Poisson/Elo
            # floors at load time even when tune_ensemble_weights() didn't run this CI cycle.
            _acc_path = Path("data/models/model_accuracies.json")
            try:
                _acc_path.write_text(json.dumps(accuracies, indent=2))
            except Exception as _ae:
                logger.warning(f"Could not persist model accuracies: {_ae}")

            # Reset ML zero-count when ML accuracy recovers (Story 7.3 AC3)
            if cal_factors.get("ml", 0.0) > 0.0:
                self._reset_ml_zero_count()
        except Exception as e:
            logger.warning(f"Calibration computation failed: {e}")

        # Save the loss-based ensemble weights (updated in the main loop above).
        # Scope keys are "<market>::<league>"; the market-wide bucket uses the
        # __global__ league sentinel.
        bayesian.save()
        bw_summary = bayesian.get_league_summary()
        _global_scopes = {k: v for k, v in bw_summary.items() if k.endswith("__global__")}
        logger.info(
            f"Ensemble weights updated: {len(bw_summary)} scopes "
            f"({len(bw_summary) - len(_global_scopes)} league-specific)"
        )
        for scope, info in _global_scopes.items():
            logger.info(
                f"  {scope}: weights={info['weights']} "
                f"n_eff={info['n_eff']} mean_loss={info['mean_loss']}"
            )
        for scope, info in bw_summary.items():
            if scope not in _global_scopes:
                logger.debug(
                    f"  {scope}: {info['weights']} (n_eff={info['n_eff']})")

        # Restore the full-data fit so live prediction sees the latest information.
        # (We refit on as_of_date=oldest_pick_date earlier to avoid look-ahead leakage.)
        if oldest_pick_date is not None:
            try:
                self.predictor.fit()
                self.feature_engineer.elo_ratings = self.predictor.elo.ratings
                logger.debug("Restored full-data Poisson/Elo fit after tuning")
            except Exception as e:
                logger.warning(f"Failed to restore full-data fit after tuning: {e}")

        return {"weights": new_weights, "accuracies": accuracies}

    async def train_ml_models(self, max_samples: int = 2000):
        """Train ML models on historical match data.

        Extracts features from completed matches, creates labels from results,
        and trains XGBoost/RandomForest/LogisticRegression models.

        Args:
            max_samples: Maximum matches to use for training (most recent).
                         More = better accuracy but slower. Default 2000.
        """
        logger.info("Starting ML model training...")

        # Fit Poisson/Elo first (needed for feature context) — skip if already fitted
        # (e.g. when called from learn_from_settled which fits before calling us)
        if not self.predictor.poisson._team_strengths:
            self.predictor.fit()
            self.feature_engineer.elo_ratings = self.predictor.elo.ratings

        # Get most recent completed matches with results
        with self.db.get_session() as session:
            matches = session.query(
                Match.id, Match.home_goals, Match.away_goals, Match.match_date,
            ).filter(
                Match.is_fixture == False,
                Match.home_goals.isnot(None),
                Match.training_exclusion_reason.is_(None),  # s5.3 — learns/measures
                Match.away_goals.isnot(None),
            ).order_by(Match.match_date.desc(), Match.id.asc()).limit(max_samples).all()

            # Reverse to chronological order (oldest first) for time-series CV
            match_data = [
                {
                    "id": m.id,
                    "home_goals": m.home_goals,
                    "away_goals": m.away_goals,
                    "match_date": m.match_date,
                }
                for m in reversed(matches)
            ]

        logger.info(f"Using {len(match_data)} most recent matches for training")

        if len(match_data) < 50:
            logger.warning(f"Not enough matches for ML training ({len(match_data)}, need 50+)")
            return

        # Bulk-preload all team history for all training matches in 3 queries.
        # With no date cutoff (cutoff_days=0) and a larger cap (200/team), the
        # cache covers as_of_date filtering in Python — eliminates per-sample
        # form/H2H/xG/referee DB round-trips.  On Neon (50ms RTT) this turns
        # ~10-13 queries × 500 samples = ~25,000ms into 3 queries + Python loops.
        _all_train_ids = [md["id"] for md in match_data]
        try:
            self.feature_engineer.preload_batch(
                _all_train_ids, cap_per_team=200, cutoff_days=0
            )
            logger.info(
                f"Training preload complete: "
                f"{len(self.feature_engineer._preload_cache.get('team_history', {}))} teams cached"
            )
        except Exception as _pre_err:
            logger.warning(f"Training preload failed (falling back to per-sample queries): {_pre_err}")

        # Build feature matrix and labels — process in parallel batches
        # Hard time budget prevents ML training from blowing the CI timeout.
        import time as _timer
        _ML_TRAIN_BUDGET_S = 2700  # 45 minutes (raised from 30 to allow full 500-sample runs)
        _ml_start = _timer.monotonic()
        _ml_deadline = _ml_start + _ML_TRAIN_BUDGET_S

        # Clear standings cache so monthly-coarsened keys start fresh
        self.feature_engineer.team_features.clear_standings_cache()

        X_list = []
        y_list = []        # 1X2: 0=away, 1=draw, 2=home
        y_goals_list = []  # over/under 2.5: 1=over, 0=under/equal
        feature_names = None
        skipped = 0
        # Neon PostgreSQL has ~50ms network latency per query; limit concurrency
        # to avoid connection pool exhaustion. SQLite is local so 50 is fine.
        BATCH_SIZE = 10 if self.db.is_postgres else 50

        _budget_exhausted = False
        for batch_start in range(0, len(match_data), BATCH_SIZE):
            if _timer.monotonic() > _ml_deadline:
                _budget_exhausted = True
                logger.warning(
                    f"ML training time budget exhausted ({_ML_TRAIN_BUDGET_S // 60} min) "
                    f"after {len(X_list)} valid samples — proceeding with partial data"
                )
                break

            batch = match_data[batch_start:batch_start + BATCH_SIZE]

            # Fan out: compute features for all matches in the batch concurrently.
            # for_training=True skips weather/news API calls and coarsens
            # league standings cache to monthly → ~6x fewer DB queries per match.
            # create_features with for_training=True is effectively synchronous
            # (no HTTP calls), so we use run_in_executor to parallelize the
            # synchronous DB queries across threads instead of blocking the
            # event loop with asyncio.gather on sync work.
            import functools
            _loop = asyncio.get_event_loop()

            async def _features_in_thread(md):
                return await _loop.run_in_executor(
                    None,
                    functools.partial(
                        _sync_create_features,
                        self.feature_engineer, md["id"], md["match_date"],
                    ),
                )

            batch_results = await asyncio.gather(
                *(_features_in_thread(md) for md in batch),
                return_exceptions=True,
            )

            for md, result in zip(batch, batch_results):
                if isinstance(result, Exception) or not result:
                    skipped += 1
                    continue

                features = result
                vec = self.feature_engineer.create_feature_vector(features)
                if feature_names is None:
                    feature_names = self.feature_engineer.get_feature_names(features)

                if feature_names and len(vec) == len(feature_names):
                    X_list.append(vec)
                    if md["home_goals"] > md["away_goals"]:
                        y_list.append(2)
                    elif md["home_goals"] == md["away_goals"]:
                        y_list.append(1)
                    else:
                        y_list.append(0)
                    # Over 2.5 label: total goals > 2 (integer goals, so >2 means >=3)
                    y_goals_list.append(
                        1 if (md["home_goals"] + md["away_goals"]) > 2 else 0
                    )
                else:
                    skipped += 1

            processed = min(batch_start + BATCH_SIZE, len(match_data))
            if processed % 25 == 0 or processed == len(match_data):
                logger.info(f"Processed {processed}/{len(match_data)} matches ({len(X_list)} valid)...")

        # Throughput summary (AC2 of Story 4.3)
        _elapsed_min = (_timer.monotonic() - _ml_start) / 60
        _rate = len(X_list) / _elapsed_min if _elapsed_min > 0 else 0
        logger.info(
            f"Training throughput: {len(X_list)} samples in {_elapsed_min:.1f}min "
            f"({_rate:.1f} samples/min)"
        )
        if _budget_exhausted:
            _target = len(match_data)
            _pct = len(X_list) / _target * 100 if _target > 0 else 0
            _alert_msg = (
                f"⚠️ ML training budget exhausted at {len(X_list)}/{_target} samples "
                f"({_pct:.0f}%). Throughput: {_rate:.1f} samples/min."
            )
            logger.warning(_alert_msg)
            try:
                await self.telegram.send_alert(_alert_msg)
            except Exception as _tg_err:
                logger.warning(f"Failed to send training budget alert: {_tg_err}")

        if len(X_list) < 50:
            logger.warning(f"Only {len(X_list)} valid samples (skipped {skipped}), need 50+")
            return

        X = np.array(X_list)
        y = np.array(y_list)
        y_goals = np.array(y_goals_list)

        # Log 1X2 class distribution — helps diagnose if ML predicts only majority class
        _label_names = {0: "Away", 1: "Draw", 2: "Home"}
        _class_counts = {_label_names[c]: int(np.sum(y == c)) for c in [0, 1, 2]}
        _class_pcts = {k: f"{v/len(y):.1%}" for k, v in _class_counts.items()}
        logger.info(
            f"1X2 class distribution ({len(y)} samples): "
            + ", ".join(f"{k}={v} ({_class_pcts[k]})" for k, v in _class_counts.items())
        )

        logger.info(f"Training on {len(X)} samples, {X.shape[1]} features (skipped {skipped})")

        # Train 1X2 models
        self.predictor.ml_models.fit(X, y, feature_names)
        self.predictor.ml_models.save()

        # Per-class precision/recall, forward-chained so train always precedes test.
        # Delegated to MLModels.cross_val_report — the old inline version read a
        # non-existent `_models` attribute and never once executed (the except
        # swallowed the AttributeError), and its KFold(shuffle=False) split let
        # later folds train on data after earlier folds' test rows.
        try:
            _report = self.predictor.ml_models.cross_val_report(X, y, feature_names)
            if _report:
                for cls in ("Away", "Draw", "Home"):
                    r = _report.get(cls)
                    if not r:
                        continue
                    logger.info(
                        f"  1X2 CV [{cls}]: precision={r.get('precision', 0):.2f} "
                        f"recall={r.get('recall', 0):.2f} f1={r.get('f1-score', 0):.2f} "
                        f"support={int(r.get('support', 0))}"
                    )
                logger.info(f"  1X2 CV accuracy={_report.get('accuracy', 0):.3f}")
            else:
                logger.info("  1X2 CV report skipped (too few samples or no models)")
        except Exception as _cv_err:
            logger.warning(f"1X2 CV classification report failed: {_cv_err}")

        # Log feature importance
        importance = self.predictor.ml_models.get_feature_importance()
        for model_name, features in importance.items():
            top5 = features[:5]
            logger.info(f"{model_name} top features: {', '.join(f'{n}={v:.3f}' for n, v in top5)}")

        # Train dedicated over/under 2.5 goals model
        over25_rate = float(np.mean(y_goals))
        logger.info(
            f"Training GoalsMLModel: over 2.5 base rate = {over25_rate:.1%} "
            f"({int(y_goals.sum())}/{len(y_goals)} matches)"
        )
        self.predictor.goals_model.fit(X, y_goals, feature_names)
        self.predictor.goals_model.save()

        # GoalsML accuracy gate: if the model cannot beat the majority-class baseline
        # (predicting the more common outcome every time) it is actively hurting
        # over/under predictions. Disable its blend weight for this session.
        try:
            _goals_val_acc = getattr(self.predictor.goals_model, "last_val_accuracy", None)
            _goals_baseline = getattr(self.predictor.goals_model, "last_majority_baseline", None)
            if _goals_val_acc is not None and _goals_baseline is not None:
                self.predictor.goals_ml_accuracy = _goals_val_acc
                self.predictor.goals_ml_majority_baseline = _goals_baseline
                if _goals_val_acc < _goals_baseline:
                    self.predictor.goals_ml_disabled = True
                    logger.warning(
                        f"GoalsML blend DISABLED: val accuracy {_goals_val_acc:.1%} < "
                        f"majority baseline {_goals_baseline:.1%} — "
                        f"model adds noise; Poisson+bookmaker used for over/under"
                    )
                else:
                    self.predictor.goals_ml_disabled = False
                    logger.info(
                        f"GoalsML blend active: val accuracy {_goals_val_acc:.1%} vs "
                        f"majority baseline {_goals_baseline:.1%}"
                    )
        except Exception as _gate_err:
            logger.warning(f"GoalsML accuracy gate check failed (non-fatal): {_gate_err}")

        # Free the training preload cache — it holds history for all training teams
        # and is no longer needed now that feature extraction is done.
        self.feature_engineer._preload_cache = None

        logger.info("ML model training complete")

        # If a previous tune_ensemble_weights() zeroed-out ML calibration and wrote
        # ml: 0.0 to disk, reset it now so the --picks step (which runs after --train
        # in CI) uses the freshly trained model instead of silently excluding ML.
        # The next tune call will re-evaluate the model's actual accuracy and re-apply
        # the gate if it genuinely underperforms.
        _cal_path = Path("data/models/calibration.json")
        try:
            if _cal_path.exists():
                _cal = json.loads(_cal_path.read_text())
                _prev_ml_cal = _cal.get("ml", 1.0)
                if _prev_ml_cal < 1.0:
                    if _budget_exhausted:
                        logger.warning(
                            f"ML calibration NOT reset (training budget-exhausted at "
                            f"{len(X_list)}/{len(match_data)} samples) — "
                            f"ml={_prev_ml_cal} calibration remains until a full training run"
                        )
                    else:
                        # Only restore ML to full weight when the freshly-trained model
                        # actually beats the naive majority-class baseline.  If it doesn't,
                        # keep the previous gate discount so --picks doesn't accidentally
                        # inherit a below-baseline model.
                        _val_acc = getattr(self.predictor.ml_models, "last_val_accuracy", None)
                        _majority = getattr(self.predictor.ml_models, "last_majority_baseline", None)
                        _beats_baseline = (
                            _val_acc is not None
                            and _majority is not None
                            and _val_acc > _majority
                        )
                        if _beats_baseline:
                            _cal["ml"] = 1.0
                            _cal_path.write_text(json.dumps(_cal, indent=2))
                            self.predictor.calibration_factors["ml"] = 1.0
                            logger.info(
                                f"ML calibration restored to 1.0 after retraining "
                                f"(val_acc={_val_acc:.1%} > majority_baseline={_majority:.1%})"
                            )
                        elif _val_acc is not None:
                            # Model trained but doesn't beat baseline — apply partial discount
                            # so it contributes a little rather than being silently reset to full
                            _new_ml = 0.6 if _prev_ml_cal == 0.0 else _prev_ml_cal
                            _cal["ml"] = _new_ml
                            _cal_path.write_text(json.dumps(_cal, indent=2))
                            self.predictor.calibration_factors["ml"] = _new_ml
                            logger.warning(
                                f"ML val_acc={_val_acc:.1%} does not beat majority "
                                f"baseline={_majority:.1%} — keeping partial discount ml={_new_ml}"
                            )
                        else:
                            # No val accuracy recorded (e.g. training skipped validation step)
                            # — keep the gate's existing decision rather than guessing
                            logger.info(
                                f"ML calibration unchanged (ml={_prev_ml_cal}) — "
                                f"no validation accuracy available from fresh training run"
                            )
        except Exception as _ce:
            logger.warning(f"Could not update ML calibration after training: {_ce}")

    def _ml_models_stale(self, max_age_days: int = 3) -> bool:
        """Check if ML models are older than max_age_days and need retraining.

        Checks both the 1X2 classifier and the GoalsMLModel — if either is
        stale (or never trained), returns True so both get retrained together.
        """
        from datetime import timezone

        for label, model in [
            ("1X2", self.predictor.ml_models),
            ("Goals", self.predictor.goals_model),
        ]:
            trained_at = getattr(model, "trained_at", None)
            if not trained_at:
                logger.debug(f"ML model '{label}' has no trained_at — treating as stale")
                return True
            try:
                trained_dt = datetime.fromisoformat(trained_at)
                if trained_dt.tzinfo is not None:
                    trained_dt = trained_dt.replace(tzinfo=None)
                age_days = (utcnow() - trained_dt).days
                if age_days >= max_age_days:
                    return True
            except Exception as e:
                logger.warning(f"ML model '{label}' trained_at parse failed ({trained_at!r}): {e}")
                return True
        return False

    async def learn_from_settled(self):
        """Post-settlement learning: update all model feedback loops.

        Called automatically after settle_predictions() to ensure every CI
        run learns from newly settled picks without requiring a separate
        --tune command. This closes the feedback loop so models improve
        workflow-to-workflow.

        Steps (with dependency awareness):
        1. Fit Poisson/Elo on latest match results
        2. Tune ensemble weights (depends on step 1 — uses fresh Poisson strengths)
        3. Auto-calibrate EV threshold (persisted)
        4. Retrain ML models if stale (>3 days since last training)
        """
        logger.info("Post-settlement learning: updating model feedback loops")

        # 1. Refit Poisson/Elo with latest results
        poisson_ok = False
        try:
            self.predictor.fit()
            self.feature_engineer.elo_ratings = self.predictor.elo.ratings
            poisson_ok = True
            logger.info("Poisson/Elo refitted with latest results")
        except Exception as e:
            logger.warning(f"Poisson/Elo refit failed: {e}")

        # 2. Tune ensemble weights + Bayesian weights + calibration
        # Skip if Poisson refit failed — tuning on stale weights would be misleading
        if poisson_ok:
            try:
                logger.info("Starting ensemble weight tuning (may take several minutes)...")
                result = await asyncio.wait_for(
                    self.tune_ensemble_weights(),
                    timeout=600,  # 10 min max — prevent CI hangs
                )
                if result:
                    logger.info(
                        f"Ensemble weights tuned: {result['weights']} "
                        f"(accuracies: {result['accuracies']})"
                    )
            except asyncio.TimeoutError:
                logger.warning("Ensemble weight tuning timed out after 10 min — skipping")
            except Exception as e:
                logger.warning(f"Ensemble weight tuning failed: {e}")
        else:
            logger.warning("Skipping ensemble tuning — Poisson refit failed")

        # 3. EV threshold calibration (persisted to disk)
        try:
            self._recent_roi = None
            self._auto_calibrate_ev_threshold()
            _settle_roi = getattr(self, "_recent_roi", None)
            if _settle_roi is not None and _settle_roi < -0.15:
                _cold_msg = (
                    f"⚠️ Cold streak alert: ROI={_settle_roi:+.1%} over last "
                    f"{getattr(self, '_recent_roi_n', '?')} settled picks — "
                    f"model is underperforming. EV threshold tightened to "
                    f"{self.value_calculator.min_ev:.1%}. Monitor picks closely."
                )
                logger.warning(_cold_msg)
                if not _cold_streak_alerted_today():
                    try:
                        await self.telegram.send_alert(_cold_msg)
                        _mark_cold_streak_alerted()
                    except Exception:
                        pass
        except Exception as e:
            logger.warning(f"EV calibration failed: {e}")

        # 3.4. Isotonic probability calibration: refit from all settled picks and
        # persist (DORMANT unless models.probability_calibration_enabled — the
        # 2026-07-21 acceptance backtest showed current predictions are already
        # calibrated; see docs/calibration-plan.md). Also log a drift check on
        # the last ~30 days so returning overconfidence is visible in CI logs.
        try:
            from src.models.probability_calibration import (
                ProbabilityCalibrator, SELECTION_FAMILY)
            _pc = ProbabilityCalibrator()
            if _pc.fit_from_db(self.db):
                _pc.save()
                self.predictor.prob_calibrator = _pc
            from datetime import timedelta as _td
            _cut = date.today() - _td(days=30)
            with self.db.get_session() as _s:
                _recent = _s.query(
                    SavedPick.predicted_probability, SavedPick.result
                ).filter(SavedPick.result.in_(["win", "loss"]),
                         SavedPick.pick_date >= _cut, _live_only(), _valid_evidence()).all()
            if len(_recent) >= 25:
                _pred = sum(float(p) for p, _ in _recent) / len(_recent)
                _act = sum(1 for _, r in _recent if r == "win") / len(_recent)
                _gap = _act - _pred
                _msg = (f"Calibration drift check (last 30d, n={len(_recent)}): "
                        f"avg predicted {_pred:.0%} vs actual {_act:.0%} "
                        f"(gap {_gap:+.0%})")
                if _gap < -0.05:
                    logger.warning(_msg + " — overconfidence returning; consider "
                                   "models.probability_calibration_enabled: true")
                else:
                    logger.info(_msg)
        except Exception as e:
            logger.warning(f"Probability calibration refit failed: {e}")

        # 3.5. Per-market calibration from pick outcomes (goals/BTTS markets).
        # Uses SavedPick.predicted_probability vs actual win/loss to measure how
        # well-calibrated the ensemble is per market — supplements the 1X2-only
        # calibration computed inside tune_ensemble_weights().
        try:
            self.calibrate_from_pick_outcomes()
        except Exception as e:
            logger.warning(f"Pick calibration failed: {e}")

        # 4. ML retrain is deferred to --train or --update (takes ~11 min,
        # too expensive for --settle which runs under a 25-min CI timeout).
        max_age = self.config.get("models.ml_retrain_days", 3)
        if self._ml_models_stale(max_age_days=max_age):
            stale_info = getattr(self.predictor.ml_models, "trained_at", "never")
            logger.info(
                f"ML models stale (last trained: {stale_info}) — "
                f"skipping retrain during settle, will retrain on next --train/--update"
            )

        # Claude added-value telemetry: how the picks Claude CHANGED actually did
        # vs what the model alone wanted. This is the number that tells us whether
        # the base model could stand on its own without the review.
        try:
            _cav = self.get_claude_added_value(days=60)
            if _cav:
                logger.info(
                    f"Claude added-value (60d, {_cav['n_change']} CHANGE picks): "
                    f"Claude's final {_cav['final_win_rate']:.0%} vs the model's "
                    f"original {_cav['model_orig_win_rate']:.0%} "
                    f"({_cav['delta_pp']:+.1f}pp) — positive = review still earning "
                    f"its keep; near-zero = model can increasingly stand alone"
                )
        except Exception as _cav_e:
            logger.debug(f"Claude added-value telemetry skipped: {_cav_e}")

        logger.info("Post-settlement learning complete")

    def calibrate_from_pick_outcomes(self) -> dict:
        """Compute per-market calibration factors from settled pick history.

        Compares SavedPick.predicted_probability against actual win/loss outcomes
        for goals and BTTS markets. Produces a per-market calibration factor stored
        in data/models/pick_calibration.json and applied by EnsemblePredictor.predict()
        via center-shrink (factor<1 means model is overconfident → shrink toward 0.5).

        1X2 calibration is handled separately by tune_ensemble_weights() (per-model).
        This method fills the gap for goals/BTTS markets which have no per-model loop.

        Returns:
            Dict of {market_key: factor} written to disk.
        """
        lookback = date.today() - timedelta(days=90)
        with self.db.get_session() as session:
            picks = session.query(SavedPick).filter(
                SavedPick.result.isnot(None),
                SavedPick.result != "void",
                SavedPick.predicted_probability.isnot(None),
                SavedPick.pick_date >= lookback,
                _live_only(), _valid_evidence(),
            ).all()
            pick_data = [
                {
                    "market": p.market,
                    "selection": p.selection,
                    "prob": p.predicted_probability,
                    "win": 1 if p.result == "win" else 0,
                }
                for p in picks
            ]

        # Convert picks to (P(canonical_direction), actual) pairs.
        # Canonical direction: over_2.5 = P(over 2.5 goals), btts = P(BTTS yes),
        #                      over_1.5 = P(over 1.5 goals).
        # "Under" and "No" picks are inverted so all data points share the same axis.
        market_pairs: dict = {}
        for d in pick_data:
            mkt = d["market"]
            sel = d["selection"]
            prob = d["prob"]
            win = d["win"]

            if mkt == "Over 2.5":
                market_pairs.setdefault("over_2.5", []).append((prob, win))
            elif mkt == "Under 2.5":
                market_pairs.setdefault("over_2.5", []).append((1.0 - prob, 1 - win))
            elif mkt == "Over 1.5":
                market_pairs.setdefault("over_1.5", []).append((prob, win))
            elif mkt == "Under 1.5":
                market_pairs.setdefault("over_1.5", []).append((1.0 - prob, 1 - win))
            elif mkt == "BTTS" and sel == "BTTS Yes":
                market_pairs.setdefault("btts", []).append((prob, win))
            elif mkt == "BTTS" and sel == "BTTS No":
                market_pairs.setdefault("btts", []).append((1.0 - prob, 1 - win))

        # Load previous factors for EMA smoothing (prevents jumpy adjustments)
        cal_path = Path("data/models/pick_calibration.json")
        prev_cal: dict = {}
        try:
            if cal_path.exists():
                prev_cal = json.loads(cal_path.read_text())
        except Exception:
            pass

        cal_factors = dict(prev_cal)
        bins = [(0.40, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 0.88), (0.88, 1.01)]

        for mkey, pairs in market_pairs.items():
            if len(pairs) < 20:
                logger.info(
                    f"Pick calibration [{mkey}]: not enough data "
                    f"({len(pairs)} picks, need 20+) — keeping previous"
                )
                continue

            total_error = 0.0
            n_bins = 0
            for lo, hi in bins:
                in_bin = [(p, a) for p, a in pairs if lo <= p < hi]
                if len(in_bin) < 5:
                    continue
                mean_pred = sum(p for p, _ in in_bin) / len(in_bin)
                mean_actual = sum(a for _, a in in_bin) / len(in_bin)
                total_error += abs(mean_pred - mean_actual)
                n_bins += 1

            if n_bins == 0:
                continue

            avg_error = total_error / n_bins
            raw_factor = round(max(0.85, 1.0 - avg_error), 3)
            prev = prev_cal.get(mkey, raw_factor)
            cal_factors[mkey] = round(0.7 * raw_factor + 0.3 * prev, 3)
            logger.info(
                f"Pick calibration [{mkey}]: factor={cal_factors[mkey]:.3f} "
                f"(n={len(pairs)}, avg_cal_error={avg_error:.3f}, bins_used={n_bins})"
            )

        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_path.write_text(json.dumps(cal_factors, indent=2))
        self.predictor.pick_calibration = cal_factors
        logger.info(f"Pick calibration saved: {cal_factors}")
        return cal_factors

    async def _check_ml_zero_weight(self) -> None:
        """Send Telegram WARNING when ML cal_factor is 0.0; escalate to CRITICAL at 4+ runs.

        Tracks consecutive zero-weight runs in data/models/ml_zero_count.json.
        Increments the counter at most once per calendar day (same-day re-runs are safe).
        Called from get_daily_picks() after the ensemble predictor is ready.
        """
        if self.predictor.calibration_factors.get("ml", 1.0) != 0.0:
            return

        _ml_zero_path = Path("data/models/ml_zero_count.json")
        _today_str = date.today().isoformat()
        try:
            _zdata = (
                json.loads(_ml_zero_path.read_text())
                if _ml_zero_path.exists()
                else {"count": 0, "last_updated": ""}
            )
            # Increment once per calendar day — same-day re-runs don't double-count
            if _zdata.get("last_updated") != _today_str:
                _zdata["count"] = _zdata.get("count", 0) + 1
                _zdata["last_updated"] = _today_str
                _ml_zero_path.parent.mkdir(parents=True, exist_ok=True)
                _ml_zero_path.write_text(json.dumps(_zdata))
        except Exception as _ze:
            logger.warning(f"Failed to update ml_zero_count.json: {_ze}")
            _zdata = {"count": 1}

        try:
            await self.telegram.send_alert(
                "⚠️ ML model contributing 0% to today's picks — calibration gate active. "
                "Check training pipeline."
            )
        except Exception as _tg_err:
            logger.warning(f"ML zero-weight Telegram alert failed: {_tg_err}")

        if _zdata.get("count", 1) >= 4:
            try:
                await self.telegram.send_alert(
                    f"🚨 ML excluded from ensemble for {_zdata['count']} consecutive runs "
                    f"— investigate training pipeline"
                )
            except Exception as _tg_err:
                logger.warning(f"ML CRITICAL escalation Telegram alert failed: {_tg_err}")

    def _reset_ml_zero_count(self) -> None:
        """Reset ml_zero_count.json to 0 when ML calibration factor recovers. (AC3)"""
        _ml_zero_path = Path("data/models/ml_zero_count.json")
        if _ml_zero_path.exists():
            try:
                _ml_zero_path.write_text(
                    json.dumps({"count": 0, "last_updated": date.today().isoformat()})
                )
                logger.debug("ML zero-weight counter reset (ML accuracy recovered)")
            except Exception as _rze:
                logger.warning(f"Failed to reset ml_zero_count.json: {_rze}")

    def _apply_ml_calibration_gate(
        self, accuracies: dict, cal_factors: dict, prev_cal: dict, ml_is_proxy: bool = False
    ) -> None:
        """Zero-out ML calibration when accuracy is below-random; restore when recovered.

        Modifies cal_factors in-place. Called from tune_ensemble_weights() after
        the Poisson/Elo calibration loop and before saving calibration.json.

        When ml_is_proxy=True, the accuracy value was derived from a proxy formula
        (avg_pe * 0.6 ≈ 0.26) that is always below 0.35 regardless of actual model
        quality. In this case the gate threshold must not apply — ML models are fitted
        and should be included at full calibration weight.
        """
        ml_acc = accuracies.get("ml", 0.0)
        if ml_is_proxy:
            # Proxy-derived accuracy cannot be used for gate decisions.
            # ML models are fitted — include at full calibration weight.
            if prev_cal.get("ml", 1.0) == 0.0:
                logger.info("ML re-entering ensemble (proxy mode — threshold gate skipped for fitted model)")
            cal_factors["ml"] = 1.0
            return
        if ml_acc < 0.30:
            cal_factors["ml"] = 0.0
            logger.warning(
                f"ML accuracy {ml_acc:.1%} below random baseline — ML excluded from ensemble"
            )
        elif ml_acc < 0.35:
            # Partial discount: ML is worse than a random 3-class baseline but not
            # catastrophically so — reduce its ensemble contribution by 40% rather
            # than silencing it completely.  Full exclusion resumes below 30%.
            cal_factors["ml"] = 0.6
            logger.warning(
                f"ML accuracy {ml_acc:.1%} below threshold — applying 40% discount (cal=0.6)"
            )
        else:
            if prev_cal.get("ml", 1.0) == 0.0:
                logger.info(
                    f"ML accuracy {ml_acc:.1%} recovered — ML re-entering ensemble"
                )
            cal_factors["ml"] = 1.0

    def _auto_calibrate_ev_threshold(self):
        """Dynamically adjust min EV threshold based on recent ROI.

        Looks at the last N settled picks and computes per-unit ROI:
            roi = sum((odds - 1) if win else -1) / n

        ROI is market-agnostic — unlike hit rate, it correctly accounts
        for odds level (e.g. 40% win rate at 1.75 = -30% ROI is cold;
        40% at 2.80 = +12% ROI is hot).

        - ROI > +10%: hot → relax min_ev by up to -0.5pp (catch more value)
        - ROI -10% to +10%: normal → keep base min_ev
        - ROI < -10%: cold → TIGHTEN min_ev by up to +2pp (only best bets)

        Bounded: min_ev never goes below base or above 10%.
        The calibrated threshold is persisted to data/models/ev_threshold.json.
        """
        from src.models.ml_models import MODELS_DIR as _MODELS_DIR

        lookback = self.config.get("models.ev_calibration_lookback", 40)
        base_ev = self.config.betting.get("min_expected_value", 0.03)
        ev_path = _MODELS_DIR / "ev_threshold.json"

        # Load previously persisted threshold (used as starting point for --picks
        # runs; during learn_from_settled it will be recalculated and re-persisted).
        prev_ev = base_ev
        try:
            if ev_path.exists():
                saved = json.loads(ev_path.read_text())
                saved_ev = saved.get("min_ev")
                if saved_ev and 0.01 <= saved_ev <= 0.08:
                    prev_ev = saved_ev
                    self.value_calculator.min_ev = saved_ev
                    logger.debug(f"Loaded persisted EV threshold: {saved_ev:.1%}")
        except Exception:
            pass

        try:
            with self.db.get_session() as session:
                recent = (
                    session.query(SavedPick)
                    .filter(SavedPick.result.isnot(None), SavedPick.result != "void",
                            _live_only(), _valid_evidence())
                    .order_by(SavedPick.pick_date.desc(), SavedPick.id.desc())
                    .limit(lookback)
                    .all()
                )
                if len(recent) < 15:
                    return  # not enough data

                # ROI = sum of profits per unit staked, market-agnostic
                # win: profit = odds - 1; loss: profit = -1
                roi_values = [
                    (p.odds - 1) if p.result == "win" else -1.0
                    for p in recent
                    if p.odds and p.odds > 1.0
                ]
                if len(roi_values) < 15:
                    return  # not enough picks with valid odds
                roi = sum(roi_values) / len(roi_values)

                if roi > 0.10:
                    # Hot streak: slight relaxation — model is outperforming, allow
                    # marginally lower EV threshold to capture more value bets.
                    # Scale: +10% ROI → -0pp, +30%+ → -0.5pp
                    bonus = min((roi - 0.10) / 0.20, 1.0) * 0.005
                    new_ev = base_ev - bonus
                elif roi < -0.10:
                    # Cold streak: TIGHTEN — only the highest-EV bets during
                    # underperformance. Lower quality picks will make a slump worse.
                    # Scale: -10% ROI → +0pp, -30%- → +2pp
                    tighten = min((-roi - 0.10) / 0.20, 1.0) * 0.02
                    new_ev = base_ev + tighten
                else:
                    new_ev = base_ev  # normal range, keep base

                # Clamp to sane bounds: floor at base, ceiling at 10%
                ev_floor = base_ev
                new_ev = max(ev_floor, min(0.10, round(new_ev, 4)))

                if abs(new_ev - prev_ev) > 0.001:
                    self.value_calculator.min_ev = new_ev
                    direction = "tightened" if new_ev > base_ev else "loosened"
                    logger.info(
                        f"EV auto-calibration: {direction} min_ev from "
                        f"{base_ev:.1%} → {new_ev:.1%} "
                        f"(ROI={roi:+.1%} over last {len(roi_values)} picks)"
                    )

                # Store recent ROI so callers can issue a Telegram cold-streak alert
                self._recent_roi = roi
                self._recent_roi_n = len(roi_values)

                # Persist to disk so next CI run starts from this threshold
                ev_path.parent.mkdir(parents=True, exist_ok=True)
                ev_path.write_text(json.dumps({
                    "min_ev": new_ev,
                    "roi": round(roi, 4),
                    "n_picks": len(roi_values),
                    "updated_at": utcnow().isoformat(),
                }, indent=2))
        except Exception as e:
            logger.warning(f"EV auto-calibration failed: {e}")

    # Pairs of (selection_A, selection_B) that are positively correlated —
    # if one hits, the other is significantly more likely to hit too.
    # Selection names must match BetRecommendation.selection exactly:
    #   "Home Win", "Draw", "Away Win"
    #   "Over 1.5 Goals", "Over 2.5 Goals", "Over 3.5 Goals"
    #   "Under 1.5 Goals", "Under 2.5 Goals", "Under 3.5 Goals"
    #   "BTTS Yes", "BTTS No"
    #   "Home Over 1.5", "Away Over 1.5"
    _CORRELATED_PAIRS = {
        # Home win correlates with high-scoring outcomes
        ("Home Win", "Over 2.5 Goals"),
        ("Home Win", "Over 1.5 Goals"),
        ("Home Win", "Home Over 1.5"),
        # Away win correlates with high-scoring outcomes
        ("Away Win", "Over 2.5 Goals"),
        ("Away Win", "Over 1.5 Goals"),
        ("Away Win", "Away Over 1.5"),
        # Draw correlates with low-scoring outcomes
        ("Draw", "Under 2.5 Goals"),
        ("Draw", "Under 1.5 Goals"),
        # BTTS Yes correlates with over goals (key fix: was "Yes"/"Over 2.5")
        ("BTTS Yes", "Over 2.5 Goals"),
        ("BTTS Yes", "Over 1.5 Goals"),
        # Under markets are correlated with each other
        ("Under 2.5 Goals", "Under 1.5 Goals"),
        # Over markets correlate with team-level overs
        ("Over 2.5 Goals", "Home Over 1.5"),
        ("Over 2.5 Goals", "Away Over 1.5"),
        ("Over 1.5 Goals", "Home Over 1.5"),
        ("Over 1.5 Goals", "Away Over 1.5"),
        # BTTS No correlates with under goals
        ("BTTS No", "Under 2.5 Goals"),
        ("BTTS No", "Under 1.5 Goals"),
        # Team-level overs imply high-scoring match → correlated with Over 3.5
        ("Home Over 1.5", "Over 3.5 Goals"),
        ("Away Over 1.5", "Over 3.5 Goals"),
        # Double Chance / Draw No Bet overlap heavily with their component 1X2
        # outcomes — never bet the same underlying result twice on one match.
        ("Home Win", "Double Chance 1X"), ("Home Win", "Double Chance 12"),
        ("Home Win", "DNB Home"),
        ("Away Win", "Double Chance X2"), ("Away Win", "Double Chance 12"),
        ("Away Win", "DNB Away"),
        ("Draw", "Double Chance 1X"), ("Draw", "Double Chance X2"),
        ("DNB Home", "Double Chance 1X"), ("DNB Home", "Double Chance 12"),
        ("DNB Away", "Double Chance X2"), ("DNB Away", "Double Chance 12"),
        ("Double Chance 1X", "Double Chance 12"),
        ("Double Chance 1X", "Double Chance X2"),
        ("Double Chance 12", "Double Chance X2"),
        # "Team to score" (over 0.5) overlaps the team's over 1.5 and its win
        ("Home Over 0.5", "Home Over 1.5"), ("Away Over 0.5", "Away Over 1.5"),
        ("Home Win", "Home Over 0.5"), ("Away Win", "Away Over 0.5"),
        ("BTTS Yes", "Home Over 0.5"), ("BTTS Yes", "Away Over 0.5"),
        # A team scoring (over 0.5) implies goals in the match
        ("Home Over 0.5", "Over 1.5 Goals"), ("Away Over 0.5", "Over 1.5 Goals"),
        # Nested goal lines — a higher line implies the lower one (and vice versa
        # for unders); betting two rungs of the same ladder is one correlated bet.
        ("Over 1.5 Goals", "Over 2.5 Goals"),
        ("Over 2.5 Goals", "Over 3.5 Goals"),
        ("Over 3.5 Goals", "Over 4.5 Goals"),
        ("Under 2.5 Goals", "Under 3.5 Goals"),
        ("Under 3.5 Goals", "Under 4.5 Goals"),
        # Stage 8: OPPOSITE rungs of the same ladder. Over X.5 + Under Y.5 with
        # Y > X wins both only when the goal count lands in the gap between the
        # lines — two stakes on one narrow outcome. The table declared every
        # same-direction pair and no cross pair at all, so this whole class
        # passed untouched.
        ("Over 1.5 Goals", "Under 2.5 Goals"),
        ("Over 1.5 Goals", "Under 3.5 Goals"),
        ("Over 1.5 Goals", "Under 4.5 Goals"),
        ("Over 2.5 Goals", "Under 3.5 Goals"),
        ("Over 2.5 Goals", "Under 4.5 Goals"),
        ("Over 3.5 Goals", "Under 4.5 Goals"),
    }

    @classmethod
    def selections_are_correlated(cls, a: str, b: str) -> bool:
        """Whether two selections on the SAME match are a correlated pair.

        One predicate over one table, so every gate in the pipeline agrees.
        Stage 8 found the pipeline had two places that decide whether a match
        may hold both selections — the pre-persist filter here and the Claude
        CHANGE path in match_briefing — and only one of them consulted this
        table. Reaching for `_CORRELATED_PAIRS` directly from a second module
        would rebuild that divergence with extra steps.
        """
        if not a or not b or a == b:
            return a == b and bool(a)
        return ((a, b) in cls._CORRELATED_PAIRS
                or (b, a) in cls._CORRELATED_PAIRS)

    # Composite score used by both the main sort and the correlation filter,
    # so a pick promoted by unanimous agreement isn't dropped in favour of a
    # split-models pick that has marginally higher raw EV*confidence.
    _AGREEMENT_BONUS = {"unanimous": 1.15, "solo": 1.05, "majority": 1.0, "split": 0.85, "unknown": 0.95}

    def _composite_score(self, r: BetRecommendation) -> float:
        agr_bonus = self._AGREEMENT_BONUS.get(r.model_agreement, 1.0)
        cv = getattr(r, "contrarian_value", 0) or 0
        if cv >= 1.3 and r.model_agreement == "unanimous":
            cont_bonus = 1.10
        elif cv >= 1.3 and r.model_agreement == "majority":
            cont_bonus = 1.05
        else:
            cont_bonus = 1.0
        return r.expected_value * r.confidence * agr_bonus * cont_bonus

    def _filter_correlated_picks(
        self, picks: List[BetRecommendation]
    ) -> List[BetRecommendation]:
        """Remove the lower-ranked pick from correlated pairs on the same match.

        When two picks on the same match are positively correlated (e.g.
        Home Win + Over 2.5), keeping both over-concentrates risk. This
        method detects such pairs and drops the one with the lower composite
        score (EV × confidence × agreement × contrarian bonus, same metric
        used by the main sort) — so a unanimous pick is never dropped in
        favour of a split-models pick with marginally higher raw EV.
        """
        from collections import defaultdict

        by_match: dict = defaultdict(list)
        for p in picks:
            by_match[p.match_id].append(p)

        to_remove: set = set()  # indices in `picks`
        pick_index = {id(p): i for i, p in enumerate(picks)}

        for match_id, group in by_match.items():
            if len(group) < 2:
                continue
            # Check all pairs within this match
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    if self.selections_are_correlated(a.selection, b.selection):
                        score_a = self._composite_score(a)
                        score_b = self._composite_score(b)
                        ev_diff = abs(a.expected_value - b.expected_value)
                        if ev_diff < 0.10:
                            # Small EV gap: prefer better model agreement to avoid
                            # keeping a solo-Poisson pick over a majority/unanimous one
                            _agr_rank = {
                                "unanimous": 4, "majority": 3,
                                "solo": 2, "split": 1, "unknown": 0,
                            }
                            agr_a = _agr_rank.get(a.model_agreement, 0)
                            agr_b = _agr_rank.get(b.model_agreement, 0)
                            if agr_a != agr_b:
                                loser = b if agr_a >= agr_b else a
                                winner = a if agr_a >= agr_b else b
                            else:
                                loser = b if score_a >= score_b else a
                                winner = a if score_a >= score_b else b
                        else:
                            loser = b if score_a >= score_b else a
                            winner = a if score_a >= score_b else b
                        idx = pick_index[id(loser)]
                        if idx not in to_remove:
                            to_remove.add(idx)
                            logger.info(
                                f"PICK_REJECTED reason=correlated_selection "
                                f"match_id={loser.match_id} market={loser.market} "
                                f"selection={loser.selection} "
                                f"ev={_public_ev(loser)} "
                                f"agreement={loser.model_agreement} "
                                f"kept={winner.selection} "
                                f"kept_ev={_public_ev(winner)} "
                                f"kept_agreement={winner.model_agreement} "
                                f"match={loser.match}"
                            )

        if to_remove:
            picks = [p for i, p in enumerate(picks) if i not in to_remove]
        return picks

    def _build_context(self, features: Dict, injury_report: Dict) -> Dict:
        """Build context strings for bet reasoning."""
        context = {}

        # Form insight
        home_form = features.get("home_overall_form_string", "")
        away_form = features.get("away_overall_form_string", "")
        if home_form or away_form:
            context["form_insight"] = f"Home form: {home_form}, Away form: {away_form}."

        # H2H insight
        h2h_meetings = features.get("h2h_total_meetings", 0)
        if h2h_meetings > 0:
            h2h_home_pct = features.get("h2h_home_win_pct", 0)
            context["h2h_insight"] = (
                f"H2H: {h2h_meetings} meetings, "
                f"home wins {h2h_home_pct:.0%} of the time."
            )

        # xG data for decision support
        context["home_xg_avg"] = features.get("home_xg_avg", 0.0)
        context["away_xg_avg"] = features.get("away_xg_avg", 0.0)
        context["home_xg_overperformance"] = features.get("home_xg_overperformance", 0.0)
        context["away_xg_overperformance"] = features.get("away_xg_overperformance", 0.0)

        # Pass raw features dict for model agreement checks on goals markets
        context["features_dict"] = features

        return context

    async def shutdown(self):
        """Clean up resources."""
        self.scraper.close_driver()
        await self.scraper.close()
        await self.apifootball.close()
        await self.theodds.close()
        logger.info("Agent shutdown complete")




def _valid_evidence():
    """Rows that are valid evidence ABOUT THE MODEL.

    Stage 13 (s5.3). Orthogonal to `_live_only()`, which asks whether the wager
    happened. This asks whether the observation says anything true about the
    model that produced it.

    A pick whose features were computed from the wrong club is a real wager at a
    real price on a real fixture — it belongs in the ROI record — but it is not
    evidence about this model, because the model was not shown this match.

    Applied at every LEARNING or MEASURING site. Deliberately NOT applied where
    the question is whether the bet happened:

      · get_stats()                     the settled record; the money was real
      · the cold-streak alert           real losses are real, whatever caused them

    Those two declare themselves at the query with a marker naming exactly
    ONE category - populates, repairs or resolves - checked by
    tests/test_valid_evidence_gate.py. The generic form is deliberately not
    accepted: a copy-paste must assert something specific and wrong.
    """
    return SavedPick.evidence_status.is_(None)
def _configure_cli_runtime():
    """One-time CLI runtime setup (UTF-8 streams + .env load).

    Kept in a dedicated function so importing `main` doesn't replace stdout
    / stderr as a side effect of the import — the previous version did this
    inside main() but at module import time anyone touching the symbol would
    inherit it.  Now it only runs when the CLI entry point actually starts.
    """
    import io
    import sys
    from pathlib import Path

    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except Exception:
        pass


def _experiment_record(agent):
    """Build the paper record for a Telegram message. Never raises.

    Separate from `get_stats()` on purpose: that reads `live_only()`, which
    gates the LEARNERS as well as the report, and must not be widened to admit
    paper picks. Reporting a paper outcome is not learning from one.
    """
    try:
        from src.reporting.experiment_record import build
        from src.models.model_version import model_version
        return build(agent.db, model_version(agent.config))
    except Exception as _e:
        logger.warning(f"experiment record unavailable for this message: {_e}")
        return None


async def main():
    """CLI entry point."""
    import sys

    _configure_cli_runtime()

    # --resend IS READ-ONLY, AND THE CONSTRUCTOR IS NOT.
    #
    # `FootballBettingAgent()` calls `init_db` -> `create_tables`, which runs
    # `create_all`, two column/index migrations AND `_drop_removed_tables`.
    # That is DDL, including a DROP, and it happens BEFORE any command is
    # dispatched - so a resend that merely reads rows would still have issued
    # it, and the row census taken inside the branch could not see it because
    # the census starts after construction.
    #
    # Suppressing it here, before the agent exists, is the only place the
    # suppression can work. The same env var the CI workflow sets after its
    # first invocation; this is that mechanism, used for its stated purpose.
    if len(sys.argv) > 1 and sys.argv[1] == "--resend":
        import os as _os
        _os.environ["TABLES_CREATED"] = "1"

    agent = FootballBettingAgent()

    if len(sys.argv) < 2:
        print("Usage: python -m src.agent.betting_agent <command>")
        print("\nCommands:")
        print("  --init              Initialize database and collect data")
        print("  --update            Run daily data update, skipping Flashscore results (--skip-ml-retrain to defer ML)")
        print("  --update-results    Scrape Flashscore results for all leagues (run after --picks in CI)")
        print("  --picks             Show today's value picks")
        print("  --settle            Settle pending picks with actual results")
        print("  --report            Send comprehensive performance report to Telegram")
        print("  --resend <date>     Re-send a saved card to Telegram. READ-ONLY; refuses")
        print("                      unless the stored card reproduces exactly")
        print("                      (--accept-reconstructed sends a labelled copy)")
        print("  --stats             Show prediction statistics")
        print("  --train             Train ML models on historical data")
        print("  --tune              Tune ensemble weights from recent results")
        print("  --analyze <id>      Analyze a specific match")
        print("  --backfill-history  Fetch historical data for low-coverage teams")
        print("  --backfill-wc       Backfill FIFA World Cup 2018/2022/2026 match history")
        print("  --backfill-stats [N] Backfill xG/shots/venue/halftime for historical matches (default budget: 80 requests)")
        print("  --telegram-setup    Setup Telegram bot notifications")
        print("  --telegram-test     Send a test Telegram message")
        print("  --telegram-welcome  Send group welcome/info message to Telegram")
        print("  --backtest-rolling  Show per-month rolling performance over all settled picks")
        return

    command = sys.argv[1]

    try:
        if command == "--init":
            print("Initializing database and running first data collection...")
            await agent.daily_update()
            print("Initialization complete.")

        elif command == "--update":
            skip_ml = "--skip-ml-retrain" in sys.argv
            print("Running daily update (Flashscore results deferred to --update-results)...")
            await agent.daily_update(skip_ml_retrain=skip_ml, skip_flashscore_results=True)
            print("Update complete.")

        elif command == "--update-results":
            print("Scraping Flashscore results for all leagues...")
            await agent.scrape_results()
            print("Results scrape complete.")

        elif command == "--train":
            # Respect models.ml_retrain_days.
            #
            # daily_update() already asks _ml_models_stale() before retraining,
            # but CI passes --skip-ml-retrain so the work moves to this step
            # (its own timeout budget). The staleness *decision* was therefore
            # made in the --update process and thrown away, while this entry
            # point retrained unconditionally — so the pipeline trained every
            # single day regardless of ml_retrain_days: 3, rebuilding features
            # for 500 matches and refitting Poisson/Elo for nothing on two days
            # out of three.
            #
            # `--force` keeps the manual escape hatch for an operator who wants
            # a retrain now.
            force_train = "--force" in sys.argv
            _max_age = agent.config.get("models.ml_retrain_days", 3)
            if not force_train and not agent._ml_models_stale(max_age_days=_max_age):
                _last = getattr(agent.predictor.ml_models, "trained_at", "unknown")
                print(
                    f"ML models are fresh (last trained: {_last}, "
                    f"retrain interval: {_max_age}d) — skipping. "
                    f"Use --train --force to retrain anyway."
                )
                logger.info(
                    f"--train skipped: models fresh (trained_at={_last}, "
                    f"ml_retrain_days={_max_age})"
                )
            else:
                print("Training ML models on historical data...")
                # Use fewer samples when running against remote Postgres (CI)
                # to avoid 30K+ network round-trips for feature extraction.
                from src.data.database import get_db as _get_db_check
                _db_tmp = _get_db_check()
                _max = 500 if _db_tmp.is_postgres else 2000
                await agent.train_ml_models(max_samples=_max)
                print("ML training complete.")

        elif command == "--picks":
            # Parse optional --leagues filter and --force flag
            league_filter = None
            force_picks = "--force" in sys.argv
            for i, arg in enumerate(sys.argv[2:], start=2):
                if arg == "--leagues" and i + 1 < len(sys.argv):
                    league_filter = [l.strip() for l in sys.argv[i + 1].split(",")]
                    break

            # Sharding: `--shard i/N` analyses only the fixtures whose match_id
            # falls in this shard and writes its candidates to `--out`, WITHOUT
            # ranking, capping, saving or notifying. `--collect DIR` then runs
            # the portfolio phase once over every shard's file.
            #
            # Without arguments the behaviour is exactly as before: analyse
            # everything and finalise in the same process.
            _shard = _shards = None
            _out_path = None
            _collect_dir = None
            for i, arg in enumerate(sys.argv[2:], start=2):
                if arg == "--shard" and i + 1 < len(sys.argv):
                    try:
                        _shard, _shards = (int(x) for x in sys.argv[i + 1].split("/", 1))
                    except ValueError:
                        print(f"Invalid --shard '{sys.argv[i + 1]}' — expected i/N")
                        return
                    if not (1 <= _shard <= _shards):
                        print(f"Invalid --shard {_shard}/{_shards} — need 1 <= i <= N")
                        return
                    if _shards == 1:
                        # A one-way split is not a split. Fall through to the
                        # normal path so `--shard 1/1` is exactly today's
                        # behaviour (analyse, finalise, notify) rather than
                        # silently requiring a --collect step that a matrix of
                        # size 1 would never run.
                        _shard = _shards = None
                elif arg == "--out" and i + 1 < len(sys.argv):
                    _out_path = sys.argv[i + 1]
                elif arg == "--collect" and i + 1 < len(sys.argv):
                    _collect_dir = sys.argv[i + 1]

            if _shard and _collect_dir:
                print("--shard and --collect are mutually exclusive")
                return

            # ── ONE RUN PER DAY, CHECKED IN THE RUN TOO. Stage 34. ─────────
            #
            # The workflow's `once` job stops a second run before it starts.
            # This is the second line: any `--picks` that reaches here on a
            # day already COMPLETED -- a manual run, a gate that failed open
            # -- records ALREADY_RAN_TODAY and sends nothing. `--force` does
            # NOT override it: `--force` regenerates over saved picks, it is
            # not licence for a second card. Re-sending the SAME card is
            # `--resend`. Shards are exempt: they never send.
            if not _shard:
                from src.data import pick_runs as _pr_once
                # Stage 35: the second line for a late fallback, in case the
                # `once` gate failed open. Not recorded -- today has not run.
                if _pr_once.late_fallback():
                    print(f"LATE FALLBACK: yesterday's scheduled slot landed "
                          f"after midnight; it does not publish "
                          f"{date.today()}'s card, which is the 10:30 "
                          f"dispatch's. This run evaluates nothing and sends "
                          f"nothing.")
                    _pr_once.write_step_outcome("LATE_FALLBACK")
                    return
                _done = _pr_once.completed_today(agent.db, date.today())
                if _done:
                    try:
                        from src.models.model_version import \
                            model_version as _mv_once
                        _v_once = _mv_once(agent.config)
                    except Exception:                 # noqa: BLE001
                        _v_once = ""
                    _pr_once.record_already_ran(
                        agent.db, pick_date=date.today(),
                        selection_mode=str(agent.config.get(
                            "betting.selection_mode", None) or "standard"),
                        done=_done, model_version=_v_once)
                    print(f"ALREADY RAN TODAY: {date.today()} was completed "
                          f"by an earlier run ({_done['outcome']}, recorded "
                          f"{_done['recorded_at']}). This run evaluates "
                          f"nothing and sends nothing.")
                    _pr_once.write_step_outcome(_pr_once.ALREADY_RAN_TODAY)
                    return

            # Stage 47: a models-cache miss whose retrain failed is SAID, in
            # the log and the run summary. The card goes out regardless.
            _ml_note = ml_absence_notice(getattr(agent, "predictor", None))
            if _ml_note:
                print(f"::warning title=ML models absent::{_ml_note}")
                import os as _os_ml
                _summary = _os_ml.environ.get("GITHUB_STEP_SUMMARY")
                if _summary:
                    try:
                        with open(_summary, "a", encoding="utf-8") as _fh:
                            _fh.write("**ML models absent.** " + _ml_note
                                      + "\n")
                    except OSError:
                        pass

            if _collect_dir:
                from src.betting import candidate_io
                files = candidate_io.discover(_collect_dir)
                if not files:
                    print(f"No candidate files found in {_collect_dir} — nothing to collect.")
                    return
                candidates = candidate_io.read_candidates(files)
                print(f"Collected {len(candidates)} candidate(s) from {len(files)} shard(s).")
                # The portfolio phase needs the calibrated EV threshold that the
                # shards deliberately did not recompute.
                agent._recent_roi = None
                agent._recent_roi_n = 0
                agent._auto_calibrate_ev_threshold()
                # Stage 32: the shards evaluated the fixtures and this
                # process did not see how many, so a zero here cannot be
                # recorded as "none qualified" -- `fixtures: None` makes it
                # INCOMPLETE, which the loss alert treats as a loss.
                agent.last_pick_run = {"stage": "EVALUATED", "slate": None,
                                       "fixtures": None, "errors": 0}
                picks, new_picks, dropped_picks = agent.finalize_picks(
                    candidates, date.today()
                )
            elif _shard:
                agent.predictor.fit()
                agent.feature_engineer.elo_ratings = agent.predictor.elo.ratings
                candidates, _, _ = await agent.get_daily_picks(
                    leagues=league_filter, force=force_picks,
                    shard=_shard, shards=_shards,
                )
                from src.betting import candidate_io
                target = _out_path or f"data/candidates/candidates-{_shard:03d}.json"
                candidate_io.write_candidates(
                    target, candidates, shard=_shard, shards=_shards)
                print(
                    f"Shard {_shard}/{_shards}: {len(candidates)} candidate(s) "
                    f"written to {target}. Run --picks --collect to finalise."
                )
                return

            if not _collect_dir:
                agent.predictor.fit()
                agent.feature_engineer.elo_ratings = agent.predictor.elo.ratings
                picks, new_picks, dropped_picks = await agent.get_daily_picks(
                    leagues=league_filter, force=force_picks
                )


            # ── STAGE 32 PART A: RECORD WHAT THIS RUN CONCLUDED ABOUT THE DAY.
            #
            # One row per run in `pick_runs`, read by the loss alert to tell
            # "evaluated, nothing qualified" (a state) from "never got that
            # far" (a failure). `classify` returns None for an idempotent skip
            # or a shard, which conclude nothing about the day. Never raises.
            from src.data import pick_runs as _pick_runs
            _stage = getattr(agent, "last_pick_run", None)
            if not isinstance(_stage, dict):
                _stage = None
            _outcome = _pick_runs.classify(_stage, len(picks or []))
            # Stage 37: the colour step reads this. None from `classify` is
            # an idempotent skip (the day's picks already exist) or a shard;
            # anything else unrecorded is a lost card and reddens.
            _pick_runs.write_step_outcome(
                _outcome or (_pick_runs.ALREADY_RAN_TODAY
                             if (_stage or {}).get("stage")
                             == _pick_runs.STAGE_ALREADY_GENERATED
                             else "NOT_RECORDED"))
            # 2026-12-02: an empty slate is green only if the reference
            # confirms nothing was scheduled; ask it, and publish the answer.
            if _outcome == _pick_runs.NO_FIXTURES:
                _pick_runs.write_step_outcome(
                    _pick_runs.reference_state(date.today()),
                    name="pick_reference")
            _mode_raw = agent.config.get("betting.selection_mode", None)
            if _outcome is not None:
                try:
                    from src.models.model_version import \
                        model_version as _mv
                    _version = _mv(agent.config)
                except Exception:                     # noqa: BLE001
                    _version = ""
                _sources = agent.price_source_states(date.today())
                _pick_runs.record(
                    agent.db, pick_date=date.today(),
                    selection_mode=str(_mode_raw or "standard"),
                    outcome=_outcome,
                    fixtures_on_slate=(_stage or {}).get("slate"),
                    fixtures_evaluated=(_stage or {}).get("fixtures"),
                    analysis_errors=int((_stage or {}).get("errors", 0) or 0),
                    picks_saved=len(picks or []),
                    model_version=_version,
                    price_sources=_sources)
                # An OddsPapi failure never reddens the run: when the ONLY
                # unpriced leagues are OddsPapi's and its pull is degraded,
                # the colour step reads this and warns instead.
                if (_outcome == _pick_runs.NO_PRICED_FIXTURES
                        and (_stage or {}).get("oddspapi_only_slate")
                        and "DEGRADED" in str(_sources or "")):
                    _pick_runs.write_step_outcome(
                        "ODDSPAPI_DEGRADED", name="pick_degraded")

            if not picks:
                # A PLAIN COMPARISON, NOT `mode_of()`. `mode_of` REFUSES an
                # unknown value, which is right where a rule is being chosen
                # and wrong here: this branch only words a message, and a
                # zero-pick day is the one day that must not error.
                # `test_sharding` caught the first version with a mocked
                # config. Anything that is not exactly the new mode prints the
                # standard line, byte for byte.
                from src.betting import confident_value as _cv_mode
                if _mode_raw == _cv_mode.MODE_CONFIDENT_VALUE:
                    if _outcome in _pick_runs.EVALUATED_EMPTY:
                        print(f"No picks today ({_outcome}): the day was "
                              f"evaluated in full and no fixture met the "
                              f"confident_value rule. This is a valid "
                              f"outcome of the rule, not a failure.")
                        # The client hears ONE plain line -- and only on
                        # this branch. A run that broke never reaches it, so
                        # a failure is never announced as a quiet day.
                        if agent.telegram.enabled and not agent.config.get(
                                "notifications.suppress_picks_summary", False):
                            try:
                                await agent.telegram.send_daily_picks(
                                    [], no_picks_outcome=_outcome)
                            except Exception as _np_e:  # noqa: BLE001
                                logger.warning(
                                    f"zero-pick line not sent: {_np_e}")
                    else:
                        print(f"No picks today, and the day was NOT evaluated "
                              f"in full (outcome {_outcome}). This is not the "
                              f"rule's answer; nothing was sent to the client.")
                        # Stage 37: 2026-11-29 lost its card this way on a
                        # GREEN run -- API-Football suspended, The Odds API
                        # out of credits -- and nothing surfaced it. The
                        # annotation puts it on the run page.
                        # No call but `print` here: this branch may call only
                        # what cannot raise (test_the_ZERO_PICK_LINE_cannot_
                        # raise_whatever_the_config_holds), so the run's date
                        # comes from the run page, not from `date.today()`.
                        print(f"::error title=No card today::{_outcome}: no "
                              f"client card was sent. Fixtures "
                              f"on the slate {(_stage or {}).get('slate')}, "
                              f"evaluated {(_stage or {}).get('fixtures')}.",
                              flush=True)
                else:
                    print("No value picks found for today.")
            else:
                # THE CLAUDE PICK REVIEW IS GONE FROM THIS PATH. Switched off
                # at s5.22 (2026-11-12) -- it reviewed 67.3% of picks, so one
                # cohort carried two rules -- and its call site removed at
                # s5.23 together with the `briefings:` config block it read.
                # The keys could not simply be deleted while this read them:
                # their code defaults were True, so deleting them would have
                # switched the review back ON.
                # WC mode kept the bulk summary suppressed while briefings were
                # authoritative; with briefings off, the summary IS the output.
                _suppress_summary = agent.config.get(
                    "notifications.suppress_picks_summary", False
                )
                if _suppress_summary:
                    print(
                        f"\nBulk picks summary suppressed "
                        f"(notifications.suppress_picks_summary). {len(new_picks)} new pick(s) saved."
                    )
                # Send to Telegram only the picks that are NEW this run.
                # On a re-run on the same day, previously-sent picks are excluded
                # so users don't receive duplicate notifications.
                if agent.telegram.enabled and not _suppress_summary:
                    if new_picks:
                        stats = agent.get_stats()
                        # The card's injury line went in Stage 41 (2026-12-02):
                        # its producer was deleted in Stage 40, so it could only
                        # ever report stale data -- false information to the client.
                        await agent.telegram.send_daily_picks(
                            new_picks, stats=stats, dropped_picks=dropped_picks,
                            force=force_picks,
                            # The Telegram message is this system's betting
                            # action. In paper mode it must be unmistakable.
                            paper_mode=bool(agent.config.get(
                                "betting.paper_trading_mode", False)),
                            experiment=_experiment_record(agent),
                        )
                        print(f"\nPicks sent to Telegram! ({len(new_picks)} new)")
                    else:
                        print(f"\nNo new picks — Telegram not re-notified (all {len(picks)} already saved).")

                # Group by league for organized output
                from src.reporting.telegram_bot import LEAGUE_DISPLAY
                picks_by_league = {}
                for pick in picks:
                    lg = pick.league or "Other"
                    picks_by_league.setdefault(lg, []).append(pick)

                pick_num = 0
                for league_key in sorted(picks_by_league.keys()):
                    league_picks = picks_by_league[league_key]
                    league_name = LEAGUE_DISPLAY.get(league_key, league_key)
                    league_display = league_name.encode("ascii", "replace").decode()
                    print(f"\n{'='*60}")
                    print(f"  {league_display}")
                    print(f"{'='*60}")

                    for pick in league_picks:
                        pick_num += 1
                        match_name = pick.match.encode("ascii", "replace").decode()
                        reasoning = pick.reasoning.encode("ascii", "replace").decode()

                        agreement_tag = ""
                        if pick.model_agreement:
                            agreement_tag = f" [{pick.model_agreement.upper()}]"

                        print(f"\n  Pick #{pick_num}: {match_name}")
                        if pick.predicted_xg:
                            print(f"    xG: {pick.predicted_xg}")
                        op_str = ""
                        op = getattr(pick, "opening_odds", 0) or 0
                        if op > 1.0 and abs(pick.odds - op) / op >= 0.03:
                            direction = "↑" if pick.odds > op else "↓"
                            op_str = f"  (opened {op:.2f} {direction}{abs((pick.odds-op)/op)*100:.1f}%)"
                        for _l in console_price_lines(pick, op_str):
                            print(_l)
                        if pick.model_agreement:
                            agr = pick.model_agreement
                            if agr == "solo":
                                line = f"    Models: Only {pick.models_for} (single model signal)"
                            else:
                                line = f"    Models: {agr}{agreement_tag}"
                                if pick.models_for:
                                    line += f" - {pick.models_for} agree"
                                if pick.models_against:
                                    line += f" | {pick.models_against} disagree"
                            print(line)
                        if pick.xg_edge:
                            print(f"    xG edge: {pick.xg_edge}")
                        if pick.used_fallback_odds:
                            print(f"    !! Estimated odds (no bookmaker data)")
                        print(f"    Reasoning: {reasoning}")

        elif command == "--settle":
            print("Settling pending picks against actual results...")
            settled_picks = await agent.settle_predictions()
            stats = agent.get_stats()
            all_time = stats.get("all_time", {})
            print(f"\nSettled: {len(settled_picks)} picks")
            print(f"All time: {all_time.get('total', 0)} picks, Win rate: {all_time.get('win_rate', 0):.1%}")
            if stats.get("avg_clv") is not None:
                print(f"Avg CLV: {stats['avg_clv']:+.3f} "
                      f"(n={stats.get('clv_sample', 0)})")
            elif stats.get("avg_model_market_divergence") is not None:
                print(f"Model-vs-market divergence: "
                      f"{stats['avg_model_market_divergence']:+.3f} "
                      f"(NOT CLV — no closing line stored)")
            print(f"Pending: {stats.get('pending', 0)} picks")

            # Query picks from yesterday that are still unresolved after this settle run.
            # Passed to the settlement report so operators can see which picks need follow-up.
            pending_from_yesterday: list = []
            try:
                _yesterday = date.today() - timedelta(days=1)
                with agent.db.get_session() as _psess:
                    _pending_rows = _psess.query(SavedPick).filter(
                        SavedPick.result.is_(None),
                        SavedPick.pick_date == _yesterday,
                    ).all()
                    pending_from_yesterday = [
                        {
                            "match_name": p.match_name,
                            "selection": p.selection,
                            "odds": p.odds,
                            "pick_date": p.pick_date,
                            "league": p.league,
                            "stake": p.kelly_stake_percentage or 0,
                            "anchor_source": getattr(p, "anchor_source",
                                                     None),
                        }
                        for p in _pending_rows
                    ]
            except Exception as _pe:
                logger.warning(f"Could not query yesterday's pending picks: {_pe}")

            # Send settlement report to Telegram ONLY when something newly settled.
            # A report with 0 newly-settled picks (which just re-lists the same
            # still-pending picks) was firing on EVERY --settle call: settle1 +
            # settle2 per run x primary + backup = up to 4 duplicate "Settled: 0"
            # messages a day (observed 2026-07-21). Stuck pending picks still ride
            # along inside the real settlement report via pending_picks, so they
            # stay visible without the standalone duplicates.
            if settled_picks and agent.telegram.enabled:
                await agent.telegram.send_settlement_report(
                    settled_picks, stats, pending_picks=pending_from_yesterday,
                    experiment=_experiment_record(agent),
                )
                print("Settlement report sent to Telegram!")

            # Post-settlement learning: update weights, calibration, retrain if stale
            if settled_picks:
                print("Running post-settlement learning...")
                await agent.learn_from_settled()
                print("Learning complete — models updated.")

        elif command == "--stats":
            await agent.settle_predictions()  # Settle any new results first
            stats = agent.get_stats()

            if stats.get("total", 0) == 0 and stats.get("all_time", {}).get("total", 0) == 0:
                print("No prediction history yet. Run --picks first.")
            else:
                print(f"\n{'='*50}")
                print("PREDICTION STATISTICS")
                print(f"{'='*50}")

                for period, label in [
                    ("yesterday", "Yesterday"),
                    ("last_7_days", "Last 7 Days"),
                    ("last_30_days", "Last 30 Days"),
                    ("all_time", "All Time"),
                ]:
                    s = stats.get(period, {})
                    if s.get("total", 0) > 0:
                        print(f"\n{label}:")
                        print(f"  Record: {s['wins']}W - {s['losses']}L ({s['total']} total)")
                        print(f"  Win Rate: {s['win_rate']:.1%}")
                        print(f"  ROI: {s['roi']:.1%}")
                        print(f"  Avg Odds (W): {s['avg_odds_wins']:.2f} | Avg Odds (L): {s['avg_odds_losses']:.2f}")

                print(f"\nPending: {stats.get('pending', 0)} picks")

                by_market = stats.get("by_market", {})
                if by_market:
                    print(f"\nBy Market:")
                    for market, ms in by_market.items():
                        if ms.get("total", 0) > 0:
                            print(f"  {market}: {ms['wins']}W-{ms['losses']}L ({ms['win_rate']:.1%})")

                by_league = stats.get("by_league", {})
                if by_league:
                    print(f"\nBy League:")
                    for lg, ls in sorted(by_league.items(), key=lambda x: x[1].get("total", 0), reverse=True):
                        if ls.get("total", 0) > 0:
                            print(f"  {lg}: {ls['wins']}W-{ls['losses']}L ({ls['win_rate']:.1%}) ROI: {ls['roi']:.1%}")

                cov = stats.get("model_coverage", {})
                if cov:
                    print(f"\nModel Coverage:")
                    print(f"  Poisson: {cov.get('poisson_teams', 0)} teams with strength data")
                    print(f"  Elo: {cov.get('elo_teams', 0)} teams with ratings")
                    print(f"  ML Models: {'Fitted' if cov.get('ml_fitted') else 'Not fitted'}")

                odds_src = stats.get("odds_source", {})
                real = odds_src.get("real_odds", {})
                fb = odds_src.get("fallback_odds", {})
                if real.get("total", 0) or fb.get("total", 0):
                    print(f"\nOdds Source Breakdown:")
                    if real.get("total", 0):
                        print(f"  Real odds: {real['wins']}W-{real['losses']}L ({real['win_rate']:.1%}) ROI: {real['roi']:.1%}")
                    if fb.get("total", 0):
                        print(f"  Fallback odds: {fb['wins']}W-{fb['losses']}L ({fb['win_rate']:.1%}) ROI: {fb['roi']:.1%}")

                cal = stats.get("calibration", {})
                if cal:
                    print(f"\nCalibration (predicted vs actual):")
                    for bucket, data in sorted(cal.items()):
                        pred = data["predicted_avg"]
                        actual = data["actual_win_rate"]
                        n = data["count"]
                        gap = actual - pred
                        indicator = "OK" if abs(gap) < 0.10 else ("OVER" if gap > 0 else "UNDER")
                        print(f"  {bucket}: predicted {pred:.0%} / actual {actual:.0%} (n={n}) [{indicator}]")

                stale = stats.get("stale_picks", 0)
                if stale > 0:
                    print(f"\n!! WARNING: {stale} picks pending >48h — check settlement logic !!")

                brier = stats.get("brier_score")
                avg_clv = stats.get("avg_clv")
                divergence = stats.get("avg_model_market_divergence")
                if brier is not None or avg_clv is not None or divergence is not None:
                    print(f"\nModel Quality:")
                    if brier is not None:
                        cal_label = "good" if brier < 0.20 else ("fair" if brier < 0.25 else "poor")
                        print(f"  Brier Score: {brier:.4f} ({cal_label})")
                    if avg_clv is not None:
                        # Genuine CLV — taken price vs closing price. Only this
                        # number may be described as edge.
                        print(f"  Avg CLV: {avg_clv:+.4f} "
                              f"({'beating the close' if avg_clv > 0 else 'losing to the close'}, "
                              f"beat {stats.get('clv_beat_rate', 0):.0%} of the time, "
                              f"n={stats.get('clv_sample', 0)})")
                    else:
                        print(f"  Avg CLV: {stats.get('clv_note', 'unavailable')}")
                    if divergence is not None:
                        print(f"  Model-vs-market divergence: {divergence:+.4f} "
                              f"(how far the model sits from the price it took — "
                              f"NOT edge, and NOT CLV)")

        elif command == "--resend":
            # READ-ONLY. No credit claim, no provider request, no pick
            # created or modified, no picks-sent marker, no disposition or
            # evidence_status touched. The census either side of the send is
            # the PROOF of that, and it is printed rather than described.
            from src.reporting.pick_resend import (certify, format_verdict,
                                                   load_card, row_census)
            if len(sys.argv) < 3:
                print("Usage: --resend <YYYY-MM-DD> [--accept-reconstructed]")
                return
            try:
                day = datetime.strptime(sys.argv[2], "%Y-%m-%d").date()
            except ValueError:
                print(f"Not a date: {sys.argv[2]!r} (expected YYYY-MM-DD)")
                return
            accept = "--accept-reconstructed" in sys.argv

            with agent.db.get_session() as _s:
                before = row_census(_s)
            picks, meta = load_card(agent.db, day)
            if not picks:
                # NOT "nothing to do": a date with no saved picks and a date
                # read from the wrong database look the same from here, and
                # the dialect assertion in load_card is what tells them apart.
                print(f"NO SAVED PICKS for {day} (dialect asserted "
                      f"postgres; this is a measured zero, not a fallback)")
                return
            cert = certify(picks, meta)
            print(f"stored card for {day}: {meta['n']} pick(s), "
                  f"{meta['matches']} match(es), max {meta['max_per_match']} "
                  f"per match, paper={meta['paper']}")
            if not cert["reproducible"] and not accept:
                print(format_verdict(cert, day))
                return
            sent = await agent.telegram.resend_daily_picks(
                picks, paper_mode=bool(meta["paper"]),
                reconstructed=not cert["reproducible"])
            with agent.db.get_session() as _s:
                after = row_census(_s)
            drift = {t: (before[t], after[t])
                     for t in before if before[t] != after[t]}
            print(f"sent={sent}  labelled_reconstruction="
                  f"{not cert['reproducible']}")
            print(f"ROW CENSUS over {len(before)} tables: "
                  f"{'UNCHANGED - nothing was written' if not drift else drift}")
            if drift:
                print("WROTE SOMETHING - this path is supposed to be "
                      "read-only. Report it; do not re-run.")

        elif command == "--report":
            print("Generating performance report...")
            no_settle = "--no-settle" in sys.argv
            if not no_settle:
                await agent.settle_predictions()
            stats = agent.get_stats()
            # ── NO SEPARATE CLIENT SEND. 2026-11-04. ──────────────────────
            #
            # `--report` used to send `send_performance_report` to the chat
            # Niki shares with other people, making the overall figure a
            # THIRD client message. By decision the client chat carries TWO:
            # the picks card and the settlement.
            #
            # WHAT REPLACED IT: the same figure now rides INSIDE the
            # settlement, rendered by `experiment_record.client_block` — in
            # client language, with the paper statement plain, and without
            # the cohort count a client cannot act on. `--report` is an
            # operator command and prints to the console.
            #
            # `send_performance_report` itself is unchanged and still
            # addresses the OPERATOR chat; nothing calls it on this path.
            # `--operator` sends it to the OPERATOR chat, never the client
            # one. Without the flag this is a console command. The flag
            # exists so `send_performance_report` has a real consumer rather
            # than a declared exemption: a renderer kept alive "for later" is
            # how a Telegram path survives unexamined, which is precisely
            # what produced the five-path leak.
            if "--operator" in sys.argv and agent.telegram.enabled:
                await agent.telegram.send_performance_report(
                    stats, experiment=_experiment_record(agent))
                print("Performance report sent to the OPERATOR chat. With no "
                      "operator id configured it annotates GitHub and sends "
                      "nothing — by decision.")
            else:
                print("Performance report — console only. The client-facing "
                      "figure rides inside the settlement message "
                      "(experiment_record.client_block). Pass --operator to "
                      "send the full operator version.")
                at = stats.get("all_time", {})
                print(f"  All time: {at.get('total', 0)} picks, "
                      f"{at.get('wins', 0)}W-{at.get('losses', 0)}L "
                      f"({at.get('win_rate', 0):.1%}) ROI: {at.get('roi', 0):.1%}")
                brier = stats.get("brier_score")
                avg_clv = stats.get("avg_clv")
                if brier is not None:
                    print(f"  Brier Score: {brier:.4f}")
                if avg_clv is not None:
                    print(f"  Avg CLV: {avg_clv:+.4f} (n={stats.get('clv_sample', 0)})")
                else:
                    print(f"  Avg CLV: {stats.get('clv_note', 'unavailable')}")

        elif command == "--tune":
            print("Tuning ensemble weights from recent results...")
            agent.predictor.fit()
            agent.feature_engineer.elo_ratings = agent.predictor.elo.ratings
            result = await agent.tune_ensemble_weights()
            if result:
                print(f"\nModel Accuracy (1X2 picks, last 30d):")
                for model, acc in sorted(result["accuracies"].items()):
                    print(f"  {model}: {acc:.1%}")
                print(f"\nNew weights: {json.dumps(result['weights'], indent=2)}")
            else:
                print("Not enough data to tune weights.")

        elif command == "--analyze" and len(sys.argv) > 2:
            agent.predictor.fit()
            agent.feature_engineer.elo_ratings = agent.predictor.elo.ratings
            match_id = int(sys.argv[2])
            analysis = await agent.analyze_fixture(match_id)
            print(f"\nMatch: {analysis.match_name}")
            print(f"Date: {analysis.match_date}")
            print(f"League: {analysis.league}")

            # Model predictions comparison
            print(f"\nPredictions:")
            ens = analysis.predictions.get("ensemble", {})
            poisson = analysis.predictions.get("poisson", {})
            elo = analysis.predictions.get("elo", {})
            print(f"  {'':15s} {'Ensemble':>10s} {'Poisson':>10s} {'Elo':>10s}")
            for outcome in ["home_win", "draw", "away_win"]:
                label = outcome.replace("_", " ").title()
                print(f"  {label:15s} {ens.get(outcome, 0):>9.1%} {poisson.get(outcome, 0):>9.1%} {elo.get(outcome, 0):>9.1%}")

            print(f"\n  xG: {ens.get('home_xg', 0):.2f} - {ens.get('away_xg', 0):.2f}")
            print(f"  Most Likely Score: {ens.get('most_likely_score', 'N/A')}")
            print(f"  Over 2.5: {ens.get('over_2.5', 0):.1%} | BTTS: {ens.get('btts_yes', 0):.1%}")

            # xG features
            f = analysis.features
            if f.get("home_xg_matches", 0) or f.get("away_xg_matches", 0):
                print(f"\n  xG Rolling Averages:")
                print(f"    Home: xG {f.get('home_xg_avg', 0):.2f} for, {f.get('home_xg_against_avg', 0):.2f} against (overperf: {f.get('home_xg_overperformance', 0):+.2f})")
                print(f"    Away: xG {f.get('away_xg_avg', 0):.2f} for, {f.get('away_xg_against_avg', 0):.2f} against (overperf: {f.get('away_xg_overperformance', 0):+.2f})")

            print(f"\nValue Bets: {len(analysis.recommendations)}")
            for rec in analysis.recommendations:
                agreement = f" [{rec.model_agreement}]" if rec.model_agreement else ""
                for _l in console_price_lines(rec):
                    print(_l)
                if agreement:
                    print(f"   {agreement}")
                if rec.xg_edge:
                    print(f"    xG: {rec.xg_edge}")
                if rec.models_for:
                    print(f"    For: {rec.models_for}", end="")
                    if rec.models_against:
                        print(f" | Against: {rec.models_against}", end="")
                    print()

        elif command == "--backtest-rolling":
            print("Rolling backtest — per-month performance over all settled picks")
            agent.rolling_backtest()

        elif command == "--backfill-wc":
            # National-team history backfill via API-Football. Coverage for the
            # WC prediction models requires recent matches for EVERY finalist —
            # WC editions alone are not enough (many 2026 teams missed WC 2022),
            # so qualifiers and friendlies are the primary sources. football-
            # data.org is not used: its free tier 403s on historical seasons.
            print("Backfilling national-team match history via API-Football...")
            # IMPORTANT: the free plan only serves seasons 2022-2024 (verified in
            # run 27339814324 — 2025/2026 requests return a plan error). All
            # targets below are within that window. Friendlies are the ONLY
            # source for the WC hosts (Mexico/USA/Canada play no qualifiers).
            # Already-loaded comps (WC 2022, UEFA quals 2024, CAF quals 2023)
            # dedupe to "0 created" at the cost of 1 request each.
            # Ordered MOST RECENT FIRST: the step can hit its CI timeout
            # mid-list (friendlies seasons take ~20 min of Supabase inserts
            # each), and recent matches matter most (Poisson half-life 180d).
            # Friendlies 2022 dropped — too old to carry model weight.
            _targets = [
                ("world/friendlies", (2024,)),
                ("world/euro-championship", (2024,)),
                ("world/copa-america", (2024,)),
                ("world/concacaf-nations-league", (2024, 2023)),
                ("world/uefa-nations-league", (2024,)),
                ("world/africa-cup-of-nations", (2023,)),
                ("world/asian-cup", (2023,)),
                ("world/gold-cup", (2023,)),
                ("world/friendlies", (2023,)),
                ("world/fifa-world-cup", (2022, 2026)),
                ("world/wc-qualification-europe", (2024,)),
                ("world/wc-qualification-africa", (2023,)),
            ]
            total_created = 0
            total_updated = 0
            for _league_key, _seasons in _targets:
                for _season in _seasons:
                    try:
                        c, u = await agent.apifootball.backfill_competition_season(
                            _league_key, _season
                        )
                    except Exception as _bf_err:
                        print(f"  {_league_key} {_season}: FAILED ({_bf_err})")
                        continue
                    total_created += c
                    total_updated += u
                    print(f"  {_league_key} {_season}: {c} created, {u} updated")
            print(
                f"National-team backfill complete: "
                f"{total_created} created, {total_updated} updated."
            )

        elif command == "--backfill-history":
            print("Fetching historical match data for low-coverage teams...")
            # Step 1: football-data.org bulk fetch (free, no daily limit).
            # Fetches ALL finished matches for 9 competitions × 3 seasons ≈ 27 calls.
            print("  [1/2] football-data.org: bulk-fetching 2023/2024/2025 seasons...")
            fdo_saved = await agent.footballdataorg.backfill_historical_seasons(seasons=[2023, 2024, 2025])
            print(f"  FDO: {fdo_saved} new match records saved")
            # Step 2: API-Football backfill for teams not covered by FDO (uses leftover budget).
            print("  [2/2] API-Football: backfilling remaining low-coverage teams...")
            await agent.apifootball.backfill_team_history(min_matches=20, seasons=[2023, 2024, 2025], max_budget=80)
            print("Historical backfill complete.")

        elif command == "--telegram-setup":
            print("=" * 50)
            print("Telegram Bot Setup Guide")
            print("=" * 50)
            print()
            print("Step 1: Create a Telegram Bot")
            print("  - Open Telegram and search for @BotFather")
            print("  - Send /newbot and follow the prompts")
            print("  - Copy the bot token (e.g., 123456:ABC-DEF...)")
            print()
            print("Step 2: Get your Chat ID")
            print("  - Start a chat with your new bot (click Start)")
            print("  - Send any message to the bot")
            print("  - Open: https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates")
            print("  - Find 'chat':{'id': YOUR_CHAT_ID} in the response")
            print()
            print("Step 3: Update config/config.yaml")
            print("  notifications:")
            print("    telegram_enabled: true")
            print("    telegram_bot_token: \"YOUR_BOT_TOKEN\"")
            print("    telegram_chat_id: \"YOUR_CHAT_ID\"")
            print()
            print("Step 4: Test with --telegram-test")

        elif command == "--telegram-test":
            if not agent.telegram.enabled:
                print("Telegram is not enabled. Run --telegram-setup first.")
                print("Then set telegram_enabled: true in config/config.yaml")
            else:
                await agent.telegram.send_alert(
                    "Football Betting Agent - Test message.\n"
                    "Telegram notifications are working!"
                )
                print("Test message sent! Check your Telegram.")

        elif command == "--telegram-welcome":
            if not agent.telegram.enabled:
                print("Telegram is not enabled. Run --telegram-setup first.")
            else:
                await agent.telegram.send_welcome_message()
                print("Welcome message sent to Telegram group!")

        elif command == "--backfill-stats":
            # Optional positional arg: budget (default 80 requests).
            # Run on a day without a prior daily update to stay under the 100 req/day limit.
            budget = 80
            if len(sys.argv) > 2:
                try:
                    budget = int(sys.argv[2])
                except ValueError:
                    print(f"Invalid budget '{sys.argv[2]}', using default 80.")
            print(f"Backfilling match stats for historical API-Football-linked matches (budget: {budget} requests)...")
            print("Pass 1 (60%): xG, shots, saves, offsides via /fixtures/statistics")
            print("Pass 2 (40%): venue, halftime, regulation, penalty via /fixtures?id=")
            result = await agent.apifootball.backfill_match_stats(budget=budget)
            print(
                f"Backfill complete: {result['stats']} stats + {result['details']} fixture details updated."
            )
            if result["stats"] + result["details"] == 0:
                print("Nothing to backfill — all API-Football-linked matches already have stats.")
            else:
                remaining = budget - result["stats"] - result["details"]
                print(f"Remaining budget unused: ~{remaining} requests.")
                print("Run again tomorrow to continue backfilling (100 req/day free-tier limit).")

        else:
            print(f"Unknown command: {command}")

    finally:
        await agent.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
