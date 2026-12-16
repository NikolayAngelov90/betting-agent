"""Database models for Football Betting Agent."""

from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime,
    CheckConstraint, ForeignKey, Date, Text, JSON, Index, UniqueConstraint
)
from sqlalchemy.orm import (backref, declarative_base, relationship,
                            validates)

from src.utils.logger import utcnow

Base = declarative_base()


class Team(Base):
    """Team model."""

    __tablename__ = 'teams'

    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    country = Column(String(50))
    league = Column(String(100))
    apifootball_team_id = Column(Integer)  # API-Football team ID for history backfill
    created_at = Column(DateTime, default=utcnow)

    # Team lookup happens once per scraped name across four scrapers, and the
    # table had no index beyond its primary key — pg_stat recorded 58k sequential
    # scans having read 57M tuples. EXPLAIN on production picked an index scan for
    # all three columns (see migrations/001_history_mirror_and_indexes.sql).
    __table_args__ = (
        Index("ix_teams_name", "name"),
        Index("ix_teams_league", "league"),
        Index("ix_teams_apifootball_team_id", "apifootball_team_id"),
    )

    # Relationships
    home_matches = relationship("Match", foreign_keys="Match.home_team_id", back_populates="home_team")
    away_matches = relationship("Match", foreign_keys="Match.away_team_id", back_populates="away_team")
    players = relationship("Player", back_populates="team")
    injuries = relationship("Injury", back_populates="team")

    def __repr__(self):
        return f"<Team(name='{self.name}', league='{self.league}')>"


class Match(Base):
    """Match model."""

    __tablename__ = 'matches'

    id = Column(Integer, primary_key=True)
    home_team_id = Column(Integer, ForeignKey('teams.id'), nullable=False)
    away_team_id = Column(Integer, ForeignKey('teams.id'), nullable=False)
    match_date = Column(DateTime, nullable=False)
    league = Column(String(100))
    season = Column(String(20))

    # Results (NULL for fixtures)
    home_goals = Column(Integer)
    away_goals = Column(Integer)
    ht_home_goals = Column(Integer)  # Halftime
    ht_away_goals = Column(Integer)

    # Statistics
    home_shots = Column(Integer)
    away_shots = Column(Integer)
    home_shots_on_target = Column(Integer)
    away_shots_on_target = Column(Integer)
    home_possession = Column(Float)
    away_possession = Column(Float)
    home_corners = Column(Integer)
    away_corners = Column(Integer)
    home_fouls = Column(Integer)
    away_fouls = Column(Integer)
    home_yellow_cards = Column(Integer)
    away_yellow_cards = Column(Integer)
    home_red_cards = Column(Integer)
    away_red_cards = Column(Integer)

    # Expected Goals (from API-Football or Flashscore)
    home_xg = Column(Float)
    away_xg = Column(Float)

    # Extended statistics (from Flashscore)
    home_dangerous_attacks = Column(Integer)
    away_dangerous_attacks = Column(Integer)
    home_saves = Column(Integer)          # Goalkeeper saves
    away_saves = Column(Integer)
    home_offsides = Column(Integer)
    away_offsides = Column(Integer)
    home_free_kicks = Column(Integer)
    away_free_kicks = Column(Integer)

    # Match context (from Flashscore match detail page)
    referee = Column(String(100))
    venue = Column(String(150))
    venue_capacity = Column(Integer)

    # Score detail (for cup/playoff matches)
    regulation_home_goals = Column(Integer)  # Score at 90 min (excl. extra time)
    regulation_away_goals = Column(Integer)
    penalty_home_score = Column(Integer)
    penalty_away_score = Column(Integer)

    # Round / stage name (from API-Football, e.g. "Group Stage - 1", "Quarter-finals")
    round = Column(String(100))

    # API-Football fixture ID for cross-referencing
    apifootball_id = Column(Integer)

    # Flashscore short match ID (e.g. "G8MZEpbl") — used to scrape odds page
    flashscore_id = Column(String(20))

    #: Stage 13 (s5.3). NULL = this match is used for fitting.
    #:
    #: A reason string rather than a boolean so a future reader knows WHY
    #: without consulting a commit message. Currently only
    #: 'corrupt_team_identity': one participant's row belongs to a different
    #: club, so the result is attributed to a team that did not play it.
    #:
    #: Both cached derivatives of the excluded data — the Parquet history
    #: mirror and the ML pickles — are stamped with the exclusion filter's
    #: generation and refuse themselves on mismatch, so changing this predicate
    #: invalidates them automatically. No artifact surgery, and no one-time
    #: action to remember.
    #:
    #: DELIBERATELY NOT WRITE-ONCE, unlike `disposition` and `evidence_status`.
    #: Those record judgements about past events, which cannot become untrue. A
    #: match's exclusion is a statement about CURRENT data quality, and the
    #: whole reason for detaching rather than reassigning was that the 29 become
    #: repairable once authoritative API-Football ids exist. Clearing this must
    #: stay possible.
    #:
    #: But clearing it is NOT bookkeeping. Lifting an exclusion re-includes
    #: matches in the fitting set, which changes what the models learn and
    #: therefore what they predict. `model_version` fingerprints configuration,
    #: not training data, so a repair moves predictions without moving the
    #: fingerprint — the exact blind spot Stage 13 documented. **A repair is a
    #: cohort event and needs its own CODE_REVISION bump.**
    training_exclusion_reason = Column(String(48))

    # Match status
    is_fixture = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)

    # Change marker for the local Parquet history mirror's incremental sync.
    #
    # On PostgreSQL the authoritative writer is the trg_matches_updated_at
    # trigger from migration 001, which also supplies the NOT NULL / DEFAULT
    # now() that the live column carries. The trigger is what catches the bulk
    # `query().update()` statements and raw SQL that SQLAlchemy's onupdate never
    # sees. The Python-side default/onupdate here keeps the column meaningful on
    # SQLite (dev only — no trigger, and no mirror either), and is deliberately
    # nullable so _migrate_missing_columns can add it to an existing dev DB
    # without needing a backfill.
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow, index=True)

    # Indexes on the columns hit by every form/xG/momentum query:
    #  · (home_team_id, is_fixture, match_date) — home form queries
    #  · (away_team_id, is_fixture, match_date) — away form queries
    #  · (is_fixture, match_date)               — upcoming fixtures scan
    #  · (league, is_fixture)                   — standings cache build
    __table_args__ = (
        Index("ix_match_home_team_fixture_date", "home_team_id", "is_fixture", "match_date"),
        Index("ix_match_away_team_fixture_date", "away_team_id", "is_fixture", "match_date"),
        Index("ix_match_fixture_date", "is_fixture", "match_date"),
        Index("ix_match_league_fixture", "league", "is_fixture"),
        # Date-only entry point for the batched odds prune, which selects victim
        # match ids by age. ix_match_fixture_date leads with is_fixture, so it
        # cannot serve a bare match_date range.
        Index("ix_matches_match_date", "match_date"),
    )

    # Relationships
    home_team = relationship("Team", foreign_keys=[home_team_id], back_populates="home_matches")
    away_team = relationship("Team", foreign_keys=[away_team_id], back_populates="away_matches")
    odds = relationship("Odds", back_populates="match")
    def __repr__(self):
        return f"<Match({self.home_team.name if self.home_team else 'TBD'} vs {self.away_team.name if self.away_team else 'TBD'}, {self.match_date})>"


class Player(Base):
    """Player model."""

    __tablename__ = 'players'

    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    team_id = Column(Integer, ForeignKey('teams.id'), index=True)
    position = Column(String(50))
    is_key_player = Column(Boolean, default=False)

    # Relationships
    team = relationship("Team", back_populates="players")
    injuries = relationship("Injury", back_populates="player")

    def __repr__(self):
        return f"<Player(name='{self.name}', position='{self.position}')>"


class Injury(Base):
    """Injury model."""

    __tablename__ = 'injuries'

    id = Column(Integer, primary_key=True)
    player_id = Column(Integer, ForeignKey('players.id'), index=True)
    team_id = Column(Integer, ForeignKey('teams.id'), index=True)
    injury_type = Column(String(100))
    start_date = Column(Date)
    status = Column(String(50))  # 'out', 'doubtful', 'available'
    source = Column(String(200))
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    # Relationships
    player = relationship("Player", back_populates="injuries")
    team = relationship("Team", back_populates="injuries")

    def __repr__(self):
        return f"<Injury({self.player.name if self.player else 'Unknown'}, {self.injury_type}, {self.status})>"


class Odds(Base):
    """Odds model."""

    __tablename__ = 'odds'

    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False)
    bookmaker = Column(String(50))
    market_type = Column(String(50))  # '1X2', 'over_under', 'btts', 'asian_handicap'
    selection = Column(String(50))
    odds_value = Column(Float, nullable=False)
    opening_odds = Column(Float, nullable=True)  # First-seen odds value (never overwritten)
    timestamp = Column(DateTime, default=utcnow)
    # Stage 18 C2. WHEN this system first saw the price. `opening_odds` is
    # frozen at first sight but carries no time, so "how long before kickoff was
    # this taken" was unanswerable (Stage 17's H4). matches.created_at cannot
    # proxy: 53.5% of match rows were created AFTER their own kickoff (mean +14
    # days) because they are backfill stamps. Existing rows stay NULL and are
    # never backfilled — a guessed first-sight time would look like evidence.
    first_seen_at = Column(DateTime, nullable=True)

    # Relationships
    match = relationship("Match", back_populates="odds")

    __table_args__ = (
        Index('ix_odds_match_bookie_market', 'match_id', 'bookmaker', 'market_type', 'selection', unique=True),
    )

    def __repr__(self):
        return f"<Odds({self.bookmaker}, {self.market_type}: {self.selection} @ {self.odds_value})>"


class SavedPick(Base):
    """Saved daily pick for tracking results and statistics."""

    __tablename__ = 'saved_picks'

    id = Column(Integer, primary_key=True)
    # index: hit by every per-match dedup, review lookup, footer read, and
    # settlement join — flagged by the Supabase performance advisor.
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False, index=True)
    pick_date = Column(Date, nullable=False)
    match_name = Column(String(200))
    league = Column(String(100))

    # Bet details
    market = Column(String(50))       # '1X2', 'Over 2.5', 'BTTS'
    selection = Column(String(100))   # 'Home Win', 'Over 2.5 Goals', 'BTTS Yes'
    odds = Column(Float)
    predicted_probability = Column(Float)
    expected_value = Column(Float)
    confidence = Column(Float)
    kelly_stake_percentage = Column(Float)
    risk_level = Column(String(20))
    used_fallback_odds = Column(Boolean, default=False)
    model_agreement = Column(String(20))  # unanimous/majority/split/solo — for analysis & filtering
    # Claude pick-review outcome (NULL = not reviewed). Makes the review's value
    # measurable: win rate of KEEP vs CHANGE picks answers "does the review help?"
    #: Does this row represent a bet that was actually taken?
    #:
    #: NULL           the pick stands (the overwhelming majority).
    #: 'consolidated' superseded by another pick on the same match that already
    #:                held the selection the review switched to. Preserved
    #:                rather than deleted — Stage 13 Step 1b. Deleting it would
    #:                take its MODEL pick_observation with it, and that row is
    #:                the frozen model's only record of its own taken price.
    #: 'void_*'       Stage 13 Part B: a defective fixture, voided not deleted.
    #:
    #: Deliberately NOT `result` (that is the match outcome, written by
    #: settlement) and NOT `review_action` (that is Claude's verdict, read by
    #: the report's KEEP/CHANGE breakdown). Overloading either would make a
    #: superseded pick indistinguishable from a settled or reviewed one.
    disposition = Column(String(24))

    @validates("disposition")
    def _disposition_is_write_once(self, _key, value):
        """NULL → a value, once. Never value → other value, never back to NULL.

        Stage 13 Step 1c. `is_paper` and `model_version` are write-once because
        there is exactly one site that writes them — the SavedPick(...) call in
        betting_agent. `disposition` cannot work that way: it is NULL at insert
        and set later, so "write-once" has to be enforced rather than arranged.

        It matters because the field is the audit trail for why a row exists
        but was never a bet. A second write would let a supersession be
        relabelled as a void (or the reverse), and the reason for the original
        exclusion is then unrecoverable — the row looks like it was always
        whatever it says last.

        Re-writing the SAME value is allowed: idempotent replay of a
        consolidation must not crash a production run. Only a CHANGING
        overwrite raises.
        """
        current = getattr(self, "disposition", None)
        if current is not None and value != current:
            raise ValueError(
                f"disposition is write-once: pick {self.id} is already "
                f"{current!r}; refusing to overwrite with {value!r}")
        return value

    #: Stage 13 (s5.3). ORTHOGONAL to `disposition`, deliberately.
    #:
    #: `disposition` answers "why did this leave the live record" and gates
    #: _live_only(). This answers "is the observation valid evidence about the
    #: model" and gates _valid_evidence(). A pick can be both superseded and
    #: built on corrupt inputs; one field cannot hold both without the second
    #: write erasing the first reason.
    #:
    #: NULL                     valid evidence
    #: 'void_corrupt_features'  real fixture, genuine wager, but the model's
    #:                          inputs described a different club
    evidence_status = Column(String(32))

    @validates("evidence_status")
    def _evidence_status_is_write_once(self, _key, value):
        """Same contract as `disposition`, same reason.

        Exclusion can be applied later but never undone, so a wrong stamp is
        unrecoverable. Re-writing the SAME value is allowed so an idempotent
        replay of the marking script cannot crash a run.
        """
        current = getattr(self, "evidence_status", None)
        if current is not None and value != current:
            raise ValueError(
                f"evidence_status is write-once: pick {self.id} is already "
                f"{current!r}; refusing to overwrite with {value!r}")
        return value

    review_action = Column(String(10))    # 'KEEP' or 'CHANGE'
    review_reason = Column(String(500))   # Claude's one-line justification
    # The MODEL's ORIGINAL pick, snapshotted at save time and never overwritten
    # when Claude applies a CHANGE. Lets us measure Claude's true added value
    # (final win-rate vs what the model alone would have done) and, later,
    # distil it. On a KEEP these equal selection/market/predicted_probability.
    model_market = Column(String(50))
    model_selection = Column(String(100))
    model_probability = Column(Float)
    model_result = Column(String(10))     # win/loss/void of the model's ORIGINAL pick

    # --- Stage 5 experiment metadata -----------------------------------------
    # Which model configuration produced this prediction. Stages 1-4 changed the
    # blend weight, Poisson half-life, rho, the de-vigging rule and six betting
    # gates; none of it was recorded, so picks from different systems were
    # pooled in the same statistics. See src/models/model_version.py.
    model_version = Column(String(64))

    # pending | captured | missing | late | invalid.
    # Explicit so a NULL closing_odds is never ambiguous (never captured?
    # rejected? captured after kickoff?). Only 'captured' may feed CLV.
    closing_capture_status = Column(String(16), default="pending")
    closing_bookmaker_count = Column(Integer)
    closing_fair_probability = Column(Float)

    # The model's own EV for its ORIGINAL selection, snapshotted before the
    # Claude review could change anything. Completes the pre/post pair alongside
    # model_market / model_selection / model_probability.
    pre_claude_ev = Column(Float)

    # --- Prospective-measurement columns (Stage 4, Phase 12) -----------------
    # The market's own opinion AT PREDICTION TIME, stored alongside the model's.
    # Without it, nothing downstream can reconstruct what the model was
    # disagreeing with: `predicted_probability` was recorded but the de-vigged
    # consensus it was compared against was not, so every retrospective question
    # of the form "was the model's edge real?" had to re-derive the market from
    # odds rows that had since been overwritten.
    market_probability = Column(Float)      # de-vigged consensus for this selection
    market_books = Column(Integer)          # how many books backed that consensus
    # Stage 51 step 4 (s5.25), THE COMPOSITION RECORD: the provider whose
    # Pinnacle anchored the probability ('theodds' | 'apifootball' |
    # 'oddspapi') and the providers of the books the taken price came from,
    # '+'-joined. NULL before s5.25. An 'oddspapi' anchor marks `odds` as the
    # INTERNAL measurement price, which no client text may show.
    anchor_source = Column(String(40), nullable=True)
    taken_source = Column(String(80), nullable=True)

    # Recorded for measurement only, not offered as a live recommendation.
    # Set when betting.paper_trading_mode is on. Paper picks are excluded from
    # ROI reporting by default so they cannot flatter or damage the live record.
    is_paper = Column(Boolean, default=False)

    # Closing line for THIS selection — the consensus decimal price at (or as
    # close as possible to) kickoff. Populated by scripts/capture_closing_lines.py.
    #
    # Without it, closing line value cannot be computed at all: the 2026-08-07
    # audit found 0 of 124,158 odds rows on picked matches carried a timestamp
    # after the pick day, so the odds table holds a ~6h-before-kickoff snapshot
    # and nothing later. CLV is the strongest available diagnostic for a betting
    # model — a strategy with persistent positive CLV and short-run negative ROI
    # is working, and one with negative CLV is not, however its ROI looks.
    closing_odds = Column(Float)
    closing_odds_captured_at = Column(DateTime)

    # Result (NULL = pending)
    result = Column(String(10))       # 'win', 'loss', 'void', or NULL
    actual_home_goals = Column(Integer)
    actual_away_goals = Column(Integer)
    settled_at = Column(DateTime)

    created_at = Column(DateTime, default=utcnow)

    # Dedup was application-level read-then-write, which two concurrent workers
    # both pass. A duplicated pick is not cosmetic: every statistic here is a
    # count over this table — win rate, ROI, Brier, the Bayesian weight learner,
    # and the drawdown breaker that sizes real stakes. The database arbitrates
    # now; save_picks() still checks first as a cheap fast path.
    __table_args__ = (
        Index("ix_saved_picks_dedup", "match_id", "selection", "pick_date",
              unique=True),
    )

    # Relationships
    match = relationship("Match")

    def __repr__(self):
        status = self.result or "pending"
        return f"<SavedPick({self.match_name}: {self.selection} @ {self.odds} — {status})>"


class ApiBudget(Base):
    """Cross-process daily request budget for an external API.

    ``ApiFootballScraper`` counted spend in ``self._requests_today``, an instance
    attribute reset to 0 on construction and never persisted — so the "100
    requests/day" cap was enforced *per process*, and the daily job runs seven of
    them. This table makes the counter global, and quota is claimed with one
    conditional UPDATE whose row lock serialises concurrent claimants.
    """

    __tablename__ = 'api_budget'

    day = Column(Date, primary_key=True)
    provider = Column(String(50), primary_key=True)
    used = Column(Integer, nullable=False, default=0)
    # Trailing underscore: `limit` is a reserved word in several dialects.
    limit_ = Column("limit_", Integer, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    __table_args__ = (
        Index("ix_api_budget_day", "day"),
    )

    def __repr__(self):
        return f"<ApiBudget({self.provider} {self.day}: {self.used}/{self.limit_})>"


class PickObservation(Base):
    """One (pick, attribution) CLV observation — Stage 10, migration 006.

    The experiment measures two series and they are different bets:

        model — the FROZEN Stage 5 selection
        final — the selection actually persisted, after the Claude review

    ``taken_odds`` is written at pick-save time, BEFORE the review can
    overwrite anything, because that is the only moment the model's price
    exists. On a CHANGE, ``_apply_decision`` assigns
    ``primary.odds = float(new.odds)`` and the model's price is gone from
    ``saved_picks`` for good: the odds table holds one row per
    (match, bookmaker, market, selection) and overwrites it on every refresh,
    so there is no price history to recover it from. Inverting the stored EV is
    unsound for Draw No Bet, whose EV is scaled by an unstored P(decisive).

    On an unchanged pick both rows carry the same market, selection and price.
    Closing capture then resolves ONE close and attributes it to both — one API
    observation, two attributions, and still one fixture in the statistics.
    """

    __tablename__ = 'pick_observations'

    id = Column(Integer, primary_key=True)
    pick_id = Column(Integer, ForeignKey('saved_picks.id', ondelete='CASCADE'),
                     nullable=False, index=True)

    #: Declared so SQLAlchemy's unit of work knows a pick must be INSERTed
    #: before its observations. A bare column-level ForeignKey gives the DDL
    #: the constraint but gives the mapper no ordering dependency, so a session
    #: that adds both in one flush can emit them the wrong way round and trip
    #: the constraint.
    #:
    #: `cascade="all, delete-orphan"` — Stage 13, defect A1.
    #:
    #: Stage 10 declared this relationship with SQLAlchemy's DEFAULT cascade
    #: ("save-update, merge"). On `session.delete(pick)` that makes the ORM
    #: de-associate the children rather than remove them: it emits
    #: `UPDATE pick_observations SET pick_id = NULL`, which a NOT NULL column
    #: refuses. The database's own ON DELETE CASCADE never got the chance to
    #: fire, because the UPDATE happens first and aborts the transaction.
    #:
    #: Production impact: every Claude-review consolidation between 2026-08-10
    #: and 2026-08-14 rolled back — six matches lost their KEEP/CHANGE verdict.
    #:
    #: THE CHOICE, stated deliberately: the ORM deletes the children. The
    #: alternative is `passive_deletes=True`, which stays silent and lets the
    #: database's ON DELETE CASCADE do the work — fewer statements, and the
    #: schema already declares it. It is rejected because this project runs on
    #: PostgreSQL in production and SQLite everywhere else, and SQLite enforces
    #: foreign keys only when `PRAGMA foreign_keys = ON` is set per connection.
    #: Under `passive_deletes` a test or local run that forgot the pragma would
    #: silently orphan observations instead of failing. ORM-side cascade behaves
    #: identically on both backends and does not depend on connection state.
    #:
    #: The DDL's ON DELETE CASCADE stays as a backstop for the two non-ORM
    #: delete paths in the codebase. Both halves now agree: children go.
    pick = relationship(
        "SavedPick",
        backref=backref("observations", cascade="all, delete-orphan"),
    )

    #: 'model' or 'final'. Constrained in the database as well as here, so a
    #: third value cannot quietly create a series nothing reports on.
    attribution = Column(String(8), nullable=False)
    market = Column(String(50), nullable=False)
    selection = Column(String(100), nullable=False)

    #: The price at the moment of the pick. Never reconstructed.
    taken_odds = Column(Float, nullable=False)
    taken_at = Column(DateTime, nullable=False)

    closing_odds = Column(Float)
    closing_captured_at = Column(DateTime)
    closing_status = Column(String(16), nullable=False, default='pending')
    closing_book_count = Column(Integer)
    closing_fair_prob = Column(Float)

    __table_args__ = (
        UniqueConstraint('pick_id', 'attribution',
                         name='uq_pick_observations_pick_attribution'),
        CheckConstraint("attribution IN ('model', 'final')",
                        name='ck_pick_observations_attribution'),
        Index('ix_pick_observations_pending', 'closing_status'),
    )

    def __repr__(self):
        return (f"<PickObservation(pick={self.pick_id} {self.attribution} "
                f"{self.selection} @{self.taken_odds} "
                f"close={self.closing_odds} {self.closing_status})>")


class OddsSnapshot(Base):
    """Stage 18 C1 — the price PATH. Append-only; `odds` keeps the price.

    DELIBERATELY NO UNIQUE CONSTRAINT on (match, bookmaker, market, selection).
    That absence is the feature: a second row for the same key at a later
    `observed_at` is the entire point. `odds` is unique on that key and is
    overwritten, which is why it holds two observations and never a third, and
    why Stage 17 could not test momentum.

    Nothing reads this table yet. It is written so that Stage 19 can.
    """

    __tablename__ = 'odds_snapshots'

    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False)
    bookmaker = Column(String(100), nullable=False)
    market_type = Column(String(50), nullable=False)
    selection = Column(String(50), nullable=False)
    odds_value = Column(Float, nullable=False)
    observed_at = Column(DateTime, nullable=False, default=utcnow)
    #: Stage 31 Part A, 2026-11-12. THE BOOKMAKER'S OWN CLOCK, not ours.
    #: `observed_at` is when WE fetched the quote; this is when THE BOOK last
    #: changed it, as the feed reports it (naive UTC). The difference is the
    #: quote's AGE, and it is the only thing that separates a generous price
    #: from a slow one -- Stage 30 could not explain three Kambi books winning
    #: 7-10pp above the anchor's fair price for want of exactly this.
    #:
    #: NULL MEANS UNEVALUATED, NEVER FRESH. The Odds API reports it per
    #: bookmaker and per market; API-Football reports one `update` per FIXTURE,
    #: which is not a bookmaker's own stamp, so its rows carry NULL. Every row
    #: written before this column existed is NULL too and is never backfilled:
    #: a guessed age would look like evidence.
    book_last_update = Column(DateTime, nullable=True)

    __table_args__ = (
        Index('ix_odds_snapshots_key_time', 'match_id', 'bookmaker',
              'market_type', 'selection', 'observed_at'),
    )

    def __repr__(self):
        return (f"<OddsSnapshot({self.bookmaker} {self.market_type}: "
                f"{self.selection} @ {self.odds_value} at {self.observed_at})>")


class InjuryObservation(Base):
    """Stage 18 C3 — what was known about an injury, and WHEN it was known.

    `injuries` holds current status and is overwritten. Measured 2026-08-25: 34
    rows in the whole database, all dated 2026-08-17/18, while CI logs show runs
    fetching 128-198 injuries in March-May. The history was fetched daily and
    discarded daily.

    `observed_at` is the point. An injury moves a line WHEN THE NEWS ARRIVES; a
    current-status snapshot cannot tell a two-week-old absence from this
    morning's announcement.

    Cohort-neutral: Stage 14 established injuries reach only the Claude review
    prompt and never the model.
    """

    __tablename__ = 'injury_observations'

    id = Column(Integer, primary_key=True)
    player_id = Column(Integer, nullable=True)
    team_id = Column(Integer, nullable=False)
    injury_type = Column(String(100))
    status = Column(String(50))
    start_date = Column(Date)
    source = Column(String(50))
    observed_at = Column(DateTime, nullable=False, default=utcnow)

    __table_args__ = (
        Index('ix_injury_obs_team_time', 'team_id', 'observed_at'),
    )

    def __repr__(self):
        return (f"<InjuryObservation(team={self.team_id} {self.status} "
                f"at {self.observed_at})>")


class PickRun(Base):
    """Stage 32 Part A -- what one picks run concluded about its day.

    The loss alert reads this to tell a day the rule EVALUATED and found
    nothing qualifying (a state) from a day the pipeline never finished
    evaluating (a failure). Append-only: a re-run adds a row and the latest
    row for a day is the one that counts. Vocabulary and the classifier live
    in `src/data/pick_runs.py`.

    Cohort-neutral: it records an outcome and selects nothing.
    """

    __tablename__ = 'pick_runs'

    id = Column(Integer, primary_key=True)
    pick_date = Column(Date, nullable=False)
    recorded_at = Column(DateTime, nullable=False, default=utcnow)
    selection_mode = Column(String(32))
    outcome = Column(String(32), nullable=False)
    #: fixtures found for the day before the odds filter; None = not reached
    fixtures_on_slate = Column(Integer, nullable=True)
    #: fixtures actually analysed; None = not reached
    fixtures_evaluated = Column(Integer, nullable=True)
    analysis_errors = Column(Integer, nullable=False, default=0)
    picks_saved = Column(Integer, nullable=False, default=0)
    model_version = Column(String(64))
    # Stage 51 step 3: each price source's state for the day, e.g.
    # "oddspapi=OK" or "oddspapi=DEGRADED:BUDGET_GUARD". A degraded OddsPapi
    # pull leaves the anchor leagues unpriced; it never fails the run.
    price_sources = Column(String(200), nullable=True)

    __table_args__ = (
        Index('ix_pick_runs_date', 'pick_date', 'recorded_at'),
    )

    def __repr__(self):
        return (f"<PickRun({self.pick_date} {self.outcome} "
                f"{self.picks_saved}/{self.fixtures_evaluated})>")


class ShadowPick(Base):
    """Stage 32 Part B -- the pick the STANDARD rule would have made.

    Under `confident_value` the standard rule is still computed for every
    fixture and its top pick is stored HERE -- never in `saved_picks`, never
    sent, never staked -- so the paired comparison the switch was decided on
    continues prospectively, on the same fixtures, from the first day.

    It is graded on read (`FootballBettingAgent._grade_selection` against the
    match score), so settlement is untouched. One row per (day, match, rule).
    """

    __tablename__ = 'shadow_picks'

    id = Column(Integer, primary_key=True)
    pick_date = Column(Date, nullable=False)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False)
    rule = Column(String(32), nullable=False)
    market = Column(String(50))
    selection = Column(String(100))
    odds = Column(Float)
    predicted_probability = Column(Float)
    expected_value = Column(Float)
    confidence = Column(Float)
    model_agreement = Column(String(20))
    is_forced = Column(Boolean, default=False)
    #: the LIVE cohort the shadow was computed beside
    live_model_version = Column(String(64))
    created_at = Column(DateTime, nullable=False, default=utcnow)
    # Stage 51 step 4: the composition record, as on saved_picks.
    anchor_source = Column(String(40), nullable=True)
    taken_source = Column(String(80), nullable=True)

    __table_args__ = (
        UniqueConstraint('pick_date', 'match_id', 'rule',
                         name='uq_shadow_pick_day_match_rule'),
    )

    def __repr__(self):
        return (f"<ShadowPick({self.pick_date} {self.rule} {self.match_id} "
                f"{self.selection} @ {self.odds})>")


class MatchScoreReport(Base):
    """Each source's reported score, as written. Stage 39 D, 2026-12-02.

    Grading reads `matches.home_goals/away_goals`, which hold whichever source
    wrote LAST; a wrong first score that is never overwritten leaves no trace.
    One row per (match, source, reported score) from now on -- NO backfill --
    so disagreements between sources can be counted. Grading is unchanged:
    nothing reads this table to settle a pick. Written by
    `src.data.score_reports` in its own transaction after the score's commit.
    """

    __tablename__ = 'match_score_reports'

    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False,
                      index=True)
    source = Column(String(32), nullable=False)
    home_goals = Column(Integer, nullable=False)
    away_goals = Column(Integer, nullable=False)
    fetched_at = Column(DateTime, nullable=False, default=utcnow)

    __table_args__ = (
        UniqueConstraint('match_id', 'source', 'home_goals', 'away_goals',
                         name='uq_score_report_match_source_score'),
    )


class OddsPapiProbe(Base):
    """One Pinnacle price seen by the OddsPapi measurement probe. Stage 39 C.

    MEASUREMENT ONLY: nothing on the picks path reads this table, and its rows
    are never committed or published -- OddsPapi's terms forbid redistributing
    their data; reports carry aggregates only. Written by
    `scripts/oddspapi_probe.py` after the day's card has been delivered.
    """

    __tablename__ = 'oddspapi_probe'

    id = Column(Integer, primary_key=True)
    probe_day = Column(Date, nullable=False, index=True)
    fetched_at = Column(DateTime, nullable=False, default=utcnow)
    op_fixture_id = Column(String(40), nullable=False)
    tournament_id = Column(Integer)
    start_time = Column(DateTime)
    #: our fixture, when matched; `match_method` says how
    match_id = Column(Integer, ForeignKey('matches.id'), index=True)
    match_method = Column(String(24))
    market = Column(String(16))          # '1x2' | 'totals' | 'btts'
    line = Column(String(8))             # '2.5' for totals, '' otherwise
    outcome = Column(String(16))         # 'home'|'draw'|'away'|'over'|...
    price = Column(Float)
    bookmaker_active = Column(Boolean)
    changed_at = Column(DateTime)


class OddsPapiProbeRun(Base):
    """One probe run's budget and outcome. Stage 39 C."""

    __tablename__ = 'oddspapi_probe_runs'

    id = Column(Integer, primary_key=True)
    probe_day = Column(Date, nullable=False, index=True)
    recorded_at = Column(DateTime, nullable=False, default=utcnow)
    state = Column(String(32), nullable=False)
    billable_requests = Column(Integer, nullable=False, default=0)
    request_count = Column(Integer)      # /v4/account after the run
    request_limit = Column(Integer)
    fixtures_ours = Column(Integer)
    fixtures_matched = Column(Integer)
    rows_written = Column(Integer)
    note = Column(Text)                  # redacted, never a URL


class OddsPapiClosing(Base):
    """The last pre-kickoff Pinnacle price for a settled pick or shadow pick,
    from OddsPapi `/v4/historical-odds`. Stage 50 A2. MEASUREMENT ONLY: it
    never feeds the card, and `closing_line_capture` stays retired. Private
    (RLS on, created through `create_tables_with_rls`); the prices never
    leave the database except as aggregates."""

    __tablename__ = 'oddspapi_closing'
    __table_args__ = (
        UniqueConstraint('pick_kind', 'pick_id',
                         name='uq_oddspapi_closing_pick'),
    )

    id = Column(Integer, primary_key=True)
    pick_kind = Column(String(8), nullable=False)       # 'pick' | 'shadow'
    pick_id = Column(Integer, nullable=False)
    match_id = Column(Integer, ForeignKey('matches.id'), index=True)
    model_version = Column(String(80))
    op_fixture_id = Column(String(40), nullable=False)
    op_market_id = Column(String(12), nullable=False)
    op_outcome_id = Column(String(12), nullable=False)
    taken_odds = Column(Float)
    closing_price = Column(Float, nullable=False)
    closing_at = Column(DateTime, nullable=False)       # createdAt of that entry
    kickoff = Column(DateTime, nullable=False)
    fetched_at = Column(DateTime, nullable=False, default=utcnow)


class CandidateGoalsPick(Base):
    """A WOULD-BE pick of the both-teams-to-score / O/U 1.5 candidate
    (docs/btts-ou15-candidate-registration.md, 2026-12-12). MEASUREMENT ONLY:
    nothing in the picks path reads or writes it, it is never sent and the
    selection harness never hashes it. Private (RLS on, created through
    `create_tables_with_rls`); `price` and `closing_price` are OddsPapi's
    and never leave the database except as aggregates."""

    __tablename__ = 'candidate_goals_picks'
    __table_args__ = (
        UniqueConstraint('pick_date', 'match_id',
                         name='uq_candidate_goals_pick'),
    )

    id = Column(Integer, primary_key=True)
    pick_date = Column(Date, nullable=False, index=True)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False)
    market = Column(String(8), nullable=False)          # 'btts' | 'ou15'
    selection = Column(String(32), nullable=False)      # pipeline name
    probability = Column(Float, nullable=False)         # blended = Shin
    price = Column(Float, nullable=False)               # OddsPapi Pinnacle
    pulled_at = Column(DateTime, nullable=False)
    kickoff = Column(DateTime, nullable=False)
    live_pick_probability = Column(Float, nullable=True)  # what it beat
    model_version = Column(String(64))
    closing_price = Column(Float, nullable=True)
    closing_at = Column(DateTime, nullable=True)
    closing_state = Column(String(24), nullable=True)   # FOUND | NONE | ...
    closing_probability = Column(Float, nullable=True)  # Shin, same selection
    recorded_at = Column(DateTime, nullable=False, default=utcnow)



class NewsEnrichment(Base):
    """One pick's shadow news enrichment. Stage 55 C, 2026-12-16.

    MEASUREMENT ONLY (docs/news-enrichment-registration.md): written by
    scripts/news_enrichment.py after the card is sent; nothing on the picks
    path, the card or the selection harness reads it. Sources keep URL,
    title, published time and a snippet of at most 300 characters, never the
    article text. JSON fields are stored as text.
    """

    __tablename__ = 'news_enrichments'
    __table_args__ = (UniqueConstraint('pick_kind', 'pick_id',
                                       name='uq_news_enrichment_pick'),)

    id = Column(Integer, primary_key=True)
    pick_date = Column(Date, nullable=False, index=True)
    pick_kind = Column(String(8), nullable=False)        # 'live' | 'shadow'
    pick_id = Column(Integer, nullable=False)
    match_id = Column(Integer, ForeignKey('matches.id'), index=True)
    market = Column(String(50))
    selection = Column(String(100))
    snapshot_at = Column(DateTime, nullable=False)       # the pick run's time
    run_at = Column(DateTime, nullable=False, default=utcnow)
    status = Column(String(24), nullable=False)          # OK | NO_SOURCES | ...
    verdict = Column(String(16), nullable=True)
    confidence = Column(String(8), nullable=True)
    evidence = Column(Text, nullable=True)               # JSON list
    risk_flags = Column(Text, nullable=True)             # JSON list
    unknowns = Column(Text, nullable=True)               # JSON list
    sources = Column(Text, nullable=True)                # JSON list, snippets
    source_counts = Column(Text, nullable=True)          # JSON: kept/dropped
    model = Column(String(64), nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    tavily_credits = Column(Integer, nullable=False, default=0)
    llm_tokens = Column(Integer, nullable=False, default=0)
