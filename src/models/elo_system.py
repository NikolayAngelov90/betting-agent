"""Elo rating system for football teams."""

import math
from collections import Counter, defaultdict
from datetime import date
from typing import Dict, List, Optional, Tuple

from src.data.database import get_db
from src.data.match_history import get_completed_matches
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger()

DEFAULT_ELO = 1500
K_FACTOR = 32
HOME_ADVANTAGE = 65

# ── League strength (Stage 51 step 2; registered docs/league-strength-
# combination-registration.md, a01f0f9; ADOPTED ca4c3bb) ──────────────────
#: `models.league_strength`. "none" is the deployed s5.24 behaviour, kept
#: byte-for-byte: every rating pulled toward DEFAULT_ELO when the calendar
#: year changes. "season_offsets" is E-ab: a per-league season regression
#: toward the league's own mean, plus league offsets on cross-league matches.
MODE_NONE = "none"
MODE_SEASON_OFFSETS = "season_offsets"
LEAGUE_STRENGTH_MODES = (MODE_NONE, MODE_SEASON_OFFSETS)
#: The UEFA club competitions: the only matches where two domestic leagues meet.
UEFA_CLUB = ("europe/champions-league", "europe/europa-league",
             "europe/europa-conference-league")
#: Leagues whose season turns at 1 January; every other league turns at 1 July.
CALENDAR_YEAR_LEAGUES = frozenset({"sweden/allsvenskan", "norway/eliteserien",
                                   "finland/veikkausliiga"})
#: Offset step eta_L = OFFSET_SCALE / (OFFSET_N0 + n_L), n_L the league's
#: prior cross-league matches. Registered constants, not tuned.
OFFSET_SCALE, OFFSET_N0 = 400.0, 20.0


def is_domestic_league(league: Optional[str]) -> bool:
    """A league that can be a team's domestic league."""
    return bool(league) and not league.startswith(("europe/", "world/", "other/"))


def domestic_of(counts: Counter) -> Optional[str]:
    """A team's domestic league: its most frequent domestic league so far
    (ties to the larger name, as the study). None when it has none."""
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else None


def season_boundaries(a: date, b: date) -> List[date]:
    """Every 1 January and 1 July in (a, b], in order."""
    out = []
    for y in range(a.year, b.year + 1):
        for mo in (1, 7):
            bd = date(y, mo, 1)
            if a < bd <= b:
                out.append(bd)
    return sorted(out)


class EloRatingSystem:
    """Maintains and updates Elo ratings for all teams.

    Uses home advantage factor and calculates win/draw/lose probabilities
    from rating differences.
    """

    def __init__(self, k_factor: int = K_FACTOR, home_advantage: int = HOME_ADVANTAGE):
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.ratings: Dict[int, float] = {}
        self.history: Dict[int, list] = {}
        self.mode = MODE_NONE
        self.offsets: Dict[str, float] = defaultdict(float)
        self._n_cross: Dict[str, int] = defaultdict(int)
        self._dom: Dict[int, Counter] = defaultdict(Counter)

    def fit(self, league: str = None, as_of_date=None):
        """Build Elo ratings by processing all historical matches chronologically.

        Applies between-season regression toward the mean so that stale ratings
        from years ago don't dominate. When the year changes between consecutive
        matches, all ratings are regressed toward DEFAULT_ELO by a configurable
        factor (default 1/3 — e.g. a team rated 1800 becomes 1700).

        Args:
            league: Optional league filter
            as_of_date: When set, only matches before this date are processed.
                Used by the tuning pipeline to avoid look-ahead leakage when
                evaluating the model on past picks.
        """
        config = get_config()
        regression_factor = config.get("models.elo_season_regression", 0.33)
        mode = config.get("models.league_strength", MODE_NONE) or MODE_NONE
        if mode not in LEAGUE_STRENGTH_MODES:
            raise ValueError(f"models.league_strength={mode!r} is not one of "
                             f"{LEAGUE_STRENGTH_MODES}")

        # Reset state so we don't carry forward ratings from a previous fit.
        self.ratings = {}
        self.history = {}
        self.mode = mode
        self.offsets = defaultdict(float)
        self._n_cross = defaultdict(int)
        self._dom = defaultdict(Counter)

        # Egress: this used to be `session.query(Match)` — SELECT matches.*, all
        # 45 columns (~329 B/row) for every completed match, with no LIMIT, on
        # each of the ~10 fits per CI day. Elo reads exactly five of those
        # columns. get_completed_matches serves a 9-column projection from a
        # per-process cache, so the whole day costs one fetch per process.
        db = get_db()
        matches = get_completed_matches(db, league=league, as_of_date=as_of_date)

        if mode == MODE_SEASON_OFFSETS:
            self._fit_season_offsets(matches, regression_factor)
            logger.info(f"Elo ratings calculated for {len(self.ratings)} teams "
                        f"(league strength: {mode}, "
                        f"{sum(1 for v in self.offsets.values() if v)} league offsets)")
            return

        prev_year = None
        for match in matches:
            # Between-season regression toward the mean
            m_date = match.match_date
            m_year = m_date.year if m_date else None
            if prev_year is not None and m_year is not None and m_year > prev_year:
                for team_id in list(self.ratings.keys()):
                    self.ratings[team_id] = (
                        self.ratings[team_id] * (1 - regression_factor)
                        + DEFAULT_ELO * regression_factor
                    )
            if m_year is not None:
                prev_year = m_year

            self._process_match(
                match.home_team_id, match.away_team_id,
                match.home_goals, match.away_goals,
            )

        logger.info(f"Elo ratings calculated for {len(self.ratings)} teams")

    def _fit_season_offsets(self, matches, regression_factor: float) -> None:
        """E-ab, exactly as registered and run in the study.

        One timing difference, the same one the deployed E0 has at 1 January:
        a season boundary is applied when the first match AFTER it is
        processed. The study applies it before predicting that match, so a
        prediction made between a boundary and the stream's next match sees
        unregressed ratings here. With matches on almost every day, that
        window is a day or two at 1 January and 1 July.
        tests/test_league_strength_live.py proves equality outside it."""
        last_date = None
        for match in matches:
            d = match.match_date.date() if match.match_date else None
            if last_date is not None and d is not None:
                for bd in season_boundaries(last_date, d):
                    self._season_regress(bd, regression_factor)
            if d is not None:
                last_date = d
            h, a, lg = match.home_team_id, match.away_team_id, match.league
            dh, da = self._cross_pair(h, a, lg)
            o = (self.offsets[dh] - self.offsets[da]) if dh else 0.0
            e = self._process_match(h, a, match.home_goals, match.away_goals,
                                    offset=o)
            if dh:
                act = (1.0 if match.home_goals > match.away_goals else
                       0.5 if match.home_goals == match.away_goals else 0.0)
                self.offsets[dh] += OFFSET_SCALE / (OFFSET_N0 + self._n_cross[dh]) * (act - e)
                self.offsets[da] -= OFFSET_SCALE / (OFFSET_N0 + self._n_cross[da]) * (act - e)
                self._n_cross[dh] += 1
                self._n_cross[da] += 1
            if is_domestic_league(lg):
                self._dom[h][lg] += 1
                self._dom[a][lg] += 1

    def _season_regress(self, bd: date, factor: float) -> None:
        """At boundary `bd`, each team of a league whose season turns then moves
        toward its league's mean rating; teams with no known domestic league
        move toward DEFAULT_ELO at 1 July."""
        cal = bd.month == 1
        by_lg: Dict[Optional[str], list] = defaultdict(list)
        for t in self.ratings:
            lg = domestic_of(self._dom[t])
            if lg is None:
                if not cal:
                    by_lg[None].append(t)
                continue
            if (lg in CALENDAR_YEAR_LEAGUES) == cal:
                by_lg[lg].append(t)
        for lg, teams in by_lg.items():
            mean = (DEFAULT_ELO if lg is None
                    else sum(self.ratings[t] for t in teams) / len(teams))
            for t in teams:
                self.ratings[t] = self.ratings[t] * (1 - factor) + mean * factor

    def _cross_pair(self, home_id: int, away_id: int, league: Optional[str]):
        """(home domestic, away domestic) for a CROSS-LEAGUE match under the
        offsets mode, else (None, None)."""
        if self.mode != MODE_SEASON_OFFSETS or league not in UEFA_CLUB:
            return None, None
        dh, da = domestic_of(self._dom[home_id]), domestic_of(self._dom[away_id])
        if dh is None or da is None or dh == da:
            return None, None
        return dh, da

    def league_delta(self, home_id: int, away_id: int,
                     league: Optional[str]) -> float:
        """o_home - o_away for a cross-league match; 0.0 otherwise (and always
        0.0 when the mode is "none"). Poisson scales by this (P-ab)."""
        dh, da = self._cross_pair(home_id, away_id, league)
        return (self.offsets[dh] - self.offsets[da]) if dh else 0.0

    def get_rating(self, team_id: int) -> float:
        """Get current Elo rating for a team."""
        return self.ratings.get(team_id, DEFAULT_ELO)

    def predict(self, home_team_id: int, away_team_id: int,
                league: Optional[str] = None) -> Dict:
        """Predict match outcome probabilities from Elo ratings.

        Args:
            home_team_id: Home team database ID
            away_team_id: Away team database ID

        Returns:
            Dictionary with outcome probabilities
        """
        home_elo = (self.get_rating(home_team_id) + self.home_advantage
                    + self.league_delta(home_team_id, away_team_id, league))
        away_elo = self.get_rating(away_team_id)

        home_win_prob, draw_prob, away_win_prob = self._calculate_probabilities(
            home_elo, away_elo
        )

        return {
            "home_win": round(home_win_prob, 4),
            "draw": round(draw_prob, 4),
            "away_win": round(away_win_prob, 4),
            "home_elo": round(self.get_rating(home_team_id), 1),
            "away_elo": round(self.get_rating(away_team_id), 1),
            "elo_difference": round(home_elo - away_elo, 1),
            "model": "elo",
        }

    def _process_match(self, home_id: int, away_id: int,
                       home_goals: int, away_goals: int,
                       offset: float = 0.0) -> float:
        """Update Elo ratings based on a match result; returns the home side's
        expected score. `offset` (cross-league matches under the offsets mode
        only) shifts the expectation, not the stored ratings."""
        home_elo = self.ratings.get(home_id, DEFAULT_ELO) + self.home_advantage + offset
        away_elo = self.ratings.get(away_id, DEFAULT_ELO)

        # Expected scores
        home_expected = self._expected_score(home_elo, away_elo)
        away_expected = 1 - home_expected

        # Actual scores (1 = win, 0.5 = draw, 0 = loss)
        if home_goals > away_goals:
            home_actual, away_actual = 1.0, 0.0
        elif home_goals == away_goals:
            home_actual, away_actual = 0.5, 0.5
        else:
            home_actual, away_actual = 0.0, 1.0

        # Goal difference multiplier
        gd = abs(home_goals - away_goals)
        gd_multiplier = math.log(max(gd, 1) + 1)

        # Update ratings
        home_new = self.ratings.get(home_id, DEFAULT_ELO) + \
                   self.k_factor * gd_multiplier * (home_actual - home_expected)
        away_new = self.ratings.get(away_id, DEFAULT_ELO) + \
                   self.k_factor * gd_multiplier * (away_actual - away_expected)

        self.ratings[home_id] = home_new
        self.ratings[away_id] = away_new

        # Track history
        self.history.setdefault(home_id, []).append(home_new)
        self.history.setdefault(away_id, []).append(away_new)
        return home_expected

    def _expected_score(self, rating_a: float, rating_b: float) -> float:
        """Calculate expected score using logistic formula."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def _calculate_probabilities(self, home_elo: float,
                                  away_elo: float) -> Tuple[float, float, float]:
        """Convert Elo ratings to 1X2 probabilities.

        Uses a calibrated approach where draw probability is estimated
        from the rating difference.
        """
        diff = home_elo - away_elo
        home_expected = self._expected_score(home_elo, away_elo)

        # Draw probability decreases as rating difference increases
        draw_prob = max(0.15, 0.28 - abs(diff) / 2000.0)

        # Distribute remaining probability
        remaining = 1.0 - draw_prob
        home_win = remaining * home_expected
        away_win = remaining * (1 - home_expected)

        return home_win, draw_prob, away_win
