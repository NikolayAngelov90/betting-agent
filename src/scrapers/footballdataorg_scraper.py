"""football-data.org API client — free fixtures, results, and standings.

Free tier: 10 calls/minute, **no daily limit**, 9 relevant competitions:
  PL  - Premier League       CL  - Champions League
  BL1 - Bundesliga           DED - Eredivisie
  PD  - La Liga              PPL - Primeira Liga
  SA  - Serie A              ELC - Championship
  FL1 - Ligue 1

Register for a free API key at https://www.football-data.org/

Used as a reliable, quota-free supplement for top-league fixture/result data.
Supplements Flashscore (Selenium-based) which can fail on Chrome crashes.
API-Football quota is freed for rich odds markets (Over/Under 1.5, Team Goals).
"""

import asyncio
import os
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import httpx

from src.data.database import get_db
from src.data.models import Match, Team
from src.utils.logger import get_logger

logger = get_logger()

BASE_URL = "https://api.football-data.org/v4"

# ONE DEFINITION. The map and the status sets moved to
# `footballdata_competitions`, which imports nothing, because `ci_audit` needs
# them and installs no packages. Duplicating them here would be THE HABIT.
from src.scrapers.footballdata_competitions import (  # noqa: E402
    COMPETITION_MAP, STATUS_NOT_PLAYABLE as _STATUS_NOT_PLAYABLE,
    STATUS_UPCOMING as _STATUS_UPCOMING)

# football-data.org full team name → name used in our DB (from football-data.co.uk CSVs)
TEAM_NAME_MAP: Dict[str, str] = {
    # Portugal -- football-data.org's FULL names. 2026-12-12: unmapped, they
    # reached the resolver as-is and grew rows 764 "Sporting Clube de
    # Portugal", 572 "Sport Lisboa e Benfica" and 492 "Sporting Clube de
    # Braga" beside the clubs' established rows.
    "Sporting Clube de Portugal": "Sporting CP",
    "Sport Lisboa e Benfica": "Benfica",
    "Sporting Clube de Braga": "Braga",
    # England — Premier League
    "Arsenal FC": "Arsenal",
    "Chelsea FC": "Chelsea",
    "Liverpool FC": "Liverpool",
    "Manchester City FC": "Man City",
    "Manchester United FC": "Man United",
    "Tottenham Hotspur FC": "Tottenham",
    "Newcastle United FC": "Newcastle",
    "Aston Villa FC": "Aston Villa",
    "West Ham United FC": "West Ham",
    "Brighton & Hove Albion FC": "Brighton",
    "Wolverhampton Wanderers FC": "Wolves",
    "Fulham FC": "Fulham",
    "Brentford FC": "Brentford",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Nottingham Forest FC": "Nott'm Forest",
    "Leicester City FC": "Leicester",
    "Burnley FC": "Burnley",
    "Sheffield United FC": "Sheffield United",
    "Luton Town FC": "Luton",
    "Ipswich Town FC": "Ipswich",
    "AFC Bournemouth": "Bournemouth",
    "Southampton FC": "Southampton",
    # England — Championship
    "Leeds United FC": "Leeds",
    "Sunderland AFC": "Sunderland",
    "Middlesbrough FC": "Middlesbrough",
    "Norwich City FC": "Norwich",
    "Coventry City FC": "Coventry",
    "West Bromwich Albion FC": "West Brom",
    "Preston North End FC": "Preston",
    "Swansea City AFC": "Swansea",
    "Hull City AFC": "Hull",
    "Blackburn Rovers FC": "Blackburn",
    "Bristol City FC": "Bristol City",
    "Stoke City FC": "Stoke",
    "Queens Park Rangers FC": "QPR",
    "Millwall FC": "Millwall",
    "Cardiff City FC": "Cardiff",
    "Birmingham City FC": "Birmingham",
    "Derby County FC": "Derby",
    "Watford FC": "Watford",
    "Plymouth Argyle FC": "Plymouth",
    "Sheffield Wednesday FC": "Sheff Wed",
    "Peterborough United FC": "Peterborough",
    "Portsmouth FC": "Portsmouth",
    "Oxford United FC": "Oxford",
    "Hannover 96": "Hannover",
    "SG Dynamo Dresden": "Dynamo Dresden",
    # Germany — Bundesliga
    "FC Bayern München": "Bayern Munich",
    "Bayer 04 Leverkusen": "Leverkusen",
    "Borussia Dortmund": "Dortmund",
    "RB Leipzig": "RB Leipzig",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "VfB Stuttgart": "Stuttgart",
    "SC Freiburg": "Freiburg",
    "Borussia Mönchengladbach": "M'gladbach",
    "1899 Hoffenheim": "Hoffenheim",
    "FC Augsburg": "Augsburg",
    "SV Werder Bremen": "Werder Bremen",
    "1. FC Union Berlin": "Union Berlin",
    "1. FSV Mainz 05": "Mainz",
    "VfL Wolfsburg": "Wolfsburg",
    "FC St. Pauli 1910": "St. Pauli",
    "Holstein Kiel": "Holstein Kiel",
    "1. FC Heidenheim 1846": "Heidenheim",
    "VfL Bochum 1848": "Bochum",
    # Spain — La Liga
    "Real Madrid CF": "Real Madrid",
    "FC Barcelona": "Barcelona",
    "Club Atlético de Madrid": "Ath Madrid",
    "Athletic Club": "Ath Bilbao",
    "Real Sociedad de Fútbol": "Sociedad",
    "Villarreal CF": "Villarreal",
    "Real Betis Balompié": "Betis",
    "RC Celta de Vigo": "Celta",
    "Sevilla FC": "Sevilla",
    "Valencia CF": "Valencia",
    "Getafe CF": "Getafe",
    "UD Las Palmas": "Las Palmas",
    "Rayo Vallecano de Madrid": "Vallecano",
    "CA Osasuna": "Osasuna",
    "Deportivo Alavés": "Alaves",
    "Girona FC": "Girona",
    "RCD Mallorca": "Mallorca",
    "RCD Espanyol de Barcelona": "Espanyol",
    "CD Leganés": "Leganes",
    # Italy — Serie A
    "FC Internazionale Milano": "Inter",
    "AC Milan": "Milan",
    "Juventus FC": "Juventus",
    "SSC Napoli": "Napoli",
    "AS Roma": "Roma",
    "ACF Fiorentina": "Fiorentina",
    "SS Lazio": "Lazio",
    "Atalanta BC": "Atalanta",
    "Bologna FC 1909": "Bologna",
    "Torino FC": "Torino",
    "US Sassuolo Calcio": "Sassuolo",
    "Empoli FC": "Empoli",
    "Hellas Verona FC": "Verona",
    "Udinese Calcio": "Udinese",
    "Genoa CFC": "Genoa",
    "Frosinone Calcio": "Frosinone",
    "Cagliari Calcio": "Cagliari",
    "AC Monza": "Monza",
    "Venezia FC": "Venezia",
    "Como 1907": "Como",
    # France — Ligue 1
    "Paris Saint-Germain FC": "Paris SG",
    "Olympique de Marseille": "Marseille",
    "Olympique Lyonnais": "Lyon",
    "AS Monaco FC": "Monaco",
    "LOSC Lille": "Lille",
    "OGC Nice": "Nice",
    "RC Lens": "Lens",
    "Stade Rennais FC 1901": "Rennes",
    "RC Strasbourg Alsace": "Strasbourg",
    "Stade Brestois 29": "Brest",
    "Toulouse FC": "Toulouse",
    "Montpellier HSC": "Montpellier",
    "FC Nantes": "Nantes",
    "Angers SCO": "Angers",
    "Le Havre AC": "Le Havre",
    "Stade de Reims": "Reims",
    "FC Lorient": "Lorient",
    "AJ Auxerre": "Auxerre",
    "Saint-Étienne": "St Etienne",
    # Netherlands — Eredivisie
    "Ajax Amsterdam": "Ajax",
    "PSV": "PSV",
    "Feyenoord Rotterdam": "Feyenoord",
    "AZ Alkmaar": "AZ Alkmaar",
    "FC Utrecht": "Utrecht",
    "FC Twente": "Twente",
    "Go Ahead Eagles": "Go Ahead Eagles",
    "NEC Nijmegen": "Nijmegen",
    "Sparta Rotterdam": "Sp Rotterdam",
    "SC Heerenveen": "Heerenveen",
    "Willem II": "Willem II",
    "FC Groningen": "Groningen",
    "NAC Breda": "NAC Breda",
    "RKC Waalwijk": "Waalwijk",
    "PEC Zwolle": "PEC Zwolle",
    "Almere City FC": "Almere City",
    # Portugal — Primeira Liga
    "SL Benfica": "Benfica",
    "FC Porto": "Porto",
    "Sporting CP": "Sporting Lisbon",
    "SC Braga": "Sp Braga",
    "Estoril Praia": "Estoril",
    "Gil Vicente FC": "Gil Vicente",
    "Moreirense FC": "Moreirense",
    "Vitória SC": "Guimaraes",
    "Vitoria SC": "Guimaraes",
    "Vitória de Guimarães SC": "Guimaraes",
    "Rio Ave FC": "Rio Ave",
    "CD Nacional": "Nacional",
    "SC Farense": "Farense",
    "GD Chaves": "Chaves",
    "Casa Pia AC": "Casa Pia",
    "AVS Futebol SAD": "AVS",
    # Turkey — Süper Lig
    "Kasimpasa": "Kasimpasa",
    "Kasımpaşa": "Kasimpasa",
    "Kasimpasa SK": "Kasimpasa",
    "Besiktas": "Besiktas",
    "Beşiktaş JK": "Besiktas",
    "Besiktas JK": "Besiktas",
    "Galatasaray": "Galatasaray",
    "Galatasaray SK": "Galatasaray",
    "Fenerbahce": "Fenerbahce",
    "Fenerbahçe": "Fenerbahce",
    "Fenerbahce SK": "Fenerbahce",
    "Trabzonspor": "Trabzon",
    "Antalyaspor": "Antalyaspor",
    "Gaziantep FK": "Gaziantep",
    "Fatih Karagümrük": "Karagumruk",
    "Fatih Karagumruk": "Karagumruk",
    "İstanbul Başakşehir": "Basaksehir",
    "Istanbul Basaksehir": "Basaksehir",
    "Sivasspor": "Sivasspor",
    "Konyaspor": "Konyaspor",
    "Alanyaspor": "Alanyaspor",
    "Rizespor": "Rizespor",
    "Caykur Rizespor": "Rizespor",
    "Hatayspor": "Hatayspor",
    "Kayserispor": "Kayserispor",
    "Adana Demirspor": "Adana Demirspor",
    "Samsunspor": "Samsunspor",
    "Pendikspor": "Pendikspor",
}



def _fdo_names(team: Optional[dict]) -> List[str]:
    """football-data.org's full and short name, mapped, in that order."""
    names = []
    for key in ("name", "shortName"):
        raw = ((team or {}).get(key) or "").strip()
        n = TEAM_NAME_MAP.get(raw, raw)
        if n and n not in names:
            names.append(n)
    return names


def find_fdo_team(session, team: Optional[dict], league: str = None):
    """The EXISTING row for a football-data.org team object, or None. Never
    creates one: the results path must not invent a club."""
    from src.data.team_resolution import resolve_team
    for n in _fdo_names(team):
        t = resolve_team(session, n, league=league, create=False)
        if t is not None:
            return t
    return None


def resolve_fdo_team(session, team: Optional[dict], league: str = None):
    """The team row for a football-data.org team object. 2026-12-12.

    RESOLVE TO AN EXISTING ROW BEFORE CREATING ONE. The importer used to pass
    the full name alone, so a club football-data.org names officially
    ("Sporting Clube de Portugal") and every other source names shortly
    ("Sporting CP") became a second row the first time it was seen. The
    payload carries a `shortName`; both names, mapped through TEAM_NAME_MAP,
    are tried against existing rows (`create=False`) before a row is created
    under the mapped full name.
    """
    from src.data.team_resolution import resolve_team
    t = find_fdo_team(session, team, league)
    if t is not None:
        return t
    names = _fdo_names(team)
    return resolve_team(session, names[0], league=league) if names else None


class FootballDataOrgScraper:
    """Fetches fixtures and results from football-data.org (free, no daily limit).

    Rate limit: 10 calls/minute (enforced via _min_interval sleep).
    Covers 9 top European competitions on the free tier.

    Primary use-cases:
    1. update_results()  — update scores for recently finished matches (settlement)
    2. sync_fixtures()   — ensure today's/tomorrow's fixtures are in the DB
    """

    _min_interval = 6.1  # 10 calls/min

    def __init__(self, config=None):
        self.api_key = (
            os.environ.get("FOOTBALL_DATA_ORG_KEY", "").strip()
            or (config or {}).get("data_sources", {}).get("footballdataorg_key", "")
        )
        self.enabled = bool(self.api_key)
        # Stage 19: counted so a run summary can report them. A silent recovery
        # is only marginally better than a silent drop.
        self._status_refusals = 0
        self._status_recovered = 0
        self.db = get_db()
        self._last_call_at = 0.0

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _get(self, path: str, params: dict = None) -> Optional[dict]:
        if not self.enabled:
            return None
        now = asyncio.get_event_loop().time()
        wait = self._min_interval - (now - self._last_call_at)
        if wait > 0:
            await asyncio.sleep(wait)
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    f"{BASE_URL}{path}",
                    params=params or {},
                    headers={"X-Auth-Token": self.api_key},
                )
            self._last_call_at = asyncio.get_event_loop().time()
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                logger.warning("football-data.org rate limit hit — sleeping 60s")
                await asyncio.sleep(60)
            else:
                logger.debug(f"football-data.org {path}: HTTP {resp.status_code}")
        except Exception as e:
            logger.debug(f"football-data.org request error: {type(e).__name__}: {e}")
        return None

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    async def fetch_matches(self, target_date: date) -> List[dict]:
        """Fetch all free-tier matches on *target_date* (1 API call)."""
        data = await self._get("/matches", {"date": target_date.isoformat()})
        if not data:
            return []
        return data.get("matches", [])

    # ------------------------------------------------------------------
    # Settlement enrichment
    # ------------------------------------------------------------------

    async def update_results(self, days_back: int = 2,
                             dates: Optional[List[date]] = None) -> int:
        """Fetch finished match scores and update any unscored DB matches.

        Calls the API once per day (days_back+1 calls, or one per entry of
        `dates`, which a backfill names explicitly).
        Returns total number of match records updated.

        A FINISHED match in a covered league that matches no stored fixture is
        COUNTED AND WARNED. Until 2027-01-01 it was dropped in silence, which
        is how Everton v Man City and two Primeira Liga matches stayed
        unscored while this source held their scores.
        """
        if not self.enabled:
            return 0

        total = 0
        unmatched: List[str] = []
        self._team_cache = {}
        for target in (dates if dates is not None else
                       [date.today() - timedelta(days=i)
                        for i in range(days_back + 1)]):
            matches = await self.fetch_matches(target)
            for m in matches:
                if m.get("status") != "FINISHED":
                    continue
                score_obj = m.get("score", {})
                ft = score_obj.get("fullTime", {})
                home_goals = ft.get("home")
                away_goals = ft.get("away")
                if home_goals is None or away_goals is None:
                    continue
                comp_code = m.get("competition", {}).get("code", "")
                league = COMPETITION_MAP.get(comp_code)
                if not league:
                    continue
                home_raw_r = (m.get("homeTeam") or {}).get("name") or ""
                away_raw_r = (m.get("awayTeam") or {}).get("name") or ""
                home_name = TEAM_NAME_MAP.get(home_raw_r, home_raw_r)
                away_name = TEAM_NAME_MAP.get(away_raw_r, away_raw_r)
                if not home_name or not away_name:
                    continue
                duration = score_obj.get("duration", "REGULAR")
                reg_home = reg_away = None
                if duration != "REGULAR":
                    # FDO v4 fullTime is NOT the 90-minute score: it includes
                    # extra time, and for shootout matches even the shootout
                    # goals (observed: Argentina-Switzerland 1-1 aet, 3-1 final →
                    # fullTime 3-1; Switzerland-Colombia 0-0 aet, 4-3 pens →
                    # fullTime 4-3). The 90' score lives in score.regularTime —
                    # store it so 90-minute settlement (C1) works even when
                    # API-Football never supplies the regulation score.
                    rt = score_obj.get("regularTime") or {}
                    reg_home, reg_away = rt.get("home"), rt.get("away")
                    if duration == "PENALTY_SHOOTOUT":
                        pens = score_obj.get("penalties") or {}
                        if pens.get("home") is not None and pens.get("away") is not None:
                            # Final-score convention = incl. extra time, EXCL.
                            # shootout goals (matches API-Football's goals field).
                            home_goals -= pens["home"]
                            away_goals -= pens["away"]
                        if (pens.get("home") is None
                                or home_goals < 0 or away_goals < 0):
                            logger.warning(
                                f"FDO: {home_name} vs {away_name} ({league}) went to "
                                f"penalties but the payload lacks a usable breakdown "
                                f"(fullTime incl. shootout) — skipping score write"
                            )
                            continue
                    if reg_home is not None:
                        logger.info(
                            f"FDO: {home_name} vs {away_name} ({league}) went to "
                            f"{duration} — final {home_goals}-{away_goals}, regulation "
                            f"{reg_home}-{reg_away} stored for 90-min settlement"
                        )
                    else:
                        logger.warning(
                            f"FDO: {home_name} vs {away_name} ({league}) went to "
                            f"{duration} but regularTime is missing — storing final "
                            f"{home_goals}-{away_goals} only (90-min settlement will "
                            f"need the regulation score from API-Football)"
                        )
                updated = self._apply_score(
                    league, m.get("homeTeam"), m.get("awayTeam"), target,
                    home_goals, away_goals,
                    reg_home=reg_home, reg_away=reg_away,
                )
                if updated is None:
                    unmatched.append(f"{home_raw_r} vs {away_raw_r} "
                                     f"({league}, {target})")
                else:
                    total += updated

        if total:
            logger.info(f"football-data.org: updated {total} match scores")
        if unmatched:
            logger.warning(
                f"football-data.org: {len(unmatched)} FINISHED match(es) in "
                f"covered leagues match no stored fixture: "
                + "; ".join(unmatched[:12])
                + (" ..." if len(unmatched) > 12 else ""))
        return total

    def _team_id(self, session, team: Optional[dict], league: str
                 ) -> Optional[int]:
        """`find_fdo_team`'s id, cached for one results pass: a club appears
        once per day queried and each resolution costs database round trips."""
        cache = self.__dict__.setdefault("_team_cache", {})
        key = (league, tuple(_fdo_names(team)))
        if key not in cache:
            t = find_fdo_team(session, team, league)
            cache[key] = t.id if t is not None else None
        return cache[key]

    def _stored_matches(self, session, league: str, home: Optional[dict],
                        away: Optional[dict], match_date: date) -> List[Match]:
        """Stored rows for this fixture: both TEAM IDS, the league, the day."""
        home_id = self._team_id(session, home, league)
        away_id = self._team_id(session, away, league)
        if home_id is None or away_id is None:
            return []
        start = datetime.combine(match_date, datetime.min.time())
        return (session.query(Match)
                .filter(Match.league == league,
                        Match.home_team_id == home_id,
                        Match.away_team_id == away_id,
                        Match.match_date >= start,
                        Match.match_date < start + timedelta(days=1))
                .order_by(Match.id).all())

    def _apply_score(
        self,
        league: str,
        home: Optional[dict],
        away: Optional[dict],
        match_date: date,
        home_goals: int,
        away_goals: int,
        reg_home: int = None,
        reg_away: int = None,
    ) -> Optional[int]:
        """Write a result to the matching DB match. Returns 1 if updated, 0 if
        the stored match already holds its score, None if no stored fixture
        matches. `home`/`away` are football-data.org team objects.

        BY TEAM ID, LEAGUE AND DAY, 2027-01-01. It compared names with a
        string ratio (>= 0.80), which "Man City" v "Manchester City" (0.70)
        fails: 25 club entries of the 192 in the covered competitions did.

        Unscored match → final score (+ regulation score for AET/pens matches,
        so 90-minute settlement never falls back to the ET-inclusive final).
        Already-scored match missing the regulation score → backfill regulation
        only (idempotent; covers scores first written by a source without a
        90-minute breakdown).
        """
        with self.db.get_session() as session:
            stored = self._stored_matches(session, league, home, away,
                                          match_date)
            if not stored:
                return None
            for match in stored:
                if match.home_goals is None:
                    match.home_goals = home_goals
                    match.away_goals = away_goals
                    match.is_fixture = False
                    if reg_home is not None and match.regulation_home_goals is None:
                        match.regulation_home_goals = reg_home
                        match.regulation_away_goals = reg_away
                    session.commit()
                    return 1
            # The final score is stored but the 90-minute one is missing for an
            # AET/pens match: write regulation only, never the stored final.
            for match in stored:
                if reg_home is not None and match.regulation_home_goals is None:
                    match.regulation_home_goals = reg_home
                    match.regulation_away_goals = reg_away
                    session.commit()
                    return 1
            return 0

    # ------------------------------------------------------------------
    # Fixture sync
    # ------------------------------------------------------------------

    async def sync_fixtures(self, days_ahead: int = 1) -> int:
        """Ensure today's (and tomorrow's) fixtures for top leagues are in the DB.

        Creates Team and Match records if they don't already exist.
        Returns count of new fixtures added.
        """
        if not self.enabled:
            return 0

        added = 0
        for i in range(days_ahead + 1):
            target = date.today() + timedelta(days=i)
            matches = await self.fetch_matches(target)
            for m in matches:
                comp_code = m.get("competition", {}).get("code", "")
                league = COMPETITION_MAP.get(comp_code)
                status = m.get("status")
                _utc = m.get("utcDate", "")

                # STAGE 19 item 2a. `status` used to answer "has this match
                # happened yet", and the provider does not reliably supply it:
                # MEASURED 2026-08-26, a LaLiga fixture arrived with
                # status='2026-08-26 19:00:00Z' — a timestamp where an enum
                # belongs — and a call minutes earlier returned 'TIMED'. The
                # field FLAPS. A bare `continue` then removed a real fixture
                # with no log line at all: a silent drop that makes a failure
                # look like an empty result.
                #
                # `utcDate` answers scheduled-versus-played and is VERIFIABLE
                # rather than guessed, so it decides. `status` stays advisory
                # for the distinctions only it can make.
                if status in _STATUS_NOT_PLAYABLE:
                    if league:
                        logger.info(
                            f"football-data.org: skipping {league} fixture "
                            f"{(m.get('homeTeam') or {}).get('name')} vs "
                            f"{(m.get('awayTeam') or {}).get('name')} — "
                            f"status={status!r}")
                    continue

                if status not in _STATUS_UPCOMING:
                    _future = _kickoff_in_future(_utc)
                    if _future is None:
                        self._status_refusals += 1
                        logger.warning(
                            f"football-data.org: REFUSING {comp_code} fixture — "
                            f"status={status!r} is unrecognised AND utcDate="
                            f"{_utc!r} will not parse, so neither field can say "
                            "whether it has been played")
                        continue
                    if not _future:
                        continue          # already played; ordinary, not a defect
                    # Kickoff is in the future: the date says unplayed, so the
                    # fixture is admitted despite the unusable status.
                    self._status_recovered += 1
                    logger.warning(
                        f"football-data.org: ADMITTING {comp_code} fixture on "
                        f"utcDate={_utc!r} despite status={status!r} — the "
                        "status field is unusable and the kickoff is in the "
                        "future. Provider data defect, not ours.")

                if not league:
                    continue
                home_raw = (m.get("homeTeam") or {}).get("name") or ""
                away_raw = (m.get("awayTeam") or {}).get("name") or ""
                home_name = TEAM_NAME_MAP.get(home_raw, home_raw)
                away_name = TEAM_NAME_MAP.get(away_raw, away_raw)
                if not home_name or not away_name:
                    continue
                utc_str = m.get("utcDate", "")
                try:
                    match_dt = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
                    match_dt = match_dt.replace(tzinfo=None)  # store as naive UTC
                except Exception:
                    continue

                if self._ensure_fixture(league, home_name, away_name, match_dt,
                                        m.get("homeTeam"), m.get("awayTeam")):
                    added += 1

        if added:
            logger.info(f"football-data.org: added {added} new fixtures to DB")
        return added

    def _ensure_fixture(
        self,
        league: str,
        home_name: str,
        away_name: str,
        match_dt: datetime,
        home_obj: Optional[dict] = None,
        away_obj: Optional[dict] = None,
    ) -> bool:
        """Create Match + Team records if this fixture isn't in the DB yet.

        Returns True if a new record was created.
        """
        date_start = datetime.combine(match_dt.date(), datetime.min.time())
        date_end = date_start + timedelta(days=1)

        with self.db.get_session() as session:
            # Check if already exists — use fuzzy matching to avoid duplicates
            # when Flashscore and FDO use different name variants for the same team
            candidates = (
                session.query(Match)
                .filter(
                    Match.league == league,
                    Match.match_date >= date_start,
                    Match.match_date < date_end,
                )
                .all()
            )
            from src.scrapers.flashscore_scraper import FlashscoreScraper as _FS
            for cand in candidates:
                ht = session.get(Team, cand.home_team_id)
                if ht and _FS._team_names_similar(home_name, ht.name):
                    return False

            # Get or create home team
            # Stage 23: ONE resolution function. This path used to do
            # exact-name, then a prefix guess, then create — it never
            # called a comparator at all, and it became the dominant
            # producer of duplicate rows (fdo=42c on 2026-09-12).
            # 2026-12-12: the full name AND the shortName are tried against
            # existing rows before one is created (resolve_fdo_team).
            home_team = resolve_fdo_team(session, home_obj or {"name": home_name})

            # Get or create away team (the same rule)
            away_team = resolve_fdo_team(session, away_obj or {"name": away_name})

            match = Match(
                home_team_id=home_team.id,
                away_team_id=away_team.id,
                match_date=match_dt,
                league=league,
                is_fixture=True,
            )
            session.add(match)
            session.commit()
            logger.debug(
                f"FDO fixture: {home_name} vs {away_name} "
                f"{match_dt.strftime('%Y-%m-%d %H:%M')} ({league})"
            )
            return True

    # ------------------------------------------------------------------
    # Historical season backfill
    # ------------------------------------------------------------------

    async def backfill_historical_seasons(self, seasons: List[int] = None) -> int:
        """Bulk-fetch all finished matches for all 9 covered competitions across seasons.

        football-data.org has no daily limit so this runs without touching the
        API-Football quota. Each competition × season = 1 API call (6s rate limit).
        9 competitions × 3 seasons = 27 calls ≈ 3 minutes total.

        Saves any match not already in the DB, creating Team records as needed.
        Returns total number of new match records created.
        """
        if not self.enabled:
            return 0
        if seasons is None:
            seasons = [2023, 2024, 2025]

        # WC only had tournaments in 2018 and 2022 — the regular seasons list
        # (2023-2025) returns 404 for those years.
        _WC_SEASONS = [2018, 2022]
        _WC_CODE = next(
            (c for c, l in COMPETITION_MAP.items() if l == "world/fifa-world-cup"), None
        )

        total_saved = 0
        for code, league in COMPETITION_MAP.items():
            comp_seasons = _WC_SEASONS if code == _WC_CODE else seasons
            for season in comp_seasons:
                data = await self._get(
                    f"/competitions/{code}/matches",
                    {"season": season, "status": "FINISHED"},
                )
                if not data:
                    continue
                matches = data.get("matches", [])
                saved = 0
                for m in matches:
                    ft = m.get("score", {}).get("fullTime", {})
                    home_goals = ft.get("home")
                    away_goals = ft.get("away")
                    if home_goals is None or away_goals is None:
                        continue
                    home_raw = m.get("homeTeam", {}).get("name", "")
                    away_raw = m.get("awayTeam", {}).get("name", "")
                    home_name = TEAM_NAME_MAP.get(home_raw, home_raw)
                    away_name = TEAM_NAME_MAP.get(away_raw, away_raw)
                    utc_str = m.get("utcDate", "")
                    try:
                        match_dt = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
                        match_dt = match_dt.replace(tzinfo=None)
                    except Exception:
                        continue
                    if self._ensure_historical_match(
                        league, home_name, away_name, match_dt, home_goals, away_goals, str(season),
                        m.get("homeTeam"), m.get("awayTeam"),
                    ):
                        saved += 1

                if saved:
                    logger.info(f"FDO backfill {code} {season}: {saved} new matches saved")
                else:
                    logger.debug(f"FDO backfill {code} {season}: {len(matches)} matches already in DB")
                total_saved += saved

        logger.info(f"FDO historical backfill complete: {total_saved} new matches saved")
        return total_saved

    def _ensure_historical_match(
        self,
        league: str,
        home_name: str,
        away_name: str,
        match_dt: datetime,
        home_goals: int,
        away_goals: int,
        season: str,
        home_obj: Optional[dict] = None,
        away_obj: Optional[dict] = None,
    ) -> bool:
        """Create a completed match record if it doesn't already exist.

        Also creates Team records for any team not yet in the DB.
        Returns True if a new record was created.
        """
        date_start = datetime.combine(match_dt.date(), datetime.min.time())
        date_end = date_start + timedelta(days=1)

        with self.db.get_session() as session:
            # Check if already exists by home team name + date
            existing = (
                session.query(Match)
                .join(Team, Match.home_team_id == Team.id)
                .filter(
                    Match.league == league,
                    Match.match_date >= date_start,
                    Match.match_date < date_end,
                    Team.name == home_name,
                )
                .order_by(Match.id)
                .first()
            )
            if existing:
                # Update score if this was a fixture stub without goals
                if existing.home_goals is None:
                    existing.home_goals = home_goals
                    existing.away_goals = away_goals
                    existing.is_fixture = False
                    session.commit()
                return False

            # 2026-12-12: THE PREFIX GUESS IS GONE. `_find_team_by_prefix`
            # matched the first 12 characters and took the lowest id, so
            # "Sporting Clube de Portugal" and "Sporting Clube de Braga" (both
            # "Sporting Clu...") resolved to whichever row sorted first: one
            # plausible origin of the Braga / Sporting CP rows that hold each
            # other's fixtures. Both sides go through resolve_fdo_team.
            home_team = resolve_fdo_team(session, home_obj or {"name": home_name})
            away_team = resolve_fdo_team(session, away_obj or {"name": away_name})

            match = Match(
                home_team_id=home_team.id,
                away_team_id=away_team.id,
                match_date=match_dt,
                league=league,
                season=season,
                is_fixture=False,
                home_goals=home_goals,
                away_goals=away_goals,
            )
            session.add(match)
            session.commit()
            return True
