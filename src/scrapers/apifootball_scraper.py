"""API-Football scraper for xG, advanced stats, fixture data, and odds.

Uses the direct API-Football endpoint (v3.football.api-sports.io).
Free tier: 100 requests/day, seasons 2022-2024.
Includes real bookmaker odds via the /odds endpoint.
"""

import asyncio
import os
import re
import time as _time
import unicodedata
from pathlib import Path
from datetime import datetime, date, timedelta, timezone
from typing import Dict, List, Optional

# Youth/age-group national sides (U17/U20/U21/U23, etc.) leak into the WC and
# friendlies feeds — they are irrelevant for senior WC models and pollute the
# slate ("Iran U23 vs New Zealand"). Filtered out wherever fixtures are created.
_YOUTH_TEAM_RE = re.compile(r"\bU-?\d{2}\b", re.IGNORECASE)

from sqlalchemy import func

from src.scrapers.base_scraper import BaseScraper
from src.data.models import Match, Team, Odds
from src.data.sql_helpers import id_in
from src.data.market_spec import (
    validate_write as _validate_write, extract_legs as _extract_legs)
from src.data.price_history import record_price as _record_price
from src.data.api_budget import ApiBudgetStore
from src.data.database import get_db
from src.utils.logger import get_logger

logger = get_logger()

API_FOOTBALL_BASE = "https://v3.football.api-sports.io"

#: ── THE SOURCE IS UNAVAILABLE FOR THE RUN. Stage 37, 2026-11-29. ──────────
#:
#: The account was suspended on 2026-11-29 and the operator will neither pay
#: nor open another account, so the pipeline runs WITHOUT it. A run is
#: several Python processes (`--update`, `--settle`, `--picks`,
#: `--update-results`); the in-process stop alone would let each later one
#: spend a request to rediscover the suspension. This marker carries the
#: finding across them, keyed to the RUN so tomorrow's run asks again -- one
#: request a day is how a reinstatement would be noticed.
_UNAVAILABLE_MARKER = Path("data/apifootball_unavailable.json")


def _run_key() -> str:
    """This run: GitHub's run id in CI, the UTC date elsewhere."""
    rid = os.environ.get("GITHUB_RUN_ID")
    if rid:
        return f"gh-{rid}"
    return "local-" + _dt_utc_today()


def _dt_utc_today() -> str:
    import datetime as _d
    return _d.datetime.now(_d.timezone.utc).date().isoformat()


def mark_unavailable(reason: str) -> None:
    """Record that API-Football is unavailable for THIS run. Never raises:
    a marker that cannot be written costs one request per later step."""
    import json as _json
    try:
        _UNAVAILABLE_MARKER.parent.mkdir(parents=True, exist_ok=True)
        _UNAVAILABLE_MARKER.write_text(_json.dumps(
            {"run": _run_key(), "reason": reason}), encoding="utf-8")
    except OSError as e:
        logger.warning(f"API-Football unavailability marker not written: {e}")


def unavailable_category(errors=None) -> str:
    """One word for WHY API-Football refused. Pure. 2027-01-01.

    `errors` is the provider's `errors` object; None means the answer was not
    a usable answer at all. The daily audit reads this word from the log, so
    an outage is raised the same day with its cause (the one that began
    2026-12-28 ran five cards with every run and every audit green)."""
    if not errors:
        return "no_usable_answer"
    text = str(errors).lower()
    if "suspend" in text:
        return "account_suspended"
    if "token" in errors or "application key" in text:
        return "invalid_key"
    if "requests" in errors:
        return "daily_quota"
    return "access_refused" if "access" in errors else "other"


def unavailable_this_run() -> Optional[dict]:
    """The marker, if an earlier step of THIS run wrote it; else None."""
    import json as _json
    try:
        m = _json.loads(_UNAVAILABLE_MARKER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) and m.get("run") == _run_key() else None

# Map API-Football team names to our historical database names.
# API-Football often uses full official names while football-data.co.uk uses short names.
TEAM_NAME_ALIASES: Dict[str, str] = {
    # ── Stage 20 Part A. The ONLY alias that was genuinely missing.
    # VERIFIED against the provider (GET /teams?id=3502), not recalled:
    # "FC Iberia 1999" is Georgia, Tbilisi, founded 1999; the stored row
    # "Saburtalo" is a Tbilisi club founded 1999 and the provider kept the same
    # team id across the rename. Same club, zero shared tokens — the residual
    # class no lexical test can reach, which is why this table exists.
    "FC Iberia 1999": "Saburtalo",
    "Iberia 1999": "Saburtalo",
    # NOT added, deliberately: "Maccabi Tel Aviv" -> "Telstar". Provider id 604
    # is Maccabi Tel Aviv, Israel, founded 1906; the stored row is a Dutch
    # Eredivisie club. Two different clubs, and that refusal was CORRECT.
    # An alias that admits an impostor is worse than the false positive it fixes.

    # England
    "Bayer Leverkusen": "Leverkusen",
    "Borussia Dortmund": "Dortmund",
    "Borussia Monchengladbach": "M'gladbach",
    "VfB Stuttgart": "Stuttgart",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "FC Augsburg": "Augsburg",
    "1899 Hoffenheim": "Hoffenheim",
    "SC Freiburg": "Freiburg",
    "1. FC Heidenheim 1846": "Heidenheim",
    "1. FC Union Berlin": "Union Berlin",
    # Spain
    "Atletico Madrid": "Ath Madrid",
    "Athletic Club": "Ath Bilbao",
    "Deportivo Alaves": "Alaves",
    "Celta Vigo": "Celta",
    "Celta de Vigo": "Celta",
    "Rayo Vallecano": "Vallecano",
    # Italy
    "AC Milan": "Milan",
    "Inter": "Inter",
    "Hellas Verona": "Verona",
    # France
    "Paris Saint-Germain": "Paris SG",
    "Paris Saint Germain": "Paris SG",
    "PSG": "Paris SG",
    "Olympique Marseille": "Marseille",
    "Olympique Lyonnais": "Lyon",
    "AS Monaco": "Monaco",
    "LOSC Lille": "Lille",
    "OGC Nice": "Nice",
    "RC Lens": "Lens",
    "Stade Rennais": "Rennes",
    "RC Strasbourg Alsace": "Strasbourg",
    # Belgium
    "Club Brugge KV": "Club Brugge",
    "RSC Anderlecht": "Anderlecht",
    "Standard Liege": "Standard",
    "KAA Gent": "Gent",
    # Netherlands
    "Feyenoord": "Feyenoord",
    "PSV Eindhoven": "PSV",
    # Portugal
    "Sporting CP": "Sporting Lisbon",
    "FC Porto": "Porto",
    "SL Benfica": "Benfica",
    "SC Braga": "Sp Braga",
    "Vitoria Guimaraes": "Guimaraes",
    "Vitória SC": "Guimaraes",
    "Vitoria SC": "Guimaraes",
    "FC Alverca": "FC Alverca",
    # Netherlands (dedup variants)
    "Fortuna Sittard": "For Sittard",
    "Sittard": "For Sittard",
    "Telstar": "Telstar 1963",
    # Poland
    "Bruk-Bet Termalica Nieciecza": "Termalica B-B.",
    "Nieciecza": "Termalica B-B.",
    # Germany (dedup)
    "Borussia Mönchengladbach": "M'gladbach",
    "Borussia Monchengladbach": "M'gladbach",
    "FC Bayern München": "Bayern Munich",
    "Bayern München": "Bayern Munich",
    # England (dedup)
    "Sheffield Wednesday": "Sheff Wed",
    "Oxford United": "Oxford",
    # France (dedup)
    "AS Saint-Étienne": "St Etienne",
    "Saint-Etienne": "St Etienne",
    "Saint Etienne": "St Etienne",
    # Greece
    "Olympiakos Piraeus": "Olympiakos",
    "Panathinaikos": "Panathinaikos",
    "Larisa": "AEL Larissa",
    "AEL Larissa FC": "AEL Larissa",
    "Larissa": "AEL Larissa",
    # Turkey
    "Galatasaray": "Galatasaray",
    "Fenerbahce": "Fenerbahce",
    "Besiktas": "Besiktas",
    "Kasimpasa": "Kasimpasa",
    "Kasımpaşa": "Kasimpasa",
    "Kasimpasa SK": "Kasimpasa",
    "Istanbul Basaksehir": "Basaksehir",
    "İstanbul Başakşehir": "Basaksehir",
    "Basaksehir FK": "Basaksehir",
    "Sivasspor": "Sivasspor",
    "Konyaspor": "Konyaspor",
    "Antalyaspor": "Antalyaspor",
    "Gaziantep FK": "Gaziantep",
    "Rizespor": "Rizespor",
    "Caykur Rizespor": "Rizespor",
    "Hatayspor": "Hatayspor",
    "Kayserispor": "Kayserispor",
    "Adana Demirspor": "Adana Demirspor",
    "Samsunspor": "Samsunspor",
    "Pendikspor": "Pendikspor",
    # England (short names in football-data.co.uk)
    "Nottingham Forest": "Nott'm Forest",
    "Sheffield United": "Sheffield United",
    "Wolverhampton Wanderers": "Wolves",
    "West Ham United": "West Ham",
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Tottenham Hotspur": "Tottenham",
    "Leicester City": "Leicester",
    "Brighton & Hove Albion": "Brighton",
    # Scotland
    "Glasgow Rangers": "Rangers",
    "Celtic": "Celtic",
    # England — Championship abbreviations
    "Sheffield Wednesday": "Sheff Wed",
    "Sheffield United": "Sheffield Utd",
    "Queens Park Rangers": "QPR",
    "West Bromwich Albion": "West Brom",
    "Middlesbrough": "Middlesbrough",
    "Swansea City": "Swansea",
    "Coventry City": "Coventry",
    "Norwich City": "Norwich",
    # Eastern Europe
    "FK Crvena Zvezda": "Crvena Zvezda",
    "Dinamo Zagreb": "Dinamo Zagreb",
    "Ferencvarosi TC": "Ferencvaros",
    # Switzerland
    "FC Winterthur": "Winterthur",
    "FC ST. Gallen": "St. Gallen",
    "FC Luzern": "Luzern",
    "FC Basel 1893": "Basel",
    "FC Zurich": "Zurich",
    "BSC Young Boys": "Young Boys",
    "Servette FC": "Servette",
    "FC Lugano": "Lugano",
    # Other
    "FC Salzburg": "Salzburg",
    "Sturm Graz": "Sturm Graz",
    "Stade Brestois 29": "Brest",
    # England — League One (football-data.co.uk uses bare city/nickname)
    "Mansfield Town": "Mansfield",
    "Burton Albion": "Burton",
    "Exeter City": "Exeter",
    "Stockport County": "Stockport",
    "Wycombe Wanderers": "Wycombe",
    "Shrewsbury Town": "Shrewsbury",
    "Peterborough United": "Peterborough",
    "Lincoln City": "Lincoln",
    "Cambridge United": "Cambridge",
    "Charlton Athletic": "Charlton",
    "Wigan Athletic": "Wigan",
    "Blackpool": "Blackpool",
    "Bolton Wanderers": "Bolton",
    "Bristol Rovers": "Bristol Rov",
    "Rotherham United": "Rotherham",
    "Huddersfield Town": "Huddersfield",
    "Port Vale": "Port Vale",
    "Stevenage": "Stevenage",
    "Reading": "Reading",
    "Birmingham City": "Birmingham",
    "Barnsley": "Barnsley",
    "Wrexham": "Wrexham",
    # England — League Two (football-data.co.uk short names)
    "Swindon Town": "Swindon",
    "Accrington Stanley": "Accrington",
    "Harrogate Town": "Harrogate",
    "Salford City": "Salford",
    "Newport County": "Newport",
    "Tranmere Rovers": "Tranmere",
    "Grimsby Town": "Grimsby",
    "Colchester United": "Colchester",
    "Notts County": "Notts Co",
    "Bradford City": "Bradford",
    "Barrow": "Barrow",
    "Gillingham": "Gillingham",
    "MK Dons": "MK Dons",
    "Crawley Town": "Crawley",
    "AFC Wimbledon": "Wimbledon",
    "Fleetwood Town": "Fleetwood",
    "Crewe Alexandra": "Crewe",
    "Doncaster Rovers": "Doncaster",
    "Forest Green Rovers": "Forest Green",
    "Sutton United": "Sutton",
    # Netherlands
    "NEC Nijmegen": "Nijmegen",
    # Romania
    "CFR 1907 Cluj": "CFR Cluj",
    # Norway
    "HamKam": "Ham-Kam",
    # Turkey (with special characters + variants)
    "Fenerbahçe": "Fenerbahce",
    "Galatasaray SK": "Galatasaray",
    "Beşiktaş JK": "Besiktas",
    "Trabzonspor": "Trabzon",
    "Alanyaspor": "Alanyaspor",
    "Fatih Karagumruk": "Karagumruk",
    "Fatih Karagümrük": "Karagumruk",
    # England — additional variants
    "Accrington ST": "Accrington",
    "Charlton Athletic FC": "Charlton",
    "Cambridge Utd": "Cambridge",
    "Milton Keynes Dons": "MK Dons",
    "Nottingham Forest": "Nott'm Forest",
    # Netherlands
    "G.A. Eagles": "Go Ahead Eagles",
    # Austria
    "WSG Wattens": "Tirol",
    "WSG Tirol": "Tirol",
    # Belgium
    "Royale Union SG": "St. Gilloise",
    "Union St.-Gilloise": "St. Gilloise",
    "Union SG": "St. Gilloise",
    # Portugal
    "AFS": "AVS",
    # Germany
    "VfL Bochum": "Bochum",
}

# Map our internal league keys to API-Football league IDs
LEAGUE_ID_MAP = {
    "england/premier-league": 39,
    "england/championship": 40,
    "england/league-one": 41,
    "england/league-two": 42,
    "spain/laliga": 140,
    "spain/laliga2": 141,
    "germany/bundesliga": 78,
    "germany/2-bundesliga": 79,
    "italy/serie-a": 135,
    "italy/serie-b": 136,
    "france/ligue-1": 61,
    "france/ligue-2": 62,
    "netherlands/eredivisie": 88,
    # "netherlands/eerste-divisie": 131,  # ID 131 = Argentina B Metropolitana, not NL Eerste Divisie
    "portugal/primeira-liga": 94,
    "belgium/jupiler-pro-league": 144,
    "turkey/super-lig": 203,
    "scotland/premiership": 179,
    "austria/bundesliga": 218,
    "switzerland/super-league": 207,
    "greece/super-league": 197,
    "denmark/superliga": 119,
    "norway/eliteserien": 103,
    "sweden/allsvenskan": 113,
    "finland/veikkausliiga": 244,
    "poland/ekstraklasa": 106,
    "romania/liga-1": 283,
    "bulgaria/efbet-league": 172,  # First Professional League (Parva Liga)
    "europe/champions-league": 2,
    "europe/europa-league": 3,
    "europe/europa-conference-league": 848,
    # International — national team competitions
    "world/fifa-world-cup": 1,
    # National-team competitions used for historical backfill (training data
    # for WC predictions). Not in flashscore_leagues, so the daily fixture
    # fetch ignores them (_tracked_league_ids filter); only --backfill-wc
    # pulls them via backfill_competition_season().
    "world/friendlies": 10,
    "world/wc-qualification-africa": 29,
    "world/wc-qualification-asia": 30,
    "world/wc-qualification-concacaf": 31,
    "world/wc-qualification-europe": 32,
    "world/wc-qualification-oceania": 33,
    "world/wc-qualification-south-america": 34,
    # Continental tournaments — within the free plan's 2022-2024 season window.
    # Critical for the WC hosts (Mexico/USA/Canada play no qualifiers).
    "world/euro-championship": 4,
    "world/uefa-nations-league": 5,
    "world/africa-cup-of-nations": 6,
    "world/asian-cup": 7,
    "world/copa-america": 9,
    "world/gold-cup": 22,
    "world/concacaf-nations-league": 536,
}

# Reverse map: API-Football league ID -> our internal league key
ID_TO_LEAGUE = {v: k for k, v in LEAGUE_ID_MAP.items()}

# Leagues to fetch odds for first (highest priority)
PRIORITY_LEAGUES = [
    # International tournaments (highest priority when active)
    "world/fifa-world-cup",
    # Top 5 + European competitions
    "england/premier-league", "spain/laliga", "germany/bundesliga",
    "italy/serie-a", "france/ligue-1", "europe/champions-league",
    "europe/europa-league", "europe/europa-conference-league",
    # Strong European leagues
    "netherlands/eredivisie", "portugal/primeira-liga",
    "belgium/jupiler-pro-league", "turkey/super-lig", "scotland/premiership",
    # Lower divisions & smaller leagues
    "england/championship", "england/league-one", "england/league-two",
    "spain/laliga2", "germany/2-bundesliga", "italy/serie-b", "france/ligue-2",
    "austria/bundesliga", "switzerland/super-league", "greece/super-league",
    "denmark/superliga", "norway/eliteserien", "sweden/allsvenskan",
    "poland/ekstraklasa", "romania/liga-1",
]

# API-Football bet type IDs -> our market_type and selection mapping
BET_TYPE_MAP = {
    "Match Winner": {
        "market_type": "1X2",
        "selections": {"Home": "Home", "Draw": "Draw", "Away": "Away"},
    },
    # "Home/Away" is API-Football's TWO-WAY market: the draw is excluded and the
    # stake refunded on it — i.e. Draw No Bet, not 1X2. It was mapped to "1X2"
    # with the same Home/Away labels, so for any bookmaker offering both bets the
    # two-way prices overwrote the real 1X2 ones under the same
    # (bookmaker, market_type, selection) key.
    #
    # Evidence (2026-08-07, match 49032): Bet365 stored Home 1.25 / Draw 3.40 /
    # Away 3.75 for an overround of 1.361, while Pinnacle had 1.71 / 3.66 / 4.55
    # at 1.078. Pinnacle de-vigged gives P(H)=0.542, P(A)=0.204, so the two-way
    # home price is 0.542/0.746 = 0.727 -> fair 1.376, which with margin is the
    # 1.25 that was stored. Only Home and Away were overwritten (the two-way bet
    # has no Draw value), which is exactly the observed signature.
    #
    # Blast radius: ALL 2,486 Bet365 1X2 rows in the database carry a median
    # overround of 1.3524. Bet365 was also the first-priority book in
    # _get_bookmaker_features, so these prices were the primary source of
    # home/draw/away_implied_prob — the features that feed both ML training and
    # the 60% bookmaker blend.
    "Home/Away": {
        "market_type": "draw_no_bet",
        "selections": {"Home": "DNB Home", "Away": "DNB Away"},
    },
    "Goals Over/Under": {
        "market_type": "over_under",
        "selections": {
            "Over 1.5": "Over 1.5", "Under 1.5": "Under 1.5",
            "Over 2.5": "Over 2.5", "Under 2.5": "Under 2.5",
            "Over 3.5": "Over 3.5", "Under 3.5": "Under 3.5",
            "Over 4.5": "Over 4.5", "Under 4.5": "Under 4.5",
        },
    },
    "Both Teams Score": {
        "market_type": "btts",
        "selections": {"Yes": "Yes", "No": "No"},
    },
    # Double Chance — API-Football value labels are "Home/Draw", "Home/Away",
    # "Draw/Away". Derived probs come from the 1X2 ensemble.
    "Double Chance": {
        "market_type": "double_chance",
        "selections": {
            "Home/Draw": "Double Chance 1X",
            "Home/Away": "Double Chance 12",
            "Draw/Away": "Double Chance X2",
        },
    },
    # Draw No Bet — stake refunded on a draw (settled as void).
    "Draw No Bet": {
        "market_type": "draw_no_bet",
        "selections": {"Home": "DNB Home", "Away": "DNB Away"},
    },
    # Team goal line markets — confirmed API-Football bet names (verified from live API)
    "Total - Home": {
        "market_type": "team_goals",
        "selections": {
            "Over 0.5": "Home Over 0.5", "Under 0.5": "Home Under 0.5",
            "Over 1.5": "Home Over 1.5", "Under 1.5": "Home Under 1.5",
            "Over 2.5": "Home Over 2.5", "Under 2.5": "Home Under 2.5",
        },
    },
    "Total - Away": {
        "market_type": "team_goals",
        "selections": {
            "Over 0.5": "Away Over 0.5", "Under 0.5": "Away Under 0.5",
            "Over 1.5": "Away Over 1.5", "Under 1.5": "Away Under 1.5",
            "Over 2.5": "Away Over 2.5", "Under 2.5": "Away Under 2.5",
            "Over 3.5": "Away Over 3.5", "Under 3.5": "Away Under 3.5",
        },
    },
}




# Values that appear in the `country` position but identify no country. A club
# first seen in a continental tie is stored as "Europe"; these carry no
# information and must never trigger a refusal.
_NOT_A_COUNTRY = {None, "", "world", "europe", "other", "international"}


#: Case-insensitive index of TEAM_NAME_ALIASES, built once. Kept beside the
#: table it indexes so a new entry cannot be added to one and missed by the
#: other — the failure this project has now catalogued seven times.
_ALIAS_LOWER = {k.strip().lower(): v for k, v in TEAM_NAME_ALIASES.items()}


def is_a_real_country(value) -> bool:
    return bool(value) and str(value).strip().lower() not in _NOT_A_COUNTRY


def _name_anchors(name: str) -> set:
    """Lexical anchors of a club name: normalised tokens and their 4+ char stems.

    Accents folded, punctuation dropped, and the corporate noise that varies
    freely between sources removed ("FC Thun" / "Thun", "Hammarby FF" /
    "Hammarby"). Tokens shorter than 3 characters are ignored — they carry no
    identity ("SK", "AC", "1907").
    """
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    folded = re.sub(r"[^A-Za-z0-9 ]", " ", folded).lower()
    tokens = {t for t in folded.split() if len(t) >= 3 and t not in _NAME_NOISE}
    return tokens | {t[:4] for t in tokens}


_NAME_NOISE = {
    "fca", "fcb", "afc", "cfr", "sco", "usa", "the", "club", "team",
    "fussball", "futbol", "football", "calcio", "sport", "sportif",
}


def names_share_an_anchor(a: str, b: str) -> bool:
    """True when two names plausibly denote the same club.

    Stage 13 Part B. This is the gate on API-Football's own team id, and it is
    deliberately the WEAKEST possible test: it refuses only when two names share
    no lexical anchor at all.

    Measured against the 65 fixtures whose creation lines survive in CI logs, 20
    of which disagreed with the stored row. Nineteen were benign aliases and all
    nineteen share an anchor:

        Union St. Gilloise / St. Gilloise      Fenerbahce / Fenerbahce
        NEC Nijmegen / Nijmegen                Heart Of Midlothian / Hearts
        Universitatea Craiova / Univ. Craiova  Ferencvarosi TC / Ferencvaros
        Red Bull Salzburg / Salzburg           CFR 1907 Cluj / CFR Cluj

    One shared nothing, and it is the defect this stage exists for:

        Maccabi Tel Aviv  ->  stored row named "Telstar"   (afid 1607568)

    **Known limitation, stated rather than discovered later.** Two genuinely
    different clubs that share a token pass this gate. Rapid Vienna and Rapid
    Bucuresti both anchor on "rapid", so the SK Rapid contamination (10 Romanian
    matches on an Austrian club's row) would NOT be caught here. This gate closes
    the total-disagreement case only. The token-sharing case needs the country
    field, which the fixture payload carries but this call site does not yet
    receive.
    """
    # Stage 20 Part A. Canonicalise through the CURATED alias table before
    # computing anchors. This adds KNOWLEDGE, not tolerance: the rule below is
    # untouched — still "refuse only when two names share no lexical anchor at
    # all" — with no ratio, no threshold and no widened band. What changes is
    # that a name the project has explicitly recorded as an alias of another is
    # compared under its recorded form.
    #
    # The residual class this closes is a legitimate pair with ZERO shared
    # tokens, which no lexical test can reach by construction. "Athletic Club"
    # / "Ath Bilbao" and "FC Iberia 1999" / "Saburtalo" were both live false
    # positives on 2026-08-27; "Maccabi Tel Aviv" / "Telstar" has no alias and
    # therefore still fails, which is the point.
    # STAGE 21 Part A. UNION, never replace.
    #
    # Stage 20 REPLACED each name with its canonical form before computing
    # anchors, and that created a false positive it did not have before:
    #
    #   TEAM_NAME_ALIASES["Standard Liege"] = "Standard"   (pre-existing)
    #   "Standard Liege" -> "Standard"  anchors {stan, standard}
    #   "St. Liege"      -> (no alias)  anchors {lieg, liege}
    #   intersection EMPTY -> refused, though the raw names share "liege"
    #
    # THE RULE: a one-directional map — many provider forms to ONE canonical
    # form — applied to BOTH SIDES of a SYMMETRIC comparison can delete the very
    # token the comparison depends on. Canonicalisation is not symmetric-safe.
    #
    # Unioning the raw and aliased anchors can only ever ADD anchors, so it
    # cannot refuse anything the pre-Stage-20 gate accepted, while still
    # resolving the zero-shared-token pairs the alias table exists for.
    def _anchors(n: str) -> set:
        raw = str(n)
        alias = _ALIAS_LOWER.get(raw.strip().lower())
        out = _name_anchors(raw)
        if alias:
            out = out | _name_anchors(alias)
        return out

    return bool(_anchors(a) & _anchors(b))


#: MINIMUM GAP BETWEEN REQUESTS, in seconds. The free tier allows 10 req/min,
#: so 6.0 s is the limit exactly; the margin comes from the request's own
#: duration, because start-to-start spacing is always HTTP + this, never this
#: alone.
#:
#: IT USED TO BE AN UNCONDITIONAL `await asyncio.sleep(6)` AFTER EVERY
#: RESPONSE. That paces correctly and also charges the caller for work it does
#: AFTER the response: the injury loop spends ~7 s per fixture writing to the
#: DB, so its real spacing was 6 + 7 s and the 6 was dead time. `measured`
#: 2026-10-20 from run 39358701217: 83 requests x 6 s = 8.3 min of sleep in one
#: run, of which the 30 injury calls (3.0 min) sat on top of work that already
#: exceeded the gap. The odds and xG loops collect their results and write
#: once at the end, so they have no work to overlap and recover nothing --
#: their 6 s is the provider's floor, not ours.
#:
#: THE GUARANTEE IS UNCHANGED: no request starts less than this long after the
#: previous one's RESPONSE. The old code delivered that PLUS the caller's work;
#: this delivers exactly that. It can never issue requests closer together
#: than the old code's tightest case, which is the xG loop -- that loop
#: already ran at exactly this spacing, with no rateLimit retry observed.
_AF_MIN_REQUEST_GAP_S = 6.0


class APIFootballScraper(BaseScraper):
    """Fetches xG, match statistics, fixtures, and odds from API-Football."""

    # Request budget allocation (out of 100/day free tier).
    # Static total: 4+2+50+20+9 = 85.  Remaining 15 shared dynamically
    # between injuries (1 per fixture) and targeted backfill.
    # BUDGET_XG is a ceiling only — actual usage is capped by remaining daily quota.
    BUDGET_RESULTS = 4    # settlement for leagues not in football-data.org
    BUDGET_FIXTURES = 2   # fixture ids needed for odds lookup
    BUDGET_XG = 50        # xG backfill — doubled to accelerate coverage; budget-capped at runtime
    BUDGET_ODDS = 20      # odds from top 3 bookmakers (fast DB writes)
    BUDGET_RESERVE = 9    # safety margin
    # Note: no static BUDGET_INJURIES — computed dynamically as
    # min(fixture_count, remaining_after_static_steps) in injury_scraper.
    ODDS_CONCURRENCY = 3  # max concurrent fixture-odds HTTP requests (3×~10s ≈ 170s for 49 fixtures)

    def __init__(self, config=None):
        super().__init__(config)
        self.api_key = (
            os.environ.get("API_FOOTBALL_KEY")
            or self.config.get("data_sources.apifootball_key", "")
        )
        self.enabled = bool(self.api_key)
        self.db = get_db()
        self._requests_today = 0
        self._daily_limit = 100  # Free tier
        # Cross-process quota. `_requests_today` remains as a per-process tally
        # for logging and as the fallback when the api_budget table is absent,
        # but the authoritative ceiling now lives in the database — seven CLI
        # processes each starting from 0 made the "100/day" cap really ~700.
        self._budget = ApiBudgetStore(self.db, "api-football", self._daily_limit)

        # Only process leagues that are configured in flashscore_leagues.
        # Prevents creating fixtures/odds for non-configured leagues that
        # waste API budget and analysis time.
        _configured = set(self.config.get("scraping.flashscore_leagues", []))
        if _configured:
            self._tracked_league_ids = {
                lid for lid, lkey in ID_TO_LEAGUE.items()
                if lkey in _configured
            }
        else:
            self._tracked_league_ids = set(ID_TO_LEAGUE.keys())
        self._quota_exhausted = False  # Set True on first quota error; skips all further calls
        self._plan_restricted = False  # Set True on first plan error; skips season-restricted endpoints
        self._logged_unknown_bets: set = set()  # Suppress repeated unknown bet type logs
        # Match IDs the agent knows CANNOT be analyzed today (non-national
        # fixtures where a team has zero history — analyze_fixture skips them).
        # Odds/injury fetching skips these so the quota isn't burned on fixtures
        # that produce no pick: on 2026-07-09, 23/26 qualifying fixtures were
        # unanalyzable, odds+injuries ate ~95 requests, and the coverage
        # backfill — the thing that would FIX those teams — got a budget of 2.
        self.skip_analysis_match_ids: set = set()
        self._today_fixture_count = 0  # Updated after _fetch_fixtures_by_date(today)
        self._rate_limit_retries = 0  # Count 429-triggered retries for telemetry
        self._account_suspended = False  # Set True when API returns account-suspended error
        self._xg_all_failed = False  # Set True when xG backfill attempts all return None
        # Monotonic deadline: no request may START before this. Set after
        # EVERY issued request, the error paths included -- those used to
        # `return None` without pacing at all, so an errored call was
        # followed immediately by the next one.
        self._next_request_at = 0.0

    def _shared_budget(self):
        """The cross-process budget store, or None when unavailable.

        `getattr` rather than plain attribute access: this class is also built
        via ``__new__`` (tests, and any future partial construction), and budget
        accounting must degrade to the per-process tally rather than raise.
        """
        store = getattr(self, "_budget", None)
        if store is None:
            return None
        try:
            return store if store.available() else None
        except Exception:
            return None

    def remaining_budget(self) -> int:
        """Remaining API requests available today, excluding the safety reserve.

        Reads the shared counter when migration 002 is applied, so a second
        process sees what the first already spent. Falls back to this process's
        own tally otherwise.
        """
        store = self._shared_budget()
        if store is not None:
            return store.remaining(reserve=self.BUDGET_RESERVE)
        return max(0, self._daily_limit - self._requests_today - self.BUDGET_RESERVE)

    def _budget_used(self) -> int:
        """Requests spent today, across all processes when the table exists."""
        store = self._shared_budget()
        return store.used() if store is not None else self._requests_today

    def _source_unavailable(self, reason: str, errors=None) -> None:
        """The source is UNAVAILABLE FOR THE RUN. Stage 37, 2026-11-29.

        Sets the in-process stop (every later `_api_get` returns None without
        a request), writes the per-run marker so the run's LATER Python steps
        stop too, and prints one operator annotation. Called on a suspension
        (`errors.access`) and on an HTTP 200 whose body is empty, malformed
        or undecodable -- a suspended key can answer that way, and before
        this each such call was followed by another request.
        """
        first = not self._account_suspended
        self._account_suspended = True
        self._quota_exhausted = True
        if not first:
            return
        category = unavailable_category(errors)
        self._unavailable_category = category
        # `scripts/ci_audit.py` alarms on this line; the [category] is its
        # contract (PATTERNS["af_unavailable"]).
        logger.error(f"API-Football UNAVAILABLE for this run: [{category}] "
                     f"{reason}")
        mark_unavailable(reason)
        path = os.environ.get("GITHUB_STEP_SUMMARY")
        if path:
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(f"\n**API-Football UNAVAILABLE: {category}** -- "
                             f"no further request is sent in this run. Prices "
                             f"come from The Odds API and OddsPapi only, and "
                             f"no match statistics arrive.\n")
            except OSError:
                pass
        print(f"::error title=API-Football unavailable::{reason}. The source "
              f"is SKIPPED for the rest of this run: no further request is "
              f"sent. Prices come from The Odds API only, and a fixture with "
              f"no Odds API anchor gets no pick.", flush=True)

    async def _api_get(self, endpoint: str, params: dict = None) -> Optional[dict]:
        """Make an authenticated GET request to API-Football.

        Uses BaseScraper.fetch_json for retry + circuit breaker support.
        """
        if self._quota_exhausted:
            return None
        # Stage 37: an earlier step of THIS run found the source unavailable.
        # Checked once per instance, before any request is built.
        if not getattr(self, "_marker_checked", False):
            self._marker_checked = True
            _m = unavailable_this_run()
            if _m:
                self._account_suspended = True
                self._quota_exhausted = True
                logger.warning(
                    f"API-Football SKIPPED: found unavailable earlier in this "
                    f"run ({_m.get('reason')}); no request is sent")
                return None
        if self._requests_today >= self._daily_limit:
            logger.warning("API-Football daily request limit reached, skipping")
            self._quota_exhausted = True
            return None

        # Claim the request from the shared budget BEFORE spending it. Claiming
        # first means a crash leaks the claim for the rest of the day — the safe
        # direction: under-spending a quota costs freshness, over-spending costs
        # money and can get the key suspended.
        _shared = self._shared_budget()
        if _shared is not None and not _shared.claim(1):
            logger.warning(
                "API-Football daily request limit reached (shared budget) — skipping"
            )
            self._quota_exhausted = True
            return None

        url = f"{API_FOOTBALL_BASE}{endpoint}"
        headers = {"x-apisports-key": self.api_key}

        # Retry loop for rateLimit errors with exponential backoff + jitter.
        # API-Football returns HTTP 200 with {"errors": {"rateLimit": "..."}} instead
        # of HTTP 429, so the base-scraper retry path doesn't catch it — we handle
        # it here and retry the full request up to 3 times before giving up.
        import random as _random
        for _rl_attempt in range(4):  # 1 initial attempt + up to 3 retries
            try:
                # Wait out whatever is LEFT of the gap. `getattr` because this
                # class is also built via `__new__` (see `_shared_budget`), and
                # an unpaced request is the safe degradation there, not a raise.
                _gap_left = (getattr(self, "_next_request_at", 0.0)
                             - _time.monotonic())
                if _gap_left > 0:
                    await asyncio.sleep(_gap_left)
                data = await self.fetch_json(url, params=params, headers=headers)
                self._requests_today += 1
                # Arm the next gap from THIS response, before any branch below
                # can return: the error paths return without pacing otherwise.
                self._next_request_at = _time.monotonic() + _AF_MIN_REQUEST_GAP_S
                # Stage 37: every API-Football answer carries `response` (and
                # `errors`). An empty body (aiohttp returns None for it) or a
                # dict without either is not an answer; it stops the source.
                if not isinstance(data, dict) or (
                        "response" not in data and not data.get("errors")):
                    self._source_unavailable(
                        "HTTP 200 with an empty or malformed body "
                        f"({type(data).__name__}) from {endpoint}")
                    return None
                errors = data.get("errors", {})
                if errors:
                    if "rateLimit" in errors:
                        self._rate_limit_retries += 1
                        if _rl_attempt < 3:
                            _backoff = min(12 * (2 ** _rl_attempt), 60) + _random.uniform(0, 4)
                            logger.warning(
                                f"API-Football rate limited — retry {_rl_attempt + 1}/3 "
                                f"in {_backoff:.1f}s"
                            )
                            await asyncio.sleep(_backoff)
                            continue  # retry the request
                        logger.warning("API-Football rate limited — all retries exhausted")
                    elif "requests" in errors:
                        logger.warning("API-Football daily quota exhausted — skipping all further API calls")
                        self._source_unavailable(
                            f"the provider's daily quota is used: {errors}",
                            errors)
                    elif "plan" in str(errors).lower():
                        # Free-tier season restriction (expected on free plan — not an error).
                        # Logs once at INFO level so it's visible but not alarming.
                        if not self._plan_restricted:
                            logger.info(
                                "API-Football free-plan: current season stats unavailable "
                                "(plan allows 2022-2024 only). "
                                "Skipping restricted endpoints for this run."
                            )
                            self._plan_restricted = True
                    elif "access" in errors or "token" in errors:
                        # Account suspended, access revoked or the key refused —
                        # stop all further requests. `token` (a wrong key) fell
                        # to the branch below until 2027-01-01 and kept asking.
                        self._source_unavailable(
                            f"account or key refused: {errors}", errors)
                    else:
                        logger.error(f"API-Football errors: {errors}")
                    return None
                # Paced by `_next_request_at`, armed above the moment the
                # response landed -- NOT by sleeping here, which charged the
                # caller's own post-response work on top of the gap.
                return data
            except Exception as e:
                self._requests_today += 1
                self._next_request_at = _time.monotonic() + _AF_MIN_REQUEST_GAP_S
                # Stage 37: a 200 whose body cannot be decoded is the same
                # case as an empty one. A network error is NOT: it may be
                # transient, and keeps the old behaviour.
                import json as _json
                from aiohttp import ContentTypeError as _CTE
                if isinstance(e, (_CTE, _json.JSONDecodeError)):
                    self._source_unavailable(
                        f"HTTP 200 with an undecodable body from {endpoint} "
                        f"({type(e).__name__})")
                    return None
                logger.error(f"API-Football request failed: {e}")
                return None
        return None  # exhausted all rate-limit retries

    async def update(self):
        """Run the full API-Football update: yesterday results + today fixtures + odds + xG.

        Step order is deliberately odds-first so time-sensitive bookmaker odds for
        today's fixtures are prioritised over historical xG backfill on busy days
        (Sat/Sun 80-90 fixtures).  xG uses whatever budget remains after odds and
        the injury-scraper reserve.

        Only fetches today's fixtures and odds (the CI pipeline runs daily, so
        tomorrow's matches will be fetched when tomorrow's run executes).
        """
        if not self.enabled:
            logger.warning("API-Football key not set. Skipping.")
            return

        logger.info("Starting API-Football update")

        # 1. Fetch yesterday's results (free plan only allows yesterday+today+tomorrow)
        await self.fetch_recent_results(days_back=1)

        # 2. Fetch today's fixtures. Also populates self._today_fixture_count.
        today = date.today()
        await self._fetch_fixtures_by_date(today)

        # 3a. WC is hosted in North America (UTC-4 to UTC-7). Late evening matches
        # (e.g. 9 PM ET = 01:00 UTC) fall on the next UTC calendar day. Fetch
        # tomorrow too so those fixtures are in DB before picks are generated.
        _wc_league_id = LEAGUE_ID_MAP.get("world/fifa-world-cup")
        if _wc_league_id and _wc_league_id in self._tracked_league_ids:
            await self._fetch_fixtures_by_date(today + timedelta(days=1))

        # 3. Fetch real bookmaker odds for today's fixtures (time-sensitive — expires today).
        # Budget is dynamic: total remaining minus injury-scraper reserve so we never
        # starve the injury step.  On Sat/Sun with 80+ fixtures this yields ~49 odds
        # requests vs the old fixed cap of 20.
        await self.fetch_upcoming_odds()

        # 4. Backfill xG for historical matches (not time-sensitive — uses leftover budget).
        # On high-fixture weekends the injury reserve leaves 0 for xG; it resumes next
        # weekday.  On quiet weekdays it gets the full BUDGET_XG=25 allocation.
        await self._backfill_xg()

        # 5. Historical backfill — DISABLED for CI speed.
        # backfill_team_history used 40 requests + 30 min on obscure teams (Pescara,
        # Boulogne, Nancy). The 30K+ matches in Neon already provide sufficient
        # coverage for top league teams. Re-enable for local runs if needed.

        _refused = getattr(self, "_identity_refusals", 0)
        logger.info(
            f"API-Football update complete ({self._requests_today} requests used"
            + (f", {_refused} fixture(s) SKIPPED on team-identity mismatch" if _refused else "")
            + ")"
        )

    async def fetch_recent_results(self, days_back: int = 3):
        """Fetch results for recent past days to update scores in the DB.

        Uses 1 API request per day. Free tier only allows yesterday + today,
        so older dates are silently skipped on error.
        """
        if not self.enabled:
            return

        today = date.today()
        for d in range(1, days_back + 1):
            past_date = today - timedelta(days=d)
            try:
                await self._fetch_fixtures_by_date(past_date)
            except Exception:
                break  # Free plan date limit reached

    async def _fetch_fixtures_by_date(self, target_date: date):
        """Fetch all fixtures for a given date and upsert into DB."""
        date_str = target_date.strftime("%Y-%m-%d")
        data = await self._api_get("/fixtures", {"date": date_str})
        if not data:
            return

        fixtures = data.get("response", [])
        logger.info(f"API-Football: {len(fixtures)} fixtures on {date_str}")

        created = 0
        updated = 0

        # Pre-load existing apifootball_id → match_id for the fixtures in THIS
        # batch, scoped by afid (NOT by date). A date-scoped lookup can miss a
        # fixture already stored under a different date — /fixtures?date= can
        # return the same fixture on more than one calendar day (timezone /
        # midnight rollover), and the miss would send it down the slow path and
        # create a SECOND row for the same afid. Matching on afid globally
        # guarantees one row per fixture. Same query cost (one round-trip,
        # bounded by the batch), just the correct scope.
        _batch_afids = [
            fix.get("fixture", {}).get("id")
            for fix in fixtures
            if fix.get("fixture", {}).get("id")
        ]
        with self.db.get_session() as session:
            existing_rows = session.query(Match.id, Match.apifootball_id).filter(
                id_in(session, Match.apifootball_id, _batch_afids),
            ).all() if _batch_afids else []
        _afid_to_match_id = {row.apifootball_id: row.id for row in existing_rows}

        # SIDE 2 OF THE PREDICATE, WHICH HAD NEVER BEEN LOGGED.
        # Established 2026-09-27: the funnel's death point is the line below,
        # and only side 1 (`_tracked_league_ids`, 30 ids) was measurable. What
        # the provider actually returned was invisible, so a defect here and a
        # genuinely absent card were the same observation.
        _rejected: Dict[object, int] = {}
        for fix in fixtures:
            league_id = fix.get("league", {}).get("id")
            if league_id not in self._tracked_league_ids:
                _rejected[league_id] = _rejected.get(league_id, 0) + 1
                continue  # Skip leagues not in configured flashscore_leagues

            league_key = ID_TO_LEAGUE[league_id]
            fixture_id = fix.get("fixture", {}).get("id")
            home_name = fix.get("teams", {}).get("home", {}).get("name", "")
            away_name = fix.get("teams", {}).get("away", {}).get("name", "")
            home_api_id = fix.get("teams", {}).get("home", {}).get("id")
            away_api_id = fix.get("teams", {}).get("away", {}).get("id")
            match_ts = fix.get("fixture", {}).get("timestamp")
            status_short = fix.get("fixture", {}).get("status", {}).get("short", "")
            referee = fix.get("fixture", {}).get("referee") or ""
            round_name = fix.get("league", {}).get("round") or None

            if not home_name or not away_name:
                continue
            if _YOUTH_TEAM_RE.search(home_name) or _YOUTH_TEAM_RE.search(away_name):
                continue  # skip youth/age-group sides (e.g. "Iran U23")

            match_dt = datetime.utcfromtimestamp(match_ts) if match_ts else None
            if not match_dt:
                continue

            goals = fix.get("goals", {})
            home_goals = goals.get("home")
            away_goals = goals.get("away")
            is_finished = status_short in ("FT", "AET", "PEN")
            is_fixture = status_short in ("NS", "TBD", "")

            score = fix.get("score", {})
            venue_city = (fix.get("fixture", {}).get("venue") or {}).get("city") or ""
            ht_home = score.get("halftime", {}).get("home")
            ht_away = score.get("halftime", {}).get("away")
            reg_home = score.get("fulltime", {}).get("home")
            reg_away = score.get("fulltime", {}).get("away")
            pen_home = score.get("penalty", {}).get("home")
            pen_away = score.get("penalty", {}).get("away")

            # Fast path: fixture already known by apifootball_id (pre-loaded cache).
            # Only update score/referee — skip all team lookups and fuzzy matching.
            if fixture_id in _afid_to_match_id:
                match_id = _afid_to_match_id[fixture_id]
                if is_finished and home_goals is not None:
                    with self.db.get_session() as session:
                        match = session.get(Match, match_id)
                        if match:
                            # Never overwrite a score that was already stored —
                            # the first source to set the score wins.  Flashscore
                            # runs later and will correct if the AF score is wrong;
                            # this guard prevents AF from re-reverting that fix.
                            if (match.home_goals is not None
                                    and (match.home_goals != home_goals
                                         or match.away_goals != away_goals)):
                                logger.debug(
                                    f"API-Football score ignored for match id={match_id}: "
                                    f"DB={match.home_goals}-{match.away_goals} "
                                    f"API={home_goals}-{away_goals} — keeping existing score"
                                )
                            else:
                                match.home_goals = home_goals
                                match.away_goals = away_goals
                            match.is_fixture = False
                            if referee and not match.referee:
                                match.referee = referee
                            if venue_city and not match.venue:
                                match.venue = venue_city
                            if ht_home is not None and match.ht_home_goals is None:
                                match.ht_home_goals = ht_home
                                match.ht_away_goals = ht_away
                            if reg_home is not None and match.regulation_home_goals is None:
                                match.regulation_home_goals = reg_home
                                match.regulation_away_goals = reg_away
                            if pen_home is not None and match.penalty_home_score is None:
                                match.penalty_home_score = pen_home
                                match.penalty_away_score = pen_away
                            session.commit()
                updated += 1
                continue

            # Slow path: new fixture — get/create teams and find/create match record.
            # Get or create teams — also saves API-Football team IDs for future backfill
            _fix_country = fix.get("league", {}).get("country")
            home_team_id = self._get_or_create_team_id(
                home_name, league_key, apifootball_team_id=home_api_id,
                country=_fix_country
            )
            away_team_id = self._get_or_create_team_id(
                away_name, league_key, apifootball_team_id=away_api_id,
                country=_fix_country
            )

            if home_team_id is None or away_team_id is None:
                # Stage 13 Part B: the identity gate refused one of the teams.
                # Skipping is the conservative branch — a missing fixture is
                # visible and recoverable; a fixture built on the wrong club
                # silently poisons features, odds attribution and settlement.
                self._identity_refusals = getattr(self, "_identity_refusals", 0) + 1
                continue

            # Check for existing match — by team DB IDs then fuzzy name search
            # (apifootball_id lookup already handled by the pre-loaded cache above).
            match_id = self._find_match_id(home_team_id, away_team_id, match_dt)

            # Fallback: team-ID match failed (name mismatch created a different team
            # record, or fixture came from Flashscore/FDO under a slightly different name).
            # Search by league + date + fuzzy team name to avoid creating a duplicate.
            if match_id is None:
                match_id = self._find_match_by_date_league(
                    league_key, match_dt, home_name, away_name
                )
                if match_id:
                    logger.debug(
                        f"API-Football fuzzy-linked {home_name} vs {away_name} "
                        f"({league_key}) to existing fixture {match_id}"
                    )

            if match_id:
                # Update existing match (linked by team IDs or fuzzy match)
                with self.db.get_session() as session:
                    match = session.get(Match, match_id)
                    if match:
                        match.apifootball_id = fixture_id
                        if round_name and not match.round:
                            match.round = round_name
                        if referee and not match.referee:
                            match.referee = referee
                        if venue_city and not match.venue:
                            match.venue = venue_city
                        if is_finished and home_goals is not None:
                            # Never overwrite an existing score — first source wins.
                            if not (match.home_goals is not None
                                    and (match.home_goals != home_goals
                                         or match.away_goals != away_goals)):
                                match.home_goals = home_goals
                                match.away_goals = away_goals
                            match.is_fixture = False
                            if ht_home is not None and match.ht_home_goals is None:
                                match.ht_home_goals = ht_home
                                match.ht_away_goals = ht_away
                            if reg_home is not None and match.regulation_home_goals is None:
                                match.regulation_home_goals = reg_home
                                match.regulation_away_goals = reg_away
                            if pen_home is not None and match.penalty_home_score is None:
                                match.penalty_home_score = pen_home
                                match.penalty_away_score = pen_away
                        session.commit()
                _afid_to_match_id[fixture_id] = match_id  # warm cache for future use
                updated += 1
            else:
                # Create new match — log at INFO so we can trace missing fixtures
                logger.info(
                    f"API-Football: creating new fixture {home_name} vs {away_name} "
                    f"({league_key}, {date_str}, afid={fixture_id})"
                )
                with self.db.get_session() as session:
                    match = Match(
                        home_team_id=home_team_id,
                        away_team_id=away_team_id,
                        match_date=match_dt,
                        league=league_key,
                        season=self._season_from_fixture(fix, match_dt, league_key),
                        round=round_name,
                        is_fixture=is_fixture,
                        apifootball_id=fixture_id,
                        referee=referee or None,
                        venue=venue_city or None,
                    )
                    if is_finished and home_goals is not None:
                        match.home_goals = home_goals
                        match.away_goals = away_goals
                        match.is_fixture = False
                        if ht_home is not None:
                            match.ht_home_goals = ht_home
                            match.ht_away_goals = ht_away
                        if reg_home is not None:
                            match.regulation_home_goals = reg_home
                            match.regulation_away_goals = reg_away
                        if pen_home is not None:
                            match.penalty_home_score = pen_home
                            match.penalty_away_score = pen_away
                    session.add(match)
                    session.commit()
                created += 1

        logger.info(f"API-Football fixtures {date_str}: {created} created, {updated} updated")
        # Emitted UNCONDITIONALLY, including when nothing was rejected, so that
        # "nothing was rejected" and "the line never ran" are distinguishable.
        # A log line that only prints in the interesting case is a line whose
        # absence means nothing.
        _top = sorted(_rejected.items(), key=lambda kv: -kv[1])[:12]
        logger.info(
            f"AF_LEAGUE_FILTER {date_str}: rejected {sum(_rejected.values())} "
            f"fixture(s) across {len(_rejected)} untracked league id(s); "
            f"tracked={len(self._tracked_league_ids)}; "
            f"top={[(k, v) for k, v in _top]}")
        if target_date == date.today():
            # Track how many tracked fixtures are on today's slate so odds and
            # xG backfill steps can allocate budget dynamically.
            with self.db.get_session() as session:
                today_start = datetime.combine(target_date, datetime.min.time())
                today_end = today_start + timedelta(days=1)
                self._today_fixture_count = session.query(Match).filter(
                    Match.is_fixture == True,
                    Match.apifootball_id.isnot(None),
                    Match.match_date >= today_start,
                    Match.match_date < today_end,
                ).count()

    async def _backfill_xg(self, days_back: int = 365):
        """Fetch xG and stats for recent matches missing xG OR match stats.

        This is the primary stats enrichment path — much faster than Flashscore
        scraping (~0.5s/match via API vs ~12s/match via browser).

        Each API call has a mandatory 6s rate-limit sleep (free tier: 10/min),
        so 25 matches ≈ 175s, 50 matches ≈ 350s.  Budget is capped at runtime by
        BUDGET_XG and remaining daily quota.  We batch DB writes into a single
        commit at the end to save ~50ms/match of Neon latency.
        """
        # Compute available budget: reserve room for injury-scraper that runs after this.
        injury_reserve = min(40, self._today_fixture_count + 10)
        xg_budget = self._daily_limit - self._budget_used() - self.BUDGET_RESERVE - injury_reserve
        xg_budget = max(0, min(xg_budget, self.BUDGET_XG))
        if xg_budget == 0:
            logger.info(
                f"xG backfill skipped — no budget left after odds+injury reserve "
                f"({self._today_fixture_count} fixtures today)"
            )
            return

        from sqlalchemy import or_
        # API-Football free plan limits stats to a fixed range of seasons.
        # The cutoff used to be hard-coded to 2025-07-01 which silently dropped
        # all xG backfill from that date forward.  We now read it from config
        # (data_sources.apifootball_stats_cutoff, ISO date string), and the
        # _plan_restricted flag set on the first 403/plan error stops further
        # requests automatically — so leaving the cutoff unset is safe.
        cutoff_iso = self.config.get("data_sources.apifootball_stats_cutoff")
        if cutoff_iso:
            try:
                _FREE_PLAN_SEASON_CUTOFF = datetime.fromisoformat(cutoff_iso)
            except Exception:
                _FREE_PLAN_SEASON_CUTOFF = None
        else:
            _FREE_PLAN_SEASON_CUTOFF = None
        with self.db.get_session() as session:
            cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days_back)
            base_filters = [
                Match.is_fixture == False,
                Match.home_goals.isnot(None),  # training-exclusion: NOT GATED (populates) - a complete row keeps repair possible later
                Match.apifootball_id.isnot(None),
                Match.match_date >= cutoff,
            ]
            if _FREE_PLAN_SEASON_CUTOFF is not None:
                base_filters.append(Match.match_date < _FREE_PLAN_SEASON_CUTOFF)
            # Count all matches in window and those missing xG (without limit so the
            # "already complete" number is accurate even when missing pool >= budget).
            total_in_window = session.query(Match).filter(*base_filters).count()
            missing_total = session.query(Match).filter(
                *base_filters,
                or_(Match.home_xg.is_(None), Match.home_shots.is_(None)),
            ).count()
            already_complete = total_in_window - missing_total

            # Only fetch matches actually missing xG or stats, capped at budget
            matches = session.query(Match).filter(
                *base_filters,
                or_(Match.home_xg.is_(None), Match.home_shots.is_(None)),
            ).order_by(Match.match_date.desc(), Match.id.asc()).limit(xg_budget).all()

            if not matches:
                logger.info(
                    f"xG backfill: all {total_in_window} recent matches have xG data, skipping"
                )
                return

            needed = len(matches)
            logger.info(
                f"Backfilling xG/stats for {needed} recent matches via API-Football "
                f"({already_complete}/{total_in_window} already complete, "
                f"{missing_total} total missing)"
            )
            match_data = [(m.id, m.apifootball_id) for m in matches]

        # Fetch all stats first, then batch-write to DB in a single commit
        pending_updates: list = []
        for match_id, fixture_id in match_data:
            if self._budget_used() >= self._daily_limit - self.BUDGET_RESERVE:
                logger.warning("Approaching API limit, stopping stats backfill")
                break

            stats = await self._fetch_fixture_stats(fixture_id)
            if stats:
                pending_updates.append((match_id, stats))

        # Batch commit all updates in a single session
        if pending_updates:
            self._batch_update_match_stats(pending_updates)
            logger.info(
                f"xG backfill: {len(pending_updates)}/{needed} matches updated "
                f"({already_complete + len(pending_updates)}/{total_in_window} now complete)"
            )
        elif needed > 0:
            logger.warning(f"xG backfill: {needed} matches needed but 0 updated — all API calls failed")
            self._xg_all_failed = True

    async def _fetch_fixture_stats(self, fixture_id: int) -> Optional[Dict]:
        """Fetch detailed statistics for a single fixture."""
        data = await self._api_get("/fixtures/statistics", {"fixture": fixture_id})
        if not data:
            return None

        response = data.get("response", [])
        if len(response) < 2:
            return None

        result = {"home": {}, "away": {}}
        for i, side in enumerate(["home", "away"]):
            team_stats = response[i].get("statistics", [])
            for stat in team_stats:
                stat_type = stat.get("type", "")
                stat_value = stat.get("value")
                if stat_type == "expected_goals" and stat_value is not None:
                    try:
                        result[side]["xg"] = float(stat_value)
                    except (ValueError, TypeError):
                        pass
                elif stat_type == "Total Shots":
                    result[side]["shots"] = _safe_int(stat_value)
                elif stat_type == "Shots on Goal":
                    result[side]["shots_on_target"] = _safe_int(stat_value)
                elif stat_type == "Ball Possession":
                    result[side]["possession"] = _parse_pct(stat_value)
                elif stat_type == "Corner Kicks":
                    result[side]["corners"] = _safe_int(stat_value)
                elif stat_type == "Fouls":
                    result[side]["fouls"] = _safe_int(stat_value)
                elif stat_type == "Yellow Cards":
                    result[side]["yellow_cards"] = _safe_int(stat_value)
                elif stat_type == "Red Cards":
                    result[side]["red_cards"] = _safe_int(stat_value)
                elif stat_type == "Goalkeeper Saves":
                    result[side]["saves"] = _safe_int(stat_value)
                elif stat_type == "Offsides":
                    result[side]["offsides"] = _safe_int(stat_value)

        return result

    def _update_match_stats(self, match_id: int, stats: Dict):
        """Write xG and advanced stats back to the Match row."""
        home = stats.get("home", {})
        away = stats.get("away", {})

        with self.db.get_session() as session:
            match = session.get(Match, match_id)
            if not match:
                return

            # xG
            if "xg" in home:
                match.home_xg = home["xg"]
            if "xg" in away:
                match.away_xg = away["xg"]

            # Fill other stats if they're missing
            if match.home_shots is None and "shots" in home:
                match.home_shots = home["shots"]
            if match.away_shots is None and "shots" in away:
                match.away_shots = away["shots"]
            if match.home_shots_on_target is None and "shots_on_target" in home:
                match.home_shots_on_target = home["shots_on_target"]
            if match.away_shots_on_target is None and "shots_on_target" in away:
                match.away_shots_on_target = away["shots_on_target"]
            if match.home_possession is None and "possession" in home:
                match.home_possession = home["possession"]
            if match.away_possession is None and "possession" in away:
                match.away_possession = away["possession"]
            if match.home_corners is None and "corners" in home:
                match.home_corners = home["corners"]
            if match.away_corners is None and "corners" in away:
                match.away_corners = away["corners"]
            if match.home_fouls is None and "fouls" in home:
                match.home_fouls = home["fouls"]
            if match.away_fouls is None and "fouls" in away:
                match.away_fouls = away["fouls"]
            if match.home_yellow_cards is None and "yellow_cards" in home:
                match.home_yellow_cards = home["yellow_cards"]
            if match.away_yellow_cards is None and "yellow_cards" in away:
                match.away_yellow_cards = away["yellow_cards"]
            if match.home_red_cards is None and "red_cards" in home:
                match.home_red_cards = home["red_cards"]
            if match.away_red_cards is None and "red_cards" in away:
                match.away_red_cards = away["red_cards"]
            if match.home_saves is None and "saves" in home:
                match.home_saves = home["saves"]
            if match.away_saves is None and "saves" in away:
                match.away_saves = away["saves"]
            if match.home_offsides is None and "offsides" in home:
                match.home_offsides = home["offsides"]
            if match.away_offsides is None and "offsides" in away:
                match.away_offsides = away["offsides"]

            session.commit()
            logger.debug(f"Updated stats for match {match_id} (xG: {home.get('xg')}-{away.get('xg')})")

    def _batch_update_match_stats(self, updates: list):
        """Write xG and stats for multiple matches in a single DB commit.

        Saves ~50ms of Neon latency per match vs individual commits.
        """
        with self.db.get_session() as session:
            for match_id, stats in updates:
                match = session.get(Match, match_id)
                if not match:
                    continue
                home = stats.get("home", {})
                away = stats.get("away", {})
                if "xg" in home:
                    match.home_xg = home["xg"]
                if "xg" in away:
                    match.away_xg = away["xg"]
                if match.home_shots is None and "shots" in home:
                    match.home_shots = home["shots"]
                if match.away_shots is None and "shots" in away:
                    match.away_shots = away["shots"]
                if match.home_shots_on_target is None and "shots_on_target" in home:
                    match.home_shots_on_target = home["shots_on_target"]
                if match.away_shots_on_target is None and "shots_on_target" in away:
                    match.away_shots_on_target = away["shots_on_target"]
                if match.home_possession is None and "possession" in home:
                    match.home_possession = home["possession"]
                if match.away_possession is None and "possession" in away:
                    match.away_possession = away["possession"]
                if match.home_corners is None and "corners" in home:
                    match.home_corners = home["corners"]
                if match.away_corners is None and "corners" in away:
                    match.away_corners = away["corners"]
                if match.home_fouls is None and "fouls" in home:
                    match.home_fouls = home["fouls"]
                if match.away_fouls is None and "fouls" in away:
                    match.away_fouls = away["fouls"]
                if match.home_yellow_cards is None and "yellow_cards" in home:
                    match.home_yellow_cards = home["yellow_cards"]
                if match.away_yellow_cards is None and "yellow_cards" in away:
                    match.away_yellow_cards = away["yellow_cards"]
                if match.home_red_cards is None and "red_cards" in home:
                    match.home_red_cards = home["red_cards"]
                if match.away_red_cards is None and "red_cards" in away:
                    match.away_red_cards = away["red_cards"]
                if match.home_saves is None and "saves" in home:
                    match.home_saves = home["saves"]
                if match.away_saves is None and "saves" in away:
                    match.away_saves = away["saves"]
                if match.home_offsides is None and "offsides" in home:
                    match.home_offsides = home["offsides"]
                if match.away_offsides is None and "offsides" in away:
                    match.away_offsides = away["offsides"]
            session.commit()

    async def _fetch_fixture_detail(self, fixture_id: int) -> Optional[Dict]:
        """Fetch venue, halftime, regulation, and penalty scores for a single fixture."""
        data = await self._api_get("/fixtures", {"id": fixture_id})
        if not data:
            return None
        response = data.get("response", [])
        if not response:
            return None
        fix = response[0]
        score = fix.get("score", {})
        venue_city = ((fix.get("fixture") or {}).get("venue") or {}).get("city") or ""
        ht_home = score.get("halftime", {}).get("home")
        ht_away = score.get("halftime", {}).get("away")
        reg_home = score.get("fulltime", {}).get("home")
        reg_away = score.get("fulltime", {}).get("away")
        pen_home = score.get("penalty", {}).get("home")
        pen_away = score.get("penalty", {}).get("away")
        return {
            "venue": venue_city or None,
            "ht_home": ht_home,
            "ht_away": ht_away,
            "reg_home": reg_home,
            "reg_away": reg_away,
            "pen_home": pen_home,
            "pen_away": pen_away,
        }

    def _batch_update_fixture_details(self, updates: list):
        """Write venue/halftime/regulation/penalty for multiple matches in one commit."""
        with self.db.get_session() as session:
            for match_id, detail in updates:
                match = session.get(Match, match_id)
                if not match:
                    continue
                if detail.get("venue") and not match.venue:
                    match.venue = detail["venue"]
                if detail.get("ht_home") is not None and match.ht_home_goals is None:
                    match.ht_home_goals = detail["ht_home"]
                if detail.get("ht_away") is not None and match.ht_away_goals is None:
                    match.ht_away_goals = detail["ht_away"]
                if detail.get("reg_home") is not None and match.regulation_home_goals is None:
                    match.regulation_home_goals = detail["reg_home"]
                if detail.get("reg_away") is not None and match.regulation_away_goals is None:
                    match.regulation_away_goals = detail["reg_away"]
                if detail.get("pen_home") is not None and match.penalty_home_score is None:
                    match.penalty_home_score = detail["pen_home"]
                if detail.get("pen_away") is not None and match.penalty_away_score is None:
                    match.penalty_away_score = detail["pen_away"]
            session.commit()

    async def backfill_match_stats(self, budget: int = 80) -> dict:
        """Bulk backfill statistics and fixture metadata for historical matches.

        Designed for manual use via --backfill-stats only — not called during
        the daily update cycle. Processes two passes within the given budget:

          Pass 1 (60% of budget) — /fixtures/statistics:
            xG, shots, possession, corners, fouls, cards, saves, offsides.
            Targets completed matches with apifootball_id that are missing xG or shots.

          Pass 2 (40% of budget) — /fixtures?id=:
            venue, halftime scores, regulation scores, penalty scores.
            Targets completed matches with apifootball_id that are missing venue or halftime.

        Both passes process newest matches first (most useful for ML training).

        Args:
            budget: Maximum API requests to spend across both passes (default 80).
                    Run on a day with no prior daily update to avoid exceeding the
                    100 req/day free-tier limit.

        Returns:
            {"stats": N, "details": M} — number of matches updated per pass.
        """
        from sqlalchemy import or_

        if not self.enabled:
            logger.warning("API-Football not enabled — backfill-stats skipped")
            return {"stats": 0, "details": 0}

        stats_budget = round(budget * 0.6)
        detail_budget = budget - stats_budget

        # ── Pass 1: statistics ──────────────────────────────────────────────
        with self.db.get_session() as session:
            stats_needed = session.query(Match).filter(
                Match.apifootball_id.isnot(None),
                Match.is_fixture == False,
                Match.home_goals.isnot(None),  # training-exclusion: NOT GATED (populates) - a complete row keeps repair possible later
                or_(Match.home_xg.is_(None), Match.home_shots.is_(None)),
            ).order_by(Match.match_date.desc(), Match.id.asc()).limit(stats_budget).all()
            stats_queue = [(m.id, m.apifootball_id) for m in stats_needed]

        logger.info(
            f"Backfill stats pass: {len(stats_queue)} matches to process "
            f"(budget={stats_budget})"
        )

        stats_done = 0
        pending_stats: list = []
        for match_id, fixture_id in stats_queue:
            if self._budget_used() >= self._daily_limit - 2:
                logger.warning(f"API limit approached — stopping stats pass at {stats_done}")
                break
            stats = await self._fetch_fixture_stats(fixture_id)
            if stats:
                pending_stats.append((match_id, stats))
                stats_done += 1
            await asyncio.sleep(0.12)

        if pending_stats:
            self._batch_update_match_stats(pending_stats)
        logger.info(f"Stats pass complete: {stats_done}/{len(stats_queue)} matches updated")

        # ── Pass 2: fixture details ─────────────────────────────────────────
        with self.db.get_session() as session:
            detail_needed = session.query(Match).filter(
                Match.apifootball_id.isnot(None),
                Match.is_fixture == False,
                or_(Match.venue.is_(None), Match.ht_home_goals.is_(None)),
            ).order_by(Match.match_date.desc(), Match.id.asc()).limit(detail_budget).all()
            detail_queue = [(m.id, m.apifootball_id) for m in detail_needed]

        logger.info(
            f"Backfill details pass: {len(detail_queue)} matches to process "
            f"(budget={detail_budget})"
        )

        detail_done = 0
        pending_details: list = []
        for match_id, fixture_id in detail_queue:
            if self._budget_used() >= self._daily_limit - 2:
                logger.warning(f"API limit approached — stopping details pass at {detail_done}")
                break
            detail = await self._fetch_fixture_detail(fixture_id)
            if detail:
                pending_details.append((match_id, detail))
                detail_done += 1
            await asyncio.sleep(0.12)

        if pending_details:
            self._batch_update_fixture_details(pending_details)
        logger.info(f"Details pass complete: {detail_done}/{len(detail_queue)} matches updated")

        return {"stats": stats_done, "details": detail_done}

    # Leagues where teams are stored under their domestic league, not the competition.
    # Searching by league="europe/champions-league" would return nothing.
    _INTERNATIONAL_LEAGUES = frozenset({
        "europe/champions-league",
        "europe/europa-league",
        "europe/europa-conference-league",
    })

    @staticmethod
    def _names_similar(a: str, b: str) -> bool:
        """Return True when two team names plausibly refer to the same club.

        Uses multi-token prefix matching so abbreviations like "Sheff Wed" match
        "Sheffield Wednesday", while "Manchester City" does NOT match "Manchester United".

        Algorithm:
        1. Exact / substring match (fast path).
        2. Tokenise both names (min 3 chars, strip club-type tokens like fc/sc/afc).
        3. For each token in the shorter list, check if any token in the longer list
           starts with it OR it starts with that token (prefix match).
        4. Require ≥ 70 % of the shorter list's tokens to match.
        """
        if not a or not b:
            return False
        na, nb = a.lower().strip(), b.lower().strip()
        if na == nb or na in nb or nb in na:
            return True

        # Tokens that indicate club type only — ignore them
        _type = {"fc", "sc", "sk", "afc", "sfc", "cf", "bk", "fk",
                 "ac", "as", "cd", "ad", "sv", "rc", "kv", "rsc", "bsc"}

        def tok(s):
            return [w.rstrip(".") for w in s.split()
                    if len(w.rstrip(".")) >= 3 and w.rstrip(".") not in _type]

        wa, wb = tok(na), tok(nb)
        if not wa or not wb:
            return False

        # Compare against the shorter token list to handle abbreviated names
        sh, lo = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
        matches = sum(
            1 for t in sh if any(l.startswith(t) or t.startswith(l) for l in lo)
        )
        return matches / len(sh) >= 0.7

    def _get_or_create_team_id(self, name: str, league: str,
                               apifootball_team_id: int = None,
                               country: str = None) -> int:
        """Find existing team by name or create a new one. Returns team ID.

        When apifootball_team_id is provided, it is stored on the team record
        so that backfill_team_history() can fetch historical seasons later.
        """
        # National teams and clubs live in disjoint identity spaces. Without
        # this partition, fuzzy matching crossed them: the USA national team
        # ilike-matched the club "La%USA%nne" (Lausanne) and the WC fixture —
        # plus its pick — was priced with Swiss club history.
        from src.models.poisson_model import NATIONAL_TEAM_LEAGUES
        _is_national = league in NATIONAL_TEAM_LEAGUES
        _nat_list = list(NATIONAL_TEAM_LEAGUES)

        with self.db.get_session() as session:
            def _save_api_id(team):
                if apifootball_team_id and not team.apifootball_team_id:
                    team.apifootball_team_id = apifootball_team_id
                    session.commit()

            def _partition(query):
                """Restrict any team lookup to the fixture's identity space."""
                if _is_national:
                    return query.filter(Team.league.in_(_nat_list))
                return query.filter(Team.league.notin_(_nat_list))

            # 0. Strongest key: API-Football's own team id. Names differ between
            #    sources and even between API responses ("Paris SG" vs "Paris
            #    Saint Germain"), but the numeric id is stable — so match on it
            #    FIRST. Without this, name-first matching created a parallel row
            #    whenever the name varied, splitting a club's history across two
            #    ids (53 clubs affected as of 2026-07-22: Arsenal 5+37, Chelsea
            #    17+36, …). Keying on the id makes ingestion converge on one row.
            if apifootball_team_id:
                team = _partition(session.query(Team).filter_by(
                    apifootball_team_id=apifootball_team_id
                )).order_by(Team.id).first()
                if team:
                    # Stage 13 Part B — verify against the payload in hand.
                    #
                    # The id is the strongest key, but it is only as good as the
                    # row it points at. On 2026-08-13 API-Football returned
                    # "CSKA Sofia vs Maccabi Tel Aviv" for afid 1607568, and the
                    # row holding Maccabi's team id was named "Telstar" — a Dutch
                    # club whose Eredivisie history then priced the away side.
                    # The correct name was in this very response when the wrong
                    # row was chosen, so the check costs nothing and needs no
                    # extra request: the response that supplies the name is the
                    # one that checks it, and the two can never drift.
                    #
                    # Fail closed. A fixture we refuse to build is recoverable;
                    # a pick priced against the wrong club is not.
                    # Stage 13 Part C addendum — the verifiable confirmation
                    # §B4 asked for. A club plays in exactly ONE domestic
                    # league, so a domestic fixture in country X can only
                    # involve clubs from X. This is unconditional where it
                    # applies: no ratio, nothing to tune.
                    #
                    # It applies only when BOTH sides name a real country.
                    # `teams.country` records where a club was first SEEN, not
                    # where it plays — Levski Sofia is stored as "Europe"
                    # because a Conference League tie created it — and a
                    # continental fixture's own country is "World". Refusing on
                    # either would reject legitimate fixtures wholesale, so
                    # missing information means fall through, never refuse.
                    if (is_a_real_country(country)
                            and is_a_real_country(team.country)
                            and str(country).strip().lower()
                            != str(team.country).strip().lower()):
                        logger.error(
                            "TEAM IDENTITY MISMATCH (country) — refusing to "
                            f"resolve: API-Football team id "
                            f"{apifootball_team_id} arrived as '{name}' in a "
                            f"{country} fixture, but local team {team.id} "
                            f"('{team.name}') is a {team.country} club. "
                            "Fixture skipped."
                        )
                        return None
                    if not names_share_an_anchor(name, team.name):
                        logger.error(
                            "TEAM IDENTITY MISMATCH — refusing to resolve: "
                            f"API-Football team id {apifootball_team_id} arrived "
                            f"as '{name}' but local team {team.id} is named "
                            f"'{team.name}' (league '{team.league}'). The stored "
                            "row is suspect; not reusing it and not renaming it. "
                            "Fixture skipped."
                        )
                        return None
                    return team.id

            # Collision guard: two different clubs can share a name/prefix
            # ("Viking" FK Norway vs "Vikingur" Iceland; "Telstar" NL vs another).
            # When the incoming fixture carries an authoritative API id, never
            # reuse a row that already has a DIFFERENT id — they are different
            # clubs. Only rows with a matching or absent id may be reused.
            def _id_compatible(t):
                return not (apifootball_team_id and t.apifootball_team_id
                            and t.apifootball_team_id != apifootball_team_id)

            # 1. Exact match
            team = _partition(session.query(Team).filter_by(name=name)
                              ).order_by(Team.id).first()
            if team and _id_compatible(team):
                _save_api_id(team)
                return team.id

            # 2. Check alias map (API-Football name -> historical name)
            alias = TEAM_NAME_ALIASES.get(name)
            if alias:
                team = _partition(session.query(Team).filter_by(name=alias)
                                  ).order_by(Team.id).first()
                if team and _id_compatible(team):
                    _save_api_id(team)
                    return team.id

            # 3-5. FUZZY matching — ONLY when no authoritative API id is supplied.
            # When API-Football gave us an id that we could not resolve by id
            # (step 0) or exact/alias name (steps 1-2), this is a NEW club, even
            # if its name resembles an existing one. Fuzzy-matching here caused
            # the classic misidentification where a qualifier minnow was absorbed
            # into a similarly-named club: "Vikingur Reykjavik" -> Viking FK,
            # "Hapoel Be'er Sheva" -> Beerschot VA — pricing the wrong team.
            # Fuzzy remains available for the Flashscore-only path (no id).
            if not apifootball_team_id:
                # Youth/age-group rows ("Czech Republic U16") must never be
                # returned for a senior fixture — fuzzy steps below otherwise
                # matched "Czech Republic" → "Czech Republic U16". Senior incoming
                # names are already youth-filtered upstream, so this is safe.
                def _first_senior(query):
                    for t in query.limit(10).all():
                        if not _YOUTH_TEAM_RE.search(t.name or ""):
                            return t
                    return None

                # 3. Forward fuzzy: DB names that contain the API name
                team = _first_senior(_partition(session.query(Team).filter(
                    Team.name.ilike(f"%{name}%")
                )))
                if team:
                    return team.id

                # 4. Reverse fuzzy: API name contains a DB team name (short names)
                #    e.g. "Bayer Leverkusen" contains "Leverkusen". For CL/EL/ECL,
                #    teams are stored under domestic leagues — search all teams.
                name_lower = name.lower()
                # Read-only candidate pool — only .id and .name are consumed, so
                # project them. The international branch otherwise pulled every
                # club row in the DB (1,286 full rows) per unresolved name.
                _cand_cols = (Team.id, Team.name)
                if _is_national:
                    candidates = session.query(*_cand_cols).filter(
                        Team.league.in_(_nat_list)
                    ).all()
                elif league in self._INTERNATIONAL_LEAGUES:
                    candidates = session.query(*_cand_cols).filter(
                        Team.league.notin_(list(self._INTERNATIONAL_LEAGUES) + _nat_list)
                    ).all()
                else:
                    candidates = session.query(*_cand_cols).filter_by(league=league).all()

                candidates = [c for c in candidates if not _YOUTH_TEAM_RE.search(c.name or "")]

                for candidate in candidates:
                    cname = candidate.name
                    if len(cname) >= 5 and cname.lower() in name_lower:
                        return candidate.id

                # 4b. _names_similar fallback for same candidate pool
                for candidate in candidates:
                    if self._names_similar(name, candidate.name):
                        return candidate.id

                # 5. Try matching without common prefixes/suffixes (FC, SK, etc.)
                stripped = name.replace("FC ", "").replace("SK ", "").replace("SC ", "").replace("AC ", "").replace("AS ", "").replace("RC ", "").replace("KV ", "").replace("CF ", "").strip()
                if stripped != name:
                    team = _first_senior(_partition(session.query(Team).filter(
                        Team.name.ilike(f"%{stripped}%")
                    )))
                    if team:
                        return team.id

            # 6. Last resort — through the ONE resolution function.
            #
            # Stage 23. The steps above are this scraper's own lookups, and
            # their partition used `Team.league.notin_(national_leagues)`,
            # which is NULL-unsafe: `NULL NOT IN (...)` is NULL, so every
            # NULL-league row — including all of s5.10's merge survivors — was
            # invisible here. Rather than fix that filter in place and leave a
            # fourth regime, the create goes through resolve_team(), whose
            # FORMER-NAME step catches exactly the rows this path was
            # re-creating.
            from src.data.team_resolution import resolve_team
            country = league.split("/")[0].title() if "/" in league else ""
            team = resolve_team(session, name, league=league,
                                provider_id=apifootball_team_id,
                                country=country)
            if team.country is None and country:
                team.country = country
            session.commit()
            logger.info(f"Resolved team: {name} ({league}) -> {team.id}")
            return team.id

    def _find_match_id(self, home_id: int, away_id: int, match_dt: datetime) -> Optional[int]:
        """Find an existing match within a 2-day window. Returns match ID or None."""
        with self.db.get_session() as session:
            window = timedelta(days=1)
            match = session.query(Match).filter(
                Match.home_team_id == home_id,
                Match.away_team_id == away_id,
                Match.match_date >= match_dt - window,
                Match.match_date <= match_dt + window,
            ).order_by(Match.id).first()
            return match.id if match else None

    def _find_match_by_date_league(
        self,
        league: str,
        match_dt: datetime,
        home_name_api: str,
        away_name_api: str,
    ) -> Optional[int]:
        """Fallback fixture lookup by league + date + team name similarity.

        Used when team-ID matching fails (e.g. name mismatch created a different team
        record, or the fixture was created by Flashscore/FDO under a slightly different
        name). Only considers fixtures that don't already have an apifootball_id so we
        never hijack an already-linked row.
        """
        window = timedelta(hours=26)
        with self.db.get_session() as session:
            candidates = (
                session.query(Match)
                .filter(
                    Match.league == league,
                    Match.match_date >= match_dt - window,
                    Match.match_date <= match_dt + window,
                    Match.apifootball_id.is_(None),
                )
                .order_by(Match.id)
                .all()
            )
            from src.utils.team_names import team_names_similar
            for m in candidates:
                ht = session.get(Team, m.home_team_id)
                at = session.get(Team, m.away_team_id)
                if not ht or not at:
                    continue
                if team_names_similar(home_name_api, ht.name) and team_names_similar(
                    away_name_api, at.name
                ):
                    return m.id
        return None

    def _get_season(self, dt: datetime, league: str = None) -> str:
        """Determine the season string from a match date.

        International tournaments (WC, Euros, etc.) run in a single calendar
        year and API-Football uses that year as the season key — return "2026"
        not "2025/2026" for a June 2026 WC match.
        """
        from src.models.poisson_model import NATIONAL_TEAM_LEAGUES
        if league and league in NATIONAL_TEAM_LEAGUES:
            return str(dt.year)
        year = dt.year
        if dt.month >= 7:
            return f"{year}/{year + 1}"
        else:
            return f"{year - 1}/{year}"

    def _season_from_fixture(self, fix: dict, match_dt: datetime, league_key: str) -> str:
        """Return season string, preferring the API-provided season value."""
        api_season = fix.get("league", {}).get("season")
        if api_season is not None:
            # API-Football returns an integer season year for all competitions.
            # Use it directly — this is more reliable than deriving from date.
            return str(api_season)
        return self._get_season(match_dt, league=league_key)

    # ---- Odds fetching ----

    def _make_odds_semaphore(self, remaining_budget: int, n_fixtures: int) -> asyncio.Semaphore:
        # Serial (cap=1): API-Football free tier allows 10 req/min = 1 every 6 s.
        # Each request already sleeps 6 s after the response, so cap=1 guarantees
        # exactly one in-flight request at a time and eliminates HTTP 429 bursts.
        # cap=2 caused concurrent requests 2 s apart → both within a single 6 s
        # window → rate-limit errors on every run with ≥2 fixtures.
        capacity = max(1, min(1, remaining_budget, n_fixtures))
        return asyncio.Semaphore(capacity)

    async def _fetch_odds_guarded(self, sem, match_id: int, fixture_id: int, league: str) -> tuple:
        async with sem:
            if self._budget_used() >= self._daily_limit - self.BUDGET_RESERVE:
                logger.debug(f"Quota limit reached — skipping odds for fixture {fixture_id}")
                return (match_id, None, league)
            odds_data = await self._fetch_fixture_odds(fixture_id)
            return (match_id, odds_data, league)

    async def fetch_upcoming_odds(self):
        """Fetch real bookmaker odds for today's fixtures from API-Football.

        Only fetches odds for today's matches (CI pipeline runs daily).
        Prioritizes top leagues and respects daily request budget.
        """
        if not self.enabled:
            return 0

        # Dynamic budget: reserve room for the injury-scraper step that runs after us.
        # On Sat/Sun with 80+ fixtures this is much larger than the fixed BUDGET_ODDS=20.
        # injury_reserve = 1 request per fixture (fixture-level) + 10 team fallback, max 40.
        injury_reserve = min(40, self._today_fixture_count + 10)
        odds_budget = self._daily_limit - self._budget_used() - self.BUDGET_RESERVE - injury_reserve
        # Allow up to fixture_count odds requests (one per match), min is old fixed cap.
        odds_cap = max(self.BUDGET_ODDS, self._today_fixture_count)
        odds_budget = max(0, min(odds_budget, odds_cap))

        if odds_budget <= 0:
            logger.warning("No API budget remaining for odds fetching")
            return 0

        # Get today's fixtures that have an apifootball_id
        with self.db.get_session() as session:
            today_start = datetime.combine(date.today(), datetime.min.time())
            today_end = today_start + timedelta(days=1)
            upcoming = session.query(Match).filter(
                Match.is_fixture == True,
                Match.apifootball_id.isnot(None),
                Match.match_date >= today_start,
                Match.match_date < today_end,
            ).all()

            if not upcoming:
                logger.debug("No upcoming fixtures need odds")
                return 0

            # Don't spend odds budget on fixtures the agent already knows it
            # cannot analyze (zero-history minnows) — no analysis means the odds
            # are never used, and the saved requests fund the coverage backfill.
            # getattr: tests build the scraper via __new__, bypassing __init__.
            _skip_ids = getattr(self, "skip_analysis_match_ids", None) or set()
            if _skip_ids:
                skipped = [m for m in upcoming if m.id in _skip_ids]
                upcoming = [m for m in upcoming if m.id not in _skip_ids]
                if skipped:
                    logger.info(
                        f"Odds fetch: skipping {len(skipped)} unanalyzable fixture(s) "
                        f"(zero-coverage teams) — budget preserved for backfill"
                    )
            if not upcoming:
                logger.debug("No analyzable fixtures need odds")
                return 0

            # Build list of (match_id, apifootball_id, league) tuples
            fixture_list = [
                (m.id, m.apifootball_id, m.league or "")
                for m in upcoming
            ]

        # Count existing real (non-Flashscore) odds per fixture so we can
        # prioritise matches that have NO odds yet — critical when budget is
        # limited after multiple runs in the same day.
        with self.db.get_session() as session:
            from src.data.models import Odds
            odds_counts: dict = {}
            for mid, _afid, _lg in fixture_list:
                cnt = session.query(Odds).filter(
                    Odds.match_id == mid,
                    Odds.bookmaker != "Flashscore",
                ).count()
                odds_counts[mid] = cnt

        # Only fetch odds for configured leagues — skip lower divisions that
        # have apifootball_id but aren't in PRIORITY_LEAGUES (prevents
        # wasting budget on league-one/league-two/etc.)
        priority_set = set(PRIORITY_LEAGUES)
        fixture_list = [
            (mid, afid, lg) for mid, afid, lg in fixture_list
            if lg in priority_set
        ]

        if not fixture_list:
            logger.debug("No priority-league fixtures need odds")
            return 0

        # Sort: fixtures with fewest existing odds first, then by league priority
        def sort_key(item):
            mid, _afid, league = item
            existing = odds_counts.get(mid, 0)
            try:
                lp = PRIORITY_LEAGUES.index(league)
            except ValueError:
                lp = len(PRIORITY_LEAGUES)
            return (existing, lp)

        fixture_list.sort(key=sort_key)

        _ODDS_TIME_BUDGET_S = 600  # 10-minute hard cap on odds fetching

        sem = self._make_odds_semaphore(
            min(self.ODDS_CONCURRENCY, odds_budget), len(fixture_list)
        )

        _DISPATCH_DELAY_S = 2.0  # stagger task dispatch to prevent concurrent 429 bursts

        async def _rate_limited_gather():
            tasks = []
            for i, (match_id, fixture_id, league) in enumerate(fixture_list[:odds_budget]):
                if i > 0:
                    await asyncio.sleep(_DISPATCH_DELAY_S)
                tasks.append(
                    asyncio.create_task(
                        self._fetch_odds_guarded(sem, match_id, fixture_id, league)
                    )
                )
            return await asyncio.gather(*tasks, return_exceptions=True)

        _retries_before = getattr(self, "_rate_limit_retries", 0)
        try:
            results = await asyncio.wait_for(
                _rate_limited_gather(),
                timeout=_ODDS_TIME_BUDGET_S,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"Odds fetch time budget exhausted ({_ODDS_TIME_BUDGET_S // 60} min)"
            )
            results = []
        new_retries = getattr(self, "_rate_limit_retries", 0) - _retries_before
        if new_retries > 0:
            logger.warning(f"API-Football retries: {new_retries} (target: 0)")
        else:
            logger.debug("API-Football retries: 0 (target: 0)")

        fetched = 0
        for result in results:
            if isinstance(result, BaseException):
                logger.warning(f"Odds fetch error (fixture skipped): {result}")
                continue
            match_id, odds_data, league = result
            if odds_data:
                count = self._save_fixture_odds(match_id, odds_data)
                if count > 0:
                    fetched += 1
                    logger.debug(f"Saved {count} odds for match {match_id} ({league})")
                else:
                    logger.debug(
                        f"No top-bookmaker odds for match {match_id} ({league})"
                    )

        logger.info(f"Fetched odds for {fetched} upcoming fixtures ({self._requests_today} API requests used)")
        return fetched

    async def _fetch_fixture_odds(self, fixture_id: int) -> Optional[List]:
        """Fetch bookmaker odds for a specific fixture."""
        data = await self._api_get("/odds", {"fixture": fixture_id})
        if not data:
            return None
        return data.get("response", [])

    # Primary bookmakers (preferred). If none cover a fixture, fall back to
    # the secondary tier so minor leagues still get odds.
    _TOP_BOOKMAKERS = {"Bet365", "1xBet", "Pinnacle"}
    _FALLBACK_BOOKMAKERS = {"Unibet", "Betfair", "William Hill", "Bwin", "Betway"}

    def _save_fixture_odds(self, match_id: int, odds_response: list) -> int:
        """Parse API-Football odds response and save to database.

        Uses primary bookmakers first; falls back to secondary tier if the
        primary set produces zero odds for this fixture.

        Returns count of odds records created.
        """
        count = self._save_odds_from_set(match_id, odds_response, self._TOP_BOOKMAKERS)
        if count == 0:
            count = self._save_odds_from_set(match_id, odds_response, self._FALLBACK_BOOKMAKERS)
            if count > 0:
                logger.debug(f"Match {match_id}: primary bookmakers had no odds, saved {count} from fallback tier")
        return count

    def _save_odds_from_set(self, match_id: int, odds_response: list,
                            allowed_bookmakers: set) -> int:
        """Save odds for a fixture, filtered to the given bookmaker set."""
        count = 0

        with self.db.get_session() as session:
            # Preload all existing Odds rows for this match in one query instead
            # of one SELECT per row — reduces Neon roundtrips from N_rows to 1.
            existing_rows = session.query(Odds).filter_by(match_id=match_id).all()
            existing_index = {
                (r.bookmaker, r.market_type, r.selection): r
                for r in existing_rows
            }
            # Rows queued for the upsert in THIS pass, keyed the same way as
            # existing_index. Kept separate because the two need different
            # handling on a repeat hit: persisted rows are ORM objects, queued
            # rows are plain dicts.
            new_rows: list = []
            queued_index: dict = {}

            for entry in odds_response:
                bookmakers = entry.get("bookmakers", [])
                for bookie in bookmakers:
                    bookie_name = bookie.get("name", "Unknown")
                    if bookie_name not in allowed_bookmakers:
                        continue
                    bets = bookie.get("bets", [])

                    # Which source bet already wrote each (market_type, selection)
                    # for THIS bookmaker on THIS fixture. The odds table's unique
                    # index is (match_id, bookmaker, market_type, selection) and
                    # the upsert does DO UPDATE, so without this a second bet
                    # mapping to the same key silently replaces the first — which
                    # is exactly how "Home/Away" (a two-way market) destroyed the
                    # genuine 1X2 prices on 2,548 matches.
                    _written_by: dict = {}

                    for bet in bets:
                        bet_name = bet.get("name", "")
                        bet_mapping = BET_TYPE_MAP.get(bet_name)
                        if not bet_mapping:
                            if bet_name not in self._logged_unknown_bets:
                                logger.trace(f"[Odds] Skipping unsupported bet type: '{bet_name}'")
                                self._logged_unknown_bets.add(bet_name)
                            continue

                        market_type = bet_mapping["market_type"]
                        selection_map = bet_mapping["selections"]

                        # Structural guard: only a declared-authoritative bet may
                        # write a declared market type. See src/data/market_spec.py.
                        #
                        # Stage 18 option 4: when every declared leg is present,
                        # the SAME overround band the readers apply is applied
                        # here. Restricted to markets whose legs resolve without
                        # a line qualifier (1X2, btts) — over_under and
                        # team_goals need a line, which is only known per
                        # selection below, and the two-way trap is a 1X2 defect.
                        _prices = None
                        if market_type in ("1X2", "btts"):
                            _by_sel = {}
                            for _v in bet.get("values", []):
                                _s = selection_map.get(_v.get("value", ""))
                                if not _s:
                                    continue
                                try:
                                    _p = float(_v.get("odd", ""))
                                except (ValueError, TypeError):
                                    continue
                                if _p > 1.0:
                                    _by_sel[_s] = _p
                            _prices = _extract_legs(market_type, _by_sel)

                        _ok, _why = _validate_write(
                            market_type, bet_name, selection_map.values(),
                            prices=_prices)
                        if not _ok:
                            logger.error(
                                f"[Odds] REFUSING write for match {match_id} "
                                f"{bookie_name}: {_why}"
                            )
                            continue

                        for value in bet.get("values", []):
                            raw_selection = value.get("value", "")
                            odds_str = value.get("odd", "")

                            selection = selection_map.get(raw_selection)
                            if not selection:
                                continue

                            try:
                                odds_value = float(odds_str)
                            except (ValueError, TypeError):
                                continue

                            if odds_value <= 1.0:
                                continue

                            key = (bookie_name, market_type, selection)
                            now = datetime.now(timezone.utc).replace(tzinfo=None)

                            # Cross-bet collision guard. Two DIFFERENT source bets
                            # writing the same key means one is about to destroy
                            # the other's price. We cannot tell which is correct,
                            # so keep the first and refuse the second loudly —
                            # the alternative is what happened before: silent
                            # overwrite, discovered five months later.
                            _prev_bet = _written_by.get(key)
                            if _prev_bet is not None and _prev_bet != bet_name:
                                logger.error(
                                    f"[Odds] MARKET COLLISION on match {match_id} "
                                    f"{bookie_name} {market_type}/{selection}: bet "
                                    f"{bet_name!r} would overwrite the value already "
                                    f"written by {_prev_bet!r}. Keeping {_prev_bet!r}. "
                                    f"Check BET_TYPE_MAP — these are different markets."
                                )
                                continue
                            _written_by[key] = bet_name

                            # Stage 18 C1: append to the price PATH before the
                            # branching below, so an observation is recorded
                            # whether the row is new, updated or already queued
                            # — an update is precisely the observation that
                            # overwrite semantics used to destroy. Fails open.
                            _record_price(session, match_id=match_id,
                                          bookmaker=bookie_name,
                                          market_type=market_type,
                                          selection=selection,
                                          odds_value=odds_value, observed_at=now)

                            existing = existing_index.get(key)
                            if existing is not None:
                                # Already persisted → in-session ORM update.
                                # Update if odds changed; preserve opening_odds
                                if existing.odds_value != odds_value:
                                    if existing.opening_odds is None:
                                        existing.opening_odds = existing.odds_value
                                    existing.odds_value = odds_value
                                    existing.timestamp = now
                                continue

                            queued = queued_index.get(key)
                            if queued is not None:
                                # The API response lists this selection more
                                # than once (same bookmaker across repeated bet
                                # blocks). Update the row we already queued —
                                # NOT the index entry, which is why this branch
                                # exists at all. It also keeps `new_rows` free
                                # of duplicate conflict keys, which PostgreSQL
                                # rejects outright: "ON CONFLICT DO UPDATE
                                # command cannot affect row a second time".
                                if queued["odds_value"] != odds_value:
                                    queued["odds_value"] = odds_value
                                    queued["timestamp"] = now
                                    # opening_odds stays at first-seen, matching
                                    # the persisted-row branch above.
                                continue

                            # Not seen at all — but another writer may have
                            # inserted it since we read. A plain INSERT would
                            # raise a unique violation on
                            # ix_odds_match_bookie_market, and on PostgreSQL a
                            # constraint violation aborts the WHOLE transaction:
                            # not one lost odds row, every odds row for this
                            # fixture, plus a re-raise that kills the step.
                            # Upsert instead, so a concurrent writer costs
                            # nothing.
                            row = {
                                "match_id": match_id,
                                "bookmaker": bookie_name,
                                "market_type": market_type,
                                "selection": selection,
                                "odds_value": odds_value,
                                "opening_odds": odds_value,
                                "timestamp": now,
                                # Stage 18 C2 — only on INSERT. The ON CONFLICT
                                # clause below deliberately does not touch it,
                                # so first_seen_at stays first-seen.
                                "first_seen_at": now,
                            }
                            new_rows.append(row)
                            queued_index[key] = row
                            count += 1

            if new_rows:
                self._upsert_odds_rows(session, new_rows)
            session.commit()

        return count

    @staticmethod
    def _upsert_odds_rows(session, rows: list) -> None:
        """INSERT ... ON CONFLICT DO UPDATE against ix_odds_match_bookie_market.

        On conflict the row already exists, so behave exactly like the in-session
        update path above: refresh odds_value and timestamp, and keep the
        first-seen opening_odds — COALESCE falls back to the existing
        odds_value, mirroring `if existing.opening_odds is None`.
        """
        from sqlalchemy.dialects import postgresql, sqlite

        dialect = session.bind.dialect.name if session.bind is not None else ""
        insert = postgresql.insert if dialect == "postgresql" else sqlite.insert

        stmt = insert(Odds.__table__).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=["match_id", "bookmaker", "market_type", "selection"],
            set_={
                "odds_value": stmt.excluded.odds_value,
                "timestamp": stmt.excluded.timestamp,
                "opening_odds": func.coalesce(
                    Odds.__table__.c.opening_odds, Odds.__table__.c.odds_value
                ),
            },
        )
        session.execute(stmt)

    # ---- Historical data backfill ----

    async def backfill_competition_season(
        self, league_key: str, season: int
    ) -> tuple[int, int]:
        """Fetch all fixtures for a competition+season and upsert into DB.

        Unlike _fetch_fixtures_by_date(), this ignores _tracked_league_ids so
        that competition backfills (e.g. WC 2022) always run regardless of the
        current flashscore_leagues config.

        Returns (created, updated) counts.
        """
        league_id = LEAGUE_ID_MAP.get(league_key)
        if league_id is None:
            logger.warning(
                f"backfill_competition_season: unknown league key '{league_key}'"
            )
            return 0, 0

        data = await self._api_get("/fixtures", {"league": league_id, "season": season})
        if not data:
            return 0, 0

        fixtures = data.get("response", [])
        logger.info(
            f"API-Football backfill {league_key} {season}: {len(fixtures)} fixtures"
        )

        # Pre-load existing apifootball_id → match_id for all WC matches in DB.
        with self.db.get_session() as session:
            existing_rows = session.query(Match.id, Match.apifootball_id).filter(
                Match.league == league_key,
                Match.apifootball_id.isnot(None),
            ).all()
        _afid_to_match_id = {row.apifootball_id: row.id for row in existing_rows}

        created = 0
        updated = 0

        for fix in fixtures:
            fixture_id = fix.get("fixture", {}).get("id")
            home_name = fix.get("teams", {}).get("home", {}).get("name", "")
            away_name = fix.get("teams", {}).get("away", {}).get("name", "")
            home_api_id = fix.get("teams", {}).get("home", {}).get("id")
            away_api_id = fix.get("teams", {}).get("away", {}).get("id")
            match_ts = fix.get("fixture", {}).get("timestamp")
            status_short = fix.get("fixture", {}).get("status", {}).get("short", "")
            referee = fix.get("fixture", {}).get("referee") or ""
            round_name = fix.get("league", {}).get("round") or None

            if not home_name or not away_name or not match_ts:
                continue

            # Youth internationals (U17/U20/U21/U23) appear in the Friendlies
            # feed — irrelevant for senior WC models and a fuzzy-match hazard
            # ("Brazil U23" must never feed the senior Brazil row).
            if _YOUTH_TEAM_RE.search(home_name) or _YOUTH_TEAM_RE.search(away_name):
                continue

            match_dt = datetime.utcfromtimestamp(match_ts)
            goals = fix.get("goals", {})
            home_goals = goals.get("home")
            away_goals = goals.get("away")
            is_finished = status_short in ("FT", "AET", "PEN")
            is_fixture = status_short in ("NS", "TBD", "")
            venue_city = (fix.get("fixture", {}).get("venue") or {}).get("city") or ""

            score = fix.get("score", {})
            ht_home = score.get("halftime", {}).get("home")
            ht_away = score.get("halftime", {}).get("away")
            reg_home = score.get("fulltime", {}).get("home")
            reg_away = score.get("fulltime", {}).get("away")
            pen_home = score.get("penalty", {}).get("home")
            pen_away = score.get("penalty", {}).get("away")

            # Fast path: already in DB by apifootball_id.
            if fixture_id in _afid_to_match_id:
                match_id = _afid_to_match_id[fixture_id]
                if is_finished and home_goals is not None:
                    with self.db.get_session() as session:
                        match = session.get(Match, match_id)
                        if match and match.home_goals is None:
                            match.home_goals = home_goals
                            match.away_goals = away_goals
                            match.is_fixture = False
                            if ht_home is not None and match.ht_home_goals is None:
                                match.ht_home_goals = ht_home
                                match.ht_away_goals = ht_away
                            if reg_home is not None and match.regulation_home_goals is None:
                                match.regulation_home_goals = reg_home
                                match.regulation_away_goals = reg_away
                            if pen_home is not None and match.penalty_home_score is None:
                                match.penalty_home_score = pen_home
                                match.penalty_away_score = pen_away
                            session.commit()
                            updated += 1
                continue

            # Slow path: create/find teams and match.
            _fix_country = fix.get("league", {}).get("country")
            home_team_id = self._get_or_create_team_id(
                home_name, league_key, apifootball_team_id=home_api_id,
                country=_fix_country
            )
            away_team_id = self._get_or_create_team_id(
                away_name, league_key, apifootball_team_id=away_api_id,
                country=_fix_country
            )

            if home_team_id is None or away_team_id is None:
                # Stage 13 Part B — identity gate refused; fail closed.
                self._identity_refusals = getattr(self, "_identity_refusals", 0) + 1
                continue

            match_id = self._find_match_id(home_team_id, away_team_id, match_dt)
            if match_id is None:
                match_id = self._find_match_by_date_league(
                    league_key, match_dt, home_name, away_name
                )

            if match_id:
                with self.db.get_session() as session:
                    match = session.get(Match, match_id)
                    if match:
                        match.apifootball_id = fixture_id
                        if round_name and not match.round:
                            match.round = round_name
                        if referee and not match.referee:
                            match.referee = referee
                        if venue_city and not match.venue:
                            match.venue = venue_city
                        if is_finished and home_goals is not None and match.home_goals is None:
                            match.home_goals = home_goals
                            match.away_goals = away_goals
                            match.is_fixture = False
                            if ht_home is not None and match.ht_home_goals is None:
                                match.ht_home_goals = ht_home
                                match.ht_away_goals = ht_away
                            if reg_home is not None and match.regulation_home_goals is None:
                                match.regulation_home_goals = reg_home
                                match.regulation_away_goals = reg_away
                            if pen_home is not None and match.penalty_home_score is None:
                                match.penalty_home_score = pen_home
                                match.penalty_away_score = pen_away
                        session.commit()
                _afid_to_match_id[fixture_id] = match_id
                updated += 1
            else:
                with self.db.get_session() as session:
                    match = Match(
                        home_team_id=home_team_id,
                        away_team_id=away_team_id,
                        match_date=match_dt,
                        league=league_key,
                        season=self._season_from_fixture(fix, match_dt, league_key),
                        round=round_name,
                        is_fixture=is_fixture,
                        apifootball_id=fixture_id,
                        referee=referee or None,
                        venue=venue_city or None,
                    )
                    if is_finished and home_goals is not None:
                        match.home_goals = home_goals
                        match.away_goals = away_goals
                        match.is_fixture = False
                        if ht_home is not None:
                            match.ht_home_goals = ht_home
                            match.ht_away_goals = ht_away
                        if reg_home is not None:
                            match.regulation_home_goals = reg_home
                            match.regulation_away_goals = reg_away
                        if pen_home is not None:
                            match.penalty_home_score = pen_home
                            match.penalty_away_score = pen_away
                    session.add(match)
                    session.commit()
                created += 1

        logger.info(
            f"API-Football backfill {league_key} {season}: "
            f"{created} created, {updated} updated"
        )
        return created, updated

    async def backfill_team_history(self, min_matches: int = 10,
                                    seasons: Optional[List[int]] = None,
                                    max_budget: int = 30,
                                    min_remaining_budget: int = 25,
                                    target_team_ids: Optional[set] = None):
        """Fetch historical match data for low-coverage teams in the database.

        When target_team_ids is provided, only those teams are considered
        (used by targeted backfill for today's fixtures). Otherwise scans
        all teams with upcoming fixtures within 14 days.

        Args:
            min_matches: Skip teams with at least this many completed matches.
            seasons: API-Football season years to fetch. Defaults to [2022, 2023, 2024].
            max_budget: Maximum API requests to spend on backfill.
            min_remaining_budget: Skip backfill if fewer than this many requests
                remain. Callers that already reserved budget may pass 0.
            target_team_ids: When set, only backfill these team IDs.

        Priority: teams with the fewest matches are processed first.
        Each team × season costs 1 API request.
        """
        if seasons is None:
            seasons = [2022, 2023, 2024]

        # Guard: skip backfill if the remaining daily budget is too low.
        remaining = self.remaining_budget()
        if remaining < min_remaining_budget:
            logger.warning(
                f"API-Football backfill skipped: only {remaining} requests remaining "
                f"(threshold={min_remaining_budget}). Run again tomorrow for full backfill."
            )
            return

        if target_team_ids is not None:
            # Targeted mode: only backfill specific teams (e.g. today's low-coverage)
            team_ids = target_team_ids
        else:
            # Default mode: scan all teams with upcoming fixtures (14-day window)
            with self.db.get_session() as session:
                cutoff = datetime.combine(date.today(), datetime.min.time()) + timedelta(days=14)
                upcoming = session.query(Match).filter(
                    Match.is_fixture == True,
                    Match.match_date >= datetime.combine(date.today(), datetime.min.time()),
                    Match.match_date <= cutoff,
                ).all()

                team_ids = set()
                for m in upcoming:
                    team_ids.add(m.home_team_id)
                    team_ids.add(m.away_team_id)

        if not team_ids:
            return

        # Find teams with insufficient historical data
        from sqlalchemy import or_ as _or
        low_coverage = []
        with self.db.get_session() as session:
            for team_id in team_ids:
                count = session.query(Match).filter(
                    Match.is_fixture == False,
                    Match.home_goals.isnot(None),  # training-exclusion: NOT GATED (populates) - a complete row keeps repair possible later
                    _or(Match.home_team_id == team_id, Match.away_team_id == team_id),
                ).count()

                if count < min_matches:
                    team = session.get(Team, team_id)
                    if team:
                        low_coverage.append((
                            team_id,
                            team.apifootball_team_id,
                            team.name,
                            count,
                        ))

        if not low_coverage:
            logger.info("All fixture teams have sufficient historical data (>= %d matches)", min_matches)
            return

        # Sort by least data first so we prioritise the most data-starved teams
        low_coverage.sort(key=lambda x: x[3])
        logger.info(
            f"Historical backfill: {len(low_coverage)} low-coverage teams "
            f"(< {min_matches} matches): "
            + ", ".join(f"{n}({c})" for _, _, n, c in low_coverage[:5])
        )

        # Resolve missing API team IDs from linked fixtures before backfilling.
        # When a team was first created from a fixture fetch but the team ID wasn't
        # persisted (e.g. schema added later), we can recover it by re-fetching
        # the fixture and reading the home/away team IDs from the response.
        missing_api_id = [
            (tid, name, cnt) for tid, api_id, name, cnt in low_coverage if not api_id
        ]
        if missing_api_id:
            resolved = {}  # team_db_id -> api_team_id
            fixture_cache: dict = {}
            with self.db.get_session() as session:
                for tid, name, _ in missing_api_id:
                    fix_row = session.query(Match).filter(
                        _or(Match.home_team_id == tid, Match.away_team_id == tid),
                        Match.apifootball_id.isnot(None),
                        # ING-1 STEP 3. This path DERIVES PERSISTENT STATE from a
                        # match, so the exclusion gates it — it was the only one
                        # of fifteen consulting sites that did not.
                        #
                        # Without this the plausibility invariant is a detector
                        # wired to nothing: it marks a fixture, and the next run
                        # reads the same row and writes an identifier off it.
                        # Detection without enforcement is the shape this project
                        # has named four times in the odds path alone.
                        Match.training_exclusion_reason.is_(None),
                    ).order_by(Match.id).first()
                    if not fix_row:
                        continue
                    fix_api_id = fix_row.apifootball_id
                    is_home = fix_row.home_team_id == tid

                    if fix_api_id not in fixture_cache:
                        used = self._requests_today - (self._requests_today - len(fixture_cache))
                        if self._budget_used() >= self._daily_limit - self.BUDGET_RESERVE:
                            break
                        data = await self._api_get("/fixtures", {"id": fix_api_id})
                        fixture_cache[fix_api_id] = (
                            data.get("response", [])[0] if data and data.get("response") else None
                        )

                    fix_data = fixture_cache.get(fix_api_id)
                    if not fix_data:
                        continue

                    side_key = "home" if is_home else "away"
                    api_team_id_val = fix_data.get("teams", {}).get(side_key, {}).get("id")
                    if api_team_id_val:
                        resolved[tid] = api_team_id_val

            # Persist resolved IDs
            if resolved:
                with self.db.get_session() as session:
                    written, refused = [], []
                    for tid, api_id in resolved.items():
                        team = session.get(Team, tid)
                        if not team or team.apifootball_team_id:
                            continue
                        # ING-1 STEP 4. A PROVIDER ID IS AN IDENTITY CLAIM, AND
                        # TWO ROWS HOLDING ONE IS A CONTRADICTION BY
                        # CONSTRUCTION — the same impossibility argument that
                        # made branch 1 of the fixture key provable.
                        #
                        # This is the half the plausibility invariant CANNOT
                        # reach. `1531 Telstar 1963` has five fixtures, all of
                        # them legitimate Dutch league matches, so nothing marks
                        # them — and `1528 Telstar` already holds af=427. Left
                        # alone this path writes a CORRECT identifier onto a
                        # SECOND row, which is a collision rather than a wrong
                        # id, and no amount of verification would catch it
                        # because the id is right.
                        #
                        # MEASURED: of the 32 components merged on 2026-09-16,
                        # 8 had the DUPLICATE's id written by this path. Never
                        # both sides — so it completes collisions rather than
                        # creating them alone, and refusing is what breaks the
                        # completion.
                        #
                        # Refuse, say so, and leave the row unidentified. An
                        # unidentified row is a known, handled state; two rows
                        # sharing an identity is not.
                        holder = (session.query(Team)
                                  .filter(Team.apifootball_team_id == api_id,
                                          Team.id != tid)
                                  .order_by(Team.id).first())
                        if holder is not None:
                            refused.append((tid, api_id, holder.id))
                            logger.warning(
                                f"PROVIDER ID COLLISION REFUSED: team {tid} "
                                f"({team.name!r}) resolved to api id {api_id}, "
                                f"which team {holder.id} ({holder.name!r}) "
                                f"already holds. A provider id is an identity "
                                f"claim and two rows cannot hold one. Leaving "
                                f"{tid} unidentified — it is most likely a "
                                f"DUPLICATE of {holder.id} and needs a merge, "
                                f"not an id.")
                            continue
                        team.apifootball_team_id = api_id
                        written.append(tid)
                    session.commit()
                if written:
                    logger.info(f"Resolved API team IDs for {len(written)} teams: "
                                + ", ".join(str(i) for i in written))
                if refused:
                    logger.warning(
                        f"PROVIDER ID COLLISIONS REFUSED: {len(refused)} — "
                        "each is a probable duplicate row awaiting a merge.")

                # `resolved` is the PROPOSAL; `written` is what the database
                # accepted. The rebuild below feeds the backfill, so it must
                # read the second — otherwise a refused row is carried forward
                # as though it held an id it does not have, and the refusal
                # becomes invisible one line after being logged.
                _accepted = set(written)
                resolved = {t: a for t, a in resolved.items() if t in _accepted}

                # Rebuild low_coverage with resolved IDs
                low_coverage = [
                    (tid, resolved.get(api_id if api_id else tid, api_id), name, cnt)
                    if not api_id else (tid, api_id, name, cnt)
                    for tid, api_id, name, cnt in low_coverage
                ]
                # Re-read from DB to get updated api_team_id
                with self.db.get_session() as session:
                    low_coverage = []
                    for team_id in team_ids:
                        count = session.query(Match).filter(
                            Match.is_fixture == False,
                            Match.home_goals.isnot(None),  # training-exclusion: NOT GATED (populates) - a complete row keeps repair possible later
                            _or(Match.home_team_id == team_id, Match.away_team_id == team_id),
                        ).count()
                        if count < min_matches:
                            team = session.get(Team, team_id)
                            if team:
                                low_coverage.append((
                                    team_id, team.apifootball_team_id, team.name, count,
                                ))
                    low_coverage.sort(key=lambda x: x[3])

        # Second-pass: for teams still missing apifootball_team_id, try /teams?search=name.
        # This covers teams created via Flashscore/FDO that were never in an API-Football
        # fixture response. Once resolved, IDs are persisted so this cost is one-time per team.
        # Hard-capped at 10 searches/day to preserve odds budget.
        still_missing = [
            (tid, name, cnt) for tid, api_id, name, cnt in low_coverage if not api_id
        ]
        if still_missing:
            search_resolved = {}  # db_team_id -> apifootball_team_id
            # Override map for abbreviated DB names → full API-Football search terms
            _SEARCH_OVERRIDES = {
                "Oxford Utd": "Oxford United",
                "Atl. Madrid": "Atletico Madrid",
                "Ath Madrid": "Atletico Madrid",
                "Atl Madrid": "Atletico Madrid",
                "MK Dons": "Milton Keynes Dons",
                "Sheff Wed": "Sheffield Wednesday",
                "Sheffield Utd": "Sheffield United",
                "Nott'm Forest": "Nottingham Forest",
                "Man United": "Manchester United",
                "Man City": "Manchester City",
                "Sp Braga": "Sporting Braga",
                "West Brom": "West Bromwich",
                "Ein Frankfurt": "Eintracht Frankfurt",
                "M'gladbach": "Monchengladbach",
                "Ath Bilbao": "Athletic Bilbao",
                "Paris SG": "Paris Saint Germain",
            }
            for tid, name, cnt in still_missing[:10]:
                if self._budget_used() >= self._daily_limit - self.BUDGET_RESERVE:
                    break
                # Use override if available, otherwise sanitize the DB name
                import re as _re
                import unicodedata as _ud
                search_name = _SEARCH_OVERRIDES.get(name)
                if not search_name:
                    # Transliterate accented chars to ASCII (ç→c, ğ→g, ı→i, etc.)
                    search_name = _ud.normalize("NFKD", name).encode("ascii", "ignore").decode()
                    # Keep only alphanumeric and spaces
                    search_name = _re.sub(r"[^a-zA-Z0-9\s]", "", search_name).strip()
                    # Collapse multiple spaces
                    search_name = _re.sub(r"\s+", " ", search_name)
                if len(search_name) < 3:
                    logger.debug(f"Search name too short after sanitizing '{name}' → '{search_name}'")
                    continue
                data = await self._api_get("/teams", {"search": search_name})
                if not data:
                    continue
                teams_resp = data.get("response", [])
                if teams_resp:
                    api_team_id_val = teams_resp[0].get("team", {}).get("id")
                    if api_team_id_val:
                        search_resolved[tid] = api_team_id_val
            if search_resolved:
                with self.db.get_session() as session:
                    for tid, api_id in search_resolved.items():
                        team = session.get(Team, tid)
                        if team and not team.apifootball_team_id:
                            team.apifootball_team_id = api_id
                    session.commit()
                # Patch low_coverage tuples so the backfill loop can use the resolved IDs
                id_map = {tid: api_id for tid, api_id in search_resolved.items()}
                low_coverage = [
                    (tid, id_map.get(tid, api_id), name, cnt)
                    for tid, api_id, name, cnt in low_coverage
                ]
                resolved_names = [name for tid, name, _ in still_missing if tid in search_resolved]
                logger.info(
                    f"Resolved {len(search_resolved)} team IDs via /teams?search: "
                    + ", ".join(resolved_names)
                )

        requests_before = self._requests_today

        for team_id, api_team_id, team_name, current_count in low_coverage:
            used = self._requests_today - requests_before
            if used >= max_budget:
                logger.info(f"Backfill budget exhausted ({used} requests used)")
                break

            if not api_team_id:
                logger.debug(f"No API-Football team ID for {team_name} — skipping backfill")
                continue

            logger.info(f"Backfilling history for {team_name} ({current_count} matches currently)")

            # Newest season first, and STOP once the team has enough matches:
            # one season (~30 matches) usually clears min_matches, so fetching
            # all three seasons per team tripled the cost for no coverage gain
            # (48 low-coverage teams on 2026-07-09 vs ~8 team-seasons/day).
            team_saved = 0
            for season in sorted(seasons, reverse=True):
                if current_count + team_saved >= min_matches:
                    break
                used = self._requests_today - requests_before
                if used >= max_budget:
                    break

                data = await self._api_get("/fixtures", {
                    "team": api_team_id,
                    "season": season,
                    "status": "FT",
                })
                if not data:
                    continue

                fixtures = data.get("response", [])
                saved = 0

                for fix in fixtures:
                    league_id = fix.get("league", {}).get("id")
                    league_key = ID_TO_LEAGUE.get(league_id)
                    if not league_key:
                        # The team-history endpoint returns the team's FULL season
                        # including its domestic league. These used to be skipped,
                        # which discarded almost the entire history of qualifying-
                        # round minnows (Kairat's Kazakh league, Flora's Estonian
                        # league, ...) — the API request was paid but nothing was
                        # stored, so their coverage never improved. Store them
                        # under a derived per-country slug instead: they feed
                        # Poisson/Elo strengths and the coverage score, and can
                        # never produce picks (not in the configured league list).
                        _country = (fix.get("league", {}).get("country")
                                    or "unknown").strip().lower().replace(" ", "-")
                        league_key = f"other/{_country}"

                    home_name = fix.get("teams", {}).get("home", {}).get("name", "")
                    away_name = fix.get("teams", {}).get("away", {}).get("name", "")
                    home_api_id = fix.get("teams", {}).get("home", {}).get("id")
                    away_api_id = fix.get("teams", {}).get("away", {}).get("id")
                    match_ts = fix.get("fixture", {}).get("timestamp")
                    fixture_api_id = fix.get("fixture", {}).get("id")
                    ref = fix.get("fixture", {}).get("referee") or ""

                    if not home_name or not away_name or not match_ts:
                        continue
                    # Never ingest youth/age-group sides (U17-U23) — they pollute
                    # senior team history and are a fuzzy-match hazard.
                    if _YOUTH_TEAM_RE.search(home_name) or _YOUTH_TEAM_RE.search(away_name):
                        continue

                    goals = fix.get("goals", {})
                    home_goals = goals.get("home")
                    away_goals = goals.get("away")
                    if home_goals is None or away_goals is None:
                        continue

                    match_dt = datetime.utcfromtimestamp(match_ts)
                    _fix_country = fix.get("league", {}).get("country")
                    h_id = self._get_or_create_team_id(
                        home_name, league_key, apifootball_team_id=home_api_id,
                        country=_fix_country
                    )
                    a_id = self._get_or_create_team_id(
                        away_name, league_key, apifootball_team_id=away_api_id,
                        country=_fix_country
                    )

                    if h_id is None or a_id is None:
                        # Stage 13 Part B — identity gate refused; fail closed.
                        self._identity_refusals = getattr(
                            self, "_identity_refusals", 0) + 1
                        continue

                    if self._find_match_id(h_id, a_id, match_dt):
                        continue  # Already in DB

                    with self.db.get_session() as session:
                        match = Match(
                            home_team_id=h_id,
                            away_team_id=a_id,
                            match_date=match_dt,
                            league=league_key,
                            season=str(season),
                            is_fixture=False,
                            apifootball_id=fixture_api_id,
                            home_goals=home_goals,
                            away_goals=away_goals,
                            referee=ref or None,
                        )
                        session.add(match)
                        session.commit()
                        saved += 1

                if saved > 0:
                    team_saved += saved
                    logger.info(f"Saved {saved} historical matches for {team_name} (season {season})")

        total_used = self._requests_today - requests_before
        logger.info(f"Historical backfill complete ({total_used} API requests used)")

    # ---- League xG backfill ----

    async def fetch_league_xg(self, league_key: str, season: int = 2024,
                               max_fixtures: int = 30) -> int:
        """Fetch xG for completed fixtures in a specific league/season.

        Useful for bulk backfill. Returns count of matches updated.
        """
        league_id = LEAGUE_ID_MAP.get(league_key)
        if not league_id:
            logger.warning(f"No API-Football league ID for {league_key}")
            return 0

        data = await self._api_get("/fixtures", {
            "league": league_id,
            "season": season,
            "status": "FT",
        })
        if not data:
            return 0

        fixtures = data.get("response", [])
        updated = 0

        for fix in fixtures[:max_fixtures]:
            fixture_id = fix.get("fixture", {}).get("id")
            home_name = fix.get("teams", {}).get("home", {}).get("name", "")
            away_name = fix.get("teams", {}).get("away", {}).get("name", "")

            if not fixture_id or not home_name:
                continue

            # Find matching DB match
            home_team_id = self._get_or_create_team_id(home_name, league_key)
            away_team_id = self._get_or_create_team_id(away_name, league_key)

            match_ts = fix.get("fixture", {}).get("timestamp")
            match_dt = datetime.utcfromtimestamp(match_ts) if match_ts else None
            if not match_dt:
                continue

            match_id = self._find_match_id(home_team_id, away_team_id, match_dt)
            if match_id:
                # Check if xG is missing
                with self.db.get_session() as session:
                    m = session.get(Match, match_id)
                    needs_xg = m and m.home_xg is None

                if needs_xg:
                    with self.db.get_session() as session:
                        m = session.get(Match, match_id)
                        if m:
                            m.apifootball_id = fixture_id
                            session.commit()

                    stats = await self._fetch_fixture_stats(fixture_id)
                    if stats:
                        self._update_match_stats(match_id, stats)
                        updated += 1

            if self._requests_today >= self._daily_limit - 5:
                logger.warning("Approaching API limit, stopping league xG fetch")
                break

        logger.info(f"Updated xG for {updated} matches in {league_key}")
        return updated


def _safe_int(value) -> Optional[int]:
    """Safely convert a stat value to int."""
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _parse_pct(value) -> Optional[float]:
    """Parse a percentage string like '65%' to float 65.0."""
    if value is None:
        return None
    try:
        return float(str(value).replace("%", ""))
    except (ValueError, TypeError):
        return None
