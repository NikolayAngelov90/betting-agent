"""The README states the selection rule's values; this keeps them true.

README.md is the first thing a stranger reads on a public repository, and the
one it replaced described a system that no longer existed: a Claude pick
review, value betting on model edge, a 1.50 floor. The values a reader would
act on -- the selection mode, the price floor, the probability floor and the
blend weights -- are read here from BOTH files and compared, so a config
change that is not carried into the README fails the suite instead of going
stale silently.

Every comparison below sits beside a known-wrong control: the same comparator
run on a README with one value changed must report it.

No network, no database, no clock: two committed files are read.
"""
import pathlib
import re

import pytest
import yaml

# NOT `from tests.conftest import anchored`: conftest imports
# `src.data.odds_quota`, which makes this file capture-critical by the import
# graph and puts it in the gate -- where a stale README would stop a picks
# run. The same sentinel check is written inline below instead.

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
CONFIG = ROOT / "config" / "config.example.yaml"

SECTION = "## How picks are made now"

#: README table label -> config weight family.
TABLE_FAMILIES = {
    "home / draw / away": "1X2",
    "over / under": "over_under",
    "both teams to score": "btts",
    "team goals": "team_goals",
}
#: Column order of the README weight table.
TABLE_COLUMNS = ("market", "elo", "poisson")


def _section(text: str) -> str:
    start = text.index(SECTION)
    nxt = text.find("\n## ", start + len(SECTION))
    return text[start:] if nxt < 0 else text[start:nxt]


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _num(cell: str):
    cell = cell.strip()
    return None if cell in ("—", "-", "") else float(cell)


def mismatches(readme_text: str, cfg: dict) -> list:
    """Every disagreement between the README's stated rule and the config.

    Empty means they agree. A README that no longer states a value at all is a
    mismatch too: a value that cannot be found cannot be checked, and an
    unchecked value is how the previous README went stale.
    """
    out = []
    betting = cfg["betting"]
    mode = betting["selection_mode"]
    cv = betting["confident_value"]
    sec = _section(readme_text)

    # 1. The yaml block, compared whole.
    blocks = [b for b in re.findall(r"```yaml\n(.*?)```", sec, flags=re.S)
              if b.lstrip().startswith("betting:")]
    if len(blocks) != 1:
        out.append(f"expected ONE yaml block starting `betting:` in the "
                   f"section, found {len(blocks)}")
    else:
        stated = yaml.safe_load(blocks[0])["betting"]
        if stated.get("selection_mode") != mode:
            out.append(f"yaml selection_mode {stated.get('selection_mode')!r}"
                       f" != config {mode!r}")
        if stated.get("confident_value") != cv:
            out.append(f"yaml confident_value {stated.get('confident_value')!r}"
                       f" != config {cv!r}")

    # 2. The two floors as the prose states them.
    for label, pattern, want in (
            ("price floor", r"taken price is \*\*at least ([0-9.]+)\*\*",
             cv["min_price"]),
            ("p_min", r"blended probability is \*\*at least ([0-9.]+)\*\*",
             cv["p_min"])):
        found = re.findall(pattern, sec)
        if len(found) != 1:
            out.append(f"{label}: stated {len(found)} times in the prose, "
                       f"expected once")
        elif float(found[0]) != float(want):
            out.append(f"{label}: README {found[0]} != config {want}")

    # 3. The weight table, row by row.
    for label, family in TABLE_FAMILIES.items():
        # The table sits inside a numbered list item, so it is indented.
        rows = re.findall(rf"^[ \t]*\| {re.escape(label)} \|(.*)\|[ \t]*$",
                          sec, flags=re.M)
        if len(rows) != 1:
            out.append(f"weight table row {label!r}: found {len(rows)}")
            continue
        cells = [_num(c) for c in rows[0].split("|")]
        stated = {col: v for col, v in zip(TABLE_COLUMNS, cells)
                  if v is not None}
        want = {k: float(v) for k, v in cv["weights"][family].items()}
        if stated != want:
            out.append(f"weight row {label!r}: README {stated} != config "
                       f"{want}")

    # 4. The market's share as the prose summarises it.
    shares = [round(100 * float(w["market"]))
              for w in cv["weights"].values()]
    want_range = f"{min(shares)}–{max(shares)}%"
    if f"**{want_range}**" not in sec:
        out.append(f"market share range: README does not state "
                   f"**{want_range}**")

    # 5. The mode named in prose.
    if f"`{mode}`" not in readme_text:
        out.append(f"the README never names the mode `{mode}`")
    return out


def test_the_README_states_the_DEPLOYED_selection_values():
    # An empty list of problems is a claim only if the haystack is the README
    # that states the rule. `mismatches` also reports every value it cannot
    # find, so a section that vanished cannot read as agreement.
    text = README.read_text(encoding="utf-8")
    assert SECTION in text, f"README.md has no {SECTION!r} section"
    assert "```yaml\nbetting:" in text, "README.md states no rule block"
    problems = mismatches(text, _config())
    assert problems == [], "\n".join(problems)


def test_the_README_says_PAPER_and_NO_LIVE_WAGER_in_its_first_paragraph():
    text = README.read_text(encoding="utf-8")
    first = text.split("\n\n")[1]
    assert "paper trading mode" in first
    assert "no live" in first and "wager has ever been placed" in first
    assert _config()["betting"]["paper_trading_mode"] is True


# ── KNOWN-WRONG CONTROLS: the comparator must report each single change. ────

_EDITS = [
    ("min_price: 1.70", "min_price: 1.65", "yaml confident_value"),
    ("p_min: 0.54", "p_min: 0.56", "yaml confident_value"),
    ("selection_mode: confident_value", "selection_mode: standard",
     "yaml selection_mode"),
    ("taken price is **at least 1.70**", "taken price is **at least 1.65**",
     "price floor"),
    ("blended probability is **at least 0.54**",
     "blended probability is **at least 0.52**", "p_min"),
    ("| home / draw / away | 0.94 | 0.04 | 0.02 |",
     "| home / draw / away | 0.93 | 0.06 | 0.01 |", "weight row"),
    ("| team goals | 0.97 | — | 0.03 |", "| team goals | 0.97 | — | 0.00 |",
     "weight row"),
    ("**94–100%**", "**93–100%**", "market share range"),
    ("taken price is **at least 1.70**", "taken price is high enough",
     "price floor"),
]


@pytest.mark.parametrize("old, new, expect", _EDITS,
                         ids=[e[2] + ":" + e[1][:24] for e in _EDITS])
def test_KNOWN_WRONG_a_single_changed_value_is_REPORTED(old, new, expect):
    text = README.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"control is stale: {old!r} not found once"
    problems = mismatches(text.replace(old, new), _config())
    assert any(p.startswith(expect) for p in problems), problems


# ── WITHHELD FIGURES. 2026-11-15, the operator's decision. ─────────────────
#
# Two market-wide results were measured on API-Football and Flashscore data,
# whose terms do not permit publication. The README carries their arithmetic
# and a withholding note, never their figures, until the re-run registered in
# docs/findings-inventory.md section 5. A withholding that must be remembered
# is not a withholding, so it is checked here.

#: Figures from the band test, its correction and the cost measurement
#: (items 2 and 3, withheld 2026-11-15), then the log-loss comparisons and
#: the measured margin with everything derived from it (items 1 and 5,
#: withheld the same day). "0.94" alone is NOT listed: it is also the
#: deployed 1X2 market weight.
WITHHELD = ("52,737", "52737", "10,700", "8,830", "4,039", "−0.94", "-0.94",
            "0.94 points", "0.94-point", "−1.92", "-1.92", "6.40",
            "3.70 points", "3.70pp", "1.628",
            # item 1: log-loss deltas and the priced-match counts
            "0.0024", "0.0048", "1,035", "2,081", "4,001", "1,545",
            # item 5: the measured margin, the no-edge level, and the pick
            # counts and dates computed from that level
            "9.48", "0.0948", "53.7", "865 picks", "1,785", "2027-03-31",
            "2027-08-21")


def withheld_in(text: str) -> list:
    return [w for w in WITHHELD if w in text]


def test_no_WITHHELD_figure_is_in_the_README():
    text = README.read_text(encoding="utf-8")
    # the anchors: each withholding note is where its figures would be
    assert "**Its figures, and those of its correction, are withheld**" in text
    assert "**The figures are withheld**" in text
    assert "Its figures are\nwithheld because they are computed" in text
    assert "are **withheld**, because *m*" in text
    assert withheld_in(text) == []


@pytest.mark.parametrize("planted", [
    "**6.40% relative**", "52,737 price legs", "win 0.94 points less often",
    "(interval −1.92 to −0.02)",
    "(at 80% market: +0.0024 nats)", "home-win outcomes, n = 4,001",
    "wins 53.7% of the time", "the measured 9.48% margin",
    "after **865 picks, around 2027-03-31"])
def test_KNOWN_WRONG_a_WITHHELD_figure_put_back_is_FOUND(planted):
    text = README.read_text(encoding="utf-8") + "\n" + planted + "\n"
    assert withheld_in(text), f"{planted!r} was not detected"


def test_KNOWN_WRONG_a_CONFIG_change_not_carried_into_the_README_is_REPORTED():
    cfg = _config()
    cfg["betting"]["confident_value"]["min_price"] = 1.75
    problems = mismatches(README.read_text(encoding="utf-8"), cfg)
    assert any(p.startswith("price floor") for p in problems), problems
    assert any(p.startswith("yaml confident_value") for p in problems)


# ── STAGE 42 (2026-12-03): THE WORKFLOW TABLE, THE ENVIRONMENT TABLE, DATES. ──
#
# The README's pipeline and setup sections went stale the same way the rule
# section once did: a workflow moved to a dispatch, a capture was retired, a
# key was added, and the prose kept describing the old system. Each of the
# three is now read from its source and compared. Still no network and no
# database. The ONE clock read is in the `calendar`-marked test at the end,
# which runs in reminders.yml and can never gate a card.

import datetime as _dt

WORKFLOWS_DIR = ROOT / ".github" / "workflows"
WORKFLOWS_SECTION = "### Workflows"
SETUP_SECTION = "## Setup"
#: Workflow secrets that are GitHub's own, not this project's configuration.
GITHUB_OWN_SECRETS = {"GITHUB_TOKEN"}


def _subsection(text: str, heading: str) -> str:
    start = text.index(heading)
    level = heading.split(" ")[0]
    nxt = re.search(rf"\n#{{1,{len(level)}}} ", text[start + len(heading):])
    return text[start:] if nxt is None else \
        text[start:start + len(heading) + nxt.start()]


def _workflow_triggers() -> dict:
    """file name -> {"cron": set, "dispatch": bool, "push": bool,
    "after": set of upstream workflow names}, read from the YAML files."""
    out = {}
    for path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        on = doc.get(True, doc.get("on")) or {}   # YAML 1.1 reads `on` as True
        out[path.name] = {
            "cron": {c["cron"] for c in (on.get("schedule") or [])},
            "dispatch": "workflow_dispatch" in on,
            "push": "push" in on,
            "after": set((on.get("workflow_run") or {}).get("workflows", [])),
        }
    return out


def workflow_mismatches(readme_text: str, triggers: dict) -> list:
    """Every disagreement between the README's workflow table and the
    workflow files. A file with no row, or a row with no file, is one."""
    out = []
    sec = _subsection(readme_text, WORKFLOWS_SECTION)
    rows = {}
    for m in re.finditer(r"^\| \[`([\w.-]+\.yml)`\]\(\.github/workflows/"
                         r"([\w.-]+\.yml)\) \| ([^|]*) \|", sec, flags=re.M):
        if m.group(1) != m.group(2):
            out.append(f"workflow row {m.group(1)!r} links {m.group(2)!r}")
        if m.group(1) in rows:
            out.append(f"workflow row {m.group(1)!r} appears twice")
        rows[m.group(1)] = m.group(3)
    for name in sorted(set(triggers) - set(rows)):
        out.append(f"workflow {name!r} has no README row")
    for name in sorted(set(rows) - set(triggers)):
        out.append(f"workflow row {name!r} names a file that does not exist")
    for name in sorted(set(rows) & set(triggers)):
        cell, want = rows[name], triggers[name]
        stated_cron = set(re.findall(r"`([^`]+)`", cell))
        if stated_cron != want["cron"]:
            out.append(f"workflow {name!r} cron: README {sorted(stated_cron)}"
                       f" != file {sorted(want['cron'])}")
        if ("manual" in cell) != want["dispatch"]:
            out.append(f"workflow {name!r} manual trigger: README "
                       f"{'manual' in cell} != file {want['dispatch']}")
        if ("push" in cell) != want["push"]:
            out.append(f"workflow {name!r} push trigger: README "
                       f"{'push' in cell} != file {want['push']}")
        if ("after " in cell) != bool(want["after"]):
            out.append(f"workflow {name!r} workflow_run trigger: README "
                       f"{'after ' in cell} != file {bool(want['after'])}")
        for upstream in sorted(want["after"]):
            if upstream not in cell:
                out.append(f"workflow {name!r} runs after {upstream!r}, "
                           f"which the README does not name")
    return out


#: How the code reads an environment variable by name.
_ENV_READ = re.compile(r"""(?:environ\.get|getenv|environ\[)\(?\s*["']"""
                       r"""([A-Z][A-Z0-9_]+)["']""")


def env_names_read() -> set:
    """Every environment variable name src/ and scripts/ read, including the
    config overrides in src/utils/config.py. Read as TEXT, never imported:
    importing `src` would put this file on the capture path's import graph."""
    names = set()
    for top in ("src", "scripts"):
        for path in (ROOT / top).rglob("*.py"):
            names |= set(_ENV_READ.findall(path.read_text(encoding="utf-8")))
    cfg_src = (ROOT / "src" / "utils" / "config.py").read_text(encoding="utf-8")
    block = cfg_src[cfg_src.index("_ENV_OVERRIDES"):]
    block = block[:block.index("}")]
    names |= set(re.findall(r""":\s*["']([A-Z][A-Z0-9_]+)["']""", block))
    return names


def workflow_secrets() -> set:
    names = set()
    for path in WORKFLOWS_DIR.glob("*.yml"):
        names |= set(re.findall(r"secrets\.([A-Z][A-Z0-9_]+)",
                                path.read_text(encoding="utf-8")))
    return names - GITHUB_OWN_SECRETS


def env_mismatches(readme_text: str, read: set, secrets: set) -> list:
    sec = _subsection(readme_text, SETUP_SECTION)
    stated = re.findall(r"^\| `([A-Z][A-Z0-9_]+)` \|", sec, flags=re.M)
    out = []
    if len(stated) != len(set(stated)):
        out.append("environment table lists a name twice")
    for name in sorted(set(stated) - read):
        out.append(f"environment table names {name!r}, which no code reads")
    for name in sorted(secrets - set(stated)):
        out.append(f"workflow secret {name!r} is missing from the "
                   f"environment table")
    return out


def test_the_README_WORKFLOW_TABLE_matches_the_workflow_files():
    text = README.read_text(encoding="utf-8")
    triggers = _workflow_triggers()
    # the anchor: there ARE workflows, and the table names the main one
    assert "daily-picks.yml" in triggers
    assert "[`daily-picks.yml`](.github/workflows/daily-picks.yml)" in text
    problems = workflow_mismatches(text, triggers)
    assert problems == [], "\n".join(problems)


def test_the_README_ENVIRONMENT_TABLE_matches_what_the_code_reads():
    text = README.read_text(encoding="utf-8")
    read, secrets = env_names_read(), workflow_secrets()
    # the anchors: both haystacks are populated
    assert "DATABASE_URL" in read and "TELEGRAM_CHAT_ID" in read
    assert "ODDS_API_KEY" in secrets
    problems = env_mismatches(text, read, secrets)
    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize("old, new, expect", [
    ("schedule `23 10 * * *`; manual", "schedule `23 11 * * *`; manual",
     "workflow 'paper-trading-report.yml' cron"),
    ("| manual | a read-only probe", "| on request | a read-only probe",
     "workflow 'fixture-horizon-probe.yml' manual"),
    ("push to main touching", "commit to main touching",
     "workflow 'gate-clock-purity.yml' push"),
    ("after Daily Betting Picks, Closing Line Capture, Paper Trading Report",
     "after Daily Betting Picks, Paper Trading Report",
     "workflow 'ci-audit.yml' runs after 'Closing Line Capture'"),
    ("[`closing-lines.yml`](.github/workflows/closing-lines.yml)",
     "[`closing-line.yml`](.github/workflows/closing-line.yml)",
     "workflow 'closing-lines.yml' has no README row"),
])
def test_KNOWN_WRONG_a_changed_WORKFLOW_row_is_REPORTED(old, new, expect):
    text = README.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"control is stale: {old!r} not found once"
    problems = workflow_mismatches(text.replace(old, new), _workflow_triggers())
    assert any(p.startswith(expect) for p in problems), problems


@pytest.mark.parametrize("old, new, expect", [
    ("| `ODDS_PAPI_KEY` |", "| `ODDS_PAPI_KEYS` |", "environment table names"),
    ("| `ODDS_PAPI_KEY` | OddsPapi, the daily pull before the picks; without it nine leagues are unpriced |\n", "",
     "workflow secret 'ODDS_PAPI_KEY' is missing"),
])
def test_KNOWN_WRONG_a_changed_ENVIRONMENT_row_is_REPORTED(old, new, expect):
    text = README.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert text.count(old) == 1, f"control is stale: {old!r} not found once"
    problems = env_mismatches(text.replace(old, new), env_names_read(),
                              workflow_secrets())
    assert any(p.startswith(expect) for p in problems), problems


# ── DATES: ISO, and none later than the README's own as-of date. ──────────

AS_OF = re.compile(r"as of: (\d{4}-\d{2}-\d{2})\.")
ISO_DATE = re.compile(r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\d-])")
#: A date may lie ahead of the as-of date only where the README says it is
#: DUE. Listed by hand so each one is a decision, not a pattern.
DUE_DATES = {"2026-12-09"}
_MONTHS = ("January|February|March|April|May|June|July|August|September|"
           "October|November|December")
NON_ISO = (
    re.compile(rf"\b\d{{1,2}} (?:{_MONTHS}) \d{{4}}\b"),          # 3 March 2026
    re.compile(rf"\b(?:{_MONTHS}) \d{{1,2}},? \d{{4}}\b"),        # March 3, 2026
    re.compile(r"(?<![\d.:-])\d{2}-\d{2}(?![\d:-])"),            # a bare MM-DD
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),                   # 03/12/2026
)


def date_problems(readme_text: str) -> list:
    out = []
    m = AS_OF.search(readme_text)
    if not m:
        return ["the README states no `as of: YYYY-MM-DD.` date"]
    as_of = _dt.date.fromisoformat(m.group(1))
    stripped = ISO_DATE.sub("", readme_text)
    for pat in NON_ISO:
        for hit in pat.findall(stripped):
            out.append(f"non-ISO date {hit!r}")
    for y, mo, d in ISO_DATE.findall(readme_text):
        iso = f"{y}-{mo}-{d}"
        try:
            day = _dt.date.fromisoformat(iso)
        except ValueError:
            out.append(f"{iso!r} is not a real date")
            continue
        if day > as_of and not (iso in DUE_DATES and f"due {iso}"
                                in readme_text):
            out.append(f"{iso} is later than the as-of date {as_of}")
    return out


def test_every_README_date_is_ISO_and_not_after_its_AS_OF_date():
    text = README.read_text(encoding="utf-8")
    assert AS_OF.search(text), "the anchor: the as-of line is missing"
    assert len(ISO_DATE.findall(text)) > 20, "the anchor: dates were found"
    problems = date_problems(text)
    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize("planted, expect", [
    ("measured on 3 December 2026", "non-ISO date"),
    ("from 2026-11-15 to 11-29", "non-ISO date"),
    ("measured 2027-01-05", "2027-01-05 is later"),
    ("measured 2026-02-30", "'2026-02-30' is not a real date"),
])
def test_KNOWN_WRONG_a_bad_README_date_is_REPORTED(planted, expect):
    text = README.read_text(encoding="utf-8") + "\n" + planted + "\n"
    assert any(p.startswith(expect) for p in date_problems(text)), planted


@pytest.mark.calendar
def test_the_README_AS_OF_date_is_not_in_the_FUTURE():
    """The one clock read. `calendar`: it runs in reminders.yml, never in the
    gate. Its verdict can only move from fail to pass as days go by."""
    m = AS_OF.search(README.read_text(encoding="utf-8"))
    assert m, "the anchor: the as-of line is missing"
    assert _dt.date.fromisoformat(m.group(1)) <= _dt.date.today()


# ── STAGE 43 (2026-12-03): EVERY SETUP COMMAND NAMES SOMETHING THAT EXISTS. ──
#
# The README told a reader to download nltk's `vader_lexicon` for weeks after
# nothing imported nltk; the workflow did the same before every card. A setup
# step that names a package must name one requirements.txt installs, or a
# module of this repository.

#: Modules every Python install has, or the tools the commands themselves run.
_ALWAYS_PRESENT = {"venv", "pip"}


def _requirement_names() -> set:
    out = set()
    for line in (ROOT / "requirements.txt").read_text(
            encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        m = re.match(r"([A-Za-z0-9_.-]+)", line)
        if m:
            out.add(re.sub(r"[-_.]+", "-", m.group(1)).lower())
    return out


def setup_mismatches(readme_text: str) -> list:
    sec = _subsection(readme_text, SETUP_SECTION)
    blocks = re.findall(r"```bash\n(.*?)```", sec, flags=re.S)
    reqs = _requirement_names()
    out = []
    named = []
    for b in blocks:
        named += re.findall(r"python -m ([A-Za-z_][\w.]*)", b)
        named += re.findall(r"""python -c ["']import ([A-Za-z_]\w*)""", b)
    for mod in named:
        root = mod.split(".")[0]
        if root in _ALWAYS_PRESENT:
            continue
        if root in ("src", "scripts"):
            if not (ROOT / pathlib.Path(*mod.split("."))).with_suffix(
                    ".py").exists():
                out.append(f"setup runs {mod!r}, which is not in the repo")
            continue
        if re.sub(r"[-_.]+", "-", root).lower() not in reqs:
            out.append(f"setup runs {root!r}, which requirements.txt does "
                       f"not install")
    return out


def test_every_README_SETUP_command_names_an_installed_package_or_repo_module():
    text = README.read_text(encoding="utf-8")
    # the anchors: the setup block is there and names a package and a module
    assert "python -m camoufox fetch" in text
    assert "python -m src.agent.betting_agent --update" in text
    problems = setup_mismatches(text)
    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize("old, new, expect", [
    ("python -m camoufox fetch\n",
     "python -m camoufox fetch\n"
     "python -c \"import nltk; nltk.download('vader_lexicon')\"\n",
     "setup runs 'nltk'"),
    ("python -m scripts.gate_clock_purity ", "python -m scripts.gate_purity ",
     "setup runs 'scripts.gate_purity'"),
])
def test_KNOWN_WRONG_a_stale_SETUP_command_is_REPORTED(old, new, expect):
    text = README.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert text.count(old) == 1, f"control is stale: {old!r} not found once"
    problems = setup_mismatches(text.replace(old, new))
    assert any(p.startswith(expect) for p in problems), problems
