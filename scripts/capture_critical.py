"""Which tests may stop price capture — derived, not chosen. 2026-10-28.

> **Four cards lost. Three of the four were clock-dependent tests that say
> nothing about capture correctness.**

THE GATE'S DIRECTION IS INVERTED HERE. `Run tests` gated EVERY test and
excluded two markers by hand (`not calendar and not live`), so each new test
gated price capture by default and had to be opted OUT. That default has been
wrong four times:

    2026-10-09  the empty-card suppression's expiry + three quota tests that
                inherited the H1 allocator's first active day   -> 1 card
    2026-10-13  a rolling-window assertion over a live `gh run list`
                                                                -> 6 cards
    2026-10-21  a COUNT asserted against `finding_register.evaluate`, whose
                predicate reads an untracked path                -> 1 card
    2026-10-27  a frozen `NOW` fixture asserted against `mf.main()`, which
                reads the clock with no seam                     -> 1 card

NONE of the four says anything about whether capture writes correct rows. All
four could stop it.

So gating becomes OPT-IN: a test gates capture only if it is capture-critical.
Everything else runs in the non-gating step, reddens the run, and cannot stop
`--update`, `--settle` or `--picks`.

AND THE SET IS DERIVED FROM THE IMPORT GRAPH, NOT LISTED BY HAND. A hand list
is the `LIVE_NAMES` shape: 16 seamless clock readers in `scripts/` and 0 of
them registered, because a list is a remedy someone must remember. The
criterion below is mechanical, and `CAPTURE_PATH` is the only judgement in it.

WHAT THIS DOES NOT DO. It does not close `UNCOVERABLE`'s clock-reader gap —
"a reader nobody registered is invisible" is still true and the enumeration
stays. It makes that gap HARMLESS rather than fixed: an unregistered clock
reader can still make a test flap, but unless that test is capture-critical
the flap can no longer reach `--update`. Routed around, not closed, and the
difference matters because a capture-critical test with an unregistered clock
reader is still exactly as dangerous as before.
"""

from __future__ import annotations

import argparse
import ast
import os
import pathlib
import sys
from typing import Dict, List, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: ── THE CRITERION, AND IT IS THE ONLY JUDGEMENT HERE ─────────────────────
#:
#: A test is CAPTURE-CRITICAL if it imports, directly or through another test
#: helper, any module on the path that WRITES a captured row. Each entry below
#: is a module `--update` traverses between asking a provider and committing a
#: row, and each is here because a defect in it corrupts or loses data that
#: never backfills:
#:
#:   the scrapers      ask the providers and parse the answers
#:   team_resolution   the identity gate. A wrong club writes a real price
#:                     onto the wrong fixture, and the h2h/Home corruption
#:                     (28 matches, 13 picks) came through here
#:   fixture_identity  the same question for fixtures: a duplicate fixture is
#:                     two rows that disagree
#:   fixture_plausibility  rejects a fixture whose shape cannot be real
#:   market_spec       which selections a market may hold. The
#:                     "Home/Away" two-way trap corrupted 2,486 matches
#:   odds_quota        the budget claim. Over-spend is silent until the pool
#:                     is dry and the card goes unpriced
#:   api_budget        its ledger
#:   database          the write path itself
#:   models            the schema those writes go through
#:   price_history     the odds/odds_snapshots write path
#:
#: DELIBERATELY ABSENT, and each absence is a decision: the models
#: (`src/models/**`), the feature engineer, the reporting layer and the
#: evaluation harness. A defect in any of them produces a WRONG PICK, which is
#: recoverable — the row is still there and the pick can be re-made — whereas
#: a lost or corrupted odds row never backfills. The gate exists for the
#: irrecoverable half.
CAPTURE_PATH: Tuple[str, ...] = (
    "src.scrapers",
    "src.data.team_resolution",
    "src.data.fixture_identity",
    "src.data.fixture_plausibility",
    "src.data.market_spec",
    "src.data.odds_quota",
    "src.data.api_budget",
    "src.data.database",
    "src.data.models",
    "src.data.price_history",
)

#: ── THE CARD PATH, GATED BY NODE ID. Stage 41, 2026-12-02. ─────────────
#:
#: The import-graph criterion above selects tests that reach the WRITE path.
#: It cannot see a test that reaches the CARD path through a workflow script
#: or a pure module outside `CAPTURE_PATH` -- and until Stage 40 several such
#: tests sat in the gate only because `tests/conftest.py` imported
#: `src.data.odds_quota` (the deleted H1 fixture) and the one-hop helper rule
#: counted conftest. When that import went, 161 tests left the gate.
#:
#: The Stage 41 audit read all 14 reclassified files against the operator's
#: card-path list and put back, BY NODE ID, every test that exercises it.
#: Each entry is `file::test_function` (all its parametrisations) -> reason.
GATE_BY_NODE: Dict[str, str] = {
    # DST handling of the card, the 10:30 run and the deadline floors
    **{f"test_dst_transition.py::{t}": "DST: the card's clock, the crons "
       "and the 12:30/12:00 deadline floors across the Sofia transition"
       for t in (
           "test_the_TRANSITION_DATE_and_DIRECTION_are_what_this_file_assumes",
           "test_the_ABBREVIATION_changes_too_which_is_what_a_LITERAL_label_misses",
           "test_the_TELEGRAM_CARD_derives_its_offset_and_names_its_clock",
           "test_the_CARD_formats_the_same_instant_differently_on_each_side",
           "test_the_IN_TZ_helpers_were_ALREADY_DERIVING_and_still_are",
           "test_the_CRONS_DO_NOT_MOVE_but_their_LOCAL_MEANING_SHIFTS_an_hour",
           "test_the_WEEKDAY_MINIMUM_is_the_SAME_LOCAL_TIME_on_both_sides",
           "test_the_DEADLINE_FLOOR_IS_NOW_LOCALISED_and_the_RETIRED_PAIR_is_kept",
           "test_the_WEEKEND_floor_is_now_the_EARLIER_one_on_BOTH_sides",
           "test_the_OFFSET_HELPER_RAISES_rather_than_guessing")},
    # the run's red/green: the SHIPPED colour-decision script in daily-picks
    **{f"test_calendar_separation.py::{t}": "red/green: executes the "
       "daily-picks colour-decision script, which decides the run's colour"
       for t in (
           "test_DIRECTION_1_the_reminders_CANNOT_gate_capture",
           "test_DIRECTION_2_the_correctness_suite_STILL_gates_capture",
           "test_POSITIVE_CONTROL_capture_OK_now_exits_0_and_SAYS_NOTHING",
           "test_the_control_in_the_OTHER_direction_a_clean_run_stays_silent",
           "test_a_CAPTURE_failure_still_alerts_after_the_WORKFLOW_SPLIT",
           "test_a_CAPTURE_failure_is_reported_ON_ITS_OWN_TERMS",
           "test_a_REMINDER_CANNOT_REDDEN_daily_picks",
           "test_KNOWN_WRONG_todays_reminder_reddens_REMINDERS_and_NOT_daily_picks")},
    # the reference that decides whether NO_FIXTURES is green
    **{f"test_coverage_residual.py::{t}": "red/green: the football-data.org "
       "reference's states (reference_earliest), which confirm or refuse an "
       "empty day"
       for t in (
           "test_KNOWN_WRONG_the_2027_04_02_response_VERBATIM_gives_NO_FIXTURE",
           "test_the_PROVIDER_ECHOES_THE_REQUEST_and_date_is_a_TWO_DAY_WINDOW",
           "test_an_ECHO_THAT_DISAGREES_is_a_FAILED_FETCH_not_an_answer",
           "test_FOUR_STATES_where_there_are_FOUR_FACTS",
           "test_the_states_are_ENUMERATED_and_all_five_are_reachable")},
    # ML model loading on the picks path (the shadow rule's ensemble)
    **{f"test_model_integrity_observable.py::{t}": "the shadow rule: the ML "
       "models the picks run loads, and what an integrity failure does"
       for t in (
           "test_POSITIVE_CONTROL_corrupted_bytes_alert_with_the_right_content",
           "test_NEGATIVE_CONTROL_an_intact_model_is_SILENT",
           "test_a_MISSING_signature_alerts_and_STILL_LOADS")},
    "test_contamination_and_margin.py::test_the_fingerprint_SEPARATES_the_three_things_that_define_a_population":
        "pick_runs/picks: the fingerprint stamped as model_version on both",
    "test_duration_profile_and_reach.py::test_the_INJURY_PRODUCER_and_the_CARD_LINE_are_DELETED":
        "the card formatter: no line may report injury data nothing produces",
    # Stage 47 (2026-12-03): a models-cache miss cannot change the live card.
    # The file reaches the card path through betting_agent, which the import
    # graph does not follow, so it is gated here by name.
    **{f"test_models_cache_miss.py::{t}": "live confident_value selection "
       "and the picks run's degraded-ML notice under a models-cache miss"
       for t in (
           "test_the_LIVE_picks_are_IDENTICAL_with_and_without_the_ML_models",
           "test_CONTROL_the_ML_vote_DOES_reach_the_descriptive_agreement_field",
           "test_the_DEGRADED_notice_names_each_absent_model",
           "test_the_PICKS_run_states_the_notice_before_it_evaluates",
           # Stage 48 (2026-12-04): the card formatter never shows the ML vote.
           "test_the_ML_vote_reaches_NO_client_facing_text")},
    # Stage 51 step 3 (2026-12-09): THE SECTION 9 GUARD. No client text, and
    # no line of the public picks log, may carry an OddsPapi-sourced value.
    # It ships with the integration and it gates; the reporting layer is
    # outside the import-graph path, so it is gated here by name.
    **{f"test_oddspapi_client_text_guard.py::{t}": "section 9: the card, the "
       "settlement, the no-picks line and the public log carry no "
       "OddsPapi-sourced value"
       for t in (
           "test_the_CARD_shows_the_FLOOR_and_no_OddsPapi_value",
           "test_CONTROL_the_same_pick_from_The_Odds_API_DOES_show_the_plant",
           "test_the_PICKS_STEP_S_CONSOLE_shows_no_OddsPapi_value",
           "test_the_picks_step_prints_no_price_OUTSIDE_the_masked_lines",
           "test_a_RESENT_card_keeps_the_pick_s_source",
           "test_the_SETTLEMENT_shows_no_OddsPapi_value_anywhere",
           "test_CONTROL_the_SETTLEMENT_shows_the_plant_for_a_The_Odds_API_pick",
           "test_the_LATE_RESULTS_section_shows_no_OddsPapi_value",
           "test_the_OVERALL_RECORD_counts_internal_picks_apart_with_no_price",
           "test_the_OVERALL_RECORD_query_EXCLUDES_internal_picks_from_its_prices",
           "test_the_NO_PICKS_line_carries_no_price",
           "test_every_client_PRICE_rendering_is_behind_the_internal_check",
           "test_the_PUBLIC_paper_report_leaves_internal_picks_OUT")},
}


def gated_by_node(nodeid: str) -> bool:
    """Whether a collected node id (`tests/x.py::name[param]` or `x.py::...`)
    is on the card path by registration. Parametrisations inherit."""
    base = nodeid.replace("\\", "/").split("/")[-1].split("[", 1)[0]
    return base in GATE_BY_NODE


#: The marker a capture-critical test carries, and the COMPLETE `-m`
#: expressions the three workflows run.
#:
#: `GATING_EXPR` WAS `MARKER` ALONE, and that was a real defect for the few
#: minutes it existed: importing it into the controls widened the gating
#: selection from 1,641 to 1,663 and pulled `calendar`-marked tests back in —
#: including `test_the_suppression_has_EXPIRED`, the one that cost the
#: 2026-10-09 card. The marker exclusions are PART of the gate, not a detail
#: the caller adds, and leaving them to the caller is how two call sites come
#: to disagree.
MARKER = "capture_critical"
GATING_EXPR = f"{MARKER} and not calendar and not live"
NON_GATING_EXPR = f"not {MARKER} and not calendar and not live"

TESTS = pathlib.Path("tests")


def _modules_imported(tree: ast.AST) -> Set[str]:
    out: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                out.add(a.name)
        elif isinstance(n, ast.ImportFrom):
            if n.module:
                out.add(n.module)
                for a in n.names:
                    out.add(f"{n.module}.{a.name}")
    return out


def _on_capture_path(mods: Set[str]) -> Set[str]:
    hit = set()
    for m in mods:
        for p in CAPTURE_PATH:
            if m == p or m.startswith(p + "."):
                hit.add(p)
    return hit


#: Helper modules that are infrastructure, never a reach into the code.
NOT_A_HOP = ("conftest",)


def classify(paths=None, helper_sources=None) -> Dict[str, Dict]:
    """`{test_file: {"critical": bool, "via": [...], "helpers": [...]}}`.

    TRANSITIVE THROUGH TEST HELPERS ONLY, one hop. A test importing
    `tests.h1_synthetic`, which imports `src.data.models`, is capture-critical
    — the helper is how the test reaches the write path. It is NOT transitive
    through `src.` itself: almost everything in `src/` reaches `models`
    eventually, and a criterion that selects everything is the default this
    exists to replace.
    """
    files = sorted(paths or TESTS.glob("test_*.py"))
    helpers: Dict[str, Set[str]] = {}
    sources = helper_sources if helper_sources is not None else {
        h.stem: h.read_text(encoding="utf-8")
        for h in sorted(TESTS.glob("*.py"))
        if not h.name.startswith("test_")}
    for stem, text in sources.items():
        # CONFTEST IS NEVER A HOP. Stage 41, 2026-12-02. It is pytest's
        # infrastructure: a test that imports `tests.conftest` for a helper
        # (`anchored`, `capture_loguru`) does not exercise whatever conftest's
        # FIXTURES import. Counting it made gate membership a side effect of
        # one fixture: the H1 fixture's `odds_quota` import held 161 tests in
        # the gate until it was deleted. Membership is what a test exercises.
        if stem in NOT_A_HOP:
            continue
        try:
            helpers[f"tests.{stem}"] = _modules_imported(ast.parse(text))
        except SyntaxError:
            helpers[f"tests.{stem}"] = set()

    out: Dict[str, Dict] = {}
    for f in files:
        try:
            mods = _modules_imported(ast.parse(f.read_text(encoding="utf-8")))
        except SyntaxError:
            out[f.name] = {"critical": False, "via": [], "helpers": [],
                           "unparseable": True}
            continue
        via = _on_capture_path(mods)
        used_helpers = sorted(
            h for h in helpers if h in mods or any(
                m.startswith(h + ".") for m in mods))
        via_helpers = []
        for h in used_helpers:
            hv = _on_capture_path(helpers[h])
            if hv:
                via_helpers.append(h)
                via |= hv
        out[f.name] = {"critical": bool(via), "via": sorted(via),
                       "helpers": via_helpers}
    return out


def marked(path: pathlib.Path) -> bool:
    """Whether the file declares the marker at module level.

    MODULE LEVEL ONLY (`pytestmark`), by AST so a mention in a comment or a
    docstring cannot count — the comment-blind defect, thirteen instances.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return False
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark"
                for t in n.targets):
            for c in ast.walk(n.value):
                if isinstance(c, ast.Attribute) and c.attr == MARKER:
                    return True
    return False


def census(paths=None) -> Dict:
    c = classify(paths)
    crit = {k: v for k, v in c.items() if v["critical"]}
    return {
        "files": len(c),
        "capture_critical": len(crit),
        "not_critical": len(c) - len(crit),
        "critical_files": sorted(crit),
        "marked_files": sorted(f.name for f in sorted(TESTS.glob("test_*.py"))
                               if marked(f)),
        "by_module": _by_module(crit),
    }


def _by_module(crit: Dict[str, Dict]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in crit.values():
        for m in v["via"]:
            out[m] = out.get(m, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true",
                    help="print every capture-critical file and why")
    ap.add_argument("--unmarked", action="store_true",
                    help="print capture-critical files missing the marker")
    args = ap.parse_args(argv)

    c = classify()
    cen = census()
    print(f"CAPTURE-CRITICAL CENSUS  (criterion: imports a CAPTURE_PATH "
          f"module, one hop through tests/ helpers)")
    print(f"  test files              : {cen['files']}")
    print(f"  capture-critical        : {cen['capture_critical']}")
    print(f"  not capture-critical    : {cen['not_critical']}")
    print(f"  carrying the marker     : {len(cen['marked_files'])}")
    print()
    print("  reached via:")
    for m, n in cen["by_module"].items():
        print(f"    {m:34s} {n:4d} file(s)")

    if args.list:
        print("\n  capture-critical files:")
        for f in cen["critical_files"]:
            v = c[f]
            h = f"  (via helper {v['helpers']})" if v["helpers"] else ""
            print(f"    {f:52s} {v['via']}{h}")

    missing = [f for f in cen["critical_files"]
               if f not in cen["marked_files"]]
    if args.unmarked:
        print(f"\n  capture-critical WITHOUT the marker: {len(missing)}")
        for f in missing:
            print(f"    {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
