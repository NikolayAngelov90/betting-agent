"""The BTTS / O/U 1.5 candidate's measurement (registered 36595ce).

Pure pieces: one pull per fixture, the would-be pick against the live pick,
a check below its n is COLLECTING, and the measurement stays out of the live
path. Synthetic prices only.
"""
import datetime as dt
import pathlib
import re

import pytest

from scripts import candidate_goals as cg
from tests.conftest import anchored, must_match

T = dt.datetime(2026, 12, 12, 8, 40)


def _rows(yes=1.80, no=2.05, at=T, fx="op1", active=(True, True)):
    return [("yes", yes, at, fx, active[0]), ("no", no, at, fx, active[1])]


def test_ONE_PULL_takes_the_latest_before_the_run_whole():
    old = _rows(1.60, 2.40, at=T - dt.timedelta(hours=20))
    assert cg.one_pull(old + _rows(), T + dt.timedelta(minutes=5)) == {
        "yes": 1.80, "no": 2.05}
    assert cg.one_pull(_rows(at=T + dt.timedelta(minutes=1)), T) == {}


def test_a_SUSPENDED_leg_is_never_replaced_by_an_older_pull():
    old = _rows(at=T - dt.timedelta(hours=3))
    assert cg.one_pull(old + _rows(active=(True, False)), T) == {}


def _leg(p, price, sel="BTTS Yes"):
    return {"market": "btts", "sel": sel, "p": p, "price": price, "at": T}


def test_the_WOULD_BE_pick_follows_the_live_rule_and_must_beat_the_live_pick():
    legs = [_leg(0.58, 1.72), _leg(0.62, 1.65, "BTTS No"),  # below floor
            _leg(0.55, 1.90, "Over 1.5 Goals")]
    pick, why = cg.would_be(legs, None, 0.54, 1.70)
    assert (pick["sel"], why) == ("BTTS Yes", "PICK")
    assert cg.would_be(legs, 0.60, 0.54, 1.70) == (None, "BEATEN_BY_LIVE_PICK")
    assert cg.would_be([_leg(0.53, 1.80)], None, 0.54, 1.70) == (
        None, "NONE_QUALIFIED")


@pytest.mark.parametrize("n, target, passed, state", [
    (99, 100, True, "COLLECTING"), (99, 100, False, "COLLECTING"),
    (100, 100, True, "PASS"), (400, 400, False, "FAIL")])
def test_a_CHECK_below_its_n_is_COLLECTING_never_a_pass(n, target, passed, state):
    assert cg.check_state(n, target, passed) == state


@pytest.mark.parametrize("sel, hg, ag, w", [
    ("BTTS Yes", 1, 1, 1), ("BTTS No", 2, 0, 1), ("Over 1.5 Goals", 1, 0, 0),
    ("Under 1.5 Goals", 1, 0, 1)])
def test_GRADING(sel, hg, ag, w):
    assert cg.won(sel, hg, ag) == w


def test_the_VALIDATION_tests_are_Stage_53_s_and_the_inversions_hold():
    assert cg.implied_total(cg.poisson_tail(2.6, 3)) == pytest.approx(2.6, abs=1e-6)
    lh, la = cg.split_total(2.7, 0.2)
    assert cg.skellam_diff(lh, la) == pytest.approx(0.2, abs=1e-6)
    assert (cg.MIN_FIXTURES, cg.OU15_TOL, cg.BTTS_TOL) == (100, 0.05, 0.07)


def test_the_MEASUREMENT_never_reaches_the_live_path_or_the_harness():
    """The table is read and written by this script alone."""
    hits = [p.as_posix() for p in pathlib.Path("src").rglob("*.py")
            if "candidate_goals_picks" in p.read_text(encoding="utf-8")
            or "CandidateGoalsPick" in p.read_text(encoding="utf-8")]
    assert hits == ["src/data/models.py"], hits
    harness = anchored(
        pathlib.Path("scripts/selection_harness.py").read_text("utf-8"),
        "def main", "selection_harness.py")
    assert "candidate_goals" not in harness and "CandidateGoalsPick" not in harness


def test_the_SCRIPT_prints_no_price():
    """Every print is a count or a check state; a price never reaches the
    public log."""
    src = anchored(pathlib.Path("scripts/candidate_goals.py").read_text("utf-8"),
                   'print("progress:"', "candidate_goals.py")
    prints = re.findall(r"print\((.*)", src)
    assert len(prints) >= 3, prints
    for p in prints:
        assert "price" not in p.lower(), p


def test_the_WEEKLY_report_carries_the_candidate_s_progress_and_never_fails():
    import datetime as _d

    from scripts import confident_backtest as cb

    def _m(cohort, today, start):
        return {"cohort": cohort}

    kw = dict(today=_d.date(2026, 12, 14), measure=_m,
              disagreements=lambda since: {}, composition=lambda v: {}, news=lambda: {})
    r = cb.prospective_by_cohort(candidate=lambda: {"state": "COLLECTING"}, **kw)
    assert r["weekly"]["candidate_btts_ou15"] == {"state": "COLLECTING"}

    def _boom():
        raise RuntimeError("x")
    r = cb.prospective_by_cohort(candidate=_boom, **kw)
    assert r["weekly"]["candidate_btts_ou15"] == {"state": "UNEVALUATED",
                                                  "why": "RuntimeError"}


def test_the_WORKFLOW_installs_every_package_the_measurement_imports():
    """Nested imports included: the first run failed on `requests`, imported
    inside the OddsPapi client's fetch, which a top-level check cannot see."""
    import ast
    import sys

    pip_name = {"yaml": "pyyaml", "dotenv": "python-dotenv",
                "psycopg2": "psycopg2-binary"}
    wanted = set()
    for f in ("scripts/candidate_goals.py", "scripts/oddspapi_probe.py",
              "scripts/oddspapi_closing.py"):
        for node in ast.walk(ast.parse(pathlib.Path(f).read_text("utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom)
                     and node.module and not node.level else [])
            for n in names:
                top = n.split(".")[0]
                if top not in sys.stdlib_module_names and top not in (
                        "src", "scripts", "__future__"):
                    wanted.add(pip_name.get(top, top))
    assert {"numpy", "requests"} <= wanted, wanted
    wf = pathlib.Path(".github/workflows/candidate-goals.yml").read_text("utf-8")
    line = must_match(r"pip install -c constraints\.txt (.*)", wf, "candidate-goals.yml")[0]
    installed = {re.split(r"[<>=\"]", t.strip('"'))[0] for t in line.split()}
    assert wanted <= installed, sorted(wanted - installed)
