"""The gate clock-purity guard's own logic. Stage 39 A. NOT capture-critical.

The guard runs the gate at fixed instants and compares outcomes. Its two
judgements -- reading a run, and finding a test whose outcome moved -- are
pure, and are driven here both ways. Running the gate itself is the
workflow's job (`gate-clock-purity.yml`), not a test's.
"""
import scripts.gate_clock_purity as gp

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
<testcase classname="tests.test_a" name="test_ok"/>
<testcase classname="tests.test_a" name="test_bad"><failure message="x"/></testcase>
<testcase classname="tests.test_b" name="test_skip"><skipped message="s"/></testcase>
<testcase classname="tests.test_b" name="test_err"><error message="e"/></testcase>
</testsuite></testsuites>"""


def test_OUTCOMES_reads_every_state_by_node_id(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text(JUNIT, encoding="utf-8")
    assert gp.outcomes(str(p)) == {
        "tests/test_a.py::test_ok": "passed",
        "tests/test_a.py::test_bad": "failed",
        "tests/test_b.py::test_skip": "skipped",
        "tests/test_b.py::test_err": "error",
    }


def test_identical_runs_have_NO_disagreement():
    r = {"t::a": "passed", "t::b": "passed"}
    assert gp.disagreements({"real": r, "leap": dict(r)}) == {}


def test_a_test_that_MOVES_WITH_THE_DATE_is_named_with_each_run():
    runs = {"real": {"t::a": "passed", "t::b": "passed"},
            "month-end": {"t::a": "passed", "t::b": "failed"},
            "leap": {"t::a": "passed"}}
    bad = gp.disagreements(runs)
    assert list(bad) == ["t::b"]
    assert bad["t::b"] == {"real": "passed", "month-end": "failed",
                           "leap": "absent"}


def test_EMPTY_runs_are_UNEVALUATED_not_pure(monkeypatch, capsys):
    monkeypatch.setattr(gp, "run_gate", lambda label, at, work: {})
    assert gp.main(["--only", "leap-day"]) == 2
    assert "UNEVALUATED" in capsys.readouterr().out


def test_the_INSTANTS_cover_the_registered_risks():
    assert {"month-end", "year-end", "leap-day", "dst-spring-sofia",
            "dst-autumn-sofia"} <= set(gp.INSTANTS)
    assert gp.INSTANTS["leap-day"].startswith("2028-02-29")
