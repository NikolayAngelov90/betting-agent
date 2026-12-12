"""Gate membership is what a test EXERCISES. Stage 41, 2026-12-02.

THE INCIDENT. Stage 40 deleted one autouse fixture from `tests/conftest.py`.
Its `import src.data.odds_quota` had been counted by the classifier's
one-hop helper rule for every test file that imports `tests.conftest` (for
`anchored`, `capture_loguru`), so 161 tests left the capture gate in one
commit without any of them changing. Membership was a side effect of what a
FIXTURE imported.

THE RULE NOW. Conftest is never a hop (`capture_critical.NOT_A_HOP`): a file
is capture-critical by its own imports and those of the test helpers it
uses. Card-path tests that reach the card through a workflow script or a
pure module outside the write path are gated by NODE ID
(`capture_critical.GATE_BY_NODE`), each with its reason.
"""
import subprocess
import sys

import scripts.capture_critical as cc

PLANT = "import src.data.odds_quota\n"


def _classify(test_src, helpers):
    import pathlib
    import tempfile
    d = pathlib.Path(tempfile.mkdtemp())
    f = d / "test_probe.py"
    f.write_text(test_src, encoding="utf-8")
    return cc.classify([f], helper_sources=helpers)["test_probe.py"]


def test_CONFTEST_importing_the_capture_path_pulls_NOTHING_into_the_gate():
    got = _classify("import tests.conftest\n\ndef test_x():\n    pass\n",
                    {"conftest": PLANT})
    assert got["critical"] is False, (
        "a test became capture-critical because CONFTEST imports the capture "
        "path -- membership is a side effect of a fixture again")


def test_POSITIVE_CONTROL_an_ordinary_HELPER_still_is_a_hop():
    """The exclusion is conftest only: a real helper that reaches the write
    path still makes its importers critical, or the rule is too blunt."""
    got = _classify("import tests.my_helper\n\ndef test_x():\n    pass\n",
                    {"my_helper": PLANT, "conftest": ""})
    assert got["critical"] is True
    assert got["helpers"] == ["tests.my_helper"]
    assert cc.NOT_A_HOP == ("conftest",)


def test_the_REAL_tree_has_no_file_critical_via_conftest():
    c = cc.classify()
    assert c, "the classifier saw no test files"
    via = sorted(k for k, v in c.items() if "tests.conftest" in v["helpers"])
    assert via == [], via


def test_every_NODE_ID_entry_names_a_REAL_test_and_carries_a_REASON():
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--collect-only",
         "-p", "no:cacheprovider"], capture_output=True, text=True,
        encoding="utf-8", errors="replace").stdout
    collected = {l.strip().split("/")[-1].split("[", 1)[0]
                 for l in out.splitlines() if "::" in l}
    # 46 FUNCTIONS, 48 NODES: two DST tests are parametrised twice each;
    # Stage 47 added four test_models_cache_miss.py functions, Stage 48 one,
    # Stage 51 step 3 the twelve of test_oddspapi_client_text_guard.py, and
    # 2026-12-12 its thirteenth (the late-results section of the settlement).
    assert len(cc.GATE_BY_NODE) == 46
    nodes = [l for l in out.splitlines() if "::" in l
             and cc.gated_by_node(l.strip())]
    assert len(nodes) == 48, len(nodes)
    missing = sorted(k for k in cc.GATE_BY_NODE if k not in collected)
    assert not missing, f"registered but not collected (vacuous): {missing}"
    for k, why in cc.GATE_BY_NODE.items():
        assert len(why) >= 20, f"{k} has no reason"


def test_the_REGISTERED_nodes_are_IN_the_gate():
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--collect-only",
         "-p", "no:cacheprovider", "-m", cc.GATING_EXPR],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace").stdout
    gated = {l.strip().split("/")[-1].split("[", 1)[0]
             for l in out.splitlines() if "::" in l}
    absent = sorted(k for k in cc.GATE_BY_NODE if k not in gated)
    assert not absent, f"registered card-path tests NOT gating: {absent}"


def test_NODE_matching_is_exact_and_takes_parametrisations():
    k = next(iter(cc.GATE_BY_NODE))
    assert cc.gated_by_node("tests/" + k)
    assert cc.gated_by_node("tests\\" + k + "[day0-12:30 EEST]")
    assert not cc.gated_by_node("tests/" + k + "_and_more")
