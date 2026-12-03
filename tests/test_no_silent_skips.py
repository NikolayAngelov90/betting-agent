"""A skip in CI is not a pass: the rule's own tests. Stage 46, 2026-12-03.

Pure: junit XML is written inline, and the file-existence check that turns
junit's dotted class name back into a node id is a stand-in.
"""
import pathlib

import pytest

from scripts import no_silent_skips as ns

FILES = {"tests/test_a.py", "tests/test_b.py"}


def _exists(rel):
    return rel in FILES


def _junit(cases):
    body = "".join(cases)
    return (f'<?xml version="1.0"?><testsuites><testsuite name="pytest" '
            f'tests="{len(cases)}">{body}</testsuite></testsuites>')


PASS = '<testcase classname="tests.test_a" name="test_ok"/>'
SKIP = ('<testcase classname="tests.test_b.TestK" name="test_s[x-1]">'
        '<skipped message="no cached logs here"/></testcase>')
SKIP_ID = "tests/test_b.py::TestK::test_s[x-1]"


def test_junit_names_go_back_to_NODE_IDS_with_classes_and_params():
    r = ns.parse_junit(_junit([PASS, SKIP]), exists=_exists)
    assert r == {"tests": 2,
                 "skipped": [(SKIP_ID, "no cached logs here")]}


def test_a_run_with_NO_skip_passes():
    ok, lines = ns.judge(ns.parse_junit(_junit([PASS]), _exists), {})
    assert ok and lines[-1].startswith("no silent skips: 1 tests")


def test_KNOWN_WRONG_a_planted_UNLISTED_skip_FAILS():
    ok, lines = ns.judge(ns.parse_junit(_junit([PASS, SKIP]), _exists), {})
    assert not ok
    assert lines == [f"::error::{ns.MARK_FAIL}: {SKIP_ID} -- no cached "
                     f"logs here"]


def test_a_LISTED_skip_passes_and_is_REPORTED_with_its_decision():
    allow = {SKIP_ID: {"reason": "local-only by design",
                       "decided": "2026-12-03", "owner": "operator"}}
    assert ns.allowlist_problems(allow) == []
    ok, lines = ns.judge(ns.parse_junit(_junit([PASS, SKIP]), _exists), allow)
    assert ok
    assert any("allowed skip" in l and "2026-12-03" in l for l in lines)


def test_KNOWN_WRONG_ZERO_tests_collected_FAILS():
    ok, lines = ns.judge(ns.parse_junit(_junit([]), _exists), {})
    assert not ok and "never a pass" in lines[0]


def test_KNOWN_WRONG_NO_junit_file_FAILS():
    ok, lines = ns.judge(None, {})
    assert not ok and "nothing was measured" in lines[0]


@pytest.mark.parametrize("entry, expect", [
    ({"reason": "", "decided": "2026-12-03", "owner": "o"}, "ONE-LINE reason"),
    ({"reason": "a\nb", "decided": "2026-12-03", "owner": "o"},
     "ONE-LINE reason"),
    ({"reason": "r", "decided": "03/12/2026", "owner": "o"}, "decision date"),
    ({"reason": "r", "decided": "2026-12-03", "owner": ""}, "needs an owner"),
])
def test_KNOWN_WRONG_an_allow_list_entry_without_its_DECISION_is_REFUSED(
        entry, expect):
    assert any(expect in p for p in ns.allowlist_problems({SKIP_ID: entry}))


def test_the_ALLOW_LIST_is_well_formed_and_every_entry_names_a_real_file():
    assert ns.allowlist_problems(ns.ALLOWLIST) == []
    for node in ns.ALLOWLIST:
        assert pathlib.Path(node.split("::")[0]).is_file(), node


def test_main_FAILS_on_an_unreadable_file_and_on_no_file(tmp_path, capsys):
    bad = tmp_path / "x.xml"
    bad.write_text("<not xml", encoding="utf-8")
    assert ns.main([str(bad)]) == 1
    assert ns.main([]) == 1
    assert ns.MARK_FAIL in capsys.readouterr().out


def test_both_WORKFLOWS_write_junit_and_run_the_rule_after_it():
    for wf, files in (
            ("reminders.yml", ["logs/reminders-junit.xml"]),
            ("non-gating-tests.yml", ["logs/non-gating-junit.xml"])):
        text = pathlib.Path(".github/workflows", wf).read_text(
            encoding="utf-8")
        assert "python -m scripts.no_silent_skips" in text, wf
        for f in files:
            assert f"--junitxml={f}" in text, (wf, f)
            assert text.index(f"--junitxml={f}") < text.rindex(
                "python -m scripts.no_silent_skips"), (wf, f)


def test_every_DESELECT_in_CI_is_a_registered_LOCAL_ONLY_check():
    """A test CI does not run is deselected BY NAME and registered with its
    reason and decision, and the two lists are the same list."""
    import re
    assert ns.allowlist_problems({k: v for k, v in ns.LOCAL_ONLY.items()}) \
        == []
    for wf in ("reminders.yml", "non-gating-tests.yml"):
        text = pathlib.Path(".github/workflows", wf).read_text(
            encoding="utf-8")
        deselected = set(re.findall(r"--deselect\s+(\S+)", text))
        registered = {n for n, e in ns.LOCAL_ONLY.items()
                      if e["workflow"] == wf}
        assert deselected == registered, (wf, deselected ^ registered)
    for node in ns.LOCAL_ONLY:
        path, name = node.split("::")
        assert f"def {name}(" in pathlib.Path(path).read_text(
            encoding="utf-8"), f"stale LOCAL_ONLY entry: {node}"


# -- A WHOLE MODULE SKIPPED AT COLLECTION. Found on run 47178263772. ----

MODSKIP = ('<testcase classname="" name="tests.test_b">'
           '<skipped message="collection skipped"/></testcase>')
PLAIN = "def test_x():\n    pass\n"
MARKED = "import pytest\n@pytest.mark.live\ndef test_x():\n    pass\n"


def test_a_COLLECTION_skip_is_named_by_its_MODULE():
    r = ns.parse_junit(_junit([PASS, MODSKIP]), exists=_exists)
    assert r["skipped"] == [("tests/test_b.py", "collection skipped")]


def test_a_module_skipped_at_collection_with_NO_selected_marker_is_REPORTED_not_failed():
    r = ns.parse_junit(_junit([PASS, MODSKIP]), exists=_exists)
    ok, lines = ns.judge(r, {}, markers=["calendar", "live"],
                         read=lambda rel: PLAIN)
    assert ok
    assert any("module skipped at collection" in l for l in lines)


def test_KNOWN_WRONG_a_module_skipped_at_collection_that_HOLDS_a_reminder_FAILS():
    r = ns.parse_junit(_junit([PASS, MODSKIP]), exists=_exists)
    ok, _ = ns.judge(r, {}, markers=["calendar", "live"],
                     read=lambda rel: MARKED)
    assert not ok


def test_KNOWN_WRONG_without_MARKERS_every_collection_skip_FAILS():
    r = ns.parse_junit(_junit([PASS, MODSKIP]), exists=_exists)
    ok, _ = ns.judge(r, {}, read=lambda rel: PLAIN)
    assert not ok


@pytest.mark.parametrize("src, want", [
    (PLAIN, False), (MARKED, True),
    ("import pytest\npytestmark = pytest.mark.calendar\n", True),
    ("import pytest\n@pytest.mark.slow\ndef test_x():\n    pass\n", False),
    ("import pytest\nclass TestK:\n    @pytest.mark.live\n    def test_x(self):\n        pass\n",
     True),
])
def test_module_holds_marker_reads_decorators_classes_and_pytestmark(src, want):
    assert ns.module_holds_marker(src, ["calendar", "live"]) is want


def test_the_REAL_history_mirror_module_holds_no_reminder():
    src = pathlib.Path("tests/test_history_mirror.py").read_text(
        encoding="utf-8")
    assert "importorskip" in src, "anchor: the skip this case is about"
    assert ns.module_holds_marker(src, ["calendar", "live"]) is False
