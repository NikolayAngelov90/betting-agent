"""A skip in CI is not a pass. Stage 46, 2026-12-03.

    python -m scripts.no_silent_skips logs/reminders-junit.xml [more.xml ...]

Stage 45 found `test_source_echo_is_stripped` SKIPPED in every CI Reminders
run, because CI has no log cache. A reminder had been green without ever
evaluating: the same class of flaw as the harness's stale-output read, where
"could not look" printed as "fine".

THE RULE. Each junit file pytest wrote is read, and the run FAILS when:
* a test was skipped and its node id is not in `ALLOWLIST`;
* the file holds zero tests ("not measured" is never a pass);
* the file is absent or unreadable.

An allow-list entry needs a one-line reason, the owner's decision date
(ISO) and the owner. The list started EMPTY; every entry is a decision.

Standard library only: this runs as its own workflow step.
"""
from __future__ import annotations

import datetime as _dt
import pathlib
import re
import sys
import xml.etree.ElementTree as ET
from typing import Callable, Dict, List, Optional, Tuple

REPO = pathlib.Path(__file__).resolve().parent.parent

#: node id -> {"reason": one line, "decided": "YYYY-MM-DD", "owner": who}.
#: EMPTY on 2026-12-03: every skip in the last CI runs was fixed to evaluate.
ALLOWLIST: Dict[str, Dict[str, str]] = {}

#: Tests CI deliberately does NOT run, each deselected BY NAME in the workflow
#: (a test pins the workflow's `--deselect` list to this). Not skips: they
#: never start in CI, and the reason is a decision, recorded here.
LOCAL_ONLY: Dict[str, Dict[str, str]] = {
    "tests/test_no_secrets_in_repo.py::test_the_REAL_ID_APPEARS_IN_NO_COMMIT_measured_over_history": {
        "reason": "needs the real client chat id, which is sealed to "
                  "daily-picks.yml; runs locally from .env",
        "decided": "2026-11-04",
        "owner": "operator (client-chat seal, b4e5433)",
        "workflow": "non-gating-tests.yml"},
    "tests/test_no_secrets_in_repo.py::test_the_REAL_ID_IS_IN_NO_LEDGER_MEMORY_OR_FIXTURE": {
        "reason": "needs the real client chat id, which is sealed to "
                  "daily-picks.yml; runs locally from .env",
        "decided": "2026-11-04",
        "owner": "operator (client-chat seal, b4e5433)",
        "workflow": "non-gating-tests.yml"},
}

MARK_FAIL = "SILENT SKIP"


def allowlist_problems(allowlist: Dict[str, Dict[str, str]]) -> List[str]:
    """Pure. Every entry missing its reason, date or owner, or malformed."""
    out = []
    for node, e in sorted(allowlist.items()):
        if "::" not in node or not node.startswith("tests/"):
            out.append(f"{node!r}: not a pytest node id")
        reason = (e.get("reason") or "").strip()
        if not reason or "\n" in reason:
            out.append(f"{node}: needs a ONE-LINE reason")
        try:
            _dt.date.fromisoformat(e.get("decided") or "")
        except ValueError:
            out.append(f"{node}: needs the owner's decision date (ISO)")
        if not (e.get("owner") or "").strip():
            out.append(f"{node}: needs an owner")
    return out


def _exists(rel: str) -> bool:
    return (REPO / rel).is_file()


def node_id(classname: str, name: str,
            exists: Callable[[str], bool] = _exists) -> str:
    """Pure given `exists`. junit's dotted `classname` back to a node id:
    `tests.test_x.TestY` + `test_z[a]` -> `tests/test_x.py::TestY::test_z[a]`.
    The module is the longest dotted prefix that is a file. A whole MODULE
    skipped at collection has an empty classname and the dotted module as its
    name: `("", "tests.test_x")` -> `tests/test_x.py`."""
    if not classname:
        return name.replace(".", "/") + ".py"
    parts = classname.split(".")
    for i in range(len(parts), 0, -1):
        rel = "/".join(parts[:i]) + ".py"
        if exists(rel):
            return "::".join([rel, *parts[i:], name])
    return "::".join([classname.replace(".", "/") + ".py", name])


def parse_junit(text: str, exists: Callable[[str], bool] = _exists) -> dict:
    """Pure given `exists`. `{"tests": n, "skipped": [(node id, reason)]}`."""
    root = ET.fromstring(text)
    cases = root.iter("testcase")
    n, skipped = 0, []
    for c in cases:
        n += 1
        sk = c.find("skipped")
        if sk is not None:
            reason = (sk.get("message") or sk.text or "").strip()
            reason = re.sub(r"\s+", " ", reason)[:200]
            skipped.append((node_id(c.get("classname", ""),
                                    c.get("name", ""), exists), reason))
    return {"tests": n, "skipped": skipped}


def module_holds_marker(source: str, markers) -> bool:
    """Pure. Does any test in this module source carry one of `markers`?
    Read by AST: decorators `@pytest.mark.<m>` on functions or classes, and a
    module-level `pytestmark`. The marker names in `markers` only."""
    import ast
    tree = ast.parse(source)
    wanted = set(markers)

    def _marks(nodes):
        out = set()
        for d in nodes:
            target = d.func if isinstance(d, ast.Call) else d
            if isinstance(target, ast.Attribute) \
                    and isinstance(target.value, ast.Attribute) \
                    and target.value.attr == "mark":
                out.add(target.attr)
        return out

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            if _marks(node.decorator_list) & wanted:
                return True
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark"
                for t in node.targets):
            vals = node.value.elts if isinstance(
                node.value, (ast.List, ast.Tuple)) else [node.value]
            if _marks(vals) & wanted:
                return True
    return False


def judge(results: Optional[dict], allowlist: Dict[str, Dict[str, str]],
          label: str = "", markers=None,
          read: Callable[[str], str] = None) -> Tuple[bool, List[str]]:
    """Pure given `read`. (passes, report lines). `results` None = no
    readable junit.

    `markers`: when the run selects ONLY tests carrying one of these markers
    (Reminders: `calendar or live`), a whole module skipped at COLLECTION
    that holds no such test hid nothing this run would have run, so it is
    reported and not failed. Without `markers`, every skip counts."""
    read = read or (lambda rel: (REPO / rel).read_text(encoding="utf-8"))
    tag = f"[{label}] " if label else ""
    if results is None:
        return False, [f"::error::{tag}{MARK_FAIL}: no readable junit file, "
                       f"so nothing was measured. Not a pass."]
    if results["tests"] == 0:
        return False, [f"::error::{tag}{MARK_FAIL}: zero tests in the junit "
                       f"file. 'Not measured' is never a pass."]
    lines, ok = [], True
    for node, reason in results["skipped"]:
        if markers and "::" not in node:
            try:
                holds = module_holds_marker(read(node), markers)
            except (OSError, SyntaxError):
                holds = True                 # cannot tell: count it
            if not holds:
                lines.append(f"{tag}module skipped at collection, holds no "
                             f"{'/'.join(sorted(markers))} test: {node} -- "
                             f"{reason}")
                continue
        if node in allowlist:
            e = allowlist[node]
            lines.append(f"{tag}allowed skip: {node} -- {e['reason']} "
                         f"(decided {e['decided']}, {e['owner']})")
        else:
            ok = False
            lines.append(f"::error::{tag}{MARK_FAIL}: {node} -- {reason or 'no reason given'}")
    if ok:
        lines.append(f"{tag}no silent skips: {results['tests']} tests, "
                     f"{len(results['skipped'])} skipped, all allow-listed")
    return ok, lines


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    markers = None
    if "--markers" in args:
        i = args.index("--markers")
        markers = [m for m in args[i + 1].split(",") if m]
        del args[i:i + 2]
    paths = args
    bad = allowlist_problems(ALLOWLIST)
    if bad:
        for b in bad:
            print(f"::error::allow-list entry invalid: {b}")
        return 1
    if not paths:
        print(f"::error::{MARK_FAIL}: no junit file given. Not a pass.")
        return 1
    all_ok = True
    for p in paths:
        try:
            results = parse_junit(pathlib.Path(p).read_text(encoding="utf-8"))
        except (OSError, ET.ParseError):
            results = None
        ok, lines = judge(results, ALLOWLIST, label=pathlib.Path(p).name,
                          markers=markers)
        print("\n".join(lines))
        all_ok = all_ok and ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
