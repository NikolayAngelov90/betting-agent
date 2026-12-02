"""The capture gate must not depend on the date. Stage 39A, 2026-12-02.

THE STANDING RULE: a gating test is a pure function of the repo -- no network,
no clock, no working tree. 2026-12-01 lost its card to three H1 tests that
broke it INDIRECTLY: a helper called `month_key()`, whose default reads the
clock, and the code under test summed a different month. The static guards
(`calendar_marker_scan`, the live-state AST predicate) read a test's OWN body
for clock names; neither follows a call into a helper or into a production
default. A static scan cannot close that, because the clock is reached at
run time.

SO THIS RUNS THE GATE AT FIXED INSTANTS and requires identical results: once
on the real clock, then at each instant in `INSTANTS`, through
`tests/gate_clock_shift.py` (time-machine, C-level, the clock still ticking).
Any test whose outcome differs between runs reaches the clock, and is named.

    python -m scripts.gate_clock_purity            # all instants
    python -m scripts.gate_clock_purity --only leap-day

Exit 0 when every run agrees, 1 when any test's outcome moved with the date,
2 when a run could not be read.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from typing import Dict, Optional

#: The dates a clock-dependent test is most likely to break on. UTC instants.
INSTANTS = {
    "month-end": "2027-01-31T23:30:00+00:00",
    "year-end": "2026-12-31T23:30:00+00:00",
    "leap-day": "2028-02-29T10:00:00+00:00",
    # Europe/Sofia: EET -> EEST at 01:00 UTC on the last Sunday of March,
    # back at 01:00 UTC on the last Sunday of October. Half an hour before.
    "dst-spring-sofia": "2027-03-28T00:30:00+00:00",
    "dst-autumn-sofia": "2027-10-31T00:30:00+00:00",
}


def outcomes(junit_xml: str) -> Dict[str, str]:
    """Pure. `{node id: passed|failed|skipped|error}` from a junit file."""
    out: Dict[str, str] = {}
    for case in ET.parse(junit_xml).getroot().iter("testcase"):
        cls = case.get("classname", "")
        path = cls.replace(".", "/") + ".py" if cls else ""
        node = f"{path}::{case.get('name')}"
        state = "passed"
        for child in case:
            if child.tag in ("failure", "error", "skipped"):
                state = {"failure": "failed"}.get(child.tag, child.tag)
        out[node] = state
    return out


def disagreements(runs: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    """Pure. Node ids whose outcome is not the same in every run, with the
    outcome per run (a test absent from a run reads `absent`)."""
    nodes = set().union(*(r.keys() for r in runs.values())) if runs else set()
    bad = {}
    for n in sorted(nodes):
        seen = {label: r.get(n, "absent") for label, r in runs.items()}
        if len(set(seen.values())) > 1:
            bad[n] = seen
    return bad


def gate_expr() -> str:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from tests.test_gate_is_opt_in import GATE_EXPR
    return GATE_EXPR


def run_gate(label: str, at: Optional[str], workdir: str) -> Dict[str, str]:
    xml = os.path.join(workdir, f"{label}.xml")
    env = dict(os.environ)
    env.pop("DATABASE_URL", None)
    env.pop("GATE_FROZEN_AT", None)
    if at:
        env["GATE_FROZEN_AT"] = at
    cmd = [sys.executable, "-m", "pytest", "tests/", "-q",
           "-p", "no:cacheprovider", "-p", "tests.gate_clock_shift",
           "-m", gate_expr(), f"--junitxml={xml}"]
    subprocess.run(cmd, env=env, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
    return outcomes(xml)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", default=None)
    a = ap.parse_args(argv)
    chosen = {k: v for k, v in INSTANTS.items()
              if not a.only or k in a.only}
    work = tempfile.mkdtemp(prefix="gate-clock-")
    runs = {}
    try:
        runs["real-clock"] = run_gate("real-clock", None, work)
        for label, at in chosen.items():
            runs[label] = run_gate(label, at, work)
    except (ET.ParseError, FileNotFoundError) as e:
        print(f"::error::gate clock purity UNEVALUATED: a run could not be "
              f"read ({type(e).__name__})")
        return 2
    empty = [label for label, r in runs.items() if not r]
    if empty:
        # Six empty runs agree with each other. Agreement over nothing is
        # not purity: it is the absence of a measurement.
        print(f"::error::gate clock purity UNEVALUATED: no test outcomes in "
              f"{', '.join(empty)}")
        return 2
    for label, r in runs.items():
        counts = {}
        for s in r.values():
            counts[s] = counts.get(s, 0) + 1
        print(f"{label:18s} {len(r)} tests {counts}")
    bad = disagreements(runs)
    if not bad:
        print(f"GATE CLOCK-PURE: {len(runs)} runs, identical outcomes on "
              f"{len(runs['real-clock'])} gating tests")
        return 0
    print(f"::error::{len(bad)} gating test(s) depend on the date:")
    for n, seen in bad.items():
        print(f"  {n}: {seen}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
