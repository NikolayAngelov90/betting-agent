"""Scan the whole history for secrets with gitleaks, redacted. Stage 52.

    python -m scripts.secret_scan path/to/gitleaks

Run on every push by `.github/workflows/secret-scan.yml`; not part of the
card's gate. It prints a finding as rule, file, line and commit and NEVER its
value: gitleaks writes a fully redacted report, and only those four fields
are read from it. This repository's logs are public.

THE SCANNER PROVES IT CAN FIRE, EVERY RUN. The stock rules missed the commits
that published the database passwords and the one that published a bot token,
and a scan that cannot see a shape reports it clean. So each run first scans
a planted file holding those exact shapes -- a connection string split over
two source lines, and a bare token -- under this repository's own config, and
refuses to report anything if either goes unseen.

Exit codes: 0 clean, 1 a finding, 2 UNEVALUATED (never read as clean).
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
from typing import List, Optional

CLEAN, FOUND, UNEVALUATED = 0, 1, 2
CONFIG = pathlib.Path(".gitleaks.toml")
RULE = "connection-string-password"
BOT_RULE = "telegram-token-shape"


def planted() -> str:
    """The leaked shapes, with invented values assembled here so that no
    tracked file holds one whole."""
    pw = "Pl4nted" + "0nly" + "V4lue"
    token = "987654321" + ":" + "Pl4nted_" * 4 + "Tok"
    return (f'URL = (\n    "postgresql://postgres.ref:{pw}"\n'
            f'    "@pooler.example.com:5432/postgres"\n)\n'
            f'BOT = "{token}"\n')


def run(binary: str, mode: List[str]) -> Optional[List[dict]]:
    """The findings of one gitleaks run, or None when it did not complete."""
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td) / "report.json"
        r = subprocess.run(
            [binary, *mode, "--config", str(CONFIG), "--redact=100",
             "--no-banner", "--exit-code", "0", "--report-format", "json",
             "--report-path", str(out)], capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        if r.returncode != 0 or not out.exists():
            return None
        return json.loads(out.read_text(encoding="utf-8") or "[]")


def describe(f: dict) -> str:
    """Pure. One finding, without its value."""
    return (f"{f.get('RuleID')} | {f.get('File')}:{f.get('StartLine')} | "
            f"{str(f.get('Commit') or 'worktree')[:7]}")


def main(argv=None, runner=run) -> int:
    binary = (argv or sys.argv[1:] or ["gitleaks"])[0]
    with tempfile.TemporaryDirectory() as td:
        (pathlib.Path(td) / "planted.py").write_text(planted(),
                                                     encoding="utf-8")
        control = runner(binary, ["dir", td])
    if control is None or not {RULE, BOT_RULE} <= {
            f.get("RuleID") for f in control}:
        print("::error title=Secret scan UNEVALUATED::a planted secret was "
              "not found, so this scan proves nothing")
        return UNEVALUATED
    print("control: the planted connection string and token were both found")
    found = runner(binary, ["git", ".", "--log-opts=--all"])
    if found is None:
        print("::error title=Secret scan UNEVALUATED::gitleaks did not "
              "complete over the history")
        return UNEVALUATED
    for f in found:
        print(f"::error title=Secret found::{describe(f)}")
    if found:
        print(f"{len(found)} finding(s), values withheld. ROTATE the "
              f"credential first: it is public from the moment it is pushed, "
              f"and rewriting history does not undo that. A false positive "
              f"goes in .gitleaks.toml with its reason.")
        return FOUND
    print("clean: every commit on every branch and tag")
    return CLEAN


if __name__ == "__main__":
    raise SystemExit(main())
