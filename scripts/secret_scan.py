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

    python -m scripts.secret_scan --local        # this machine only

THE LOCAL RUN, Stage 57 (2027-01-01). The history scan cannot see a file git
ignores, and `.claude/settings.local.json` held 251 permission entries with
credentials in them, one of them live. `--local` reads every ignored file,
with no binary needed, and prints kind, path, line and a short SHA-256: never
a value, a length or a prefix. It refuses to run in CI, whose logs are public.
`.env*` is where credentials belong, so those files are counted, not flagged.

Exit codes: 0 clean, 1 a finding, 2 UNEVALUATED (never read as clean).
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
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


#: A value ASSIGNED to a credential's name: NAME=value, "name": "value", a
#: `secret set NAME --body value`. Only values with a digit in them, and no
#: placeholder, variable or call.
_ASSIGNED = re.compile(
    r"""(?i)\b[A-Z_]*(?:API_?KEY|TOKEN|SECRET|PASSWORD|HMAC_KEY)\\?["']?"""
    r"""(?:\s*[=:]\s*|[^\n]{0,40}?--body[= ]\s*)\\?["']?"""
    r"""(?=[A-Za-z_+/=-]*\d)([A-Za-z0-9_+/=-]{16,})(?![\w.(\[{])""")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: Invented values, by short hash, each with its reason.
SYNTHETIC = {
    "61e09b446e": "the bot-token example in a test id of "
                  "tests/test_no_secrets_in_repo.py, echoed by every CI log",
    "dd26ad41d3": "the API_KEY example in the same test's ids",
}
_DB_PASSWORD = re.compile(
    r"""(?i)\b(?:postg\w*|mysql|mongodb)(?:\+\w+)?://[^\s:/@'"\\]+:"""
    r"""([^\s'"@*$<{]{5,})@""")
_SKIP_DIRS = {"node_modules", "__pycache__", ".venv", "venv", "env", ".git",
              ".pytest_cache", "htmlcov"}
_MAX_BYTES = 20_000_000


def local_findings(text: str) -> List[tuple]:
    """Pure. (kind, line, short hash) per credential-shaped value, each value
    once per line. No value is returned."""
    from src.utils.redact import TOKEN_SHAPES
    out = []
    rules = [*TOKEN_SHAPES.items(), ("database-password", _DB_PASSWORD),
             ("assigned-credential", _ASSIGNED)]
    for n, line in enumerate(_ANSI.sub("", text).splitlines(), 1):
        seen: List[str] = []
        for kind, pat in rules:
            for m in pat.finditer(line):
                v = m.group(m.lastindex or 0)
                if any(v in s or s in v for s in seen):
                    continue
                seen.append(v)
                digest = hashlib.sha256(v.encode()).hexdigest()[:10]
                if digest not in SYNTHETIC:
                    out.append((kind, n, digest))
    return out


def ignored_files(root: pathlib.Path) -> List[pathlib.Path]:
    """Every file git ignores under `root`, build and package dirs apart."""
    r = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--others", "--ignored",
         "--exclude-standard"], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("git ls-files failed")
    names = [n for n in r.stdout.decode("utf-8", "replace").split("\0") if n]
    return [root / n for n in names
            if not _SKIP_DIRS & set(pathlib.PurePosixPath(n).parts)]


def local_main(root: str = ".") -> int:
    if (os.environ.get("GITHUB_ACTIONS") or "").lower() == "true":
        print("REFUSED: the local scan never runs in CI, whose logs are public")
        return UNEVALUATED
    kinds = {k for k, _n, _h in local_findings(planted_local())}
    if kinds != {"github-token", "telegram-bot-token", "provider-key",
                 "database-password", "assigned-credential"}:
        print("UNEVALUATED: a planted credential was not found")
        return UNEVALUATED
    base = pathlib.Path(root)
    found, env_held, read, skipped = [], 0, 0, 0
    for p in ignored_files(base):
        try:
            if p.stat().st_size > _MAX_BYTES:
                skipped += 1
                continue
            raw = p.read_bytes()
        except OSError:
            skipped += 1
            continue
        if b"\0" in raw[:4096]:
            continue                                    # binary
        read += 1
        hits = local_findings(raw.decode("utf-8", "replace"))
        if p.name.startswith(".env"):
            env_held += len(hits)
            continue
        found += [(p.relative_to(base).as_posix(), *h) for h in hits]
    files = sorted({f[0] for f in found})
    for path in files:
        rows = [f for f in found if f[0] == path]
        values = sorted({(k, h) for _p, k, _n, h in rows})
        print(f"{path}: {len(values)} distinct value(s) on "
              f"{len({r[2] for r in rows})} line(s)")
        for kind, digest in values[:20]:
            lines = [r[2] for r in rows if r[3] == digest]
            print(f"    {kind} | sha256:{digest} | lines {lines[:5]}"
                  + (" ..." if len(lines) > 5 else ""))
    print(f"local scan: {read} ignored text file(s) read, {skipped} skipped "
          f"(over {_MAX_BYTES // 1_000_000} MB or unreadable), {len(files)} "
          f"with a finding; .env* hold {env_held}, as intended")
    return FOUND if found else CLEAN


def planted_local() -> str:
    """One invented value of every shape the local run must see."""
    return (planted()
            + "GH=" + "ghp_" + "Pl4nted" * 4 + "\n"
            + "K=" + "npg_" + "Pl4nted0nly" + "\n"
            + "SOME_API_KEY=" + "pl4nted0" * 4 + "\n"
            + "DATABASE_URL=postgres" + "ql://u:" + "Pl4nted0nly"
            + "@h.example.com/db\n")


def main(argv=None, runner=run) -> int:
    args = argv or sys.argv[1:] or ["gitleaks"]
    if args[0] == "--local":
        return local_main()
    binary = args[0]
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
