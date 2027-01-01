"""Search this repository without printing a credential. Stage 57, 2027-01-01.

    python -m scripts.safe_search PATTERN [PATH ...] [-i] [-l]
    python -m scripts.safe_search PATTERN --ignored [PATH ...]

By default it reads only files git does not ignore, and never `.claude/` or
`.env*`. `--ignored` (or a PATH outside the repository) reads the rest too.
EVERY printed line is redacted either way, including values no known shape
matches: a long random-looking word is masked. `scripts/search_guard.py`
points blocked searches here.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
from typing import List

from src.utils.redact import MASK, redact

_LONG = re.compile(r"(?<![\w/.-])(?=[\w+=-]*\d)(?=[\w+=-]*[A-Za-z])"
                   r"[A-Za-z0-9_+=-]{24,}(?![\w/.-])")
_ASSIGNED = re.compile(r"""(?i)((?:key|token|secret|passw(?:or)?d)\w*\\?["']?"""
                       r"""\s*[=:]\s*\\?["']?)[^\s"'\\,;)]{6,}""")
MAX_BYTES = 20_000_000


def is_private(name: str) -> bool:
    """Pure. `.claude/` and `.env*`, which a default search never opens."""
    parts = pathlib.PurePosixPath(name.replace("\\", "/")).parts
    return ".claude" in parts or any(p.startswith(".env") for p in parts)


def mask_line(line: str) -> str:
    """Pure. `redact`, then assignments and long random words, masked."""
    s = _ASSIGNED.sub(lambda m: m.group(1) + MASK, redact(line))
    return _LONG.sub(MASK, s)


def files(paths: List[str], ignored: bool) -> List[pathlib.Path]:
    def ls(extra):
        # files not yet staged count too, whatever the index holds
        r = subprocess.run(["git", "ls-files", "-z", "--others",
                            "--exclude-standard", extra, "--", *inside],
                           capture_output=True, check=True)
        return [n for n in r.stdout.decode("utf-8", "replace").split("\0") if n]
    root = pathlib.Path.cwd().resolve()
    inside, out = [], []
    for p in paths or ["."]:
        q = pathlib.Path(p).resolve()
        if q == root or root in q.parents:
            inside.append(p)
        else:
            out += [f for f in (q.rglob("*") if q.is_dir() else [q])
                    if f.is_file()]
    names = ls("--cached") if inside else []
    names = [n for n in names if not is_private(n)]
    if ignored and inside:
        names += ls("--ignored")
    return [pathlib.Path(n) for n in dict.fromkeys(names)] + out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("paths", nargs="*")
    ap.add_argument("-i", action="store_true")
    ap.add_argument("-l", action="store_true", help="file names only")
    ap.add_argument("--ignored", action="store_true")
    ap.add_argument("--max", type=int, default=200)
    a = ap.parse_args(argv)
    pat = re.compile(a.pattern, re.I if a.i else 0)
    n = 0
    for f in files(a.paths, a.ignored):
        try:
            if f.stat().st_size > MAX_BYTES:
                continue
            raw = f.read_bytes()
        except OSError:
            continue
        if b"\0" in raw[:4096]:
            continue
        for i, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
            if not pat.search(line):
                continue
            n += 1
            if a.l:
                print(f.as_posix())
                break
            if n <= a.max:
                print(f"{f.as_posix()}:{i}:{mask_line(line)[:300]}")
    if n > a.max and not a.l:
        print(f"... {n - a.max} more line(s)")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
