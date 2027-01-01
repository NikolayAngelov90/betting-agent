"""Refuse a search that could print a local credential. Stage 57, 2027-01-01.

A Claude Code PreToolUse hook (`.claude/settings.json`). On 2027-01-01 a
recursive grep from the repository root printed a live token out of
`.claude/settings.local.json`; git ignores that file, grep does not. This
refuses, before it runs:

  * a recursive grep, or a find|grep, whose target is not a tracked source
    directory; ripgrep told to ignore the ignore rules; Select-String -Recurse;
  * printing `.env*` or `settings.local.json` with a shell reader, the Read
    tool or the Grep tool (counting and file-name-only output are fine).

`python -m scripts.safe_search` does the same searches, redacted. It is a seat
belt, not a wall: a program that opens the file itself is not seen here.
"""
from __future__ import annotations

import json
import re
import shlex
import sys
from typing import List, Optional

#: Directories that hold tracked files only. `config/` does not: config.yaml.
SAFE_ROOTS = ("src", "scripts", "tests", "docs", "migrations", ".github",
              "README.md", "config/config.example.yaml")
_PRIVATE = re.compile(
    r"(?:^|[\\/=:'\"\s])(?:\.env(?!\.example)(?:\.[\w-]+)?"
    r"|settings\.local\.json[\w.-]*)(?=$|['\"\s),;])")
_GREP = {"grep", "egrep", "fgrep", "grep.exe"}
_READERS = _GREP | {"cat", "head", "tail", "less", "more", "sed", "awk", "cut",
                    "strings", "nl", "tac", "xxd", "od", "rg", "type",
                    "get-content", "gc", "select-string", "sls", "bat"}
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1.*?^\s*\2\s*$", re.S | re.M)
USE = ("Use `python -m scripts.safe_search PATTERN [PATH] [--ignored]`, whose "
       "output is redacted.")


def _segments(command: str) -> List[List[str]]:
    """The command's simple commands, as words. Heredoc bodies are data."""
    lex = shlex.shlex(_HEREDOC.sub("", command), posix=True,
                      punctuation_chars="|;&\n()")
    lex.whitespace, lex.whitespace_split, lex.commenters = " \t\r", True, ""
    out: List[List[str]] = [[]]
    for w in lex:
        if w and set(w) <= set("|;&\n()"):
            out.append([])
        else:
            out[-1].append(w)
    return [s for s in out if s]


def _head(words: List[str]) -> tuple:
    i = 0
    while i < len(words) and re.match(r"^\w+=", words[i]):
        i += 1
    while i < len(words) and words[i] in ("sudo", "time", "timeout", "xargs",
                                          "command", "do", "then", "!"):
        i += 2 if words[i] == "timeout" else 1
    if i >= len(words):
        return "", []
    return words[i].replace("\\", "/").rsplit("/", 1)[-1].lower(), words[i + 1:]


def _safe_target(path: str) -> bool:
    p = path.replace("\\", "/")
    p = p[2:] if p.startswith("./") else p
    return any(p == r or p.startswith(r + "/") for r in SAFE_ROOTS) \
        and ".." not in p


def command_reason(command: str) -> Optional[str]:
    """Pure. Why a shell command is refused, or None."""
    try:
        segs = _segments(command)
    except ValueError:                       # unbalanced quotes: judge by words
        segs = [s.split() for s in re.split(r"[|;&\n]", _HEREDOC.sub("", command))]
    heads = [_head(s) for s in segs]
    found_unsafe = any(
        h == "find" and not all(_safe_target(a) for a in
                                [x for x in args[:1]] or ["."])
        for h, args in heads)
    for h, args in heads:
        flags = [a for a in args if a.startswith("-")]
        quiet = any(re.fullmatch(r"-[a-zA-Z]*[qlLc][a-zA-Z]*|--quiet|--count"
                                 r"|--files-with-matches", f) for f in flags)
        if h in _READERS and not (h in _GREP | {"rg"} and quiet) and any(
                _PRIVATE.search(" " + a) for a in args):
            return f"`{h}` would print a file that holds credentials. {USE}"
        if h in _GREP and not quiet:
            recursive = any(re.fullmatch(r"-[a-zA-Z]*[rR][a-zA-Z]*", f)
                            or f.endswith("recursive") for f in flags)
            has_e = any(f in ("-e", "-f") or f.startswith("--regexp")
                        for f in flags)
            targets = [a for a in args if not a.startswith("-")]
            targets = targets if has_e else targets[1:]
            if recursive and (not targets or not all(
                    _safe_target(t) for t in targets)):
                return ("a recursive grep outside the tracked source "
                        f"directories also reads git-ignored files. {USE}")
            if found_unsafe and any("xargs" in s for s in segs):
                return f"find | xargs grep also reads git-ignored files. {USE}"
        if h == "rg" and not quiet and any(
                re.fullmatch(r"-u+|--no-ignore\S*|--unrestricted|--hidden|-\.", f)
                for f in flags):
            return f"ripgrep is told to read ignored or hidden files. {USE}"
        if h == "find" and "-exec" in args and found_unsafe and any(
                x in _GREP or x == "cat" for x in args):
            return f"find -exec also reads git-ignored files. {USE}"
    # The commands that RUN, never a heredoc's text: the first version matched
    # the raw string and refused the script that was writing its own tests.
    if any(h in ("select-string", "sls") for h, _a in heads) and any(
            a.lower() in ("-recurse", "-r") for _h, args in heads for a in args):
        return f"a recursive Select-String reads git-ignored files. {USE}"
    return None


def reason(tool: str, data: dict) -> Optional[str]:
    """Pure. Why this tool call is refused, or None."""
    if tool in ("Bash", "PowerShell", "Monitor"):
        return command_reason(str(data.get("command") or ""))
    if tool == "Read" and _PRIVATE.search(str(data.get("file_path") or "")):
        return f"Read would print a file that holds credentials. {USE}"
    if tool == "Grep" and data.get("output_mode") == "content" and \
            _PRIVATE.search(" " + str(data.get("path") or "") + " "
                            + str(data.get("glob") or "")):
        return f"Grep would print a file that holds credentials. {USE}"
    return None


def main() -> int:
    """Exit 2 refuses the call and shows the reason; anything unreadable is
    let through, because a broken guard must not stop all work."""
    try:
        call = json.load(sys.stdin)
        why = reason(str(call.get("tool_name") or ""),
                     call.get("tool_input") or {})
    except Exception as e:                              # noqa: BLE001
        print(f"search guard could not read the call ({type(e).__name__})",
              file=sys.stderr)
        return 0
    if why:
        print(f"REFUSED by scripts/search_guard.py: {why}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
