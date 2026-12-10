"""No tracked file holds a database connection string with an inline password.

Stage 52, 2026-12-10. Two migration scripts published the production database
password for 184 days. The repository's own scan read line by line and the
stock gitleaks rules hold no connection-string rule, so neither saw a URL
SPLIT OVER TWO SOURCE LINES between the password and the `@`. This reads
whole files, and its planted control is that exact shape.

The same pattern guards the history on every push (.gitleaks.toml); the last
tests hold the two together. No value is ever printed, not even in part.
"""
import pathlib
import re
import subprocess
import tomllib

import pytest
import yaml

from scripts import secret_scan as ss

CONNECTION_STRING = re.compile(
    r"""(?i)\b(?:postg\w*|mysql|mongodb)(?:\+\w+)?://[^\s:/@'"]+:"""
    r"""([^\s@'"/]{3,})(?:['"]\s*(?:\+\s*)?f?['"])?@""")
PLACEHOLDER = re.compile(
    r"(?i)^(?:\*+|[$<{\[].*|pass|password|changeme|pw)$")

#: FALSE POSITIVES, each with its reason. A file here holds invented values.
ALLOWED = {
    "tests/test_no_secrets_in_repo.py":
        "the older guard's known-wrong fixture, reproducing the shape of the "
        "memory file as it was on 2026-11-04 with invented values",
}


def inline_passwords(text: str):
    """Pure. The LINE NUMBERS of connection strings with an inline password."""
    return [text.count("\n", 0, m.start()) + 1
            for m in CONNECTION_STRING.finditer(text)
            if not PLACEHOLDER.match(m.group(1))]


def _files():
    """Everything that will reach the remote, staged or not."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace").stdout
    for name in out.splitlines():
        p = pathlib.Path(name)
        if p.is_file():
            try:
                yield name, p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue


def test_NO_TRACKED_FILE_holds_a_connection_string_with_a_password():
    seen, bad = 0, []
    for name, text in _files():
        seen += 1
        if name not in ALLOWED:
            bad += [f"{name}:{n}" for n in inline_passwords(text)]
    assert seen > 300, f"only {seen} files read: the scan saw nothing"
    assert not bad, (
        "connection string(s) with an inline password (value withheld). "
        "ROTATE the credential first, then read it from the environment: "
        + ", ".join(bad))


def test_PLANTED_the_leaked_SPLIT_shape_is_found():
    assert inline_passwords(ss.planted()) == [2]


_PW = "Inv3nted" + "Value"


@pytest.mark.parametrize("text, hit", [
    (f"URL=postgresql://u:{_PW}" + "@h:5432/d", True),
    (f"postgresql+psycopg2://u:{_PW}" + "@h/d", True),
    (f'"postgresql://u:{_PW}" +\n    f"' + '@{host}/d"', True),
    ("postgresql://u:" + "********@h:5432/d", False),
    ("postgresql://user:pass" + "@host/db", False),
    ("postgresql://u:" + "${DB_PASSWORD}@h/d", False),
    ('f"postgresql://u:' + '{pw}@h/d"', False),
    ("postgresql://h:5432/d", False),
    ("https://example.com:443/a@b", False),
])
def test_the_pattern_DISCRIMINATES(text, hit):
    assert bool(inline_passwords(text)) is hit


def test_every_ALLOWED_file_still_needs_its_entry():
    texts = dict(_files())
    for name, why in ALLOWED.items():
        assert len(why) > 30, name
        assert inline_passwords(texts[name]), f"{name}: stale entry, remove it"


# ── the history scan ─────────────────────────────────────────────────────

def _config():
    return tomllib.loads(pathlib.Path(".gitleaks.toml").read_text("utf-8"))


def test_the_HISTORY_rule_is_THIS_pattern_and_the_stock_rules_stay_on():
    cfg = _config()
    rule = next(r for r in cfg["rules"] if r["id"] == ss.RULE)
    assert rule["regex"] == CONNECTION_STRING.pattern
    assert cfg["extend"]["useDefault"] is True


def test_the_TOKEN_rule_sees_the_PLANTED_token_and_not_ordinary_text():
    rule = next(r for r in _config()["rules"] if r["id"] == ss.BOT_RULE)
    assert len(re.findall(rule["regex"], ss.planted())) >= 1, "anchor"
    assert not re.search(rule["regex"], "run 48505287311: 2026-12-10T08:30")


def test_every_ALLOW_LIST_entry_has_a_reason_and_is_NARROW():
    """By path or by full commit hash. Never a value, and never everything."""
    cfg = _config()
    entries = list(cfg["allowlists"])
    for r in cfg["rules"]:
        entries += r.get("allowlists", [])
    assert len(entries) >= 5
    for e in entries:
        assert len(e.get("description", "")) > 40, e
        assert e.get("paths") or e.get("commits") or e.get("regexes"), e
        assert all(re.fullmatch(r"[0-9a-f]{40}", c)
                   for c in e.get("commits", [])), e["description"]
        assert all(p.startswith("^") and p.endswith("$") and ".*" not in p
                   for p in e.get("paths", [])), e["description"]


def _finding(**k):
    return {"RuleID": ss.RULE, "File": "a.py", "StartLine": 3,
            "Commit": "abcdef0123", "Secret": "S3CRETvalue",
            "Match": "S3CRETvalue", **k}


_BOTH = [_finding(), _finding(RuleID=ss.BOT_RULE)]


@pytest.mark.parametrize("control, history, code", [
    (_BOTH, [], ss.CLEAN),
    (_BOTH, [_finding()], ss.FOUND),
    ([], [], ss.UNEVALUATED),            # the plant went unseen
    (None, [], ss.UNEVALUATED),          # gitleaks did not run
    (_BOTH, None, ss.UNEVALUATED),
    ([_finding()], [], ss.UNEVALUATED),  # only one of the two was seen
])
def test_the_SCAN_fails_on_a_finding_and_never_reads_UNEVALUATED_as_clean(
        capsys, control, history, code):
    got = ss.main(["gitleaks"], runner=lambda _b, mode:
                  control if mode[0] == "dir" else history)
    out = capsys.readouterr().out
    assert got == code, out
    assert "S3CRET" not in out + "anchor" and ("clean:" in out) is (
        code == ss.CLEAN)


def test_the_WORKFLOW_runs_on_EVERY_push_pinned_and_outside_the_card():
    text = pathlib.Path(".github/workflows/secret-scan.yml").read_text("utf-8")
    wf = yaml.safe_load(text)
    on = wf.get("on", wf.get(True))
    assert "push" in on and on["push"] is None, "filtered: some push is unseen"
    steps = wf["jobs"]["scan"]["steps"]
    assert steps[0]["with"]["fetch-depth"] == 0
    install = next(s for s in steps if "gitleaks" in s.get("name", ""))
    assert re.fullmatch(r"[0-9a-f]{64}", install["env"]["SHA256"])
    assert "sha256sum -c" in install["run"]
    assert "secrets." not in text
    for card in ("daily-picks.yml", "non-gating-tests.yml"):
        other = pathlib.Path(".github/workflows", card).read_text("utf-8")
        assert "name:" in other and "Secret Scan" not in other
