"""No search prints a credential again. 2027-01-01 (Stage 57).

A recursive grep from the repository root printed a live GitHub token out of
`.claude/settings.local.json`, which git ignores and grep does not. Pure,
apart from a `git ls-files` and two child processes. Every planted value is
assembled here.
"""
import json
import pathlib
import subprocess
import sys

import pytest

from scripts import safe_search as ss
from scripts import search_guard as sg
from scripts import secret_scan as sc
from src.utils.redact import redact

TOKEN = "gh" + "p_" + "Pl4nted" * 5
ENV = "." + "env"


@pytest.mark.parametrize("cmd", [
    'grep -rn -i "API_FOOTBALL_KEY" --include=*.json . | head',   # the incident
    "grep -r token", "cd x; grep -nR key ./ | wc", "grep -rn x logs/",
    "grep --recursive x C:/Users/me/private", f"cat {ENV}",
    f"grep -n KEY {ENV}.local", "head -5 .claude/settings.local.json",
    "sed -n 1,9p .claude/settings.local.json | sed s/a/b/",
    "rg --no-ignore key", "rg -uu key src", "rg --hidden key",
    "find . -name '*.json' | xargs grep key",
    "find . -type f -exec grep key {} ;",
    "Get-ChildItem -Recurse | Select-String key", f"Get-Content {ENV}",
])
def test_KNOWN_WRONG_a_search_that_reads_ignored_files_is_REFUSED(cmd):
    assert "safe_search" in (sg.command_reason(cmd) or "NOT REFUSED"), cmd


@pytest.mark.parametrize("cmd", [
    "grep -rn foo src tests/test_x.py", "grep -rln foo ./scripts",
    "grep -n foo README.md", "grep -rl key .", "git grep key", "rg key src",
    f"grep -c KEY {ENV}", f"grep -q '^KEY=' {ENV}", "cat .env.example",
    "python -m scripts.safe_search key", "git ls-files | grep -i env",
    "find src -name '*.py' | xargs grep foo",
    f"python - <<'EOF'\nopen('{ENV}'); print('cat {ENV}')\nEOF\necho done",
    "cat > t.py <<'EOF'\n'Get-ChildItem -Recurse | Select-String key'\nEOF",
    f"git commit -m 'remove the line from {ENV}'",
])
def test_ordinary_work_is_NOT_refused(cmd):
    assert sg.command_reason(cmd) is None


def test_the_READ_and_GREP_tools_are_covered():
    assert sg.reason("Read", {"file_path": "c:\\r\\.claude\\settings.local.json"})
    assert sg.reason("Read", {"file_path": f"/r/{ENV}.local"})
    assert sg.reason("Grep", {"path": ENV, "output_mode": "content"})
    assert sg.reason("Grep", {"path": "src", "output_mode": "content"}) is None
    assert sg.reason("Read", {"file_path": "/r/src/utils/redact.py"}) is None


def test_the_HOOK_is_registered_and_REFUSES_through_its_real_entry():
    cfg = json.loads(pathlib.Path(".claude/settings.json").read_text("utf-8"))
    hook = cfg["hooks"]["PreToolUse"][0]
    assert {"Bash", "PowerShell", "Read", "Grep"} <= set(hook["matcher"].split("|"))
    assert "scripts/search_guard.py" in hook["hooks"][0]["command"]

    def call(payload):
        return subprocess.run([sys.executable, "scripts/search_guard.py"],
                              input=payload, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    bad = call(json.dumps({"tool_name": "Bash",
                           "tool_input": {"command": "grep -rn key ."}}))
    assert bad.returncode == 2 and "REFUSED" in bad.stderr
    ok = call(json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}}))
    assert ok.returncode == 0
    assert call("not json").returncode == 0, "a broken guard must not stop all work"


def test_the_SAFE_SEARCH_masks_every_planted_value():
    lines = [f'"Bash(GH_TOKEN={TOKEN} gh run list)"',
             "API_FOOTBALL_KEY=" + "ab12" * 8,
             '--body "' + "cd34" * 8 + '"',
             "postgres" + "ql://u:" + "Pl4nted0nly" + "@h/db"]
    for ln in lines:
        out = ss.mask_line(ln)
        assert not any(v in out for v in (
            TOKEN, "ab12" * 8, "cd34" * 8, "Pl4nted0nly")), out
    assert "GH_TOKEN=" in ss.mask_line(lines[0]), "the context survives"
    code = "def resolve_team(session, name):"
    assert ss.mask_line(code) == code


def test_a_DEFAULT_search_never_opens_the_private_files():
    assert ss.is_private(".claude/settings.local.json") and ss.is_private(ENV)
    assert ss.is_private(f"sub/{ENV}.local") and ss.is_private("src/a.py") is False
    names = [f.as_posix() for f in ss.files([], ignored=False)]
    assert "src/utils/redact.py" in names
    assert not [n for n in names if ss.is_private(n)]


def test_REDACT_masks_a_BARE_token_and_leaves_shas_and_run_ids():
    assert redact(f"see {TOKEN} here") == "see *** here"
    plain = "sha 6d07164 and run 53164854784"
    assert redact(plain) == plain


# ── the local secret scan ───────────────────────────────────────────────────

def test_the_LOCAL_SCAN_finds_every_planted_shape_and_returns_no_value():
    got = sc.local_findings(sc.planted_local())
    assert {k for k, _n, _h in got} == {
        "github-token", "telegram-bot-token", "provider-key",
        "database-password", "assigned-credential"}
    assert "pl4nted" in sc.planted_local().lower(), "anchor: the plant is there"
    assert "pl4nted" not in repr(got).lower()
    clean = ("API_KEY=${API_KEY}\nkey = os.environ['X_API_KEY']\n"
             "telegram_bot_token = TELEGRAM_BOT_TOKEN\x1b[0m")
    assert sc.local_findings(clean) == []


def test_the_LOCAL_SCAN_reads_an_IGNORED_file_and_prints_no_value(
        tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("local.json\n" + ENV + "\n", "utf-8")
    (tmp_path / "local.json").write_text(f'["GH_TOKEN={TOKEN}"]', "utf-8")
    (tmp_path / ENV).write_text("SOME_API_KEY=" + "ab12" * 8, "utf-8")
    assert sc.local_main(str(tmp_path)) == sc.FOUND
    out = capsys.readouterr().out
    assert "local.json: 1 distinct value(s)" in out and "github-token" in out
    assert TOKEN not in out and ".env* hold 1, as intended" in out
    (tmp_path / "local.json").write_text("[]", "utf-8")
    assert sc.local_main(str(tmp_path)) == sc.CLEAN


def test_the_LOCAL_SCAN_refuses_to_run_in_CI(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert sc.main(["--local"]) == sc.UNEVALUATED
    assert "REFUSED" in capsys.readouterr().out
