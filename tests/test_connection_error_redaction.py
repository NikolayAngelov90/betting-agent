"""A database connection error never shows the password. Stage 52.

NOT gating: it starts about twenty child interpreters. The API-key half,
which gates, is tests/test_redaction_gate.py.

2026-12-09: the production URL reached a terminal through a path redaction
did not cover. Driven here: the crash, the log line, the logged traceback and
the failing test's own report, for every way a pasted URL goes wrong.
"""
import os

import pytest

from src.utils import redact as rd

# ── A DATABASE CONNECTION ERROR NEVER SHOWS THE PASSWORD. Stage 52. ───────

_PLANT = "PLNT7" + "pwXYZ"          # invented, assembled here
_BROKEN = {                         # every way a pasted URL goes wrong
    "host that does not exist": "postgresql://u:{p}@no-such-host.invalid/d",
    "unescaped @": "postgresql://u:" + "ab@{p}@127.0.0.1:1/d",
    "unescaped /": "postgresql://u:" + "ab/{p}@127.0.0.1:1/d",
    "unescaped #": "postgresql://u:" + "ab#{p}@127.0.0.1:1/d",
    "missing colon": "postgres//u:{p}@h/d",
    "misspelt scheme": "postgrs://u:{p}@h/d",
    "bad port": "postgresql://u:{p}@h:54x/d",
}
_CONNECT = """
import os, sys
sys.path.insert(0, os.getcwd())
from sqlalchemy import text
import src.data.database as d
from src.utils.logger import get_logger
cfg = type("C", (), {"database": {"url": os.environ["PLANTED_URL"]}})()
def connect():
    with d.DatabaseManager(config=cfg).get_session() as s:
        s.execute(text("select 1"))
if sys.argv[1] == "crash":
    connect()
try:
    connect()
except Exception as e:
    get_logger().error(f"connect failed: {e}")
    get_logger().opt(exception=True).error("with its traceback")
"""


@pytest.mark.parametrize("how", ["crash", "logged"])
@pytest.mark.parametrize("name", sorted(_BROKEN))
def test_a_CONNECTION_ERROR_never_shows_the_password(name, how):
    """DRIVEN in a child interpreter that calls no setup function, as a
    standalone script would, through the real DatabaseManager and driver.
    The driver reports what follows an unescaped `@` as a HOST NAME, and a
    crash is printed past every log sink."""
    import subprocess
    import sys
    r = subprocess.run(
        [sys.executable, "-c", _CONNECT, how], capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=60,
        env={**os.environ, "PYTHONIOENCODING": "utf-8",
             "PLANTED_URL": _BROKEN[name].format(p=_PLANT)})
    out = r.stdout + r.stderr
    assert "Traceback" in out, "anchor: the failure was reported"
    assert _PLANT not in out
    assert (r.returncode != 0) is (how == "crash"), "the exit code moved"


def test_the_PASSWORD_of_the_environment_s_url_is_masked_ALONE(monkeypatch):
    """Outside any URL, percent-decoded, and from either variable."""
    monkeypatch.setenv("RLS_CHECK_DATABASE_URL",
                       "postgresql://u:p%40" + _PLANT + "@h:5432/d")
    text = rd.redact(f"rejected p@{_PLANT} and p%40{_PLANT} for user u")
    assert text.startswith("rejected ***") and _PLANT not in text


def test_CONTROL_text_with_no_secret_is_UNCHANGED():
    for t in ("connection to server at \"1.2.3.4\", port 5432 failed",
              "see https://example.com:443/a@b", "host \"db\" unreachable"):
        assert rd.redact(t) == t


def test_a_FAILING_TEST_S_REPORT_is_redacted(tmp_path):
    """The path of 2026-12-09: pytest printing the value it compared."""
    import shutil
    import subprocess
    import sys
    shutil.copy2("tests/conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_y.py").write_text(
        "def test_y():\n    url = 'postgresql://u:' + 'PLNT7' + 'pwXYZ@h/d'\n"
        "    assert url == 'x'\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "pytest", str(tmp_path), "-q",
                        "-p", "no:cacheprovider", "--rootdir",
                        str(tmp_path)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONPATH": os.getcwd()})
    out = r.stdout + r.stderr
    assert "1 failed" in out and "postgresql://u:***@h/d" in out
    assert _PLANT not in out
