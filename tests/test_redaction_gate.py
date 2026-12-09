"""An API key in a URL never surfaces. Stage 39 C, GATING, pure.

OddsPapi's key travels in the URL (`apiKey=`) and its `/v4/account` returns
the key in the body. A FAKE key is driven through every path text can take
-- the redactor, our logger, an exception that carries the URL, an HTTP error
whose body echoes it, a stored DB row, the CI annotation -- and must come out
masked: not the key, not a prefix, not its length.
"""
import os
import io
from types import SimpleNamespace

import pytest

from src.data.models import OddsPapiProbeRun  # noqa: F401  (gating: DB path)
from src.utils import redact as rd

FAKE = "fake-oddspapi-key-0123456789abcdef"
URL = f"https://api.oddspapi.io/v4/fixtures?sportId=10&apiKey={FAKE}"


def _clean(text):
    assert FAKE not in text, text
    assert FAKE[:6] not in text, "a prefix of the key surfaced"
    assert str(len(FAKE)) not in text.replace("0123456789", ""), (
        "the key's length surfaced")
    return True


@pytest.fixture(autouse=True)
def _key_env(monkeypatch):
    monkeypatch.setenv("ODDS_PAPI_KEY", FAKE)


def test_the_REDACTOR_masks_every_shape():
    assert _clean(rd.redact(URL)) and "apiKey=***" in rd.redact(URL)
    enc = URL.replace("apiKey=", "apiKey%3D")
    assert _clean(rd.redact(enc.replace("apiKey%3D", "apiKey=")))
    body = '{"api_key": "%s", "request_count": 3}' % FAKE
    assert _clean(rd.redact(body)) and '"api_key": "***"' in rd.redact(body)
    assert _clean(rd.redact(f"bare {FAKE} value"))


def test_the_LOGGER_masks_a_url():
    from loguru import logger
    rd.install_log_redaction()
    buf = io.StringIO()
    hid = logger.add(buf, format="{message}")
    try:
        logger.info(f"fetching {URL}")
    finally:
        logger.remove(hid)
    out = buf.getvalue()
    assert "fetching" in out and _clean(out)


class _Boom:
    def get(self, url, params=None, **k):
        full = url + "?" + "&".join(f"{a}={b}" for a, b in params.items())
        raise ConnectionError(f"HTTPSConnectionPool: Max retries for {full}")


class _Status:
    def __init__(self, code):
        self.code = code

    def get(self, url, params=None, **k):
        return SimpleNamespace(status_code=self.code,
                               text=f"rate limited for {url}?apiKey={FAKE}",
                               json=lambda: {})


def test_an_EXCEPTION_carrying_the_URL_is_masked():
    from scripts.oddspapi_probe import Client, ProbeError
    c = Client(FAKE, session=_Boom(), sleep=lambda s: None)
    with pytest.raises(ProbeError) as e:
        c.fixtures(__import__("datetime").date(2026, 12, 3))
    assert "Max retries" in str(e.value) and _clean(str(e.value))


def test_an_HTTP_ERROR_echoing_the_key_is_masked():
    from scripts.oddspapi_probe import Client, ProbeError
    c = Client(FAKE, session=_Status(429), sleep=lambda s: None)
    with pytest.raises(ProbeError) as e:
        c.odds([17])
    assert "HTTP 429" in str(e.value) and _clean(str(e.value))


def test_a_STORED_note_is_masked(tmp_path, monkeypatch):
    import datetime as dt

    from sqlalchemy import text

    from src.data.database import DatabaseManager
    from src.data.models import Base, OddsPapiProbeRun as Run
    from scripts.oddspapi_probe import _record
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db = DatabaseManager(config=SimpleNamespace(
        database={"sqlite_path": str(tmp_path / "r.db")}))
    Base.metadata.create_all(db.engine, tables=[Run.__table__])
    _record(db, dt.date(2026, 12, 3), "ERROR", None, note=f"failed {URL}")
    with db.get_session() as s:
        note = s.execute(text("SELECT note FROM oddspapi_probe_runs")).scalar()
    assert "failed" in note and _clean(note)


def test_the_CI_ANNOTATION_is_masked(monkeypatch, capsys):
    import scripts.oddspapi_probe as op
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)

    class _Fails(op.Client):
        def __init__(self, key, **k):
            raise op.ProbeError(f"refused at {URL}")
    monkeypatch.setattr(op, "Client", _Fails)
    assert op.main(["--daily"]) == 0, "a probe failure must not fail the run"
    out = capsys.readouterr().out
    assert "::warning title=OddsPapi pull::" in out and _clean(out)


def test_the_DATABASE_URL_guard_FIRES_without_printing_the_value(tmp_path):
    """tests/conftest.py's leak guard, driven in a child pytest with a
    PLANTED url. 2026-12-09: it fired correctly and printed the production
    URL, password included, through pytest's assertion rewriting."""
    import shutil
    import subprocess
    import sys
    shutil.copy2("tests/conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_x.py").write_text(
        "import os\n\n\ndef test_x():\n    os.environ['DATABASE_URL'] = "
        "'postgresql://u:' + 'PLANTED' + 'pw@h/db'\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    r = subprocess.run([sys.executable, "-m", "pytest", str(tmp_path), "-q",
                        "-p", "no:cacheprovider", "--rootdir",
                        str(tmp_path)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    out = r.stdout + r.stderr
    assert "put DATABASE_URL back" in out, "anchor: the guard fired"
    assert "PLANTEDpw" not in out
