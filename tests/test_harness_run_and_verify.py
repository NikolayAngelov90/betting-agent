"""`run-and-verify` passes only on a FRESH replay. Stage 45, 2026-12-03.

Stage 44 found the flaw: with Docker stopped, the replay failed and the old
`verify` read the previous `got.json` and printed hash-identical. Each control
below is one way an old output could pass for a new one. Pure: the Docker
runner is a stand-in, the frozen directory is a temp dir, and no container
runs. `scripts.selection_harness` imports nothing from `src` at load, so this
file does not gate.
"""
import datetime as dt
import json
import time

import pytest

from scripts import selection_harness as sh

STARTED = dt.datetime(2026, 12, 3, 14, 0, tzinfo=dt.timezone.utc)
RID = "20261203T140000Z-0123456789abcdef"
GOT = {"picks": [{"match_id": 1}], "shadow_picks": [], "pick_runs": [],
       "card": ["x"]}
H = sh.output_hash(GOT)


def _meta(**over):
    m = {"run_id": RID, "started_at": STARTED.isoformat(), "output_hash": H}
    m.update(over)
    return m


def _judge(**over):
    kw = dict(rc=0, run_meta=_meta(), got=GOT,
              got_mtime=STARTED.timestamp() + 30, run_id=RID,
              started=STARTED, expected_hash=H)
    kw.update(over)
    return sh.judge(**kw)


def test_a_GENUINE_fresh_match_is_MATCH():
    assert _judge()[0] == sh.MATCH


def test_KNOWN_WRONG_STALE_output_from_an_earlier_run_is_REJECTED():
    state, why = _judge(run_meta=_meta(run_id="20261202T090000Z-ffff"))
    assert state == sh.STALE and "not this replay's" in why


def test_KNOWN_WRONG_a_MISSING_run_id_is_REJECTED():
    meta = _meta()
    del meta["run_id"]
    assert _judge(run_meta=meta)[0] == sh.STALE


def test_KNOWN_WRONG_an_output_OLDER_than_the_start_is_REJECTED():
    assert _judge(got_mtime=STARTED.timestamp() - 3600)[0] == sh.STALE


def test_KNOWN_WRONG_a_FAILED_replay_with_OLD_output_present_is_REJECTED():
    # the exact Stage 44 shape: rc != 0, yesterday's matching files on disk
    state, _why = _judge(rc=125, run_meta=_meta(run_id="old"),
                         got_mtime=STARTED.timestamp() - 86400)
    assert state == sh.REPLAY_FAILED


def test_KNOWN_WRONG_an_output_that_disagrees_with_its_RUN_RECORD_is_REJECTED():
    assert _judge(run_meta=_meta(output_hash="0" * 64))[0] == sh.STALE


def test_a_fresh_replay_with_a_DIFFERENT_hash_is_MISMATCH():
    assert _judge(expected_hash="f" * 64)[0] == sh.MISMATCH


def test_NO_output_at_all_is_REPLAY_FAILED():
    assert _judge(got=None, run_meta=None)[0] == sh.REPLAY_FAILED


@pytest.mark.parametrize("states, env, code", [
    ({"a": sh.MATCH, "b": sh.MATCH}, None, 0),
    ({"a": sh.MATCH, "b": sh.MISMATCH}, None, 1),
    ({"a": sh.MISMATCH, "b": sh.STALE}, None, 2),
    ({"a": sh.REPLAY_FAILED}, None, 2),
    ({"a": sh.MATCH}, "Docker unavailable", 3),
    ({}, None, 3),
])
def test_EXIT_CODES_are_distinct_and_ordered(states, env, code):
    assert sh.exit_code(states, env) == code


# ── THE WHOLE COMMAND, with a stand-in Docker. ─────────────────────────────

def _frozen_with_old_outputs(tmp_path, days):
    """Each day's directory with YESTERDAY's matching output on disk."""
    for d in days:
        p = tmp_path / d
        p.mkdir()
        (p / "got.json").write_text(json.dumps(GOT), encoding="utf-8")
        (p / sh.RUN_FILE).write_text(json.dumps(_meta(run_id="old")),
                                     encoding="utf-8")
    return tmp_path


@pytest.fixture
def one_day_manifest(tmp_path, monkeypatch):
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"days": {"2026-12-02": {"output_hash": H}}}),
                   encoding="utf-8")
    monkeypatch.setattr(sh, "MANIFEST", man)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    return _frozen_with_old_outputs(frozen, ["2026-12-02"])


def test_KNOWN_WRONG_DOCKER_UNAVAILABLE_with_old_outputs_is_ENV_MISSING(
        one_day_manifest):
    calls = []

    def no_docker(cmd):
        calls.append(cmd[:2])
        return 1, "Cannot connect to the Docker daemon"

    code, lines = sh.run_and_verify(None, one_day_manifest, runner=no_docker)
    assert code == sh.EXIT_ENV_MISSING
    assert "ENVIRONMENT MISSING" in lines[0] and "NOT a pass" in lines[0]
    assert ["docker", "run"] not in calls      # nothing was replayed


def test_KNOWN_WRONG_a_replay_that_FAILS_over_old_outputs_is_REPLAY_FAILED(
        one_day_manifest):
    def docker(cmd):
        return (125, "replay crashed") if cmd[1] == "run" else (0, "ok")

    code, lines = sh.run_and_verify(None, one_day_manifest, runner=docker)
    assert code == sh.EXIT_REPLAY_FAILED
    assert any("REPLAY_FAILED" in l for l in lines)


def test_a_replay_that_WRITES_fresh_matching_output_is_EXIT_0(
        one_day_manifest):
    def docker(cmd):
        if cmd[1] != "run":
            return 0, "ok"
        rid = cmd[cmd.index("--run-id") + 1]
        started = cmd[cmd.index("--started") + 1]
        d = one_day_manifest / cmd[cmd.index("--day") + 1]
        (d / "got.json").write_text(json.dumps(GOT), encoding="utf-8")
        (d / sh.RUN_FILE).write_text(json.dumps(
            {"run_id": rid, "started_at": started, "output_hash": H}),
            encoding="utf-8")
        return 0, "HARNESS ok"

    now = dt.datetime.fromtimestamp(time.time() - 5, dt.timezone.utc)
    code, lines = sh.run_and_verify(None, one_day_manifest, runner=docker,
                                    now=lambda: now)
    assert code == sh.EXIT_MATCH, lines
    assert lines[-1] == "ALL DAYS REPLAYED FRESH AND MATCHED"


def test_the_old_VERIFY_refuses_without_a_RUN_ID(one_day_manifest, capsys):
    code = sh.main(["verify", "--day", "2026-12-02",
                    "--frozen", str(one_day_manifest)])
    assert code == sh.EXIT_REPLAY_FAILED
    assert "run-and-verify" in capsys.readouterr().out
