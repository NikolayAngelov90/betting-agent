"""A live check's missing credential: FAIL in CI, SKIP on a developer machine.

Stage 45, 2026-12-03. Pure: the environment is a dict, so neither branch
depends on where this suite runs.
"""
import pytest

from tests.live_credentials import in_ci, require_env

CI = {"GITHUB_ACTIONS": "true"}
LOCAL = {}


def test_a_PRESENT_variable_is_returned_in_CI_and_locally():
    assert require_env("X_URL", "x", env={**CI, "X_URL": " v "}) == "v"
    assert require_env("X_URL", "x", env={**LOCAL, "X_URL": "v"}) == "v"


def test_in_CI_a_MISSING_variable_FAILS_and_names_it():
    with pytest.raises(pytest.fail.Exception) as e:
        require_env("RLS_CHECK_DATABASE_URL", "the RLS state", env=CI)
    assert "RLS_CHECK_DATABASE_URL" in str(e.value)
    assert "UNEVALUATED" in str(e.value)


def test_on_a_DEVELOPER_machine_a_MISSING_variable_SKIPS_and_names_it():
    with pytest.raises(pytest.skip.Exception) as e:
        require_env("RLS_CHECK_DATABASE_URL", "the RLS state", env=LOCAL)
    assert "RLS_CHECK_DATABASE_URL" in str(e.value)


@pytest.mark.parametrize("value", ["", "   "])
def test_KNOWN_WRONG_an_EMPTY_variable_counts_as_MISSING(value):
    with pytest.raises(pytest.fail.Exception):
        require_env("X_URL", "x", env={**CI, "X_URL": value})


@pytest.mark.parametrize("env, want", [
    ({"GITHUB_ACTIONS": "true"}, True), ({"GITHUB_ACTIONS": "TRUE"}, True),
    ({"GITHUB_ACTIONS": "false"}, False), ({}, False),
])
def test_CI_is_read_from_GITHUB_ACTIONS(env, want):
    assert in_ci(env) is want
