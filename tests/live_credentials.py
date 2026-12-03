"""A live check's credential: a failure in CI, a skip on a developer machine.

Stage 45, 2026-12-03. A `live` test that cannot get its credential has not
checked anything. In CI that is "couldn't look", and it must be a FAILURE, so
the run goes red and GitHub notifies: a skip reads as green (2026-11-05, the
lesson in tests/gh_support.py). On a developer machine the variable is
normally absent by design, because conftest strips DATABASE_URL and secrets
live in GitHub. There a failure is noise that trains the reader to ignore red,
so the test is SKIPPED, with a reason that names the variable.

Standard library and pytest only, so importing it never puts a test file on
the capture path (scripts/capture_critical.classify).
"""
import os

import pytest


def in_ci(env=None) -> bool:
    """GitHub Actions sets GITHUB_ACTIONS=true on every step."""
    env = os.environ if env is None else env
    return (env.get("GITHUB_ACTIONS") or "").strip().lower() == "true"


def require_env(var: str, what: str, env=None) -> str:
    """The variable's value. If it is missing: FAIL in CI, SKIP elsewhere."""
    env = os.environ if env is None else env
    value = (env.get(var) or "").strip()
    if value:
        return value
    if in_ci(env):
        pytest.fail(
            f"UNEVALUATED, not clear: {var} is not set in CI, so {what} "
            f"could not be checked. That is 'couldn't look', not a pass. "
            f"CLEARING ACTION: pass {var} to this job.", pytrace=False)
    pytest.skip(
        f"{var} is not set on this machine, so {what} is not checked here. "
        f"It runs in CI (reminders.yml); set {var} to run it locally.")
