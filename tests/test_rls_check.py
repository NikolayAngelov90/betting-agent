"""The live RLS check, and the pure logic it reports with. Stage 44.

`findings` is pure and tested here with known-wrong controls. The `live` test
reads production's catalog READ-ONLY, runs only in `reminders.yml` (never in
the gate), and fails if any public table has RLS off or if an API role holds
a privilege on one. A failure surfaces through GitHub's notification on the
red Reminders run.

The URL arrives as `RLS_CHECK_DATABASE_URL`: tests/conftest.py strips
`DATABASE_URL` at import, on purpose, and this test leaves it stripped.
"""
import pytest

from scripts import rls_check as rc


def _t(name, rls=True, anon=False, auth=False):
    return {"name": name, "rls": rls,
            "granted": {"anon": anon, "authenticated": auth}}


def test_a_CLEAN_catalog_has_no_findings():
    assert rc.findings([_t("matches"), _t("pick_runs")]) == []


@pytest.mark.parametrize("table, expect", [
    (_t("pick_runs", rls=False),
     ["pick_runs: row level security is DISABLED"]),
    (_t("odds", anon=True), ["odds: role 'anon' holds a table privilege"]),
    (_t("teams", auth=True),
     ["teams: role 'authenticated' holds a table privilege"]),
    (_t("shadow_picks", rls=False, anon=True, auth=True),
     ["shadow_picks: row level security is DISABLED",
      "shadow_picks: role 'anon' holds a table privilege",
      "shadow_picks: role 'authenticated' holds a table privilege"]),
])
def test_KNOWN_WRONG_each_exposure_is_REPORTED(table, expect):
    assert rc.findings([_t("matches"), table]) == expect


def test_no_URL_is_UNEVALUATED_never_a_pass():
    r = rc.check(url="")
    assert r["state"] == rc.UNEVALUATED and r["findings"] == []


def test_a_SQLITE_url_is_UNEVALUATED_never_a_pass():
    r = rc.check(url="sqlite:///x.db")
    assert r["state"] == rc.UNEVALUATED


def test_an_UNREADABLE_database_reports_the_exception_TYPE_only():
    # A port nothing listens on; the message must not echo the URL's parts.
    # Assembled at run time: a password-shaped LITERAL is refused by
    # tests/test_no_secrets_in_repo.py, rightly.
    pw = "not" + "-a-" + "secret"
    url = "postgresql://u:" + pw + "@127.0.0.1:1/db?connect_timeout=1"
    r = rc.check(url=url)
    assert r["state"] == rc.UNEVALUATED
    assert pw not in r["why"] and "127.0.0.1" not in r["why"]


@pytest.mark.live
def test_LIVE_every_public_table_has_RLS_and_no_API_role_holds_a_privilege():
    # Stage 45: no variable FAILS in CI and SKIPS on a developer machine.
    from tests.live_credentials import require_env
    url = require_env("RLS_CHECK_DATABASE_URL",
                      "the RLS state of the public schema")
    r = rc.check(url=url)
    assert r["state"] != rc.UNEVALUATED, (
        f"UNEVALUATED, not clear: {r['why']}. 'Could not look' is not a fact "
        f"about the database. CLEARING ACTION: give this job "
        f"RLS_CHECK_DATABASE_URL (reminders.yml passes secrets.DATABASE_URL)")
    # the anchor: the catalog that was read is this project's
    names = {t["name"] for t in r["tables"]}
    assert {"matches", "saved_picks", "pick_runs"} <= names, sorted(names)
    assert r["findings"] == [], (
        "PUBLIC TABLE EXPOSED to the Supabase data API:\n  "
        + "\n  ".join(r["findings"])
        + "\nCLEARING ACTION: enable row level security on the table and "
          "revoke the API roles' privileges, as in "
          "migrations/011_lock_public_schema_rls.sql, then find the path "
          "that created it without RLS (tests/test_rls_on_every_table.py).")
