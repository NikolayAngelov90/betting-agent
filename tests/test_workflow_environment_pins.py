"""The CI ENVIRONMENT each workflow step gets is pinned. Stage 47, 2026-12-04.

THE LESSON OF STAGE 43. The selection harness proves the selection logic, not
the CI environment: caches, secrets, workflow steps. Stage 43 removed one
dead path from the models-cache step, which changed that cache's VERSION and
orphaned every saved cache. The next card would have started with no models,
and nothing that replays the selection could have seen it.

So any change to a workflow file must be followed, BEFORE THE NEXT CARD, by a
check of the restored caches' keys and versions and of the secrets each step
receives. Two parts of that check are pure, and are enforced here:

* every `actions/cache` step's VERSION (a hash of its exact path list) must
  equal the version GitHub recorded for that key family's existing caches;
* the secrets each job and step receives, as env-name<-secret pairs, must
  equal the recorded map.

A change to either fails this test until the record below is updated, which
is the moment to do the live check. What a pure test CANNOT see is whether
the cache exists or was evicted (GitHub evicts after 7 days unaccessed), and
whether a secret's VALUE is set and current. Those stay live checks: the
cache API (`gh api repos/{owner}/{repo}/actions/caches`, `.version`), and the
first run after the change.
"""
import hashlib
import pathlib
import re

import yaml

WORKFLOWS = pathlib.Path(".github/workflows")
SECRET = re.compile(r"secrets\.([A-Z_0-9]+)")

#: `version` of every existing cache, by key family, read from the cache API
#: on 2026-12-04 (betting-models: 12 caches, barren-leagues: 25, camoufox: 2).
RECORDED_CACHE_VERSIONS = {
    "betting-models-": "e7f6d5a7bac1",
    "barren-leagues-": "1d8c6311ee61",
    "camoufox-": "c1181592ae3a",
}

#: env-name<-secret pairs per job env and per step, recorded 2026-12-04.
SECRETS_BY_STEP = {
    "candidate-goals.yml::measure::Collect, close and report progress":
        ["DATABASE_URL<-DATABASE_URL", "ODDS_PAPI_KEY<-ODDS_PAPI_KEY"],
    "news-enrichment.yml::enrich::Enrich the day's picks and report progress":
        ["DATABASE_URL<-DATABASE_URL", "GROQ_API_KEY<-GROQ_API_KEY",
         "TAVILY_API_KEY<-TAVILY_API_KEY"],
    "apifootball-status.yml::status::Ask for the account status":
        ["API_FOOTBALL_KEY<-API_FOOTBALL_KEY"],
    "closing-prices.yml::closing::Collect closing prices and report CLV":
        ["DATABASE_URL<-DATABASE_URL", "ODDS_PAPI_KEY<-ODDS_PAPI_KEY"],
    "ci-audit.yml::audit::Audit unaudited runs":
        ["FOOTBALL_DATA_ORG_KEY<-FOOTBALL_DATA_ORG_KEY",
         "GITHUB_TOKEN<-GITHUB_TOKEN"],
    "ci-audit.yml::audit::Alert on an audit finding":
        ["TELEGRAM_BOT_TOKEN<-TELEGRAM_BOT_TOKEN",
         "TELEGRAM_OPERATOR_CHAT_ID<-TELEGRAM_OPERATOR_CHAT_ID"],
    "closing-lines.yml::capture::Verify the Odds API key is deployed and live":
        ["ODDS_API_KEY<-ODDS_API_KEY"],
    "closing-lines.yml::capture::Refresh imminent odds and capture closing lines":
        ["DATABASE_URL<-DATABASE_URL", "ODDS_API_KEY<-ODDS_API_KEY"],
    "closing-lines.yml::capture::Report quota and CLV coverage":
        ["DATABASE_URL<-DATABASE_URL"],
    "daily-picks.yml::daily-picks::<job env>":
        ["API_FOOTBALL_KEY<-API_FOOTBALL_KEY", "DATABASE_URL<-DATABASE_URL",
         "FOOTBALL_DATA_ORG_KEY<-FOOTBALL_DATA_ORG_KEY",
         "MODEL_HMAC_KEY<-MODEL_HMAC_KEY", "ODDS_API_KEY<-ODDS_API_KEY",
         "TELEGRAM_BOT_TOKEN<-TELEGRAM_BOT_TOKEN",
         "TELEGRAM_CHAT_ID<-TELEGRAM_CHAT_ID"],
    "daily-picks.yml::daily-picks::Download camoufox Firefox binary":
        ["GITHUB_TOKEN<-GITHUB_TOKEN"],
    "daily-picks.yml::daily-picks::Check the MODEL, not the retrain step":
        ["TELEGRAM_BOT_TOKEN<-TELEGRAM_BOT_TOKEN",
         "TELEGRAM_OPERATOR_CHAT_ID<-TELEGRAM_OPERATOR_CHAT_ID"],
    "daily-picks.yml::daily-picks::OddsPapi pull (anchor + measurement; a failure never loses the card)":
        ["ODDS_PAPI_KEY<-ODDS_PAPI_KEY"],
    "daily-picks.yml::daily-picks::Report the LOSS when no picks were produced":
        ["DATABASE_URL<-DATABASE_URL", "TELEGRAM_BOT_TOKEN<-TELEGRAM_BOT_TOKEN",
         "TELEGRAM_OPERATOR_CHAT_ID<-TELEGRAM_OPERATOR_CHAT_ID"],
    "daily-picks.yml::once::<job env>":
        ["DATABASE_URL<-DATABASE_URL"],
    "fixture-horizon-probe.yml::probe::Probe and evaluate the prospective margin":
        ["DATABASE_URL<-DATABASE_URL"],
    "fixture-horizon-probe.yml::probe::Alert when the prospective margin is short":
        ["TELEGRAM_BOT_TOKEN<-TELEGRAM_BOT_TOKEN",
         "TELEGRAM_OPERATOR_CHAT_ID<-TELEGRAM_OPERATOR_CHAT_ID"],
    "paper-trading-report.yml::report::Paper trading report":
        ["DATABASE_URL<-DATABASE_URL", "TELEGRAM_BOT_TOKEN<-TELEGRAM_BOT_TOKEN",
         "TELEGRAM_OPERATOR_CHAT_ID<-TELEGRAM_OPERATOR_CHAT_ID"],
    "reminders.yml::reminders::Run the reminders":
        ["DATABASE_URL<-DATABASE_URL",
         "FOOTBALL_DATA_ORG_KEY<-FOOTBALL_DATA_ORG_KEY",
         "GH_TOKEN<-GITHUB_TOKEN", "RLS_CHECK_DATABASE_URL<-DATABASE_URL"],
    "reminders.yml::reminders::Say what it means":
        ["TELEGRAM_BOT_TOKEN<-TELEGRAM_BOT_TOKEN",
         "TELEGRAM_OPERATOR_CHAT_ID<-TELEGRAM_OPERATOR_CHAT_ID"],
}


def cache_version(paths):
    """`@actions/cache` getCacheVersion on ubuntu: paths|compression|salt."""
    return hashlib.sha256("|".join(list(paths) + ["zstd-without-long", "1.0"])
                          .encode()).hexdigest()


def _docs():
    return [(wf.name, yaml.safe_load(wf.read_text(encoding="utf-8")))
            for wf in sorted(WORKFLOWS.glob("*.yml"))]


def cache_steps(docs=None):
    out = []
    for name, d in (docs if docs is not None else _docs()):
        for job in d.get("jobs", {}).values():
            for st in job.get("steps", []):
                if str(st.get("uses", "")).startswith("actions/cache"):
                    w = st.get("with", {}) or {}
                    paths = [p.strip() for p in str(w.get("path", ""))
                             .splitlines() if p.strip()]
                    out.append((name, st.get("name"), str(w.get("key", "")),
                                paths))
    return out


def cache_mismatches(docs=None):
    out = []
    for wf, step, key, paths in cache_steps(docs):
        family = next((f for f in RECORDED_CACHE_VERSIONS
                       if key.startswith(f)), None)
        if family is None:
            out.append(f"{wf} / {step}: cache key {key!r} has no recorded "
                       f"version -- record it from the cache API")
            continue
        if not cache_version(paths).startswith(
                RECORDED_CACHE_VERSIONS[family]):
            out.append(f"{wf} / {step}: path list {paths} is not the version "
                       f"the saved {family}* caches carry, so a restore "
                       f"would find nothing")
    return out


def _pairs(block):
    return [f"{k}<-{s}" for k, v in (block or {}).items()
            for s in SECRET.findall(str(v))]


def secrets_by_step(docs=None):
    res = {}
    for name, d in (docs if docs is not None else _docs()):
        for jn, job in d.get("jobs", {}).items():
            p = sorted(_pairs(job.get("env")))
            if p:
                res[f"{name}::{jn}::<job env>"] = p
            for st in job.get("steps", []):
                p = (_pairs(st.get("env"))
                     + [f"with.{k}<-{s}"
                        for k, v in (st.get("with") or {}).items()
                        for s in SECRET.findall(str(v))]
                     + [f"run<-{s}"
                        for s in SECRET.findall(str(st.get("run", "")))])
                if p:
                    label = st.get("name") or st.get("uses")
                    res[f"{name}::{jn}::{label}"] = sorted(p)
    return res


def test_every_CACHE_step_restores_the_RECORDED_version():
    assert len(cache_steps()) >= 7, "anchor: the cache steps were found"
    problems = cache_mismatches()
    assert problems == [], "\n".join(problems)


def test_the_SECRETS_each_step_receives_are_the_RECORDED_ones():
    got = secrets_by_step()
    assert "daily-picks.yml::daily-picks::<job env>" in got, "anchor"
    added = sorted(set(got) - set(SECRETS_BY_STEP))
    removed = sorted(set(SECRETS_BY_STEP) - set(got))
    changed = {k: (SECRETS_BY_STEP[k], got[k])
               for k in set(got) & set(SECRETS_BY_STEP)
               if got[k] != SECRETS_BY_STEP[k]}
    assert not (added or removed or changed), (
        f"the secrets a workflow step receives changed: added {added}, "
        f"removed {removed}, changed {changed}. Check the step really needs "
        f"it (and the client-chat seal), then re-record SECRETS_BY_STEP -- "
        f"before the next card.")


def test_KNOWN_WRONG_a_changed_CACHE_PATH_is_REPORTED():
    docs = _docs()
    for name, d in docs:
        if name == "daily-picks.yml":
            for st in d["jobs"]["daily-picks"]["steps"]:
                if st.get("name") == "Save ML models cache":
                    st["with"]["path"] = "data/models/\n"   # the Stage 43 edit
    assert any("Save ML models cache" in p for p in cache_mismatches(docs))


def test_KNOWN_WRONG_a_secret_ADDED_to_a_step_is_REPORTED():
    docs = _docs()
    for name, d in docs:
        if name == "non-gating-tests.yml":
            st = d["jobs"]["non-gating"]["steps"][-1]
            st.setdefault("env", {})["TELEGRAM_CHAT_ID"] = \
                "${{ secrets.TELEGRAM_CHAT_ID }}"
    assert set(secrets_by_step(docs)) - set(SECRETS_BY_STEP), \
        "the planted secret was not seen"
