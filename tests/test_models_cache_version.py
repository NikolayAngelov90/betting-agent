"""Every betting-models cache step restores and saves the SAME cache version.

Stage 46, 2026-12-03. `actions/cache` keys a cache's VERSION on the exact path
list (plus the compression method), and `restore-keys` matches only caches of
the same version. Stage 43 removed `data/historical_load_cache.json` from the
path list, along with the loader that wrote it. That silently changed the
version, so every saved betting-models cache stopped matching. The next card
run would have started with no models, and the first Non-Gating run with the
cache restore found nothing ("Cache not found", run 47178271327).

The version below is the one GitHub recorded for every betting-models cache
on 2026-12-03 (`gh api .../actions/caches`), reproduced here from the path
list by the toolkit's own formula. Pure: workflow files are read as YAML.
"""
import hashlib
import pathlib

import yaml

WORKFLOWS = pathlib.Path(".github/workflows")
#: `version` of betting-models-388 .. -398, read from the cache API 2026-12-03.
RECORDED_VERSION_PREFIX = "e7f6d5a7bac1"
#: What `@actions/cache` uses on ubuntu-latest, and its version salt.
COMPRESSION, SALT = "zstd-without-long", "1.0"


def cache_version(paths):
    """`@actions/cache` getCacheVersion: sha256 of paths|compression|salt."""
    return hashlib.sha256(
        "|".join(list(paths) + [COMPRESSION, SALT]).encode()).hexdigest()


def models_cache_steps():
    """(workflow, step name, path list) for every betting-models cache step."""
    out = []
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
        for job in doc.get("jobs", {}).values():
            for st in job.get("steps", []):
                uses = st.get("uses", "") or ""
                w = st.get("with", {}) or {}
                if uses.startswith("actions/cache") and str(
                        w.get("key", "")).startswith("betting-models-"):
                    paths = [p.strip() for p in str(w["path"]).splitlines()
                             if p.strip()]
                    out.append((wf.name, st.get("name", uses), paths))
    return out


def test_the_RECORDED_version_is_reproduced_by_the_formula():
    two = ["data/models/", "data/historical_load_cache.json"]
    assert cache_version(two).startswith(RECORDED_VERSION_PREFIX)


def test_KNOWN_WRONG_the_STAGE_43_path_list_is_a_DIFFERENT_version():
    assert not cache_version(["data/models/"]).startswith(
        RECORDED_VERSION_PREFIX)


def test_every_models_cache_step_matches_the_SAVED_caches():
    steps = models_cache_steps()
    # the anchors: the card run restores and saves, Non-Gating restores
    names = {(wf, n) for wf, n, _p in steps}
    assert ("daily-picks.yml", "Restore ML models + history mirror cache") \
        in names
    assert ("daily-picks.yml", "Save ML models cache") in names
    assert any(wf == "non-gating-tests.yml" for wf, _n, _p in steps)
    wrong = [(wf, n, p) for wf, n, p in steps
             if not cache_version(p).startswith(RECORDED_VERSION_PREFIX)]
    assert wrong == [], (
        f"these steps would restore or save a DIFFERENT cache version than "
        f"the saved betting-models caches, so a restore finds nothing: "
        f"{wrong}")
