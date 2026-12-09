"""Offline differential harness for the selection path. Stage 40, Step 1.

WHAT IT IS FOR. A deletion that must not move a pick needs a proof that is
not "the tests still pass": the tests drive pieces, and a deletion can change
what reaches them. This replays a whole past day through the REAL entry point
(`python -m src.agent.betting_agent --picks --force`, as the workflow runs it)
from frozen inputs, and writes one canonical output per day:

    discovery output -> pricing -> confident_value rule -> shadow rule
        -> pick_runs state -> card text

Run it before and after a change; the per-day output hashes must be equal.

WHY THE REAL ENTRY POINT AND NOT A REIMPLEMENTATION. `--resend` cannot rebuild
a card (Stage 39: four card fields are not stored), and a harness that
re-derives the selection in its own code would prove its own code, not the
pipeline's. So the frozen inputs are the pipeline's own inputs:

  * THE DATABASE AS OF THE PICK STEP'S START, from production, read only:
    every row carries its own timestamp, and a row written after the pick step
    is left out or put back to what it was (`as_of_*` below, pure, tested);
  * THE MODEL STATE THE RUN USED: the `betting-models-N` CI cache that run
    restored, overlaid with the files its own settle/train steps rewrote
    before the pick (both caches, exact keys, recorded in `DAYS`);
  * THE CONFIG at the run's commit;
  * THE CLOCK frozen at the pick step's start (time-machine), THE NETWORK
    blocked at the socket, TELEGRAM captured instead of sent.

THE ENVIRONMENT IS CI'S. The ML pickles were trained under CI's numerical
stack (Python 3.11, scikit-learn 1.9.1, numpy 2.4.6, pandas 3.0.6, xgboost
3.2.0, lightgbm 4.7.0 on 2026-11-28..12-02 -- identical on all three days),
so `run` executes inside a container built from the exact pins CI installed
(`scripts/harness/pins.txt`, `scripts/harness/Dockerfile`).

FROZEN INPUTS NEVER ENTER THE REPOSITORY. They hold third-party odds; they
live under `--frozen` (default `~/.betting-agent-harness/frozen`). The repo
holds this harness, the manifest of input digests and the output hashes
(`docs/selection-harness/manifest.json`).

    python -m scripts.selection_harness freeze  --day 2026-12-02 --models DIR
    python -m scripts.selection_harness run-and-verify      # THE proof
    python -m scripts.selection_harness compare --day 2026-12-02

THE PROOF IS `run-and-verify`, AND ONLY IT (Stage 45, 2026-12-03). It replays
every manifest day in a fresh container and verifies, in one step:

    0  every day was replayed IN THIS INVOCATION and matched the manifest
    1  MISMATCH          a day replayed and its output hash differs
    2  REPLAY FAILED     a day's replay exited non-zero, produced no output,
                         or left output that is not this invocation's
    3  ENVIRONMENT MISSING  Docker, the image or the frozen inputs are absent;
                         nothing was replayed, and that is never a pass

Each replay writes `run.json` beside `got.json`: a run id (start time plus a
random nonce) and the invocation's start. Verification rejects an output
whose run id is not this invocation's, that is older than its start, or whose
hash disagrees with its own run record. Stage 44 found why: with Docker
stopped, the old `verify` read the previous day's `got.json` and printed
hash-identical over a replay that had never run.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import pathlib
import shutil
import sys
from typing import Dict, Iterable, List, Optional, Tuple

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_FROZEN = pathlib.Path.home() / ".betting-agent-harness" / "frozen"
MANIFEST = REPO / "docs" / "selection-harness" / "manifest.json"

#: The files a run's own settle/train steps rewrite BEFORE its pick step.
#: Measured 2026-12-02 by diffing each restored cache against the one the
#: same run saved: everything else that differs is written by `--picks`
#: itself (ev_threshold, picks/no-picks markers) or is the Postgres history
#: mirror, which SQLite never reads.
TRAIN_FILES = ("ml_models.pkl", "ml_models.sig", "goals_model.pkl",
               "goals_model.sig", "feature_list.json",
               "retrain_provenance.json")
SETTLE_FILES = ("probability_calibration.json",)

#: One entry per frozen day. `picks_start` is the `--picks` step's first log
#: line (UTC); `restored` is the cache the run restored; `saved` + `overlay`
#: the files its pre-pick steps rewrote, taken from the cache it saved.
DAYS: Dict[str, dict] = {
    "2026-11-28": {
        "shape": "PICKS_MADE, s5.23, several picks (15)",
        "run_id": 46126153908, "sha": "336d13310b2dd937d487332002407d0afcae3d71",
        "picks_start": "2026-11-28T09:05:15",
        "restored": "betting-models-386", "saved": "betting-models-388",
        # settled 6 picks (learning refit the probability calibration) and
        # retrained the stale ML models before the pick
        "overlay": TRAIN_FILES + SETTLE_FILES,
    },
    "2026-11-29": {
        "shape": "PICKS_MADE with limited prices (API-Football suspended "
                 "that morning), s5.23, 3 picks",
        "run_id": 46260610558, "sha": "71e2bba2470c9f6eec7deac49df76ecd1efcf36e",
        "picks_start": "2026-11-29T12:19:36",
        "restored": "betting-models-390", "saved": None,
        # settled 0 picks, models fresh: the restored cache IS the state
        "overlay": (),
    },
    "2026-12-02": {
        "shape": "16 fixtures, NONE_QUALIFIED, s5.24",
        "run_id": 46841949073, "sha": "7138271f5f92860d81683b53a52cfa1d3974f578",
        "picks_start": "2026-12-02T08:48:49",
        "restored": "betting-models-395", "saved": "betting-models-397",
        # settled 0 picks, retrained before the pick
        "overlay": TRAIN_FILES,
    },
    "2026-12-06": {
        "shape": "s5.24, 22 fixtures in leagues The Odds API does not price "
                 "with an OddsPapi 1X2 pull (Stage 51 step 3: the s5.25 "
                 "anchor's differential day)",
        "run_id": 47628250706, "sha": "8894892f8d2b35420dd94d7a101352060f41da7a",
        "picks_start": "2026-12-06T08:51:38",
        "restored": "betting-models-402", "saved": "betting-models-404",
        # settled 3 picks (calibration refit) and retrained the stale ML
        # models before the pick
        "overlay": TRAIN_FILES + SETTLE_FILES,
        # In production the day's OddsPapi pull ran AFTER the card (08:57 vs
        # picks 08:51). s5.25 runs it BEFORE, so this day's frozen inputs
        # take the day's own pull as if it had (see `freeze`).
        "oddspapi_pull_first": True,
    },
}

#: Match columns that describe a RESULT. A row changed after the pick step
#: gets these back as they were then: from the history mirror the run
#: restored when the match is in it, otherwise NULL (it had not been scored).
RESULT_COLUMNS = (
    "home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
    "home_shots", "away_shots", "home_shots_on_target",
    "away_shots_on_target", "home_possession", "away_possession",
    "home_corners", "away_corners", "home_fouls", "away_fouls",
    "home_yellow_cards", "away_yellow_cards", "home_red_cards",
    "away_red_cards", "home_xg", "away_xg", "home_dangerous_attacks",
    "away_dangerous_attacks", "home_saves", "away_saves", "home_offsides",
    "away_offsides", "home_free_kicks", "away_free_kicks",
    "regulation_home_goals", "regulation_away_goals", "penalty_home_score",
    "penalty_away_score")
MIRROR_COLUMNS = ("home_goals", "away_goals", "home_xg", "away_xg")

#: How production Postgres orders ties in `ORDER BY match_date` (see `run`).
ENGINE_TIES = "asc"

#: Settlement and closing fields of a pick, cleared when written after.
SETTLEMENT_COLUMNS = ("result", "actual_home_goals", "actual_away_goals",
                      "settled_at", "model_result")
CLOSING_COLUMNS = ("closing_odds", "closing_odds_captured_at",
                   "closing_capture_status", "closing_bookmaker_count",
                   "closing_fair_probability")
OBS_CLOSING_COLUMNS = ("closing_odds", "closing_captured_at",
                       "closing_status", "closing_book_count",
                       "closing_fair_prob")

#: What the canonical output compares, per stored table. Ids and write times
#: are excluded: they are WHEN, not WHAT.
PICK_FIELDS = ("match_id", "pick_date", "match_name", "league", "market",
               "selection", "odds", "predicted_probability",
               "expected_value", "confidence", "kelly_stake_percentage",
               "risk_level", "used_fallback_odds", "model_agreement",
               "model_market", "model_selection", "model_probability",
               "market_probability", "market_books", "is_paper",
               "model_version", "pre_claude_ev", "review_action",
               "review_reason", "disposition", "evidence_status")
SHADOW_FIELDS = ("match_id", "pick_date", "rule", "market", "selection",
                 "odds", "predicted_probability", "expected_value",
                 "confidence", "model_agreement", "is_forced",
                 "live_model_version")
RUN_FIELDS = ("pick_date", "selection_mode", "outcome", "fixtures_on_slate",
              "fixtures_evaluated", "analysis_errors", "picks_saved",
              "model_version")
#: A function of CODE_REVISION by construction (`fingerprint_inputs` hashes
#: `__code__`), so a replay of an earlier cohort on current code cannot
#: reproduce it. Compared, and reported separately -- never silently dropped.
VERSION_FIELDS = ("model_version", "live_model_version")


# ══════════════════════════════ PURE ════════════════════════════════════

def _ts(v) -> Optional[_dt.datetime]:
    if v is None or isinstance(v, _dt.datetime):
        return v
    if isinstance(v, _dt.date):
        return _dt.datetime.combine(v, _dt.time())
    return _dt.datetime.fromisoformat(str(v))


def as_of_match(row: dict, at: _dt.datetime, mirror: Dict[int, dict]
                ) -> Optional[dict]:
    """Pure. A `matches` row as it stood at `at`, or None if it did not exist.

    Unchanged since `at` -> as is. Changed since -> the result columns come
    back from the restored history mirror if the match is in it, else NULL;
    `is_fixture` follows the goals. Schedule columns are kept (no history).
    """
    created = _ts(row.get("created_at"))
    if created is not None and created > at:
        return None
    updated = _ts(row.get("updated_at"))
    if updated is None or updated <= at:
        return dict(row)
    out = dict(row)
    for c in RESULT_COLUMNS:
        if c in out:
            out[c] = None
    prior = mirror.get(row["id"])
    if prior is not None and prior.get("home_goals") is not None:
        for c in MIRROR_COLUMNS:
            out[c] = prior.get(c)
    if "is_fixture" in out:
        out["is_fixture"] = out.get("home_goals") is None
    out["updated_at"] = at
    return out


def as_of_pick(row: dict, at: _dt.datetime) -> Optional[dict]:
    """Pure. A `saved_picks` row at `at`: absent if created after; its
    settlement and closing fields cleared if they were written after."""
    created = _ts(row.get("created_at"))
    if created is not None and created > at:
        return None
    out = dict(row)
    settled = _ts(out.get("settled_at"))
    if settled is not None and settled > at:
        # an unsettled pick is `result IS NULL` (models.py), never a word
        for c in SETTLEMENT_COLUMNS:
            if c in out:
                out[c] = None
    closed = _ts(out.get("closing_odds_captured_at"))
    if closed is not None and closed > at:
        for c in CLOSING_COLUMNS:
            if c in out:
                out[c] = None
    return out


def as_of_observation(row: dict, at: _dt.datetime) -> Optional[dict]:
    """Pure. A `pick_observations` row at `at`."""
    taken = _ts(row.get("taken_at"))
    if taken is not None and taken > at:
        return None
    out = dict(row)
    closed = _ts(out.get("closing_captured_at"))
    if closed is not None and closed > at:
        for c in OBS_CLOSING_COLUMNS:
            if c in out:
                out[c] = None
    return out


def written_by(row: dict, column: str, at: _dt.datetime) -> bool:
    """Pure. True when the row's own timestamp is at or before `at`."""
    v = _ts(row.get(column))
    return v is None or v <= at


def discovery_order(log_text: str) -> List[int]:
    """Pure. The order the run analysed its fixtures, from its own log.

    THE FIXTURE QUERY HAS NO ORDER BY (`get_daily_picks`), so the slate's
    order is the database's physical row order. It is frozen as part of the
    DISCOVERY OUTPUT. MEASURED 2026-12-02: the outputs did NOT depend on it
    (slate order, every unordered SELECT reversed, and concurrency 1/5/16
    all gave one hash) -- it is frozen because it is an input, not because
    it was the cause of anything. `asyncio.gather` starts the analyses in
    slate order, so the "Analyzing match N" lines ARE the slate order.
    """
    import re
    out, inside = [], False
    for line in log_text.splitlines():
        if "Run python -m src.agent.betting_agent --picks" in line:
            inside = True
        elif "Run python -m src.agent.betting_agent --update-results" in line:
            inside = False
        elif inside:
            m = re.search(r"Analyzing match (\d+)\b", line)
            if m and int(m.group(1)) not in out:
                out.append(int(m.group(1)))
    return out


def reorder(rows: List[object], order: List[int]) -> List[object]:
    """Pure. When `rows` CONTAIN every fixture in `order` (the slate query
    returns the whole slate; the analysed fixtures are the priced subset),
    the analysed ones come first in their recorded order and the rest follow
    in the database's order. Any other result is returned unchanged."""
    ids = {getattr(r, "id", None) for r in rows}
    if not order or not set(order) <= ids:
        return rows
    pos = {mid: i for i, mid in enumerate(order)}
    first = sorted((r for r in rows if r.id in pos), key=lambda r: pos[r.id])
    return first + [r for r in rows if r.id not in pos]


def _norm(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (_dt.datetime, _dt.date)):
        return v.isoformat()
    return v


def canonical(rows: Iterable[dict], fields: Tuple[str, ...],
              key: Tuple[str, ...]) -> List[dict]:
    """Pure. Rows reduced to `fields`, normalised, sorted by `key` then by
    their full content: stable whatever order the database returned."""
    out = [{f: _norm(r.get(f)) for f in fields} for r in rows]
    return sorted(out, key=lambda r: (tuple(str(r.get(k)) for k in key),
                                      json.dumps(r, sort_keys=True)))


def digest(obj) -> str:
    """Pure. sha256 of the canonical JSON serialisation."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compare_rows(expected: List[dict], got: List[dict], key: str,
                 ignore: Tuple[str, ...] = ()) -> dict:
    """Pure. Per-field match/mismatch between two canonical row lists keyed
    by `key` (one row per key). `ignore` fields are compared and reported
    under `expected_differences`, not as mismatches."""
    e = {r[key]: r for r in expected}
    g = {r[key]: r for r in got}
    fields = sorted({f for r in expected + got for f in r})
    per_field = {f: {"match": 0, "mismatch": 0} for f in fields}
    mismatches, expected_diff = [], {}
    for k in sorted(set(e) | set(g), key=str):
        a, b = e.get(k), g.get(k)
        if a is None or b is None:
            mismatches.append({"key": k, "only_in": "got" if a is None
                               else "expected"})
            continue
        for f in fields:
            same = a.get(f) == b.get(f)
            if f in ignore and not same:
                expected_diff.setdefault(f, set()).add(
                    (str(a.get(f)), str(b.get(f))))
                continue
            per_field[f]["match" if same else "mismatch"] += 1
            if not same:
                mismatches.append({"key": k, "field": f,
                                   "expected": a.get(f), "got": b.get(f)})
    return {"rows_expected": len(e), "rows_got": len(g),
            "per_field": per_field, "mismatches": mismatches,
            "expected_differences": {f: sorted(v)
                                     for f, v in expected_diff.items()}}


# ═══════════════════════════ FREEZE (host) ══════════════════════════════

def _day_dir(frozen: pathlib.Path, day: str) -> pathlib.Path:
    return frozen / day


def _mirror(models_dir: pathlib.Path) -> Dict[int, dict]:
    import pyarrow.parquet as pq
    p = models_dir / "match_history.parquet"
    if not p.exists():
        return {}
    t = pq.read_table(p, columns=["id"] + list(MIRROR_COLUMNS)).to_pylist()
    return {int(r["id"]): r for r in t}


def assemble_models(day: str, caches: pathlib.Path, out: pathlib.Path
                    ) -> List[str]:
    """The run's pick-time `data/models`: the restored cache, overlaid with
    the files its pre-pick steps rewrote (from the cache it saved)."""
    spec = DAYS[day]
    src = caches / spec["restored"] / "data" / "models"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    taken = []
    for f in spec["overlay"]:
        shutil.copy2(caches / spec["saved"] / "data" / "models" / f, out / f)
        taken.append(f)
    return taken


def freeze(day: str, caches: pathlib.Path, frozen: pathlib.Path) -> dict:
    """Build the day's frozen inputs from production (READ ONLY) and the
    exported caches. Writes nothing to production, nothing to the repo."""
    import subprocess

    from dotenv import dotenv_values
    from sqlalchemy import create_engine, select

    from src.data.models import Base

    spec = DAYS[day]
    at = _dt.datetime.fromisoformat(spec["picks_start"])
    out = _day_dir(frozen, day)
    out.mkdir(parents=True, exist_ok=True)
    models = out / "models"
    overlay = assemble_models(day, caches, models)
    mirror = _mirror(caches / spec["restored"] / "data" / "models")
    cfg = subprocess.run(["git", "show", f"{spec['sha']}:config/config.example.yaml"],
                         cwd=REPO, capture_output=True, text=True,
                         encoding="utf-8", check=True).stdout
    (out / "config.example.yaml").write_text(cfg, encoding="utf-8")
    log = subprocess.run(["gh", "run", "view", str(spec["run_id"]), "--log"],
                         cwd=REPO, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", check=True).stdout
    order = discovery_order(log)
    (out / "discovery_order.json").write_text(json.dumps(order),
                                              encoding="utf-8")

    url =os.environ.get("DATABASE_URL") or dotenv_values(
        REPO / ".env").get("DATABASE_URL")
    prod = create_engine(url)
    db_path = out / "db.sqlite"
    if db_path.exists():
        db_path.unlink()
    lite = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(lite)

    rules = {
        "teams": lambda r: r if written_by(r, "created_at", at) else None,
        "matches": lambda r: as_of_match(r, at, mirror),
        "odds": lambda r: r if written_by(r, "timestamp", at) else None,
        "odds_snapshots": lambda r: r if written_by(r, "observed_at", at)
        else None,
        "saved_picks": lambda r: as_of_pick(r, at),
        "pick_observations": lambda r: as_of_observation(r, at),
        "shadow_picks": lambda r: r if written_by(r, "created_at", at)
        else None,
        "pick_runs": lambda r: r if written_by(r, "recorded_at", at)
        else None,
        "injuries": lambda r: r,          # no history: as now, stated below
        "injury_observations": lambda r: r if written_by(r, "observed_at", at)
        else None,
        "players": lambda r: r,
        "api_budget": lambda r: r if written_by(r, "updated_at", at)
        else None,
        # Stage 51: the OddsPapi pull. Rows written before the pick step,
        # plus -- only on a day marked `oddspapi_pull_first` -- the day's own
        # pull, which production fetched minutes AFTER the pick step and
        # s5.25 fetches before it.
        "oddspapi_probe": lambda r: r if (
            written_by(r, "fetched_at", at)
            or (spec.get("oddspapi_pull_first")
                and str(r.get("probe_day")) == day)) else None,
        "oddspapi_probe_runs": lambda r: r if (
            written_by(r, "recorded_at", at)
            or (spec.get("oddspapi_pull_first")
                and str(r.get("probe_day")) == day)) else None,
    }
    counts, digests, notes = {}, {}, {}
    from sqlalchemy import inspect as _inspect
    _prod_cols = {t: {c["name"] for c in _inspect(prod).get_columns(t)}
                  for t in rules}
    for name, rule in rules.items():
        table = Base.metadata.tables[name]
        # Only the columns production HAS: a column a branch adds (Stage 51's
        # composition record) does not exist there until its first run
        # migrates it, and the frozen copy leaves it NULL, as production's
        # rows would be.
        cols = [c for c in table.columns if c.name in _prod_cols[name]]
        with prod.connect() as c:
            rows = [dict(r._mapping) for r in c.execute(select(*cols))]
        kept = [x for x in (rule(r) for r in rows) if x is not None]
        if name == "injuries":
            notes["injuries_updated_after"] = sum(
                1 for r in rows if not written_by(r, "updated_at", at))
        if name == "matches":
            notes["matches_reverted"] = sum(
                1 for r in rows if written_by(r, "created_at", at)
                and not written_by(r, "updated_at", at))
        with lite.begin() as c:
            if kept:
                c.execute(table.insert(), kept)
        counts[name] = {"prod": len(rows), "frozen": len(kept)}
        digests[name] = digest(canonical(
            kept, tuple(sorted(kept[0])) if kept else (), ("id",)))

    expected = stored_outputs(prod, day, at)
    (out / "expected.json").write_text(json.dumps(expected, indent=1,
                                                  default=str),
                                       encoding="utf-8")
    manifest = {"day": day, **{k: v for k, v in spec.items()},
                "overlay_files": overlay, "counts": counts,
                "discovery_order_digest": digest(order),
                "fixtures_in_order": len(order),
                "input_digests": digests, "notes": notes,
                "models_digest": {f.name: hashlib.sha256(
                    f.read_bytes()).hexdigest()[:16]
                    for f in sorted(models.iterdir()) if f.is_file()},
                "config_digest": hashlib.sha256(cfg.encode()).hexdigest()[:16],
                "expected_hash": digest(expected)}
    (out / "inputs.json").write_text(json.dumps(manifest, indent=1,
                                                default=str), encoding="utf-8")
    return manifest


def stored_outputs(engine, day: str, at: _dt.datetime) -> dict:
    """What production holds for the run being replayed: its picks, its
    shadow picks, its pick_runs row -- each written by THAT run (after
    `at`, within the hour)."""
    from sqlalchemy import select

    from src.data.models import PickRun, SavedPick, ShadowPick
    d = _dt.date.fromisoformat(day)
    until = at + _dt.timedelta(hours=1)

    from sqlalchemy import inspect as _inspect

    def rows(model, col):
        t = model.__table__
        # only the columns production HAS (see `freeze`)
        have = {c["name"] for c in _inspect(engine).get_columns(t.name)}
        cols = [c for c in t.columns if c.name in have]
        with engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(
                select(*cols).where(t.c.pick_date == d,
                                    getattr(t.c, col) > at,
                                    getattr(t.c, col) <= until))]
    return {
        "picks": canonical(rows(SavedPick, "created_at"), PICK_FIELDS,
                           ("match_id", "market", "selection")),
        "shadow_picks": canonical(rows(ShadowPick, "created_at"),
                                  SHADOW_FIELDS, ("match_id",)),
        "pick_runs": canonical(rows(PickRun, "recorded_at"), RUN_FIELDS,
                               ("pick_date",)),
    }


# ═══════════════════════════ RUN (container) ════════════════════════════

def config_overlay() -> Dict[str, object]:
    """The manifest's declared overlay: {dotted key: value}. Empty if none."""
    if not MANIFEST.exists():
        return {}
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return dict((man.get("config_overlay") or {}).get("settings") or {})


def apply_overlay(cfg: dict, overlay: Dict[str, object]) -> dict:
    """Pure. `cfg` with each dotted key of `overlay` set (a copy)."""
    out = json.loads(json.dumps(cfg))
    for key, value in sorted(overlay.items()):
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def run(day: str, frozen: pathlib.Path, work: pathlib.Path) -> dict:
    """Replay the day's `--picks --force` from its frozen inputs. Clock
    frozen at the pick step's start, network blocked, Telegram captured.
    Returns the canonical output (picks, shadow picks, pick_runs, card)."""
    import asyncio
    import socket

    import time_machine
    import yaml

    src = _day_dir(frozen, day)
    spec = DAYS[day]
    at = _dt.datetime.fromisoformat(spec["picks_start"])
    # the clock the replay starts at (diagnostic override: HARNESS_AT)
    clock_at = _dt.datetime.fromisoformat(os.environ.get("HARNESS_AT")
                                          or spec["picks_start"])
    if work.exists():
        shutil.rmtree(work)
    (work / "data").mkdir(parents=True)
    (work / "config").mkdir()
    (work / "logs").mkdir()
    # Diagnostic (Stage 47): HARNESS_NO_MODELS=1 replays the day as if the
    # betting-models cache had MISSED and the retrain had failed -- an empty
    # data/models/, so no ML pickles, calibration, weights or history mirror.
    if os.environ.get("HARNESS_NO_MODELS") == "1":
        (work / "data" / "models").mkdir()
    else:
        shutil.copytree(src / "models", work / "data" / "models")
    db = work / "data" / "football_betting.db"
    shutil.copy2(src / "db.sqlite", db)
    cfg = yaml.safe_load((src / "config.example.yaml").read_text(
        encoding="utf-8"))
    # THE CONFIG OVERLAY (Stage 51): settings a cohort change adds, applied on
    # top of EVERY day's frozen config, so a replay measures the change and
    # nothing else the day's own config differed in. Declared, with its
    # reason, in the manifest (`config_overlay`); HARNESS_NO_OVERLAY=1
    # replays the frozen config alone, for the before/after comparison.
    overlay = {} if os.environ.get("HARNESS_NO_OVERLAY") == "1"         else config_overlay()
    cfg = apply_overlay(cfg, overlay)
    cfg.setdefault("database", {})["sqlite_path"] = str(db)
    cfg.setdefault("notifications", {})["telegram_enabled"] = True
    (work / "config" / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (work / "config" / "config.example.yaml").write_text(
        yaml.safe_dump(apply_overlay(yaml.safe_load(
            (src / "config.example.yaml").read_text(encoding="utf-8")),
            overlay), sort_keys=False), encoding="utf-8")

    for k in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY",
              "TELEGRAM_OPERATOR_CHAT_ID"):
        os.environ.pop(k, None)
    # PRODUCTION IS UNREACHABLE BY CONSTRUCTION, three ways: the container
    # runs with no network; `load_dotenv` (called at import by the agent)
    # is a no-op here; and DATABASE_URL is PRESENT AND EMPTY, which
    # `load_dotenv` never overrides. The first replay reached for Supabase
    # through `.env` and only the missing network stopped it.
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    os.environ["DATABASE_URL"] = ""
    os.environ.update({
        "BETTING_AGENT_ALLOW_SQLITE": "1",
        "BETTING_AGENT_ALLOW_DEFAULT_HMAC": "1", "MODEL_HMAC_KEY": "",
        "TELEGRAM_BOT_TOKEN": "harness-not-a-token",
        "TELEGRAM_CHAT_ID": "harness-client-chat",
        "PYTHONIOENCODING": "utf-8"})

    def _blocked(self, *a, **k):
        raise OSError("selection harness: network blocked")
    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = lambda *a, **k: _blocked(None)

    sys.path.insert(0, str(REPO))
    os.chdir(work)
    from src.reporting import telegram_bot as tb
    card: List[str] = []

    async def _capture(self, text, to=None):
        card.append(text)
        return tb.ChunkOutcome(ok=True, attempted=True, attempts=1)
    tb.TelegramNotifier._send_one = _capture

    # THE DISCOVERY ORDER, frozen: the one query that returns exactly the
    # day's fixture set is answered in the order the run saw it.
    from sqlalchemy.orm import Query
    order = json.loads((src / "discovery_order.json").read_text())
    _all = Query.all
    Query.all = lambda self: reorder(_all(self), order)

    # DIAGNOSTICS, off by default. HARNESS_REVERSE reverses every SELECT that
    # has no ORDER BY (SQLite's own pragma for exactly this test), so any
    # dependence on unordered row order shows as a different output.
    # HARNESS_DUMP records every predictor call.
    if os.environ.get("HARNESS_REVERSE"):
        from sqlalchemy import event
        from sqlalchemy.engine import Engine

        @event.listens_for(Engine, "connect")
        def _reverse(dbapi_conn, _rec):
            dbapi_conn.execute("PRAGMA reverse_unordered_selects = ON")
    # THE ENGINE'S TIE ORDER, emulated. Feature queries order by
    # `match_date DESC LIMIT n` with no tie-breaker (e.g. the league's last
    # 200 matches; Scotland's 200th kickoff, 2026-01-10 15:00, is shared by
    # 4 matches and 1 makes the cut). WHICH one is the engine's choice:
    # Postgres (backward scan of ix_matches_match_date) returned ties in
    # ascending id, SQLite returns them descending. Measured 2026-12-02 by a
    # controlled flip: `asc` reproduces all 16 of 12-02's shadow picks
    # exactly, `desc` leaves 5 off by 0.0003-0.0007. `asc` (= ENGINE_TIES)
    # is the default; HARNESS_TIES overrides it for diagnosis
    # (asc|desc|pgpos_asc|pgpos_desc -- the last two order by the rows'
    # physical position in production, `pg_order.json`, which measured the
    # same as `asc`).
    ties = os.environ.get("HARNESS_TIES") or ENGINE_TIES
    if ties in ("asc", "desc", "pgpos_asc", "pgpos_desc"):
        from sqlalchemy import literal_column
        from sqlalchemy.orm import Query as _Q

        from src.data.models import Match as _M
        _ob = _Q.order_by
        if ties.startswith("pgpos"):
            import sqlite3
            pos = json.loads((src / "pg_order.json").read_text())
            with sqlite3.connect(db) as _c:
                _c.execute("CREATE TABLE IF NOT EXISTS harness_pg_order "
                           "(id INTEGER PRIMARY KEY, pos INTEGER)")
                _c.executemany("INSERT OR REPLACE INTO harness_pg_order "
                               "VALUES (?, ?)",
                               [(int(k), v) for k, v in pos.items()])
            _expr = literal_column("(SELECT pos FROM harness_pg_order p "
                                   "WHERE p.id = matches.id)")
            _tie = _expr.asc() if ties == "pgpos_asc" else _expr.desc()
        else:
            _tie = _M.id.asc() if ties == "asc" else _M.id.desc()

        def _order_by(self, *cl, **kw):
            if any("match_date" in str(c) for c in cl) and not any(
                    "matches.id" in str(c) for c in cl):
                cl = cl + (_tie,)
            return _ob(self, *cl, **kw)
        _Q.order_by = _order_by
    dump: List[dict] = []
    if os.environ.get("HARNESS_DUMP"):
        from src.models import ensemble as _ens
        _predict = _ens.EnsemblePredictor.predict

        def _rec_predict(self, home, away, fv, *a, **k):
            p = _predict(self, home, away, fv, *a, **k)
            dump.append({"home": home, "away": away,
                         "names": list(k.get("feature_names") or []),
                         "vector": [float(x) for x in list(fv)],
                         "predictions": json.loads(json.dumps(
                             p, default=str))})
            return p
        _ens.EnsemblePredictor.predict = _rec_predict

    # HARNESS_LEGS records every live confident_value CANDIDATE (each leg
    # `legs_for_fixture` returns, qualifying or not): the blended p and the
    # taken price the rule compares with p_min and the price floor.
    legs: List[dict] = []
    if os.environ.get("HARNESS_LEGS"):
        from src.betting import confident_value as _cvmod
        _lff = _cvmod.legs_for_fixture

        def _rec_legs(*a, **k):
            out = _lff(*a, **k)
            for lg in out:
                legs.append({"fixture": lg.fixture, "selection": lg.selection,
                             "key": [str(x) for x in lg.key], "p": lg.p,
                             "taken": lg.taken, "fair": lg.fair})
            return out
        _cvmod.legs_for_fixture = _rec_legs

    from src.agent import betting_agent as ba
    sys.argv = ["betting_agent", "--picks", "--force"]
    with time_machine.travel(clock_at, tick=True):
        asyncio.run(ba.main())

    from sqlalchemy import create_engine, select

    from src.data.models import PickRun, SavedPick, ShadowPick
    eng = create_engine(f"sqlite:///{db}")
    d = _dt.date.fromisoformat(day)

    def rows(model, col):
        t = model.__table__
        with eng.connect() as c:
            return [dict(r._mapping) for r in c.execute(
                select(t).where(t.c.pick_date == d,
                                getattr(t.c, col) > at))]
    out = {
        "picks": canonical(rows(SavedPick, "created_at"), PICK_FIELDS,
                           ("match_id", "market", "selection")),
        "shadow_picks": canonical(rows(ShadowPick, "created_at"),
                                  SHADOW_FIELDS, ("match_id",)),
        "pick_runs": canonical(rows(PickRun, "recorded_at"), RUN_FIELDS,
                               ("pick_date",)),
        "card": card,
    }
    # Stage 51 step 4: the composition record, under its OWN key, so a hash
    # that moved only because the record was added is told apart from one that
    # moved because a pick did (`output_hash` of the rest is unchanged).
    if hasattr(ShadowPick, "anchor_source"):
        comp = ("anchor_source", "taken_source")
        out["composition"] = {
            "picks": canonical(rows(SavedPick, "created_at"),
                               ("match_id", "selection") + comp,
                               ("match_id",)),
            "shadow_picks": canonical(rows(ShadowPick, "created_at"),
                                      ("match_id", "selection") + comp,
                                      ("match_id",)),
            "price_sources": [r.get("price_sources") for r in
                              rows(PickRun, "recorded_at")]}
    if legs:
        tag = os.environ.get("HARNESS_TAG", "default")
        (src / f"legs_{tag}.json").write_text(json.dumps(legs, default=str),
                                              encoding="utf-8")
    if dump:
        (work / "dump.json").write_text(json.dumps(dump, default=str),
                                        encoding="utf-8")
        shutil.copy2(work / "dump.json", src / (
            "dump_reverse.json" if os.environ.get("HARNESS_REVERSE")
            else "dump.json"))
    return out


def compare(day: str, frozen: pathlib.Path, got: dict) -> dict:
    """Per-field faithfulness of a replay against the stored outputs."""
    exp = json.loads((_day_dir(frozen, day) / "expected.json").read_text(
        encoding="utf-8"))
    pk = lambda rs: [dict(r, _k=f"{r['match_id']}|{r['market']}|"
                     f"{r['selection']}") for r in rs]
    return {
        "picks": compare_rows(pk(exp["picks"]), pk(got["picks"]), "_k",
                              VERSION_FIELDS),
        "shadow_picks": compare_rows(exp["shadow_picks"],
                                     got["shadow_picks"], "match_id",
                                     VERSION_FIELDS),
        "pick_runs": compare_rows(exp["pick_runs"], got["pick_runs"],
                                  "pick_date", VERSION_FIELDS),
    }


def output_hash(got: dict) -> str:
    """The differential hash: everything the replay produced, card included."""
    return digest(got)


def faithfulness(cmp: dict) -> dict:
    """Pure. Per stored table: rows, fields compared, and the fields that
    did not match with their counts; expected differences listed apart."""
    out = {}
    for table, x in cmp.items():
        out[table] = {
            "rows_stored": x["rows_expected"], "rows_replayed": x["rows_got"],
            "fields": len(x["per_field"]),
            "fields_exact": sorted(f for f, v in x["per_field"].items()
                                   if not v["mismatch"]),
            "fields_off": {f: v for f, v in x["per_field"].items()
                           if v["mismatch"]},
            "max_abs_diff": max((abs(m["expected"] - m["got"])
                                 for m in x["mismatches"]
                                 if isinstance(m.get("expected"), (int, float))
                                 and isinstance(m.get("got"), (int, float))),
                                default=0.0),
            "missing_rows": [m for m in x["mismatches"] if "only_in" in m],
            "expected_differences": x["expected_differences"],
        }
    return out


def record(days: List[str], frozen: pathlib.Path) -> dict:
    """Write the manifest: per day, the input digests, the output hash and
    the measured faithfulness. Aggregates and hashes only -- no odds."""
    man = json.loads(MANIFEST.read_text(encoding="utf-8")) \
        if MANIFEST.exists() else {}
    man["engine_ties"] = ENGINE_TIES
    man["image"] = ("python:3.11.18-slim-bookworm + libgomp1 + "
                    "scripts/harness/pins.txt (CI's installed set, "
                    "2026-12-02)")
    man.setdefault("days", {})
    for day in days:
        d = _day_dir(frozen, day)
        inputs = json.loads((d / "inputs.json").read_text(encoding="utf-8"))
        got = json.loads((d / "got.json").read_text(encoding="utf-8"))
        # FAITHFULNESS IS ABOUT THE HARNESS, NOT THE CHANGE: how closely a
        # replay of the code PRODUCTION RAN reproduces what production
        # stored. Once a cohort change is on the branch (Stage 51) the
        # replayed code is no longer that code, so the measurement is read
        # from `got_production_code.json` -- the same day replayed on the
        # unchanged code -- and the change's own distance from production is
        # kept beside it, under its own name.
        base = d / "got_production_code.json"
        faithful = json.loads(base.read_text(encoding="utf-8")) \
            if base.exists() else got
        man["days"][day] = {
            "shape": DAYS[day]["shape"], "run_id": DAYS[day]["run_id"],
            "sha": DAYS[day]["sha"], "picks_start": DAYS[day]["picks_start"],
            "caches": [DAYS[day]["restored"], DAYS[day]["saved"]],
            "overlay_files": inputs["overlay_files"],
            "input_counts": {k: v["frozen"] for k, v in
                             inputs["counts"].items()},
            "input_digests": inputs["input_digests"],
            "models_digest": inputs["models_digest"],
            "config_digest": inputs["config_digest"],
            "discovery_order_digest": inputs["discovery_order_digest"],
            "expected_hash": inputs["expected_hash"],
            "output_hash": output_hash(got),
            "faithfulness": faithfulness(compare(day, frozen, faithful)),
            "production_code_hash": output_hash(faithful),
            "change_vs_production": faithfulness(compare(day, frozen, got)),
        }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=1, sort_keys=True,
                                   default=str) + "\n", encoding="utf-8")
    return man


# ── VERIFY MUST PROVE A FRESH REPLAY. Stage 45, 2026-12-03. ───────────────

EXIT_MATCH, EXIT_MISMATCH, EXIT_REPLAY_FAILED, EXIT_ENV_MISSING = 0, 1, 2, 3
MATCH, MISMATCH, REPLAY_FAILED, STALE = (
    "MATCH", "MISMATCH", "REPLAY_FAILED", "STALE")
RUN_FILE = "run.json"
#: The tag `run-and-verify` runs: `docker build -t selection-harness
#: scripts/harness`.
DEFAULT_IMAGE = "selection-harness"
#: The container writes `got.json` through a bind mount, so its mtime comes
#: from the Docker VM's clock. Allowed skew against the host's start time. A
#: stale output is minutes to days old, and the run id is the primary check.
CLOCK_SKEW_S = 60
#: One day's replay takes about a minute; this is the ceiling.
REPLAY_TIMEOUT_S = 1800


def new_run_id(now: _dt.datetime) -> str:
    """The invocation's start, UTC, plus a random nonce."""
    import secrets
    return f"{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(8)}"


def judge(*, rc: Optional[int], run_meta: Optional[dict],
          got: Optional[dict], got_mtime: Optional[float], run_id: str,
          started: _dt.datetime, expected_hash: str) -> Tuple[str, str]:
    """Pure. One day's verdict and its reason. MATCH only for an output this
    invocation's replay wrote, whose hash equals the manifest's."""
    if rc is None or rc != 0:
        return REPLAY_FAILED, f"the replay exited {rc}"
    if got is None or run_meta is None:
        return REPLAY_FAILED, "the replay produced no output"
    if run_meta.get("run_id") != run_id:
        return STALE, (f"the output carries run id "
                       f"{run_meta.get('run_id')!r}, not this replay's")
    if run_meta.get("started_at") != started.isoformat():
        return STALE, "the output's start time is not this replay's"
    if got_mtime is None or got_mtime < started.timestamp() - CLOCK_SKEW_S:
        return STALE, "the output is older than this replay's start"
    h = output_hash(got)
    if run_meta.get("output_hash") != h:
        return STALE, "the output does not match its own run record"
    if h != expected_hash:
        return MISMATCH, f"output hash {h[:12]} != manifest {expected_hash[:12]}"
    return MATCH, f"output hash {h[:12]}, run {run_id}"


def exit_code(states: Dict[str, str], env_missing: Optional[str]) -> int:
    """Pure. Environment missing outranks a failed replay, which outranks a
    mismatch. No day judged at all is never a pass."""
    if env_missing or not states:
        return EXIT_ENV_MISSING
    if any(v in (REPLAY_FAILED, STALE) for v in states.values()):
        return EXIT_REPLAY_FAILED
    if any(v == MISMATCH for v in states.values()):
        return EXIT_MISMATCH
    return EXIT_MATCH


def _run_command(cmd: List[str]) -> Tuple[int, str]:
    """(exit code, stdout+stderr). A command that cannot start is -1."""
    import subprocess
    try:
        p = subprocess.run(cmd, capture_output=True, encoding="utf-8",
                           errors="replace",
                           timeout=REPLAY_TIMEOUT_S)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, type(exc).__name__


def environment_problem(days: List[str], frozen: pathlib.Path, image: str,
                        runner=_run_command) -> Optional[str]:
    """What is missing for a replay, or None."""
    rc, _out = runner(["docker", "version", "--format",
                       "{{.Server.Version}}"])
    if rc != 0:
        return "Docker unavailable (the daemon did not answer)"
    rc, _out = runner(["docker", "image", "inspect", image])
    if rc != 0:
        return (f"harness image {image!r} not found "
                f"(docker build -t {image} scripts/harness)")
    absent = [d for d in days if not _day_dir(frozen, d).is_dir()]
    if absent:
        return f"frozen inputs absent for {', '.join(absent)}"
    return None


def _read_outputs(frozen: pathlib.Path, day: str):
    d = _day_dir(frozen, day)
    got_p, run_p = d / "got.json", d / RUN_FILE
    got = run_meta = mtime = None
    try:
        got = json.loads(got_p.read_text(encoding="utf-8"))
        mtime = got_p.stat().st_mtime
    except (OSError, ValueError):
        pass
    try:
        run_meta = json.loads(run_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return got, run_meta, mtime


def run_and_verify(days: Optional[List[str]], frozen: pathlib.Path,
                   image: str = DEFAULT_IMAGE, runner=_run_command,
                   now=None) -> Tuple[int, List[str]]:
    """Replay every day in a fresh container and verify, in one step.
    Returns (exit code, report lines)."""
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    days = list(days or sorted(man["days"]))
    problem = environment_problem(days, frozen, image, runner)
    if problem:
        return EXIT_ENV_MISSING, [
            f"ENVIRONMENT MISSING: {problem}. Nothing was replayed; this is "
            f"NOT a pass."]
    started = (now or (lambda: _dt.datetime.now(_dt.timezone.utc)))()
    rid = new_run_id(started)
    states, lines = {}, [f"run {rid}, started {started.isoformat()}"]
    for day in days:
        rc, out = runner([
            "docker", "run", "--rm", "--network", "none",
            "-v", f"{REPO}:/repo:ro", "-v", f"{frozen}:/frozen",
            "-e", "PYTHONPATH=/repo", "-w", "/repo", image,
            "python", "-m", "scripts.selection_harness", "run",
            "--day", day, "--frozen", "/frozen", "--work", "/tmp/h",
            "--run-id", rid, "--started", started.isoformat()])
        got, run_meta, mtime = _read_outputs(frozen, day)
        state, why = judge(rc=rc, run_meta=run_meta, got=got,
                           got_mtime=mtime, run_id=rid, started=started,
                           expected_hash=man["days"][day]["output_hash"])
        states[day] = state
        lines.append(f"{day}: {state} -- {why}")
    code = exit_code(states, None)
    lines.append({EXIT_MATCH: "ALL DAYS REPLAYED FRESH AND MATCHED",
                  EXIT_MISMATCH: "MISMATCH: a fresh replay differs from the "
                                 "manifest",
                  EXIT_REPLAY_FAILED: "REPLAY FAILED: at least one day was "
                                      "not replayed fresh"}[code])
    return code, lines


def verify(days: List[str], frozen: pathlib.Path, run_id: str,
           started: _dt.datetime) -> Dict[str, Tuple[str, str]]:
    """The judgement alone, for outputs a replay with `run_id` and `started`
    wrote. `run-and-verify` is the proof; this exists to re-read it."""
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = {}
    for day in days:
        got, run_meta, mtime = _read_outputs(frozen, day)
        out[day] = judge(rc=0, run_meta=run_meta, got=got, got_mtime=mtime,
                         run_id=run_id, started=started,
                         expected_hash=man["days"][day]["output_hash"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("freeze", "run", "compare", "record",
                                      "verify", "run-and-verify"))
    ap.add_argument("--day", action="append")
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--run-id")
    ap.add_argument("--started")
    ap.add_argument("--frozen", type=pathlib.Path, default=DEFAULT_FROZEN)
    ap.add_argument("--caches", type=pathlib.Path)
    ap.add_argument("--work", type=pathlib.Path,
                    default=pathlib.Path("/tmp/selection-harness"))
    a = ap.parse_args(argv)
    if a.phase == "run-and-verify":
        code, lines = run_and_verify(a.day, a.frozen, a.image)
        print("\n".join(lines))
        return code
    if not a.day:
        ap.error(f"{a.phase} needs --day")
    if a.phase == "record":
        man = record(a.day, a.frozen)
        for day in a.day:
            print(day, man["days"][day]["output_hash"])
        return 0
    if a.phase == "verify":
        if not (a.run_id and a.started):
            print("verify needs --run-id and --started: the run it is "
                  "verifying. Without them it would read whatever output is "
                  "on disk. Use run-and-verify.")
            return EXIT_REPLAY_FAILED
        res = verify(a.day, a.frozen, a.run_id,
                     _dt.datetime.fromisoformat(a.started))
        for day, (state, why) in res.items():
            print(f"{day}: {state} -- {why}")
        return exit_code({d: st for d, (st, _w) in res.items()}, None)
    for day in a.day:
        if a.phase == "freeze":
            m = freeze(day, a.caches, a.frozen)
            print(json.dumps({k: m[k] for k in ("day", "counts", "notes",
                                                "expected_hash")},
                             default=str))
        elif a.phase == "run":
            got = run(day, a.frozen, a.work / day)
            p = _day_dir(a.frozen, day) / "got.json"
            p.write_text(json.dumps(got, indent=1, default=str),
                         encoding="utf-8")
            # Stage 45: the run record, written AFTER the output, so a run
            # that dies mid-way leaves the previous record, which then fails
            # verification by run id.
            started = a.started or _dt.datetime.now(
                _dt.timezone.utc).isoformat()
            (_day_dir(a.frozen, day) / RUN_FILE).write_text(json.dumps({
                "run_id": a.run_id or new_run_id(
                    _dt.datetime.fromisoformat(started)),
                "started_at": started, "day": day,
                "output_hash": output_hash(got),
                "finished_at": _dt.datetime.now(
                    _dt.timezone.utc).isoformat()}, indent=1),
                encoding="utf-8")
            print(f"HARNESS {day} output_hash={output_hash(got)} "
                  f"picks={len(got['picks'])} "
                  f"shadow={len(got['shadow_picks'])} "
                  f"runs={[r['outcome'] for r in got['pick_runs']]} "
                  f"card_parts={len(got['card'])}")
        else:
            got = json.loads((_day_dir(a.frozen, day) / "got.json")
                             .read_text(encoding="utf-8"))
            print(json.dumps({"day": day, **compare(day, a.frozen, got)},
                             indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
