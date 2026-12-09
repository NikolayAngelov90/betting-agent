"""The selection harness's pure parts. Stage 40, Step 1. NOT capture-critical.

The harness replays whole days through the real `--picks` path (that is its
own job, in its container, from frozen inputs that never enter the repo).
What is tested here is what decides WHICH inputs it replays and HOW it
judges the result: the as-of rules that put a production row back the way it
was at the pick step, the canonical form and its hash, the per-field
comparison, the discovery order read from a run log, and the manifest.
"""
import datetime as dt
import json
import pathlib
import random
from types import SimpleNamespace

import scripts.selection_harness as sh

AT = dt.datetime(2026, 12, 2, 8, 48, 49)
BEFORE = AT - dt.timedelta(hours=1)
AFTER = AT + dt.timedelta(minutes=20)


def _match(**k):
    row = {"id": 7, "created_at": BEFORE, "updated_at": BEFORE,
           "match_date": dt.datetime(2026, 12, 1, 19, 45), "league": "x/y",
           "referee": "R. Ref", "home_goals": 2, "away_goals": 1,
           "home_xg": 1.4, "away_xg": 0.9, "home_shots": 12,
           "is_fixture": False}
    row.update(k)
    return row


# ── matches as of the pick step ─────────────────────────────────────────────

def test_a_match_UNCHANGED_since_the_pick_is_kept_as_is():
    r = _match()
    assert sh.as_of_match(r, AT, {}) == r


def test_a_match_CREATED_after_the_pick_did_not_exist():
    assert sh.as_of_match(_match(created_at=AFTER), AT, {}) is None


def test_a_match_SCORED_after_the_pick_goes_back_to_UNSCORED():
    got = sh.as_of_match(_match(updated_at=AFTER), AT, {})
    assert got["home_goals"] is None and got["away_goals"] is None
    assert got["home_shots"] is None and got["home_xg"] is None
    assert got["is_fixture"] is True
    # schedule and officiating columns have no history: kept (measured --
    # clearing the referee made 11-28 WORSE, 2 -> 20 mismatches)
    assert got["referee"] == "R. Ref" and got["league"] == "x/y"


def test_a_match_REWRITTEN_after_the_pick_takes_its_result_from_the_MIRROR():
    mirror = {7: {"home_goals": 1, "away_goals": 1, "home_xg": 0.8,
                  "away_xg": 1.1}}
    got = sh.as_of_match(_match(updated_at=AFTER), AT, mirror)
    assert (got["home_goals"], got["away_goals"]) == (1, 1)
    assert (got["home_xg"], got["away_xg"]) == (0.8, 1.1)
    assert got["is_fixture"] is False


# ── picks and observations as of the pick step ─────────────────────────────

def test_a_pick_SETTLED_after_the_pick_step_is_PENDING_then():
    row = {"created_at": BEFORE, "settled_at": AFTER, "result": "win",
           "actual_home_goals": 2, "actual_away_goals": 0,
           "model_result": "win", "closing_odds_captured_at": None}
    got = sh.as_of_pick(row, AT)
    # pending is `result IS NULL` in this schema, never a word
    assert got["result"] is None and got["settled_at"] is None
    assert got["actual_home_goals"] is None and got["model_result"] is None


def test_a_pick_settled_BEFORE_keeps_its_result_and_a_LATER_pick_is_absent():
    row = {"created_at": BEFORE, "settled_at": BEFORE, "result": "loss",
           "closing_odds_captured_at": AFTER, "closing_odds": 1.9}
    got = sh.as_of_pick(row, AT)
    assert got["result"] == "loss"
    assert got["closing_odds"] is None, "a close captured later was not known"
    assert sh.as_of_pick(dict(row, created_at=AFTER), AT) is None


def test_an_observation_is_cut_the_same_way():
    row = {"taken_at": BEFORE, "closing_captured_at": AFTER,
           "closing_odds": 2.0, "closing_status": "ok"}
    got = sh.as_of_observation(row, AT)
    assert got["closing_odds"] is None and got["closing_status"] is None
    assert sh.as_of_observation(dict(row, taken_at=AFTER), AT) is None


# ── canonical form, hash, comparison ────────────────────────────────────────

def test_the_CANONICAL_form_does_not_depend_on_the_database_order():
    rows = [{"match_id": i, "market": "1X2", "p": i / 10, "noise": "x"}
            for i in range(20)]
    a = sh.canonical(rows, ("match_id", "market", "p"), ("match_id",))
    shuffled = rows[:]
    random.Random(4).shuffle(shuffled)
    b = sh.canonical(shuffled, ("match_id", "market", "p"), ("match_id",))
    assert a == b and sh.digest(a) == sh.digest(b)
    assert "noise" not in a[0], "a field outside the list leaked in"


def test_the_DIGEST_moves_with_any_value():
    a = [{"match_id": 1, "p": 0.5432}]
    assert sh.digest(a) != sh.digest([{"match_id": 1, "p": 0.5433}])


def test_COMPARE_counts_per_field_and_keeps_EXPECTED_differences_apart():
    exp = [{"k": 1, "p": 0.5, "model_version": "a.5bca73"},
           {"k": 2, "p": 0.6, "model_version": "a.5bca73"}]
    got = [{"k": 1, "p": 0.5, "model_version": "a.7a2a20"},
           {"k": 2, "p": 0.61, "model_version": "a.7a2a20"},
           {"k": 3, "p": 0.7, "model_version": "a.7a2a20"}]
    r = sh.compare_rows(exp, got, "k", ignore=("model_version",))
    assert r["per_field"]["p"] == {"match": 1, "mismatch": 1}
    assert r["per_field"]["model_version"] == {"match": 0, "mismatch": 0}
    assert r["expected_differences"]["model_version"] == [
        ("a.5bca73", "a.7a2a20")]
    assert {"key": 3, "only_in": "got"} in r["mismatches"]


def test_FAITHFULNESS_summarises_without_carrying_values():
    cmp = {"shadow_picks": sh.compare_rows(
        [{"k": 1, "p": 0.5}], [{"k": 1, "p": 0.5003}], "k")}
    f = sh.faithfulness(cmp)["shadow_picks"]
    assert f["fields_off"] == {"p": {"match": 0, "mismatch": 1}}
    assert abs(f["max_abs_diff"] - 0.0003) < 1e-12
    assert "mismatches" not in f, "the manifest must carry counts, not rows"


# ── the discovery order, read from the run's own log ────────────────────────

LOG = "\n".join([
    "x\tRun tests\t... Analyzing match 1 ...",
    "x\tpicks\t2026Z ##[group]Run python -m src.agent.betting_agent --picks --force",
    "x\tpicks\t... Analyzing match 54616",
    "x\tpicks\t... Analyzing match 54613",
    "x\tpicks\t... Analyzing match 54616",
    "x\tpost\t2026Z ##[group]Run python -m src.agent.betting_agent --update-results",
    "x\tpost\t... Analyzing match 99",
])


def test_DISCOVERY_ORDER_is_the_picks_step_only_in_first_seen_order():
    assert sh.discovery_order(LOG) == [54616, 54613]


def test_REORDER_applies_to_the_slate_and_leaves_every_other_query_alone():
    rows = [SimpleNamespace(id=i) for i in (5, 4, 3, 2, 1)]
    got = sh.reorder(rows, [2, 4])
    assert [r.id for r in got] == [2, 4, 5, 3, 1]
    other = [SimpleNamespace(id=i) for i in (9, 8)]
    assert sh.reorder(other, [2, 4]) is other


# ── the days and the manifest ───────────────────────────────────────────────

def test_the_FROZEN_DAYS_have_their_registered_shapes():
    """Three days from Stage 40; 12-06 added by Stage 51 step 3, the one with
    fixtures only OddsPapi prices. It is the ONLY day whose pull, made after
    the card in production, is frozen as if it had run first."""
    assert set(sh.DAYS) == {"2026-11-28", "2026-11-29", "2026-12-02",
                            "2026-12-06"}
    assert [d for d, s in sh.DAYS.items() if s.get("oddspapi_pull_first")] \
        == ["2026-12-06"]
    assert sh.DAYS["2026-11-29"]["overlay"] == (), (
        "11-29 settled 0 and did not retrain: its restored cache IS its state")
    assert set(sh.SETTLE_FILES) <= set(sh.DAYS["2026-11-28"]["overlay"])
    assert set(sh.TRAIN_FILES) <= set(sh.DAYS["2026-12-02"]["overlay"])
    assert sh.ENGINE_TIES == "asc"


def test_the_CONFIG_OVERLAY_sets_dotted_keys_on_a_COPY():
    cfg = {"a": {"b": 1}, "c": 2}
    out = sh.apply_overlay(cfg, {"a.b": 5, "a.d.e": [1]})
    assert out == {"a": {"b": 5, "d": {"e": [1]}}, "c": 2}
    assert cfg == {"a": {"b": 1}, "c": 2}


def test_the_DECLARED_overlay_IS_the_deployed_config():
    """The overlay carries the settings a cohort change adds, so a replay on
    an older day runs THE DEPLOYED values, with its reason beside it."""
    import yaml
    man = json.loads(pathlib.Path(sh.MANIFEST).read_text(encoding="utf-8"))
    ov = man["config_overlay"]
    assert ov["reason"] and ov["settings"]
    cfg = yaml.safe_load(open("config/config.example.yaml", encoding="utf-8"))
    for key, want in ov["settings"].items():
        node = cfg
        for part in key.split("."):
            node = node[part]
        assert node == want, f"{key}: overlay {want!r}, deployed {node!r}"


def test_the_MANIFEST_holds_hashes_and_counts_never_prices():
    man = json.loads(pathlib.Path(sh.MANIFEST).read_text(encoding="utf-8"))
    assert set(man["days"]) == set(sh.DAYS)
    for day, v in man["days"].items():
        assert len(v["output_hash"]) == 64 and len(v["expected_hash"]) == 64
        assert v["faithfulness"]["pick_runs"]["fields_off"] == {}, day
        assert v["faithfulness"]["picks"]["fields_off"] == {}, day
        assert len(v["production_code_hash"]) == 64, day
    blob = json.dumps(man)
    # ANCHOR first: an absence over the wrong text passes silently
    assert "output_hash" in blob
    assert "input_digests" in blob
    for word in ("odds_value", "\"price\"", "bookmaker\":"):
        assert word not in blob, f"{word} in the committed manifest"
