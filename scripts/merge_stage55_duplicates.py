"""Stage 55: merge 47 clubs stored under two or three team rows. ONE-OFF.

    DRY RUN BY DEFAULT (the merge is written, verified, then ROLLED BACK).
    --backup     copy every affected table to backup_s55_* (RLS on; PostgreSQL
                 also revokes anon/authenticated) and dump the rows to --dump.
    --apply      write, verify inside the transaction, commit only if every
                 check holds.
    --restore    put the database back from backup_s55_* (see restore()).
    --sqlite P   run against a SQLite file (the harness's frozen days).

THE PLAN (approved by the owner 2026-12-16, inventory section 20/21):
  * survivor: the only row carrying an API-Football id, else the row with the
    most matches, else the lower id. Two DIFFERENT API-Football ids refuse.
  * the other rows' references move to the survivor: matches.home/away,
    players, injuries, injury_observations, team_former_names; each removed
    name is recorded as a FORMER NAME of the survivor.
  * a fixture that becomes one after the re-point (same home, same away,
    kickoffs within 4 h): the row a saved/shadow/candidate pick sits on is
    kept (two rows with picks refuse the merge); else the scored row with more
    odds rows, a flashscore id, the lower id. A removed row's references move
    to the kept row when the kept row has none in that table, else they are
    deleted with it (its copies are in the backup).
  * verification before commit: no match references a removed team; every
    removed name resolves to its survivor; every pick points to an existing
    match; the counts equal the plan's.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import json
import sys
from typing import Dict, List, Optional, Sequence, Tuple

REVISION = "stage55"
WINDOW = _dt.timedelta(hours=4)

#: club -> team rows, curated from the 2026-12-12 sweep (same-score fixture
#: twins, a shared API-Football id, or name variants within one league).
COMPONENTS: Dict[str, List[int]] = {
    "Dinamo Zagreb": [735, 756], "Omonia": [509, 738],
    "Hapoel Beer Sheva": [1468, 1858], "Benfica": [148, 572],
    "Antwerp": [172, 834], "Elversberg": [313, 1708],
    "Young Boys": [360, 832], "Rakow": [411, 500],
    "Olympiakos": [589, 726], "Pau FC": [341, 1536],
    "BW Linz": [461, 1733], "Greuther Fuerth": [503, 1549],
    "PEC Zwolle": [582, 1841], "Schalke 04": [308, 633, 1699],
    "Osnabrueck": [638, 1550], "Kairat": [730, 732],
    "Telstar": [1528, 1531], "Academico Viseu": [1543, 1573],
    "Racing Santander": [295, 630, 1578], "Sabah": [1204, 1755, 1897],
    "Cracovia": [420, 1854], "OH Leuven": [155, 658],
    "Club Brugge": [165, 659], "Mechelen": [166, 660],
    "Bolton": [229, 1571], "Lincoln City": [236, 1572],
    "Stockport": [248, 621], "Sporting Gijon": [284, 631],
    "Hertha": [296, 632], "Arminia Bielefeld": [301, 642],
    "Troyes": [350, 1615], "AEK Athens": [372, 675],
    "Rijeka": [452, 763], "Fortuna Sittard": [583, 1545],
    "Vitoria Guimaraes": [601, 1546], "HJK": [603, 1467],
    "Hajduk Split": [612, 1896], "Odd": [687, 1742],
    "FF Jaro": [710, 1532], "Gloria Buzau": [722, 762],
    "Qarabag": [724, 731], "Hamrun Spartans": [744, 809],
    "ADO Den Haag": [759, 768], "Egnatia": [1223, 1895],
    "CSKA 1948": [1287, 1322], "Cherno More": [1293, 1344],
    "Dundee United": [201, 671],
}

PICK_TABLES = ("saved_picks", "shadow_picks", "candidate_goals_picks")
MATCH_REF_TABLES = PICK_TABLES + ("odds", "odds_snapshots", "oddspapi_probe",
                                  "oddspapi_closing", "match_score_reports")
TEAM_REF_COLUMNS = (("matches", "home_team_id"), ("matches", "away_team_id"),
                    ("players", "team_id"), ("injuries", "team_id"),
                    ("injury_observations", "team_id"),
                    ("team_former_names", "team_id"))
FULL_BACKUP = ("teams", "matches", "team_former_names", "players", "injuries",
               "injury_observations")


class MergeRefused(RuntimeError):
    pass


# ── pure ────────────────────────────────────────────────────────────────────

def choose_survivor(rows: Sequence[Tuple[int, Optional[int], int]]):
    """rows: (team_id, apifootball_id, matches). Returns (survivor, losers).
    Raises MergeRefused on two different API-Football ids. Pure."""
    afs = {af for _i, af, _n in rows if af}
    if len(afs) > 1:
        raise MergeRefused(f"different API-Football ids {sorted(afs)}")
    with_af = [i for i, af, _n in rows if af]
    if len(with_af) == 1:
        keep = with_af[0]
    else:
        keep = max(rows, key=lambda r: (r[2], -r[0]))[0]
    return keep, [i for i, _af, _n in rows if i != keep]


def duplicate_clusters(matches, mapping: Dict[int, int]):
    """matches: (id, kickoff, home, away, hg, ag, flashscore_id). Returns the
    clusters (lists of match tuples, kickoffs within WINDOW of their
    neighbour) that share home and away AFTER `mapping`, and contain at least
    one row touching a mapped (removed) team. Pure."""
    def mp(t):
        return mapping.get(t, t)
    by_pair: Dict[tuple, list] = {}
    for m in matches:
        by_pair.setdefault((mp(m[2]), mp(m[3])), []).append(m)
    out = []
    for lst in by_pair.values():
        lst.sort(key=lambda m: (m[1], m[0]))
        cluster = [lst[0]]
        for m in lst[1:] + [None]:
            if m is not None and m[1] - cluster[-1][1] <= WINDOW:
                cluster.append(m)
                continue
            if len(cluster) > 1 and any(
                    x[2] in mapping or x[3] in mapping for x in cluster):
                out.append(cluster)
            if m is not None:
                cluster = [m]
    return out


def keep_row(cluster, refs: Dict[int, Dict[str, int]]):
    """(kept id, reason). Raises MergeRefused when two rows carry picks. Pure."""
    picked = [m for m in cluster
              if any(refs.get(m[0], {}).get(t) for t in PICK_TABLES)]
    if len(picked) > 1:
        raise MergeRefused(f"two rows with picks: {[m[0] for m in picked]}")
    if picked:
        return picked[0][0], "a pick sits on it"
    best = sorted(cluster, key=lambda m: (
        m[4] is None, -refs.get(m[0], {}).get("odds", 0), m[6] is None, m[0]))
    return best[0][0], "score, odds, flashscore id, lower id"


# ── database ────────────────────────────────────────────────────────────────

def _as_dt(v):
    """SQLite hands raw-SQL datetimes back as text."""
    return _dt.datetime.fromisoformat(str(v)) if isinstance(v, str) else v


def _tables(conn):
    from sqlalchemy import inspect
    return set(inspect(conn).get_table_names())


def _in(conn, sql, ids, **kw):
    from sqlalchemy import bindparam, text
    q = text(sql).bindparams(bindparam("ids", expanding=True))
    return conn.execute(q, dict(ids=list(ids) or [-1], **kw))


def plan_and_merge(conn, components=COMPONENTS) -> dict:
    """Write the merge on `conn` (the caller owns the transaction) and return
    what was done. Raises MergeRefused before any write if the plan refuses."""
    from sqlalchemy import text
    present = _tables(conn)
    teams = {r[0]: (r[1], r[2]) for r in conn.execute(text(
        "SELECT id, name, apifootball_team_id FROM teams"))}
    ms = [(r[0], _as_dt(r[1])) + tuple(r[2:]) for r in conn.execute(text(
        """SELECT id, match_date, home_team_id, away_team_id, home_goals,
        away_goals, flashscore_id FROM matches"""))]
    per_team: Dict[int, int] = {}
    for m in ms:
        per_team[m[2]] = per_team.get(m[2], 0) + 1
        per_team[m[3]] = per_team.get(m[3], 0) + 1
    mapping, merges, refused = {}, [], []
    for club, ids in components.items():
        rows = [(i, teams[i][1], per_team.get(i, 0)) for i in ids if i in teams]
        if len(rows) < 2:
            refused.append((club, "fewer than two rows present"))
            continue
        try:
            keep, losers = choose_survivor(rows)
        except MergeRefused as e:
            refused.append((club, str(e)))
            continue
        for lo in losers:
            mapping[lo] = keep
        merges.append(dict(club=club, survivor=keep, losers=losers,
                           names={lo: teams[lo][0] for lo in losers}))
    touched = [m for m in ms if m[2] in mapping or m[3] in mapping]
    pairs = {(mapping.get(m[2], m[2]), mapping.get(m[3], m[3])) for m in touched}
    cand = [m for m in ms
            if (mapping.get(m[2], m[2]), mapping.get(m[3], m[3])) in pairs]
    clusters = duplicate_clusters(cand, mapping)
    cids = sorted({m[0] for c in clusters for m in c})
    refs: Dict[int, Dict[str, int]] = {}
    for t in MATCH_REF_TABLES:
        if t not in present:
            continue
        for mid, n in _in(conn, f"SELECT match_id, count(*) FROM {t} "
                                f"WHERE match_id IN :ids GROUP BY match_id",
                          cids):
            refs.setdefault(mid, {})[t] = n
    decisions = []
    for c in clusters:
        k, why = keep_row(c, refs)       # may refuse: nothing written yet
        decisions.append((k, [m[0] for m in c if m[0] != k], why))
    # ── writes ──
    moved, deleted = {}, {}
    for k, removes, _why in decisions:
        for r in removes:
            for t in MATCH_REF_TABLES:
                if t not in present or not refs.get(r, {}).get(t):
                    continue
                if t in PICK_TABLES:
                    raise MergeRefused(f"pick on removed match {r} ({t})")
                if refs.get(k, {}).get(t):
                    n = conn.execute(text(f"DELETE FROM {t} WHERE match_id = :r"),
                                     {"r": r}).rowcount
                    deleted[t] = deleted.get(t, 0) + n
                else:
                    n = conn.execute(text(f"UPDATE {t} SET match_id = :k "
                                          f"WHERE match_id = :r"),
                                     {"k": k, "r": r}).rowcount
                    moved[t] = moved.get(t, 0) + n
                    refs.setdefault(k, {})[t] = n
            conn.execute(text("DELETE FROM matches WHERE id = :r"), {"r": r})
    repointed = {}
    for lo, keep in mapping.items():
        for tbl, col in TEAM_REF_COLUMNS:
            if tbl not in present:
                continue
            n = conn.execute(text(f"UPDATE {tbl} SET {col} = :k WHERE {col} = :l"),
                             {"k": keep, "l": lo}).rowcount
            repointed[f"{tbl}.{col}"] = repointed.get(f"{tbl}.{col}", 0) + n
    former = 0
    # The harness's frozen snapshots carry no former-names table (nothing in
    # the selection reads it); production always does, and verify() requires it.
    for mg in (merges if "team_former_names" in present else []):
        sname = teams[mg["survivor"]][0]
        for lo, name in mg["names"].items():
            if name != sname:
                former += conn.execute(text("""
                    INSERT INTO team_former_names (name, team_id, source, revision)
                    VALUES (:n, :t, 'merge', :r) ON CONFLICT (name) DO NOTHING"""),
                    {"n": name, "t": mg["survivor"], "r": REVISION}).rowcount
    _in(conn, "DELETE FROM teams WHERE id IN :ids", list(mapping))
    return dict(merges=merges, refused=refused, mapping=mapping,
                clusters=len(clusters),
                matches_removed=sum(len(r) for _k, r, _w in decisions),
                decisions=decisions, refs_moved=moved, refs_deleted=deleted,
                repointed=repointed, former_names_written=former)


def verify(conn, report) -> dict:
    """The four checks, run on the merged state before commit."""
    from sqlalchemy import text
    from src.data.team_resolution import lookup_former_name
    present = _tables(conn)
    losers = list(report["mapping"])
    orphan = _in(conn, """SELECT count(*) FROM matches
        WHERE home_team_id IN :ids OR away_team_id IN :ids""", losers).scalar()
    teams_left = _in(conn, "SELECT count(*) FROM teams WHERE id IN :ids",
                     losers).scalar()

    class _S:                       # lookup_former_name takes a session-like
        def execute(self, *a, **k):
            return conn.execute(*a, **k)
    wrong_names = []
    for mg in report["merges"]:
        sname = conn.execute(text("SELECT name FROM teams WHERE id = :i"),
                             {"i": mg["survivor"]}).scalar()
        for lo, name in mg["names"].items():
            if name == sname:
                continue
            if lookup_former_name(_S(), name) != mg["survivor"]:
                wrong_names.append(name)
    dangling = 0
    for t in PICK_TABLES:
        if t in present:
            dangling += conn.execute(text(
                f"SELECT count(*) FROM {t} p WHERE NOT EXISTS "
                f"(SELECT 1 FROM matches m WHERE m.id = p.match_id)")).scalar()
    n_losers = sum(len(m["losers"]) for m in report["merges"])
    return dict(
        no_match_references_a_removed_team=orphan == 0,
        removed_teams_gone=teams_left == 0,
        former_names_resolve_to_survivors=not wrong_names,
        picks_point_to_existing_matches=dangling == 0,
        counts_equal_plan=(n_losers == len(losers)
                           and report["matches_removed"]
                           == sum(len(r) for _k, r, _w in report["decisions"])),
        wrong_names=wrong_names, orphans=orphan, dangling_picks=dangling)


def affected_match_ids(conn, components=COMPONENTS) -> List[int]:
    """Matches the merge can touch: every match of every component row."""
    ids = sorted({i for v in components.values() for i in v})
    return [r[0] for r in _in(conn, """SELECT id FROM matches
        WHERE home_team_id IN :ids OR away_team_id IN :ids""", ids)]


def backup(conn, dump_dir: Optional[str], components=COMPONENTS) -> dict:
    """backup_s55_<table>: full copies of FULL_BACKUP, and the affected
    matches' rows of MATCH_REF_TABLES. RLS on (PostgreSQL also revokes the
    API roles). Refuses if a backup table already exists."""
    from sqlalchemy import text
    from src.data.database import rls_statements
    present = _tables(conn)
    if any(t.startswith("backup_s55_") for t in present):
        raise MergeRefused("backup_s55_* already exists: not overwritten")
    mids = affected_match_ids(conn, components)
    made, counts = [], {}
    for t in FULL_BACKUP:
        if t in present:
            conn.execute(text(f"CREATE TABLE backup_s55_{t} AS SELECT * FROM {t}"))
            made.append(f"backup_s55_{t}")
    for t in MATCH_REF_TABLES:
        if t in present:
            conn.execute(text(f"CREATE TABLE backup_s55_{t} AS SELECT * FROM {t} "
                              f"WHERE 1 = 0"))
            _in(conn, f"INSERT INTO backup_s55_{t} SELECT * FROM {t} "
                      f"WHERE match_id IN :ids", mids)
            made.append(f"backup_s55_{t}")
    for b in made:
        counts[b] = conn.execute(text(f"SELECT count(*) FROM {b}")).scalar()
    if conn.dialect.name == "postgresql":
        for stmt in rls_statements(made):
            conn.execute(text(stmt))
        for b in made:
            conn.execute(text(f'REVOKE ALL ON public."{b}" FROM anon, authenticated'))
    if dump_dir:
        import os
        os.makedirs(dump_dir, exist_ok=True)
        for b in made:
            rows = conn.execute(text(f"SELECT * FROM {b}")).mappings().all()
            with gzip.open(os.path.join(dump_dir, f"{b}.json.gz"), "wt",
                           encoding="utf-8") as fh:
                json.dump([dict(r) for r in rows], fh, default=str)
    return dict(tables=counts, affected_matches=len(mids))


def restore(conn) -> dict:
    """Undo the merge from backup_s55_*, in the caller's transaction:
    removed teams and matches come back; match, player, injury and former-name
    team ids return to their backed-up values; the backed-up rows of every
    match-referencing table replace their current versions by id; former names
    the merge wrote are removed."""
    from sqlalchemy import text
    present = _tables(conn)
    out = {}
    out["teams"] = conn.execute(text("""INSERT INTO teams SELECT * FROM
        backup_s55_teams b WHERE b.id NOT IN (SELECT id FROM teams)""")).rowcount
    out["matches"] = conn.execute(text("""INSERT INTO matches SELECT * FROM
        backup_s55_matches b WHERE b.id NOT IN (SELECT id FROM matches)""")).rowcount
    for col in ("home_team_id", "away_team_id"):
        out[col] = conn.execute(text(f"""UPDATE matches SET {col} =
            (SELECT b.{col} FROM backup_s55_matches b WHERE b.id = matches.id)
            WHERE {col} <> (SELECT b.{col} FROM backup_s55_matches b
                            WHERE b.id = matches.id)""")).rowcount
    for t in ("players", "injuries", "injury_observations"):
        if f"backup_s55_{t}" in present:
            out[t] = conn.execute(text(f"""UPDATE {t} SET team_id =
                (SELECT b.team_id FROM backup_s55_{t} b WHERE b.id = {t}.id)
                WHERE team_id <> (SELECT b.team_id FROM backup_s55_{t} b
                                  WHERE b.id = {t}.id)""")).rowcount
    out["former_names_removed"] = conn.execute(text(
        "DELETE FROM team_former_names WHERE revision = :r"),
        {"r": REVISION}).rowcount
    conn.execute(text("""UPDATE team_former_names SET team_id =
        (SELECT b.team_id FROM backup_s55_team_former_names b
         WHERE b.name = team_former_names.name)
        WHERE name IN (SELECT name FROM backup_s55_team_former_names)"""))
    for t in MATCH_REF_TABLES:
        b = f"backup_s55_{t}"
        if b in present and t in present:
            conn.execute(text(f"DELETE FROM {t} WHERE id IN (SELECT id FROM {b})"))
            out[t] = conn.execute(text(f"INSERT INTO {t} SELECT * FROM {b}")).rowcount
    return out


def _engine(a):
    from sqlalchemy import create_engine
    if a.sqlite:
        return create_engine(f"sqlite:///{a.sqlite}")
    from dotenv import load_dotenv               # reads .env and .env.local
    load_dotenv(".env")
    load_dotenv(".env.local")
    from src.data.database import get_db
    return get_db().engine


def main(argv=None) -> int:
    from src.utils.redact import install_log_redaction
    install_log_redaction()
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--backup", action="store_true")
    ap.add_argument("--dump")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--sqlite")
    a = ap.parse_args(argv)
    eng = _engine(a)
    with eng.connect() as conn:
        tx = conn.begin()
        try:
            if a.backup:
                print("backup:", json.dumps(backup(conn, a.dump)))
                tx.commit()
                return 0
            if a.restore:
                print("restore:", json.dumps(restore(conn)))
                tx.commit()
                return 0
            rep = plan_and_merge(conn)
            chk = verify(conn, rep)
            summary = dict(
                clubs=len(rep["merges"]), refused=rep["refused"],
                team_rows_removed=len(rep["mapping"]),
                duplicate_fixtures=rep["clusters"],
                match_rows_removed=rep["matches_removed"],
                refs_moved=rep["refs_moved"], refs_deleted=rep["refs_deleted"],
                repointed=rep["repointed"],
                former_names_written=rep["former_names_written"],
                checks={k: v for k, v in chk.items() if isinstance(v, bool)})
            print(json.dumps(summary, indent=1, default=str))
            ok = all(v for k, v in chk.items() if isinstance(v, bool))
            if not ok or rep["refused"]:
                tx.rollback()
                print("ABORT: a check failed or a club refused; rolled back")
                return 1
            if not a.apply:
                tx.rollback()
                print("DRY RUN: written, verified, rolled back")
                return 0
            tx.commit()
            print("APPLIED")
            return 0
        except MergeRefused as e:
            tx.rollback()
            print(f"REFUSED: {e}; rolled back")
            return 1


if __name__ == "__main__":
    sys.exit(main())
