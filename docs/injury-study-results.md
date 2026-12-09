# Injury study: the decision (Stage 50 C2, run 2026-12-09)

Run as registered in `docs/injury-study-registration.md` (commit `9f548fb`,
made before any result), with `scripts/injury_study.py`, read-only against
the database. **No injury producer was built.**

## The decision

**NOT EVALUABLE, so NOT PASSED. No injury feature enters the bundle.**

* **Every test month was skipped** under the registered minimum of 300
  training matches. That covers every feature (`out_diff`,
  `out_change_diff` and the home/away pair) against both references, M0a
  and M0b.
* **No held-out log-loss was computed,** so no feature can meet the rule.
* **No key-player signal is specified,** because nothing passed.

## What the data allowed (coverage only)

* **Priced 1X2 matches** with kickoffs 2026-08-28 to 2026-11-29: 2,089.
* **Matches with an injury state for both teams** at the 10:30 snapshot:
  224. The other 1,865 had no state for at least one team, and none was
  imputed.
* **The largest training set,** for the 2026-11 test month, was well short
  of 300. For 2026-10 it was close to empty. `out_change_diff`, which needs
  three prior observation days per team, had almost no matches at all.

**The cause is the source, not the method:**
* The observations came from API-Football alone: 226 teams, 58 observation
  days, 2026-08-27 to 2026-11-28.
* They stopped with its suspension on 2026-11-29.
* `players.position` and `players.is_key_player` were never populated.

**Any future injury measurement first needs a source.** That source must
list absences for the priced leagues every morning before 10:30, carry player
positions, and have terms that permit this use. Choosing one is a decision,
not part of this study. The per-month training and test counts are kept with
the private results.
