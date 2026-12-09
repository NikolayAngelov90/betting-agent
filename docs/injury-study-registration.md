# Injuries: pre-registration of a measurement (Stage 50 C1, 2026-12-09)

**REGISTERED BEFORE ANY RESULT WAS COMPUTED.** No injury producer is built in
this stage, from any source. Nothing in the live path changes; the
fingerprint stays s5.24 / 7a2a20.

## 1. The data, as it stands (counted 2026-12-09)

* **`injury_observations`:** 10,358 rows, observed 2026-08-27 to 2026-11-28 on
  58 days, covering 226 teams and 2,098 players. Every row has status `out`
  and source `api-football`. The producer was deleted in Stage 40, and the
  source has been suspended since 2026-11-29.
* **Observation times are mostly 07:00 to 08:59 UTC,** the morning runs, with
  some later in the day.
* **`players.is_key_player` was never set:** 0 of 3,871. **A key player
  cannot be identified from stored data.**
* **`players.position` is EMPTY for all 3,871 players.** So the
  position-weighted variant the operator named **cannot be computed**. It is
  dropped here, before any result, not after.

## 2. Features

All are measured at the 10:30 Europe/Sofia snapshot of match day, from
observations strictly before it. A team's state is its LATEST observation
day before the snapshot, and only if that day is at most 3 days before
match day; otherwise the team has no state, which is counted and never
imputed.

| feature | definition |
|---|---|
| `out_home`, `out_away` | distinct players listed `out` for the team on its latest observation day |
| `out_diff` | out_home − out_away |
| `out_change_diff` | (out_home − the home team's median count over its observation days in the 30 days before) minus the same for the away team; needs at least 3 prior observation days per team |

## 3. Population, references and method (Stage 49's)

* **Population:** completed matches with a priced 1X2 set
  (`confident_backtest.load` and `cv.slots`), kickoff 2026-08-28 to
  2026-11-29, both teams with a state.
* **References:** M0a, the anchor's Pinnacle Shin probabilities; M0b, the
  rule's taken cross-book median, Shin.
* **Method:**
  * Each feature is an added term in a multinomial logistic layer on 1X2.
    The offset is log M0a (and separately log M0b), with home and away
    coefficients and draw as the reference.
  * It is fitted on training months and evaluated on the next month,
    walk-forward.
  * The test months are 2026-10 and 2026-11. Training is every eligible
    month from 2026-09 before the test month.
  * A test month is skipped if training holds fewer than 300 matches, as in
    Stage 49.
* **Metrics:** held-out log-loss of the layer minus the reference, with 95%
  bootstrap intervals by fixture (4,000 draws, seed 20261209). Brier and RPS
  as well.

## 4. Decision rule, fixed now

**A feature PASSES only if its held-out log-loss improves against BOTH M0a
and M0b,** each layer against its own reference, with the 95% interval
excluding zero.

If one passes, the report says what a key-player signal would need: the
data, the source, and that source's terms. **Nothing is built.**

## 5. Guards and power

* **Observations strictly before the snapshot;** time-ordered splits only;
  no tuning on test months; unrated matches counted.
* **The window is three months.** About 1,500 priced matches, fewer with
  states for both teams, so the detectable difference is about 0.01 nats.
  **The study is likely underpowered** for an effect on top of the price.
  A null means "not shown".

## 6. Publication

The observations come from API-Football, whose terms do not license
publication. **Results stay in the private reports folder;** the repository
gets the decision, the method and the coverage.
