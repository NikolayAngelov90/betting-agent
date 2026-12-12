# Goals track, Part A: what the data allows (Stage 53, measured 2026-12-11)

Read-only, from the production database. Counts and coverage only; no
statistic, price or result is published. Configured leagues only (30).

## 1. Match statistics (xG, shots, shots on target)

Completed matches with the statistic recorded for BOTH teams:

| month | matches | xG | shots on target |
|---|---|---|---|
| 2025-07 to 2026-02 | 5,041 | 0 | 0 |
| 2026-03 | 966 | 61 | 75 |
| 2026-04 | 1,162 | 92 | 116 |
| 2026-05 | 844 | 349 | 415 |
| 2026-06 | 25 | 0 | 0 |
| 2026-07 | 372 | 73 | 139 |
| 2026-08 | 1,225 | 227 | 398 |
| 2026-09 | 881 | 219 | 429 |
| 2026-10 | 976 | 577 | 617 |
| 2026-11 | 935 | 551 | 564 |
| 2026-12 (to the 11th) | 268 | **0** | **0** |

* **The last match with any statistic was played 2026-11-26** and was written
  on 2026-11-27. Every statistic came from API-Football, which has been
  suspended since 2026-11-29. Nothing has written one since: Flashscore's
  statistics path has no caller, and The Odds API, football-data.org and
  OddsPapi supply none.
* **Per league, 2025-07-01 to 2026-11-26,** xG covers 0% (Bulgaria) to 31%
  (Norway) of matches, and shots on target 7% (Finland) to 40% (Sweden).
  No league is fully covered in any month.

## 2. What a prediction at 10:30 can see

Fixtures whose two teams BOTH have at least N prior matches with xG, in the
120 days before match day, any competition:

| month | fixtures | N >= 3 | N >= 5 | N >= 8 |
|---|---|---|---|---|
| 2026-04 | 1,163 | 7 | 0 | 0 |
| 2026-05 | 848 | 66 | 9 | 3 |
| 2026-07 | 372 | 48 | 16 | 1 |
| 2026-08 | 1,232 | 286 | 72 | 18 |
| 2026-09 | 887 | 217 | 52 | 6 |
| 2026-10 | 986 | 358 | 86 | 3 |
| 2026-11 | 951 | 812 | 539 | 108 |
| 2026-12 | 321 | 290 | 207 | 46 |

**December's figures are entirely stale.** Every one of those prior matches
was played on or before 2026-11-26, and the window empties as they age:
by the end of March 2027 no fixture will have one. Under the owner's rule
("a league without statistics is excluded, not imputed"), **every league is
excluded from a statistics-driven model today.**

## 3. Goals-market prices

Fixtures in configured leagues with a price, by provider:

| market | API-Football (2026-09-01 to 11-28; 2,730 fixtures) | The Odds API (same period) | The Odds API (2026-11-30 to 12-11; 334 fixtures) | OddsPapi probe (Pinnacle, since 12-02) |
|---|---|---|---|---|
| O/U 1.5 | 1,608 | 12 | 1 | 277 |
| O/U 2.5 | 1,608 | 1,166 | 233 | 280 |
| O/U 3.5 | 1,608 | 464 | 109 | 279 |
| both teams to score | 1,608 | 0 | 0 | 280 |
| home / away team over 1.5 | 1,608 | 0 | 0 | not parsed |

* **Since the suspension, only O/U 2.5 and O/U 3.5 carry a price that may be
  shown.**
* **O/U 1.5 and both teams to score** are priced by OddsPapi alone. That price
  is internal under section 9 ("min <floor>" on the card), and neither market
  has been validated against a second source (the O/U 2.5 re-validation,
  3060829, did not reach its 40 markets).
* **Team goals have no price source at all.** A leg without a price cannot be
  picked.
