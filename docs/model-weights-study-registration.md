# Model-weights study: pre-registration (Stage 49, 2026-12-09)

**Status: REGISTERED BEFORE ANY RESULT WAS COMPUTED.** This document is
committed before any candidate model is fitted or evaluated on test data.
The only numbers in it are data counts and prior evidence. Nothing in the
live path changes in this stage. The fingerprint stays s5.24 / 7a2a20.

## 1. Question

The operator wants the blend to rely far less on the price (his proposal:
market around 20%) and more on match statistics (xG, shots and chances,
results, head-to-head). He asked for a correct calculation first. **No
weight is assumed in advance.** The study decides the weights by
measurement, under the rule in §7.

## 2. Prior evidence, stated before the study

* **Pitcan (arXiv 2608.11505, 2026), 7,220 Serie A matches.**
  * The fitted log-opinion-pool weight of a tuned Dixon-Coles model, against
    the margin-free closing price, was 0.000.
  * A shots-on-target variant earned 0.35 against the goals model, and 0.000
    against the market.
* **This project's own record:**
  * The model-heavy `standard` rule predicted 61.1% and hit 58.6%
    (n = 1,816, paper, 2026-08-11 to 2026-11-09).
  * `confident_value` predicted 55.6% and hit 55.2% (n = 105, cohort s5.23).
  * Earlier walk-forward tests (README item 1) found no in-house model adding
    information beyond the margin-free price.

The prior expectation is therefore that the market's weight stays near 1.
The study is built so that it can show otherwise.

## 3. Data

### 3.1 Match statistics, and a finding stated first

* **Source:** the statistics columns in `matches` (`home_/away_xg`,
  `_shots`, `_shots_on_target`, `_corners`, `_possession`).
* **Measured 2026-12-09, they come from API-Football alone:**
  * `apifootball_scraper` is the only writer of `home_xg` and `home_shots`.
  * The Flashscore stats path (`enrich_recent_match_stats`) has no caller.
  * The last completed match with xG or shots is **2026-11-26**. API-Football
    has been suspended since 2026-11-29.
* **So no statistics are collected for any match after 2026-11-26.** A
  stats-weighted blend could not run live today without a new stats source
  (§10).

Completed matches with statistics, the configured leagues only (`world/%`
and `other/%` excluded), counted 2026-12-09:

| month | completed | with xG | with shots | with shots on target | with corners | with possession |
|---|---|---|---|---|---|---|
| 2026-03 | 1,009 | 61 | 75 | 75 | 75 | 75 |
| 2026-04 | 1,212 | 92 | 116 | 116 | 116 | 116 |
| 2026-05 | 856 | 349 | 414 | 415 | 415 | 414 |
| 2026-06 | 25 | 0 | 0 | 0 | 0 | 0 |
| 2026-07 | 372 | 73 | 137 | 139 | 139 | 137 |
| 2026-08 | 1,225 | 227 | 343 | 398 | 399 | 399 |
| 2026-09 | 881 | 219 | 429 | 429 | 429 | 429 |
| 2026-10 | 976 | 577 | 617 | 617 | 617 | 617 |
| 2026-11 | 935 | 551 | 564 | 564 | 564 | 564 |
| 2026-12 (to 12-08) | 253 | 0 | 0 | 0 | 0 | 0 |

No month before 2026-03 has any statistics. The totals are 2,149 matches
with xG, 2,695 with shots and 2,753 with shots on target.

By league, completed from 2026-04-01 (n / with xG / with shots on target):

| league | n | xG | SOT |
|---|---|---|---|
| england/championship | 355 | 93 | 102 |
| england/league-one | 308 | 56 | 75 |
| spain/laliga2 | 303 | 97 | 150 |
| england/league-two | 301 | 52 | 82 |
| europe/europa-conference-league | 298 | 56 | 144 |
| spain/laliga | 264 | 120 | 131 |
| poland/ekstraklasa | 256 | 98 | 101 |
| portugal/primeira-liga | 247 | 81 | 96 |
| finland/veikkausliiga | 246 | 16 | 25 |
| sweden/allsvenskan | 244 | 82 | 147 |
| netherlands/eredivisie | 238 | 81 | 93 |
| romania/liga-1 | 237 | 61 | 109 |
| norway/eliteserien | 236 | 118 | 127 |
| italy/serie-b | 234 | 71 | 79 |
| italy/serie-a | 227 | 109 | 109 |
| england/premier-league | 217 | 78 | 80 |
| turkey/super-lig | 210 | 78 | 78 |
| belgium/jupiler-pro-league | 205 | 83 | 93 |
| germany/2-bundesliga | 203 | 60 | 62 |
| europe/champions-league | 200 | 67 | 111 |
| germany/bundesliga | 195 | 47 | 49 |
| france/ligue-1 | 193 | 80 | 88 |
| france/ligue-2 | 192 | 22 | 52 |
| denmark/superliga | 164 | 74 | 79 |
| bulgaria/efbet-league | 152 | 0 | 35 |
| scotland/premiership | 152 | 50 | 60 |
| europe/europa-league | 151 | 63 | 102 |
| austria/bundesliga | 150 | 56 | 59 |
| greece/super-league | 148 | 76 | 82 |
| switzerland/super-league | 147 | 63 | 78 |
| netherlands/eerste-divisie | 62 | 0 | 0 |

### 3.2 Prices

* **Where they come from:** stored pre-kickoff rows in `odds`, the same
  population the Stage 31 backtest uses (`scripts/confident_backtest.load`).
* **Price coverage:** completed matches with any 1X2 price, and with a
  Pinnacle 1X2 price (from either feed):

  | month | 2026-03 | -04 | -05 | -07 | -08 | -09 | -10 | -11 |
  |---|---|---|---|---|---|---|---|---|
  | any 1X2 price | 740 | 736 | 800 | 325 | 627 | 608 | 664 | 730 |
  | Pinnacle 1X2 | 653 | 736 | 796 | 325 | 624 | 608 | 662 | 729 |

* **OddsPapi `/v4/historical-odds` Pinnacle is DEFERRED, not used.** It is
  free per call, but matching our past fixtures to OddsPapi fixture ids
  needs billable `/fixtures` calls, about one per day of history. The test
  period below alone would take about 87 of the month's remaining 219
  requests, starving the daily probe. It can enter as a robustness check
  next month. If it does, it is stored privately (local files outside the
  repository, or a private table with RLS) and is subject to §9.

### 3.3 External data (optional)

Footiqo exports downloaded by the operator by hand are covered in §11. They
are a robustness check only.

## 4. Market references

* **M0a, Pinnacle (Shin):** the anchor's Shin fair probabilities, exactly
  `cv.slots(...)["fair"]`. The anchor is Pinnacle from whichever feed priced
  the set.
* **M0b, the price the rule takes:** the cross-book median of the anchor's
  feed in the anchor's snapshot, `cv.slots(...)["taken"]`, de-vigged with
  Shin. Odds rows carry their snapshot timestamp. The pre-10:30 snapshot is
  not separable from later pre-kickoff snapshots in `odds`, so M0b is the
  rule's own taken price as the backtest defines it.

## 5. Candidate models

All use pre-kickoff information only, all are time-decayed with a 540-day
half-life (`models.strength_half_life_days`, deployed, not tuned), and all are
fitted walk-forward. Each produces a `predict()`-style dict (`home_win`,
`draw`, `away_win`, `over_X`, `btts_yes`, `home_over_X`, `away_over_X`),
mapped onto leg sets by `cv.model_set`.

| name | what it is |
|---|---|
| **DC-goals** | the project's Dixon-Coles `PoissonModel`, refitted every Monday on matches before it (as `confident_backtest.poisson_probabilities`) |
| **Elo** | current Elo with the corrected draw curve, refitted monthly on prior matches (`confident_backtest.elo_probabilities`, "corrected") |
| **xG-Poisson** | home and away attack and defence rates fitted on xG for and against (Poisson likelihood, which accepts non-integer counts) with home advantage, refitted every Monday; goal probabilities from independent Poissons with those rates |
| **SOT ratings** (GAP-style) | attack and defence rates on shots on target for and against, refitted every Monday; each side's expected goals = its expected shots on target times the league's time-decayed goals per shot on target, from prior matches; then Poisson |

**A team needs at least 5 prior matches with the statistic** before
xG-Poisson or SOT can rate it. Fewer means no opinion (`None`), counted and
reported, never imputed.

**Second-stage features, tested on 1X2 only.** These are not probability
models, so they cannot enter a pool directly. Each is tested as an added
term in a multinomial logistic layer whose offset is the log of the best
pooled 1X2 probabilities, fitted on training months only:
* xG over- or under-performance: each team's rolling goals minus xG over its
  last 6 matches with xG, as a mean-reversion term;
* head-to-head: the home team's points per game in the last 5 meetings at
  the same venue;
* rest days, home minus away;
* form: points per game over each team's last 5 matches.

## 6. Method

* **Pool.** A logarithmic opinion pool per leg set:
  `log p_i = sum_k w_k log q_k,i - log Z`, with `w_k >= 0` and no sum
  constraint, so the pool may sharpen or flatten.
* **Fitting.** Weights are fitted per market family by minimising training
  log-loss.
* **Walk-forward.**
  * For test month M, the weights are fitted on every month from 2026-04 to
    M-1, and only when those months hold at least 300 sets of the family.
  * **Test months:** 2026-09, 2026-10, and 2026-11 up to 2026-11-26 (the
    last day with statistics).
* **Primary population.** The common subset: sets where every model in the
  pool has an opinion. Each model's unrated count is reported.
* **Metrics:**
  * log-loss; RPS (1X2); Brier;
  * calibration slope and intercept (logistic recalibration of the outcome
    on the logit of p);
  * 95% bootstrap intervals by fixture, 4,000 draws, seed 20261209.
* **Breakdowns:**
  * by family: 1X2, O/U 2.5, BTTS, team goals;
  * by tier: **top**, meaning every country's first division plus the UEFA
    competitions, against **the rest**, meaning second and third tiers.

### 6.1 Named arms on the held-out period (2026-09-01 to 2026-11-26)

Each arm is run through the `confident_value` rule (floor 1.70, `p_min`
0.54, one pick per match) with `cv.select`:

| arm | blended probability |
|---|---|
| **current** | the deployed weights, LINEAR pool as live (`cv.pool`): 1X2 0.94/0.04/0.02, O/U 1.00/0.00, BTTS 1.00/0.00, team goals 0.97/0.03 |
| **market-only** | M0a |
| **fitted** | the walk-forward fitted log pool |
| **operator** | a log pool with market weight 0.20 and the remaining 0.80 split across the stats models by their relative weights, fitted WITHOUT the market on the same training months |

For each arm, the report gives:
* the picks;
* the picks' predicted hit rate (mean p) against their realised hit rate,
  with a 95% interval;
* the average taken odds;
* the return per 1-unit pick, with a 95% interval.

**Every arm is reported, including the ones that lose.**

## 7. Decision rule, fixed now

**New weights are adopted only if BOTH hold:**
1. out-of-sample log-loss improves against both M0a and M0b, with the 95%
   interval of the paired difference excluding zero; AND
2. the realised hit rate of the picks lies within the 95% interval of their
   predicted rate.

**Otherwise the current weights stay.** Market-only remains the separate
bundle question (`docs/findings-inventory.md` §9). Any adoption ships only
inside the single bundled cohort change.

## 8. Leakage guards

* **Strictly before kickoff.** Features use only matches strictly before
  kickoff. Model fits use only matches before the Monday of the fixture's
  week, or before the month for Elo's draw curve.
* **No self-information.** A match's own xG or shots never feed its own
  rating.
* **Time-ordered splits only;** no shuffled folds.
* **No tuning on test months.** Half-lives and minimum-history thresholds
  are fixed here.
* **Never impute silently.** The count of matches each model could not rate
  is reported.

## 9. Power, stated in advance

* **The detectable difference** at 80% power and 5% two-sided is about
  2.8 · sd(d) / sqrt(n), where d is the per-fixture paired log-loss
  difference.
* **Planning values:** with n of about 1,000 test fixtures in the common
  subset and sd(d) of 0.03 to 0.06 nats, the detectable difference is about
  0.003 to 0.005 nats.
* **The realised sd(d) and the detectable difference will be reported** with
  the results.
* **This is likely underpowered** for differences of the size the
  literature reports between models and the market. A null result would
  then be "not shown", not "shown absent".

## 10. Selection bias, and what a live arm would need

* **Selection bias.** Statistics cover some leagues and months and not
  others. Under the market-only arm, the stats-covered subset is compared
  with the full priced set, so any difference in the population is visible.
* **A live arm** would need statistics for prior matches by 10:30 on the day.
  None are collected after 2026-11-26.
  * Flashscore's stats path exists in code but has no caller.
  * Flashscore's terms forbid scraping (inventory §3).
  * So a passing rule would raise a data-source decision before any cohort
    change.

## 11. Footiqo (manual exports only)

Footiqo's terms forbid automated access (Terms §8, Dataset Licence §6). They
allow manual exports for personal, non-commercial research, including
developing and testing predictive models and backtesting (Dataset Licence
§2, §5).

* **Never fetched programmatically,** in CI or locally.
* **Files live outside the repository,** at
  `C:\Users\nikit\betting-agent-private\footiqo\`. The repository's
  `.gitignore` also refuses `footiqo/` and `*footiqo*` paths.
* **Never committed, never loaded** into Supabase or any CI job, never
  published row by row. Reports carry aggregates only.
* **Their odds are a soft bookmaker's** (1xBet, per their own study): a
  secondary market reference, not a substitute for Pinnacle.
