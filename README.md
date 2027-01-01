# Football Betting Agent

A football prediction pipeline that runs once a day on GitHub Actions, **in
paper trading mode**. It records picks, sends them to a private Telegram
chat and grades them after the match. **No real money is staked, and no live
wager has ever been placed** — including on the picks made before
2026-08-11, when the paper flag was introduced. `betting.paper_trading_mode`
is `true` in [`config/config.example.yaml`](config/config.example.yaml).

The short version of what it found: the in-house models add nothing
measurable to the bookmakers' price, and no inefficiency found in the price
is larger than what it costs to bet. The details, with their numbers, are in
[What was measured](#what-was-measured).

This README was checked against the code, the deployed configuration and the
workflow files as of: 2027-01-01.

## How picks are made now

Every value in this section is read from
[`config/config.example.yaml`](config/config.example.yaml), the file CI
deploys. A test (`tests/test_readme_matches_config.py`) fails if this README
and that file disagree on any of them.

```yaml
betting:
  selection_mode: confident_value
  confident_value:
    min_price: 1.70
    p_min: 0.54
    require_agreement: false
    weights:
      "1X2": {market: 0.94, elo: 0.04, poisson: 0.02}
      over_under: {market: 1.00, poisson: 0.00}
      btts: {market: 1.00, poisson: 0.00}
      team_goals: {market: 0.97, poisson: 0.03}
    oddspapi_anchor_leagues:
      - austria/bundesliga
      - sweden/allsvenskan
      - norway/eliteserien
      - denmark/superliga
      - finland/veikkausliiga
      - poland/ekstraklasa
      - romania/liga-1
      - bulgaria/efbet-league
      - england/league-two
```

1. **A blended probability for every market leg** (home/draw/away, over/under
   goals, both teams to score, team goals). It is a weighted average of the
   bookmakers' price with the margin removed and two in-house models (an Elo
   rating and a Poisson goals model). The market takes **94–100%** of the
   weight:

   | market family | market | Elo | Poisson |
   |---|---|---|---|
   | home / draw / away | 0.94 | 0.04 | 0.02 |
   | over / under | 1.00 | — | 0.00 |
   | both teams to score | 1.00 | — | 0.00 |
   | team goals | 0.97 | — | 0.03 |

   The weights were fitted on fixtures from 2026-02-28 to 2026-08-31 and
   then tested, unchanged, on held-out fixtures from 2026-09-01 to
   2026-11-09. The machine-learning classifier is not part of the blend.

   *League strength, since s5.25 (2026-12-09).* Between seasons the Elo
   model pulls each team toward the average of its own league, at that
   league's season boundary. Before, it pulled every team in every league
   toward the same 1500 on 1 January. It also learns an offset per league
   from European matches between clubs of different leagues, and both models
   use those offsets on such matches only. The change was registered before
   any result and adopted on its registered rule
   ([decision](docs/league-strength-combination-results.md)). With model
   weights this small it moves few picks.
2. **The market's probability** comes from Pinnacle's price with the margin
   removed. **The taken price** is the median price across bookmakers inside
   one snapshot of the same odds feed. There are two feeds:
   * **The Odds API**, for every league it prices. The price is the
     cross-book median of one snapshot.
   * **OddsPapi**, since s5.25 (2026-12-09), only for the nine leagues The
     Odds API does not price (the list above), and only for home/draw/away.
     Its one bookmaker is Pinnacle, so the taken price is Pinnacle's own.
     That price is recorded privately for measurement and **never shown**:
     the card and the settlement message show "min 1.70" for these picks,
     without expected value or stake, and they are left out of every average
     price and return the chat shows.

   A league priced by neither feed that day produces no pick.
3. **A leg qualifies** when its taken price is **at least 1.70** and its
   blended probability is **at least 0.54**.
4. **One pick per match**: the qualifying leg with the highest blended
   probability.
5. **No fixed daily count.** A day on which nothing qualifies has zero
   picks. The run records that as an outcome and sends one plain line
   instead of a card.

The previous rule (`standard`) is still computed for every fixture and
stored as a shadow for comparison. Its picks are never sent.

Every pick is stamped with a model version. It changes whenever any tracked
setting changes (the values above among them) or the code revision label
`CODE_REVISION` in [`src/models/model_version.py`](src/models/model_version.py)
is moved. Each version is a cohort, and cohorts are never pooled.

## Pipeline

### When the card is published

The daily card is published at **10:30 Europe/Sofia**. An external scheduler
(cron-job.org) starts [`daily-picks.yml`](.github/workflows/daily-picks.yml)
through `workflow_dispatch` at that time, every day. The workflow's own cron,
`0 11 * * *` (UTC), is a late fallback for a missed dispatch only.

* **One card a day.** Before anything else, the `once` job runs
  `scripts/once_per_day.py`. It reads the `pick_runs` table for today's
  date (UTC). If an earlier run already completed the day (`PICKS_MADE`,
  `NONE_QUALIFIED` or `NO_FIXTURES`), it records `ALREADY_RAN_TODAY`, and the
  run fetches, settles and sends nothing. A failed run leaves the day open,
  so the next run still produces the card.
* **A late fallback stands down.** A scheduled run that starts before
  11:00 UTC is the previous day's fallback, landed after midnight. It
  recognises itself and sends nothing, so it can never publish a day's card
  ahead of that day's 10:30 dispatch.
* **Runs never overlap.** The workflow's concurrency group queues a second
  run behind the first and never cancels either.

### Fixture deadlines

The anchors are the earliest local kickoffs ever observed in the 30
configured leagues (measured 2026-10-22): **12:30 Europe/Sofia on weekdays
and 12:00 at weekends**. The registered minimum margin between picks being ready and the
first kickoff is **60 minutes**. At a 10:30 dispatch the weekend margin is
below 60 minutes, and that was accepted by decision. It is measured instead by
its exposure: the number of days on which a kickoff would fall before picks
are ready. Measured 2026-11-21 over 2024-01-01 to 2026-11-20, at the run
duration the audit uses, it was zero. These values are constants in
[`scripts/schedule_deadline.py`](scripts/schedule_deadline.py), not
configuration keys.

### What a run records, and when it is red

Each picks run writes one outcome to `pick_runs`:

| outcome | meaning | run colour |
|---|---|---|
| `PICKS_MADE` | at least one pick saved and sent | green |
| `NONE_QUALIFIED` | the whole slate was evaluated and nothing met the rule; the client gets one plain line | green |
| `ALREADY_RAN_TODAY` | an earlier run had completed the day; nothing was done | green |
| `NO_FIXTURES` | no fixtures were found | red, unless the reference confirms an empty day |
| `NO_PRICED_FIXTURES` | fixtures were found but none had a price | red, unless every one is in a league only OddsPapi prices and its pull failed |
| `INCOMPLETE` | the evaluation did not finish | red |

**A lost card turns the run red**, so GitHub notifies. `NO_FIXTURES` is
green only when football-data.org confirms that nothing is scheduled that
day (state `NO_SCHEDULED_FIXTURES`). That reference covers **9 of the 30
configured leagues** (counted 2026-12-03), so its confirmation is a
statement about those nine. The loss report classifies each day as one of
three states: `PICKS MADE`, `NO FIXTURE QUALIFIED` (evaluated in full, and
nothing met the rule or there was nothing to evaluate) or `PIPELINE FAILED`
(anything else, including a day with no priced fixture).

### Where the data comes from now

* **Discovery** (fixtures and results): Flashscore (scraped),
  football-data.org, and API-Football.
* **API-Football is active**, on a FREE-plan account (100 requests a day):
  fixtures, their odds and match statistics. It was suspended from 2026-11-29
  to 2026-12-11 and from 2026-12-28 to 2027-01-01, when the provider restored
  the account. If it answers as unavailable, the run makes no further calls to
  it, and the run summary and the daily audit say so with the reason.
* **The Odds API is the main live price source.** It is spent within a
  monthly credit budget (`odds_api.monthly_credit_budget`, less
  `odds_api.safety_margin_credits`). The leagues in
  `odds_api.excluded_leagues` are not priced by it: England League Two,
  Norway Eliteserien, Poland Ekstraklasa, Austria Bundesliga, Denmark
  Superliga and Sweden Allsvenskan. It does not cover Romania, Bulgaria or
  Finland. Picks come only from priced fixtures, so some days have fewer
  picks or none.
* **Closing-line capture is retired** (`odds_api.closing_line_capture:
  false`, the operator's decision of 2026-11-29). Its workflow still runs on
  schedule, but it only checks that the key is live and prints the quota.
  It refreshes nothing and spends no credit. Setting the flag back to
  `true` restores it unchanged.
* **OddsPapi** prices home/draw/away in those nine leagues since s5.25. One
  pull runs before the picks step, makes at most six billable requests a
  day, and also carries on the comparison of its Pinnacle prices with The
  Odds API's. If the pull fails, those leagues are unpriced that day: the
  run records it as degraded and neither loses the card nor turns red. Its
  prices are stored only in the private database.
* **Every pick records its sources**: which feed supplied Pinnacle's price
  and which feeds the taken price came from. Figures are split by them, so
  a change of feed inside a cohort is visible.
* **Alerts.** There is no operator Telegram chat, by the owner's decision
  (`TELEGRAM_OPERATOR_CHAT_ID` is intentionally unset). Failures surface as
  red runs, GitHub notifications and annotations. The client chat receives
  only the daily card and the next day's settlement.

### Workflows

All workflows run on `main`. Cron times are UTC, and GitHub often starts
scheduled runs late.

| workflow | trigger | what it does |
|---|---|---|
| [`daily-picks.yml`](.github/workflows/daily-picks.yml) | manual (the 10:30 Europe/Sofia external dispatch); schedule `0 11 * * *` (late fallback) | discovery, odds, settlement, the OddsPapi pull, picks and the card; then results and a second settlement |
| [`non-gating-tests.yml`](.github/workflows/non-gating-tests.yml) | after Daily Betting Picks; manual | the tests outside the gate; a failure, or any skip not on the allow-list, reddens this workflow, never the card |
| [`reminders.yml`](.github/workflows/reminders.yml) | after Daily Betting Picks; schedule `0 13 * * *`; manual | the tests marked `calendar` (date-bound decisions) and `live` (live external state); any skip not on the allow-list reddens it |
| [`ci-audit.yml`](.github/workflows/ci-audit.yml) | after Daily Betting Picks, Closing Line Capture, Paper Trading Report; schedule `0 12 * * *`; manual | reads each completed run's log, and goes red on a broken or skipped core step |
| [`paper-trading-report.yml`](.github/workflows/paper-trading-report.yml) | schedule `23 10 * * *`; manual | the paper-trading report, delivered to the operator channel (a GitHub annotation while it is unset) |
| [`closing-lines.yml`](.github/workflows/closing-lines.yml) | schedule `47 10 * * *` and `17 11,13,15,17,19,21,23 * * *`; manual | retired capture: checks the key, prints the quota, spends nothing |
| [`gate-clock-purity.yml`](.github/workflows/gate-clock-purity.yml) | push to main touching src, scripts, tests or config; schedule `17 3 * * 1`; manual | runs the gate at six clock settings and fails if any outcome moves |
| [`secret-scan.yml`](.github/workflows/secret-scan.yml) | every push, every branch; manual | scans the whole history for secrets with gitleaks, values never printed; a finding reddens this workflow, never the card |
| [`candidate-goals.yml`](.github/workflows/candidate-goals.yml) | after Daily Betting Picks; manual | the BTTS / O/U 1.5 candidate's hidden measurement: records the would-be picks in a private table, reads their closing prices, prints progress toward the four registered checks as counts only; never touches the card |
| [`closing-prices.yml`](.github/workflows/closing-prices.yml) | after Daily Betting Picks; manual | stores Pinnacle's closing price for every settled pick in a private table and prints closing-line value as aggregates; never touches the card |
| [`apifootball-status.yml`](.github/workflows/apifootball-status.yml) | manual | one read-only API-Football account request: active or not, plan, requests used, daily limit; never the key |
| [`news-enrichment.yml`](.github/workflows/news-enrichment.yml) | after Daily Betting Picks; manual | the shadow news-enrichment pilot: searches the news for the day's picks and classifies each into a private table, counts only in the log; never touches the card |
| [`flashscore-uefa-probe.yml`](.github/workflows/flashscore-uefa-probe.yml) | manual | loads Flashscore's Champions, Europa and Conference League results pages several times and prints whether they load (read-only, writes nothing) |
| [`fixture-horizon-probe.yml`](.github/workflows/fixture-horizon-probe.yml) | manual | a read-only probe of tomorrow's fixtures for the schedule margin; persists nothing |

`config/config.yaml` is gitignored. **CI copies `config/config.example.yaml`
over it** before anything reads the configuration, so the example file is
what runs in production.

## How the run protects the card

* **Of the tests, only the gate can stop the card.** Before `--update`,
  the picks run executes only the capture-critical tests:
  `-m "capture_critical and not calendar and not live"`. On 2026-12-03 that
  was 1,552 tests.
* **Membership depends on what a test exercises.** A test is
  capture-critical if it imports a module on the path that writes a captured
  row (one hop through test helpers; `conftest.py` is never a hop), or if it
  is named in the `GATE_BY_NODE` list in
  [`scripts/capture_critical.py`](scripts/capture_critical.py).
* **The other tests run in `non-gating-tests.yml`** (1,419 on 2026-12-03)
  and in `reminders.yml`. They can redden their own workflow, never the card.
* **The standing rule: a gating test is a pure function of the
  repository**, with no network, clock or working-tree dependence. Two parts
  of it are enforced:
  * tests that read live external state are marked `live` and are outside
    the gate;
  * clock dependence is checked by
    [`gate-clock-purity.yml`](.github/workflows/gate-clock-purity.yml), which
    runs the gate on the real clock and at five fixed instants (a month end,
    a year end, a leap day and both Europe/Sofia daylight-saving changes) and
    requires identical outcomes.
* **The selection harness**
  ([`scripts/selection_harness.py`](scripts/selection_harness.py)) replays
  a past day offline through the real `--picks` entry point, inside a
  container built with CI's package pins and with the network blocked. It
  hash-checks the picks, the shadow picks, the `pick_runs` row and the card
  text against [`docs/selection-harness/manifest.json`](docs/selection-harness/manifest.json).
  Its frozen inputs are never committed, because they contain third-party
  odds. The repository holds only the harness, the input digests and the
  output hashes.
  * The proof is `run-and-verify`, which replays every frozen day in a fresh
    container and verifies in one step. It exits 0 only when every day was
    replayed in that invocation and matched.
  * An output from an earlier run is rejected by its run id. Exit 1 means a
    mismatch, 2 a failed replay, and 3 a missing environment (Docker, the
    image or the frozen inputs). Exit 3 is never a pass.

## What was measured

Every figure below says what it is, how many observations it rests on and
when it was taken. *Measured* means read from recorded outcomes;
*simulated* means a replay of a rule over past fixtures. Figures computed
from bookmaker prices supplied by providers whose terms do not permit
publication are **withheld**: the finding and its method are stated, the
numbers are not (see [Data sources](#data-sources)).

**1. The in-house models add no information beyond the market price.**
Each test compares log-loss against the margin-free price. Its figures are
withheld because they are computed from provider prices.

* *Measured 2026-10-23.* Walk-forward test of home/draw/away log-loss, five
  folds from 2025-08-01 to 2026-07-01. Priced matches fall in only three of
  the folds, all in one odds period. Every mix of model and market scored
  worse than the market alone. The penalty shrank steadily as the market's
  weight rose, reaching zero at 100%.
* *Measured 2026-11-12.* Each candidate feature tested against the price,
  walk-forward by month, on home-win outcomes scored from 2026-05-01. Elo
  difference, rest difference, recent form and the stored model probability
  each failed to improve out-of-sample log-loss.
* *Measured 2026-11-12.* The blend weights above, fitted per family: "market
  only" lies inside every weight's 95% interval. On the held-out fixtures
  the blend was never better than the market.

**2. Proportional de-vigging manufactures a favourite–longshot pattern.**
Removing the bookmaker's margin *proportionally* (dividing each implied
probability by their sum) creates the pattern even on a perfectly calibrated
book. Suppose a book adds its margin M in equal shares across n outcomes.
Then, by arithmetic alone, the de-vigged probability misses the true one by
gap = M × (p − 1/n) / (1 + M). Favourites look underpriced and longshots
overpriced, and the sign flips at p = 1/n. *Simulated 2026-11-12, synthetic
data only:* take a perfectly calibrated three-way book with a 6.6% margin
added in equal shares. De-vigged proportionally, its worst calibration gap
in any band is 2.76 points; the estimator that matches its margin model
shows none. An earlier market-wide test in this project used proportional
de-vigging. **Its figures, and those of its correction, are withheld** until
the test is re-run under the Shin and power methods as well, on a source
whose terms permit publication (see [Data sources](#data-sources)).

**3. The cost of betting is larger than any inefficiency found.** *Measured
2026-11-06 on the settled paper picks from 2026-08-11 (n = 1,639).* The
bookmaker margin built into the prices this system took (the sum of 1/odds
minus 1 over each taken price set) exceeds every pricing inefficiency the
project has found. **The figures are withheld** for the same reason as
item 2: they are measured on prices supplied by providers whose terms do not
permit their publication.

**4. The settled paper record, by selection rule.** One pick is one
observation. Voids are excluded, as are picks marked as never issued or as
built on corrupted data. Intervals are 95%, bootstrapped by fixture (4,000
draws). The rules and the cohorts are never pooled. The first three rows
were measured 2026-11-15, the s5.23 row 2026-12-03 and the s5.24 row
2026-12-10, the last two with
`python -m scripts.confident_backtest --prospective`.

| rule | period | n | hit rate | predicted | avg odds | return per 1-unit pick |
|---|---|---|---|---|---|---|
| standard + Claude review, before the paper flag | 2026-02-28 to 2026-08-10 | 1,067 | 51.5% (48.5–54.7) | 59.9% | 1.94 | −4.1% (−10.1 to +2.2) |
| standard + Claude review, paper | 2026-08-11 to 2026-11-09 | 1,816 | 58.6% (56.3–60.8) | 61.1% | 1.62 | −6.0% (−9.6 to −2.3) |
| standard, review removed, paper | 2026-11-13 to 2026-11-14 | 20 | 55.0% | 61.2% | 1.58 | −13.8% — two days, no conclusion |
| `confident_value`, cohort s5.23, paper | 2026-11-15 to 2026-11-29 | 105 | 55.2% (45.7–64.8) | 55.6% | 1.73 | −4.2% (−20.7 to +12.3) |
| `confident_value`, cohort s5.24, paper | 2026-11-30 to 2026-12-09 | 12 | 50.0% (25.0–75.0) | 54.6% | 1.74 | −14.3% (−57.3 to +29.1) |
| `confident_value`, cohort s5.25, paper | 2026-12-10 to 2026-12-11 | 4 | 25.0% | 55.3% | 1.74 | −56.3% — four picks, no conclusion |
| `confident_value`, cohort s5.26, paper | 2026-12-12 to 2026-12-16 | 61 | 59.0% (46.5–70.5) | 55.5% | 1.73 | +2.4% (−18.0 to +24.3) |
| `confident_value`, cohort s5.27 (current), paper | from the card after 2026-12-16 | 0 settled | — | — | — | — |

"Predicted" is the mean probability the system gave its own picks. The
review (removed 2026-11-12) could replace a pick; it reviewed 232 of the
first group's picks and 1,372 of the second's. No stake was placed on any
of them.

*Comparison, measured 2026-12-03.* These are the s5.23 fixtures on which
both the sent `confident_value` pick and the stored `standard` shadow pick
settled, paired by fixture as in the running-totals report:

| on the same 100 s5.23 fixtures | n | hit rate | predicted | avg odds | return per 1-unit pick |
|---|---|---|---|---|---|
| `confident_value` (sent) | 100 | 55.0% (45.0–64.0) | 55.5% | 1.73 | −4.6% (−21.8 to +11.2) |
| `standard` (shadow, never sent) | 100 | 57.0% (47.0–67.0) | 64.4% | 1.66 | −6.7% (−22.8 to +9.1) |

The paired difference (sent minus shadow) is −2.0 points in hit rate
(−14.0 to +10.0) and +2.1 points in return (−19.5 to +23.4). Both
intervals include zero.

**What these numbers do not show.** s5.23 is not a test of the rule's
claim. It is 105 picks over 15 days, its intervals are about twenty points
wide, and it is far short of the sample size registered for that test in
[the current rule's registration](docs/confident-value-prospective-registration.md).
s5.24 changed which fixtures can be priced, not the rule, and s5.25 changed
the two models' league strength and added nine leagues, again not the rule.
Each starts from zero and is never added to the one before it. s5.24 closed
on 2026-12-09 with 12 settled picks, far too few for any conclusion. s5.26
(2026-12-12) changed nothing but the data: API-Football's prices and
statistics returned on a new account, so the priced fixtures and their feeds
moved again. s5.25 closed on 2026-12-11 with four picks; all four have
since settled (one win, three losses), far too few for any conclusion.
s5.26 closed with the 2026-12-16 card: 61 picks from three cards, all
settled, an interval that includes both a loss and a gain. s5.27 (from the
next card) changed only the data: 47 clubs stored under two or three team
rows were merged, so Elo and Poisson read each club's history once.

**5. What the current rule is expected to do.** *Simulated: a backtest on the
held-out fixtures, kickoffs 2026-09-01 to 2026-11-09, registered 2026-11-13.*
448 picks: hit rate **57.4%** (52.7–61.8) against 55.6% predicted, average
odds **1.73**, return **−0.5%** per 1-unit pick (−8.5 to +7.2). That is the
whole claim: about 57% at about 1.73, a return near zero. It is not a claim
of an edge. For comparison, *measured*: the previous rule's picks as
actually saved on the same fixtures were 1,456 picks, 58.3% (55.8–60.9)
against 62.8% predicted, at 1.63, with a return of −5.5% (−9.6 to −1.2).

**The no-edge level, as a principle.** A pick at price *o* has no edge when
it wins exactly as often as the price implies once the margin is removed.
That is about 1 / (*o* × (1 + *m*)), where *m* is the margin of the taken
price over a margin-free price, so at 1.70 it is 1 / (1.70 × (1 + *m*)). To
return money at all, a pick at 1.70 must win more than 1 / 1.70 = 58.8% of
the time. The measured *m*, the no-edge level it gives, and the number of
picks needed to tell 57% apart from that level are **withheld**, because *m*
is computed from provider prices. Telling 57% apart from the previous rule's
58.3% would take five to eleven thousand picks, which is years.

Detail: [the decision paper](docs/decision-2026-11-01.md) ·
[the predictive audit](docs/predictive-audit-2026-08-07.md) ·
[the current rule's registration](docs/confident-value-prospective-registration.md) ·
[the ledger](docs/ci-audit-ledger.md), which records every stage with its corrections.

## Setup

CI uses **Python 3.11** on Ubuntu, with Chrome, Xvfb and camoufox for the
Flashscore scraper.

```bash
python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt -c constraints.txt
python -m camoufox fetch
cp config/config.example.yaml config/config.yaml
```

Environment variables, by name. Values belong in your shell or in GitHub
repository secrets, never in a file in this repository:

| variable | used for |
|---|---|
| `DATABASE_URL` | PostgreSQL connection |
| `BETTING_AGENT_ALLOW_SQLITE` | opt-in to a local SQLite file when `DATABASE_URL` is absent |
| `API_FOOTBALL_KEY` | API-Football (free plan): fixtures, odds and match statistics |
| `FOOTBALL_DATA_ORG_KEY` | football-data.org: discovery, results and the empty-day reference |
| `ODDS_API_KEY` | The Odds API, the live price source |
| `ODDS_PAPI_KEY` | OddsPapi, the daily pull before the picks; without it nine leagues are unpriced |
| `TAVILY_API_KEY` | the shadow news-enrichment pilot's search, after the card; without it the pilot's workflow goes red and the card is unaffected |
| `GROQ_API_KEY` | the shadow news-enrichment pilot's classification, after the card; without it the pilot's workflow goes red and the card is unaffected |
| `TELEGRAM_BOT_TOKEN` | the Telegram bot |
| `TELEGRAM_CHAT_ID` | the client chat, which receives the card and the settlement |
| `TELEGRAM_OPERATOR_CHAT_ID` | read by the alert path; intentionally unset, so alerts become GitHub annotations |
| `MODEL_HMAC_KEY` | integrity check on saved ML model files |

Without `DATABASE_URL` the program refuses to start, unless
`BETTING_AGENT_ALLOW_SQLITE=1` opts in to SQLite. The test suite sets that
and removes `DATABASE_URL`, so tests never reach production.

```bash
python -m src.agent.betting_agent --update     # fixtures and odds
python -m src.agent.betting_agent --picks      # select and send
python -m src.agent.betting_agent --settle     # grade
python -m pytest tests/
python -m scripts.confident_backtest --prospective            # running totals, per cohort
python -m scripts.oddspapi_probe --report --since 2026-12-03  # OddsPapi agreement, aggregates
python -m scripts.gate_clock_purity                           # the gate at six clock settings
```

The selection harness needs frozen inputs on the local machine and Docker:

```bash
docker build -t selection-harness scripts/harness
python -m scripts.selection_harness run-and-verify   # the proof; exit 0 = every day fresh and matched
```

Every configuration key, with its reason, is in [`config/config.example.yaml`](config/config.example.yaml).

A new table must enable row level security in the same step: in its
migration, or through `create_tables_with_rls` in
[`src/data/database.py`](src/data/database.py).

## Data sources

| provider | supplies | terms | checked |
|---|---|---|---|
| [football-data.org](https://www.football-data.org/) | fixtures and results for 9 of the 30 configured leagues, and the reference that confirms an empty day | attribution required (below); no clause restricts commercial use | 2026-12-03 |
| [The Odds API](https://the-odds-api.com/) | the prices the picks are taken at | values derived from its data may be calculated and displayed; reselling or redistributing the data as a standalone product is not allowed; attribution not required | 2026-12-03 |
| [Flashscore](https://www.flashscore.com/) | fixtures, results, match statistics (scraped) | forbids commercial use, automated access and making its content public | 2026-12-03 |
| [API-Football](https://www.api-football.com/) | fixtures, odds and expected goals; active on a free-plan account; suspended 2026-11-29 to 2026-12-11 and 2026-12-28 to 2027-01-01 | does not license publication of its data; the terms page refused a direct fetch, so it was read via search | 2026-11-11 |
| [OddsPapi](https://oddspapi.io/) | Pinnacle's home/draw/away prices for the nine leagues The Odds API does not price; never shown | its terms forbid reselling or redistributing its data as a standalone product. The provider confirmed in writing (2026-12-03) that private storage, comparison, publication of aggregate statistics, and use as an input to our selections are permitted, provided its prices are never shown or passed on. Nothing from it is published | 2026-12-03 |
| [football-data.co.uk](https://www.football-data.co.uk/) | not used | "private individuals only, NOT commercial or data training products using automated bots/scrapers/AI" | 2026-12-02 |
| [ClubElo](http://clubelo.com/) | not used | terms not obtainable | 2026-12-02 |

**football-data.co.uk in detail.** Its loader was deleted on 2026-12-03,
so nothing in the repository can download from it. No price from it
remains in the database (none on 2026-12-03). Results it loaded in earlier
seasons may remain in the match history and cannot be identified, because
the database recorded no source per result before 2026-12-03. Nothing
derived from it is published.

**This README publishes no data from Flashscore, API-Football, The Odds API
or OddsPapi**: no odds, results, rows or tables. Apart from arithmetic and
synthetic data, the only figures here that rest on their prices describe
our own picks: hit rate, predicted probability, average taken odds and
return.

**Withheld figures.** Figures computed from prices that include API-Football
or Flashscore data are withheld:
* the log-loss comparisons (item 1);
* the de-vigging band test (item 2);
* the cost of betting (item 3);
* the measured margin, with the no-edge level that follows from it (item 5).

football-data.co.uk is no longer a route to restoring them: its terms
exclude this use. **The registered route is OddsPapi historical odds**:
Pinnacle prices for settled fixtures, whose provider permits publishing
aggregate statistics. Items 1, 2, 3 and 5 would all be re-run on it. The
Odds API's terms also permit derived figures. **No re-run is in place yet**,
and the figures stay withheld until one is done and registered.
[`docs/findings-inventory.md`](docs/findings-inventory.md) is the single
place for the quoted terms, with fetch dates, and for the restoration
condition.

Football data provided by the Football-Data.org API.

## Disclaimer

This is a research project, not betting advice. Every result above is a
paper result: nothing was staked. Betting involves the risk of losing money,
and on the evidence here this system has no demonstrated edge over the
bookmakers' price. If gambling is affecting you or someone close to you,
contact a gambling support service in your country.
