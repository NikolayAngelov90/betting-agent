# Both teams to score and O/U 1.5 from OddsPapi: the candidate's four checks (registered 2026-12-12)

**REGISTERED BEFORE ANY RESULT.** It is committed before the measurement
collects its first row. The owner approved the four checks on 2026-12-12
(`docs/findings-inventory.md` §18).

**Nothing in the live path changes; the fingerprint stays `975cd4`** (s5.26).
The would-be picks are stored in their own private table,
`candidate_goals_picks`:
* RLS on, created through `create_tables_with_rls`;
* never written to the card, `saved_picks`, `shadow_picks` or anything the
  selection harness hashes.

**Ship rule:** the markets ship only at the next authorised bump, and only if
ALL FOUR checks pass. Progress is reported in the weekly block of the cohort
report.

## The candidate

* **What it would add:** OddsPapi's Pinnacle as a FALLBACK anchor for both
  teams to score (Yes/No) and O/U 1.5 (Over/Under), in every configured
  league. It applies only where no other feed (The Odds API, API-Football)
  anchors that slot. The card would show "min <floor>".
* **The rule is `confident_value` unchanged,** as deployed in s5.26:
  * blended probability with the deployed weights (both teams to score and
    over/under: market 1.00, Poisson 0.00), so p is the Shin probability of
    OddsPapi's Pinnacle prices;
  * a leg qualifies at taken price ≥ 1.70 and p ≥ 0.54;
  * one pick per match: the qualifying leg with the highest p.
* **The would-be pick of a fixture** is its qualifying candidate leg with the
  highest p, when that p exceeds the live pick's (or the fixture has no live
  pick).
  * Fixtures whose live pick beats it are counted as "beaten", not stored as
    picks.
* **Its price:** the latest OddsPapi pull before the picks run on that day,
  under the live anchor's rule: one pull, one OddsPapi fixture, both legs
  active, before kickoff.
* **The other feeds:** any complete stored set from them, before that run, for
  the same market and line, means another feed anchors the slot, and the
  candidate does not act.

## The four checks

1. **Validation, at least 400 settled fixtures PER MARKET.**
   * The population is every settled fixture in the configured leagues with an
     OddsPapi pull for the market on probe day 2026-12-10 or later. Rows before
     that date came from the pre-447375a parser and are not used.
   * The price is the day's latest pull before kickoff.
   * Stage 53 §4's three tests, unchanged:
     * (a) the realised count inside the Poisson-binomial 95% interval, and
       the logistic calibration slope's 95% interval including 1;
     * (b) consistency with the same fixture's O/U 2.5 line (tolerance 0.05
       for O/U 1.5, 0.07 for both teams to score, in at least 90% of
       fixtures);
     * (c) the two-way overround in [0.015, 0.075] in at least 95% of
       fixtures.
   * Plus, as proposed: the slope's 95% interval no wider than ±0.3 around its
     estimate.
2. **The hidden shadow, at least 100 settled would-be picks.** Their realised
   number of hits must lie inside the central 95% interval of the
   Poisson-binomial distribution of their p (100,000 simulations).
3. **Timing, the same would-be picks, at least 100 with a closing price.**
   * The closing price is Pinnacle's last ACTIVE entry at or before kickoff,
     from `/v4/historical-odds` (free, 5 s apart).
   * |Δp| is between the pick's p and the Shin probability of the same
     selection at the close.
   * The median |Δp| must be ≤ 0.03.
4. **The §9 client-text guard,** extended to both markets with a
   planted-price test. It is written with the implementation, gates the card,
   and must pass before the markets ship.

**Each check reports, weekly:** its n against the target, and its state:
COLLECTING, PASS or FAIL. A check below its n is COLLECTING, never read as a
pass.

## A scope note, stated now

API-Football has priced both markets again since 2026-12-12. Wherever it
does, it anchors the slot, and the candidate does not act. So the candidate's
reach may be smaller than in the Stage 53 measurement. Its would-be picks,
and the shadow check's pace, measure that reach as it is.

## Collection (added 2026-12-12, after registration, counts only)

* **Where it runs.** `scripts/candidate_goals.py`, from
  `.github/workflows/candidate-goals.yml` after each Daily Betting Picks run.
  Would-be picks go to the private table `candidate_goals_picks` (RLS on,
  created through `create_tables_with_rls`). Nothing reaches the card,
  `saved_picks`, `shadow_picks` or the selection harness; the fingerprint
  stays 975cd4. Progress is in the weekly block of
  `python -m scripts.confident_backtest --prospective`, under
  `candidate_btts_ou15`.
* **Started 2026-12-12.** Days 2026-12-10, 12-11 and 12-12 were collected
  after their cards, from prices pulled before each card. That is permissible
  because the rule reads only what was available at the run.
* **The scope note, measured on the first day.** On 2026-12-12 API-Football's
  Pinnacle line anchored O/U 1.5 on 38 of 66 fixtures, and BTTS on none.
  Through API-Football only 1xBet and Bet365 price BTTS.
