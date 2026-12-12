# The goals track: pre-registration (Stage 53 B, 2026-12-11)

**REGISTERED BEFORE ANY RESULT WAS COMPUTED.** It is committed on the branch
`stage53-goals-track` before any model is fitted. Nothing in the live path
changes; the fingerprint stays `c2768a` (s5.25) until the owner approves
go-live.

**The owner's decisions it implements** (`docs/findings-inventory.md` §18):
* goals markets only;
* an in-house goals model in which bookmaker odds are a guide, never blended
  into the probability;
* built on goals now, with xG added later. xG and shots on target augment the
  model only where both teams have them at 10:30, and the model must run
  fully without them.

**The data behind it:** `docs/goals-track-data.md`.

## 1. Periods

| period | dates | use |
|---|---|---|
| ratings history | every completed match from 2021 on | fitting the goal model (§2.1) |
| calibration | 2025-07-01 to 2026-02-28 | choosing the half-life and Dixon-Coles ρ (§2.1), out of sample |
| ML training | from 2025-01-01, walk-forward by month | §2.2 |
| **development** | 2026-03-01 to 2026-08-31 | feature decisions (§2.2), the recalibration fit (§6) |
| **held-out** | 2026-09-01 to 2026-11-30 | the final evaluation and the go-live verdict; nothing is chosen on it |
| xG measurement | 2026-04-01 to 2026-11-30, walk-forward by month | §5 |

Every prediction uses pre-match state only: match-day kickoff, 10:30 Europe/
Sofia. Its inputs are matches strictly before the fixture's date.

## 2. The model

### 2.1 Goal expectation: the primary model, goals only

For the home team:

  log λ_home = log b(competition) + h + a(home team) − d(away team) [+ β·Δ]

and symmetrically for the away team, without h.

* **The terms:**
  * b is the competition's base: its mean goals per team-match.
  * h is the home factor; a and d are attack and defence.
  * β·Δ is the Stage 51 league-strength term, used on cross-league matches
    only: β = 0.0026015 and Δ = o_home − o_away, the live E-ab offsets
    (`models.league_strength: season_offsets`).
* **Estimation:** a Poisson regression on one row per team per match, fitted
  every Monday on the matches before it.
  * The rows are weighted by exp(−ln 2 · age / half-life).
  * There is an L2 penalty α = 1.0 on a and d, summed over rows, so a team
    with little history shrinks toward its competition's base.
* **Opponent adjustment:** it comes from a and d being estimated jointly.
  A strong attack meeting a strong defence lowers λ by construction.
* **Half-life:** chosen from {120, 240, 365, 540} days. The choice is the
  lowest out-of-sample Poisson log-likelihood of the goals scored in the
  calibration period, from weekly refits.
* **Dixon-Coles ρ:** fitted once, by maximum likelihood on the calibration
  period's out-of-sample λ, inside [−0.20, 0.20]. Fixed thereafter.

### 2.2 The ML layer

* **The model:** a gradient-boosted regressor (scikit-learn
  `HistGradientBoostingRegressor`, Poisson loss). Its settings are fixed now:
  * max_iter 300, learning_rate 0.05, max_leaf_nodes 15;
  * min_samples_leaf 50, l2_regularization 1.0;
  * random_state 20261211.
* **The rows:** one per team per match. The target is that team's goals.
* **Training:** walk-forward by month, on rows from 2025-01-01 to before the
  test month. The §2.1 inputs to its training rows are themselves out of
  sample (the weekly refits).
* **Features, goals-only:**
  * log λ for the team and for its opponent, from §2.1;
  * a(team) − d(opponent), and a(opponent) − d(team);
  * form, for the team and its opponent:
    * points per match and goals for and against over the last 5 and the
      last 10 matches;
    * goals for and against, decayed with a half-life of 5 matches;
  * rest days (capped at 30); home or away.
* **The owner's hypothesis features:**
  * strength gap = |r_home − r_away|, where r = a − d;
  * form gap = |points over the last 5, home − away|.
* **The augmentation (xG and shots):**
  * xG for and against, averaged over the team's last 10 matches with xG;
    left missing if it has fewer than 3;
  * shots on target for and against, likewise;
  * log λ from a second §2.1 model fitted on xG instead of goals, on matches
    with xG; missing for a team without such matches.
  * The booster takes missing values natively, so the model runs with or
    without them.
* **Probabilities:** λ_home and λ_away from the booster go into the
  Dixon-Coles score matrix (goals 0 to 10, ρ from §2.1). Every market follows
  from it: O/U 1.5, 2.5 and 3.5, and both teams to score.

### 2.3 Decided on the development period, by rules fixed now

Each decision compares mean out-of-sample log-loss over O/U 2.5 and O/U 3.5
on development fixtures, with a fixture bootstrap (4,000 draws, seed
20261211):
* **The hypothesis features are KEPT only if** adding them lowers it, with
  the 95% interval of the paired difference wholly below zero.
* **The ML layer is used only if** its point estimate is not worse than the
  §2.1 model alone. Otherwise the §2.1 model's λ go straight to the matrix.
* **The augmentation is NOT decided here.** §5 measures it. The rule runs
  goals-only unless the owner decides otherwise.

**The owner's hypothesis is also tested directly,** on development fixtures:
a Poisson regression of total goals on log(λ_home + λ_away) as an offset, plus
strength gap and form gap. It reports each coefficient with its 95% interval.
A negative coefficient supports "evenly matched teams in similar form score
fewer".

### 2.4 Simulation

* **The draws:** 10,000 scorelines per evaluated fixture, sampled from the
  Dixon-Coles matrix (seed 20261211). They give every market's probability.
* **Reported:** the largest absolute difference from the analytic
  probability, and the share of fixture-markets within three Monte Carlo
  standard errors (expected about 99.7%).
* **The selection uses the analytic probabilities.** The simulation is the
  check on them.

## 3. Eligible markets

* **O/U 2.5 and O/U 3.5:** eligible.
* **Team over 1.5:** not eligible; nothing prices it.
* **Both teams to score and O/U 1.5: eligible only if the §4 validation
  passes.**
  * Their backtest prices come from whichever provider stored them
    (API-Football before 2026-11-29).
  * Live, only OddsPapi prices them, and the card would show "min 1.50".

## 4. Validation of OddsPapi's prices for both teams to score and O/U 1.5

**Population:** every probe fixture (2026-12-02 onward) that has settled by
the run and is matched to our match.
* **Prices:** rebuilt from `/v4/historical-odds` (free, 5 s apart): the last
  ACTIVE Pinnacle entry at or before the probe's own fetch time. The stored
  probe rows are not used, because the totals parser before 447375a mixed in
  bookings markets.
* **Market ids:** both teams to score 104 (yes 104, no 105); O/U 1.5 108
  (108, 109); O/U 2.5 1010 (1010, 1011); 1X2 101 (101, 102, 103).
* **Probabilities:** Shin-de-vigged throughout.

**A market passes only if all three hold:**
* **(a) Calibration.**
  * It needs at least 100 settled fixtures; with fewer it is NOT EVALUABLE,
    and so not eligible.
  * The realised count must lie inside the central 95% interval of its
    Poisson-binomial distribution under the market's probabilities.
  * The logistic calibration slope's 95% interval must include 1.
* **(b) Consistency with the same fixture's O/U 2.5 line.**
  * From O/U 2.5, the implied Poisson total λ_T solves P(T ≥ 3) = p_over.
  * O/U 1.5: P(T ≥ 2 | λ_T) must lie within 0.05 of the market's p_over 1.5,
    in at least 90% of fixtures.
  * Both teams to score: λ_T is split into λ_home and λ_away so that the
    Skellam P(home) − P(away) equals 1X2's p_home − p_away. Then
    (1 − e^−λ_home)(1 − e^−λ_away) must lie within 0.07 of the market's
    p_yes, in at least 90% of fixtures.
* **(c) Overround.** 1/o_1 + 1/o_2 − 1 must lie in [0.015, 0.075] in at least
  95% of fixtures.
  * Basis: Stage 51 measured Pinnacle's O/U 2.5 at 0.0221 to 0.0587 on 738
    pairs.
  * Both teams to score and the 1.5 line carry somewhat wider margins, so
    the band is that one widened by 0.0075 on each side.

## 5. Does xG and shots data improve the model? (measured, not decided)

* **The comparison:** walk-forward by month, 2026-04 to 2026-11. The
  goals-only model (§2.2 without augmentation) against the augmented one.
  Both are trained identically, differing only in the augmentation features.
* **The population:** all completed fixtures in the configured leagues. The
  outcomes come from scores, so no price is needed.
* **Per market** (O/U 1.5, 2.5, 3.5, both teams to score):
  * log-loss, as a paired difference with its 95% interval;
  * calibration intercept and slope.
* **Reported on two populations:**
  * (i) all fixtures;
  * (ii) the fixtures where both teams have at least 3 prior xG matches in
    the 120 days before. This is the coverage the gain needs, with its count
    per month.
* **The figure that decides the question:** the size of the gain on (ii),
  and how much of the card's population (ii) covers.

## 6. Selection, evaluation and the go-live criterion

**The rule** (one pick per match, eligible goals markets only):
* **A leg qualifies when:**
  * its price is in [1.50, 3.00];
  * the model's probability is ≥ 0.50;
  * the model's probability × price ≥ 1.05.
* **Among qualifying legs,** the highest model probability is picked.
* **The market guard:** a leg is skipped when the model differs from the
  de-vigged market by more than 0.20. Each skip is counted and reported as a
  likely data error.
* **No daily quota.**
* **Price and market, as `confident_value` defines them:**
  * the price is the median across the feed's books inside one snapshot
    (`cv.slots`, taken);
  * the market is the anchor's Shin probability (`fair`).

**Arms, on the same fixtures:**
1. the goals rule;
2. the goals rule without the market guard;
3. the goals rule with the band floor at 1.70;
4. `confident_value` as live in s5.25 (E-ab + P-ab, the deployed weights).

**Per market,** on every priced fixture in the period:
* log-loss and calibration, for the model alone and for the market alone;
* the paired difference, with its 95% interval.

**Per arm:**
* picks, and picks per market;
* predicted and realised hit rate;
* average price;
* return per 1-unit pick;
* each with a 95% interval: a fixture bootstrap, 4,000 draws, seed 20261211.

**CLV:** against the latest Pinnacle price stored before kickoff, captured
within 60 minutes of it (`odds_snapshots`). Its coverage is reported, and it
is expected to be small.

**The go-live criterion, fixed now, on the held-out period:**
* **The goals rule's picks are CALIBRATED** when their realised number of
  hits lies inside the central 95% interval of the Poisson-binomial
  distribution under their model probabilities (100,000 simulations).
* **Otherwise:**
  * the report says by how much the model overstates;
  * a single recalibration per market is fitted on the development period's
    out-of-sample predictions for all priced fixtures (logistic, intercept
    and slope on the logit). It is applied to the held-out predictions, the
    selection is re-run, and the result is reported.
* **Either way, the owner decides go-live** with the numbers in hand.

## 7. Guards and publication

* **Pre-match state only; time-ordered splits; nothing tuned on held-out.**
* **Fixed now:** the settings of §2, the band, the floors and the guard.
* **No imputation:** an unrated team or a missing statistic is counted, never
  imputed.
* **Publication:**
  * The match statistics and most backtest prices come from API-Football,
    whose terms do not license publication. Results go to the private
    reports folder; the repository gets decisions, methods and coverage.
  * The §4 validation rests on OddsPapi, whose terms permit aggregates; its
    aggregates may be published.
