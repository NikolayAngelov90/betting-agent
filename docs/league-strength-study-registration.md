# League strength in cross-league matches: pre-registration (Stage 50 B1, 2026-12-09)

**REGISTERED BEFORE ANY RESULT WAS COMPUTED.** This is committed before any
candidate is fitted or scored. Nothing in the live path changes; the
fingerprint stays s5.24 / 7a2a20.

## 1. The defect, verified in code (2026-12-09)

* **Elo (`src/models/elo_system.py`, `fit`).** When the calendar year changes
  between consecutive matches, EVERY team's rating is regressed toward
  `DEFAULT_ELO` = 1500 by `models.elo_season_regression` (0.33).
  * All leagues are pulled to one mean, once a year, at 1 January, whatever
    their seasons.
  * The rest of the deployed Elo: K = 32, home advantage 65, a goal-difference
    multiplier ln(max(gd, 1) + 1), and a draw probability of
    max(0.15, 0.28 − |d| / 2000).
* **Poisson (`src/models/poisson_model.py`, `fit`).** A team's attack is its
  time-weighted average goals scored (home and away) divided by the GLOBAL
  average, and its defence the same for goals conceded. There is no opponent
  adjustment at all. So a dominant team in a weak league looks like a strong
  team in a strong league.
* **The live effect is small by construction.** The live 1X2 blend gives Elo
  0.04 and Poisson 0.02, and the market prices league strength. But both
  models, and the card's agreement line (which since Stage 48 counts Elo and
  Poisson), are wrong on European matches.

## 2. Data

* **The match stream:** every completed match in `matches`, in date then id
  order, as the deployed Elo consumes it (`get_completed_matches`). National
  teams (`world/%`) are excluded from the evaluation populations.
* **A team's domestic league, as of a date:** its most frequent league among
  its matches strictly before that date, excluding the UEFA competitions,
  `world/%` and `other/%`. With no such match, the domestic league is
  unknown.
* **Cross-league population:** completed UEFA club matches (Champions League
  858, Europa League 467, Conference League 625 since 2022-07) whose two
  teams have known and different domestic leagues. 1,014 matches qualify on
  today's data.
* **Within-league population:** completed matches in the 30 configured
  domestic leagues.
* **Seasons:** 1 July to 30 June. The test seasons are 2023/24, 2024/25,
  2025/26, and 2026/27 to 2026-12-08.
  * Ratings evolve match by match, and every prediction uses pre-match state
    only.
  * Every FITTED parameter (the offsets' shrinkage form is fixed below; the
    Poisson offset scale β in (d)) is fitted only on matches before the test
    season starts.
* **Season boundaries for (a):** 1 January for the calendar-year leagues
  (sweden/allsvenskan, norway/eliteserien, finland/veikkausliiga), and
  1 July for every other league.
* **Prices for (c):** M0a, Pinnacle Shin, from stored `odds` (pruned before
  2026-02-28), so they exist only from 2026-03.

## 3. The components and candidates

| id | component | what changes |
|---|---|---|
| **E0** | Elo, as deployed | nothing (the baseline) |
| **E-a** | Elo | regression at EACH LEAGUE's season boundary, toward the mean rating of that league's teams (by domestic league) at the boundary, same factor 0.33; the calendar-year global regression removed |
| **E-b** | Elo + league offsets | each league L carries an offset o_L, added to its teams' ratings when predicting and updating CROSS-LEAGUE matches only. After each cross-league match, o_home += η_L·(actual − expected) and o_away −= η_L'·(actual − expected), with η_L = 400 / (20 + n_L), where n_L is the league's prior cross-league match count. The 20 shrinks leagues that rarely play in Europe. Team ratings update as in E0 |
| **E-c** | Elo + market-implied offsets | o_L from a ridge regression (λ = 20) over prior cross-league matches priced by M0a. Its target is the market-implied Elo difference, 400·log10(p_h / p_a) − 65, minus E0's pre-match difference; its regressors are +1 for the home league and −1 for the away league. No opinion until at least 30 priced cross-league matches precede the prediction. INTERNAL ONLY |
| **P0** | Poisson, as deployed | nothing (the baseline): `PoissonModel` refitted every Monday on matches before it |
| **P-b** | Poisson + E-b offsets | λ_home·exp(β·Δ) and λ_away·exp(−β·Δ), with Δ = o_home − o_away from E-b; β fitted by maximum likelihood on cross-league matches before the test season |
| **P-c** | Poisson + E-c offsets | the same with E-c's offsets, when E-c has an opinion |

## 4. Metrics

* **Each component's own 1X2 log-loss and RPS,** on the cross-league
  population and on the within-league population.
* **By test season and pooled,** with 95% bootstrap intervals by fixture
  (4,000 draws, seed 20261209).
* **Paired differences, candidate minus its baseline:** E-a, E-b and E-c
  against E0; P-b and P-c against P0.
* **Counts:** fixtures each candidate could not rate.

## 5. Decision rule, fixed now

**A candidate enters the bundle only if BOTH hold:**
1. it improves its component's CROSS-LEAGUE log-loss against the baseline,
   with the 95% interval of the paired difference excluding zero; AND
2. it does not worsen WITHIN-LEAGUE log-loss: that interval includes zero,
   or shows an improvement.

**Then, and only then,** its live effect is quantified with the selection
harness replay of the frozen days and the held-out backtest: picks changed,
hit rate, return, intervals. Any adoption ships only inside the single
bundled cohort change.

## 6. Guards

* **Pre-match state only;** a match never informs its own prediction.
* **Fitted parameters** (β, the E-c ridge) come only from data before the
  test season.
* **The fixed constants** (0.33, η's 20, λ = 20, the 30-match minimum) are not
  tuned.
* **Unrated fixtures are counted,** never imputed.

## 7. Power, stated in advance

* **The detectable difference** at 80% power is about 2.8·sd(d)/√n.
* **Cross-league:** about 1,000 matches over four seasons, and sd(d) for an
  Elo variant of 0.05 to 0.10 nats, give about 0.004 to 0.009 nats pooled.
  Per season it is about twice that.
* **E-c and P-c are testable only in 2026,** on a few hundred matches at
  most, and are likely underpowered. That will be said.
* **The realised figures are reported** with the results.

## 8. Publication

Prices from providers whose terms forbid publication feed E-c and P-c, and
the match history mixes sources. **Results stay in the private reports
folder;** the repository gets the decision, the method and the coverage.
