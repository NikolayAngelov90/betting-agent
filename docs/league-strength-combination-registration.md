# League strength, the combination E-a + E-b + P-b: pre-registration (Stage 51 0a, 2026-12-09)

**REGISTERED BEFORE ANY RESULT WAS COMPUTED.** It is committed on the branch
`stage51-bundle` before the combination is fitted or scored. Data, method,
bootstrap and seed are Stage 50's (`docs/league-strength-study-registration.md`,
b336ad4), unchanged.

## 1. The owner's decision (2026-12-09)

* **Primary: E-b + P-b.**
* **E-c and P-c are REJECTED.** They derive the models from market prices,
  which removes the independent information the models are in the blend for.
* **One question is tested before E-b + P-b ships:** does adding E-a's
  per-league season regression to E-b improve it?

## 2. How E-b handles season regression, as Stage 50 ran it

Read from `scripts/league_strength_study.py`, `elo_pass`.

* **Team ratings** regress exactly as deployed (E0). That happens when the
  calendar year changes between consecutive matches in the stream, at the
  first match dated in a new year. EVERY team's rating is pulled toward 1500
  (`DEFAULT_ELO`) by 0.33 (`models.elo_season_regression`), whatever its
  league.
* **The league offsets o_L NEVER regress.** They carry across seasons and
  move only through cross-league results, with η_L = 400 / (20 + n_L).
  Because n_L only grows, a league's offset settles as its European record
  accumulates.

So E-b does not fix the 1 January global pull. The offsets correct
cross-league predictions, but every team's rating is still dragged to 1500
once a year.

## 3. The combination, E-ab + P-ab

| component | definition |
|---|---|
| **E-ab** | E-a's regression, which replaces the calendar-year global one: at EACH LEAGUE's season boundary (1 January for sweden/allsvenskan, norway/eliteserien and finland/veikkausliiga; 1 July for every other league), each team's rating moves toward the mean rating of its domestic league's teams at that boundary, by the same 0.33. Teams with no known domestic league regress toward 1500 at 1 July. PLUS E-b's league offsets, with the same η rule, added on cross-league matches only, and never regressed. The offsets are learned in E-ab's own stream, from E-ab's own expectations, so they are not E-b's numbers |
| **P-ab** | Poisson with E-ab's offsets: λ_home·exp(β·Δ) and λ_away·exp(−β·Δ), with Δ = o_home − o_away from E-ab. β is fitted by maximum likelihood on cross-league matches before the test season, exactly as P-b |

## 4. Metrics

These are Stage 50's: 1X2 log-loss and RPS, by test season and pooled, with
95% bootstrap intervals by fixture (4,000 draws, seed 20261209). The test
seasons are 2023/24 to 2026/27 to 2026-12-08, the same cut as Stage 50, so
the populations are identical.

**Paired differences:**
* E-ab − E0 and P-ab − P0, on cross-league and within-league matches (the
  Stage 50 rule);
* E-ab − E-b and P-ab − P-b, within-league (the new comparison).

**Within-league, P-ab and P-b are both identical to P0 by construction.**
Offsets act only on cross-league matches, so their within-league difference
is exactly zero. The within-league comparison of "the combination against
E-b + P-b" is therefore E-ab − E-b.

## 5. Decision rule, fixed now

**Adopt the combination (E-ab + P-ab) only if ALL hold:**
1. **The Stage 50 rule, for each of E-ab against E0 and P-ab against P0:**
   pooled cross-league log-loss improves, with the 95% interval excluding
   zero; AND within-league log-loss is not worse (the interval includes zero
   or shows an improvement).
2. **Pooled within-league log-loss of E-ab is better than E-b's,** with the
   95% interval of E-ab − E-b excluding zero.

**Otherwise E-b + P-b ships.** Then the 1 January global regression of
team ratings stays as deployed.

## 6. Guards and publication

* **Stage 50's guards apply.** Every prediction uses pre-match state only;
  β is fitted before each test season; constants are not tuned; unrated
  fixtures are counted.
* **Results go to the private reports folder.** The repository gets the
  decision, the method and the coverage.
