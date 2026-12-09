# League-strength study: the decision (Stage 50 B2, run 2026-12-09)

Run as registered in `docs/league-strength-study-registration.md` (commit
`b336ad4`, made before any result), with `scripts/league_strength_study.py`,
read-only against the database.

**The numbers are WITHHELD from this public repository.** The match history
mixes providers whose terms do not license publication, and E-c and P-c are
built on bookmaker prices. Under the withheld-figures policy
(`docs/findings-inventory.md` §5) the log-loss, RPS, hit-rate and return
figures are kept privately, outside the repository, at
`C:/Users/nikit/betting-agent-private/reports/league-strength-and-injury-results-2026-12-09.md`.
What follows is the decision, the method and the coverage.

## The decision

**ALL FIVE CANDIDATES PASS the registered rule:** E-a, E-b and E-c against
E0; P-b and P-c against P0.
* **Part 1 holds for each:** pooled cross-league log-loss improves, with the
  95% interval of the paired difference excluding zero.
* **Part 2 holds for each:** within-league log-loss is not worse.
  * E-a improves it, with the interval excluding zero.
  * E-b's change is negligible.
  * E-c, P-b and P-c leave it unchanged by construction: their offsets act
    only on cross-league predictions.

**What passing does NOT establish:**
* **The candidates are alternatives, not a set.** Elo can take one of E-a,
  E-b and E-c; Poisson one of P-b and P-c. P-b is defined on E-b's offsets,
  P-c on E-c's.
* **Combinations were not registered and not tested.** E-a together with
  E-b, for example, is a new candidate and needs its own registration.
* **E-c and P-c are thin.** They have an opinion on about a quarter of the
  cross-league test matches, almost all in one season, and they rest on
  Pinnacle prices (internal only).

**Which candidate enters the bundle is the owner's choice,** made on the
specification in `docs/bundle-cohort-change.md`, item 3.

## The live effect (held-out backtest, 2026-09-01 to 2026-11-29)

The deployed `confident_value` rule was replayed over the held-out window,
swapping only the Elo and Poisson sources. Three paired arms were run:
E-a + P0, E-b + P-b and E-c + P-c.

* **Each arm changes at most 5 picks of about 560 in the window,** against
  the current models.
* **Hit rate and return cannot be told apart from the current arm** in any
  arm.
* **That is expected:** the live 1X2 blend gives Elo 0.04 and Poisson 0.02,
  and the market prices league strength.
* **The selection-harness replay of the frozen days needs the candidate in
  the live path.** So it is part of the bundle implementation, under the
  proof plan in `docs/bundle-cohort-change.md`.

## What the data allowed

* **Cross-league test matches:** 938 over the four test seasons (2023/24 to
  2026/27 to date).
  * Each team's domestic league is taken AS OF the match date.
  * So the registration's 1,014 matches (domestic leagues known on today's
    data) lose the matches early in a team's recorded history.
* **E-c and P-c had an opinion on 235 of them,** almost all in 2026/27. That
  is where the 30-match minimum of priced prior matches is first met.
* **Within-league test matches:** 30,243. Poisson rated all but 196.
* **The fitted Poisson offset scale β was zero** where no offsets preceded
  the test season: P-b in 2023/24, and P-c before 2026/27. In those seasons
  the candidate equals its baseline.
* **Power:** the realised detectable differences were below the observed
  pooled effects for every candidate. They are recorded in the private
  results.
