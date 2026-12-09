# League strength, the combination: the decision (Stage 51 0a, run 2026-12-09)

Run as registered in `docs/league-strength-combination-registration.md`
(commit `a01f0f9`, made before any result), with
`scripts/league_strength_study.py`, read-only. **The figures are withheld**
under the same policy as Stage 50. They are in the private reports folder
(`league-strength-combination-2026-12-09.md`).

**As a consistency check,** every Stage 50 arm reproduced exactly on the
same data and cut.

## The decision

**ADOPTED: E-ab + P-ab** (E-a's per-league season regression together with
E-b's league offsets, and Poisson scaled by those offsets). Every part of the
registered rule holds:

1. **Against the deployed models (the Stage 50 rule):**
   * E-ab and P-ab each improve pooled cross-league log-loss, with the 95%
     interval excluding zero.
   * Neither worsens within-league. E-ab improves it, and P-ab is identical
     by construction.
2. **Against E-b alone:** E-ab's pooled within-league log-loss is better than
   E-b's, with the 95% interval excluding zero.

**Live effect:** in the held-out backtest (2026-09-01 to 2026-11-29), the
pair changes 6 picks of about 560. Hit rate and return cannot be told apart
from the current models.

## What ships (Stage 51 step 2)

* **Elo:**
  * The calendar-year global regression to 1500 is REPLACED by a per-league
    regression at each league's season boundary, toward that league's mean
    rating, by `models.elo_season_regression` (0.33).
  * League offsets are learned from cross-league results, with
    η_L = 400 / (20 + n_L), and added on cross-league matches only.
* **Poisson:** on cross-league matches, λ_home·exp(β·Δ) and λ_away·exp(−β·Δ),
  with Δ the Elo offset difference.
  * β is the registered maximum-likelihood fit on cross-league matches
    before the current season's start (2026-07-01).
  * It is a tracked setting, to be refitted, with a record, at the next
    season boundary.
