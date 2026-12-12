# The goals track: the decision (Stage 53 B, run 2026-12-11)

Run as registered in `docs/goals-track-registration.md` (commit `53f452b`,
made before any result), with `scripts/goals_track_study.py` and
`scripts/goals_market_validation.py`, read-only. The scripts are archived
on the unmerged branch `stage53-goals-track` (results commit `ec6ba5f`).

**The figures are WITHHELD from this public repository.** The match statistics
and most backtest prices come from API-Football, whose terms do not license
publication. The full results are in the private reports folder
(`s53/goals-track-results.md`). This document holds the decisions, the
method and the coverage.

## Go-live verdict: NOT CALIBRATED. The registered criterion fails.

* **On the held-out months** (2026-09 to 2026-11), the goals rule's picks win
  far less often than the model says. The realised count of hits lies well
  outside the 95% interval the model's own probabilities give.
* **The development months show the same gap,** smaller.
* **The registered single recalibration** (logistic per market, fitted on the
  development months) does NOT bring the held-out picks inside their interval.
* **Why recalibration cannot fix it.** The value check keeps exactly the legs
  where the model sits above the price. Among those legs the model's error is
  largest by construction, so a correction that is right on average stays
  wrong on the legs selected.
* **The return** of the goals rule's held-out picks is negative, with its
  interval excluding zero. `confident_value`, on the same fixtures, stays
  calibrated.

**Whether to go live is the owner's decision.** This study does not support
it.

## What else was found

* **Model against market.** The model alone is worse than the de-vigged market
  in every goals market, in both periods, and it is over-confident. The
  market's own calibration is close to ideal.
* **The owner's hypothesis is supported:** evenly matched teams score fewer
  goals than the base model expects. The coefficient on the strength gap has
  a 95% interval wholly on the expected side. The form gap shows no effect.
  The hypothesis features were kept by the registered rule: they improved
  development log-loss slightly.
* **The ML layer was used:** it beat the goal model alone on development.
* **The simulation agrees** with the analytic probabilities within Monte Carlo
  error.

## Does xG or shots data improve the model?

**No measurable gain.** In no market does adding xG and shots on target
improve out-of-sample log-loss with an interval excluding zero. That holds on
all fixtures and on the fixtures where both teams have xG history, and
calibration gets slightly worse with them.

**On this evidence, acquiring a statistics source would not improve this
model.** The coverage behind the test: fixtures with xG history for both
teams grow from almost none in April 2026 to most of November's.

## Both teams to score and O/U 1.5: ELIGIBLE (§4 validation, OddsPapi aggregates)

OddsPapi's terms permit aggregate statistics, so these figures may be
published. The population is the 231 settled probe fixtures, with prices
rebuilt from historical odds.

| market | fixtures | hits, realised / under the market's probabilities (95% interval) | calibration slope [95%] | consistent with O/U 2.5 | overround in band | verdict |
|---|---|---|---|---|---|---|
| both teams to score | 231 | 132 / 130.4 (116 to 145) | 1.21 [0.32, 2.10] | 100% | 100% | ELIGIBLE |
| O/U 1.5 | 185 | 144 / 144.1 (133 to 155) | 0.91 [−0.13, 1.94] | 100% | 100% | ELIGIBLE |

* **The calibration test is weak at this size:** both slope intervals are
  wide.
* **The final evaluation included both markets.** The go-live verdict above
  is from that run. It is unchanged from the run without them.
