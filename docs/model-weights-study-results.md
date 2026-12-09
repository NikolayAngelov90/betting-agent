# Model-weights study: the decision (Stage 49, run 2026-12-09)

Run as registered in `docs/model-weights-study-registration.md` (commit
`88d358f`, made before any result), with `scripts/model_weights_study.py`,
read-only against the database.

**The numbers are WITHHELD from this public repository.** Every accuracy,
weight and return figure in the study is computed from bookmaker prices that
include API-Football's (its Pinnacle anchored the market until 2026-11-29),
and the match statistics themselves come from API-Football. Under the
withheld-figures policy (`docs/findings-inventory.md` §5) such figures are
not published. The full results, with every arm, family and tier, are kept
privately, outside the repository, at
`C:/Users/nikit/betting-agent-private/reports/model-weights-study-results-2026-12-09.md`.
What follows is the decision, the method, and the data coverage, which is
this project's own record.

## The decision

**NOT ADOPTED. The current weights stay.**
* **Part 1 of the registered rule fails in every family that could be
  tested.** It needs out-of-sample log-loss to improve against both market
  references with the 95% interval excluding zero.
* **The fitted log pools put essentially all of their weight on the
  market,** and every statistics model near zero. That agrees with the prior
  evidence stated in the registration.
* **The operator's arm** (market 0.20, the rest on the statistics models)
  produced probabilities measurably worse than the market alone on 1X2 and
  team goals, and no better on O/U 2.5.
* **None of the second-stage features improved held-out log-loss:** xG
  over- or under-performance, head-to-head, rest days, form.
* **Run through the `confident_value` rule,** all four arms kept their
  predicted hit rate inside the interval of their realised rate. Their
  returns could not be told apart from one another or from zero.
* **Market-only** remains the separate bundle question (inventory §9).

## What the data allowed

* **Priced fixtures,** 2026-03-01 to 2026-11-26: 5,047.
  * **DC-goals** could not rate 156 of them; **Elo** rated all.
  * **xG-Poisson** rated 824 and **SOT ratings** rated 1,143. The rest had
    fewer than the registered 5 prior matches with that statistic.
* **The registered minimum of 300 training sets** was met only for 1X2 and
  O/U 2.5 in 2026-11, and for team goals in 2026-10 and 2026-11. The other
  family-months were skipped, as registered.
* **BTTS has no test data:** The Odds API does not price it.
* **1X2 and O/U 2.5 were underpowered** for differences of the size the
  literature reports. A null there means "not shown", not "shown absent".

## B3: what a live stats arm would need

No rule passed, so there is nothing to implement. For the record:
* **No match statistics have been collected since 2026-11-26.** They came
  from API-Football alone, which is suspended, and the Flashscore stats path
  has no caller.
* **Any future stats-weighted arm first needs a statistics source** available
  for prior matches by 10:30, and the decision on Flashscore's terms that
  comes with it.

## B4: Footiqo

No sample export has been provided yet. Manual exports go to
`C:/Users/nikit/betting-agent-private/footiqo/`, outside the repository, and
are refused by `.gitignore`. They are never fetched programmatically, never
committed, and never loaded into Supabase or CI. Reports carry aggregates
only.
