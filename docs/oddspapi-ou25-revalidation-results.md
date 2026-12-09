# OddsPapi O/U 2.5 re-validation: the decision (Stage 51 0b, run 2026-12-09)

Run as registered in `docs/oddspapi-ou25-revalidation-registration.md`
(commit `3060829`, made before any result), with
`scripts/oddspapi_ou25_revalidation.py`. Aggregates only; no price is
committed.

## The decision

**1X2 ONLY.** The bundle's OddsPapi anchor does not cover O/U 2.5.

* **The registered minimum of 40 markets is not met.** Only **32** settled
  probe matches (of 219 from 2026-12-02 to 2026-12-09) carry a The Odds API
  Pinnacle O/U 2.5 pair to compare with. The Odds API prices totals for
  fewer leagues than it prices 1X2.
* **Agreement on those 32 is well inside the other two thresholds.** Median
  |Δp| is 0.0004 (threshold 0.005), and the 95th percentile is 0.0031
  (threshold 0.02). The maximum is 0.0199. So the fixed parser (447375a)
  reads the right market. The evidence is too thin under the registered
  rule, not contrary.
* **The runtime guards of §6 are therefore not built.** They remain the
  specification, should a later re-validation reach 40 markets.

## How the run went

* **First run:** stopped by the registered first-refusal rule after one
  market. The refusal was a per-endpoint throttle (`RATE_LIMITED`), not the
  quota.
* **Second run:** waited 30 s and retried on that throttle only (31
  retries). A quota refusal would still have stopped it. All 32 markets were
  read.
* **This deviation cannot change the decision.** The decision rests on the
  count (32 < 40), which the population fixes before any price is read.
