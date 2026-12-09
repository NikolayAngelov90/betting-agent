# OddsPapi O/U 2.5: re-validation, pre-registration (Stage 51 0b, 2026-12-09)

**REGISTERED BEFORE ANY RESULT WAS COMPUTED.** It is committed on the branch
`stage51-bundle` before the agreement is measured.

## 1. The question

Should the bundle's OddsPapi anchor cover O/U 2.5, as well as 1X2, in the
leagues The Odds API does not price?

## 2. Why the stored probe rows cannot be used directly

* The totals fix (447375a) landed on 2026-12-09 at 12:00 UTC.
* Every probe run from 2026-12-02 to 2026-12-09 ran after its card, on the
  old parser. That parser admitted bookings totals under the goals label.
* So the stored `totals` rows are tainted, and the agreement is rebuilt
  from source, as in A1.

## 3. Population

Every match that satisfies all of these:
* it has a stored probe row (`oddspapi_probe`, probe days 2026-12-02 to
  2026-12-09) with a matched `match_id` and an OddsPapi fixture id;
* it was completed by the time of the run. `/v4/historical-odds` serves only
  settled fixtures;
* it has a The Odds API Pinnacle O/U 2.5 pair in `odds` (bookmaker
  `TheOddsAPI-pinnacle`, `Over 2.5` and `Under 2.5`), both rows present.

These are, by construction, the overlap leagues: The Odds API prices them.

## 4. Measurement

* **The reference:** the The Odds API Pinnacle pair, at the later of its two
  rows' `timestamp`.
* **The OddsPapi price:** from `/v4/historical-odds` (bookmaker
  `pinnacle+30`), market id **1010** (goals full-time 2.5), outcomes 1010
  (over) and 1011 (under). For each outcome, the last ACTIVE entry created at
  or before the reference time.
* **Exclusions:** a market with no such entry for either outcome is counted
  and excluded, never repaired.
* **The figure, per market:** |Δp| = |p_over(OddsPapi) − p_over(The Odds API)|,
  each Shin-de-vigged on its own two-way pair (`oddspapi_probe.shin_probs`).
  For a two-way market the under's |Δp| is the same number.
* **Spacing:** one historical call per fixture, 5 s apart. The first refusal
  stops the run, and the figures are then computed on what was read.

## 5. Decision rule, fixed now

**Include O/U 2.5 only if ALL hold:**
* at least **40 markets** are measured;
* the median |Δp| is **≤ 0.005**;
* the 95th percentile of |Δp| is **≤ 0.02**.

Otherwise the anchor is 1X2 only.

## 6. Runtime guards, if included (fixed now)

An O/U 2.5 market from OddsPapi is used for a fixture only if EVERY guard
holds. A market failing any guard is DROPPED for that fixture, never
repaired.

1. **Explicit market id:** marketId 1010, outcomes 1010 and 1011. No path or
   label matching.
2. **The line is exactly 2.5:** where the outcome carries a line label, it
   must equal 2.5.
3. **Both legs are active and from the same market:** each leg's latest
   entry is active, and both come from market 1010 of the same fixture in
   the same response.
4. **The two-way overround 1/o_over + 1/o_under − 1 is within [0.020, 0.060].**
   * Basis, measured before this registration on the reference's own prices,
     not the test figure: 738 The Odds API Pinnacle O/U 2.5 pairs stored from
     2026-04-03 to 2026-12-09 had overrounds from 0.0221 to 0.0587, with
     median 0.0309, 0.5th percentile 0.0229 and 99.5th percentile 0.0556.
   * The band contains every observed pair, rounded outward to 0.005.
   * An overround outside it means a mispriced, half-suspended or
     mislabelled market: the bookings defect produced pairs priced like a
     different line.

## 7. Publication

* **OddsPapi terms permit aggregate statistics,** so the result is recorded
  in the repository as aggregates.
* **No price is committed.**
