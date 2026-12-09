# OddsPapi measurement probe: the day-7 report (2026-12-03 to 2026-12-09)

Registered in Stage 39 C, due 2026-12-09. The probe is read-only. It runs
after the card, never feeds a pick, and stores Pinnacle prices only in the
private database. **This report carries aggregates only, no prices**, under
OddsPapi's terms and the §9 display constraints in
`docs/findings-inventory.md`. Source:
`python -m scripts.oddspapi_probe --report --since 2026-12-03 --until 2026-12-09`,
run 2026-12-09.

## Runs

The probe ran on 7 of 7 days, every one OK.

## Matching

* **Our fixtures in the window:** 241.
* **Matched to an OddsPapi fixture:** 226 (93.8%).
  * By Flashscore id: 225.
  * By team names: 1.
* **OddsPapi fixtures in the fetched tournaments that are not ours:** 342.
  They are left unmatched by design.

## Coverage, three ways

| our fixtures | fixtures | matched |
|---|---|---|
| in leagues The Odds API prices | 192 | 178 (92.7%) |
| in the 6 excluded leagues (`odds_api.excluded_leagues`) | 33 | 32 (97.0%) |
| in leagues with no price source | 16 | 16 (100%) |

## Agreement with The Odds API's Pinnacle

Shin-de-vigged probabilities, |Δp| per outcome:

| market | outcomes compared | median | p90 | max |
|---|---|---|---|---|
| 1X2 | 516 (172 markets) | 0.0004 | 0.0047 | 0.024 |
| totals | 86 (43 markets) | 0.0006 | 0.085 | 0.230 |

* **The median capture gap is 6.0 minutes,** OddsPapi after The Odds API.
* **1X2 agrees:** same bookmaker, same prices, within rounding.
* **Totals have a defect, not a disagreement.** 6 of 43 totals markets
  differ by more than 0.05.
  * None of the 6 involves suspended ("inactive") rows, and their capture
    gaps are 3 to 13 minutes.
  * In the worst cases the probe's "Over 2.5" is priced like a lower line
    (about 1.37 to 1.42 against about 2.0).
  * The parser accepts any market whose path ends in `/totals`. That most
    likely admits a period total or a team total under the same line label,
    and the probe keeps whichever row came last.
  * The raw market path is not stored, so confirming it needs one billable
    call.
  * **Until it is fixed, OddsPapi totals must not be used.**
* **Suspended rows:** 296 of the window's rows were marked inactive by the
  bookmaker. None appears in the comparison above.

## Anchor-only potential

These are the leagues The Odds API does not price: the excluded six plus the
no-source leagues. An outcome counts where Pinnacle's Shin probability is at
least 0.54 at a price of at least 1.70.

* **Found:** 25 fixtures, 32 outcomes, in 7 days (about 3.6 fixtures a day).
* **This is a count of what the source could reach, not a pick rule.** The
  live rule would still blend and apply its floors.

## Budget

* **Billable requests:** 27 in 7 days (3.9 a day; the daily cap is 6).
* **The month's counter:** 31 of 250, including the 4 setup calls on
  2026-12-02.
* **At this rate a month needs about 120 of the 250.**

## Closing-line feasibility (`/v4/historical-odds`)

Measured 2026-12-09 on 3 settled, matched fixtures. The calls were
read-only and nothing was stored.

* **Free in practice:** the account counter read 31 before and 31 after.
* **Full price history:** 817 to 1,684 recorded 1X2 price changes per
  fixture, with history starting 4 to 11 days before kickoff.
* **A real closing line exists:** the last pre-kickoff Pinnacle 1X2 entry
  was 0, 6 and 26 minutes before kickoff.
* **Drift:** on the one fixture with a stored 10:30 Odds API Pinnacle
  price, closing moved by up to 0.042 in probability from it.
* **Cost:** the endpoint requires 5 s between calls, about 720 fixtures an
  hour. It only works on settled fixtures, and is refused once the monthly
  quota is exhausted.
* **Storage would be new.** It needs a private table, which needs RLS per
  `migrations/` (§10), or local files outside the repository. Either way it
  is a decision, not part of this probe.

## Recommendation, under the §9 constraints

1. **Adopt OddsPapi Pinnacle as the 1X2 anchor for the leagues The Odds API
   does not price, inside the single bundled cohort change.** Coverage there
   is 97 to 100% and 1X2 agreement is at rounding level.
   * The card must not show an OddsPapi price. For those leagues the
     displayed number would be our own derived figure: the minimum price at
     which the pick qualifies.
   * The budget fits: about 120 of 250 requests a month.
2. **Do not use OddsPapi totals until the parser selects the full-time game
   total unambiguously.** That fix is measurement-side and can precede the
   bundle.
3. **Closing-line measurement from `/v4/historical-odds` is feasible and
   free.** Collect it for settled picks once its storage (private table with
   RLS, or local files) is decided. `closing_line_capture` stays retired.
4. **Keep the probe running unchanged** until the bundle decision. It costs
   about 4 requests a day.

## Addendum, 2026-12-09 (Stage 50 A1): the totals defect, explained and fixed

* **The cause.** Pinnacle's BOOKINGS totals share the goals totals' path
  shape (`.../0/totals`) and outcome labels (`2.5/over`). The parser accepted
  any `/totals` path, so a bookings price could land under the goals label.
* **Explained:** 5 of the 6 bad markets were matched price for price to
  OddsPapi's bookings markets, using free `/v4/historical-odds`. Three were
  10922 (bookings 2.5) and two were 10926 (bookings 3.5). The sixth fixture
  had not settled, so its history cannot be read yet; its prices have the
  same shape.
* **The fix.** Totals are now labelled only by OddsPapi's own `marketId`:
  goals full-time 1.5, 2.5, 3.5 and 4.5 are 108, 1010, 1012 and 1014. The
  outcome label's line must also agree with the market's line. Tests use the
  real path shapes (bookings, first-half, Asian lines) as controls. Cost: 2
  billable requests, for the market list and one shape sample.
* **Agreement after the fix,** rebuilt from the real goals-totals market at
  the probe's own fetch times for the settled fixtures:

  | line | pairs | median | p90 | max |
  |---|---|---|---|---|
  | 2.5 | 31 | 0.0004 | 0.0030 | 0.025 |
  | 3.5 | 10 | 0.0006 | 0.0040 | 0.0044 |

  Before the fix, totals had p90 0.085 and max 0.230. They now agree at the
  same level as 1X2.
