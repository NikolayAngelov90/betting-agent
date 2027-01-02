# Price arms A, B and C: registration

Registered 2027-01-02 (Stage 58), before any arm result was computed. The
measurement is prospective and runs in shadow. It changes no pick, no shadow
pick and no cohort: s5.27 stays frozen at `8ce3bf`.

## Why

A pick anchored by API-Football records the median of one snapshot holding
only three books (Bet365, 1xBet, Pinnacle) as its price. The Odds API's
snapshot, taken minutes later, holds ten or more. On 2027-01-02 the owner's
assistant compared the two and found the recorded price higher on average.

**What was already known when this was written.** The finding came with figures
on settled picks since 2026-12-12: with a wide median below 1.70, 37 picks
returned less than the 68 at 1.70 or above. Those picks suggested arm A, so
they cannot also test it. Any replay on picks made before the start date below
is **exploratory** and never counts toward the rule.

## Population

* **The card's own picks** (`saved_picks`) made by the daily run, from
  **2027-01-03** on.
* **Left out: picks anchored by OddsPapi.** Their price is internal and is
  never shown.
* **Each arm is a filter on the card's picks.** It splits them into *kept* and
  *not kept*. It cannot add a pick the card did not make, because the models'
  outputs for the other legs are not stored. A rule built from an arm could
  also choose a different leg of the same fixture, so its picks must be
  measured in the selection harness before any bump.

## The prices

* **Card time:** when the day's pick run was recorded (`pick_runs`).
* **Window:** the 60 minutes before the pick was saved. Each book counts with
  its latest complete set in the window, validated by `market_spec` (all legs
  present, overround in band).
* **Wide median:** the median over bookmaker **brands**, across API-Football
  and The Odds API. It exists when at least **5 brands** price the leg.
* **One price per brand**, the median of the brand's rows. The groups:
  * Pinnacle: both feeds
  * 1xBet: both feeds (`1xBet`, `onexbet`)
  * Unibet and LeoVegas: every country version
  * Betsson and NordicBet
  * William Hill and 888
  * Winamax: both countries
  * BetOnline and BetAnySports
  * every other book is its own brand
* **How the groups were set.** The owner named Unibet/LeoVegas and 1xBet. The
  others are country versions of one book, or pairs quoting an identical price
  on more than half of their shared quotes since 2026-12-12 (William Hill and
  888: 92%).
* **Excluded:** exchanges (Betfair Exchange, Matchbook, Smarkets), Flashscore,
  OddsPapi and Betano.
* **Betano:** the price stored from the API-Football response the run already
  fetches, read at most 30 minutes before card time.
* **Good price:** 1 / probability, rounded **up** to two decimals. The
  probability is the one recorded on the pick.

## The arms

| arm | a pick is kept when | price it is measured at |
|---|---|---|
| A | wide median >= 1.70 | wide median |
| B | wide median >= 1 / probability | wide median |
| C | Betano price >= 1 / probability | Betano price |

A pick without the price its arm needs is **not evaluable** in that arm. It is
counted and reported, and it is neither kept nor dropped.

## Metrics, per arm, for kept and not-kept picks

Every figure has a 95% interval, and a second interval at 98.3% because three
arms are tested.

* **Volume:** picks a day. For C also the number of days with at least two
  kept picks, because the owner combines them in doubles.
* **Calibration:** mean predicted probability against the realised hit rate.
* **Return** per 1-unit pick at the arm's price.
* **CLV** at the arm's price: price / Pinnacle's closing price - 1, from
  `oddspapi_closing`, with coverage. The closing price includes Pinnacle's
  margin, so a CLV of zero still loses roughly that margin.

Voids are left out.

## Sample needed

* A pick at about 1.72 has a return standard deviation near 0.87 units. At 200
  picks the 95% interval on return is about plus or minus 12 points, so return
  alone cannot decide this. Showing a 5-point return needs about 2,400 picks.
* CLV varies far less. With a standard deviation near 6%, 200 picks give about
  plus or minus 0.8 points.
* So **CLV decides and return is a check**, at a minimum of:
  * **200** settled kept picks;
  * **100** settled not-kept picks;
  * a closing price for at least **70%** of the kept ones.

Below any of these the arm reads **COLLECTING**, and no figure from it is used
for a decision. It is read once, when it reaches the sample. An arm still short
on **2027-09-30** is closed as inconclusive and is not extended.

## Rule for proposing an arm

All of these must hold:

1. The kept picks' CLV is above zero, with the 98.3% interval above zero.
2. The kept picks' CLV is above the not-kept picks', with the 98.3% interval
   of the difference above zero.
3. The kept picks' return at the arm's price is above zero, and above the
   return of all evaluable picks at the same price source.
4. For C only: the price was really available (next section).

If more than one arm passes, the one with the higher lower bound on CLV is
proposed. Passing earns a proposal only. Adoption needs the harness
measurement, the owner's approval and a cohort bump after the freeze.

## Arm C: the selection effect

Keeping picks because a price is high also keeps prices that are high by
mistake, old or already gone. Using one named book removes the worst form of
this, which is taking the best of several books. Three checks cover the rest:

* **Persistence.** The `betano.bg` price at card time and 15 minutes later,
  from the comparison below. Condition 4 is that, among kept picks with such a
  reading, at least **80%** still offered the good price 15 minutes after the
  card.
* **Outliers.** C is also reported without picks where Betano is more than 5%
  above the wide median. If condition 1 fails without them, C fails.
* **Judging by results.** Condition 3 uses real results, which a stale price
  cannot improve.

## Comparison with betano.bg (7 days)

API-Football does not say which country's Betano it quotes. From the first
captured card, for 7 card days:

* **Source.** OddsPapi's `/v4/historical-odds`, bookmaker `betano.bg`, read
  the next day. It is free for finished fixtures, so it uses **no billable
  request**. It gives the price path with times, so both prices are compared
  at the moment the API-Football response was read.
* **Scope.** 1X2 and over/under 1.5, 2.5, 3.5 and 4.5, on at most 25 fixtures
  a day, the card's fixtures first.
* **Report.** The median and the 95th percentile of the absolute difference in
  percent, the share of identical prices, the age of each price, and how many
  ticks would change.
* **"Materially different"** means a median above **1%**, a 95th percentile
  above **5%**, or more than **10%** of ticks changing.

OddsPapi prices stay in a private table. Only aggregates are reported, and
none of its prices reaches the card.

## Isolation

* Private tables, RLS on. Nothing on the selection path reads them, and a test
  enforces that.
* The arms are computed after the card, in their own workflow. A failure there
  cannot touch the card.
* Public logs print counts only.
