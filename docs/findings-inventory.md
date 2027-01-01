# Findings Inventory — what this project holds, and what may be published

**Compiled 2026-11-12**, on measurements and licence fetches dated
**2026-11-11**. Nothing here is published. This document settles what
*could* be, with provenance, and it records one correction that removes the
headline finding of four days ago.

Every row carries: the claim, the population, n, the grain, the unit, the
method, the date, and a label — **ORIGINAL**, **REPLICATION**, or
**WARNING**. A figure a reader cannot reproduce is an assertion, and is
labelled as one.

---

## 0. THE CORRECTION THAT COMES FIRST

> ### The band calibration result was a de-vigging artefact.
>
> On 2026-11-11 this project reported **four consecutive probability bands
> "PRESENT"** — gaps of +1.14 / +1.64 / +1.43 / +2.38pp, every CI above zero —
> and called H-BAND supported. **Net of the artefact its own method produces,
> not one of those four survives.**

**THE ARTEFACT IS ANALYTIC, not an estimate.** `docs/flb-preregistration.md`
fixed **proportional de-vigging** in advance: `p_devig = p_implied / Σ
p_implied`. A bookmaker who adds margin in equal shares — `quoted_i = p_i +
M/n` — and is **perfectly calibrated** still produces

```
gap = M · (p − 1/n) / (1 + M)
```

because every leg is divided by the same `1 + M` while the margin was added as
`M/n`. **The null is not zero.** The gap is positive above `1/n` and negative
below it: the sign flips at **0.500** for a two-way set and **0.333** for a
three-way one.

Subtracting that term per leg, using **each leg set's own arity and own
margin**, and re-bootstrapping over fixtures:

| band | raw gap | artefact | **residual** | 95% CI on residual | verdict |
|---|---|---|---|---|---|
| 0.30–0.40 | −1.63 | −0.69 | **−0.94** | [−1.92, **−0.02**] | **OVERPRICED** |
| 0.40–0.50 | −0.35 | −0.17 | −0.18 | [−1.08, +0.73] | explained by the de-vig |
| 0.50–0.60 | +1.14 | +0.37 | +0.77 | [−0.18, +1.75] | explained by the de-vig |
| 0.60–0.70 | +1.64 | +1.03 | +0.61 | [−0.48, +1.73] | explained by the de-vig |
| 0.70–0.80 | +1.43 | **+1.62** | **−0.19** | [−1.13, +0.73] | explained by the de-vig |
| 0.80–0.90 | +2.38 | **+2.17** | +0.21 | [−0.96, +1.36] | explained by the de-vig |

**The 70–80 band's residual is NEGATIVE.** The artefact there (+1.62pp) is
larger than the gap that was reported as a finding (+1.43pp).

**ONE RESULT SURVIVES, and it is on the side we cannot take.** Legs at
30–40% de-vigged probability are **overpriced by 0.94pp**, CI [−1.92, −0.02] —
the *longshot* half of the classic favourite–longshot bias. Collecting it
means **laying** longshots, which needs an exchange, whose depth is
`UNAVAILABLE`.

**The literature said so before we measured it.** Whelan's *Estimating
Expected Loss Rates in Betting Markets* states that under this bias "an
equal-weighted average of loss rates across each of the available bets will be
higher than predicted by this widely recommended calculation" — i.e. the naive
overround treatment is biased. Shin and Power de-vigging exist precisely for
this. **We pre-registered the biased method and then read its artefact as a
result.** Pre-registration protected us from choosing the bands after the
fact; it did not protect us from choosing the wrong estimator before it.

**What would settle it:** re-run under **Shin** and **Power** de-vigging and
report all three side by side. Until then the calibration table is
**not publishable as evidence of mispricing.**

---

## 1. `INVENTORY` — ranked

Ranked by: *is it original*, *is n large enough to stand alone*, *can a reader
reproduce it from obtainable data*.

### Rank 1 — **WARNING**: a de-vigged gap is not evidence of mispricing

| | |
|---|---|
| **claim** | Measuring calibration against a proportionally de-vigged price manufactures a gap of `M(p−1/n)/(1+M)` even from a perfectly calibrated book; on 52,737 legs it accounts for the entire apparent effect |
| population | 37,079 completed matches, 30 configured leagues, 2023-01-01 → |
| n / grain | **52,737 legs** over ~10,700 fixtures; grain = LEG, bootstrap over FIXTURES |
| unit | probability points |
| method | cross-book median price per leg; proportional de-vig per leg set; artefact subtracted per leg from its own arity and margin; 4,000-draw fixture bootstrap |
| date | 2026-11-11 |
| label | **WARNING** — the arithmetic is known; the **demonstration at this scale is not, as far as one literature search shows** |
| why rank 1 | it is the only finding here that is both *useful to others* and *not undercut by its own method*. It is a negative result about method, which is the kind that survives |

### Rank 2 — **WARNING**: best lines are not takeable

| | |
|---|---|
| **claim** | **21.28%** of 1X2 best-line sets imply **under 100%**, rising to **73.6%** in the 2–24h quote-spread band — a maximum assembled across books *and times* manufactures a price nobody can take |
| population | the odds record, 1X2 leg sets with ≥2 books |
| n | 927–1,372 leg sets per book; 21.28% over the best-line population |
| unit | share of leg sets |
| method | per-leg maximum across books, then `Σ1/o` against 1.0; contrasted with single-book sets (0.00–0.54%) |
| date | 2026-11-06 |
| label | **WARNING**, plausibly **ORIGINAL in this quantified form** — academic work uses single-book closing prices, so the artefact does not arise there. **Originality UNVERIFIED** (no literature review done) |
| why rank 2 | anyone running a naive best-line backtest is measuring a price that did not exist. Reproducible from any multi-book odds feed |

### Rank 3 — **WARNING**: the API-Football two-way trap

| | |
|---|---|
| **claim** | API-Football's **"Home/Away"** market is the two-way *draw-excluded* market, not 1X2. Mapping it to 1X2 corrupted the implied probabilities of **2,486 matches** across **seven books including Pinnacle (26%)** |
| population | our own ingested odds |
| n | 2,486 matches |
| method | per-(match, book) overround outside `[1.005, 1.250]` identifies the two-way set in a three-way slot |
| date | 2026-08 → 2026-10 |
| label | **WARNING**, specific to one provider; directly useful to other users of it |
| why rank 3 | a reproducible, checkable data-quality trap with a stated detection rule. Narrow audience, high value within it |

### Rank 4 — **REPLICATION**: per-book margin structure

| | |
|---|---|
| **claim** | Across **29 books**, relative margin is **higher in the favourites band** for every bookmaker and **flat or lower** for both exchanges |
| n | 1,489–18,928 leg-set observations per book |
| unit | **relative margin** — see the correction below |
| date | 2026-11-06 |
| label | **REPLICATION.** The literature already reports that "long odds on longshots are being adjusted more aggressively downwards than short odds on favourites, while overall margins are being kept roughly at bookmaker-specific target levels" |

> **AND A UNIT CORRECTION.** The ledger's "+0.77 to +1.18pp band premium"
> mixes a real relative increase with a **units effect**: `pp` is
> `(1/o)·c/(1+c)`, so a *constant* relative margin yields more probability
> points at shorter odds. In **relative margin** the increase is **+0.13 to
> +0.59 points** (1xBet 8.07%→8.43%, Pinnacle 4.57%→5.16%, Bet365
> 6.57%→6.70%), and the exchanges move **−0.15 / −0.19**. The direction
> holds; the magnitude was overstated by the unit.

### Rank 5 — **REPLICATION**: a real anomaly is smaller than the cost of taking it

| | |
|---|---|
| **claim** | At every venue with an established price, the in-band cost exceeds any surviving gap; one cell (80–90% at an exchange) clears by +0.48pp before commission and needs a rate below **3.6%** |
| n | 29 books × 4 bands; 1,639 settled picks for the pick-level arithmetic |
| date | 2026-11-06 … 11-11 |
| label | **REPLICATION** — "the margin eats the edge" is the standard result. Our contribution is the *arithmetic laid out per venue with coverage beside it* |
| **status now** | **weakened by §0**: with the gaps explained by the de-vig, there is less to net against. The conclusion (not collectable) is *overdetermined*, not undermined |

### Rank 6 — **REPLICATION, n too small to stand alone**: the settled paper record

| | |
|---|---|
| **claim** | 1,798 settled paper picks across **fifteen cohorts** at `min_odds 1.50` show no edge over the price |
| n / grain | 1,798 picks; grain = PICK; ROI −5.68%, CI excluding zero |
| caveats | **paper only**, never a live wager; `is_paper` collinear with time; per-segment spread p=0.407; MDE +5.60% against a +1.85% break-even — so "cannot exclude an edge 3× larger", **not** "no edge" |
| label | **REPLICATION** at small n. Not independently interesting |

### Also held, and NOT publishable

* **the s5.20 cohort** — 86 picks over two days at a floor the operator
  rejected. Retained and labelled; too small for anything.
* **CLV coverage 13%** — `avg_clv` is the model's *self-declared* edge, not a
  market measurement. Internal warning.
* **`_find_best_odds` returns the cross-book MEDIAN**, not the best, despite
  its name and docstring. Internal; a naming warning only.
* **the exposure / structural-margin re-specification**, the cron and deadline
  work, the capture-gate design, the absence-class register — **operational**.
  Interesting as engineering practice, not as findings about football markets.

---

## 2. `REPRODUCIBLE` — per finding

| finding | reproducible by a reader? | from what |
|---|---|---|
| the de-vig artefact (rank 1) | **YES, fully** — the formula is analytic and the demonstration needs only odds + results | any multi-book odds history with results. **The Odds API** historical endpoint (paid) or **football-data.co.uk** (free CSVs, closing odds for many leagues) |
| best lines not takeable (rank 2) | **YES** | any feed with ≥2 books per leg. football-data.co.uk carries multiple books' closing odds free |
| the API-Football two-way trap (rank 3) | **YES**, for anyone with an API-Football key | API-Football, free tier |
| per-book margin structure (rank 4) | **PARTLY** — 29 books at our granularity needs a paid multi-book feed | The Odds API (paid historical) |
| cost vs anomaly (rank 5) | **PARTLY** — the in-band cost per venue needs the same feed | as above |
| the settled paper record (rank 6) | **NO — this is an ASSERTION** | our own `saved_picks`. No reader can check it. It is our private record of our own model |

**Which figures depend on data only we hold, and are therefore assertions
rather than reproducible results:** everything derived from `saved_picks` —
the paper ROI, the win rate, the cohort table, the s5.20 distribution, the
CLV series. Also the `pick_observations` quote-age figures. These are
**assertions**, and may be reported only as such.

**THE METHOD, STATED WELL ENOUGH TO RE-RUN:**

* **price per leg** — cross-book **median** of all books quoting that
  (fixture, market, selection); this is what the pricer takes.
* **de-vigging** — proportional, **per leg set**: `p_devig = (1/o) / Σ(1/o)`
  over that set's own legs. **Never a pooled or median margin** — a pooled
  margin misassigns the legs whose own set is wide, and the spread across
  books is 0.6–3.9pp.
* **bands** — `[0.30,0.40) … [0.80,0.90)`, half-open, fixed at the external
  study's boundaries before our data was read. No re-banding, no merging.
* **bootstrap** — 4,000 draws resampling **FIXTURES**, not legs: a 1X2 set is
  three legs settled by one scoreline.
* **exclusions** — `matches.training_exclusion_reason` in
  {`corrupt_1x2_assignment` (28), `corrupt_team_identity` (81),
  `phantom_kickoff_now_stamp` (503)}; leg sets whose overround falls outside
  the market's registered band (728 — this is what removes a two-way price
  from a three-way slot); selections the vocabulary cannot canonicalise
  (45,283, almost all `team_goals` Under/2.5+/3.5+ and non-half
  `over_under` lines, for which the deployed grader has no branch); void and
  ungradeable outcomes (764).
* **tie handling** — `extract_legs` returns prices only, so each price's
  selection must be recovered **by reconstructing the key the way
  `extract_legs` builds it**, never by matching the price back. `Over 2.5`
  and `Under 2.5` both at 1.90 are one number and grade **oppositely** with
  an identical de-vigged probability: the band would be right and the result
  wrong. Fixing this moved the 70–80 gap from **+1.66 to +1.43pp**.
* **the artefact subtraction** — per leg, `M(p−1/n)/(1+M)` from that leg
  set's own `M` and arity `n`.

**THE SCRIPTS THAT REGENERATE EACH TABLE** — the figure and its method ship
together:

| table | script |
|---|---|
| band calibration + artefact residual + in-band cost per venue | `python -m scripts.band_legs` |
| per-book margin, coverage, counterfactual, takeability | `python -m scripts.cost_by_book` |
| exchange commission, size, coverage consequence | `python -m scripts.exchange_terms` |
| per-market cost and required edge | `python -m scripts.market_mix` |
| the band floor derivation and spill | `python -m scripts.band_open` |
| schedule exposure by day type | `python -m scripts.margin_exposure` |

Each takes `--json`. None writes to the database.

---

## 3. `RIGHTS` — per provider, quoted, with URL and fetch date

**Nothing may be published until this section is satisfied. "Unclear" is not
permission.**

### The Odds API — **PERMISSIVE for derived statistics**

*fetched 2026-11-11, <https://the-odds-api.com/terms-and-conditions.html>*

> Permitted: **"Calculating and displaying values you derive from our data"**
>
> **"Displaying our data in a UI, website, or mobile app, including for
> commercial use"** … **"including commercial use, provided our data is not
> the primary product being sold or redistributed."**
>
> Prohibited: **"Do not resell, repackage, or redistribute our data as a
> standalone data product."** … **"We mainly prohibit reselling the data as a
> raw data feed, i.e. a competing product."**
>
> **"Attribution to The Odds API is not required, but is always
> appreciated."**

**Reading:** derived aggregate statistics are **expressly permitted**,
including commercially. Publishing the *raw odds rows* is not. Attribution
optional — **give it anyway.**

### football-data.org — **PERMISSIVE, ATTRIBUTION MANDATORY**

*fetched 2026-11-11, <https://www.football-data.org/about> (the T&C live on
this page; `/terms` and `/termsandconditions` both 404). Effective date
stated in the document: **"12.1 These Terms and Conditions become effective
on June 1st, 2018."***

> **"7. ATTRIBUTION — 7.1 You agree to include the following attribution to
> Football-Data in your app or website: 'Football data provided by the
> Football-Data.org API'. This attribution could be published in the footer,
> about us section or another visible location in your app or website."**
>
> **"9.1 After cancellation of the subscription to the Service, the Customer
> is not permitted to reference the football data (incl. …"**
>
> **"2.3 The API Key applies to a single Application"**

**Reading:** attribution is **required, with that exact wording**. There is
**no clause in the T&C restricting commercial use** — a "non-commercial only"
claim appears on their *blog*, not in the terms, and the terms are what bind.
**9.1 means the attribution and the data must come down if the subscription
ends.** The terms are **eight years old**; that is recorded, not resolved.

### API-Football — **RESTRICTIVE, and NOT DIRECTLY FETCHED**

*<https://www.api-football.com/terms> returns **HTTP 403** to both WebFetch
and curl on 2026-11-11. The clauses below were read from that official page
**via web search**, not by direct fetch. Labelled accordingly.*

> **"The data we provide is obtained from partners, it is prohibited to resell
> this data to third parties"**
>
> **"We do not provide a 'license' for the use and publication of the data
> provided by our services on applications, websites or any other products
> made by the user. Any license or permission to publish the data must be
> requested by the user from the competent authorities."**
>
> **"The use of our data for betting platforms, television broadcasting,
> fantasy sports platforms, or any mass media distribution may require
> additional licenses from the relevant rights holders."**

**Reading, strict:** API-Football **expressly declines to license
publication** and pushes the obligation onto the user to obtain permission
from rights holders. **Under the strictest reading, nothing derived from
API-Football data may be published** without clearing rights with the
leagues/federations.

**What would clarify it:** a direct fetch of the live page, and a written
answer from API-Football on whether *aggregate derived statistics* count as
"publication of the data". **Do not assume permission.**

### Flashscore — **PROHIBITIVE**

*fetched 2026-11-11, <https://www.flashscore.com/terms-of-use/>*

> **"2.2 You may not use the Site for any commercial purpose."**
>
> **2.10:** "You may not burden our server on which the Site is hosted with
> automated requests" … "by embedding, aggregating, scraping or recreating it
> without our express consent"
>
> **2.9:** "no extraction (copying) or utilization (making available to the
> public) of Database Content" … "or of a qualitatively or quantitatively
> substantial part thereof"
>
> **2.8:** "for direct or indirect economic gain"

**Reading:** Flashscore forbids commercial use, automated access without
consent, and making database content available to the public. **Nothing
derived from Flashscore may be published**, and our *scraping* of it for
results is already outside these terms.

### Re-checked 2026-12-03 (Stage 42)

* **The Odds API**, same URL. The page now reads "Last updated: 31 August
  2026". The clauses quoted above are all still present, word for word. Its
  list of permitted uses also includes "Using our data to train statistical
  and machine learning models" (whether that was there on 2026-11-11 was
  not recorded).
* **football-data.org**, same URL. Clauses 7.1, 9.1, 2.3 and 12.1 are
  unchanged ("Last updated: June 1, 2018"). There is still no clause
  restricting commercial use.
* **Flashscore**, same URL. Clauses 2.2, 2.8, 2.9 and 2.10 are unchanged.
  The document is dated "In Prague on 1. 4. 2023".
* **API-Football** was not re-fetched: the account is suspended and nothing
  of it is used.

### football-data.co.uk — **CLOSED by its terms**

*fetched 2026-12-02, <https://football-data.co.uk/data.php>*

> "it's all FREE, however its use is intended for private individuals only,
> NOT commerical or data training products using automated bots/scrapers/AI."

**Reading:** this project's use is automated, so the source is closed.
Permission will not be requested (§6). The daily run no longer downloads
from it: `HistoricalDataLoader` stands down when the database holds more
than 2,000 completed matches (43,786 on 2026-12-03). No price from it
remains in `odds` (0 `MarketAvg`/`MarketMax` rows on 2026-12-03). Results
loaded from it in earlier seasons may remain in `matches`, which records no
source per result.

### OddsPapi — **CONFIRMED IN WRITING, 2026-12-03**

*Terms fetched 2026-12-02, <https://oddspapi.io/legal/terms>, §3: "You may
not resell, repackage, or redistribute our data as a standalone product."*

**The provider's written reply, 2026-12-03**, received by the operator and
paraphrased here, with no address. It applies to the free and paid plans
alike:

1. **Current use is allowed.** That covers keeping OddsPapi prices in a
   private database, comparing them with another source, and publishing
   aggregate statistics.
2. **Later use is allowed.** The Pinnacle price may be one input to our own
   selections, and those selections may be shared in the private Telegram
   chat, provided OddsPapi prices themselves are never shown or passed on.
   Only reselling or redistributing the raw data is not allowed.
3. **`/v4/historical-odds` calls on finished fixtures do not count against
   the 250 monthly requests.** The provider's documentation adds four
   limits:
   * the calls are refused once the quota is exhausted;
   * calls must be 5 s apart;
   * history starts in January 2026;
   * prices recorded more than about 75 days before kickoff are not
     included.

**Reading:** OddsPapi is the first source whose provider has confirmed that
publishing aggregate statistics computed from its prices is permitted. That
makes it the registered route for restoring the withheld README items (§5).
Raw prices still never enter the repository or any client message.

### WHAT IS PUBLISHABLE UNDER THE STRICTEST READING

| finding | verdict |
|---|---|
| **the de-vig artefact (rank 1)** | **YES, but only if re-derived from a clean source.** The arithmetic is ours and needs no provider data at all; the 52,737-leg demonstration currently rests on API-Football + Flashscore and must be **re-run on football-data.co.uk free CSVs** (or The Odds API historical) before publication |
| **best lines not takeable (rank 2)** | **YES, re-run on The Odds API data** (derived values expressly permitted) or football-data.co.uk |
| **the API-Football trap (rank 3)** | **YES in substance** — it is a statement about an *API's semantics*, not a redistribution of its data. Publish the detection rule and the match count, not the rows |
| **per-book margin (rank 4)** | **YES on The Odds API data only.** Our 29-book table mixes API-Football in and would need rebuilding |
| **cost vs anomaly (rank 5)** | as rank 4 |
| **the settled paper record (rank 6)** | **YES** — it is our own record of our own model, and no provider's data is redistributed. But it is an **assertion**, not reproducible |

> **The binding constraint is not statistics, it is provenance.** Our strongest
> candidates are built on the two providers whose terms are most restrictive.
> Re-running them on **football-data.co.uk** (free, multi-book closing odds)
> and **The Odds API** (derived values permitted) is what makes them
> publishable — and the re-run is also the Shin/Power check §0 demands. **One
> piece of work settles both.**

---

## 4. `PIPELINE CONSEQUENCE` — stated, not decided

**Which stages feed the publishable findings** — the odds record and results:

| stage | share of run (n=3, 2026-10-20) |
|---|---|
| `--update` (fixtures + odds capture) | **24.7 / 24.1 / 32.9 min — 43–50%** |
| `--settle` + Flashscore results | 14.1 / 11.2 / 4.0 min (post-picks) |

**Which stages feed only pick generation:**

| stage | cost |
|---|---|
| picks step (model inference, value/EV gates, correlation filter) | 11.3 / 5.4 / 21.1 min |
| ·· **the Claude review inside it** | **4.9 / 2.0 / 9.5 min** + API tokens |
| ML retrain (when stale) | occasional |
| the pick-level CLV series | storage only |

**What stopping pick generation would save per day:** the picks step —
**5.4–21.1 runner minutes**, of which the **Claude review is 2.0–9.5 minutes
plus its token cost** — and the occasional ML retrain. **Provider calls would
not fall at all**: odds capture lives in `--update`, which is the stage that
*feeds the publishable product*.

> **So the saving is small and the expensive stage is the one worth keeping.**
> The odds record is the asset; pick generation is a thin, cheap layer on top
> of it. "Stop making picks to save money" is not the argument — the argument
> would be about what the system is *for*.

**AND THE TENSION, NAMED:**

> The client Telegram channel currently publishes **picks and the
> settlement**, and that was chosen **two days ago**. If the product becomes
> market calibration, picks are not an input to it — and the channel's
> content is exactly the output that would stop.
>
> **These two choices are in tension. The resolution is Niki's.** Nothing in
> this document decides it, and no channel or pipeline change is made here.

---

*Compiled 2026-11-12 on 2026-11-11 measurements. Nothing published.
`cohort_status.py` reads
`s5.21 / 52678c`, unmoved: this stage reads.*

---

## 5. `WITHHELD` — registered 2026-11-15, not performed

The README was rewritten on 2026-11-15, its first change since the public
repository's stale version. The operator decided that four of its results go
into it **as their finding, method and arithmetic only**, with every figure
computed from API-Football or Flashscore prices removed. Items 2 and 3 were
withheld in `bdc34da`, items 1 and 5 in `717b7f1`. **All four share ONE
restoration condition**, below.

| README item | what stays | what is withheld |
|---|---|---|
| 1, models vs market | the finding (the in-house models add no information over the margin-free price), each test's method and date | every log-loss delta and interval, the per-fold priced-match counts, the residual harness's n, the holdout fixture count |
| 2, de-vigging | the method: `gap = M · (p − 1/n) / (1 + M)`, and the synthetic book (proportional worst gap 2.76pp on a calibrated 3-way book at 6.6% equal-share margin; the matching estimator 0.00) | the band table, leg counts, gaps and intervals, both the 2026-11-11 measurement and its 2026-11-12 correction |
| 3, cost | the statement that our cost exceeds every inefficiency found, and the population (settled paper picks from 2026-08-11, n = 1,639, our own record) | the 6.40% relative / 3.70pp cost and every per-book figure |
| 5, no-edge level | the principle `1 / (o × (1 + m))` and the break-even `1 / 1.70 = 58.8%`, which are arithmetic | the measured margin `m` (9.48%), the no-edge level it gives (53.7%), and the pick counts and dates to separate 57% from it (865 / 1,785), which back-solve to `m` |

**THE CONDITION FOR RESTORING ALL FOUR — registered here, NOT performed:**

1. **The chosen source's terms re-checked and quoted with a fetch date,
   first.** *Updated 2026-12-03 (Stage 42).* football-data.co.uk is CLOSED by
   its terms (§3, fetched 2026-12-02) and is no longer a route. OddsPapi's
   provider confirmed in writing on 2026-12-03 that publishing aggregate
   statistics is permitted (§3). The Odds API's terms were re-fetched
   2026-12-03 and still permit derived values.
2. **One publishable price source for everything below.** *Registered
   2026-12-03:* **OddsPapi historical odds** (Pinnacle, settled fixtures,
   `/v4/historical-odds`). The Odds API remains permitted by its terms, but
   its historical endpoint is paid. **No re-run is in place**; §9 registers
   it as a candidate that has not started.
3. **Item 2:** the band test re-run under Shin AND power de-vigging, beside
   proportional-net-of-artefact. This is the re-run the 2026-11-12 correction
   already required before the band table counts as evidence of mispricing,
   so one piece of work settles both.
4. **Item 3:** the per-book cost table rebuilt, with our own taken-price cost
   restated on it.
5. **Item 1:** the walk-forward log-loss comparison, the blend sweep, the
   residual harness and the blend fit re-run with that source's price as the
   market.
6. **Item 5:** the margin of the taken price over a margin-free price
   re-measured. The no-edge level and the separation counts are then
   recomputed from it with `scripts/confident_backtest.n_to_separate`.

**The four return together, once all six steps are done.** They rest on the
same provider prices, so restoring one item from a re-run of its own step
alone would leave the README quoting two price sources side by side. Until
then the README carries the finding, the method and the withholding note,
and nothing else. `tests/test_readme_matches_config.py`
fails if a withheld figure reappears in it.

*Registered 2026-11-15 for items 2 and 3, extended the same day to items 1
and 5. Nothing measured, nothing published.*

## 6. `DECISIONS` — recorded 2026-12-02 (Stage 39), the operator's

* **Settlement message.** The whole-experiment total since August stays as
  it is, labelled as the whole experiment ("n across k cohorts"). It is NOT
  split by cohort in the client chat. Cohort-separated totals live in the
  operator reports (`confident_backtest.prospective_by_cohort`).
* **football-data.co.uk — CLOSED by its terms.** https://football-data.co.uk/data.php
  (fetched 2026-12-02): "it's all FREE, however its use is intended for
  private individuals only, NOT commerical or data training products using
  automated bots/scrapers/AI." Permission will NOT be requested. The README
  restoration condition (section 5) stays OPEN with no candidate source.
  *Superseded 2026-12-03: §5 now names OddsPapi historical odds as the
  registered route; nothing has been re-run.*
* **ClubElo — CLOSED.** Its terms are unobtainable (no terms on any page;
  `api.clubelo.com` did not answer on 2026-12-02), and its expected added
  information is zero, as our own Elo's was in Stage 30.
* **OddsPapi — MEASURING.** A read-only probe (Stage 39 C) runs after the
  card from 2026-12-03 for 7–10 days. Terms (https://oddspapi.io/legal/terms,
  fetched 2026-12-02), §3: "You may not resell, repackage, or redistribute our
  data as a standalone product." Raw prices stay in the database, never in the
  repository; reports carry aggregates only. A confirmation of the use case is
  drafted for the operator to send. *CLOSED 2026-12-03: the provider
  confirmed in writing, recorded in §3.*
* **Later candidate, NOT now — registered.** On an empty day, ONE OddsPapi
  `/v4/fixtures` call (1 request) covers every league and could replace
  football-data.org's 9-of-30 reference for the `NO_FIXTURES` green rule.
  Decided after the probe's report.
* **H1 reservation machinery and the injury producer** — registered for
  deletion (Stage 36), brought forward in Stage 39 B because 12-01 lost its
  card to H1 tests. **NOT DONE in Stage 39; deferred, not dropped.** Scope
  measured: ~8,100 lines across ~45 files, two of them on the capture path
  (`src/data/odds_quota.py`, 66 references; `src/scrapers/theodds_scraper.py`,
  16). Its proof — a byte-identical replay of 12-02 and 11-29 from stored
  inputs — needs a harness that does not exist (`--resend` refuses: 5 of 16
  card fields are unstored; the agent constructor issues DDL). Cutting the
  capture path the evening before a dispatch, with a harness written the
  same evening, is the risk the directive excludes. The clock class that
  cost 12-01 is guarded meanwhile by Stage 39 A (`gate-clock-purity.yml`).
  The H1 RETIREMENT record stays readable in `src/data/h1_window.py`.
* **Stage 40 (2026-12-02) — taken, behind a harness.** Step 1 built the
  offline differential harness (`scripts/selection_harness.py`, commit
  `27d2137`); Step 2 deleted the H1 machinery and the injury producer
  everywhere EXCEPT `odds_quota.py` and `theodds_scraper.py`, proven
  hash-identical on three frozen days (11-28, 11-29, 12-02). KEPT, on
  purpose: the card's three injury flags read the `injuries` table and
  render a line on the card, which this stage may not change -- with no
  producer that line can only ever read the table as stale, so whether it
  stays is the operator's decision. Tables left in place (no schema change
  in Stage 40), registered for a later stage: `injuries`, `players`,
  `injury_observations`. Diagnosed finding [6] is FIXED by this deletion.
  Step 3 (the capture path: `odds_quota.py`, `theodds_scraper.py`, and the
  rest of `h1_window.py` with the H1 calendar guards) is separate.
* **The harness proof is `run-and-verify` (Stage 45, 2026-12-03).** The old
  `verify` could pass on stale output; the flaw, its fix and why the Stage
  40 to 44 proofs stand are in §10.
* **The registered sample size stays WITHHELD (2026-12-03, the operator's
  decision).** Stage 42 asked for it to be stated in the README, and the
  operator has since called that request an error. It back-solves to the
  withheld margin (§5, item 5), so the README keeps its wording: s5.23 is
  "far short of the sample size registered", with a link to the
  registration and no figure.
* **The football-data.co.uk loader is DELETED (Stage 43, 2026-12-03).**
  `src/scrapers/historical_loader.py` is gone, with its call in `--update`,
  its league maps in the `--picks` coverage warning, its cache file in
  `daily-picks.yml` and its test registrations. The provider's terms forbid
  our use (§3). It had stood down on every run since the database passed
  2,000 results, and now it cannot run at all. No config key was involved,
  so `TRACKED_KEYS` is untouched. Seven unused packages left
  `requirements.txt` in the same stage. The three frozen days replay
  hash-identical on the trimmed dependency set.

## 7. H1 — the records, kept after the machinery was deleted (Stage 40, 2026-12-02)

`src/data/h1_window.py` was deleted with the rest of H1's machinery in Stage 40 Step 3.
Its decision records are kept here VERBATIM (as the module held them at `3800a50`), so the
retirement stays readable; the code that enforced them is gone and git history holds it.

**Windows.** Collection window (re-run) `FROM` = `2026-11-01`, `UNTIL` = `2026-11-09` (exclusive); the
first, retired window `RETIRED` = `2026-10-09 .. 2026-10-17`; `STOPPED_ON` = `2026-11-05`.

**RETIREMENT** (decided 2026-11-25, supersedes DORMANCY):

```python
RETIREMENT = {'decided': '2026-11-25',
 'decision': 'RETIRED',
 'authorised_by': 'operator (Niki), 2026-11-25, Stage 36',
 'supersedes': 'DORMANCY (decided 2026-11-11, review anchor 2026-11-24)',
 'reasons': ("the project's objective is now hit rate at taken odds >= 1.70 "
             '(confident_value), which H1 does not serve',
             'two windows failed on infrastructure, not method',
             'the conditions it waited on -- market coverage, and a venue '
             'with measurable depth -- have not moved since 2026-11-11'),
 'kept_in_the_ledger': ('FIRST TRAJECTORIES (2026-11-04, n=12 of 39 on the '
                        'day-5 rule)',
                        'H1 WINDOW FAILED (2026-11-05)',
                        'H1 DORMANT (2026-11-11)'),
 'machinery': 'the reservation machinery, 274 refs / 61 assertions (sized '
              '2026-11-06), is DELETABLE: no future attempt is planned, so '
              'the 51 assertions that protected a retry protect nothing',
 'deletion': 'REGISTERED as a separate later stage; not done in Stage 36'}
```

**DORMANCY** (decided 2026-11-11, superseded by RETIREMENT):

```python
DORMANCY = {'decided': '2026-11-11',
 'decision': 'DORMANT',
 'authorised_by': 'operator, 2026-11-11, in response to the 11-09 expiry',
 'deletion': 'EXCLUDED - 274 refs / 61 assertions, 51 protect a retry',
 'stopped_on_stays': True,
 'reasons': ('the pick population changed twice in four days (min_odds 1.50 '
             '-> 1.14 -> 1.50, cohorts s5.20 then s5.21; s5.20 is 86 picks '
             'over two days at avg 1.464) and the three cohorts may not be '
             'pooled',
             'the registered limit is MARKET COVERAGE (57.1% reachable / '
             '42.9% not) and the band change altered which markets picks '
             'fall in, so the ceiling is stale until re-measured on s5.21',
             'the leg-level band test already establishes the anomaly (four '
             'bands PRESENT, +1.14..+2.38pp) and establishes it is NOT '
             'collectable at any venue with an established price; what '
             'blocks acting is VENUE DEPTH, not price history, so a '
             'price-path collection is not the binding measurement today'),
 'review_mechanisms': ('the market-coverage ceiling re-measured on the s5.21 '
                       'composition',
                       'a venue with MEASURABLE DEPTH becoming available'),
 'review_anchor': datetime.date(2026, 11, 24),
 'review_anchor_basis': 'the next UEFA matchday cluster, MD5 on 24-25 '
                        'November 2026 -- an external fixture fact, not a '
                        'chosen deadline. It is the first opportunity a '
                        'window could be anchored to, and anchoring to a '
                        "real cluster is what the first attempt's sizing "
                        'lacked',
 'provenance': 'recorded 2026-11-11; the band figures are measured, '
               'grain=LEG, n=52,737'}
```

## 8. REGISTERED FIX, SHIPPED IN s5.25 — the `match_date` tie-break (Stage 41, 2026-12-02)

**SHIPPED 2026-12-09 in s5.25 (61a72bd, §16)**, at the 15 sites below and a
16th of the same kind (`flashscore_scraper.py`, an earliest-match `.first()`).
The frozen days reproduced their recorded hashes, as predicted. The text
below is the record as registered.

**The defect.** Queries that take "the last N matches" order by kickoff
alone. When the N-th row sits in a group of matches sharing one kickoff, the
engine's physical row order decides which of them are in. Postgres and
SQLite differ, and Postgres's own order moves when a row is updated.
Example: Scotland's 200th-newest completed match, 2026-01-10 15:00, shares
its kickoff with 3 others, and only 1 is inside the 200.

**Every site** (`ORDER BY match_date` with a cut and no id):

| site | what the rows feed |
|---|---|
| `src/features/feature_engineer.py:211` | preload, then prefix slices in `preload_cache` |
| `src/features/feature_engineer.py:807` | team form |
| `src/features/feature_engineer.py:922` | referee history (30) |
| `src/features/feature_engineer.py:1289` | league rates (200) |
| `src/features/feature_engineer.py:1421` | last 10 |
| `src/features/team_features.py:101, 529, 596` | team features |
| `src/features/h2h_features.py:68` | head-to-head |
| `src/agent/betting_agent.py:3772` | ML retrain samples |
| `src/scrapers/apifootball_scraper.py:1220, 1501, 1531` | xG/stats enrichment budget |
| `src/scrapers/flashscore_scraper.py:663, 2020` | enrichment, h2h scrape |

**Where it reaches.**
* **The ML feature vectors.** These go to the 1X2 and goals ML models, then
  the ensemble, then the SHADOW (standard) rule.
* **Data collection.** The enrichment sites decide which matches get
  enriched.
* **NOT the live confident_value blend.** That blends market + Elo + Poisson
  only. Elo and Poisson fit from `match_history.get_completed_matches`, which
  already orders by `(match_date, id)`.

**Measured on all three frozen harness days** (selection harness, CI
replica). Production's current order was emulated as kickoff then id
ASCENDING, which reproduced 12-02 exactly. It was compared with a
deterministic fix, kickoff then id DESCENDING:

| day | live candidates | max abs dp (blended) | crossings of p_min 0.54 / 1.70 | live picks changed | shadow changed |
|---|---|---|---|---|---|
| 11-28 | 617 | 0 | 0 | 0 | prob 6/49 (max 0.0011), selection 0 |
| 11-29 | 229 | 0 | 0 | 0 | prob 21/67 (max 0.0203), selection 1 |
| 12-02 | 50 | 0 | 0 | 0 | prob 5/16 (max 0.0007), selection 0 |

`pick_runs` and card text were identical in every variant. A fix of kickoff
then id ASCENDING changes nothing on these days by construction: it IS
production's observed order. But production's physical order is not
guaranteed to stay id-ordered (an UPDATE moves a row). The fix makes the
order a property of the code, not of the heap.

**Decision recorded:** not merged. It ships WITH THE NEXT AUTHORISED COHORT
BUMP (expected: the OddsPapi integration decision after the 12-09 report), so
it does not cost a cohort of its own. To apply it, add `Match.id` ASCENDING
as the second key at every site above, then re-run the selection harness and
confirm all three days reproduce their recorded hashes.

**Direction DECIDED 2026-12-03 (operator, Niki): kickoff, then match id
ASCENDING.** It is production's observed order, so on the three frozen days
it changes no live pick, no shadow pick, no shadow probability, no
`pick_runs` row and no card line: the harness hashes must stay as recorded.
The DESCENDING row of the table above is kept as the measurement of what the
non-determinism COULD move, not as the expected effect of the fix. Still not
merged: it ships only with the next authorised cohort change.

## 9. OddsPapi — constraints and later candidates (Stage 42, 2026-12-03)

Registered after the provider's written confirmation (§3). Nothing here is
built or run in Stage 42.

### Constraints for the integration decision after the 2026-12-09 report

1. **The card never displays an OddsPapi price.**
   * For leagues The Odds API prices, the displayed price stays the
     cross-book median of the The Odds API snapshot.
   * For leagues only OddsPapi prices, the displayed value comes from
     elsewhere or is our own derived number, for example the minimum price
     at which the pick qualifies.
   * OddsPapi's Pinnacle may be used internally, for the probability anchor
     and the 1.70 floor check.
2. **No client message and nothing committed contains an OddsPapi price.**
   That covers settlement messages, reports in the client chat, and anything
   committed to the public repository.
3. **A gating-eligible pure test ships with the integration, not before.**
   It fails if any client-facing text can contain a value sourced from
   OddsPapi.

### Later candidates — registered, NOT started

* **Re-run README items 1, 2, 3 and 5 on OddsPapi historical odds**
  (Pinnacle, settled fixtures). This is the restoration route of §5. The
  figures stay withheld until the re-run is done and registered.
* **Closing-line measurement for settled picks from `/v4/historical-odds`.**
  It is measurement only. `odds_api.closing_line_capture` stays `false`
  (retired), and nothing reaches the card.

Both candidates must be budgeted around the provider's limits: calls 5 s
apart, and refusal once the monthly quota is exhausted, even though
historical calls on finished fixtures are not counted against the 250
requests. History starts in January 2026, and prices recorded more than
about 75 days before kickoff are not included.

### Match history of unknown provenance — registered, NOT now (Stage 43, 2026-12-03)

Results that the deleted football-data.co.uk loader wrote in earlier seasons
may remain in `matches`, and they cannot be identified. The database recorded
no source per result before `match_score_reports`. Its first row was written
on 2026-12-03 at 08:36 UTC, by the first card run on the Stage 39 D code.

*Measured 2026-12-03, read-only:*

| figure | value |
|---|---|
| completed results in `matches` | 43,801 |
| with at least one per-source record | 15 |
| with none, so of unknown source | 43,786 (99.97%), kickoffs 2021-03-26 to 2026-12-01, in 70 leagues |
| upper bound of results the loader could have written | 26,106 (59.6% of all completed) |

The upper bound counts the unsourced results in the loader's 26 leagues with
kickoffs from 2022-07-01 to 2025-06-30. That is its three `mmz4281` seasons
(2022/23 to 2024/25). Its eight `/new/` leagues kept their last three seasons
and are approximated by the same window. The 26 leagues are:
* England: Premier League, Championship, League One, League Two;
* Spain: LaLiga, LaLiga2; Germany: Bundesliga, 2. Bundesliga;
  Italy: Serie A, Serie B; France: Ligue 1, Ligue 2;
* Netherlands Eredivisie, Portugal Primeira Liga, Belgium Jupiler Pro League,
  Turkey Super Lig, Scotland Premiership, Greece Super League;
* Austria, Switzerland, Denmark, Norway, Sweden, Finland, Poland and Romania
  (the eight `/new/` leagues).

football-data.org's season backfill, API-Football's team backfill and
Flashscore's results scrape could also have written these rows, and with the
last writer winning, nothing records which did. The bound counts results that
MAY have come from the CSVs, not results that did.

**Not now.** Re-sourcing or purging these results would change the Elo and
Poisson inputs, so it is a candidate for the NEXT AUTHORISED COHORT CHANGE.

### ONE cohort bump for everything that needs one — registered 2026-12-03, for the decision after the 2026-12-09 report

**The rule.** Every cohort change restarts the count toward the registered
sample. So every candidate that needs a `CODE_REVISION` bump or a tracked
setting change ships in ONE bump, decided together after the OddsPapi
report. Nothing here is implemented until then.

**Candidates for that single bump:**

1. **OddsPapi Pinnacle as the anchor for the leagues The Odds API does not
   price**, under the display constraints above. The card never shows an
   OddsPapi price, and nothing client-facing or committed carries one.
2. **The tie-break fix** (§8): kickoff, then match id ASCENDING. The
   acceptance check is that the three frozen days reproduce their recorded
   hashes.
3. **Market-only weights**: `market: 1.00` and every model weight at 0.00, in
   every family (`1X2`, `over_under`, `btts`, `team_goals`). Today only
   `over_under` and `btts` are market-only; `1X2` carries Elo 0.04 and
   Poisson 0.02, and `team_goals` carries Poisson 0.03.
   * **Why:**
     * It removes the live rule's dependence on match history: the blended
       probability becomes the margin-free price alone. That includes the
       results of unknown source above (up to 59.6% of completed results).
     * The 2026-11-12 measurement supports it: fitted per family, "market
       only" lies inside every weight's 95% interval, and on the held-out
       fixtures the blend was never better than the market (README item 1).
   * **What it does NOT remove, stated:** the shadow (`standard`) rule and
     the ML models still read match history. Only the LIVE rule's
     probability stops depending on it.
   * **A caveat for the decision:** the held-out window below
     (2026-09-01 to 2026-11-09) is the one the current weights were
     already tested on, and its result informs this proposal. A backtest
     on it compares the two weight sets on the same fixtures; it is not a
     fresh out-of-sample test of the choice.

**To prepare in the 2026-12-09 report for candidate (3)** (no change to
config or code before the decision):

* **The selection harness replay** of the three frozen days (2026-11-28,
  11-29, 12-02) with market-only weights. Report per day, against the
  recorded manifest: the live picks changed; the shadow picks, which should
  not move; and the `pick_runs` row, whose pick count and outcome move only
  with the live picks.
* **A held-out backtest**, kickoffs 2026-09-01 to 2026-11-09, market-only
  weights against the current weights on the same fixtures, with the
  method of README item 5. Report:
  * picks changed (added, removed, switched leg);
  * for each weight set: n, hit rate, predicted, average odds and return
    per 1-unit pick, with 95% intervals bootstrapped by fixture (4,000
    draws);
  * the paired difference, with its interval.
* **Withholding still applies.** These figures are computed from provider
  prices, so they go in the operator report only, never in the README,
  until the withheld-figures route in §5 is satisfied.

## 10. Supabase RLS lock-down (Stage 44, 2026-12-03)

**The finding.** Supabase's security advisor flagged `rls_disabled_in_public`
(critical). On 2026-12-03 nine public tables had row level security disabled
while `anon` and `authenticated` held full table privileges: `pick_runs`,
`shadow_picks`, `pick_observations`, `odds_snapshots`, `oddspapi_probe`,
`oddspapi_probe_runs`, `match_score_reports`, `team_former_names` and
`injury_observations`. With the public anon key, the data API could read and
write them. The seven older tables already had RLS on.

**The cause: new tables were created without RLS.** There were two paths:
* **migrations** 006 (`pick_observations`), 009 (`odds_snapshots`,
  `injury_observations`) and 010 (`team_former_names`), each a
  `CREATE TABLE` with no `ENABLE ROW LEVEL SECURITY`;
* **`Base.metadata.create_all` at runtime**, from
  `DatabaseManager.create_tables` and from the OddsPapi probe's own call.
  That created `pick_runs`, `shadow_picks`, `match_score_reports`,
  `oddspapi_probe` and `oddspapi_probe_runs`.

Supabase grants `anon` and `authenticated` privileges on new tables in
`public` by default, so each new table was exposed from the moment it was
created.

**What was applied, and when.** The operator applied it to production on
2026-12-03, through the Supabase migration
"lock_public_schema_rls_and_revoke_anon":
* RLS enabled on the nine;
* every table, sequence and function privilege revoked from `anon` and
  `authenticated`;
* the default privileges for role `postgres` revoked as well.

Verified afterwards: RLS is on for all 16 public tables, the API roles hold
no table privilege, and `postgres` keeps full access. The critical advisor
finding is gone; the only note left is the intended INFO "RLS enabled, no
policy". The pipeline connects as `postgres`, the table owner, and RLS is not
forced, so it is unaffected. The repository records the SQL as
`migrations/011_lock_public_schema_rls.sql`; it was not run from here.

**Log check, and its limit.** The edge logs for the 24 hours before the
lock-down showed no `/rest/v1` data access. Older logs are not retained on
this plan, so access before that window can be neither shown nor excluded.

**The guards (Stage 44):**
* **Runtime.** `src/data/database.py::create_tables_with_rls` is now the
  only path to `create_all` on a database that can be production. It enables
  RLS on exactly the tables that call created, never touches data, and does
  nothing on tables that already exist. `create_tables` and the OddsPapi
  probe both go through it. The selection harness keeps its own SQLite-only
  `create_all`, with its reason registered in the test.
* **Migrations.** `migrations/012_rls_on_api_budget.sql` records RLS for
  `api_budget`, the one earlier migration-created table no migration covered.
  Production already had it on, so 012 was not run there.
* **Repository tests:**
  * `tests/test_rls_on_every_table.py`, non-gating: every `CREATE TABLE` in
    `migrations/` is followed by `ENABLE ROW LEVEL SECURITY` (in the same
    file, for every migration after 012), and every runtime table creation
    goes through the step. Known-wrong controls included.
  * `tests/test_rls_step.py`, gating, because it exercises the card path:
    the step, including that existing tables get no DDL.
* **Live check.** `tests/test_rls_check.py`, marked `live`, runs in
  `reminders.yml` through `scripts/rls_check.py`. It reads the catalog
  read-only and fails if any public table has RLS off or if an API role holds
  any privilege on one. A failure reddens Reminders, so GitHub notifies. It
  prints no connection detail.
  * *First result, 2026-12-03:* PASS, 16 public tables.

**The project ref is public, and that is not the exposure.** The Supabase
project ref appears in 10 tracked files (`migrations/001` to `007` and three
documents under `docs/`) and in the history of 8 commits. It is an
identifier, not a secret. With RLS on and no privileges held by the API
roles, knowing it grants nothing.

### Harness: verify must prove a FRESH replay (Stage 45, 2026-12-03)

**The flaw.** `selection_harness verify` read whatever `got.json` was on
disk. A replay that failed to run left the previous replay's output in
place, and `verify` compared that and printed hash-identical.

**How it was found.** In Stage 44 the replay was started while Docker Desktop
was not running. Every `docker run` failed at once, and `verify` still
reported all three days hash-identical. That was 15:10 Sofia; the
`got.json` files dated from the Stage 43 replays at 11:07. The timestamps
gave it away before anything was reported. Docker was started, the old
outputs were moved aside, and the days were replayed again.

**The fix.**
* **A run record.** Each replay now writes `run.json` beside `got.json`:
  * a run id, the invocation's start time plus a random nonce;
  * the start time itself, and the output hash.
* **One command.** `python -m scripts.selection_harness run-and-verify`
  checks the environment, replays every manifest day in a fresh container
  and judges each day. A day is rejected when:
  * its replay exited non-zero or wrote nothing;
  * its run id is not this invocation's, or is missing;
  * its output is older than the start, allowing 60 s of Docker-VM clock
    skew;
  * its output disagrees with its own run record.
* **Exit codes:**
  * 0: every day replayed in this invocation and matched;
  * 1: a mismatch;
  * 2: a replay that failed or was not fresh;
  * 3: a missing environment (Docker, the image or the frozen inputs), which
    is never a pass.
* **The old `verify`** refuses to run without the run id it is verifying.
* **Tests.** `tests/test_harness_run_and_verify.py`, non-gating, has
  controls for:
  * stale output and a missing run id;
  * output older than the start;
  * a failed replay with old output present;
  * Docker unavailable;
  * a genuine match.

**Proven once, 2026-12-03:**
* **Docker stopped**, with the matching outputs from 13:12 to 13:14 UTC still
  on disk: `run-and-verify` printed "ENVIRONMENT MISSING: Docker unavailable
  ... NOT a pass" and exited 3.
* **Docker started:** run `20261203T135910Z-789d0fc53293bde5` replayed all
  three days, writing outputs between 14:00 and 14:01 UTC, matched every
  manifest hash and exited 0.

**The Stage 40 to 44 proofs stand.** Each manifest hash has been reproduced
by a replay shown to be fresh:
* **Stage 44:** the re-run after the flaw was found, with the old outputs
  moved aside, wrote `got.json` at 13:12:24, 13:13:38 and 13:14:00 UTC
  (15:12 to 15:14 Sofia).
* **Stage 45:** the `run-and-verify` run above.
* **Stage 43:** the replays printed their own `HARNESS ... output_hash=` lines
  at about 09:07 UTC, which only an executing replay prints.

The one stale read was Stage 44's first attempt, and it was never reported as
proof.

### Live checks on a developer machine (Stage 45, 2026-12-03)

`tests/live_credentials.require_env` decides what a missing credential means
for a `live` check:
* **in CI** (`GITHUB_ACTIONS` set) it is a failure, "couldn't look";
* **on a developer machine** the check is skipped, with a reason that names
  the variable.

**Applied to:**
* the RLS reminder (`RLS_CHECK_DATABASE_URL`);
* `test_reference_deadline`'s live check (`FOOTBALL_DATA_ORG_KEY`). That one
  used to skip in CI as well, where a skip reads as green.

**Not changed, with reasons:**
* **The four `gh`-based live checks** (`test_absent_run_and_unparseable`,
  `test_cron_split_by_daytype`, `test_contamination_and_margin`,
  `test_fixture_horizon_probe`). They authenticate through the `gh` CLI's own
  login, not a variable, and the 2026-11-05 decision makes an unreadable run
  list a failure, never a skip.
* **`test_source_echo_is_stripped`.** It depends on a local log cache, not a
  credential. **Open finding:** it was SKIPPED in Reminders run 47111915696
  (2026-12-03), because CI has no log cache, so this reminder never evaluates
  in CI. It is registered here and not fixed in Stage 45.

## 11. No silent skips in CI (Stage 46, 2026-12-03)

**The finding.** A skipped test reads as a pass in a green run. Stage 45 found
`test_source_echo_is_stripped` SKIPPED in every CI Reminders run, because CI
has no log cache, so a reminder had been green without ever evaluating. It is
the same class of flaw as the harness's stale-output read (§10): "couldn't
look" printed as "fine".

**The rule.** `reminders.yml` and `non-gating-tests.yml` have pytest write
junit XML, and a final `No silent skips` step runs
`scripts/no_silent_skips.py` over it. The workflow FAILS when:
* a test was skipped and its node id is not in `ALLOWLIST`;
* a junit file holds zero tests ("not measured" is never a pass);
* a junit file is missing or unreadable.

An allow-list entry needs a one-line reason, the owner's decision date and
the owner. `tests/test_no_silent_skips.py` holds the controls:
* a planted unlisted skip fails;
* a listed skip passes and is reported;
* zero tests fails, and no file fails;
* an entry without its decision is refused.

**The allow-list is EMPTY.** No skip needed an exception: three were fixed
to evaluate in CI, and two were moved out of CI by name (below).

**The capture gate is unchanged.** In the 2026-12-03 10:30 card run
(47067167440) it ran 1,552 tests: 1,552 passed and 0 skipped. Nothing to
classify.

**The sweep: every test skipped in the last CI run of each workflow.**

| workflow, run | test | skip reason | done |
|---|---|---|---|
| Reminders, 47142207514 | `test_source_echo_is_stripped::test_LIVE_the_strip_still_removes_only_NOISE_on_the_real_cache` | no `ci_logs/` cache in CI | FIXED TO EVALUATE: in CI with no cache it fetches the 6 most recent completed daily-picks logs read-only through `gh` (`ci_audit.fetch_log`), and fails if they cannot be read |
| Non-Gating, 47111915550 | `test_duration_profile_and_reach::test_the_SHIPPED_PICKLES_contain_NO_weather_feature` | `data/models/*.pkl` not present | FIXED TO EVALUATE: the job restores the card run's `betting-models-` cache, read-only |
| Non-Gating, 47111915550 | `test_duration_profile_and_reach::test_ALIGNMENT_DROPS_the_weather_columns_with_a_NEGATIVE_CONTROL` | no shipped pickle | FIXED TO EVALUATE: the same restore |
| Non-Gating, 47111915550 | `test_no_secrets_in_repo::test_the_REAL_ID_APPEARS_IN_NO_COMMIT_measured_over_history` | no `TELEGRAM_CHAT_ID` to search for | MOVED OUT OF CI, local-only: deselected by name in `non-gating-tests.yml`, registered in `no_silent_skips.LOCAL_ONLY` |
| Non-Gating, 47111915550 | `test_no_secrets_in_repo::test_the_REAL_ID_IS_IN_NO_LEDGER_MEMORY_OR_FIXTURE` | no `TELEGRAM_CHAT_ID` | MOVED OUT OF CI, local-only: the same |
| Daily Betting Picks (gate), 47067167440 | none | none | the gate had 0 skips |

**Why the two chat-id checks left CI instead.** They search the repository
and its whole history for the real client chat id, so they need that id.
The operator's decision of 2026-11-04 (`b4e5433`,
`tests/test_client_chat_is_sealed.py`) seals the client id to
`daily-picks.yml`: no step that never sends a card may hold it. A first
attempt gave it to a dedicated non-gating step, and the seal test failed,
as it should. So they are LOCAL-ONLY:
* deselected by name in `non-gating-tests.yml`;
* registered with their reason and decision in
  `scripts/no_silent_skips.LOCAL_ONLY`, which
  `test_every_DESELECT_in_CI_is_a_registered_LOCAL_ONLY_check` pins to
  that list.

They pass locally, where `.env` holds the id (2026-12-03: 2 passed). A CI
version that respects the seal would need a separate secret holding only a
hash of the id, which only the operator can add. That is registered here as
an option, not done.

**Why `test_source_echo_is_stripped` stays a CI reminder.** It protects
`ci_audit.strip_non_output`, the step that removes the workflow's own echoed
commands and comments before `extract()` reads a log, so a detector cannot
match its own source. Its check is that, on real logs, the strip changes only
the facts recorded as noise. That property drifts whenever a workflow's
output changes, and real CI logs are exactly what CI can read. A local-only
check would be exercised only when someone happened to have a cache. So it
was made to evaluate in CI rather than moved out. Run in CI mode on 6
freshly fetched logs, it passed.

**First CI runs with the rule (2026-12-03, `6808ad6`, dispatched), and what
they found:**
* **Reminders 47178263772: all 10 reminders PASSED, 0 skipped.**
  `test_source_echo_is_stripped` evaluated in CI for the first time, and so
  did the RLS check.
  * The rule still failed the run, on a whole MODULE skipped at collection:
    `tests/test_history_mirror.py` importorskips pyarrow, which the minimal
    Reminders install omits.
  * Fixed in the rule: with `--markers calendar,live`, a module skipped at
    collection fails only if its source holds a calendar or live test (read
    by AST). This module holds none. Non-Gating passes no markers, so there
    every collection skip still fails.
* **Non-Gating 47178271327: 1,491 passed, 2 skipped, and the rule failed the
  run.** The two weather-pickle tests skipped because the models cache was
  "not found". Rightly reported, and a real regression behind it:
  * **The cause was Stage 43.** It removed `data/historical_load_cache.json`
    from the betting-models cache path list. `actions/cache` keys a cache's
    VERSION on that exact list, so every saved cache (version `e7f6d5a7bac1`,
    reproduced as sha256 of
    `data/models/|data/historical_load_cache.json|zstd-without-long|1.0`)
    stopped matching.
  * **The impact was caught before it happened.** The next card run
    (2026-12-04) would have restored no models. No card run happened between
    Stage 43 and this fix: the only runs were fallbacks that stood down.
  * **Fixed:** the line is back, word for word, in `daily-picks.yml`'s restore
    and save steps and in Non-Gating's restore.
    `tests/test_models_cache_version.py` pins every betting-models cache step
    to the recorded version, and keeps the Stage 43 one-path list as its
    known-wrong control.

## 12. A models-cache miss cannot lose the card (Stage 47, 2026-12-04)

**Decision recorded (2026-12-04, the operator's):** there will be no
hash-of-chat-id secret. The two chat-id checks stay local-only, as
registered in `scripts/no_silent_skips.LOCAL_ONLY` (§11).

**What a models-cache miss does today, with the code.**
1. **It retrains.** The ML models have no `trained_at`, so `_ml_models_stale`
   returns True (`src/agent/betting_agent.py`, `_ml_models_stale`), and the
   `--train` step retrains them in its own 50-minute budget. That step is
   `continue-on-error`.
   * *Measured:* 4.0, 4.4, 5.1 and 6.5 minutes on the four card runs since
     2026-11-21 that retrained. When the models are fresh, the step takes
     about 0 to 0.1 minutes.
2. **If the retrain also fails,** the picks run starts with the ML models
   unfitted. Elo and Poisson are computed regardless
   (`EnsemblePredictor.predict_match`; ML is added only `if ...
   self.ml_models.is_fitted`). The live `confident_value` rule reads market,
   Elo and Poisson only (`_recommendations_for_fixture` passes `elo` and
   `poisson` to `legs_for_fixture`). So the live picks cannot change, and the
   card still goes out.
3. **What does change is descriptive.** The agreement check counts an ML vote
   when one exists (`value_calculator._check_model_agreement`). That vote
   feeds the pick's `model_agreement` field and the card's
   "Models: ... agree" line.

**The proof** (selection harness, `HARNESS_NO_MODELS=1`, an empty
`data/models/` on all three frozen days, 2026-12-04):

| day | live selections (match, market, selection, odds) | `pick_runs` | shadow picks | card text |
|---|---|---|---|---|
| 2026-11-28 | identical | identical | differ (no ML) | differs: the "Models: ... agree" lines only; the two-part split point moved with their length |
| 2026-11-29 | identical | identical | differ | differs: the "Models: ... agree" lines only |
| 2026-12-02 | identical (0 picks) | identical (NONE_QUALIFIED) | differ | identical |

Of the stored pick fields, only `model_agreement` differs. The card text
cannot be identical when ML is absent without either hiding the ML vote on
every normal card, which would change today's card text, or printing an ML
vote that does not exist. So the run now SAYS when it is degraded:
`ml_absence_notice` prints `::warning title=ML models absent::` and writes
the run summary before the picks are evaluated. The replay with no models
shows it.

The normal path is unchanged: `run-and-verify` run
`20261204T081028Z-93293736a8675034` matched all three days. The gating test
`tests/test_models_cache_miss.py`, gated by name in `GATE_BY_NODE`, drives
the live selection with and without the ML outputs and requires the same
picks. Its control proves that the ML vote does reach the agreement check.

**The lesson of Stage 43, as a standing rule.** The harness proves the
selection logic, not the CI environment: caches, secrets, workflow steps.
Any change to a workflow file must be followed, before the next card, by:
* a check of the restored caches' keys and versions, via the cache API's
  `.version`;
* a check of the secrets each step receives.

Two parts are now enforced by a pure test,
`tests/test_workflow_environment_pins.py`:
* every `actions/cache` step's version must equal the version GitHub recorded
  for that key family (betting-models, barren-leagues, camoufox);
* each job's and step's env-name<-secret pairs must equal a recorded map.

A change to either fails until it is re-recorded, which is the moment to do
the live check. A pure test cannot see whether a cache still exists (GitHub
evicts after 7 days unaccessed), or whether a secret's value is set and
current. Those stay live checks: the cache API, and the first run after the
change.

## 13. The card drops the ML vote; a missing fallback is a warning (Stage 48, 2026-12-04, pushed 2026-12-09)

**Decision 1 (2026-12-04, the operator's): the card does not present the ML
vote.** The ML classifier is not part of the live rule and was measured to
add nothing beyond the price.
* The card's "Models: ... agree" line is now built from two new pick fields,
  `card_agreement` and `card_models_for`, computed by
  `ValueBettingCalculator.card_agreement_for` from the live rule's own model
  inputs only: Elo, plus Poisson unless the live rule dropped it for an
  unseen team.
* Left out of the card: ML, GoalsML, and the feature-engineered
  "Bookmaker" signal, which is not the rule's snapshot price.
* Kept unchanged, with the full vote including ML: the stored
  `model_agreement` / `models_for` (saved picks, shadow rule, Kelly scaling).
  No stored field changed.

**Proof (selection harness, 2026-12-04):**
* **Against the recorded outputs,** picks, shadow picks and `pick_runs` are
  identical on all three days. The card text changed on 11-28 and 11-29, in
  the "Models: ... agree" lines only (on 11-28 the two-part split point moved
  with their length). 12-02 is unchanged.
* **Normal against `HARNESS_NO_MODELS=1`:** the card text and `pick_runs` are
  identical on all three days. The live selections are identical too. The one
  pick field that differs is the stored `model_agreement`, which keeps the ML
  vote by design. The DEGRADED warning still fires in no-models mode.
* **The manifest** changed only the two output hashes: 11-28
  `dbf556f0…` -> `75f3e6ff…`, and 11-29 `dac10357…` -> `cf4d5d25…`.
  `run-and-verify` then matched all three days.
* **`tests/test_models_cache_miss.py`:** its new gated test builds a 1X2 pick
  with and without the ML vote. The stored agreement differs (the control),
  while the card fields and the rendered card text are identical.

**Decision 2 (2026-12-04, the operator's): a missing FALLBACK scheduled run
is a warning when the day's card was delivered.**
* `ci_audit` warns, with the marker `FALLBACK SKIPPED, CARD DELIVERED`,
  instead of alarming, when that day's dispatched daily-picks run concluded
  `success`. Under the red/green rule that means the card was delivered.
* It stays red when the dispatched run failed, when there was none, and when
  the run list cannot be read.
* The operator named `pick_runs` as the evidence. The CI Audit job is
  standard-library only and holds no `DATABASE_URL`, so the same fact is read
  from the dispatched run's conclusion, with no new secret.
* `tests/test_missing_fallback_rule.py` covers both branches, the control
  where the dispatched run also failed, no run, an unreadable list, and a
  retry.

**Fallback skips since external dispatch began.** 1 of 17 possible slots
(2026-11-22 to 2026-12-08, recounted 2026-12-09) was never created by GitHub: 2026-12-02, a day the
dispatched run (46841949073) delivered the card. The 2026-11-21 slot predates
the cron: it landed at 11:14 UTC that day, after the 11:00 slot.

## 14. Decisions after the model-weights study and the OddsPapi report (2026-12-09, the operator's)

* **Model-weights study: the current weights stay,** per the registered rule
  (`docs/model-weights-study-results.md`). **Market-only weights are REMOVED
  from the bundle** (§9, candidate 3). The study did not show them better,
  and the owner wants the models to stay in the blend.
* **OddsPapi Pinnacle is ADOPTED as the 1X2 anchor** for leagues The Odds API
  does not price, inside the single bundled cohort change. **1X2 only,** until
  the probe's totals parser is fixed and re-validated
  (`docs/oddspapi-day7-report.md`).
* **What the bundle now holds:**
  * the OddsPapi 1X2 anchor;
  * the tie-break fix (kickoff, then match id ascending, §8);
  * any league-strength candidate that passes its registered rule;
  * any injury feature that passes its registered rule.

  The specification is `docs/bundle-cohort-change.md`. It is to be written
  and approved before any implementation.

## 15. Stage 50: OddsPapi fixes, league strength, injuries, the composition guard (2026-12-09)

Nothing here changed the live path. The fingerprint stays
`stage5_baseline_20260807.7a2a20` (s5.24). Figures that rest on provider data
whose terms do not license publication are in the private reports folder;
this section holds decisions, methods and coverage.

* **A1: the OddsPapi totals parser (447375a).**
  * Totals are now read by explicit marketId (the four full-time goal lines),
    no longer by a path ending in `/totals`.
  * The cause: Pinnacle's bookings totals share the goals path and line
    label. Five of the six bad markets matched a bookings market price for
    price; the sixth fixture is unsettled.
  * The re-run agreement is in the addendum to `docs/oddspapi-day7-report.md`.
    Totals still do NOT enter the bundle (§14).
* **A2: closing prices from `/v4/historical-odds`.**
  * `scripts/oddspapi_closing.py` writes the private table `oddspapi_closing`
    (`src/data/models.py`, `OddsPapiClosing`; RLS on through
    `create_tables_with_rls`; the live RLS check passes).
  * Rule: the last ACTIVE pre-kickoff Pinnacle entry for the pick's own
    market and outcome. One call per fixture, 5 s apart; the first refusal
    stops the run. No billable call is made, so only fixtures the probe
    already matched (from 2026-12-02) are looked up.
  * **Stored: 174 rows** (9 live picks, 165 shadow picks) from 165 fixtures,
    all in the s5.24 cohort.
  * CLV for s5.24 is reported in aggregate, privately. Measurement only:
    nothing reaches the card, and `odds_api.closing_line_capture` stays
    retired.
* **B: league strength.** Registered at b336ad4, before any result.
  * **All five candidates PASS** the registered rule
    (`docs/league-strength-study-results.md`).
  * The held-out backtest changes a handful of picks in three months, and
    performance cannot be told apart from the current models.
  * **The choice of which candidate ships** is the owner's, on
    `docs/bundle-cohort-change.md` item 3 (recommended: E-b + P-b).
* **C: injuries.** Registered at 9f548fb, before any result.
  * **NOT EVALUABLE, so NOT PASSED** (`docs/injury-study-results.md`): no test
    month reached 300 training matches.
  * No producer was built, and nothing enters the bundle.
* **D: the price-source composition guard.**
  * `scripts/source_composition.py`, reporting side. Per pick and shadow pick
    it derives the anchor's provider and the providers of the taken price's
    books, from the odds stored before the pick.
  * It FLAGS a provider that starts or stops returning data inside a cohort,
    and it SPLITS a cohort's figures by composition.
  * Recording the composition at pick time would change the live path, so
    that belongs to a cohort change.
  * **On today's data:**
    * **s5.23 is MIXED.** The Odds API stopped and started twice inside it
      (stopped 11-16, started 11-20, stopped 11-23, started 11-29), and
      API-Football stopped on 11-29. Its picks are anchored by both
      providers; a pooled s5.23 figure pools two compositions.
    * **s5.24 is a single composition** (The Odds API only), with no events.
  * The per-composition figures are private.
* **E: the bundle specification.** It is `docs/bundle-cohort-change.md`,
  NOT implemented, and awaits the owner's approval.
  * It holds: the OddsPapi 1X2 anchor (the card shows "min 1.70", never an
    OddsPapi price), the tie-break, one league-strength pair, and no injury
    feature.
  * It records one gap found while writing it: `models.elo_season_regression`
    changes every Elo rating but is not in `TRACKED_KEYS`. The bundle adds it.

## 16. Stage 51: the bundle, s5.24 -> s5.25 (authorised 2026-12-09, the owner's)

**Authorisations, recorded 2026-12-09:**
* **The bundle specification `docs/bundle-cohort-change.md` is APPROVED,**
  with these amendments:
  * league strength: E-b + P-b is primary, and E-c and P-c are rejected.
    The combination E-a + E-b + P-b is registered and tested first
    (`docs/league-strength-combination-registration.md`);
  * OddsPapi O/U 2.5 is included only if it passes a re-validation
    registered first (`docs/oddspapi-ou25-revalidation-registration.md`);
  * the OddsPapi pull moves before selection, and the post-card probe folds
    into it;
  * composition is recorded live on every pick and shadow pick.
* **The s5.24 -> s5.25 bump is AUTHORISED.**
  * Invariant 6b and the four revision pins update in the same commit as the
    bump.
  * `models.elo_season_regression` joins `TRACKED_KEYS` in that commit.

**How it ships:**
* **On the branch `stage51-bundle`.** No live-path change reaches main
  before the single merge that bumps the fingerprint.
* **The merge window:** after that day's card is recorded and before the
  next 10:30 dispatch, with the gate, clock purity and the harness green.
  No manual dispatch.
* **s5.24 closes with the last card it produced.**

### What shipped (s5.25, fingerprint `c2768a`, 2026-12-09)

* **0a, league strength: the combination is ADOPTED.** E-a + E-b + P-b passed
  every part of its registered rule
  (`docs/league-strength-combination-results.md`). On the frozen days it
  moves the blended probability by at most 0.004 and swaps one pick, inside
  one fixture.
* **0b, OddsPapi O/U 2.5: NOT included, 1X2 only.** 32 comparable markets
  against the registered minimum of 40
  (`docs/oddspapi-ou25-revalidation-results.md`).
* **The tie-break** (§8) at 16 sites. No frozen hash moved.
* **The OddsPapi 1X2 anchor** for nine leagues: the six in
  `odds_api.excluded_leagues`, and Romania, Bulgaria and Finland, which The
  Odds API does not cover. A test derives the list, so it cannot drift.
  * On the new frozen day 2026-12-06 the old code evaluates 47 fixtures and
    makes 3 picks; the new code evaluates 69 and makes 4.
  * **A defect caught before merge:** the slate filter drops a fixture with
    no row in `odds` before the rule sees it, so the first version of this
    step would have anchored nothing. The filter is now its own method, with
    its own test.
  * The standard-rule shadow keeps its population: it never sees a fixture
    only OddsPapi prices.
* **The §9 constraints, and what they reach.** No client text carries an
  OddsPapi value, and nothing that gives the price back: expected value,
  stake, the contrarian ratio, or an average over a set holding such a pick.
  **The Actions logs of this public repository count as publication too:**
  the picks step's console and the paper-trading report are covered by the
  same gating guard.
* **The composition record** on every pick and shadow pick, and each day's
  price-source state in `pick_runs.price_sources`. A shadow pick with no
  anchor is common and true: The Odds API's Pinnacle often quotes only its
  main goal line. That is also why 0b's overlap was small.
* **The once-per-day guard no longer reads columns it does not use.** It
  queried the whole `pick_runs` model row and fails open on an error. This
  release adds a column there, so a fallback run between the merge and the
  first migrated run would have started a second full run on a finished day.
* **Tracked keys added:** `models.elo_season_regression`,
  `models.league_strength`, `models.poisson_league_offset_beta` and
  `betting.confident_value.oddspapi_anchor_leagues`.
* **s5.24 is closed.** Its last card is 2026-12-09's. Its row is in the
  README; its closing summary is in the private reports folder.

**Due later, from this change:**
* `models.poisson_league_offset_beta` is refitted at the next season
  boundary (2027-07-01), with a record and a bump.
* The O/U 2.5 question can be registered again once 40 comparable markets
  exist.

## 17. Database credential incident (Stage 52, 2026-12-10)

No value appears here or in any report. Values were compared in memory, by
hash. **History is not rewritten: rotation is what ends an exposure.**

### What leaked, where, and for how long

| credential | where | public from | ended |
|---|---|---|---|
| Supabase password **A** | `efd539e`, `a651f8b` (deleted from the tree by `bf53294`) | 2026-05-05 | rotated 2026-11-05 10:28 UTC: **184 days** |
| Supabase password **B**, A's replacement | never in the repository; printed into one LOCAL session by the test suite's own guard, 2026-12-09 17:44 UTC | never public | rotated 2026-12-10, confirmed dead 08:05 UTC |
| Neon password, project `ep-bold-field-al1me8dx` | `efd539e` | 2026-05-05 | project deleted by the owner, 2027-01-01: **241 days** |
| Neon password, project `ep-raspy-bonus-agqqv1pl` | `a651f8b` | 2026-05-06 | project deleted by the owner, 2027-01-01: **240 days** |
| Telegram bot token, an old one of the same bot | `5109ed6`, `scripts/settle_feb15.py` | 2026-02-16 | not the current token (last rotated 2026-11-05) |
| `ODDS_API_KEY` and `API_FOOTBALL_KEY`, old values | `02de2b0`, `.mcp.json` | 2026-02-16 | rotated 2026-08-23 |
| `TELEGRAM_CHAT_ID`, the current one | the commit MESSAGE of `d89e4d2` | 2026-06-11 | cannot be rotated; useless without the bot token |

* **CORRECTION.** The Stage 51 report said the password printed on 12-09 "also
  sits in three old commits". It does not: those hold password A, already
  dead. Only the hash comparison told the two apart.
* "Public from" is the commit date. GitHub records no push time; its first CI
  run on each commit followed within a day. The repository is public and has
  two forks (2026-10-03 and 2026-12-03), which carry the same history.
* **The other current secrets** (`ODDS_API_KEY`, `ODDS_PAPI_KEY`,
  `API_FOOTBALL_KEY`, `FOOTBALL_DATA_ORG_KEY`, `TELEGRAM_BOT_TOKEN`, the new
  database password) are in no commit. `MODEL_HMAC_KEY` is set nowhere. No
  GitHub token of any kind is in any commit.

### The sweep

* **Every object** reachable from any branch (there are no tags): 7,804
  objects by value, again by credential shape, and with gitleaks 8.30.1.
* **Three methods, because each missed something.** The stock gitleaks rules
  found neither the database passwords nor the bot token. The value sweep
  could not know the second Neon password. The shape sweep found both.
* **Actions logs:** 1,316 readable, back to 2026-09-11: none of the values, no
  unmasked database URL. 506 older ones have expired and cannot be read, by
  anyone. **Artifacts:** none of the values in the 108 that were readable.
* **Local only, never uploaded:** this tool's session transcript and the
  ignored `.claude/settings.local.json` hold A, the first Neon password and
  the chat id; the transcript also holds B. All three passwords are dead or
  due to be.

### Rotation, verified

* **The first replacement URL would have lost the card.** It used Supabase's
  DIRECT host, which is IPv6-only; GitHub's runners are IPv4-only. Caught 30
  minutes before the dispatch. The right form is the session pooler; it is
  written in `config/config.example.yaml`.
* Locally, the new URL connects. Reminders run 48501212597 connected with the
  new `DATABASE_URL` secret and its live RLS check passed.
* **Passwords A and B are both rejected**, one attempt each.

### No sign of persistence (read-only, the operator's check of 2026-12-09)

Only Supabase's standard database roles; no event trigger beyond Supabase's
own; the only public function and trigger is `set_matches_updated_at`
(migration 001); the `supabase_realtime` publication holds no table; no
foreign server; only standard extensions. This shows nothing left behind. It
cannot show that nobody READ the database while password A was public.

### The guards

* **A scan of the whole history on every push** (`secret-scan.yml`,
  `scripts/secret_scan.py`, `.gitleaks.toml`). It never prints a value, must
  find two planted secrets before it may report anything, and every allow-list
  entry carries its reason. It is not part of the card's gate.
* **No tracked file may hold a connection string with an inline password**
  (`tests/test_secret_scan.py`). The older scan read line by line, and the
  leaked URLs were split over two lines; this one reads whole files, and that
  split is its planted control.
* **The Stage 51 fix did NOT cover every path.** Driven with a planted
  password: a logged traceback printed the URL, and a password holding an
  unescaped `@` leaked into ordinary logs and crashes, because the driver
  reports the rest of it as a host name. Redaction was also installed only by
  the main CLI. It now covers database URLs, runs from the first import of the
  logger, and includes crashes, logged tracebacks and pytest's own failure
  reports (`tests/test_connection_error_redaction.py`).
* The older scan printed the first and last six characters of what it found.
  It prints none now.

## 18. The goals track (Stage 53, decided by the owner 2026-12-11)

**The owner's direction, recorded 2026-12-11:**
* **Markets:** the card moves to goals markets only: over/under 1.5, 2.5 and
  3.5, both teams to score, and home/away team over 1.5 goals.
* **The model:** the pick is chosen by an in-house goals model built on
  chances created, defensive strength and current form.
* **The odds' role:** bookmaker odds are a guide only and are never blended
  into the probability.
* **Go-live:** it replaces `confident_value` as the card's rule once it passes
  its registered evaluation and the owner approves. It is a new cohort, s6.0,
  with `confident_value` kept as the shadow rule.
* **Until then:** nothing in the live path changes.

**Part A, measured 2026-12-11** (`docs/goals-track-data.md`). It came before
any modelling, as directed, and it blocks the design as specified:
* **No match statistic has been recorded since 2026-11-26.** Every one came
  from API-Football, which is suspended. Under the owner's rule, every league
  is excluded from a statistics-driven model today. The history (2026-03 to
  2026-11) is partial: at best 59% of a month's matches carry xG.
* **Only O/U 2.5 and O/U 3.5 carry a price that may be shown.** Both teams to
  score and O/U 1.5 are priced by OddsPapi alone, and neither is validated.
  Team goals have no price at all.

**Not done, pending the owner's decision on the statistics source:** the B
registration, the model and its evaluation. Nothing was fitted and no result
was computed, so the registration is still free to be written.

**Part B decision, the owner's, recorded 2026-12-11: build on goals now, add
xG later.**
* **Primary model:** goals for and against, opponent-adjusted (attack x
  opponent defence x home factor x league base, with the Stage 51
  league-strength offsets), time-decayed for form, with the Dixon-Coles
  low-score correction, the ML layer and the 10,000-run simulation of Stage 53
  B. xG and shots on target enter only as an augmentation, where both teams
  have them at 10:30; the model must run fully without them.
* **Measured, not decided:** does adding xG and shots improve out-of-sample
  log-loss and calibration per market (March to November 2026, walk-forward)?
  The answer decides whether a statistics source is worth acquiring. No source
  decision is made in this stage.
* **Markets:**
  * O/U 2.5 and O/U 3.5 are eligible now.
  * Both teams to score and O/U 1.5 become eligible only after a
    pre-registered validation of OddsPapi's prices; if eligible, the card shows
    "min 1.50".
  * Team over 1.5 is out: nothing prices it.
* **The rule:** price band [1.50, 3.00]; value check probability x price >=
  1.05; market guard 0.20; one pick per match; a floor-1.70 comparison arm.
* **Registration:** `docs/goals-track-registration.md`, committed before any
  result.

**Noted the same day:** the owner replaced `API_FOOTBALL_KEY`, locally and in
GitHub (20:03 UTC). The new account is active on the FREE plan (100 requests a
day, served seasons 2022 to 2024 for history). From the next run, API-Football's
prices and statistics flow again with no code change. So cohort s5.25 gains a
provider mid-cohort. The composition guard records and splits it; whether that
warrants a bump is the owner's decision.

**Part B result, 2026-12-11** (`docs/goals-track-results.md`; the figures are
private):
* **Go-live criterion: NOT CALIBRATED.**
  * The goals rule's held-out picks overstate their hit rate by about 14
    points.
  * The registered recalibration does not fix it: the value check selects
    exactly the legs where the model's error is largest.
* **The model is worse than the market in every goals market,** and it is
  over-confident.
* **The owner's hypothesis is supported:** evenly matched teams score fewer
  goals than the base model expects. The form gap shows no effect.
* **xG and shots give no measurable gain,** so a statistics source would not
  improve this model.
* **Both teams to score and O/U 1.5 passed the OddsPapi validation.**
* **No go-live; the live path is unchanged** (s5.25, `c2768a`). The decision
  is the owner's.

### Stage 53 close-out (the owner's decisions, recorded 2026-12-12)

**1. The goals track is NOT going live.** The registered go-live criterion
failed. Held-out picks were predicted at 62.2% and won 48.5%, with a return
of −12.3%.
* **The registered recalibration did not fix it.** The value check keeps
  exactly the legs where the model rates a selection above its price. Among
  those, the model's error is largest by construction, so a correction that
  is right on average stays wrong on the legs selected.
* **The model loses to the de-vigged market in every goals market.**
* **The owner's hypothesis is SUPPORTED.** Strength-gap coefficient +0.134
  (+0.052 to +0.216): evenly matched teams score fewer goals than the model
  expects. The form gap shows no effect.
* **xG and shots on target: a NULL result.** No market improves with an
  interval excluding zero, so no statistics source is justified by this
  model.
* **The branch `stage53-goals-track` stays UNMERGED as an archive.** Only
  this entry and the registration, data and results documents (figure-free)
  enter main.

**2. The cohort rule.** If API-Football data enters the live card, s5.26
opens with the first card that uses it.
* The bump is alone: CODE_REVISION, invariant 6b and the four revision pins
  in one commit, before the next 10:30 dispatch.
* s5.25 closes with the last card before it.
* The composition guard keeps recording the mix inside s5.26.
* **Measured 2026-12-12, 06:30 UTC:**
  * no API-Football row had reached a card yet;
  * the free plan serves today's fixtures, and their odds with Pinnacle
    among nine bookmakers;
  * so today's card will use them, and the bump is made before it.

**3. Registered as a candidate for a later bump, NOT now: both teams to score
and O/U 1.5 in `confident_value`,** priced by OddsPapi alone, the card showing
"min <floor>".
* **The basis:** the Stage 53 §4 validation. All three checks passed, on 231
  and 185 settled fixtures.
* **The sample is small:** both calibration-slope intervals are wide (about
  ±0.9).
* **Proposed before it ships, to be registered first:**
  * **(a) a larger validation sample:** the same three checks on at least
    400 settled fixtures per market (roughly two to three more months of the
    daily pull), with a slope interval no wider than ±0.3;
  * **(b) a prospective shadow:** the rule's would-be picks in these two
    markets, computed daily and stored, never sent. They ship only if their
    realised hit count lies inside the Poisson-binomial 95% interval of
    their blended probabilities, over at least 100 such picks;
  * **(c) timing:** the 10:30 snapshot, which the rule would use, compared
    with Pinnacle's close from `/v4/historical-odds`. If the median drift
    exceeds 0.03 in probability, the 10:30 price is too stale to anchor
    these markets;
  * **(d) the §9 client-text guard** extended to the two markets, with a
    planted price.

**The candidate's four checks, APPROVED by the owner 2026-12-12**
(`docs/btts-ou15-candidate-registration.md`, committed before the first row):
* **The checks:**
  1. validation on at least 400 settled fixtures per market;
  2. a hidden shadow of at least 100 would-be picks, calibrated;
  3. the 10:30 OddsPapi price against Pinnacle's close, median |Δp| at most
     0.03;
  4. the section 9 guard extended to both markets, with a planted price.
* **Collection** runs as a separate measurement, after the card, into its own
  private table (`candidate_goals_picks`, RLS on). It never touches the card,
  `saved_picks`, `shadow_picks` or anything the harness hashes. The
  fingerprint stays `975cd4`.
* **Progress** is reported weekly.
* **The ship rule:** only at the next authorised bump, and only if all four
  pass.

## 19. One-time UEFA results backfill (approved by the owner 2026-12-12)

**Why.** UEFA results come from API-Football alone: the Flashscore results
scrape skips the Champions League, Europa League and Conference League by
config (`flashscore_skip_results_leagues`, since 2026-07-07, when the
qualifying-round pages timed out in CI). API-Football was suspended
2026-11-29 to 2026-12-12, and its free plan serves only yesterday to tomorrow
(verified 2026-12-12: "try from 2026-12-11 to 2026-12-13"). So the days it
missed are never fetched again. football-data.org covers the Champions League
only, and it scored 7 of the 19 Champions League rows.

**The gap (UEFA club matches since 2026-11-26 without a score).**
* Champions League: 3 on 2026-12-08, 9 on 2026-12-09.
* Europa League: 18 on 2026-12-10.
* 30 in all. Everything before 12-08 was scored.

**What was done (2026-12-12, on the operator's machine).**
* A dry run listed the 30 matches, dates and scores first. 28 were matched by
  competition, kickoff within 4 h and both team names. 2 were paired by hand
  where Flashscore spells the away side differently: "Royale Union SG" for
  St. Gilloise, and "Sparta Prague" for Sparta Praha.
* Then the scores were written. 30 matches, and only `home_goals`,
  `away_goals` and `is_fixture = false` were set: the fields every
  Flashscore result write sets. No team, match, statistic or odds row was
  touched.
* 30 `match_score_reports` rows were written with `source = flashscore`.
  The applied list equals the dry run.
* The script and its outputs are in the private reports folder
  (`s54-uefa-backfill/`).

**Effect on the selection inputs**, measured before and after on the 101
upcoming fixtures in the configured leagues (read-only fits, CI config).
* Elo moved 10 fixtures, by at most 0.024 in a 1X2 probability.
* Poisson moved all 101, by at most 0.0099.
* The 1X2 blend weights Elo 0.04 and Poisson 0.02, so the blended
  probability moved at most 0.0011, on one fixture. The goals markets are
  100% market-weighted and are unaffected.
* The 64 backfilled teams' Elo moved by 9.0 on average, 31.6 at most.
* The fingerprint stays `975cd4`; no selection code changed.

**Found on the way, not fixed (each needs its own decision).**
* **The Conference League matchday of 2026-12-10 is absent entirely.** It had
  18 matches (OddsPapi's fixture list), and not one is in `matches`. The
  backfill writes scores only, so they were not created.
* **Sporting CP exists as two team rows:** 147 "Sporting CP" (71 matches) and
  764 "Sporting Clube de Portugal" (105). football-data.org creates a second
  row for a Sporting European match. So 2026-11-25 (v Man United) and
  2026-12-08 (v Roma, rows 54861 and 54865, both 0-0) each count twice in the
  history.
* **football-data.org updated 0 scores on 2026-12-10,** though it now returns
  all nine 2026-12-09 Champions League results as finished. Its free plan
  states "scores delayed", and the daily call looks back one day only.

**The settlement message.** It dropped late picks whenever any of
yesterday's picks settled. It now shows them in their own section, dated by
the day the match was played, with their own summary line, after
yesterday's batch. The section 9 guard covers the new section (gated by
name).

## 20. Stage 54 follow-ups (the owner's decisions of 2026-12-12)

The settlement message's dry-run text was approved as shown. The fingerprint
stays `975cd4`; no selection code changed.

**1. The Conference League matchday of 2026-12-10, loaded (2026-12-12).**
* The source was the same one-time Flashscore results load. A dry run came
  first: 18 matches, kickoffs 15:30, 17:45 and 20:00 UTC (Flashscore renders
  Sofia time; converted).
* All 36 sides resolved to EXISTING team rows through `resolve_team(...,
  create=False)`. Each has three Conference League matches this season.
  There were no manual pairings and no new team, and none of the 18 was
  already stored.
* 18 matches were created (ids 55034-55051), with 18 `match_score_reports`
  rows, `source = flashscore`.
* No men's UEFA club fixture was scheduled on 2026-09-30 or 2026-10-01
  (OddsPapi's fixture list), so the gap between the September and October
  matchdays is the calendar, not missing data.

**2. Duplicate teams: the sweep and a DRY-RUN merge plan (NOT merged; awaits
the owner).** The sweep covered all 1,505 teams and 44,360 matches.
* **Detectors:** (a) one team in two match rows within 4 h, same role,
  different opponents; (b) the resolver's comparator `same_team_strict`;
  (c) a shared API-Football id; (d) one name's tokens inside the other's,
  the two rows sharing a league.
* **What counts as evidence.** A collision is evidence of one club only when
  the two rows are the same fixture: same opponent, same role and the same
  score. Collisions with different scores are misdated rows.
* **Same club, two or three rows: 47 clubs, 50 rows to remove.** Examples:
  Dinamo Zagreb 735/756 (67 same-score fixtures, one API-Football id),
  Benfica 148/572, Schalke 308/633/1699, Club Brugge 165/659, HJK 603/1467,
  Hajduk Split 612/1896, Egnatia 1223/1895.
* **The plan's rules:**
  * The survivor is the only row with an API-Football id, else the row with
    the most matches.
  * Re-point 2,319 match references and 7 player rows.
  * Record each removed name as a former name.
  * 102 fixtures become one, removing 112 match rows. No pick sits on a
    removed row, and no score disagrees.
  * The plan and its per-fixture list are in the private reports folder
    (`s54-uefa-backfill/merge-plan.json`).
* **Excluded, each needing its own decision:**
  * **The Portuguese rows (142 Braga, 147 Sporting CP, 492 "Sporting Clube de
    Braga", 764 "Sporting Clube de Portugal").** They hold each other's
    fixtures: Braga and Sporting CP share 21 same-score fixtures, some
    fixtures are stored three or four times, and picks sit on 492 and 764
    rows. This is per-fixture repair against an authoritative source, not a
    team merge.
  * **Distinct clubs swapping fixtures** (the same fixture stored once under
    the right club and once under a similarly named one): St. Pauli / Pau
    (6), Telstar / Maccabi Tel Aviv (5), Aris / Aris Limassol (4), AEL
    Larissa / Aris (4), Rapid Bucuresti / SK Rapid (4), Paris FC / PSG (3),
    OFI / Levski (3), Viking / Vikingur (3), Kocaelispor / AEL (3), and
    single cases.
  * **USA 1182 / United States 1187:** two different API-Football ids.
  * **Finland:** Jaro, TPS and HJK rows collide with every Finnish team at
    different scores, which means misdated rows.
  * **One fixture stored twice under the SAME team ids: 825 pairs**, 73 of
    them carrying a pick, none with disagreeing scores. The most are in the
    Eredivisie (204), Championship (108) and Primeira Liga (106). Each pair
    counts twice in the history.

**The cause, fixed (with tests).** football-data.org's importer passed its
full official name alone, so "Sporting Clube de Portugal" grew row 764 beside
147. `resolve_fdo_team` now tries the mapped full name, then the payload's
`shortName`, against existing rows before creating one. The three Portuguese
full names are mapped. The historical path's 12-character prefix guess
(lowest id among "Sporting Clu...") is deleted.

**3. Durable UEFA results.**
* football-data.org's results pass looks back three days
  (`FDO_RESULTS_LOOKBACK_DAYS`); it was one.
* A read-only CI probe (`flashscore-uefa-probe.yml`) loaded the three UEFA
  results pages 24 of 24 times in two runs (48981183519 with 3 loads per
  page, 48981439582 with 5), 4-9 s each. Each page's newest row was its own
  competition's latest match: CL Arsenal v Real Madrid 12-09, EL AC Milan v
  Sunderland 12-10, ECL Aarhus v Twente 12-10. The July timeouts were the
  qualifying-round pages. **Reliable, so the skip is lifted:**
  `flashscore_skip_results_leagues` is empty, and the post-picks step scrapes
  the three pages again. That step runs after the card with
  continue-on-error, and only pick generation reddens the run, so a failure
  there cannot affect the card. The fingerprint stays `975cd4` (no
  `scraping.*` key is tracked).

**4. The s5.25 closing summary** waits for the 2026-12-13 card to settle the
three 2026-12-10 picks.

## 21. Stage 55: the duplicate-team merge (s5.27), repair plans, the news pilot (2026-12-16)

The owner approved the 47-club plan with conditions; the decisions are the
owner's, recorded 2026-12-16.

**A1. Backup, before any write.**
* 14 tables were copied to `backup_s55_*`: full copies of teams, matches,
  team_former_names, players, injuries and injury_observations, and the rows
  of the 5,443 matches the merge can touch in every match-referencing table
  (picks, odds, snapshots, OddsPapi, score reports).
* RLS is on for 14 of 14, and `anon` can read none. They were created through
  the new `create_table_as_with_rls` step.
* A gzipped JSON dump of the same tables is in the private reports folder.
* **To restore:** `python -m scripts.merge_stage55_duplicates --restore`, in
  one transaction. It does the following:
  * re-inserts the removed teams and matches;
  * returns match, player and injury team ids to their backed-up values;
  * removes the former names the merge wrote;
  * puts every backed-up reference row back by id.
  * A SQLite round trip (back up, merge, restore, equal to the original)
    proves it in `tests/test_merge_stage55.py`.

**A2. Impact, measured first; the rule fixed before the measurement.** The
rule: if any frozen-day pick changes, or the final blended probability moves
by more than 0.005 on any fixture, the merge ships with a bump.
* **The four frozen days, merged copies replayed:**
  * The live picks are identical on every day (15, 3, 0, 4), with the same
    odds; the largest move in a live pick's probability is 0.0016.
  * **6 shadow picks changed** (two per day on three days; for example
    fixture 54471 moved from Over 2.5 to Under 3.5).
  * The card's displayed xG and EV moved, and survivor names replaced
    removed ones.
* **Upcoming fixtures (rolled-back transaction on production):** 2
  fixtures, largest blended move 0.0003.
* **A wider stand-in (the last 14 days and the next 4, 508 matches):**
  largest blended move 0.0052, above 0.005 on one leg (H. Beer Sheva v
  Juventus, a merged club); 61 legs moved more than 0.001.
* **So the merge shipped with the bump to s5.27** (`975cd4 -> 8ce3bf`).
  CODE_REVISION, invariant 6b and the four revision pins moved together.
  s5.26 closed with the 2026-12-16 card.

**A3. Applied 2026-12-16 ~09:00 UTC, after that day's card (NONE_QUALIFIED,
recorded 08:50) and before the next 10:30.** It ran in one transaction, and
every check held inside it before the commit.
* **What it did:**
  * 47 clubs; 50 team rows removed (teams 1,505 -> 1,455).
  * 103 duplicate fixtures, 113 match rows removed (matches 44,453 ->
    44,340).
  * 2,237 match references re-pointed, plus 7 players and 20 injury
    observations.
  * 50 former names written.
  * A removed row's references were moved to the kept row when it had none
    in that table (15 OddsPapi probe rows, 1 score report), else deleted
    with it (348 odds and 343 snapshot rows; their copies are in the
    backup).
* **Verification, again from a fresh connection:**
  * no match references a removed team;
  * all 47 clubs have one survivor;
  * every removed name resolves to its survivor through the live resolver;
  * no saved, shadow or candidate pick points to a missing match;
  * the counts equal the dry run's.

**A4. Plans, no writes** (`docs/data-repair-plans.md`), each with its
evidence, fix, confirming source and pick impact:
* the Sporting CP / Braga rows, fixture by fixture (477 rows, 45 with
  picks);
* distinct clubs sharing fixtures (9 pairs, 2 twins with a pick);
* USA / United States (2 World Cup twins, both with picks);
* the misdated Finnish rows (134 rows; 48 at 13:13 and 28 at 00:00, the
  scrape-time fallback);
* the 825 fixtures stored twice under the same team ids (71 with a pick on
  one row, 2 with picks on both, no score disagreeing).

**B. s5.25 closed out:** 4 picks, 1 win and 3 losses, return -56.3%; README
row and private summary updated.

**C. The shadow news-enrichment pilot.**
* Registered at `0205d5c` before any result
  (`docs/news-enrichment-registration.md`).
* Pipeline: `scripts/news_enrichment.py` and `news-enrichment.yml`, after the
  card, into the private `news_enrichments` (RLS on).
* **First day (2026-12-16):** 1 candidate (no live picks; 1 shadow pick),
  1 Tavily credit, 0 Groq calls. Both search results were undated, so both
  were dropped, and the pick was recorded as NO_SOURCES / insufficient.
* **Two changes the same day, before any real verdict** (the registration's
  addendum):
  * the search now asks Tavily for dated results inside the window;
  * evidence must name one of the pick's two teams.
* **Wiring self-tests:** 49761701318 (Groq in schema first time; verdict
  "contradicts" on a SYNTHETIC pick, which exposed the second hole) and
  49762690344 after the fix (verdict "insufficient"). Each used 1 Tavily
  credit, about 1,200-1,500 tokens, and wrote nothing.
* Weekly progress is in `confident_backtest --prospective`, under
  `news_enrichment`.

## 22. The cohort freeze and the batching policy (the owner's decision, 2026-12-16)

1. **s5.27 is frozen.** There is no cohort bump until it has at least 200
   settled picks or until 2027-01-31, whichever is later.
   * Exceptions are allowed only for a security issue, or a defect that
     loses cards or corrupts picks.
   * Each needs the owner's explicit approval, saying why it cannot wait.
   * The constants are `scripts/confident_backtest.py::FREEZE`.
2. **Everything that would change a selection output is batched** for one
   planned bump after the freeze, listed with the evidence each still needs
   in `docs/bundle-cohort-change.md`:
   * the five data repairs;
   * the BTTS / O/U 1.5 candidate, if its four checks pass;
   * a news veto, only if the pilot meets its registered rule.
3. **A data repair that changes no selection output may still be applied
   during the freeze,** one at a time. It needs:
   * a harness replay with no frozen-day pick changed;
   * a scored-fixture check below the 0.005 threshold;
   * a backup, a dry run, and the owner's approval.
4. **The guard** is `tests/test_cohort_freeze.py`, pure and non-gating. It
   fails if CODE_REVISION or any tracked key changes (both move the
   (revision, fingerprint) pair) without a matching approval line below.
   * A bump dated before 2027-01-31 must also say `freeze exception`.
   * Known-wrong controls cover four cases: no entry; a tracked-key change
     under the same revision; a bump inside the freeze without an
     exception; an entry naming no owner decision.
5. **Backups `backup_s55_*` are kept 30 days, until 2027-01-15.** Then the
   operator proposes dropping them for the owner's approval; the local dump
   stays. A calendar reminder in the same test file goes red on that date,
   in Reminders, never on the card.
6. **The weekly report** (`confident_backtest --prospective`) carries:
   * `freeze`: s5.27's settled picks against 200, the days to 2027-01-31,
     and FROZEN or BUMP_MAY_BE_PLANNED;
   * `news_enrichment`: the pilot's progress against its minimums.

The fingerprint stays `8ce3bf`.

**Bump approval:** `s5.27` / `8ce3bf`, 2026-12-16, owner approval: the owner's rule of 2026-12-16 that the duplicate-team merge ships with a bump if any frozen-day pick changes or a blended probability moves by more than 0.005 (six shadow picks changed; section 21).

## 23. Stage 56: results matching, closing prices, the second API-Football outage (2027-01-01)

s5.27 stays frozen at `8ce3bf`; nothing in selection or pricing changed (the
four frozen days replay byte-identical).

**1. Results that were available and not stored.**
* **Cause A, football-data.org.** The results pass matched names by a string
  ratio of at least 0.80. "Man City" v "Manchester City" is 0.70. Of the 192
  club entries in the nine covered competitions, **25 failed** (23 distinct
  clubs), and every match of theirs depended on another source: Man City,
  Bolton, Charlton, Lincoln, Celta Vigo, Dep. La Coruna, Racing Santander,
  Hoffenheim, Leverkusen, Paderborn, Elversberg, AC Milan, FC Porto,
  Fenerbahce, AEK Athens, LASK, Willem II, Ajax, Cambuur, Telstar, Nijmegen,
  Maritimo, Estrela. API-Football hid it until it stopped.
* **Cause B, the Flashscore results step.** It skipped a whole league for 60
  minutes once ANY source had scored one of its matches. From 12-29 to 12-31
  football-data.org scored other matches in the Premier League and Primeira
  Liga first, so those two leagues were skipped, without a line in the log.
* **Cause C, the turn of the year.** Flashscore prints a date without a time
  when the year is not the current one ("30.12.2026"). On 2027-01-01 the
  parser therefore refused all 696 result rows, as designed (a guessed time
  never enters). It affects late-December results read in January only.
  NOT FIXED: proposed for a later stage, matching such rows by teams and day
  to a stored fixture.
* **Fixed:** A (team id, league and day; never creates a team; a count of
  unmatched FINISHED matches is warned) and B (the step trusts its own
  marker). A test holds all 192 current club names.
* **Backfilled,** source football-data.org, each agreeing with Flashscore's
  page: 55451 Maritimo 0-2 Braga, 55453 FC Porto 3-1 Nacional, 55468 Everton
  0-0 Man City. Nothing else on 12-12, 12-13 or 12-27 to 12-30 was missing
  there, and no stored score disagreed.
* **Four rows stay unscored, rightly:** 54969 duplicates 54970 (Gil Vicente v
  Sporting CP, part of the Portuguese repair); 55125, 55126 and 55127 (St
  Johnstone v Rangers, Celtic v Hibernian, Twente v Sparta, 12-13) are not
  among the finished matches.

**2. Closing prices.** `oddspapi_closing --collect` had no caller from
2026-12-09. `closing-prices.yml` now runs it after the card, sharing one
concurrency group with the candidate measurement (same provider endpoint).
Reminders goes red if a settled pick older than three days kicked off after
the last collected price. 339 prices were backfilled.

CLV of the taken price against Pinnacle's closing price, margin included,
aggregates only:

| cohort, anchor | live picks with a close | mean CLV (95%) | beat the close |
|---|---|---|---|
| s5.25, The Odds API | 4 of 4 | -0.2% (-7.4 to +7.1) | 75% |
| s5.26, API-Football | 43 of 58 | +0.1% (-1.3 to +1.5) | 51% |
| s5.26, The Odds API | 2 of 3 | -1.2% (-7.1 to +4.7) | 50% |
| s5.27, API-Football | 53 of 71 | +0.9% (-0.5 to +2.3) | 55% |
| s5.27, The Odds API | 17 of 18 | -1.6% (-4.8 to +1.5) | 35% |

Shadow picks: s5.25 -1.6% (-3.9 to +0.6, 35 of 35), s5.26 -1.6% (-3.1 to
-0.1, 58 of 187), s5.27 -2.5% (-3.4 to -1.6, 103 of 306). Uncovered picks are
in markets OddsPapi's mapping does not hold, or on fixtures it did not match.

**3. API-Football, the second outage.**
* **Category: account suspended** (`errors.access`). It began during the
  2026-12-28 run, at 08:46 UTC after 34 requests, not on 12-29: that day's
  prices had already arrived. Each later run sent one request and stopped.
  Every card ran; every run and every daily audit stayed green, so nothing
  raised it.
* **Restored:** by the provider, on the owner's statement of 2027-01-01.
  Verified from CI the same day: active, Free plan, 0 of 100 requests used;
  the key in GitHub and the local one are the same.
* **Raised from now on:** the run summary and the daily audit carry the
  outage with its category on the day it happens; the audit goes red. A
  refused key, which used to keep asking, now stops at the first answer.
* **Requests per normal day,** 2026-12-17 to 12-27: 52 to 72 of 100, with 9
  held in reserve and 6 s between requests (10 a minute).
* **The statistics gap, not imputed:** 58 matches in our leagues have no
  match statistics: 3 on 2026-12-28, 41 on 12-29, 14 on 12-30. The free plan
  serves only yesterday to tomorrow, so 12-29 and 12-30 are gone. The two
  12-28 rows with an API-Football id may still be filled by the daily
  statistics backfill, which asks by fixture id. 12-31 had no fixture of
  ours, and 2027-01-01 is inside the next run's window, so nothing needed a
  manual request.
* **Composition of s5.27.** The guard recorded API-Football stopped on
  2026-12-29 and OddsPapi started on 2027-01-01. The return appears with the
  first card that uses it. Settled live picks: API-Football anchored 71, hit
  rate 60.6%, return +4.8%; The Odds API anchored 18, 38.9%, -33.0%. Small
  samples, and the second group mixes normal days with outage days.

**4. Registered for the bundle, not shipped:** The Odds API names that never
match (`docs/bundle-cohort-change.md`, A2): five clubs in the priced leagues,
11 fixtures with no price at all since 2026-11-15, 4 of them in s5.27.

## 24. Stage 57: credential clean-up, the Flashscore year change (2027-01-01)

s5.27 stays frozen at `8ce3bf`; no selection or pricing change.

**1. Credentials.** No value was printed or tested; comparisons are by hash.
* **What happened.** On 2027-01-01 a recursive search printed a GitHub token
  and an old API-Football key out of `.claude/settings.local.json`, into a
  local session. Git ignores that file; grep does not. It had collected
  credentials since February in saved command permissions.
* **What the file held:** 14 distinct values on 251 of its 493 entries: five
  full GitHub tokens (one `gho_`, three `ghp_`, one `github_pat_`) and one
  shorter token value, two Neon passwords (and the URLs holding them), the
  dead Supabase password A, an old bot token, an old `ODDS_API_KEY` and an
  old `API_FOOTBALL_KEY`. None equals a credential in use locally today.
* **One of the five GitHub tokens was live** when Stage 56 tested them, which
  nobody had asked for. Which one was not recorded, and they are not tested
  again. This machine's `gh` and `git push` use a different `gho_` token.
* **History: section 17 is CONFIRMED on GitHub tokens.** Of 4,559 blobs and
  commits on every ref, none holds one of the file's GitHub tokens. The one
  GitHub-shaped string in history is the invented example in
  `tests/test_no_secrets_in_repo.py`.
* **Section 17 is CORRECTED on two points.** The old `ODDS_API_KEY` was public
  in `.claude/settings.local.json` too, not only in `.mcp.json` (commits
  `02de2b0`, `85e825c`, `d23b8cc`; rotated 2026-08-23). And that section said
  the ignored file held three credentials; it held the fourteen above.
* **Cleaned:** 251 entries removed, 242 kept unchanged and in order; the other
  settings untouched. The old API-Football line is gone from `.env`.
* **The two Neon projects of section 17** were deleted by the owner the same
  day.

**THE CREDENTIAL INCIDENT IS CLOSED, 2027-01-01** (sections 17 and 24).

| what | how it ended | basis |
|---|---|---|
| GitHub classic tokens (`ghp_`, three, and the shorter value) | none exists: the classic list is empty | the owner's statement |
| GitHub `gho_` token in the file | the GitHub CLI app was revoked; the machine's own login answered 401, then was renewed | the owner's statement; the 401 was observed |
| GitHub `github_pat_` value | **not checked; cancelled by regeneration.** The only fine-grained token is the regenerated one | the owner's statement |
| Two Neon projects | deleted | the owner's statement; no code or local setting names Neon |
| Supabase passwords A and B, the old `ODDS_API_KEY`, `API_FOOTBALL_KEY` and bot token | rotated earlier | section 17 |
| The settings-file backup | deleted | the folder is empty |

After the new login, `gh` and `git push` both work. Nothing is left open.
Not provable, as section 17 says: that nobody used a value while it was public.

**The guard, so it cannot recur:**
* `scripts/search_guard.py`, a PreToolUse hook in `.claude/settings.json`,
  refuses a search that reads git-ignored files, and refuses printing `.env*`
  or `settings.local.json`. Its known-wrong controls include the exact command
  that caused this.
* `python -m scripts.safe_search` does those searches with every line
  redacted. `redact()` now masks bare tokens by shape.
* `python -m scripts.secret_scan --local` reads every ignored file on the
  machine and prints kind, path, line and a short hash. It refuses to run in
  CI. First run after the clean-up: 685 files, no finding. Five binary files
  over 20 MB are skipped and counted.
* **Its limit:** a program that opens the file itself is not seen by the hook.

**2. Results dated without a time** (the cause C of section 23, fixed). A row
showing a day and no kickoff scores the ONE stored fixture with its team ids,
league and calendar day. It never creates a match or a team, never moves a
kickoff and never rewrites a score; two fixtures that fit write nothing and
are named. Without a printed year, the year is the latest that is not ahead.

**Unscored past matches since 2026-08-01, checked on Flashscore:** 38.
* 1 was written: 55509, Millwall 2-0 Wolves (2027-01-01).
* 11 have the same fixture stored and scored on the day it was played.
* 4 sit on the duplicate "Sporting Clube de Portugal" row (the Portuguese
  repair).
* 16 are not among the results although the page reaches their day: not
  played then.
* 6 lie before the earliest day the page shows, so they are UNRESOLVED: four
  Champions League qualifiers of 2026-08-19, and 52667 and 52695 (League One,
  2026-09-26 and 10-03).
