# The batched cohort change

This file holds two things:

* **The current list, sections A to C:** the next planned bump, after the
  s5.27 freeze (2026-12-16).
* **The s5.25 bundle specification (Stage 50 E, 2026-12-09),** kept
  unchanged below. It is implemented, and the inventory and the
  league-strength study cite its numbered items.

# Part 1: the next bundle (after the s5.27 freeze)

**The freeze.** It is the owner's decision of 2026-12-16 (findings inventory
section 22). s5.27 (`8ce3bf`) gets no bump until it has at least **200
settled picks** and the date is **2027-01-31** or later, whichever comes
later. The weekly report (`confident_backtest --prospective`, `freeze`)
tracks both.

**What goes here.** Everything that would change a selection output is
batched below, for one planned bump after the freeze. An item ships only
when its evidence is complete. It needs the owner's approval of the bundle,
and its own `**Bump approval:**` line in the inventory
(`tests/test_cohort_freeze.py` enforces that line).

**What is not batched.** A data repair that changes no selection output may
still be applied during the freeze, one at a time. It needs:
* a harness replay with no frozen-day pick changed;
* a scored-fixture check below the 0.005 blended threshold;
* a backup;
* a dry run;
* the owner's approval.

The status below was read on 2026-12-16.

## A. Data repairs (`docs/data-repair-plans.md`)

| repair | evidence still needed |
|---|---|
| Sporting CP / Braga, fixture by fixture (477 rows, 45 with picks) | the true club for each fixture group from API-Football fixture ids (104 rows carry one) or Flashscore match pages; a per-fixture plan; impact measured |
| Clubs sharing fixtures (9 pairs, 2 twins with picks) | each twin's club confirmed by its competition or a provider fixture id; the rows to delete listed; impact measured |
| USA / United States (2 World Cup twins, both with picks) | which API-Football id is the men's team (`/teams?id=` for 2384 and 10306); the owner's choice for the two picked twins |
| Misdated Finnish rows (134 rows; 48 at 13:13, 28 at 00:00) | a true kickoff for each row from an authoritative fixture record; the twins to delete; impact measured |
| 825 fixtures stored twice under the same team ids | the per-pair kept/removed list by the merge's rule; the owner's choice for the 2 pairs with picks on both; impact measured |
| 15 unscored rows whose fixture is stored and scored elsewhere (11 under the same team ids, 4 on the duplicate Sporting row; added 2027-01-01) | the owner's choice for fixture 54969 / 54970, which holds two shadow picks; the 4 Sporting rows wait for the first repair; impact measured (none expected) |

Each repair is first tested for the freeze path above. Any repair that
changes no selection output may go early. The rest wait here.

## A2. The Odds API team names that never match (registered 2027-01-01)

**Cause.** `_find_matching_fixture` compares The Odds API's team name with
the stored name by string similarity (`_team_names_similar`), not through
the team resolver. Where the two share too little text, the whole fixture's
prices are dropped. The run logs "games could not be matched"; nothing acts
on it. Pricing more fixtures changes the slate, so the fix is a cohort event
and waits here.

**Clubs affected.** A free sweep (2027-01-01, `/events`, 408 upcoming names
in all 28 priced leagues, 0 credits) and the run logs since 2026-12-17:

| The Odds API says | stored as | league |
|---|---|---|
| Queens Park Rangers | QPR | england/championship |
| Milton Keynes Dons | MK Dons | england/league-one |
| FC Twente Enschede | FC Twente '65 | netherlands/eredivisie |
| Standard Liege | St. Liege | belgium/jupiler-pro-league |
| Celta Fortuna | Celta de Vigo II | spain/laliga2 (logs only) |
| Universitatea Craiova, FC Kairat, KF Egnatia, Red Star Belgrade | Univ. Craiova, Kairat Almaty, Egnatia Rrogozhine, FK Crvena Zvezda | Conference League (logs only) |

**Fixtures lost**, 2026-11-15 to 2027-01-01, where The Odds API priced the
league that day and not the fixture:
* **11 had no price from any feed in `odds`,** so no pick was possible: 7
  between 2026-11-21 and 2026-12-15, and 4 in s5.27 (Swansea v QPR and
  Plymouth v MK Dons on 12-29; Watford v QPR and Reading v MK Dons on 01-01).
* **19 more were priced by API-Football alone,** which hid the failure. The
  loss is total for these clubs whenever API-Football is out.

**The fix, for the bundle:** resolve both names to team ids with
`resolve_team(..., create=False)` and match on ids, as football-data.org's
results path now does; record the names above as former names. Evidence still
needed: harness replay, and the sweep returning no unmatched name.

## B. The BTTS / O/U 1.5 candidate (registered 36595ce)

All four checks must pass:

| check | target | now | state |
|---|---|---|---|
| 1. validation, BTTS | 400 settled fixtures | 185 | COLLECTING |
| 1. validation, O/U 1.5 | 400 settled fixtures | 137 | COLLECTING |
| 2. hidden shadow, calibrated | 100 would-be picks | 27 | COLLECTING |
| 3. timing vs Pinnacle's close, median Δp at most 0.03 | 100 | 27 | COLLECTING |
| 4. section 9 client-text guard, planted price | written with the code that ships it | — | AT IMPLEMENTATION |

No check is read below its n. The slope interval is not yet narrow enough
on either market.

## C. A news veto (pilot registered 0205d5c), only if its rule is met

| condition | target | now |
|---|---|---|
| enriched picks (live and shadow) | 150 | 1 |
| of them, "contradicts" | 40 | 0 |
| contradicts' hit rate below the others', Newcombe 95% interval excluding zero | at the minimums | not evaluable |
| dropping them raises the remaining picks' return | at the minimums | not evaluable |

Below the minimums the pilot stays in shadow. If the rule fails at the
minimums, the pilot stays in shadow or is removed, and no veto enters the
bundle.

---

# Part 2 (history): the s5.25 bundle specification, unchanged

## The bundled cohort change: specification (Stage 50 E, 2026-12-09)

**STATUS: APPROVED 2026-12-09 WITH AMENDMENTS, AND IMPLEMENTED AS s5.25
(Stage 51).** What shipped, with the amendments, is in
`docs/findings-inventory.md` §16. The text below is the specification as it
was submitted.

**Original status: specification only, not implemented.** It needs the owner's
approval before any code changes. Implementation is the next stage. Until
then the live path is unchanged and the fingerprint stays
`stage5_baseline_20260807.7a2a20` (s5.24).

**Why one change.** Every cohort change restarts the count toward the
registered sample (`docs/findings-inventory.md` §9, "ONE cohort bump"). So
everything that needs a bump ships together, in one `CODE_REVISION` bump,
s5.24 to s5.25. Invariant 6b pins `CODE_REVISION` to a literal, so the bump
needs the owner's explicit authorisation, with the argument written beside
the pin.

**What it holds, and only this** (§14):

| # | item | source of the decision | status |
|---|---|---|---|
| 1 | OddsPapi Pinnacle as the 1X2 anchor where The Odds API does not price | §14; `docs/oddspapi-day7-report.md` | adopted for the bundle |
| 2 | Tie-break: kickoff, then match id ASCENDING | §8 | decided 2026-12-03 |
| 3 | A league-strength candidate | `docs/league-strength-study-results.md` | all five passed; the owner chooses which (below) |
| 4 | An injury feature | `docs/injury-study-results.md` | none passed: NOTHING ships |

Market-only weights are NOT in the bundle (§14).

---

## 1. OddsPapi Pinnacle as the 1X2 anchor

**What changes.**
* **Scope:** 1X2 only. It applies in the leagues The Odds API does not
  price: the six in `odds_api.excluded_leagues` and the leagues with no price
  source.
* **The anchor.** `src/betting/confident_value.py` gains a third feed,
  `oddspapi`, in `ANCHORS` and `feed_of`, with `OddsPapi-pinnacle` as its
  anchor.
* **Feed choice.** In `slots`, the existing feeds keep priority: a slot The
  Odds API anchors is never re-anchored. The new feed is used only where no
  other feed anchors the slot.
* **No OddsPapi totals.** Over/under keeps The Odds API alone. The parser
  fix (447375a) is measurement-side, and totals need their own decision.
* **Collection.** A morning fetch of the OddsPapi 1X2 snapshot for the day's
  fixtures in those leagues, before selection. Calls are 5 s apart, within
  the 6-a-day cap; the budget is about 120 of 250 requests a month at the
  probe's rate. The rows land in a table with RLS (§10).
* **The taken price** for those leagues is the Pinnacle price itself. It is
  the only book in the feed, so the median of one is the anchor. It is
  recorded INTERNALLY on the pick as the measurement price, and used for
  settlement maths and CLV.
* **What the card shows.** For those leagues the card shows NO price, only
  our own derived floor: "min 1.70", the price at or above which the pick
  qualifies (`betting.confident_value.min_price`).
  * Settlement messages show the result and the outcome, never an OddsPapi
    price.
  * For The Odds API leagues nothing changes: the card shows the cross-book
    median, as today.

**Expected pick impact.**
* **Harness:** none on the three frozen days. Their frozen inputs hold no
  OddsPapi rows, and every 1X2 slot on them is anchored by The Odds API.
  * So the existing manifests must reproduce unchanged.
  * That is the regression half of the proof.
* **Reach:** the day-7 report found 25 fixtures and 32 outcomes in 7 days
  (about 3.6 fixtures a day) where Pinnacle alone clears p ≥ 0.54 at
  ≥ 1.70 in these leagues.
  * That is an UPPER BOUND on new candidates, not a pick count. The live
    rule still blends with Elo and Poisson, applies its floors, and takes at
    most one pick per match.
* **The realised count is measured in the proof plan,** on new frozen days.

**New fingerprint inputs.**
* `CODE_REVISION` s5.25, for the new feed in `ANCHORS`.
* A new tracked key, `betting.confident_value.oddspapi_anchor_leagues`: the
  explicit list of leagues where the OddsPapi anchor may act.
  * The list is a selection-affecting setting.
  * Leaving it untracked would repeat the `briefings.*` gap: a setting that
    changes picks and moves no fingerprint.

**The §9 client-text guard test.**
* `tests/test_oddspapi_client_text_guard.py`, pure and gating-eligible. It
  ships WITH the integration (§9 constraint 3), not before.
* **Input:** a synthetic pick anchored by OddsPapi, whose recorded price is a
  sentinel value that occurs nowhere else in the fixture (for example
  `7.77`).
* **Rendering:** it goes through every client-facing formatter: the daily
  card (`TelegramNotifier.send_daily_picks` with the send stubbed), the
  next-day settlement report, and the no-picks message.
* **It asserts:**
  * the sentinel appears in none of the texts, in any format (`7.77`, `7.8`,
    `777`);
  * the card line for that pick carries "min 1.70" and no odds field;
  * a The Odds API pick in the same card still shows its median.
* **A second test, a source guard,** fails if any formatter reads the
  measurement-price field of a pick whose anchor feed is `oddspapi`.

**Harness proof plan.**
1. Replay the three frozen days (11-28, 11-29, 12-02) on the s5.25 code.
   The `pick_runs`, card and pick hashes must equal the recorded ones,
   apart from the version stamp.
2. Freeze two or more NEW days that contain an OddsPapi-only fixture with a
   1X2 snapshot.
   * Freeze them under the existing rule: the inputs stay local, and only
     the manifest and output hashes are committed.
   * Replay those days on s5.24 and s5.25. Report the new candidates, the
     picks that changed, and the card text for each.
   * Confirm the card text for those picks holds no OddsPapi price.
3. Run the guard test inside the gate. Then watch the first dispatched card
   under s5.25 (workflow-change checklist).

---

## 2. Tie-break: kickoff, then match id ascending

**What changes.** `Match.id` ASCENDING becomes the second ORDER BY key at
every site listed in §8: feature_engineer ×5, team_features ×3,
h2h_features, the ML retrain samples, and the apifootball/flashscore
enrichment sites.

**Expected pick impact.**
* **Zero on the three frozen days, by construction.** This order IS
  production's observed one, measured in §8: no live pick, shadow pick,
  shadow probability, `pick_runs` row or card line changed.
* **Elsewhere:** none in expectation, and on any day the physical heap order
  would otherwise have moved. The fix makes the order a property of the
  code, not of the heap.

**New fingerprint inputs.** `CODE_REVISION` only. This is a pure code
change; no config key expresses it.

**The §9 client-text guard test.** Not applicable: no client text changes.
The guard from item 1 covers the card as a whole.

**Harness proof plan.**
* The acceptance check registered in §8: all three frozen days reproduce
  their recorded hashes.
* A pure test per site family, on a fixture with two matches sharing one
  kickoff at the cut. The lower id must be the one kept, on SQLite.

---

## 3. League strength: the owner's choice among passing candidates

**All five candidates passed the registered rule.** They are alternatives,
not a set, and combinations were not tested
(`docs/league-strength-study-results.md`). So one Elo candidate and at most
one Poisson candidate can ship, as a pair that was backtested together.

| option | Elo | Poisson | basis | external input |
|---|---|---|---|---|
| **A (recommended)** | E-b: learned league offsets | P-b: E-b's offsets, fitted β | full cross-league population, pooled | none, results only |
| B | E-a: per-league season regression | P0, unchanged | full cross-league population, pooled; the only candidate that also IMPROVES within-league | none |
| C | E-c: market-implied offsets | P-c | about a quarter of the cross-league matches, almost all in one season | Pinnacle prices (internal only) |
| D | none | none | — | — |

**Why A.**
* It passes on the FULL cross-league population, pooled over the four test
  seasons, not on a subset. (Like every candidate, it does not clear zero in
  every single season; the registered rule is the pooled one.)
* It needs no price input, so it does not depend on a provider whose feed
  changed more than once inside one cohort (inventory §15, the composition
  guard).
* P-b is defined on E-b's offsets, so A is the coherent pair, and it is the
  pair the backtest ran.
* E-a fixes a different defect (the 1 January global regression) and helps
  within-league too. **E-a with E-b together was NOT tested;** it needs its
  own registration before it can ship.
* C's evidence is thinner and rests on prices the card must never show.

**What changes under option A.**
* **`src/models/elo_system.py`:**
  * a per-league offset table;
  * predictions and updates for CROSS-LEAGUE matches add the offsets;
  * after each cross-league match the offsets update with
    η_L = 400 / (20 + n_L).
  * The domestic league is each team's most frequent league before the
    match, excluding the UEFA competitions, `world/%` and `other/%`.
  * Within-league predictions are unchanged.
* **`src/models/poisson_model.py`:**
  * on cross-league matches, λ_home·exp(β·Δ) and λ_away·exp(−β·Δ), with Δ
    from E-b's offsets;
  * β is refitted by maximum likelihood on cross-league matches before the
    fit date.
* **The constants stay as registered** (0.33, 20) and are not tuned.

**Expected pick impact.**
* **Held-out backtest, 2026-09-01 to 2026-11-29:**
  * option A changes 2 picks of about 560;
  * B changes 5, and C changes 1;
  * no arm's hit rate or return can be told apart from the current one.
* **Harness:** to be measured (proof plan). The frozen days hold few
  cross-league fixtures, so near-zero is expected.

**New fingerprint inputs.**
* `CODE_REVISION` s5.25.
* A new tracked key, `models.league_strength`, with value `offsets` for
  option A (`season_boundary` for B, `market_offsets` for C, absent meaning
  `none`).
* **A gap found while writing this:** `models.elo_season_regression` (0.33)
  changes every Elo rating, but it is NOT in `TRACKED_KEYS`. The bundle adds
  it, so that no future change to it can move picks without moving the
  fingerprint. Adding a tracked key whose value is unchanged still changes
  the hash, and that is absorbed by the same bump.

**The §9 client-text guard test.**
* Item 1's guard covers the card.
* Under option C, a test asserts that no price-derived offset value reaches
  any client text or the card's agreement line. The agreement line counts
  only model votes.
* Under A and B, no client text changes, apart from the agreement line
  possibly flipping on a cross-league fixture. That is legitimate model
  output, not a price.

**Harness proof plan.**
* Replay the three frozen days, and any new frozen day holding a UEFA
  fixture, with the candidate. Report the Elo and Poisson probabilities that
  changed, the crossings of p_min 0.54 and 1.70, the picks that changed, and
  the card lines that changed. Within-league fixtures must show identical
  Elo probabilities under A and C.
* A pure test: the offsets update with the registered η on a two-league toy
  stream, and a within-league match is unaffected.

---

## 4. Injury features

**None passed.** The study was not evaluable (`docs/injury-study-results.md`),
so nothing ships, and the card's injury flag line keeps its current status,
pending the operator's separate decision.

---

## After implementation, the order of proof

1. **Pure tests:** the §9 guard (item 1), the tie-break per site (item 2),
   and the offsets (item 3). All are inside the gate.
2. **Harness:** the frozen days reproduce, apart from the version stamp; the
   new frozen days are reported.
3. **The fingerprint** is recomputed from the deployed config and stated:
   s5.25 and a new 6-character digest.
4. **The workflow-change checklist,** if any workflow changes (the morning
   OddsPapi fetch might). Check cache versions and secrets per step, then
   watch the first dispatched card.
5. **The inventory records the cohort boundary** with its date. The count
   toward the registered sample restarts there.
