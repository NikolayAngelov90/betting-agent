# Data-repair plans (Stage 55 A4): plans only, nothing written

Measured 2026-12-16 on production (read-only). Each repair needs the owner's
approval. Each also goes through the same impact rule as the merge: if it
changes any frozen-day pick, or moves a final blended probability by more
than 0.005, it ships with a cohort bump.

## 1. Sporting CP and Braga, fixture by fixture

* **Evidence.**
  * 477 match rows sit across four team rows: Braga 230, "Sporting Clube de
    Portugal" 105, "Sporting Clube de Braga" 84, Sporting CP 71.
  * The four rows hold each other's fixtures. Braga and Sporting CP alone
    share 21 same-score fixtures, and some fixtures are stored three or four
    times.
* **Fix.** For each fixture group (same opponent, same role, kickoff within
  4 h, same score):
  * decide the true club from an authoritative fixture record;
  * keep one row with the true club ids;
  * move references to it and delete the rest.
  * Then merge 492 into 142 and 764 into 147. Their names are already mapped
    by football-data.org's importer (Stage 54).
* **Confirming source.** API-Football's fixture id: 104 of the rows carry
  one, and its home/away team ids are definitive. For the rest, the
  Flashscore match page (35 rows have its id), else the fixture lists of
  both clubs' seasons.
* **Pick impact.** 45 rows carry a pick; 37 carry a settled live pick.
  * Where a pick sits on a row whose club is wrong, the pick's match must
    move to the right row.
  * Its grading is unchanged, because the score is the same.
  * The fixture must not be duplicated afterwards.

## 2. Distinct clubs sharing fixtures

* **Evidence.** The same fixture (opponent, role, kickoff within 4 h, same
  score) is stored once under the right club and once under a similarly
  named one:

  | pair | twin fixtures | with a pick |
  |---|---|---|
  | St. Pauli / Pau | 10 | 0 |
  | Telstar / Maccabi Tel Aviv | 5 | 0 |
  | Aris / Aris Limassol | 4 | 0 |
  | AEL Larissa / Aris | 4 | 1 |
  | Rapid Bucuresti / SK Rapid | 4 | 1 |
  | Paris FC / PSG | 3 | 0 |
  | OFI / Levski | 3 | 0 |
  | Viking / Vikingur | 3 | 0 |
  | Kocaelispor / AEL | 3 | 0 |

  Most sit in `other/<country>` history (Israel, Cyprus) or in 2024 seasons.
* **Fix.** In each twin pair, the row whose club plays in the fixture's
  competition (by the clubs' leagues) is kept. The other row is deleted
  after its references move.
* **Confirming source.** The competition: a Ligue 2 fixture cannot belong
  to St. Pauli. Otherwise API-Football's fixture id, or Flashscore's.
* **Pick impact.** 2 twins carry a pick (AEL Larissa / Aris, Rapid /
  SK Rapid). The pick stays on the row with the right club. If the pick sits
  on the wrong row, the row is corrected instead of deleted.

## 3. USA and United States

* **Evidence.** Two team rows (1182 USA, 1187 United States) with different
  API-Football ids (2384 and 10306). They have 2 same-score World Cup twin
  fixtures (2026-06-19 and 07-02), and both carry picks.
* **Fix.** Decide which API-Football id is the men's national team, merge
  the other row into it, and record its name as a former name. The twin
  fixtures keep the row with the picks. Both rows have picks, so the owner
  decides which pick stands, or keeps both as historical.
* **Confirming source.** API-Football's `/teams?id=` for both ids. This is a
  free-plan request; if refused, its team search.
* **Pick impact.** 2 fixtures and their picks, all settled in June/July.
  There are no current picks.

## 4. The misdated Finnish rows

* **Evidence.** 134 Veikkausliiga rows involve Jaro, TPS or HJK. 48 kick off
  at exactly 13:13 and 28 at 00:00: those are Flashscore's scrape-time
  fallback, not kickoffs. 43 rows collide at different scores with another
  row of the same team within 4 hours. Dates run from 2024-10-23 to
  2026-11-08.
* **Fix.** Correct each row's kickoff from an authoritative fixture record.
  Where a correctly dated twin exists (same fixture, same score), delete the
  misdated row after its references move. The HJK and FF Jaro rows are
  merged in the 47-club plan.
* **Confirming source.** API-Football's fixtures by date (free plan:
  2022-2024 seasons only), otherwise each Flashscore match page.
* **Pick impact.** 11 rows carry a pick. Kickoffs only move, so grading is
  unchanged, unless a row is a twin, in which case the pick stays on the
  kept row.

## 5. The 825 fixtures stored twice under the same team ids

* **Evidence.**
  * All 825 pairs share the same kickoff hour. No pair disagrees on its
    score.
  * By league: Eredivisie 204, Championship 108, Primeira Liga 106,
    Champions League 86, Bundesliga 67, LaLiga2 53.
  * Source ids: 471 pairs have an API-Football id on one row, 139 have both
    sources' ids, and 209 have neither.
* **Fix.** Keep one row per pair, by the merge's rule: the row a pick sits
  on, else the scored row with more odds, a Flashscore id, the lower id.
  References move to the kept row, or are deleted when it already has them.
  The removed row's copies go into a backup.
* **Confirming source.** The pairs are identical by construction (same
  teams, same hour, same score). API-Football's or Flashscore's id on either
  row confirms the fixture.
* **Pick impact.** 71 pairs have a pick on one row (kept); 2 have picks on
  both, which is the owner's decision. 73 involve a settled live pick, and
  grading is unchanged. Each pair today counts twice in Elo and Poisson.

## 6. Unscored rows whose fixture is stored and scored in another row

Added 2027-01-01 on the owner's decision (Stage 57). 15 past rows have no
score because the same fixture sits, scored, in a second row. They were left
as they are.

* **Evidence.**
  * **11 rows under the same team ids.** Two have the same kickoff: 51629
    (twin 51627, Slavia Praha v Lens) and 52159 (52151, Getafe v Dep. La
    Coruna). Nine are the original date of a match played later: 49383
    (52941), 52632 (54654), 52679 (52708), 52694 (54747), 53853 (54912),
    53951 (54887), 54041 (54886), 54073 (54745), 54517 (54611).
  * **4 rows on the duplicate "Sporting Clube de Portugal" team (764),** each
    with its scored twin under Sporting CP (147) at the same kickoff: 52477
    (52478), 53212 (53215), 54661 (54662), 54969 (54970). These belong with
    repair 1.
* **Fix.** Keep the scored row and remove the unscored one, after its odds
  and picks move to the kept row, or are deleted where the kept row has its
  own. A postponed fixture's old odds belong to the original date, so they
  are dropped with the row, never moved to the replay.
* **Confirming source.** Flashscore's results page (read 2027-01-01) and the
  scored twin itself.
* **Pick impact.**
  * Two saved picks, both already VOID: 2077 on 52679 and 2795 on 53853. They
    stay void. Their matches were played later, on a new date, so they are not
    regraded.
  * Two shadow picks: 449 on 54661, which moves to 54662, and 697 on 54969.
    Its twin 54970 already carries shadow pick 698 for the same day, so one
    fixture holds two shadow picks. NO DECISION NOW (the owner, 2027-01-01):
    when this is repaired after the freeze, propose which copy to keep, with
    evidence.
* **Expected selection impact: none,** because Elo and Poisson read scored
  matches only and these rows have no score. To be confirmed by the usual
  replay and scored-fixture check.
