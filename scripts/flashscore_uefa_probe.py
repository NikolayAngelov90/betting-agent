"""Read-only probe: do Flashscore's UEFA results pages load in CI? 2026-12-12.

The Champions League, Europa League and Conference League results scrape has
been skipped in CI since 2026-07-07 (`scraping.flashscore_skip_results_leagues`)
because the qualifying-round pages timed out there. It was never re-measured.
This loads each league-phase results page ATTEMPTS times through the same
scraper the post-picks step uses (`_scrape_results_page`, first page only)
and prints, per page, how many loads returned rows and how long they took.

It writes nothing and reads no database. Exit status 0 always: it is a
measurement, and its verdict line is the output.

    python -m scripts.flashscore_uefa_probe [--attempts 3]
"""
from __future__ import annotations

import argparse
import sys
import time

PAGES = ("europe/champions-league", "europe/europa-league",
         "europe/europa-conference-league")
#: A page is reliable when every attempt returned result rows.
RELIABLE = 1.0


def verdict(results: dict) -> str:
    """`RELIABLE` when every attempt on every page returned rows. Pure."""
    if not results:
        return "UNEVALUATED"
    ok = all(r and sum(1 for n, _s in r if n > 0) / len(r) >= RELIABLE
             for r in results.values())
    return "RELIABLE" if ok else "NOT RELIABLE"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=3)
    a = ap.parse_args(argv)
    from src.scrapers.flashscore_scraper import (FLASHSCORE_BASE_URL,
                                                 FlashscoreScraper)
    results = {p: [] for p in PAGES}
    fs = FlashscoreScraper()
    try:
        for i in range(a.attempts):
            for page in PAGES:
                t0 = time.monotonic()
                try:
                    rows = fs._scrape_results_page(
                        f"{FLASHSCORE_BASE_URL}/football/{page}/results/",
                        load_more=False)
                    n = len(rows)
                except Exception as e:                  # noqa: BLE001
                    print(f"  {page} attempt {i + 1}: {type(e).__name__}")
                    rows, n = [], 0
                secs = time.monotonic() - t0
                results[page].append((n, secs))
                # The newest row proves the page is the competition's own
                # results, not a landing page that happens to hold rows.
                # a row of another year carries a day and no time
                rows = [r for r in rows if r["match_date"]]
                top = max(rows, key=lambda r: r["match_date"]) if rows else None
                newest = (f"; newest {top['match_date']:%Y-%m-%d} "
                          f"{top['home_team']} vs {top['away_team']}"
                          if top else "")
                print(f"  {page} attempt {i + 1}: {n} rows in {secs:.0f}s"
                      f"{newest}")
    finally:
        fs.close_driver()
    for page, r in results.items():
        ok = sum(1 for n, _s in r if n > 0)
        print(f"{page}: loaded {ok}/{len(r)}, "
              f"max {max(s for _n, s in r):.0f}s")
    print(f"VERDICT: {verdict(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
