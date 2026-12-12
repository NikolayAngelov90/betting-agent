"""The read-only Flashscore UEFA probe's verdict. 2026-12-12. Non-gating:
the probe never touches the card."""


def test_the_UEFA_PROBE_verdict_needs_every_load_on_every_page():
    from scripts.flashscore_uefa_probe import verdict
    good = {"cl": [(60, 30.0), (60, 31.0)], "el": [(55, 29.0), (58, 33.0)]}
    assert verdict(good) == "RELIABLE"
    assert verdict(dict(good, el=[(55, 29.0), (0, 75.0)])) == "NOT RELIABLE"
    assert verdict({}) == "UNEVALUATED"


def test_the_UEFA_results_pages_are_SCRAPED_again_after_the_card():
    """2026-12-12: the probe loaded all three pages 24/24 times in CI. The
    post-picks step scrapes them; it runs after the card and never reddens
    the run (only pick generation does)."""
    import pathlib

    import yaml
    cfg = yaml.safe_load(pathlib.Path("config/config.example.yaml").read_text("utf-8"))
    skipped = set(cfg["scraping"]["flashscore_skip_results_leagues"] or [])
    skipped |= set(cfg["scraping"]["flashscore_skip_leagues"] or [])
    assert "world/fifa-world-cup" in skipped, "anchor: the skip lists are read"
    uefa = {"europe/champions-league", "europe/europa-league",
            "europe/europa-conference-league"}
    assert not (uefa & skipped), sorted(uefa & skipped)
    wf = pathlib.Path(".github/workflows/daily-picks.yml").read_text("utf-8")
    step = wf.split("- name: Scrape Flashscore results for all leagues (post-picks)", 1)[1]
    step = step.split("- name:", 1)[0]
    assert "continue-on-error: true" in step and "--update-results" in step
