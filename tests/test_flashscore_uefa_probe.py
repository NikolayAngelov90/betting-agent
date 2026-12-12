"""The read-only Flashscore UEFA probe's verdict. 2026-12-12. Non-gating:
the probe never touches the card."""


def test_the_UEFA_PROBE_verdict_needs_every_load_on_every_page():
    from scripts.flashscore_uefa_probe import verdict
    good = {"cl": [(60, 30.0), (60, 31.0)], "el": [(55, 29.0), (58, 33.0)]}
    assert verdict(good) == "RELIABLE"
    assert verdict(dict(good, el=[(55, 29.0), (0, 75.0)])) == "NOT RELIABLE"
    assert verdict({}) == "UNEVALUATED"
