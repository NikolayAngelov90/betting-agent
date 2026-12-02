"""A pytest plugin: run the whole session at a fixed instant. Stage 39A.

Loaded with `-p tests.gate_clock_shift` and `GATE_FROZEN_AT=<ISO instant>`.
`time-machine` moves the clock at the C level, so `date.today()`,
`datetime.now()/utcnow()` and `time.time()` all report the chosen instant --
including in modules that bound `from datetime import date` before the
plugin loaded. `tick=True`: the clock still ADVANCES from that instant, since
a process-wide frozen clock was tried twice on this suite and broke tests
that wait on time (tests/conftest.py).

Used only by `scripts/gate_clock_purity.py`. Without `GATE_FROZEN_AT` it does
nothing, so loading it by accident changes no run.
"""
import os

_traveller = None


def pytest_configure(config):
    global _traveller
    at = os.environ.get("GATE_FROZEN_AT")
    if not at:
        return
    import time_machine
    _traveller = time_machine.travel(at, tick=True)
    _traveller.start()


def pytest_unconfigure(config):
    global _traveller
    if _traveller is not None:
        _traveller.stop()
        _traveller = None
