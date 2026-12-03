# The selection harness's environment: CI's numerical stack, exactly.
# Python 3.11.18 as on GitHub's runners; libgomp1 for LightGBM's OpenMP;
# pins.txt = the package set the 2026-12-02 daily-picks run installed
# (identical numerically on 11-28 and 11-29), plus time-machine for the clock,
# less the 30 packages Stage 43 (2026-12-03) removed: alembic, statsmodels,
# transformers, nltk, vaderSentiment, apscheduler, pytest-asyncio and the 23
# dependencies only they pulled in. No remaining version changed.
#
#   docker build -t selection-harness scripts/harness
#   docker run --rm --network none \
#     -v "$PWD:/repo:ro" -v "$HOME/.betting-agent-harness/frozen:/frozen" \
#     -e PYTHONPATH=/repo selection-harness \
#     python -m scripts.selection_harness run --day 2026-12-02 --frozen /frozen
#
# --network none is not optional: the replay must be unable to reach
# production even if a code path tried (the first replay did, via .env).
FROM python:3.11.18-slim-bookworm
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pins.txt /pins.txt
RUN pip install --no-cache-dir -r /pins.txt
WORKDIR /repo
