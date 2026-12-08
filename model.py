"""
model.py - The sleep stage "model" the demo web app uses.

DEMO VERSION: there is no trained model here. The sleep stages are MADE UP
from the amount of movement in each window (stillest windows = Deep, and so
on), only to show how the page will look and work. They are not real results.

The screening section compares the night with EXAMPLE healthy ranges that
are also made up for the demo (DEMO_REFERENCE below). They were not measured
on anyone.

The app calls one function: analyse(processed) -> the results payload
(built by sleepmon/report.py).
"""

import numpy as np

from sleepmon import report

# Always True in the demo: the page warns that the stages are made up.
IS_PLACEHOLDER = True

# Made-up example ranges for the screening section of the demo.
# "nights": 0 because these ranges come from no one's nights at all.
DEMO_REFERENCE = {
    "nights": 0,
    "ranges": {
        "sleep_efficiency_percent": {"low": 80.0, "high": 95.0},
        "awakenings_per_hour": {"low": 0.5, "high": 3.0},
        "restless_minutes_per_hour": {"low": 2.0, "high": 10.0},
    },
    "source": "made up for the demo, not measured",
}


def analyse(processed):
    """Run the whole demo analysis on one processed recording. Returns the payload dict."""
    return report.analyse(processed, _placeholder_proba, reference=DEMO_REFERENCE,
                          about={"is_placeholder": True, "version": "xyz"})


def _placeholder_proba(night):
    """FAKE likelihoods from movement ranking. This is the whole "model" of the demo.

    Made-up rule: stillest 25% = deep, next 35% = light, next 25% = REM, top 15% = awake.
    """
    out = np.full((len(night.x), 4), np.nan, dtype=np.float32)
    rows = np.flatnonzero(night.usable)
    if len(rows) == 0:
        return out
    energy = night.x[rows].sum(axis=(1, 2, 3))
    rank = energy.argsort().argsort() / max(len(rows) - 1, 1)
    stage = np.select([rank < 0.25, rank < 0.60, rank < 0.85], [2, 1, 3], default=0)
    confidence = np.random.default_rng(0).uniform(0.50, 0.99, size=len(rows))
    out[rows] = ((1 - confidence) / 3)[:, None]
    out[rows, stage] = confidence
    return out
