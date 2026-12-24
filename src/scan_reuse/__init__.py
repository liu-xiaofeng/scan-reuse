"""Tests how much of the score of a longitudinal forecast rests on a scan that has been used before.

evaluate() gives 1 report for the forecasts of any model. The experiments behind it are exchange(),
overlap(), roles(), agreement() and visits().
"""

__version__ = "0.1.0"

from .bootstrap import interval
from .experiments import agreement, exchange, exchange_outcomes, overlap, roles, visits
from .measure import (
    CORTEX,
    PAIRS,
    REFERENCE,
    four_frames,
    frame_groups,
    pair_means,
    regional_values,
    static_difference,
)
from .report import evaluate
from .scores import auroc, calibration_intercept, rank_correlation, terms
from .tables import read_table, write_table

__all__ = [
    "CORTEX",
    "PAIRS",
    "REFERENCE",
    "agreement",
    "auroc",
    "calibration_intercept",
    "evaluate",
    "exchange",
    "exchange_outcomes",
    "four_frames",
    "frame_groups",
    "interval",
    "overlap",
    "pair_means",
    "rank_correlation",
    "read_table",
    "regional_values",
    "roles",
    "static_difference",
    "terms",
    "visits",
    "write_table",
]
