"""Bootstrap of participants. All regions, visits and assignments of a participant stay together."""

import numpy as np


def resample(strata=None, participants=None, draws=5000, seed=1):
    """Weights of the participants, (draws + 1, participants).

    Row 0 holds only 1s and gives the estimate. Every other row counts how often each participant
    enters a draw with replacement within the strata, such as study and tracer. The legacy generator
    of NumPy keeps the draws identical in all versions.
    """
    strata = np.zeros(participants, int) if strata is None else np.asarray(strata)
    random = np.random.RandomState(seed)
    weights = np.ones((draws + 1, len(strata)))
    for stratum in np.unique(strata):
        members = np.flatnonzero(strata == stratum)
        share = np.full(len(members), 1 / len(members))
        weights[1:, members] = random.multinomial(len(members), share, size=draws)
    return weights


def summary(replicates):
    """Estimate (row 0) with the 2.5th and the 97.5th percentile of the draws (all other rows)."""
    lower, upper = np.quantile(replicates[1:], (0.025, 0.975))
    return float(replicates[0]), float(lower), float(upper)


def interval(values, strata=None, participant=None, function=None, draws=5000, seed=1):
    """Mean with its 95% bootstrap interval, as (estimate, lower, upper).

    values       (N,) or (N, K), 1 row per participant
    strata       (N,), participants are resampled within strata
    participant  (N,), for data with several rows per participant, which then stay together
    function     turns the K column means into 1 number, recalculated in every draw
    """
    values = np.asarray(values, float)
    values = values[:, None] if values.ndim == 1 else values
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("values must be finite, leave out participants without a selected region")
    size = np.ones(len(values))
    strata = np.zeros(len(values), int) if strata is None else np.asarray(strata)
    if participant is not None:
        _, first, row = np.unique(participant, return_index=True, return_inverse=True)
        size, strata = np.bincount(row).astype(float), strata[first]
        values = np.stack([np.bincount(row, column) for column in values.T], 1)
    weights = resample(strata, draws=draws, seed=seed)
    means = (weights @ values).T / (weights @ size)
    return summary(means[0] if function is None else function(means))
