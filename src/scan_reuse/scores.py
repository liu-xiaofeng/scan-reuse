"""Scores of a forecast. A weight has the entries on its last axis and may have draws before it."""

import numpy as np


def terms(probability, event_change, loss_change):
    """The 2 terms of a change in mean Brier loss when the labels change and the forecasts do not.

    The arguments are the means of the forecast probability, of the change in event frequency and of
    the change in loss. The first term, (1 - 2 p) dE, is the change for a constant forecast equal to
    the mean probability. The second is -2 times the covariance of probability and change in label.
    """
    first = (1 - 2 * probability) * event_change
    return first, loss_change - first


def rank_correlation(x, y):
    """Spearman correlation along the last axis. Ties get their mean rank, constants give NaN."""
    x, y = _centered_ranks(x), _centered_ranks(y)
    return ratio((x * y).sum(-1), np.sqrt((x**2).sum(-1) * (y**2).sum(-1)))


def auroc(probability, event, weight):
    """Area under the receiver operating characteristic curve of weighted entries. Ties count 0.5.
    NaN if no entry or every entry is an event."""
    p, y, w = (np.asarray(x, float) for x in (probability, event, weight))
    order = np.argsort(p, kind="stable")
    start = np.flatnonzero(np.r_[True, np.diff(p[order]) > 0])  # start of every distinct value
    positive = np.add.reduceat(w[..., order] * y[order], start, axis=-1)
    negative = np.add.reduceat(w[..., order] * (1 - y[order]), start, axis=-1)
    below = np.cumsum(negative, axis=-1) - 0.5 * negative
    return ratio((positive * below).sum(-1), positive.sum(-1) * negative.sum(-1))


def calibration_intercept(probability, event, weight, tolerance=1e-10):
    """Constant that has to be added to the log odds of a forecast to match the event frequency.

    0 means that mean probability and event frequency agree. Positive values mean that the forecast
    probabilities are too low. NaN if no entry or every entry is an event.
    """
    p = np.clip(np.asarray(probability, float), 1e-12, 1 - 1e-12)
    y, w = np.asarray(event, float), np.asarray(weight, float)
    log_odds, events, total = np.log(p) - np.log1p(-p), (w * y).sum(-1), w.sum(-1)
    odds = ratio(events, total - events)
    goal = np.log(np.where(odds > 0, odds, np.nan))
    lower, upper = goal - log_odds.max(), goal - log_odds.min()  # the constant lies between them
    constant = np.clip(0, lower, upper)
    for _ in range(100):
        fitted = 1 / (1 + np.exp(-(log_odds + constant[..., None])))
        excess = events - (w * fitted).sum(-1)
        if not (np.abs(excess) > tolerance * total).any():
            return constant
        lower = np.where(excess > 0, constant, lower)
        upper = np.where(excess > 0, upper, constant)
        newton = constant + ratio(excess, (w * fitted * (1 - fitted)).sum(-1))
        inside = (newton >= lower) & (newton <= upper)
        constant = np.where(inside, newton, (lower + upper) / 2)
    raise RuntimeError("the calibration intercept did not converge")


def ratio(numerator, denominator):
    """Quotient of 2 arrays of the same shape, NaN where the denominator is 0."""
    numerator, denominator = np.asarray(numerator, float), np.asarray(denominator, float)
    undefined = np.full(denominator.shape, np.nan)
    return np.divide(numerator, denominator, out=undefined, where=denominator != 0)


def _centered_ranks(x):
    x = np.asarray(x, float)
    lower = (x[..., None] > x[..., None, :]).sum(-1)
    equal = (x[..., None] == x[..., None, :]).sum(-1)
    rank = lower + (equal - 1) / 2
    return rank - rank.mean(-1, keepdims=True)
