"""The experiments. Forecasts and selected regions stay the same, and only the measurement that
starts the outcome interval is exchanged.

Shapes, for N participants and R regions in the same order at every visit

    v1, v3, v4  (N, R)     regional values of the visits V1, V3 and V4
    v2          (N, 2, R)  V2 measured from 2 groups of frames, V2a and V2b
    frames      (N, 4, R)  4 single frames of V2
    static      (N, R)     static image of V2
    direction   1 number or (N,)  +1 selects the largest increases and counts later decreases,
                -1 selects the largest decreases and counts later increases

In every ranking up to k regions qualify, and only changes in the stated direction count. An event
is an apparent reversal, a rank among the k largest changes after V2 in the direction opposite to
that of the selection. Functions return a dictionary with 1 value per participant, averaged over the
selected regions of all assignments. A participant without a selected region receives NaN.
"""

from itertools import permutations

import numpy as np

from .measure import PAIRS, pair_means
from .scores import rank_correlation, ratio


def largest(change, k=3):
    """True for the k largest positive entries along the last axis. Ties follow the region order."""
    change = np.asarray(change, float)
    if not 1 <= k <= change.shape[-1]:
        raise ValueError("k must lie between 1 and the number of regions")
    if not np.isfinite(change).all():
        raise ValueError("regional values must be finite")
    order = np.argsort(-change, axis=-1, kind="stable")[..., :k]
    mask = np.zeros(change.shape, bool)
    np.put_along_axis(mask, order, True, axis=-1)
    return mask & (change > 0)


def leading(v2, other, direction=1, k=3):
    """Regions in which V2 lies furthest above another visit, for M measurements of V2, (N, M, R).

    With V1 as the other visit these are the selected regions, which increased most from V1 to V2.
    With V3 they are the events, the regions that decrease most from V2 to V3. V2 enters both, and
    this is the coupling that the experiments measure. A direction of -1 reverses the signs.
    """
    v2, other = np.asarray(v2, float), np.asarray(other, float)
    if other.ndim != 2 or v2.ndim != 3 or v2[:, 0].shape != other.shape:
        raise ValueError("expected V2 of the shape (N, M, R) and another visit of the shape (N, R)")
    sign = np.broadcast_to(np.asarray(direction), (len(other),))
    if not np.isin(sign, (-1, 1)).all():
        raise ValueError("direction must be 1 or -1")
    return largest(sign[:, None, None] * (v2 - other[:, None]), k)


def exchange_outcomes(v1, v2, v3, direction=1, k=3, static=None):
    """Selected regions, (N, 2, R), and the outcomes that score them, each (N, 2, R).

    Axis 1 is the frame group that selects the regions and supplies the forecast. The outcome starts
    from the other group (disjoint), from the static image (static) or from the same group (shared).
    """
    _expect_measurements(v2, 2)
    selected = leading(v2, v1, direction, k)
    shared = leading(v2, v3, direction, k)
    outcomes = {"disjoint": shared[:, ::-1]}
    if static is not None:
        event = leading(np.asarray(static, float)[:, None], v3, direction, k)
        outcomes["static"] = np.repeat(event, 2, axis=1)
    return selected, outcomes | {"shared": shared}


def exchange(v1, v2, v3, probability=None, direction=1, k=3, static=None):
    """Frame exchange with 2 groups of frames.

    probability, (N, 2, R), is the forecast probability of an event from each frame group. Keys of
    the result: selected, probability, and event_, loss_ and loss_all_ with the suffixes disjoint,
    static (if a static image is given) and shared. loss_all_ averages over all regions. Losses are
    Brier losses.
    """
    selected, outcomes = exchange_outcomes(v1, v2, v3, direction, k, static)
    result = {"selected": selected.sum((1, 2))}
    for name, event in outcomes.items():
        result["event_" + name] = _average(event, selected)
    if probability is not None:
        p = as_probability(probability, selected.shape)
        result["probability"] = _average(p, selected)
        for name, event in outcomes.items():
            result["loss_" + name] = _average((p - event) ** 2, selected)
            result["loss_all_" + name] = ((p - event) ** 2).mean((1, 2))
    return result


def overlap(v1, frames, v3, direction=1, k=3):
    """Event frequency, (N, 3), when the pair of frames that starts the outcome shares 0, 1 or 2
    frames with the pair that selects the regions."""
    pairs = pair_means(frames)
    selected, event = leading(pairs, v1, direction, k), leading(pairs, v3, direction, k)
    shared = np.array([[len(set(a) & set(b)) for b in PAIRS] for a in PAIRS])
    columns = []
    for number in range(3):
        partners = np.array([np.flatnonzero(row == number) for row in shared])
        columns.append(_average(event[:, partners].mean(2), selected))
    return np.stack(columns, 1)


def roles(v1, frames, v3, probability, direction=1, k=3):
    """Role experiment with 4 frames of V2, over all 12 assignments.

    2 frames supply the model input, 1 selects the regions and 1 remains. probability, (N, 6, R),
    comes from the 6 pairs of frames in the order of PAIRS. The outcome starts from the remaining
    frame (disjoint), from each frame of the model input in turn (predictor) or from the selecting
    frame (selector). Keys of the result: selected, probability, and event_ and loss_ with the
    suffixes disjoint, predictor and selector.
    """
    _expect_measurements(frames, 4)
    chosen, event = leading(frames, v1, direction, k), leading(frames, v3, direction, k)
    p = as_probability(probability, (len(event), len(PAIRS), event.shape[2]))
    selected, forecast = [], []
    events = {"disjoint": [], "predictor": [], "selector": []}
    losses = {name: [] for name in events}
    for pair, inputs in enumerate(PAIRS):
        for selector, remaining in permutations(set(range(4)) - set(inputs)):
            selected.append(chosen[:, selector])
            forecast.append(p[:, pair])
            starts = {"disjoint": [remaining], "predictor": list(inputs), "selector": [selector]}
            for name, start in starts.items():
                events[name].append(event[:, start].mean(1))
                losses[name].append(((p[:, [pair]] - event[:, start]) ** 2).mean(1))
    selected = np.stack(selected, 1)
    result = {
        "selected": selected.sum((1, 2)),
        "probability": _average(np.stack(forecast, 1), selected),
    }
    for name in events:
        result["event_" + name] = _average(np.stack(events[name], 1), selected)
        result["loss_" + name] = _average(np.stack(losses[name], 1), selected)
    return result


def agreement(v2, v3, forecast, static=None):
    """Rank correlation across regions between a forecast of the change from V2 to V3 and the change
    measured from the frames that the forecast has received (shared) or from the others (disjoint).

    forecast, (N, 2, R), comes from V1 and each frame group, on any scale. The change is measured in
    log uptake, so uptake must be positive. All regions count, and none is selected.
    """
    _expect_measurements(v2, 2)
    v2, v3 = log_uptake(v2), log_uptake(v3)
    change = v3[:, None] - v2
    result = {"disjoint": rank_correlation(forecast, change[:, ::-1]).mean(1)}
    if static is not None:
        change_static = (v3 - log_uptake(static))[:, None]
        result["static"] = rank_correlation(forecast, change_static).mean(1)
    return result | {"shared": rank_correlation(forecast, change).mean(1)}


def visits(v1, v2, v3, v4, forecast=None, direction=1, k=3):
    """Comparison across examinations. Every row is 1 window of 4 successive visits, all (N, R).

    Regions are selected by the change from V1 to V2. The outcome is measured from V2 to V3
    (adjacent), which shares V2 with the selection, or from V3 to V4 (separate), which shares no
    examination with it. With a forecast, (N, R), of the change after V2, the result also holds its
    rank correlation across all regions with both outcomes.
    """
    start, later = np.asarray(v2, float)[:, None], np.asarray(v3, float)[:, None]
    selected = leading(start, v1, direction, k)
    result = {
        "selected": selected.sum((1, 2)),
        "event_adjacent": _average(leading(start, v3, direction, k), selected),
        "event_separate": _average(leading(later, v4, direction, k), selected),
    }
    if forecast is not None:
        v2, v3, v4 = log_uptake(v2), log_uptake(v3), log_uptake(v4)
        result["agreement_adjacent"] = rank_correlation(forecast, v3 - v2)
        result["agreement_separate"] = rank_correlation(forecast, v4 - v3)
    return result


def as_probability(probability, shape):
    """Checks a forecast probability and returns it as an array."""
    p = np.asarray(probability, float)
    if p.shape != shape or not ((p >= 0) & (p <= 1)).all():
        raise ValueError(f"expected probabilities of the shape {shape}")
    return p


def log_uptake(values):
    """Natural logarithm of regional uptake, which must be positive."""
    values = np.asarray(values, float)
    if not (values > 0).all():
        raise ValueError("uptake must be positive to form a log change")
    return np.log(values)


def _expect_measurements(values, number):
    if np.ndim(values) != 3 or np.shape(values)[1] != number:
        raise ValueError(f"expected {number} measurements of V2, of the shape (N, {number}, R)")


def _average(values, selected):
    """Mean over the selected entries of every participant, NaN if there are none."""
    return ratio((values * selected).sum((1, 2)), selected.sum((1, 2)))
