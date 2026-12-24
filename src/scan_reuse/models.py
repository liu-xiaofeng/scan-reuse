"""The regional models of the article, which need no images.

ChangeModel   forecasts the annualized log change of every region after V2 from V1 and V2
EventModel    is the regional logistic regression for the probability of an event, a rank among the
              largest changes after V2 in the direction opposite to that of the selection, from the
              frames of V2 alone

The people who are scored take no part in fitting.
"""

from dataclasses import dataclass

import numpy as np

from .measure import PAIRS, pair_means


def annualized_change(v2, v3, years):
    """Log change in percent per year from every measurement of V2, (N, M, R), to V3, (N, R)."""
    difference = np.log(v3)[:, None] - np.log(v2)
    return 100 * difference / np.asarray(years, float)[:, None, None]


def change_features(v1, v2, years, direction=1):
    """7 features of every region, (N, M, R, 7), from V1, (N, R), and M measurements of V2,
    (N, M, R). years, (N, 2), holds the intervals from V1 to V2 and from V2 to V3.

    The features are the log uptake at V2, the annualized log change since V1, the deviation of both
    from the mean of the regions, the rank of the change and the 2 intervals.
    """
    v1, v2, years = np.asarray(v1, float), np.asarray(v2, float), np.asarray(years, float)
    level = 100 * np.log(v2)
    prior = (level - 100 * np.log(v1)[:, None]) / years[:, 0][:, None, None]
    change = np.broadcast_to(np.asarray(direction), len(v1))[:, None, None] * (v2 - v1[:, None])
    rank = (change[..., None, :] > change[..., None]).sum(-1)
    first, second = (np.broadcast_to(y[:, None, None], level.shape) for y in years.T)
    deviation = [x - x.mean(-1, keepdims=True) for x in (level, prior)]
    return np.stack([level, deviation[0], prior, deviation[1], rank, first, second], -1)


class ChangeModel:
    """Ridge regression (kind="ridge") or gradient boosting (kind="boosting", needs scikit-learn)
    with the settings of the article, which fitted 1 model per tracer family."""

    def __init__(self, kind="ridge", penalty=10.0):
        if kind not in ("ridge", "boosting"):
            raise ValueError("kind must be ridge or boosting")
        self.kind, self.penalty = kind, penalty

    def fit(self, v1, v2, change, years, tracer, direction=1):
        """change, (N, M, R), is the annualized change after V2 that the model learns."""
        self.tracers = np.unique(tracer)
        x, y = self._matrix(v1, v2, years, tracer, direction), np.asarray(change, float).ravel()
        if self.kind == "boosting":
            from sklearn.ensemble import HistGradientBoostingRegressor

            size = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, l2_regularization=1.0)
            self.trees = HistGradientBoostingRegressor(random_state=0, **size).fit(x, y)
            return self
        self.mean, self.scale, self.intercept = x.mean(0), _scale(x), y.mean()
        z = (x - self.mean) / self.scale
        curvature = z.T @ z + self.penalty * np.eye(z.shape[1])
        self.coefficients = np.linalg.solve(curvature, z.T @ (y - self.intercept))
        return self

    def predict(self, v1, v2, years, tracer, direction=1):
        """Forecast of the annualized change for every measurement of V2, (N, M, R)."""
        x = self._matrix(v1, v2, years, tracer, direction)
        if self.kind == "boosting":
            return self.trees.predict(x).reshape(np.shape(v2))
        forecast = self.intercept + (x - self.mean) / self.scale @ self.coefficients
        return forecast.reshape(np.shape(v2))

    def _matrix(self, v1, v2, years, tracer, direction):
        features = change_features(v1, v2, years, direction)
        region = np.eye(features.shape[2])[None, None]
        return _table(features.shape[:3], features, region, _indicator(tracer, self.tracers))


@dataclass
class FrameGroups:
    """The measurements of V2 that EventModel uses, from V2a and V2b."""

    mean: np.ndarray  # (N, 2, R) mean uptake of the frames of a group
    spread: np.ndarray  # (N, 2, R) their sample standard deviation
    frames: np.ndarray  # (N,) number of frames of the examination, at least 4
    volume: np.ndarray  # (N, R) number of voxels of a region
    tracer: np.ndarray  # (N,)
    family: np.ndarray  # (N,) tracer family, such as tau, amyloid or FDG

    @classmethod
    def from_frames(cls, frames, volume, tracer, family):
        """From examinations with the same number of frames, (N, F, R)."""
        groups = [np.asarray(frames, float)[:, start::2] for start in (0, 1)]
        mean = np.stack([g.mean(1) for g in groups], 1)
        spread = np.stack([g.std(1, ddof=1) for g in groups], 1)
        number = np.full(len(mean), np.shape(frames)[1])
        return cls(mean, spread, number, np.asarray(volume), np.asarray(tracer), np.asarray(family))


class EventModel:
    """Logistic regression with an L2 penalty on standardized features and a free intercept."""

    def __init__(self, inverse_penalty=0.1):
        self.inverse_penalty = inverse_penalty

    def fit(self, groups, event):
        """event, (N, 2, R), is the outcome to learn for the forecast from each frame group."""
        self.tracers, self.families = np.unique(groups.tracer), np.unique(groups.family)
        x, y = self._matrix(groups), np.asarray(event, float).ravel()
        self.mean, self.scale = x.mean(0), _scale(x)
        z = np.column_stack([np.ones(len(x)), (x - self.mean) / self.scale])
        penalty = np.r_[0.0, np.ones(x.shape[1])]
        self.coefficients = np.zeros(z.shape[1])
        for _ in range(50):  # Newton steps
            p = _logistic(z @ self.coefficients)
            slope = self.inverse_penalty * (y - p) @ z - penalty * self.coefficients
            weighted = z * (self.inverse_penalty * p * (1 - p))[:, None]
            step = np.linalg.solve(weighted.T @ z + np.diag(penalty), slope)
            self.coefficients += step
            if np.abs(step).max() < 1e-9:
                return self
        raise RuntimeError("the regression did not converge")

    def predict(self, groups):
        """Probability of an event from each frame group, (N, 2, R)."""
        z = (self._matrix(groups) - self.mean) / self.scale
        p = _logistic(self.coefficients[0] + z @ self.coefficients[1:])
        return p.reshape(groups.mean.shape)

    def predict_pairs(self, frames, volume, tracer, family):
        """Probability from each of the 6 pairs of 4 frames, (N, 6, R), for the role experiment.

        A pair is entered as V2a and as V2b, and the 2 probabilities are averaged.
        """
        frames = np.asarray(frames, float)
        number, result = np.full(len(frames), 4), []
        for pair, mean in zip(PAIRS, pair_means(frames).swapaxes(0, 1)):
            spread = frames[:, list(pair)].std(1, ddof=1)
            mean, spread = (np.stack([x, x], 1) for x in (mean, spread))
            groups = FrameGroups(mean, spread, number, np.asarray(volume), tracer, family)
            result.append(self.predict(groups).mean(1))
        return np.stack(result, 1)

    def _matrix(self, groups):
        """1 row per region and frame group. Uptake and its dispersion within the group enter with
        their mean and standard deviation over the regions and with interactions."""
        shape = n, _, r = groups.mean.shape
        uptake = np.log(groups.mean)[..., None]
        dispersion = np.log(0.002 + groups.spread / groups.mean)[..., None]
        average = uptake.mean(2, keepdims=True)
        deviation = uptake - average
        tracer = _indicator(groups.tracer, self.tracers)
        family = _indicator(groups.family, self.families)
        region = np.eye(r)[None, None]
        frames = np.asarray(groups.frames)
        visible = np.stack([(frames + 1) // 2, frames // 2], 1)
        columns = [
            tracer,
            family,
            np.log(frames)[:, None, None, None],
            np.log(visible)[:, :, None, None],
            np.array([-1.0, 1.0])[None, :, None, None],  # V2a or V2b
            region,
            (family[..., None] * region[..., None, :]).reshape(n, 1, r, -1),
            np.log(groups.volume)[:, None, :, None],
            uptake,
            deviation,
            average,
            uptake.std(2, keepdims=True),
            uptake * family,
            deviation * family,
            average * family,
            deviation * region,
            dispersion,
            dispersion.mean(2, keepdims=True),
            dispersion.std(2, keepdims=True),
            dispersion * family,
        ]
        return _table(shape, *columns)


def _indicator(labels, categories):
    """1 column per category, (N, 1, 1, categories). An unknown label gives 0 in all of them."""
    return (np.asarray(labels)[:, None] == categories).astype(float)[:, None, None]


def _table(shape, *blocks):
    """Blocks that broadcast to (N, M, R, columns), as 1 matrix with 1 row per measured region."""
    blocks = [np.broadcast_to(b, (*shape, b.shape[-1])).reshape(-1, b.shape[-1]) for b in blocks]
    return np.column_stack(blocks)


def _scale(x):
    scale = x.std(0)
    return np.where(scale < 1e-9, 1.0, scale)


def _logistic(x):
    return 1 / (1 + np.exp(-x))
