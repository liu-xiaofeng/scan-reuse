"""Synthetic participants for the demonstration, the examples and the tests."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Cohort:
    """Regional uptake of 4 visits that are 1 interval apart."""

    v1: np.ndarray  # (N, R)
    frames: np.ndarray  # (N, 4, R), 4 frames of V2 in the order of acquisition
    v3: np.ndarray  # (N, R)
    v4: np.ndarray  # (N, R)

    @property
    def static(self):
        """Static image of V2, the mean of its frames."""
        return self.frames.mean(1)


def cohort(participants=400, regions=16, seed=20):
    """Uptake changes at a constant rate in every region, and every visit and every frame adds
    random variation. An unusually high reading at V2 is therefore partly chance."""
    random = np.random.RandomState(seed)
    shape = (participants, regions)
    level = 1.3 + 0.15 * random.standard_normal(shape)
    rate = 0.03 * random.standard_normal(shape)
    visit = 0.03 * random.standard_normal((3, *shape))

    def noise(size, *axes):
        return size * random.standard_normal((participants, *axes, regions))

    v1 = level + visit[0] + noise(0.02)
    v3 = level + 2 * rate + visit[2] + noise(0.02)
    frames = (level + rate + visit[1])[:, None] + noise(0.04, 4)
    v4 = level + 3 * rate + noise(0.03) + noise(0.02)
    return Cohort(v1, frames, v3, v4)


def event_probability(values):
    """A forecast that is not fitted. The probability of an event is a logistic function of the
    deviation of a region from the mean of all regions, in the frames that the forecast receives."""
    deviation = values - values.mean(-1, keepdims=True)
    return 1 / (1 + np.exp(1.7 - 4 * deviation))
