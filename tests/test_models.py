"""The regional models against their defining equations and against scikit-learn."""

import importlib.util
import unittest

import numpy as np

import scan_reuse as sr
from scan_reuse.models import ChangeModel, EventModel, FrameGroups
from scan_reuse.models import annualized_change, change_features
from scan_reuse.synthetic import cohort

with_scikit_learn = unittest.skipUnless(importlib.util.find_spec("sklearn"), "needs scikit-learn")


class ChangeModels(unittest.TestCase):
    def setUp(self):
        data = cohort(60)
        self.v1, self.v2 = data.v1, sr.frame_groups(data.frames)
        self.tracer = np.where(np.arange(60) % 2, "tau", "amyloid")
        self.years = 1 + np.random.RandomState(1).uniform(size=(60, 2))
        self.change = annualized_change(self.v2, data.v3, self.years[:, 1])
        self.data = self.v1, self.v2, self.change, self.years, self.tracer

    def test_features(self):
        """1 participant with 2 regions, intervals of 2 years and 1 year."""
        x = change_features(np.exp([[0.0, 0.0]]), np.exp([[[0.1, 0.3]]]), [[2, 1]])[0, 0]
        np.testing.assert_allclose(x[0], [10, -10, 5, -5, 1, 2, 1])
        np.testing.assert_allclose(x[1], [30, 10, 15, 5, 0, 2, 1])

    def test_ridge(self):
        """The penalized squared error has a slope of 0 at the coefficients."""
        model = ChangeModel(penalty=10).fit(*self.data)
        z = (model._matrix(self.v1, self.v2, self.years, self.tracer, 1) - model.mean) / model.scale
        error = self.change.ravel() - model.predict(*self.data[:2], *self.data[3:]).ravel()
        np.testing.assert_allclose(z.T @ error, 10 * model.coefficients, atol=1e-6)
        self.assertAlmostEqual(error.mean(), 0)

    @with_scikit_learn
    def test_boosting(self):
        forecast = ChangeModel("boosting").fit(*self.data).predict(*self.data[:2], *self.data[3:])
        self.assertEqual(forecast.shape, self.change.shape)
        self.assertGreater(np.corrcoef(forecast.ravel(), self.change.ravel())[0, 1], 0.5)


class EventModels(unittest.TestCase):
    def setUp(self):
        data = cohort(60)
        self.frames, self.volume = data.frames, 1000 + np.arange(60 * 16.0).reshape(60, 16)
        self.labels = np.where(np.arange(60) % 2, "tau", "amyloid"), np.full(60, "all")
        self.groups = FrameGroups.from_frames(self.frames, self.volume, *self.labels)
        v2 = sr.frame_groups(data.frames)
        self.event = sr.experiments.leading(v2, data.v3)[:, ::-1]
        self.model = EventModel().fit(self.groups, self.event)

    def standardized(self):
        return (self.model._matrix(self.groups) - self.model.mean) / self.model.scale

    def test_slope(self):
        """The penalized likelihood has a slope of 0 at the coefficients."""
        error = (self.event - self.model.predict(self.groups)).ravel()
        slope = 0.1 * error @ self.standardized()
        np.testing.assert_allclose(slope, self.model.coefficients[1:], atol=1e-7)
        self.assertAlmostEqual(error.sum(), 0)

    @with_scikit_learn
    def test_against_scikit_learn(self):
        from sklearn.linear_model import LogisticRegression

        z = self.standardized()
        reference = LogisticRegression(C=0.1, tol=1e-10, max_iter=5000).fit(z, self.event.ravel())
        expected = reference.predict_proba(z)[:, 1]
        np.testing.assert_allclose(self.model.predict(self.groups).ravel(), expected, atol=1e-5)

    def test_pairs_of_frames(self):
        """A pair has the mean probability of the pair as V2a and of the pair as V2b."""
        exchanged = FrameGroups.from_frames(self.frames[:, [1, 0, 3, 2]], self.volume, *self.labels)
        first, second = self.model.predict(self.groups), self.model.predict(exchanged)
        pairs = self.model.predict_pairs(self.frames, self.volume, *self.labels)
        for pair, group in (((0, 2), 0), ((1, 3), 1)):
            expected = (first[:, group] + second[:, 1 - group]) / 2
            np.testing.assert_allclose(pairs[:, sr.PAIRS.index(pair)], expected)


if __name__ == "__main__":
    unittest.main()
