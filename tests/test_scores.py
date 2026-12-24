"""Scores and bootstrap against their definitions."""

import unittest

import numpy as np

import scan_reuse as sr
from scan_reuse.bootstrap import resample
from scan_reuse.experiments import exchange_outcomes


class Scores(unittest.TestCase):
    def setUp(self):
        random = np.random.RandomState(3)
        self.p = random.uniform(size=40).round(1)  # with ties
        self.y = random.uniform(size=40) < self.p / 2 + 0.2
        self.w = random.uniform(size=40)

    def test_terms(self):
        """The 2nd term is -2 times the covariance of probability and change in label."""
        random = np.random.RandomState(4)
        v1, v3 = random.normal(size=(2, 30, 16))
        v2, p = random.normal(size=(30, 2, 16)), random.uniform(size=(30, 2, 16))
        selected, event = exchange_outcomes(v1, v2, v3)
        change = event["shared"].astype(float) - event["disjoint"]
        weight = selected / selected.sum((1, 2), keepdims=True) / len(selected)
        mean, rise = (weight * p).sum(), (weight * change).sum()
        covariance = (weight * (p - mean) * (change - rise)).sum()

        r = {key: values.mean() for key, values in sr.exchange(v1, v2, v3, p).items()}
        events = r["event_shared"] - r["event_disjoint"]
        found = sr.terms(r["probability"], events, r["loss_shared"] - r["loss_disjoint"])
        np.testing.assert_allclose(found, [(1 - 2 * mean) * rise, -2 * covariance], atol=1e-12)

    def test_auroc(self):
        """The share of pairs of an event and a nonevent that the forecast orders correctly."""
        above = self.p[self.y][:, None] - self.p[~self.y]
        pairs = self.w[self.y][:, None] * self.w[~self.y]
        expected = (pairs * ((above > 0) + 0.5 * (above == 0))).sum() / pairs.sum()
        self.assertAlmostEqual(float(sr.auroc(self.p, self.y, self.w)), expected)

    def test_calibration_intercept(self):
        """Adding the intercept to the log odds matches the event frequency, even if p is 0 or 1."""
        for p in (self.p, np.full(40, 1e-9), np.where(self.y, 0.0, 1.0)):
            constant = sr.calibration_intercept(p, self.y, self.w)
            p = np.clip(p, 1e-12, 1 - 1e-12)
            fitted = 1 / (1 + (1 - p) / p * np.exp(-constant))
            self.assertAlmostEqual((self.w * fitted).sum(), (self.w * self.y).sum(), places=6)

    def test_undefined(self):
        weights = np.stack([self.w, self.w * self.y])  # only events in the 2nd draw
        for score in (sr.auroc, sr.calibration_intercept):
            values = score(self.p, self.y, weights)
            self.assertEqual(np.isfinite(values).tolist(), [True, False])
        self.assertTrue(np.isnan(sr.rank_correlation([1, 1, 1], [1, 2, 3])))

    def test_rank_correlation(self):
        self.assertAlmostEqual(float(sr.rank_correlation([1, 2, 30], [5, 6, 7])), 1)
        # Ranks 0, 1.5, 1.5, 3 and 0, 1, 2, 3
        self.assertAlmostEqual(float(sr.rank_correlation([1, 2, 2, 3], [1, 2, 3, 4])), np.sqrt(0.9))


class Bootstrap(unittest.TestCase):
    def test_strata(self):
        """Every draw keeps the number of participants of every stratum."""
        strata = np.array(["a"] * 5 + ["b"] * 3)
        weights = resample(strata, draws=50)
        self.assertTrue((weights[0] == 1).all())
        self.assertTrue((weights[:, :5].sum(1) == 5).all() and (weights[:, 5:].sum(1) == 3).all())

    def test_interval(self):
        values = np.random.RandomState(5).normal(size=400)
        estimate, lower, upper = sr.interval(values)
        self.assertAlmostEqual(estimate, values.mean())
        self.assertAlmostEqual(upper - lower, 2 * 1.96 * values.std() / 20, delta=0.01)
        with self.assertRaises(ValueError):
            sr.interval([1.0, np.nan])

    def test_rows_of_a_participant_stay_together(self):
        values = np.random.RandomState(6).normal(size=50)
        rows = np.repeat(np.arange(50), 3)
        together = sr.interval(values[rows], participant=rows)
        np.testing.assert_allclose(together, sr.interval(values), atol=1e-12)

    def test_function_of_means(self):
        values = np.random.RandomState(8).uniform(1, 2, size=(60, 2))
        estimate, lower, upper = sr.interval(values, function=lambda means: means[0] / means[1])
        self.assertAlmostEqual(estimate, values[:, 0].mean() / values[:, 1].mean())
        self.assertTrue(lower < estimate < upper)


if __name__ == "__main__":
    unittest.main()
