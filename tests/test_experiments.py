"""The experiments against explicit loops and against cases that can be checked by hand."""

import unittest

import numpy as np

import scan_reuse as sr
from scan_reuse.experiments import largest


def top(change, k=3):
    """The k largest positive regions as a set, found by sorting."""
    positive = [region for region in range(len(change)) if change[region] > 0]
    return set(sorted(positive, key=lambda region: (-change[region], region))[:k])


class RandomParticipants(unittest.TestCase):
    """30 participants with random values and forecasts, and with both directions of selection."""

    def setUp(self):
        random = np.random.RandomState(7)
        self.v1, self.v3, self.v4 = random.normal(size=(3, 30, 16))
        self.v2, self.frames = random.normal(size=(30, 2, 16)), random.normal(size=(30, 4, 16))
        self.p, self.pairs = random.uniform(size=(30, 2, 16)), random.uniform(size=(30, 6, 16))
        self.direction = np.where(np.arange(30) % 3, 1, -1)

    def test_exchange(self):
        static = self.v2.mean(1) + 0.1
        r = sr.exchange(self.v1, self.v2, self.v3, self.p, self.direction, static=static)
        for i, sign in enumerate(self.direction):
            events = {"disjoint": [], "static": [], "shared": []}
            losses = {name: [] for name in events}
            for group in (0, 1):
                starts = (self.v2[i, 1 - group], static[i], self.v2[i, group])
                for region in top(sign * (self.v2[i, group] - self.v1[i])):
                    for name, start in zip(events, starts):
                        event = region in top(sign * (start - self.v3[i]))
                        events[name].append(event)
                        losses[name].append((self.p[i, group, region] - event) ** 2)
            self.assertEqual(r["selected"][i], len(events["shared"]))
            for name in events:
                self.assertAlmostEqual(r["event_" + name][i], np.mean(events[name]))
                self.assertAlmostEqual(r["loss_" + name][i], np.mean(losses[name]))

    def test_roles(self):
        r = sr.roles(self.v1, self.frames, self.v3, self.pairs, self.direction)
        for i, sign in enumerate(self.direction):
            selected = [top(sign * (frame - self.v1[i])) for frame in self.frames[i]]
            events = [top(sign * (frame - self.v3[i])) for frame in self.frames[i]]
            losses = {"disjoint": [], "predictor": [], "selector": []}
            for number, pair in enumerate(sr.PAIRS):
                a, b = set(range(4)) - set(pair)
                for selector, remaining in ((a, b), (b, a)):
                    for region in selected[selector]:
                        p = self.pairs[i, number, region]
                        loss = [(p - (region in event)) ** 2 for event in events]
                        losses["disjoint"].append(loss[remaining])
                        losses["predictor"].append((loss[pair[0]] + loss[pair[1]]) / 2)
                        losses["selector"].append(loss[selector])
            for name in losses:
                self.assertAlmostEqual(r["loss_" + name][i], np.mean(losses[name]))
        # The predictor and the remaining frames play the same part over all assignments.
        np.testing.assert_allclose(r["event_predictor"], r["event_disjoint"], atol=1e-12)

    def test_overlap(self):
        r = sr.overlap(self.v1, self.frames, self.v3, self.direction)
        for i, sign in enumerate(self.direction):
            means = [self.frames[i, list(pair)].mean(0) for pair in sr.PAIRS]
            events = [top(sign * (mean - self.v3[i])) for mean in means]
            for shared in range(3):
                found = []
                for pair, mean in zip(sr.PAIRS, means):
                    same = [e for e, q in zip(events, sr.PAIRS) if len({*pair, *q}) == 4 - shared]
                    for region in top(sign * (mean - self.v1[i])):
                        found.append(np.mean([region in event for event in same]))
                self.assertAlmostEqual(r[i, shared], np.mean(found))

    def test_visits(self):
        v1, v2, v3, v4 = (np.exp(x) for x in (self.v1, self.v2[:, 0], self.v3, self.v4))
        r = sr.visits(v1, v2, v3, v4, forecast=np.log(v3 / v2), direction=self.direction)
        for i, sign in enumerate(self.direction):
            selected = top(sign * (v2[i] - v1[i]))
            for name, start, end in (("adjacent", v2, v3), ("separate", v3, v4)):
                found = selected & top(sign * (start[i] - end[i]))
                self.assertAlmostEqual(r["event_" + name][i], len(found) / len(selected))
        np.testing.assert_allclose(r["agreement_adjacent"], 1)

    def test_symmetry(self):
        r = sr.exchange(self.v1, self.v2, self.v3, self.p)
        renamed = sr.exchange(self.v1, self.v2[:, ::-1], self.v3, self.p[:, ::-1])
        reversed_sign = sr.exchange(-self.v1, -self.v2, -self.v3, self.p, direction=-1)
        for key in r:
            np.testing.assert_allclose(r[key], renamed[key], atol=1e-12)
            np.testing.assert_allclose(r[key], reversed_sign[key], atol=1e-12)

    def test_without_selected_region(self):
        r = sr.exchange(self.v1 + 50, self.v2, self.v3, self.p)
        self.assertTrue((r["selected"] == 0).all() and np.isnan(r["loss_shared"]).all())

    def test_invalid_input(self):
        for probability in (np.nan, -0.1, 1.1):
            with self.assertRaises(ValueError):
                sr.exchange(self.v1, self.v2, self.v3, np.full_like(self.p, probability))
        with self.assertRaises(ValueError):
            sr.exchange(self.v1, self.v2, self.v3, direction=2)
        with self.assertRaises(ValueError):
            sr.exchange(self.v1, self.frames, self.v3)
        with self.assertRaises(ValueError):
            sr.agreement(self.v2, self.v3, self.p)  # negative uptake has no logarithm


class HandCalculation(unittest.TestCase):
    def test_exchange(self):
        """Region 1 is high in V2a and region 2 in V2b, so every event depends on the frames."""
        v2 = np.array([[[3.0, 0.0], [0.0, 3.0]]])
        r = sr.exchange([[1.0, 1.0]], v2, [[1.0, 1.0]], np.full(v2.shape, 0.2), k=1)
        self.assertEqual((r["event_shared"][0], r["event_disjoint"][0]), (1, 0))
        self.assertAlmostEqual(r["loss_shared"][0] - r["loss_disjoint"][0], 0.8**2 - 0.2**2)
        self.assertAlmostEqual(r["loss_all_shared"][0], r["loss_all_disjoint"][0])

    def test_agreement(self):
        v2 = np.array([[[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]])
        r = sr.agreement(v2, [[2.0, 2.0, 2.0]], forecast=-v2)
        self.assertAlmostEqual(r["shared"][0], 1)
        self.assertAlmostEqual(r["disjoint"][0], -1)

    def test_largest(self):
        self.assertEqual(largest([0.3, 0, 0.3, -0.5], 1).tolist(), [True, False, False, False])
        self.assertEqual(largest([0.3, 0, 0.3, -0.5], 3).tolist(), [True, False, True, False])


if __name__ == "__main__":
    unittest.main()
