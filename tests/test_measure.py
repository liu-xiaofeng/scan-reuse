"""Regional values and groups of frames from small arrays."""

import unittest

import numpy as np

import scan_reuse as sr


class Measure(unittest.TestCase):
    def setUp(self):
        """Regions of 2 voxels (label 5) and 1 voxel (label 7), and 4 reference voxels."""
        self.labels = np.array([[[5, 5, 7, 0]], [[8, 8, 9, 9]]])
        self.static = np.array([[[4.0, 8.0, 9.0, 50.0]], [[1.0, 2.0, 3.0, 6.0]]])

    def test_regional_values(self):
        frames = [self.static, 10 * self.static]
        static, values = sr.regional_values(self.static, frames, self.labels, [5, 7], [8, 9])
        np.testing.assert_allclose(static, [6 / 3, 9 / 3])
        np.testing.assert_allclose(values, [static, static])  # the scale of an image cancels
        self.assertAlmostEqual(sr.static_difference(static, values * [[1.02], [1.04]]), 0.03)

    def test_hottest_half(self):
        """The voxels are chosen once, on the static image."""
        frame = self.static[:, :, ::-1]
        static, values = sr.regional_values(
            self.static, [frame], self.labels, [5, 7], [8, 9], hottest_half=True
        )
        np.testing.assert_allclose(static, [6 / 4.5, 9 / 4.5])
        np.testing.assert_allclose(values, [[(50 + 9) / 2 / 1.5, 8 / 1.5]])

    def test_invalid_images(self):
        with self.assertRaises(ValueError):
            sr.regional_values(self.static[:1], [], self.labels, [5], [8])
        with self.assertRaises(ValueError):
            sr.regional_values(self.static, [], self.labels, [6], [8])

    def test_frames(self):
        frames = np.arange(5.0)[:, None] * [1, 10]
        np.testing.assert_allclose(sr.frame_groups(frames), [[2, 20], [2, 20]])
        np.testing.assert_allclose(sr.frame_groups(frames[:4]), [[1, 10], [2, 20]])
        np.testing.assert_allclose(sr.four_frames(np.arange(6.0)[:, None])[:, 0], [0, 2, 3, 5])
        np.testing.assert_allclose(sr.pair_means(frames[:4])[:, 0], [0.5, 1, 1.5, 1.5, 2, 2.5])
        for function, number in ((sr.frame_groups, 1), (sr.four_frames, 3), (sr.pair_means, 5)):
            with self.assertRaises(ValueError):
                function(np.ones((number, 2)))


if __name__ == "__main__":
    unittest.main()
