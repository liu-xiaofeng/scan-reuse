"""From the images of 1 examination to regional values and groups of frames."""

from itertools import combinations

import numpy as np

# The 6 pairs of 4 frames, in the order of every array that holds 1 entry per pair.
PAIRS = tuple(combinations(range(4), 2))

# Labels of the article in segmentations by FastSurfer or FreeSurfer. The 16 regions are, first left
# and then right, the fusiform, inferior parietal, lateral occipital, middle temporal, posterior
# cingulate, precuneus, superior parietal and superior temporal cortex.
CORTEX = tuple(side + n for side in (1000, 2000) for n in (7, 8, 11, 15, 23, 25, 29, 30))
REFERENCE = {"tau": (8, 47), "amyloid": (7, 8, 46, 47), "FDG": (8, 16, 47)}


def regional_values(static, frames, labels, regions, reference, hottest_half=False):
    """Uptake ratios of the regions in the static image, (R,), and in every frame, (F, R).

    static        static image of the examination, a 3D array
    frames        single frames of the same acquisition, in the order of acquisition
    labels        segmentation on the grid of the images
    regions       R labels of the regions
    reference     labels of the reference region
    hottest_half  use the half of the reference voxels with the highest uptake on the static
                  image (the rule for FDG in the article)

    Regions and reference voxels are defined once for the examination. Every image is divided by
    its own mean over the reference voxels.
    """
    static, labels = np.asarray(static, float), np.asarray(labels)
    frames = [np.asarray(frame, float) for frame in frames]
    if any(image.shape != labels.shape for image in (static, *frames)):
        raise ValueError("static image, frames and labels must lie on the same grid")
    voxels = [labels == region for region in regions]
    background = np.isin(labels, reference)
    if not background.any() or not all(v.any() for v in voxels):
        raise ValueError("a region or the reference region has no voxels")
    if hottest_half:
        background[background] = static[background] >= np.median(static[background])

    def ratios(image):
        return np.array([image[v].mean() for v in voxels]) / image[background].mean()

    return ratios(static), np.array([ratios(frame) for frame in frames])


def static_difference(static, frames):
    """Median over the regions of the relative difference between the mean of the frames and the
    static image. The article used an examination if this difference was at most 0.02."""
    static, frames = np.asarray(static, float), np.asarray(frames, float)
    return np.median(np.abs(frames.mean(-2) / static - 1), axis=-1)


def frame_groups(frames):
    """The 2 alternating groups of frames, V2a (positions 1, 3, ...) and V2b (positions 2, 4, ...).

    frames has the shape (..., F, R) in the order of acquisition. The result, (..., 2, R), holds the
    mean of each group.
    """
    frames = np.asarray(frames, float)
    if frames.ndim < 2 or frames.shape[-2] < 2:
        raise ValueError("expected frames of the shape (..., F, R) with at least 2 frames")
    return np.stack([frames[..., 0::2, :].mean(-2), frames[..., 1::2, :].mean(-2)], -2)


def four_frames(frames):
    """4 frames at equally spaced positions, with the first and the last, (..., 4, R)."""
    frames = np.asarray(frames, float)
    if frames.ndim < 2 or frames.shape[-2] < 4:
        raise ValueError("expected frames of the shape (..., F, R) with at least 4 frames")
    return frames[..., np.rint(np.linspace(0, frames.shape[-2] - 1, 4)).astype(int), :]


def pair_means(frames):
    """Means of the 6 pairs of 4 frames, (..., 6, R), in the order of PAIRS."""
    frames = np.asarray(frames, float)
    if frames.ndim < 2 or frames.shape[-2] != 4:
        raise ValueError("expected 4 frames, of the shape (..., 4, R)")
    return np.stack([frames[..., list(pair), :].mean(-2) for pair in PAIRS], -2)
