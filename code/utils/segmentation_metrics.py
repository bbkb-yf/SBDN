"""Voxel-space metric policy: undefined empty-mask distances get the volume diagonal."""
import numpy as np
from medpy import metric


def volume_diagonal(shape):
    """Largest Euclidean distance between voxel centers, without physical spacing."""
    if not shape or any(size < 1 for size in shape):
        raise ValueError('A nonempty volume shape is required')
    return float(np.sqrt(sum((size - 1) ** 2 for size in shape)))


def binary_metrics(prediction, ground_truth):
    """Return DSC, IoU, HD95, ASD; empty masks use zero overlap and maximum distance.

    This experiment deliberately penalizes an empty prediction even if both
    masks are empty. It preserves the historical zero-overlap convention.
    A nonempty prediction with empty ground truth also receives the penalty,
    since surface distances are undefined in either one-sided empty case.
    """
    pred = np.asarray(prediction) > 0
    gt = np.asarray(ground_truth) > 0
    if pred.shape != gt.shape:
        raise ValueError('Prediction and ground truth shapes must match')
    maximum_distance = volume_diagonal(pred.shape)
    if not pred.any() or not gt.any():
        return 0.0, 0.0, maximum_distance, maximum_distance
    return (float(metric.binary.dc(pred, gt)), float(metric.binary.jc(pred, gt)),
            float(metric.binary.hd95(pred, gt)), float(metric.binary.asd(pred, gt)))
