"""From my 3D Ascension course work, mono_vs_stereo_vs_lidar/comparison.py, with snippets of the course code. Only filter_outliers, copied unchanged.
"""
import numpy as np

def filter_outliers(values):
    """Keep values within 1 std of the mean; skip when too few samples, or when it would reject everything."""
    if len(values) <= 2:
        return values
    mu = values.mean()
    std = values.std(ddof=1)
    inliers = values[np.abs(values - mu) < std]
    return inliers if inliers.size > 0 else values
