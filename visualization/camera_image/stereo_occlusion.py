"""Parts of the camera image that something nearer covers, from the stereo disparity of the frame (read_disparity()).

A point of a box edge is covered where the stereo disparity is larger than the edge's + OCCLUSION_MARGIN.
A pixel of a swept volume's prism is covered where the stereo disparity is larger than that of the prism's nearest point + OCCLUSION_MARGIN.
Points outside the image or without stereo disparity are not covered.
"""
import math

import numpy as np

from data_model.camera import Camera

OCCLUSION_MARGIN = 2.0  # px of disparity, from the stereo check (S4)
MIN_RUN_LENGTH = 5  # points along an edge, about 1 px apart: shorter covered or uncovered runs take their neighbors' value


def edge_points(first_pixel: np.ndarray, second_pixel: np.ndarray, first_depth: float, second_depth: float,
                camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Points about 1 px apart along an edge in the image, from the first to the second corner: (N, 2) pixels and (N,) disparity of the edge in px.
    Along the edge in the image, 1 / z_cam2 changes linearly, and so does the disparity fx · baseline / z_cam2."""
    point_count = max(2, int(math.ceil(float(np.linalg.norm(second_pixel - first_pixel)))) + 1)
    shares = np.linspace(0.0, 1.0, point_count)
    pixels = first_pixel + shares[:, np.newaxis] * (second_pixel - first_pixel)
    fx_baseline = camera.K[0, 0] * camera.baseline
    disparities = (1 - shares) * (fx_baseline / first_depth) + shares * (fx_baseline / second_depth)
    return pixels, disparities


def covered_points(pixels: np.ndarray, edge_disparities: np.ndarray, disparity_map: np.ndarray) -> np.ndarray:
    """(N,) bool: the stereo disparity at the point is larger than the edge's + OCCLUSION_MARGIN.
    Points outside the image or without stereo disparity are not covered."""
    height, width = disparity_map.shape
    covered = np.zeros(len(pixels), dtype=bool)
    for index in range(len(pixels)):
        u = int(round(float(pixels[index, 0])))
        v = int(round(float(pixels[index, 1])))
        if 0 <= u < width and 0 <= v < height:
            covered[index] = disparity_map[v, u] > edge_disparities[index] + OCCLUSION_MARGIN
    return covered


def runs(values: np.ndarray) -> list[tuple[bool, int, int]]:
    """Runs of equal values in a bool array: (value, first index, end index). The end index is not part of the run."""
    result = []
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or values[index] != values[start]:
            result.append((bool(values[start]), start, index))
            start = index
    return result


def merge_short_runs(covered: np.ndarray) -> np.ndarray:
    """A copy of covered in which each run shorter than MIN_RUN_LENGTH takes the value of its neighbors, the shortest run first."""
    merged = covered.copy()
    while True:
        edge_runs = runs(merged)
        if len(edge_runs) == 1:
            return merged
        shortest = edge_runs[0]
        for run in edge_runs:
            if run[2] - run[1] < shortest[2] - shortest[1]:
                shortest = run
        value, start, end = shortest
        if end - start >= MIN_RUN_LENGTH:
            return merged
        merged[start:end] = not value


def uncovered_edge_parts(first_pixel: np.ndarray, second_pixel: np.ndarray, first_depth: float, second_depth: float,
                         camera: Camera, disparity_map: np.ndarray) -> list[np.ndarray]:
    """Parts of the edge from the first to the second corner that nothing nearer covers, (M, 2) pixels each.
    Depths: z_cam2 of the corners in m."""
    pixels, edge_disparities = edge_points(first_pixel, second_pixel, first_depth, second_depth, camera)
    covered = merge_short_runs(covered_points(pixels, edge_disparities, disparity_map))
    parts = []
    for value, start, end in runs(covered):
        if not value:
            parts.append(pixels[start:end])
    return parts


def uncovered_share(mask: np.ndarray, nearest_depth: float, camera: Camera, disparity_map: np.ndarray) -> np.ndarray:
    """The mask of a prism, (height, width) share 0..1 of each pixel, set to 0 where something is nearer than the prism's nearest point (nearest_depth, z_cam2 in m)."""
    fx_baseline = camera.K[0, 0] * camera.baseline
    covered = disparity_map > fx_baseline / nearest_depth + OCCLUSION_MARGIN
    return mask * ~covered
