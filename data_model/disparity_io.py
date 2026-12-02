"""Stereo disparity file: disparity/<drive>/<frame:010d>.png, one per image_02 frame.

16-bit PNG, disparity in pixels × 256, 0 = no disparity (format of the KITTI stereo benchmark).
"""
import os

import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DISPARITY_DIR = os.path.join(PROJECT_DIR, "disparity")
DISPARITY_SCALE = 256  # PNG value per pixel of disparity


def disparity_path(drive: str, frame: int) -> str:
    """disparity/<drive>/<frame:010d>.png"""
    return os.path.join(DISPARITY_DIR, drive, f"{frame:010d}.png")


def save_disparity(drive: str, frame: int, disparity_map: np.ndarray):
    """Write a (height, width) disparity map in pixels. Values <= 0 are saved as 0, no disparity.
    Written to <frame>.part.png first, then renamed."""
    png = np.zeros(disparity_map.shape, dtype=np.uint16)
    valid = disparity_map > 0
    png[valid] = np.round(disparity_map[valid] * DISPARITY_SCALE).astype(np.uint16)
    filepath = disparity_path(drive, frame)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    part_filepath = filepath[:-len(".png")] + ".part.png"  # cv2 takes the format from the extension
    if not cv2.imwrite(part_filepath, png):
        raise OSError(f"could not write {part_filepath}")
    os.replace(part_filepath, filepath)


def read_disparity(drive: str, frame: int) -> np.ndarray:
    """(height, width) float32 disparity in pixels, 0 = no disparity."""
    filepath = disparity_path(drive, frame)
    png = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
    if png is None:
        raise FileNotFoundError(filepath)
    if png.dtype != np.uint16 or png.ndim != 2:
        raise ValueError(f"{filepath}: expected a 16-bit PNG with one channel, got {png.dtype} {png.shape}")
    return png.astype(np.float32) / DISPARITY_SCALE
