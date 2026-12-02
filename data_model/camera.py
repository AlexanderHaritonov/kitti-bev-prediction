"""The image_02 camera of a drive.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    """The image_02 camera of one drive: intrinsics, image size and the stereo baseline to image_03."""
    K: np.ndarray  # 3x3, P_rect_02[:, :3]
    image_width: int  # pixels
    image_height: int  # pixels
    baseline: float  # metres from camera 2 to camera 3
