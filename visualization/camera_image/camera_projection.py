"""World points and car boxes into the image_02 camera.

Projecting a world point from the drive's world frame (East, North, up, in metres) into the camera 2 frame (right, down, forward, in metres): 
 p_cam2 = R^T · (p_world - t), with R, t of T_world_cam2.
Then into pixel = K · p_cam2 / z_cam2, with K = P_rect_02[:, :3].

Not the full P_rect_02: its last column, the offset from camera 0 to camera 2, is already in T_world_cam2.
Camera 2: x right, y down, z forward. Pixels: u right, v down, from the top left of the image.

A car's box stands upright in the world: its bottom at the track's z, its top at z + height.
The label boxes stood upright in the Velodyne frame, so the ego car's roll and pitch tilt them a little.
"""
import math
import os

import numpy as np

from data_model.camera import Camera
from data_prep.calibration import parse_cam_to_cam_calibration

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(PROJECT_DIR, "raw_data")

MIN_DEPTH = 0.1  # m, points with a smaller z_cam2 are behind the camera or too close to it to project

""" Edges of a box, as index pairs into the 8 corners of box_corners_world().
          7 ---------- 6        top:     4 front left, 5 front right, 6 rear right, 7 rear left
         /|           /|
        4 ---------- 5 |
        | |          | |
        | 3 ---------|-2        bottom:  0 front left, 1 front right, 2 rear right, 3 rear left
        |/           |/
        0 ---------- 1
           front face
"""
FRONT_EDGES = [(0, 1), (1, 5), (5, 4), (4, 0)]
OTHER_EDGES = [(1, 2), (2, 3), (3, 0),  # rest of the bottom
               (5, 6), (6, 7), (7, 4),  # rest of the top
               (2, 6), (3, 7)]  # rear vertical edges


def read_camera(drive: str, raw_dir: str = RAW_DIR) -> Camera:
    """K and the image size from raw_data/<drive>/calib/calib_cam_to_cam.txt."""
    cam_to_cam = parse_cam_to_cam_calibration(os.path.join(raw_dir, drive, "calib", "calib_cam_to_cam.txt"))
    return Camera(K=cam_to_cam.P_rect_02[:, :3],
                  image_width=int(cam_to_cam.S_rect_02[0]),
                  image_height=int(cam_to_cam.S_rect_02[1]))


def world_to_camera(points_world: np.ndarray, T_world_cam2: np.ndarray) -> np.ndarray:
    """(N, 3) world points -> (N, 3) points in the camera 2 frame."""
    R = T_world_cam2[:3, :3]
    t = T_world_cam2[:3, 3]
    return (points_world - t) @ R  # R^T · (p - t) for each row


def in_front_of_camera(points_camera: np.ndarray) -> np.ndarray:
    """(N,) bool: z_cam2 is at least MIN_DEPTH."""
    return points_camera[:, 2] >= MIN_DEPTH


def camera_to_pixels(points_camera: np.ndarray, camera: Camera) -> np.ndarray:
    """(N, 3) points in the camera 2 frame -> (N, 2) pixels u, v. All points must be in front of the camera."""
    if not np.all(in_front_of_camera(points_camera)):
        raise ValueError("a point is behind the camera")
    homogeneous = points_camera @ camera.K.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def box_corners_world(position: np.ndarray, yaw: float, length: float, width: float, height: float) -> np.ndarray:
    """(8, 3): corners of a car's box in the world. position: x, y, z of the middle of the box bottom.

    Bottom corners first: front left, front right, rear right, rear left. Then the top corners in the same order.
    """
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0]) * length / 2
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0]) * width / 2
    up = np.array([0.0, 0.0, height])
    bottom = [position + forward + left,
              position + forward - left,
              position - forward - left,
              position - forward + left]
    top = []
    for corner in bottom:
        top.append(corner + up)
    return np.array(bottom + top)


def box_corners_in_image(corners_world: np.ndarray, T_world_cam2: np.ndarray, camera: Camera) -> np.ndarray | None:
    """(8, 2) pixels of the box corners. None if a corner is behind the camera."""
    corners_camera = world_to_camera(corners_world, T_world_cam2)
    if not np.all(in_front_of_camera(corners_camera)):
        return None
    return camera_to_pixels(corners_camera, camera)
