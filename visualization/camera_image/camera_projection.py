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

""" Corners of a box, as indices into the 8 corners of box_corners_world().
          7 ---------- 6        top:     4 front left, 5 front right, 6 rear right, 7 rear left
         /|           /|
        4 ---------- 5 |
        | |          | |
        | 3 ---------|-2        bottom:  0 front left, 1 front right, 2 rear right, 3 rear left
        |/           |/
        0 ---------- 1
           front face
"""
BOX_FACES = {"bottom": [0, 1, 2, 3],
             "top": [4, 5, 6, 7],
             "front": [0, 1, 5, 4],
             "rear": [2, 3, 7, 6],
             "left": [3, 0, 4, 7],
             "right": [1, 2, 6, 5]}
# first corner, second corner, the two faces of the edge
BOX_EDGES = [(0, 1, "bottom", "front"), (1, 2, "bottom", "right"), (2, 3, "bottom", "rear"), (3, 0, "bottom", "left"),
             (4, 5, "top", "front"), (5, 6, "top", "right"), (6, 7, "top", "rear"), (7, 4, "top", "left"),
             (0, 4, "front", "left"), (1, 5, "front", "right"), (2, 6, "rear", "right"), (3, 7, "rear", "left")]
FRONT_EDGES = [(0, 1), (4, 5), (0, 4), (1, 5)]  # same order of corners as in BOX_EDGES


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


def points_in_image(points_world: np.ndarray, T_world_cam2: np.ndarray, camera: Camera) -> np.ndarray:
    """(N, 3) world points -> (N, 2) pixels u, v. NaN for points behind the camera."""
    points_camera = world_to_camera(points_world, T_world_cam2)
    in_front = in_front_of_camera(points_camera)
    pixels = np.full((len(points_world), 2), np.nan)
    pixels[in_front] = camera_to_pixels(points_camera[in_front], camera)
    return pixels


def clip_polygon_to_front(polygon_camera: np.ndarray) -> np.ndarray:
    """(N, 3) polygon in the camera 2 frame -> (M, 3): its part with z_cam2 >= MIN_DEPTH. M is 0 if all of it is behind.
    A convex polygon stays convex."""
    clipped = []
    corner_count = len(polygon_camera)
    for index in range(corner_count):
        current = polygon_camera[index]
        following = polygon_camera[(index + 1) % corner_count]
        current_in_front = current[2] >= MIN_DEPTH
        following_in_front = following[2] >= MIN_DEPTH
        if current_in_front:
            clipped.append(current)
        if current_in_front != following_in_front:
            # the point of the edge at z_cam2 = MIN_DEPTH
            share = (MIN_DEPTH - current[2]) / (following[2] - current[2])
            crossing = current + share * (following - current)
            crossing[2] = MIN_DEPTH  # exact, against rounding
            clipped.append(crossing)
    return np.array(clipped).reshape(-1, 3)


def polygon_in_image(polygon_world: np.ndarray, T_world_cam2: np.ndarray, camera: Camera) -> np.ndarray | None:
    """(N, 3) world polygon -> (M, 2) pixels of its part in front of the camera. None if all of it is behind."""
    clipped = clip_polygon_to_front(world_to_camera(polygon_world, T_world_cam2))
    if len(clipped) < 3:
        return None
    return camera_to_pixels(clipped, camera)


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


def faces_towards_camera(corners_world: np.ndarray, T_world_cam2: np.ndarray) -> list[str]:
    """Names of the box faces that the camera sees from outside."""
    camera_position = T_world_cam2[:3, 3]
    box_center = corners_world.mean(axis=0)
    faces = []
    for name, face_corners in BOX_FACES.items():
        face_center = corners_world[face_corners].mean(axis=0)
        outward = face_center - box_center
        if np.dot(camera_position - face_center, outward) > 0:
            faces.append(name)
    return faces


def visible_box_edges(corners_world: np.ndarray, T_world_cam2: np.ndarray) -> list[tuple[int, int]]:
    """Edges of the box with at least one face towards the camera. The box hides the other edges itself.
    Other boxes and objects in the image are not taken into account."""
    faces = faces_towards_camera(corners_world, T_world_cam2)
    edges = []
    for first, second, face_a, face_b in BOX_EDGES:
        if face_a in faces or face_b in faces:
            edges.append((first, second))
    return edges


def box_corners_in_image(corners_world: np.ndarray, T_world_cam2: np.ndarray, camera: Camera) -> np.ndarray | None:
    """(8, 2) pixels of the box corners. None if a corner is behind the camera."""
    corners_camera = world_to_camera(corners_world, T_world_cam2)
    if not np.all(in_front_of_camera(corners_camera)):
        return None
    return camera_to_pixels(corners_camera, camera)
