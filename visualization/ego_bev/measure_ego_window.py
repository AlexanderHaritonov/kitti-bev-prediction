"""Choosing the window of the ego car frame BEV.

Ego frame: the car frame (data_model/car_frame.py) of the ego at each frame. Ego at (0, 0), x forward, y left.
Prints:
- how far ahead, left and right the car boxes, mu lines and true end dots get
- for some windows, the share of car boxes and mu lines fully inside
- the position and field of view of camera 2
Parked cars get no mu line.

Script: one drive, tables in the terminal.
Reads samples/vehicle_poses_world.csv, samples/ego_poses.csv, raw_data/<drive>/calib/calib_cam_to_cam.txt, samples/samples_<split>.npz and predictions/<predictor>_<split>.npz (split from data_model/drive_split.py).
"""
import argparse
import math
from dataclasses import dataclass

import numpy as np

from data_model.car_frame import world_to_car_frame
from data_model.data_classes import VehicleTrack
from data_model.drive_split import TEST_DRIVES
from data_model.poses_io import read_ego_poses, read_vehicle_tracks
from data_model.predictions_io import load_predictions
from data_model.samples_io import read_samples
from visualization.camera_image.camera_projection import read_camera
from visualization.world_bev.plot_world_bev import (box_corners, cars_at_frame, is_parked, predictions_in_world,
                                                    split_of_drive, tracks_of_drive)


@dataclass
class Window:
    """Area around the ego car, metres in the ego frame."""
    behind: float
    ahead: float
    right: float
    left: float


CANDIDATE_WINDOWS = [Window(10, 40, 20, 20),
                     Window(10, 50, 25, 25),
                     Window(10, 60, 30, 30),
                     Window(10, 70, 35, 35),
                     Window(20, 80, 40, 40)]


@dataclass
class EgoFramePoints:
    """The cars and predictions of all frames of a drive, each in the ego frame of its frame. Arrays are (N, 2)."""
    moving_boxes: list[np.ndarray]  # 4 corners per car per frame
    parked_boxes: list[np.ndarray]
    mu_lines: list[np.ndarray]  # one per prediction, the ego's own too
    ellipses: list[np.ndarray]  # all 1σ ellipses of all predictions
    true_end_dots: list[np.ndarray]  # one point per prediction
    cars_per_frame: list[int]  # without the ego car
    camera_positions: list[np.ndarray]  # (2,) camera 2 per frame
    camera_view_angles: list[float]  # radians from the ego x axis, + = left, per frame


def ego_track_of(tracks: list[VehicleTrack]) -> VehicleTrack:
    for track in tracks:
        if track.object_type == "Ego":
            return track
    raise ValueError("no ego track")


def ego_anchor_pose(ego_track: VehicleTrack, frame: int) -> np.ndarray:
    """x, y, z, yaw of the ego car at the frame, in the world."""
    index = frame - ego_track.frames[0]  # frames of a track are consecutive
    position = ego_track.positions[index]
    return np.array([position[0], position[1], position[2], ego_track.yaws[index]])


def to_ego_frame(world_xy: np.ndarray, anchor_pose: np.ndarray) -> np.ndarray:
    """World x, y (N, 2) into the ego frame. (N, 2)"""
    ego_xy, _ = world_to_car_frame(world_xy, np.zeros(len(world_xy)), anchor_pose)
    return ego_xy


def collect_points(tracks: list[VehicleTrack], drive: str, predictor: str) -> EgoFramePoints:
    split = split_of_drive(drive)
    samples = read_samples(split)
    predictions = load_predictions(predictor, split, samples.past.shape[0], samples.future.shape[1])
    ego_poses = read_ego_poses()
    ego_track = ego_track_of(tracks)
    track_by_id = {}
    for track in tracks:
        track_by_id[track.track_id] = track

    points = EgoFramePoints([], [], [], [], [], [], [], [])
    for frame in ego_track.frames:
        frame = int(frame)
        anchor_pose = ego_anchor_pose(ego_track, frame)

        car_count = 0
        for car in cars_at_frame(tracks, frame):
            if car.track.object_type == "Ego":
                continue
            car_count += 1
            corners = to_ego_frame(box_corners(car)[:4], anchor_pose)
            if is_parked(car.track):
                points.parked_boxes.append(corners)
            else:
                points.moving_boxes.append(corners)
        points.cars_per_frame.append(car_count)

        for prediction in predictions_in_world(samples, predictions, drive, frame):
            if is_parked(track_by_id[prediction.track_id]):
                continue
            points.mu_lines.append(to_ego_frame(prediction.mu, anchor_pose))
            points.true_end_dots.append(to_ego_frame(prediction.true_future[-1:], anchor_pose))
            if prediction.ellipses is not None:
                for ellipse in prediction.ellipses:
                    points.ellipses.append(to_ego_frame(ellipse, anchor_pose))

        # camera 2: its position, and a point 1 m ahead on its z axis, the view direction
        T_world_cam2 = ego_poses[(drive, frame)].T_world_cam2
        camera_world = T_world_cam2[:2, 3]
        ahead_world = camera_world + T_world_cam2[:2, 2]
        camera_ego = to_ego_frame(np.array([camera_world, ahead_world]), anchor_pose)
        view = camera_ego[1] - camera_ego[0]
        points.camera_positions.append(camera_ego[0])
        points.camera_view_angles.append(math.atan2(view[1], view[0]))
    return points


def print_spread(name: str, arrays: list[np.ndarray]):
    """Nearest forward, and 95 % and largest ahead, left and right, in metres."""
    if len(arrays) == 0:
        print(f"{name:<22} none")
        return
    xy = np.concatenate(arrays)
    forward = xy[:, 0]
    left = xy[:, 1]
    right = -xy[:, 1]
    print(f"{name:<22} {len(arrays):>6}  {forward.min():>8.1f}  "
          f"{np.percentile(forward, 95):>5.1f} / {forward.max():>5.1f}  "
          f"{np.percentile(left, 95):>5.1f} / {left.max():>5.1f}  "
          f"{np.percentile(right, 95):>5.1f} / {right.max():>5.1f}")


def is_inside(xy: np.ndarray, window: Window) -> bool:
    """All points of xy (N, 2) inside the window."""
    return bool(xy[:, 0].min() >= -window.behind and xy[:, 0].max() <= window.ahead
                and xy[:, 1].min() >= -window.right and xy[:, 1].max() <= window.left)


def share_inside(arrays: list[np.ndarray], window: Window) -> float:
    inside_count = 0
    for xy in arrays:
        if is_inside(xy, window):
            inside_count += 1
    return inside_count / len(arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drive", default=TEST_DRIVES[0], help=f"drive to measure (default: {TEST_DRIVES[0]})")
    parser.add_argument("--predictor", default="kalman_speed",
                        help="predictions/<predictor>_<split>.npz to measure (default: kalman_speed)")
    args = parser.parse_args()

    tracks = tracks_of_drive(read_vehicle_tracks(), args.drive)
    ego_track = ego_track_of(tracks)
    points = collect_points(tracks, args.drive, args.predictor)
    print(f"{args.drive}: frames {ego_track.frames[0]}-{ego_track.frames[-1]}, predictor {args.predictor}")
    print(f"cars per frame, without the ego: min {min(points.cars_per_frame)}, "
          f"median {int(np.median(points.cars_per_frame))}, max {max(points.cars_per_frame)}")
    print()

    print("metres in the ego frame; first column: number of boxes or predictions")
    print(f"{'':<22} {'':>6}  {'nearest':>8}  {'ahead 95%/max':>13}  {'left 95%/max':>13}  "
          f"{'right 95%/max':>13}")
    print_spread("moving car boxes", points.moving_boxes)
    print_spread("parked car boxes", points.parked_boxes)
    print_spread("mu lines", points.mu_lines)
    print_spread("1σ ellipses", points.ellipses)
    print_spread("true end dots", points.true_end_dots)
    print()

    all_boxes = points.moving_boxes + points.parked_boxes
    print("share fully inside the window")
    print(f"{'behind':>6} {'ahead':>6} {'right':>6} {'left':>6}  {'car boxes':>9}  {'mu lines':>8}")
    for window in CANDIDATE_WINDOWS:
        print(f"{window.behind:>6g} {window.ahead:>6g} {window.right:>6g} {window.left:>6g}  "
              f"{share_inside(all_boxes, window):>9.1%}  {share_inside(points.mu_lines, window):>8.1%}")
    print()

    camera = read_camera(args.drive)
    fx = camera.K[0, 0]
    cx = camera.K[0, 2]
    left_half_angle = math.degrees(math.atan(cx / fx))
    right_half_angle = math.degrees(math.atan((camera.image_width - cx) / fx))
    camera_positions = np.array(points.camera_positions)
    mean_position = camera_positions.mean(axis=0)
    print(f"camera 2 in the ego frame: x {mean_position[0]:.2f} m, y {mean_position[1]:.2f} m, "
          f"view {math.degrees(np.mean(points.camera_view_angles)):.2f}° from the ego x axis")
    print(f"field of view: {left_half_angle:.1f}° left, {right_half_angle:.1f}° right")


if __name__ == "__main__":
    main()
