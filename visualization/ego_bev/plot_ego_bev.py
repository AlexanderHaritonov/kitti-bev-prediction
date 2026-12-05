"""Ego car frame BEV: the cars and predictions of one frame from above, the ego car fixed, its nose up.

Screen coordinates: the ego frame (data_model/car_frame.py, the ego's pose at the frame as anchor pose),
turned so that x is to the ego's right and y is ahead. The window is the same for all frames (measure_ego_window.py).
Content, colors and marks as in the frame view of the world BEV. "ego" stands next to the ego car.

draw_ego_frame() takes an axes and a frame, so the video can call it for each frame.

Script: one PNG per frame, the number of cars and predictions in the terminal.
Output: plots/ego_bev_<drive>_frame<F>[_<predictor>].png
Reads samples/vehicle_poses_world.csv, samples/ego_poses.csv, raw_data/<drive>/calib/calib_cam_to_cam.txt,
with --predictor also samples/samples_<split>.npz and predictions/<predictor>_<split>.npz.
"""
import argparse
import dataclasses
import math
import os

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

from data_model.camera import Camera
from data_model.car_frame import world_to_car_frame
from data_model.data_classes import VehicleTrack
from data_model.drive_split import TEST_DRIVES
from data_model.poses_io import read_ego_poses, read_vehicle_tracks
from data_model.predictions_io import load_predictions
from data_model.samples_io import read_samples
from visualization.camera_image.camera_projection import read_camera
from visualization.world_bev.plot_world_bev import (AXIS_COLOR, GRID_COLOR, MUTED_COLOR, PLOTS_DIR, SURFACE_COLOR,
                                                    TEXT_COLOR, PredictionInWorld, box_corners, car_size,
                                                    cars_at_frame, draw_ego_label, draw_frame_view, draw_predictions,
                                                    predictions_in_world, predictions_of_moving_cars, split_of_drive,
                                                    track_colors, tracks_of_drive)

# Window around the ego car, metres, from measure_ego_window.py
WINDOW_BEHIND = 10.0
WINDOW_AHEAD = 70.0
WINDOW_SIDE = 35.0  # to the left and to the right
GRID_STEP = 10.0  # m
FIELD_OF_VIEW_LENGTH = 100.0  # m, longer than the distance to the window's far corners
FIELD_OF_VIEW_COLOR = "#f6f5f1"  # lighter than SURFACE_COLOR
ARROW_SPACING = 10.0  # m along a track between two direction arrows

FIGURE_WIDTH = 7.0  # inches
FIGURE_HEIGHT = 8.0  # inches
PNG_DPI = 100


# Geometry: numpy only, no plotting

def ego_track_of(tracks: list[VehicleTrack]) -> VehicleTrack:
    for track in tracks:
        if track.object_type == "Ego":
            return track
    raise ValueError("no ego track")


def ego_anchor_pose(ego_track: VehicleTrack, frame: int) -> np.ndarray:
    """x, y, z, yaw of the ego car at the frame, in the world."""
    if frame < ego_track.frames[0] or frame > ego_track.frames[-1]:
        raise ValueError(f"the ego track has no frame {frame}")
    index = frame - ego_track.frames[0]  # frames of a track are consecutive
    position = ego_track.positions[index]
    return np.array([position[0], position[1], position[2], ego_track.yaws[index]])


def field_of_view_half_angles(camera: Camera) -> tuple[float, float]:
    """Radians from the view direction to the left and to the right edge of the image."""
    fx = camera.K[0, 0]
    cx = camera.K[0, 2]
    left_angle = math.atan(cx / fx)
    right_angle = math.atan((camera.image_width - cx) / fx)
    return left_angle, right_angle


def world_to_screen(world_xy: np.ndarray, world_yaws: np.ndarray,
                    anchor_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World x, y (N, 2) and yaws (N,) into screen coordinates: x to the ego's right, y ahead.
    Yaws counter-clockwise from screen x: a car parallel to the ego has yaw pi / 2."""
    ego_xy, ego_yaws = world_to_car_frame(world_xy, world_yaws, anchor_pose)
    screen_xy = np.column_stack([-ego_xy[:, 1], ego_xy[:, 0]])
    screen_yaws = ego_yaws + math.pi / 2
    return screen_xy, screen_yaws


def points_to_screen(world_xy: np.ndarray, anchor_pose: np.ndarray) -> np.ndarray:
    """World x, y (N, 2) into screen coordinates. (N, 2)"""
    screen_xy, _ = world_to_screen(world_xy, np.zeros(len(world_xy)), anchor_pose)
    return screen_xy


def track_on_screen(track: VehicleTrack, anchor_pose: np.ndarray) -> VehicleTrack:
    """A copy of the track with x, y and yaws in screen coordinates. z is not changed."""
    screen_xy, screen_yaws = world_to_screen(track.positions[:, :2], track.yaws, anchor_pose)
    positions = np.column_stack([screen_xy, track.positions[:, 2]])
    return dataclasses.replace(track, positions=positions, yaws=screen_yaws)


def prediction_on_screen(prediction: PredictionInWorld, anchor_pose: np.ndarray) -> PredictionInWorld:
    """A copy of the prediction in screen coordinates."""
    ellipses = None
    if prediction.ellipses is not None:
        ellipses = []
        for ellipse in prediction.ellipses:
            ellipses.append(points_to_screen(ellipse, anchor_pose))
    return PredictionInWorld(track_id=prediction.track_id,
                             start=points_to_screen(prediction.start[np.newaxis], anchor_pose)[0],
                             mu=points_to_screen(prediction.mu, anchor_pose),
                             true_future=points_to_screen(prediction.true_future, anchor_pose),
                             ellipses=ellipses)


def field_of_view_on_screen(T_world_cam2: np.ndarray, camera: Camera, anchor_pose: np.ndarray) -> np.ndarray:
    """(3, 2): camera 2, and the ends of the left and right edges of its view, FIELD_OF_VIEW_LENGTH away.
    From above: the view direction is the camera's z axis without its height part."""
    camera_xy = T_world_cam2[:2, 3]
    view = T_world_cam2[:2, 2]
    view_yaw = math.atan2(view[1], view[0])
    left_angle, right_angle = field_of_view_half_angles(camera)
    left_yaw = view_yaw + left_angle
    right_yaw = view_yaw - right_angle
    left_end = camera_xy + FIELD_OF_VIEW_LENGTH * np.array([math.cos(left_yaw), math.sin(left_yaw)])
    right_end = camera_xy + FIELD_OF_VIEW_LENGTH * np.array([math.cos(right_yaw), math.sin(right_yaw)])
    return points_to_screen(np.array([camera_xy, left_end, right_end]), anchor_pose)


def is_inside_window(screen_xy: np.ndarray) -> bool:
    """All points of screen_xy (N, 2) inside the window."""
    return bool(screen_xy[:, 0].min() >= -WINDOW_SIDE and screen_xy[:, 0].max() <= WINDOW_SIDE
                and screen_xy[:, 1].min() >= -WINDOW_BEHIND and screen_xy[:, 1].max() <= WINDOW_AHEAD)


def grid_ticks(low: float, high: float) -> np.ndarray:
    """Multiples of GRID_STEP from low to high."""
    first = math.ceil(low / GRID_STEP) * GRID_STEP
    last = math.floor(high / GRID_STEP) * GRID_STEP
    return np.arange(first, last + GRID_STEP / 2, GRID_STEP)


# Drawing: matplotlib, each function takes an axes

def style_ego_axes(axes: Axes):
    """Background, the window, a grid every GRID_STEP with ticks in metres."""
    axes.set_facecolor(SURFACE_COLOR)
    axes.set_xlim(-WINDOW_SIDE, WINDOW_SIDE)
    axes.set_ylim(-WINDOW_BEHIND, WINDOW_AHEAD)
    axes.set_aspect("equal")
    axes.set_xticks(grid_ticks(-WINDOW_SIDE, WINDOW_SIDE))
    axes.set_yticks(grid_ticks(-WINDOW_BEHIND, WINDOW_AHEAD))
    axes.tick_params(labelsize=7, colors=MUTED_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=0.5)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_color(AXIS_COLOR)
        spine.set_linewidth(0.5)


def draw_ego_frame(axes: Axes, tracks: list[VehicleTrack], frame: int, T_world_cam2: np.ndarray, camera: Camera,
                   colors: dict[int, str], predictions_world: list[PredictionInWorld]):
    """The cars, tracks and predictions of the frame around the ego car, its nose up. Shows only the window.

    tracks: all tracks of the drive, in the world. colors: track_colors() of the world BEV.
    predictions_world: predictions_in_world() of the world BEV for this frame, empty for none.
    """
    ego_track = ego_track_of(tracks)
    anchor_pose = ego_anchor_pose(ego_track, frame)
    screen_tracks = []
    for track in tracks:
        screen_tracks.append(track_on_screen(track, anchor_pose))
    screen_predictions = []
    for prediction in predictions_of_moving_cars(predictions_world, tracks):
        screen_predictions.append(prediction_on_screen(prediction, anchor_pose))

    field_of_view = field_of_view_on_screen(T_world_cam2, camera, anchor_pose)
    # zorder under the grid (0.5 with set_axisbelow)
    axes.add_patch(Polygon(field_of_view, closed=True, facecolor=FIELD_OF_VIEW_COLOR, edgecolor="none", zorder=0.1))
    draw_frame_view(axes, screen_tracks, frame, colors, with_ego_label=False, arrow_spacing=ARROW_SPACING)
    draw_predictions(axes, screen_predictions, colors)
    length, width = car_size(ego_track)
    draw_ego_label(axes, np.array([width / 2, length / 2]))  # front right corner of the ego box
    style_ego_axes(axes)


def write_ego_png(png_path: str, tracks: list[VehicleTrack], frame: int, T_world_cam2: np.ndarray, camera: Camera,
                  colors: dict[int, str], predictions_world: list[PredictionInWorld]):
    """The ego frame with axis labels, as a PNG."""
    figure = Figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), layout="constrained", facecolor=SURFACE_COLOR)
    axes = figure.add_subplot()
    draw_ego_frame(axes, tracks, frame, T_world_cam2, camera, colors, predictions_world)
    axes.set_xlabel("m to the ego's right", fontsize=8, color=TEXT_COLOR)
    axes.set_ylabel("m ahead of the ego", fontsize=8, color=TEXT_COLOR)
    figure.savefig(png_path, dpi=PNG_DPI)


# Script

def print_frame_counts(tracks: list[VehicleTrack], frame: int, predictions_world: list[PredictionInWorld]):
    """Cars at the frame without the ego, how many are fully inside the window, and the predictions."""
    anchor_pose = ego_anchor_pose(ego_track_of(tracks), frame)
    car_count = 0
    inside_count = 0
    for car in cars_at_frame(tracks, frame):
        if car.track.object_type == "Ego":
            continue
        car_count += 1
        if is_inside_window(points_to_screen(box_corners(car)[:4], anchor_pose)):
            inside_count += 1
    prediction_count = len(predictions_of_moving_cars(predictions_world, tracks))
    print(f"frame {frame}: {car_count} cars, {inside_count} fully inside the window, "
          f"{prediction_count} predictions of moving cars and the ego")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drive", default=TEST_DRIVES[0], help=f"drive to plot (default: {TEST_DRIVES[0]})")
    parser.add_argument("--frames", type=int, nargs="+", required=True, help="frames to plot, one PNG each")
    parser.add_argument("--predictor", default=None,
                        help="also show the predictions made at each frame, from predictions/<predictor>_<split>.npz")
    args = parser.parse_args()

    tracks = tracks_of_drive(read_vehicle_tracks(), args.drive)
    ego_poses = read_ego_poses()
    camera = read_camera(args.drive)
    colors = track_colors(tracks)

    samples = None
    predictions = None
    if args.predictor is not None:
        split = split_of_drive(args.drive)
        samples = read_samples(split)
        predictions = load_predictions(args.predictor, split, samples.past.shape[0], samples.future.shape[1])

    os.makedirs(PLOTS_DIR, exist_ok=True)
    for frame in args.frames:
        T_world_cam2 = ego_poses[(args.drive, frame)].T_world_cam2
        predictions_world = []
        if samples is not None:
            predictions_world = predictions_in_world(samples, predictions, args.drive, frame)
        print_frame_counts(tracks, frame, predictions_world)

        name = f"ego_bev_{args.drive}_frame{frame}"
        if args.predictor is not None:
            name += f"_{args.predictor}"
        png_path = os.path.join(PLOTS_DIR, name + ".png")
        write_ego_png(png_path, tracks, frame, T_world_cam2, camera, colors, predictions_world)
        print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
