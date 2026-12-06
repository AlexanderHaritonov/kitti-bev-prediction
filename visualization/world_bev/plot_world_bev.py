"""World BEV map of one drive from above, in the drive's world frame (x East, y North).

Two views. Drive view: the ego and moving tracks, each parked car as one box at its mean position and mean yaw.
Frame view: only the cars at one frame, as their boxes, the tracks of the ego and moving ones, and the predictions
made at that frame. The tracks after the frame have no dots, so the predictions show on them.
Parked cars should be dots. A labeled track is parked if all its positions stay within PARKED_SPREAD of their mean.
The parked panels show each parked car's positions around their mean, at true scale, with a DOT_RMS circle.
Colors: ego black, parked gray, each moving track one of TRACK_COLORS. Car boxes and predictions
in their track's color. No track ids on the map: only the ego track has a label, "ego".
Arrows along the ego and moving tracks show the direction of travel: light on the dots, in the track's color on the plain line after the frame.
Parked cars are only boxes: no track, no prediction, no true end dot.
Each car box is one SVG group with the id car_drive_<key> or car_frame_<frame>_<key>, so the site can find a click on it.
Each direction arrow is one SVG group with the id arrow_drive_<key>_<n> or arrow_frame_<frame>_<key>_<n>.
The error chart shows the error of each predictor per output step, for the info panel and the About page of the site.

The SVGs have no title and no legend: world_bev_site.py puts them into HTML pages with both.

Script: one drive, and a table of its parked tracks in the terminal.
Output: plots/world_bev_<drive>[_frame<F>[_<predictor>]].svg, plots/world_bev_<drive>_parked.svg
Reads samples/vehicle_poses_world.csv, with --predictor also samples/samples_<split>.npz and
predictions/<predictor>_<split>.npz (split from data_model/drive_split.py).
"""
import argparse
import io
import math
import os
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Polygon
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

from data_model.car_frame import car_frame_to_world
from data_model.data_classes import Predictions, Samples, VehicleTrack
from data_model.drive_split import TEST_DRIVES, VALIDATION_DRIVES
from data_model.poses_io import read_vehicle_tracks
from data_model.predictions_io import load_predictions
from data_model.samples_io import read_samples

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots")

PARKED_SPREAD = 1.0  # m, largest distance from the mean position of a parked track, as STATIC_SPREAD in step 3
DOT_RMS = 0.2  # m, a parked car is a dot if its RMS distance from the mean is below this
PANEL_HALF_SIZE = 0.5  # m, parked panels show 1 m x 1 m
PANELS_PER_ROW = 8
STANDING_STEP = 0.1  # m, a car that moves less than this from one frame to the next stands still
DEFAULT_CAR_LENGTH = 4.0  # m, box of a track without a size
DEFAULT_CAR_WIDTH = 1.6  # m
ELLIPSE_POINT_COUNT = 37

FIGURE_WIDTH = 8.0  # inches
PANEL_ROW_HEIGHT = 1.5  # inches
PANEL_SIZE = 1.6  # inches, one parked panel on its own
CHART_WIDTH = 3.6  # inches, error chart
CHART_HEIGHT = 2.2  # inches
THUMBNAIL_WIDTH = 4.0  # inches
THUMBNAIL_HEIGHT = 3.0  # inches
THUMBNAIL_DPI = 100
DIRECTION_ARROW_GAP = 1.0  # inches between two direction arrows of a track on the world map

# Reference palette of the plotting guide
SURFACE_COLOR = "#ebe9e3"  # map background, "stone"
EGO_COLOR = "#0b0b0b"
PARKED_COLOR = "#898781"
# moving tracks take these in turn, by track id: blue, orange, aqua, green, violet, red
TRACK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#008300", "#6250d6", "#e34948"]
TRUE_END_DOT_COLOR = "#52514e"
TEXT_COLOR = "#52514e"
MUTED_COLOR = "#898781"
GRID_COLOR = "#d5d3cc"
AXIS_COLOR = "#c3c2b7"

# Marks, in points. On the site 1 point is 1 screen pixel at every zoom. The HTML legend uses the same values.
TRACK_LINE_WIDTH = 2.0
TRACK_DOT_SIZE = 6.0  # diameter
EGO_LABEL_SIZE = 11  # "ego" at the end of the ego track; other tracks have no label
EGO_LABEL_OFFSET = 3.0  # up and right of the track end
CAR_LINE_WIDTH = 1.0  # box outline and the line to the nose
CAR_FILL_OPACITY = 0.25
FUTURE_TRACK_LINE_WIDTH = 2.0  # frame view: the track after the frame, without dots
MU_LINE_WIDTH = 2.0  # dashed
MU_DASH = (3.0, 1.5)  # dash, gap, in line widths: matplotlib multiplies them by the line width
MU_END_DOT_SIZE = 7.0  # diameter, the dot at the last step of mu
MU_END_DOT_EDGE_WIDTH = 1.5  # in the car's color
MU_END_DOT_FILL = "#ffffff"
TRUE_END_DOT_SIZE = MU_END_DOT_SIZE  # diameter, the true position at the last step, on top of the mu end dot
SIGMA_LINE_WIDTH = 1.5
SIGMA_OPACITY = 0.4
PANEL_DOT_SIZE = 1.5  # diameter
DOT_CIRCLE_LINE_WIDTH = 0.6
DOT_CIRCLE_DASH = (3.0, 2.0)  # dash, gap
THUMBNAIL_TRACK_LINE_WIDTH = 0.6  # thin: the whole drive in a small picture
THUMBNAIL_TRACK_DOT_SIZE = 1.2  # diameter
DIRECTION_ARROW_SIZE = 9.0  # 1.5 x the track dots, so the arrow shows on them
DIRECTION_ARROW_EDGE_WIDTH = 0.8
DIRECTION_ARROW_LIGHT_COLOR = "#ffffff"  # fill on the dots, edge on the plain line
# arrowhead pointing to +x, with a notch at the back
DIRECTION_ARROW_SHAPE = Path([(0.6, 0.0), (-0.5, 0.55), (-0.2, 0.0), (-0.5, -0.55), (0.6, 0.0)],
                             [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY])

# Error chart: one color per predictor, in the order of the predictors
CHART_COLORS = ["#52514e", "#2a78d6", "#eb6834", "#1baf7a"]
CHART_FIRST_ERROR_LINE_WIDTH = 3.0  # wider: a later predictor with the same mu draws its line on top
CHART_ERROR_LINE_WIDTH = 1.5
CHART_SIGMA_LINE_WIDTH = 1.2
CHART_SIGMA_DASH = (3.0, 2.0)  # dash, gap


# Geometry: numpy only, no plotting

def offsets_from_mean(track: VehicleTrack) -> np.ndarray:
    """x, y of every frame minus the track's mean x, y. (N, 2), metres."""
    xy = track.positions[:, :2]
    return xy - xy.mean(axis=0)


def track_spread(track: VehicleTrack) -> tuple[float, float]:
    """RMS and largest distance of the track's positions from their mean, metres."""
    offsets = offsets_from_mean(track)
    distances = np.hypot(offsets[:, 0], offsets[:, 1])
    rms = float(np.sqrt(np.mean(distances ** 2)))
    largest = float(distances.max())
    return rms, largest


def is_parked(track: VehicleTrack) -> bool:
    """A labeled track whose positions all stay within PARKED_SPREAD of their mean."""
    if track.object_type == "Ego":
        return False
    rms, largest = track_spread(track)
    return largest < PARKED_SPREAD


def parked_tracks(tracks: list[VehicleTrack]) -> list[VehicleTrack]:
    result = []
    for track in tracks:
        if is_parked(track):
            result.append(track)
    return result


def count_dots(parked: list[VehicleTrack]) -> int:
    """Parked tracks with RMS distance from their mean under DOT_RMS."""
    dot_count = 0
    for track in parked:
        rms, largest = track_spread(track)
        if rms < DOT_RMS:
            dot_count += 1
    return dot_count


def median_dot_step(tracks: list[VehicleTrack]) -> float:
    """Median distance between the dots of two frames in a row, over the ego and moving tracks, metres.
    Steps of a car standing still are left out. 0 if no car moves."""
    steps = []
    for track in tracks:
        if is_parked(track):
            continue
        xy = track.positions[:, :2]
        track_steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        steps.append(track_steps[track_steps >= STANDING_STEP])
    all_steps = np.concatenate(steps)
    if len(all_steps) == 0:
        return 0.0
    return float(np.median(all_steps))


@dataclass
class DriveSummary:
    """Numbers of one drive, for titles."""
    labeled_track_count: int
    first_frame: int
    last_frame: int
    parked_count: int
    dot_count: int  # parked tracks under DOT_RMS


def drive_summary(tracks: list[VehicleTrack]) -> DriveSummary:
    labeled_track_count = 0
    first_frame = int(tracks[0].frames[0])
    last_frame = int(tracks[0].frames[-1])
    for track in tracks:
        first_frame = min(first_frame, int(track.frames[0]))
        last_frame = max(last_frame, int(track.frames[-1]))
        if track.object_type != "Ego":
            labeled_track_count += 1
    parked = parked_tracks(tracks)
    return DriveSummary(labeled_track_count=labeled_track_count,
                        first_frame=first_frame,
                        last_frame=last_frame,
                        parked_count=len(parked),
                        dot_count=count_dots(parked))


@dataclass
class CarPose:
    """One vehicle at one position and heading, in the world."""
    track: VehicleTrack
    xy: np.ndarray  # (2,)
    yaw: float  # radians, counter-clockwise from East


def cars_at_frame(tracks: list[VehicleTrack], frame: int) -> list[CarPose]:
    """Every track that has this frame, with its position and yaw there."""
    cars = []
    for track in tracks:
        if frame < track.frames[0] or frame > track.frames[-1]:
            continue
        index = frame - track.frames[0]  # frames of a track are consecutive
        cars.append(CarPose(track=track, xy=track.positions[index, :2], yaw=float(track.yaws[index])))
    return cars


def parked_pose(track: VehicleTrack) -> CarPose:
    """A parked car at its mean position, with its mean yaw (mean of the directions)."""
    mean_xy = track.positions[:, :2].mean(axis=0)
    mean_yaw = math.atan2(float(np.sin(track.yaws).mean()), float(np.cos(track.yaws).mean()))
    return CarPose(track=track, xy=mean_xy, yaw=mean_yaw)


def car_size(track: VehicleTrack) -> tuple[float, float]:
    """Length and width of the track's box, metres. Default car size if the data has none."""
    if track.length is None or track.width is None:
        return DEFAULT_CAR_LENGTH, DEFAULT_CAR_WIDTH
    return track.length, track.width


def box_corners(car: CarPose) -> np.ndarray:
    """(5, 2): corners of the car's box from above: front left, front right, rear right, rear left, front left again."""
    length, width = car_size(car.track)
    forward = np.array([math.cos(car.yaw), math.sin(car.yaw)]) * length / 2
    left = np.array([-math.sin(car.yaw), math.cos(car.yaw)]) * width / 2
    front_left = car.xy + forward + left
    front_right = car.xy + forward - left
    rear_right = car.xy - forward - left
    rear_left = car.xy - forward + left
    return np.array([front_left, front_right, rear_right, rear_left, front_left])


def nose_segment(car: CarPose) -> np.ndarray:
    """(2, 2): the car's position, and the middle of the box's front edge."""
    length, width = car_size(car.track)
    nose = car.xy + np.array([math.cos(car.yaw), math.sin(car.yaw)]) * length / 2
    return np.array([car.xy, nose])


@dataclass
class DirectionArrow:
    """One arrow on a track, pointing in the direction of travel."""
    xy: np.ndarray  # (2,)
    angle: float  # radians, counter-clockwise from x
    step_index: int  # the arrow is between position step_index and step_index + 1 of the track


def direction_arrows(xy: np.ndarray, spacing: float) -> list[DirectionArrow]:
    """An arrow every spacing metres along the track xy (N, 2), the first at spacing / 2.
    Steps shorter than STANDING_STEP do not count: no arrows where the car stands still.
    The direction is the step, not the yaw."""
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    arrows = []
    distance = 0.0  # along the track, to the start of the step
    next_distance = spacing / 2
    for i in range(len(xy) - 1):
        step = xy[i + 1] - xy[i]
        length = float(np.hypot(step[0], step[1]))
        if length < STANDING_STEP:
            continue
        angle = math.atan2(step[1], step[0])
        while distance + length >= next_distance:
            part = (next_distance - distance) / length
            arrows.append(DirectionArrow(xy=xy[i] + part * step, angle=angle, step_index=i))
            next_distance += spacing
        distance += length
    return arrows


@dataclass
class PredictionInWorld:
    """The prediction of one sample, in the world."""
    track_id: int
    start: np.ndarray  # (2,) x, y of the car at t
    mu: np.ndarray  # (output_steps, 2) predicted x, y
    true_future: np.ndarray  # (output_steps, 2) x, y
    ellipses: list[np.ndarray] | None  # one (ELLIPSE_POINT_COUNT, 2) 1σ ellipse per output step. None: no sigma


def sigma_ellipse_in_car_frame(center: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Points of the ellipse with half axes sigma x, sigma y around center, in the car frame. (ELLIPSE_POINT_COUNT, 2)"""
    angles = np.linspace(0, 2 * math.pi, ELLIPSE_POINT_COUNT)
    x = center[0] + sigma[0] * np.cos(angles)
    y = center[1] + sigma[1] * np.sin(angles)
    return np.column_stack([x, y])


def predictions_in_world(samples: Samples, predictions: Predictions,
                         drive: str, frame: int) -> list[PredictionInWorld]:
    """The predictions of all samples of the drive with t at this frame.

    sigma is along the car's x and y axes, so the ellipses turn with the car.
    """
    sample_indices = np.nonzero((samples.drive == drive) & (samples.frame == frame))[0]
    result = []
    for sample_index in sample_indices:
        anchor_pose = samples.anchor_pose[sample_index]
        mu_car = predictions.mu[sample_index]
        future_car = samples.future[sample_index, :, :2]
        step_count = mu_car.shape[0]
        zero_yaws = np.zeros(step_count)
        mu_world, _ = car_frame_to_world(mu_car, zero_yaws, anchor_pose)
        future_world, _ = car_frame_to_world(future_car, zero_yaws, anchor_pose)

        ellipses = None
        if predictions.sigma is not None:
            ellipses = []
            for step in range(step_count):
                ellipse_car = sigma_ellipse_in_car_frame(mu_car[step], predictions.sigma[sample_index, step])
                ellipse_world, _ = car_frame_to_world(ellipse_car, np.zeros(ELLIPSE_POINT_COUNT), anchor_pose)
                ellipses.append(ellipse_world)

        result.append(PredictionInWorld(track_id=int(samples.track_id[sample_index]),
                                        start=anchor_pose[:2],
                                        mu=mu_world,
                                        true_future=future_world,
                                        ellipses=ellipses))
    return result


# Drawing: matplotlib, each function takes an axes

def track_colors(tracks: list[VehicleTrack]) -> dict[int, str]:
    """Track id -> color. Ego black, parked gray, moving tracks take TRACK_COLORS in turn, by track id."""
    colors = {}
    moving_ids = []
    for track in tracks:
        if track.object_type == "Ego":
            colors[track.track_id] = EGO_COLOR
        elif is_parked(track):
            colors[track.track_id] = PARKED_COLOR
        else:
            moving_ids.append(track.track_id)
    moving_ids.sort()
    for index, track_id in enumerate(moving_ids):
        colors[track_id] = TRACK_COLORS[index % len(TRACK_COLORS)]
    return colors


def car_key(track: VehicleTrack) -> str:
    """"ego" for the ego car, else the track id. Part of the HTML ids of the car's box and info."""
    if track.object_type == "Ego":
        return "ego"
    return str(track.track_id)


def chart_color(predictor_index: int) -> str:
    """Color of a predictor in the error chart."""
    return CHART_COLORS[predictor_index % len(CHART_COLORS)]


def chart_error_line_width(predictor_index: int) -> float:
    if predictor_index == 0:
        return CHART_FIRST_ERROR_LINE_WIDTH
    return CHART_ERROR_LINE_WIDTH


def draw_ego_label(axes: Axes, xy: np.ndarray):
    """"ego", up and right of xy."""
    axes.annotate("ego", xy=(xy[0], xy[1]), xytext=(EGO_LABEL_OFFSET, EGO_LABEL_OFFSET),
                  textcoords="offset points", fontsize=EGO_LABEL_SIZE, color=EGO_COLOR)


def draw_tracks(axes: Axes, tracks: list[VehicleTrack], colors: dict[int, str],
                line_width: float, dot_size: float, with_ego_label: bool):
    """All tracks from start to end: a dot per frame on a line. Ego label: "ego" at its last position."""
    for track in tracks:
        color = colors[track.track_id]
        xy = track.positions[:, :2]
        axes.plot(xy[:, 0], xy[:, 1], color=color, linewidth=line_width,
                  marker="o", markersize=dot_size, markeredgewidth=0)
        if with_ego_label and track.object_type == "Ego":
            draw_ego_label(axes, xy[-1])


def draw_tracks_at_frame(axes: Axes, tracks: list[VehicleTrack], frame: int, colors: dict[int, str],
                         with_ego_label: bool, arrow_spacing: float):
    """Each track up to the frame: a dot per frame on a line. After the frame: only the line, no dots.
    Direction arrows every arrow_spacing metres, on top of all tracks.
    Ego label: "ego" at its last position. All tracks must have the frame."""
    for track in tracks:
        color = colors[track.track_id]
        xy = track.positions[:, :2]
        index = frame - track.frames[0]  # frames of a track are consecutive
        axes.plot(xy[:index + 1, 0], xy[:index + 1, 1], color=color, linewidth=TRACK_LINE_WIDTH,
                  marker="o", markersize=TRACK_DOT_SIZE, markeredgewidth=0)
        axes.plot(xy[index:, 0], xy[index:, 1], color=color, linewidth=FUTURE_TRACK_LINE_WIDTH)
        if with_ego_label and track.object_type == "Ego":
            draw_ego_label(axes, xy[-1])
    for track in tracks:
        index = frame - track.frames[0]
        draw_direction_arrows(axes, track.positions[:, :2], colors[track.track_id], arrow_spacing, index,
                              f"arrow_frame_{frame}_{car_key(track)}")


def draw_direction_arrows(axes: Axes, xy: np.ndarray, color: str, spacing: float, frame_index: int, gid_prefix: str):
    """Arrows in the direction of travel, every spacing metres along the track xy (N, 2).
    Up to frame_index the track has dots: light arrows with an edge in the track's color.
    After it the track is a plain line: arrows in the track's color with a light edge.
    Each arrow is one SVG group with the id <gid_prefix>_<n>, so the site can tell arrows from track dots.
    The axes must have an equal aspect, so that the angle in metres is also the angle on screen."""
    arrows = direction_arrows(xy, spacing)
    for n in range(len(arrows)):
        arrow = arrows[n]
        marker = MarkerStyle(DIRECTION_ARROW_SHAPE, transform=Affine2D().rotate(arrow.angle), joinstyle="round")
        if arrow.step_index < frame_index:
            fill_color = DIRECTION_ARROW_LIGHT_COLOR
            edge_color = color
        else:
            fill_color = color
            edge_color = DIRECTION_ARROW_LIGHT_COLOR
        lines = axes.plot(arrow.xy[0], arrow.xy[1], linestyle="none", marker=marker, markersize=DIRECTION_ARROW_SIZE,
                          markerfacecolor=fill_color, markeredgecolor=edge_color,
                          markeredgewidth=DIRECTION_ARROW_EDGE_WIDTH)
        lines[0].set_gid(f"{gid_prefix}_{n}")


def draw_car_boxes(axes: Axes, cars: list[CarPose], colors: dict[int, str], view: str):
    """Each car: its box from above, lightly filled, and a line from its position to the nose.
    The box is one SVG group with the id car_<view>_<key>; view is "drive" or "frame_<frame>"."""
    for car in cars:
        color = colors[car.track.track_id]
        corners = box_corners(car)
        nose = nose_segment(car)
        # zorder 2 as the lines: drawn in call order, so the outline is on top of the tracks
        box = Polygon(corners[:4], closed=True, facecolor=to_rgba(color, CAR_FILL_OPACITY), edgecolor=color,
                      linewidth=CAR_LINE_WIDTH, zorder=2)
        box.set_gid(f"car_{view}_{car_key(car.track)}")
        axes.add_patch(box)
        axes.plot(nose[:, 0], nose[:, 1], color=color, linewidth=CAR_LINE_WIDTH)


def predictions_of_moving_cars(predictions: list[PredictionInWorld],
                               tracks: list[VehicleTrack]) -> list[PredictionInWorld]:
    """The predictions without those of parked cars: the map shows parked cars only as boxes."""
    parked_ids = []
    for track in parked_tracks(tracks):
        parked_ids.append(track.track_id)
    result = []
    for prediction in predictions:
        if prediction.track_id not in parked_ids:
            result.append(prediction)
    return result


def draw_predictions(axes: Axes, predictions: list[PredictionInWorld], colors: dict[int, str]):
    """1σ ellipses if there is sigma, then predicted mu on top of all ellipses: a dashed line from the car at t,
    with a white dot at the last step. All in the car's color.
    On top of all: a dark dot at the true position of the last step."""
    for prediction in predictions:
        color = colors[prediction.track_id]
        if prediction.ellipses is not None:
            for ellipse in prediction.ellipses:
                axes.plot(ellipse[:, 0], ellipse[:, 1], color=color, linewidth=SIGMA_LINE_WIDTH,
                          alpha=SIGMA_OPACITY)
    for prediction in predictions:
        color = colors[prediction.track_id]
        mu_line = np.vstack([prediction.start, prediction.mu])
        axes.plot(mu_line[:, 0], mu_line[:, 1], color=color, linewidth=MU_LINE_WIDTH, linestyle=(0, MU_DASH))
        axes.plot(prediction.mu[-1, 0], prediction.mu[-1, 1], linestyle="none", marker="o",
                  markersize=MU_END_DOT_SIZE, markerfacecolor=MU_END_DOT_FILL, markeredgecolor=color,
                  markeredgewidth=MU_END_DOT_EDGE_WIDTH)
    for prediction in predictions:
        axes.plot(prediction.true_future[-1, 0], prediction.true_future[-1, 1], linestyle="none", marker="o",
                  markersize=TRUE_END_DOT_SIZE, color=TRUE_END_DOT_COLOR, markeredgewidth=0)


def draw_drive_view(axes: Axes, tracks: list[VehicleTrack], colors: dict[int, str], arrow_spacing: float):
    """The whole drive: the ego and moving tracks with direction arrows every arrow_spacing metres,
    each parked car as one box at its mean pose, without dots."""
    moving_tracks = []  # and the ego track
    parked_cars = []
    for track in tracks:
        if is_parked(track):
            parked_cars.append(parked_pose(track))
        else:
            moving_tracks.append(track)
    draw_tracks(axes, moving_tracks, colors, TRACK_LINE_WIDTH, TRACK_DOT_SIZE, with_ego_label=True)
    for track in moving_tracks:
        last_index = len(track.frames) - 1  # dots on the whole track
        draw_direction_arrows(axes, track.positions[:, :2], colors[track.track_id], arrow_spacing, last_index,
                              f"arrow_drive_{car_key(track)}")
    draw_car_boxes(axes, parked_cars, colors, "drive")


def draw_frame_view(axes: Axes, tracks: list[VehicleTrack], frame: int, colors: dict[int, str],
                    with_ego_label: bool, arrow_spacing: float):
    """Only the cars at the frame: their boxes, and the whole tracks of the ego and moving cars,
    without dots after the frame, with direction arrows every arrow_spacing metres.
    Parked cars only as boxes. No predictions. Ego label: "ego" at the end of the ego track."""
    cars = cars_at_frame(tracks, frame)
    moving_tracks = []  # and the ego track
    for car in cars:
        if not is_parked(car.track):
            moving_tracks.append(car.track)
    draw_tracks_at_frame(axes, moving_tracks, frame, colors, with_ego_label, arrow_spacing)
    draw_car_boxes(axes, cars, colors, f"frame_{frame}")


def draw_parked_panel(axes: Axes, track: VehicleTrack, with_title: bool):
    """Positions of one parked track around their mean, 1 m x 1 m, true scale, with a DOT_RMS circle.
    Title: type, RMS and largest distance from the mean."""
    offsets = offsets_from_mean(track)
    rms, largest = track_spread(track)
    angles = np.linspace(0, 2 * math.pi, 73)
    axes.plot(DOT_RMS * np.cos(angles), DOT_RMS * np.sin(angles), color=TEXT_COLOR,
              linewidth=DOT_CIRCLE_LINE_WIDTH, linestyle=(0, DOT_CIRCLE_DASH))
    axes.plot(offsets[:, 0], offsets[:, 1], linestyle="none", marker="o", markersize=PANEL_DOT_SIZE,
              color=PARKED_COLOR, markeredgewidth=0)
    axes.set_xlim(-PANEL_HALF_SIZE, PANEL_HALF_SIZE)
    axes.set_ylim(-PANEL_HALF_SIZE, PANEL_HALF_SIZE)
    axes.set_aspect("equal")
    axes.set_xticks([-PANEL_HALF_SIZE, 0, PANEL_HALF_SIZE])
    axes.set_yticks([-PANEL_HALF_SIZE, 0, PANEL_HALF_SIZE])
    axes.tick_params(labelsize=5, colors=MUTED_COLOR, length=2)
    for spine in axes.spines.values():
        spine.set_color(AXIS_COLOR)
        spine.set_linewidth(0.5)
    if with_title:
        axes.set_title(f"{track.object_type}\nRMS {rms:.2f} m\nmax {largest:.2f} m",
                       fontsize=6, color=TEXT_COLOR)


def style_map_axes(axes: Axes):
    axes.set_facecolor(SURFACE_COLOR)
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_xlabel("x East (m)", fontsize=8, color=TEXT_COLOR)
    axes.set_ylabel("y North (m)", fontsize=8, color=TEXT_COLOR)
    axes.tick_params(labelsize=7, colors=MUTED_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=0.5)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_color(AXIS_COLOR)
        spine.set_linewidth(0.5)


# Figures

def svg_text(figure: Figure) -> str:
    """The figure as SVG text, without a date in it."""
    buffer = io.StringIO()
    figure.savefig(buffer, format="svg", metadata={"Date": None})
    return buffer.getvalue()


def map_height(tracks: list[VehicleTrack]) -> float:
    """Height of the map in inches, from the drive's shape, between 4 and 12."""
    all_xy = np.concatenate([track.positions[:, :2] for track in tracks])
    extent_x = all_xy[:, 0].max() - all_xy[:, 0].min()
    extent_y = all_xy[:, 1].max() - all_xy[:, 1].min()
    return min(max(FIGURE_WIDTH * extent_y / max(extent_x, 1.0), 4.0), 12.0)


def direction_arrow_spacing(tracks: list[VehicleTrack]) -> float:
    """Metres along a track between two direction arrows: DIRECTION_ARROW_GAP on a map of FIGURE_WIDTH x map_height() that shows the whole drive."""
    all_xy = np.concatenate([track.positions[:, :2] for track in tracks])
    extent_x = max(all_xy[:, 0].max() - all_xy[:, 0].min(), 1.0)
    extent_y = max(all_xy[:, 1].max() - all_xy[:, 1].min(), 1.0)
    metres_per_inch = max(extent_x / FIGURE_WIDTH, extent_y / map_height(tracks))
    return DIRECTION_ARROW_GAP * metres_per_inch


@dataclass
class MapSvg:
    """SVG text of a map, the area it shows, and the box of the scene, in m."""
    svg: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    scene_x_min: float  # box of everything drawn in both views: tracks, boxes, predictions; not the labels
    scene_x_max: float
    scene_y_min: float
    scene_y_max: float


def site_map_axes(figure: Figure, gid: str) -> Axes:
    """Axes that fill the whole figure: transparent, no ticks, no grid. gid is the id of its group in the SVG."""
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_gid(gid)
    axes.set_aspect("equal", adjustable="datalim")
    axes.axis("off")
    return axes


def site_map_svg(tracks: list[VehicleTrack], frames: list[int],
                 predictions_world_by_frame: dict[int, dict[str, list[PredictionInWorld]]]) -> MapSvg:
    """The map of one drive for the site, as SVG with groups on top of each other:
    axes_drive with the drive view. Per frame axes_frame_<frame> with the frame view,
    and axes_predictions_<frame>_<predictor> with mu, the 1σ ellipses and the true end dots of each predictor.
    All show the same area, so the page can show some of them and switch without moving the map.
    predictions_world_by_frame: frame -> predictor -> predictions."""
    figure = Figure(figsize=(FIGURE_WIDTH, map_height(tracks)), facecolor="none")
    colors = track_colors(tracks)
    arrow_spacing = direction_arrow_spacing(tracks)
    drive_axes = site_map_axes(figure, "axes_drive")
    draw_drive_view(drive_axes, tracks, colors, arrow_spacing)
    all_axes = [drive_axes]
    for frame in frames:
        predictions_world_by_predictor = predictions_world_by_frame[frame]
        frame_axes = site_map_axes(figure, f"axes_frame_{frame}")
        draw_frame_view(frame_axes, tracks, frame, colors, with_ego_label=True, arrow_spacing=arrow_spacing)
        predictors = list(predictions_world_by_predictor.keys())
        all_axes.append(frame_axes)
        for predictor in predictors:
            predictions_axes = site_map_axes(figure, f"axes_predictions_{frame}_{predictor}")
            draw_predictions(predictions_axes,
                             predictions_of_moving_cars(predictions_world_by_predictor[predictor], tracks), colors)
            all_axes.append(predictions_axes)

    # same area in all groups: each axes also takes the data boxes of the others
    data_boxes = []
    for axes in all_axes:
        data_boxes.append(axes.dataLim.frozen())
    for axes in all_axes:
        for data_box in data_boxes:
            axes.update_datalim(data_box.corners())
    svg = svg_text(figure)
    # read the limits after drawing: the equal aspect changes them while drawing
    x_min, x_max = drive_axes.get_xlim()
    y_min, y_max = drive_axes.get_ylim()
    for axes in all_axes:
        limits = list(axes.get_xlim()) + list(axes.get_ylim())
        if not np.allclose(limits, [x_min, x_max, y_min, y_max]):
            raise ValueError(f"the groups show different areas: {drive_axes.get_gid()} "
                             f"{[x_min, x_max, y_min, y_max]}, {axes.get_gid()} {limits}")
    scene = drive_axes.dataLim  # box of all lines and fills of all groups
    return MapSvg(svg, float(x_min), float(x_max), float(y_min), float(y_max),
                  float(scene.xmin), float(scene.xmax), float(scene.ymin), float(scene.ymax))


def world_bev_svg(tracks: list[VehicleTrack], frame: int | None,
                  predictions_world: list[PredictionInWorld]) -> str:
    """The map of one drive as SVG with axes, for plots/. Without a frame the drive view, with a frame the frame view."""
    figure = Figure(figsize=(FIGURE_WIDTH, map_height(tracks)), layout="constrained", facecolor=SURFACE_COLOR)
    axes = figure.add_subplot()
    style_map_axes(axes)
    colors = track_colors(tracks)
    arrow_spacing = direction_arrow_spacing(tracks)
    if frame is None:
        draw_drive_view(axes, tracks, colors, arrow_spacing)
    else:
        draw_frame_view(axes, tracks, frame, colors, with_ego_label=True, arrow_spacing=arrow_spacing)
        draw_predictions(axes, predictions_of_moving_cars(predictions_world, tracks), colors)
    return svg_text(figure)


def parked_panels_svg(parked: list[VehicleTrack]) -> str:
    """One panel per parked track, PANELS_PER_ROW in a row, as SVG text."""
    row_count = math.ceil(len(parked) / PANELS_PER_ROW)
    figure = Figure(figsize=(FIGURE_WIDTH, row_count * PANEL_ROW_HEIGHT), layout="constrained",
                    facecolor=SURFACE_COLOR)
    panel_axes = figure.subplots(row_count, PANELS_PER_ROW, squeeze=False)
    for panel_index in range(row_count * PANELS_PER_ROW):
        axes = panel_axes[panel_index // PANELS_PER_ROW, panel_index % PANELS_PER_ROW]
        if panel_index < len(parked):
            axes.set_facecolor(SURFACE_COLOR)
            draw_parked_panel(axes, parked[panel_index], with_title=True)
        else:
            axes.axis("off")
    return svg_text(figure)


def parked_panel_svg(track: VehicleTrack) -> str:
    """The panel of one parked track, without title, as SVG text."""
    figure = Figure(figsize=(PANEL_SIZE, PANEL_SIZE), layout="constrained", facecolor=SURFACE_COLOR)
    axes = figure.add_subplot()
    axes.set_facecolor(SURFACE_COLOR)
    draw_parked_panel(axes, track, with_title=False)
    return svg_text(figure)


def error_chart_svg(seconds_ahead: np.ndarray, errors: list[np.ndarray],
                    sigma_radii: list[np.ndarray | None]) -> str:
    """Error per output step of each predictor (solid), and its 1σ radius toward the true position (dashed).

    seconds_ahead: (output_steps,). errors, sigma_radii: one (output_steps,) array per predictor, in metres.
    sigma_radii of a predictor without sigma is None. One color per predictor, chart_color().
    Returns SVG text.
    """
    figure = Figure(figsize=(CHART_WIDTH, CHART_HEIGHT), layout="constrained", facecolor=SURFACE_COLOR)
    axes = figure.add_subplot()
    axes.set_facecolor(SURFACE_COLOR)
    for predictor_index in range(len(errors)):
        color = chart_color(predictor_index)
        axes.plot(seconds_ahead, errors[predictor_index], color=color,
                  linewidth=chart_error_line_width(predictor_index))
        if sigma_radii[predictor_index] is not None:
            axes.plot(seconds_ahead, sigma_radii[predictor_index], color=color, linewidth=CHART_SIGMA_LINE_WIDTH,
                      linestyle=(0, CHART_SIGMA_DASH))
    axes.set_xlim(0, seconds_ahead[-1])
    axes.set_ylim(bottom=0)
    axes.set_xlabel("seconds after t", fontsize=8, color=TEXT_COLOR)
    axes.set_ylabel("m", fontsize=8, color=TEXT_COLOR)
    axes.tick_params(labelsize=7, colors=MUTED_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=0.5)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_color(AXIS_COLOR)
        spine.set_linewidth(0.5)
    return svg_text(figure)


def write_thumbnail_png(png_path: str, tracks: list[VehicleTrack]) -> tuple[int, int]:
    """The whole drive, no axes, no text. Returns width and height in pixels."""
    figure = Figure(figsize=(THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT), facecolor=SURFACE_COLOR)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_aspect("equal", adjustable="datalim")
    axes.axis("off")
    draw_tracks(axes, tracks, track_colors(tracks), THUMBNAIL_TRACK_LINE_WIDTH, THUMBNAIL_TRACK_DOT_SIZE,
                with_ego_label=False)
    figure.savefig(png_path, dpi=THUMBNAIL_DPI)
    return round(THUMBNAIL_WIDTH * THUMBNAIL_DPI), round(THUMBNAIL_HEIGHT * THUMBNAIL_DPI)


# Script

def tracks_of_drive(tracks: list[VehicleTrack], drive: str) -> list[VehicleTrack]:
    result = []
    for track in tracks:
        if track.drive == drive:
            result.append(track)
    if len(result) == 0:
        raise ValueError(f"no tracks for drive {drive}")
    return result


def split_of_drive(drive: str) -> str:
    if drive in VALIDATION_DRIVES:
        return "validation"
    if drive in TEST_DRIVES:
        return "test"
    return "training"


def print_parked_table(parked: list[VehicleTrack]):
    print(f"parked tracks (all positions within {PARKED_SPREAD:g} m of their mean):")
    print(f"{'track':>5}  {'type':<5} {'frames':>6} {'RMS m':>6} {'max m':>6}")
    for track in parked:
        rms, largest = track_spread(track)
        print(f"{track.track_id:>5}  {track.object_type:<5} {len(track.frames):>6} {rms:>6.2f} {largest:>6.2f}")
    print(f"{count_dots(parked)} of {len(parked)} under {DOT_RMS:g} m RMS")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drive", default=TEST_DRIVES[0], help=f"drive to plot (default: {TEST_DRIVES[0]})")
    parser.add_argument("--frame", type=int, default=None,
                        help="show only the cars at this frame (frame view), not the whole drive")
    parser.add_argument("--predictor", default=None,
                        help="also show the predictions made at --frame, from predictions/<predictor>_<split>.npz")
    args = parser.parse_args()
    if args.predictor is not None and args.frame is None:
        parser.error("--predictor needs --frame")

    tracks = tracks_of_drive(read_vehicle_tracks(), args.drive)
    summary = drive_summary(tracks)
    print(f"{args.drive}: {summary.labeled_track_count} labeled tracks and the ego car, "
          f"frames {summary.first_frame}-{summary.last_frame}")
    parked = parked_tracks(tracks)
    print_parked_table(parked)

    predictions_world = []
    if args.predictor is not None:
        split = split_of_drive(args.drive)
        samples = read_samples(split)
        predictions = load_predictions(args.predictor, split, samples.past.shape[0], samples.future.shape[1])
        predictions_world = predictions_in_world(samples, predictions, args.drive, args.frame)
        print(f"frame {args.frame}: {len(predictions_world)} samples with t at this frame ({split} split)")

    name = f"world_bev_{args.drive}"
    if args.frame is not None:
        name += f"_frame{args.frame}"
    if args.predictor is not None:
        name += f"_{args.predictor}"
    os.makedirs(PLOTS_DIR, exist_ok=True)
    map_path = os.path.join(PLOTS_DIR, name + ".svg")
    with open(map_path, "w") as f:
        f.write(world_bev_svg(tracks, args.frame, predictions_world))
    print(f"wrote {map_path}")
    if len(parked) > 0:
        panels_path = os.path.join(PLOTS_DIR, f"world_bev_{args.drive}_parked.svg")
        with open(panels_path, "w") as f:
            f.write(parked_panels_svg(parked))
        print(f"wrote {panels_path}")


if __name__ == "__main__":
    main()
