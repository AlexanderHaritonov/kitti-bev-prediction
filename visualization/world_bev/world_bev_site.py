"""Static website of the world BEV maps: an index page with one thumbnail per drive, and one page per drive.

The index page also has the intro with the popups of the baselines (templates/intro.html, popups.html) and a headline result.

A drive page shows the map, zoomable (svg-pan-zoom). A selector on the page shows the map
in one of its modes: the whole drive, or one frame with the predictions made at that frame.
In frame mode a selector "Prediction method" shows the predictions of one predictor (--predictors).
The frames: first the one with the most turning samples (then the most samples, then the earliest),
then up to MAX_ADDITIONAL_FRAMES more with at least MIN_MOVING_CARS moving cars, spread over the drive.
A click on a car's box shows its info next to the map: for a parked car its jitter around the mean, for the ego car
and the moving cars at the frame their motion and the scores of each predictor (car_info.py). Until then the panel shows the intro.
The legend and all text are HTML. The SVGs and thumbnails come from plot_world_bev.py.
Pages come from the Jinja templates in templates/; the CSS files and map_zoom.js are copied as they are (STATIC_FILES).
The About page explains the data, the prediction methods and the scores, with a table of the scores per split and group,
and a chart per group of the mean error at each output step (error against horizon).

Output: site/world_bev/: index.html, about.html, style.css, popup.css, popup_kalman.css, map_zoom.js, drives/drive_<number>.html, thumbnails/drive_<number>.png
Upload: wrangler pages deploy site (this site is then under /world_bev/)
Reads samples/vehicle_poses_world.csv, samples/samples_<split>.npz and predictions/<predictor>_<split>.npz.
"""
import argparse
import math
import os
import re
import shutil
from dataclasses import dataclass

import jinja2
import numpy as np

import visualization.world_bev.car_info as car_info
import visualization.world_bev.plot_world_bev as world_bev
from data_model.data_classes import Predictions, Samples, VehicleTrack
from data_model.poses_io import read_vehicle_tracks
from data_model.predictions_io import load_predictions
from data_model.samples_io import read_samples
from evaluation.constant_baselines import VELOCITY_STEPS
from evaluation.error_horizon import mean_error_per_step
from evaluation.kalman_speed_baseline import FAST_FROM_SPEED, SLOW_FROM_SPEED
from evaluation.metrics import (MOVING_DISPLACEMENT_THRESHOLD, TURN_YAW_CHANGE_THRESHOLD, average_displacement_error,
                                final_displacement_error, negative_log_likelihood, one_sigma_coverage, sample_groups)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SITE_DIR = os.path.join(PROJECT_DIR, "site", "world_bev")
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
STATIC_FILES = ["style.css", "popup.css", "popup_kalman.css", "map_zoom.js"]  # copied from TEMPLATES_DIR into the site as they are
SVG_PAN_ZOOM_URL = "https://cdn.jsdelivr.net/npm/svg-pan-zoom@3.6.1/dist/svg-pan-zoom.min.js"
DEFAULT_PREDICTORS = ["kalman", "kalman_speed", "constant_velocity"]
PREDICTOR_NAMES = {  # predictor -> name in the "Prediction method" selector
    "constant_position": "Constant position",
    "constant_velocity": "Constant velocity",
    "kalman": "Kalman, fixed process variance",
    "kalman_speed": "Kalman, speed-dependent process variance",
}

SCORE_SPLITS = ["test"]  # one scores table per split on the About page
SCORE_GROUP_NAMES = {  # group of sample_groups() -> its name in the tables. "not moving": not the parked cars of the map
    "all": "all",
    "parked": "not moving",
    "moving": "moving",
    "turning": "turning",
}

MAX_ADDITIONAL_FRAMES = 4  # frames after the one with the most turning samples
MIN_SECONDS_BETWEEN_FRAMES = 4.0  # between any two frames of a drive
MIN_MOVING_CARS = 2  # in each additional frame, the ego car counted

SWATCH_WIDTH = 28  # px
SWATCH_HEIGHT = 14  # px
LEGEND_SCALE = 1.0  # px per point of the plot marks: the swatches show the marks at their size on the map


# Legend: data for the macros in legend.html. Sizes in px.

@dataclass
class SwatchLine:
    color: str
    width: float
    x_start: float
    x_end: float
    y: float
    dash: str | None  # SVG stroke-dasharray
    opacity: float


@dataclass
class SwatchDot:
    color: str
    x: float
    y: float
    radius: float
    edge_color: str | None
    edge_width: float


@dataclass
class SwatchEllipse:
    color: str
    x: float
    y: float
    radius_x: float
    radius_y: float
    width: float
    opacity: float


@dataclass
class LegendEntry:
    label: str
    lines: list[SwatchLine]
    dots: list[SwatchDot]
    ellipses: list[SwatchEllipse]
    tooltip: str = ""  # longer text, shown on hover
    css_class: str = ""  # class of the list item, for the rules in the page head


def swatch_line(color: str, line_width: float, x_start: float, x_end: float,
                dash: tuple[float, float] | None = None, opacity: float = 1.0) -> SwatchLine:
    """A horizontal line through the middle of the swatch. line_width and dash in points of the plot."""
    dash_text = None
    if dash is not None:
        dash_text = f"{dash[0] * LEGEND_SCALE:g} {dash[1] * LEGEND_SCALE:g}"
    return SwatchLine(color=color, width=round(line_width * LEGEND_SCALE, 2), x_start=x_start, x_end=x_end,
                      y=SWATCH_HEIGHT / 2, dash=dash_text, opacity=opacity)


def swatch_dot(color: str, diameter: float, x: float,
               edge_color: str | None = None, edge_width: float = 0.0) -> SwatchDot:
    """A filled circle on the middle line of the swatch. diameter and edge_width in points of the plot."""
    return SwatchDot(color=color, x=x, y=SWATCH_HEIGHT / 2, radius=round(diameter * LEGEND_SCALE / 2, 2),
                     edge_color=edge_color, edge_width=round(edge_width * LEGEND_SCALE, 2))


def swatch_ellipse(color: str, line_width: float, opacity: float) -> SwatchEllipse:
    """An ellipse outline in the middle of the swatch. line_width in points of the plot."""
    return SwatchEllipse(color=color, x=SWATCH_WIDTH / 2, y=SWATCH_HEIGHT / 2,
                         radius_x=SWATCH_WIDTH / 2 - 4, radius_y=SWATCH_HEIGHT / 2 - 3,
                         width=round(line_width * LEGEND_SCALE, 2), opacity=opacity)


# Legend entries, one per mark of the map

def legend_track(color: str, label: str) -> LegendEntry:
    """A track: a line with a dot per frame."""
    dots = []
    for x in [7, 14, 21]:
        dots.append(swatch_dot(color, world_bev.TRACK_DOT_SIZE, x))
    return LegendEntry(label=label,
                       lines=[swatch_line(color, world_bev.TRACK_LINE_WIDTH, 2, SWATCH_WIDTH - 2)],
                       dots=dots,
                       ellipses=[])


def legend_ego() -> LegendEntry:
    return legend_track(world_bev.EGO_COLOR, "ego car")


def legend_moving() -> LegendEntry:
    """Three short pieces of track, in the first three track colors."""
    lines = []
    dots = []
    for index in range(3):
        color = world_bev.TRACK_COLORS[index]
        x_start = 2 + index * 8
        lines.append(swatch_line(color, world_bev.TRACK_LINE_WIDTH, x_start, x_start + 8))
        dots.append(swatch_dot(color, world_bev.TRACK_DOT_SIZE, x_start + 4))
    return LegendEntry(label="moving vehicles",
                       lines=lines,
                       dots=dots,
                       ellipses=[],
                       tooltip=f"moving vehicles, one color per track, {len(world_bev.TRACK_COLORS)} colors in turn")


def legend_future_track() -> LegendEntry:
    """The track after the frame: a line without dots, in black as the ego car's."""
    return LegendEntry(label="track after the frame",
                       lines=[swatch_line(world_bev.EGO_COLOR, world_bev.FUTURE_TRACK_LINE_WIDTH, 2, SWATCH_WIDTH - 2)],
                       dots=[],
                       ellipses=[],
                       tooltip="the track after the frame, in the vehicle's color")


def ahead_text(output_steps: int, seconds_per_step: float) -> str:
    """15, 0.1035 -> "15 frames (1.55 s)\""""
    return f"{output_steps} frames ({output_steps * seconds_per_step:.2f} s)"


def legend_mu(output_steps: int, seconds_per_step: float) -> LegendEntry:
    """A dashed line with the end dot at its right end."""
    end_dot_x = SWATCH_WIDTH - 2 - world_bev.MU_END_DOT_SIZE * LEGEND_SCALE / 2
    dash = (world_bev.MU_DASH[0] * world_bev.MU_LINE_WIDTH, world_bev.MU_DASH[1] * world_bev.MU_LINE_WIDTH)  # in points
    return LegendEntry(label=f"predicted μ, {output_steps} frames ahead",
                       lines=[swatch_line(world_bev.MUTED_COLOR, world_bev.MU_LINE_WIDTH, 2, end_dot_x, dash)],
                       dots=[swatch_dot(world_bev.MU_END_DOT_FILL, world_bev.MU_END_DOT_SIZE, end_dot_x,
                                        world_bev.MUTED_COLOR, world_bev.MU_END_DOT_EDGE_WIDTH)],
                       ellipses=[],
                       tooltip=f"predicted mean position per step, in the vehicle's color; "
                               f"the white dot is {ahead_text(output_steps, seconds_per_step)} ahead")


def legend_sigma() -> LegendEntry:
    return LegendEntry(label="1σ per step",
                       lines=[],
                       dots=[],
                       ellipses=[swatch_ellipse(world_bev.MUTED_COLOR, world_bev.SIGMA_LINE_WIDTH,
                                                world_bev.SIGMA_OPACITY)],
                       tooltip="1σ ellipse, one per step, in the vehicle's color",
                       css_class="sigma-entry")


def legend_true_end(output_steps: int, seconds_per_step: float) -> LegendEntry:
    return LegendEntry(label=f"true position {output_steps} frames ahead",
                       lines=[],
                       dots=[swatch_dot(world_bev.TRUE_END_DOT_COLOR, world_bev.TRUE_END_DOT_SIZE, SWATCH_WIDTH / 2)],
                       ellipses=[],
                       tooltip=f"where the vehicle really was {ahead_text(output_steps, seconds_per_step)} "
                               f"after the frame; the distance to the white dot is the FDE")


def drive_legend_entries() -> list[LegendEntry]:
    """Legend of the drive mode."""
    return [legend_ego(), legend_moving()]


def frame_legend_entries(with_sigma: bool, output_steps: int, seconds_per_step: float) -> list[LegendEntry]:
    """Legend of the frame mode: also the predictions."""
    entries = [legend_ego(), legend_moving(), legend_future_track(),
               legend_mu(output_steps, seconds_per_step), legend_true_end(output_steps, seconds_per_step)]
    if with_sigma:
        entries.append(legend_sigma())
    return entries


# Legend of the error chart in the info panel

def legend_chart_predictor(predictor_index: int, label: str) -> LegendEntry:
    """The predictor's error line in the chart: its color and width."""
    return LegendEntry(label=label,
                       lines=[swatch_line(world_bev.chart_color(predictor_index),
                                          world_bev.chart_error_line_width(predictor_index), 2, SWATCH_WIDTH - 2)],
                       dots=[],
                       ellipses=[])


def chart_legend_entries(with_sigma: bool) -> list[LegendEntry]:
    """Error and 1σ radius, gray: each predictor has its own color."""
    entries = [LegendEntry(label="error",
                           lines=[swatch_line(world_bev.MUTED_COLOR, world_bev.CHART_ERROR_LINE_WIDTH,
                                              2, SWATCH_WIDTH - 2)],
                           dots=[],
                           ellipses=[],
                           tooltip="distance from μ to the true position, in the predictor's color")]
    if with_sigma:
        entries.append(LegendEntry(label="1σ toward the true position",
                                   lines=[swatch_line(world_bev.MUTED_COLOR, world_bev.CHART_SIGMA_LINE_WIDTH,
                                                      2, SWATCH_WIDTH - 2, world_bev.CHART_SIGMA_DASH)],
                                   dots=[],
                                   ellipses=[],
                                   tooltip="radius of the 1σ ellipse in the direction of the true position, "
                                           "in the predictor's color"))
    return entries


# Pages

@dataclass
class DriveCard:
    """One thumbnail on the index page."""
    file_name: str  # of the drive page and the thumbnail, without extension
    label: str
    labeled_track_count: int
    first_frame: int | None  # the frame the page opens with. None: no samples
    frame_count: int
    thumbnail_width: int  # px
    thumbnail_height: int  # px


@dataclass
class Headline:
    """The result on the index page: the FDE of the moving samples of the test split."""
    test_drive_count: int
    seconds_ahead: float  # of the last output step
    kalman_fde: float  # m
    constant_velocity_fde: float  # m
    sample_count: int  # moving samples


@dataclass
class FrameEntry:
    """One frame in the mode selector of a drive page."""
    frame: int
    vehicle_count: int  # cars at the frame, the ego car included
    ego_xy: tuple[float, float] | None  # the view moves to it; None: no ego car at the frame


def drive_label(drive: str) -> str:
    """2011_09_26_drive_0011 -> drive 0011"""
    return "drive " + drive.split("_drive_")[1]


def drive_file_name(drive: str) -> str:
    """2011_09_26_drive_0011 -> drive_0011"""
    return "drive_" + drive.split("_drive_")[1]


def inline_svg(svg: str) -> str:
    """The <svg> element of an SVG file, for putting into HTML: no XML header, no width and height (CSS sets them)."""
    start = svg.index("<svg")
    root_end = svg.index(">", start)
    root_tag = re.sub(r'\s(width|height)="[^"]*"', "", svg[start:root_end])
    return root_tag + svg[root_end:]


@dataclass
class CarPanels:
    """Data of the info panel of a drive page."""
    parked: list[car_info.ParkedCarInfo]  # all parked cars of the drive
    moving: list[car_info.MovingCarInfo]  # the ego car and the moving cars at each frame
    parked_panel_svgs: dict[str, str]  # car key -> SVG of its jitter panel
    error_chart_svgs: dict[str, str]  # car key -> SVG of its error chart, only cars with a sample


def car_panels(tracks: list[VehicleTrack], drive: str, frames: list[int], samples: Samples,
               predictions_by_predictor: dict[str, Predictions]) -> CarPanels:
    """Info of every car the page can show. No frames: no samples, only the parked cars."""
    colors = world_bev.track_colors(tracks)
    parked = []
    parked_panel_svgs = {}
    for track in world_bev.parked_tracks(tracks):
        info = car_info.parked_car_info(track, colors[track.track_id])
        parked.append(info)
        parked_panel_svgs[info.key] = inline_svg(world_bev.parked_panel_svg(track))

    moving = []
    error_chart_svgs = {}
    seconds_ahead = (np.arange(samples.future.shape[1]) + 1) * samples.seconds_per_step
    for frame in frames:
        cars = world_bev.cars_at_frame(tracks, frame)
        ego = None
        for car in cars:
            if car.track.object_type == "Ego":
                ego = car
        for car in cars:
            if world_bev.is_parked(car.track):
                continue
            info = car_info.moving_car_info(car, ego, colors[car.track.track_id], drive, frame, samples,
                                            predictions_by_predictor)
            moving.append(info)
            if len(info.scores) > 0:
                errors = []
                sigma_radii = []
                for scores in info.scores:
                    errors.append(scores.errors)
                    sigma_radii.append(scores.sigma_radii)
                error_chart_svgs[info.key] = inline_svg(world_bev.error_chart_svg(seconds_ahead, errors, sigma_radii))
    return CarPanels(parked=parked, moving=moving, parked_panel_svgs=parked_panel_svgs,
                     error_chart_svgs=error_chart_svgs)


# About page

@dataclass
class ScoreRow:
    """One predictor on one group of samples."""
    predictor_name: str
    ade: float  # m
    fde: float  # m
    nll: float | None  # None: the predictor has no sigma
    coverage: float | None  # share, 0 to 1. None: the predictor has no sigma


@dataclass
class ScoreGroup:
    """One group of samples in a scores table, with a row per predictor."""
    name: str
    sample_count: int
    rows: list[ScoreRow]
    error_chart_svg: str  # inline SVG: the mean error at each output step, one line per predictor


@dataclass
class ScoreTable:
    """The scores of one split."""
    split: str
    drive_labels: list[str]  # the drives of the split
    drive_file_names: list[str]  # of their pages, without extension
    sample_count: int
    groups: list[ScoreGroup]


def score_table(split: str, drives: list[str], samples: Samples, predictions_by_predictor: dict[str, Predictions],
                predictors: list[str]) -> ScoreTable:
    """ADE, FDE, NLL and 1σ coverage of each predictor, for each group of SCORE_GROUP_NAMES. Empty groups are left out.

    Each group also gets the error chart of the info panel, with the mean error at each output step and no 1σ lines.
    """
    future_xy = samples.future[:, :, :2]
    seconds_ahead = (np.arange(samples.future.shape[1]) + 1) * samples.seconds_per_step
    masks = sample_groups(samples)
    groups = []
    for group in SCORE_GROUP_NAMES:
        mask = masks[group]
        sample_count = int(mask.sum())
        if sample_count == 0:
            continue
        rows = []
        errors = []
        sigma_radii = []
        for predictor in predictors:
            errors.append(mean_error_per_step(predictions_by_predictor[predictor].mu, future_xy, mask))
            sigma_radii.append(None)
            mu = predictions_by_predictor[predictor].mu[mask]
            sigma = predictions_by_predictor[predictor].sigma
            nll = None
            coverage = None
            if sigma is not None:
                nll = negative_log_likelihood(mu, sigma[mask], future_xy[mask])
                coverage = one_sigma_coverage(mu, sigma[mask], future_xy[mask])
            rows.append(ScoreRow(predictor_name=PREDICTOR_NAMES[predictor],
                                 ade=average_displacement_error(mu, future_xy[mask]),
                                 fde=final_displacement_error(mu, future_xy[mask]),
                                 nll=nll,
                                 coverage=coverage))
        error_chart_svg = inline_svg(world_bev.error_chart_svg(seconds_ahead, errors, sigma_radii))
        groups.append(ScoreGroup(name=SCORE_GROUP_NAMES[group], sample_count=sample_count, rows=rows,
                                 error_chart_svg=error_chart_svg))

    drive_labels = []
    drive_file_names = []
    for drive in drives:
        if world_bev.split_of_drive(drive) == split:
            drive_labels.append(drive_label(drive))
            drive_file_names.append(drive_file_name(drive))
    return ScoreTable(split=split, drive_labels=drive_labels, drive_file_names=drive_file_names,
                      sample_count=samples.past.shape[0], groups=groups)


def write_about_page(about_template: jinja2.Template, drives: list[str], samples_by_split: dict[str, Samples],
                     predictions_by_split: dict[str, dict[str, Predictions]], predictors: list[str],
                     chart_predictor_entries: dict[str, LegendEntry], out_dir: str):
    """The About page: the thanks, the data, the prediction methods, the scores, the tables and charts, the credits.

    chart_predictor_entries: the legend entries of the predictors in the error chart, as on the drive pages.
    """
    samples = samples_by_split["training"]  # all splits have the same steps
    input_steps = samples.past.shape[1]
    output_steps = samples.future.shape[1]
    score_tables = []
    for split in SCORE_SPLITS:
        score_tables.append(score_table(split, drives, samples_by_split[split], predictions_by_split[split],
                                        predictors))
    split_drive_labels = {"training": [], "validation": [], "test": []}
    for drive in drives:
        split_drive_labels[world_bev.split_of_drive(drive)].append(drive_label(drive))
    horizon_legend_entries = []
    for predictor in predictors:
        horizon_legend_entries.append(chart_predictor_entries[predictor])

    page = about_template.render(root="",
                                 drive_count=len(drives),
                                 split_drive_labels=split_drive_labels,
                                 input_steps=input_steps,
                                 output_steps=output_steps,
                                 seconds_per_step=samples.seconds_per_step,
                                 past_seconds=(input_steps - 1) * samples.seconds_per_step,
                                 future_seconds=output_steps * samples.seconds_per_step,
                                 parked_spread=world_bev.PARKED_SPREAD,
                                 predictor_names=PREDICTOR_NAMES,
                                 velocity_steps=VELOCITY_STEPS,
                                 slow_from_speed=SLOW_FROM_SPEED,
                                 fast_from_speed=FAST_FROM_SPEED,
                                 moving_displacement=MOVING_DISPLACEMENT_THRESHOLD,
                                 turn_degrees=math.degrees(TURN_YAW_CHANGE_THRESHOLD),
                                 score_tables=score_tables,
                                 predictors=predictors,
                                 horizon_legend_entries=horizon_legend_entries,
                                 swatch_width=SWATCH_WIDTH,
                                 swatch_height=SWATCH_HEIGHT)
    about_path = os.path.join(out_dir, "about.html")
    with open(about_path, "w") as f:
        f.write(page)
    print(f"wrote {about_path}")


def template_environment() -> jinja2.Environment:
    return jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES_DIR),
                              autoescape=True,
                              undefined=jinja2.StrictUndefined,
                              trim_blocks=True,
                              lstrip_blocks=True)


# Script

def frame_with_most_turning_samples(samples: Samples, drive: str) -> int | None:
    """Frame of t with the most turning samples of the drive; if tied, the most samples, then the earliest.

    None: the drive has no samples.
    """
    turning = sample_groups(samples)["turning"]
    sample_indices = np.nonzero(samples.drive == drive)[0]
    frames = samples.frame[sample_indices]
    turning_of_drive = turning[sample_indices]
    best_frame = None
    best_turning_count = -1
    best_sample_count = -1
    for frame in np.unique(frames):  # ascending, so ties keep the earliest
        at_frame = frames == frame
        turning_count = int((turning_of_drive & at_frame).sum())
        sample_count = int(at_frame.sum())
        if (turning_count, sample_count) > (best_turning_count, best_sample_count):
            best_frame = int(frame)
            best_turning_count = turning_count
            best_sample_count = sample_count
    return best_frame


def additional_frames(samples: Samples, drive: str, first_frame: int, min_moving_cars: int) -> list[int]:
    """Up to MAX_ADDITIONAL_FRAMES more frames of t, each with at least min_moving_cars moving cars, the ego car counted.

    Candidates: these frames, at least MIN_SECONDS_BETWEEN_FRAMES from first_frame.
    Greedy, spread over the drive. Choose: the earliest and the latest candidate, then the candidate farthest
    from its nearest chosen frame (first_frame included), if tied the earliest.
    Drop: while two chosen frames are less than MIN_SECONDS_BETWEEN_FRAMES apart, drop the additional frame
    in such a pair with the smallest sum of distances to the other chosen frames. first_frame stays.
    Returned in frame order.
    """
    groups = sample_groups(samples)
    sample_indices = np.nonzero(samples.drive == drive)[0]
    frames = samples.frame[sample_indices]
    moving = groups["moving"][sample_indices]
    min_frames_apart = MIN_SECONDS_BETWEEN_FRAMES / samples.seconds_per_step

    candidates = []  # ascending
    for frame in np.unique(frames):
        moving_count = int((moving & (frames == frame)).sum())
        if moving_count >= min_moving_cars and abs(frame - first_frame) >= min_frames_apart:
            candidates.append(int(frame))

    # Choose
    chosen = []  # the additional frames
    if len(candidates) >= 1:
        chosen.append(candidates[0])
    if len(candidates) >= 2:
        chosen.append(candidates[-1])
    while len(chosen) < MAX_ADDITIONAL_FRAMES and len(chosen) < len(candidates):
        farthest_frame = None
        farthest_distance = -1
        for frame in candidates:  # ascending, so ties keep the earliest
            if frame in chosen:
                continue
            nearest_distance = abs(frame - first_frame)
            for chosen_frame in chosen:
                nearest_distance = min(nearest_distance, abs(frame - chosen_frame))
            if nearest_distance > farthest_distance:
                farthest_frame = frame
                farthest_distance = nearest_distance
        chosen.append(farthest_frame)

    # Drop
    while True:
        all_frames = [first_frame] + chosen
        too_close = []  # additional frames less than min_frames_apart from another chosen frame
        for frame in chosen:
            for other_frame in all_frames:
                if other_frame != frame and abs(frame - other_frame) < min_frames_apart:
                    too_close.append(frame)
                    break
        if len(too_close) == 0:
            break
        drop_frame = None
        smallest_sum = None
        for frame in too_close:
            distance_sum = 0
            for other_frame in all_frames:
                distance_sum += abs(frame - other_frame)
            if smallest_sum is None or distance_sum < smallest_sum:
                drop_frame = frame
                smallest_sum = distance_sum
        chosen.remove(drop_frame)
    return sorted(chosen)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictors", nargs="+", default=DEFAULT_PREDICTORS,
                        help=f"predictions to show (default: {' '.join(DEFAULT_PREDICTORS)})")
    parser.add_argument("--out-dir", default=SITE_DIR, help="folder of the site (default: site/world_bev)")
    args = parser.parse_args()
    for predictor in args.predictors:
        if predictor not in PREDICTOR_NAMES:
            raise ValueError(f"no name for predictor {predictor} in PREDICTOR_NAMES")
    return args


def drives_of_tracks(all_tracks: list[VehicleTrack]) -> list[str]:
    """All drives, sorted. Stops if two drives get the same file name."""
    drives = []
    for track in all_tracks:
        if track.drive not in drives:
            drives.append(track.drive)
    drives.sort()
    file_names = []
    for drive in drives:
        file_name = drive_file_name(drive)
        if file_name in file_names:
            raise ValueError(f"two drives with the file name {file_name}")
        file_names.append(file_name)
    return drives


def read_samples_and_predictions(predictors: list[str]) -> tuple[dict[str, Samples],
                                                                  dict[str, dict[str, Predictions]]]:
    """split -> Samples, and split -> predictor -> Predictions."""
    samples_by_split = {}
    predictions_by_split = {}
    for split in ["training", "validation", "test"]:
        samples = read_samples(split)
        samples_by_split[split] = samples
        predictions_by_split[split] = {}
        for predictor in predictors:
            predictions_by_split[split][predictor] = load_predictions(predictor, split,
                                                                      samples.past.shape[0], samples.future.shape[1])
    return samples_by_split, predictions_by_split


def prepare_site_folder(out_dir: str):
    """The folders of the site, with the files of STATIC_FILES."""
    os.makedirs(os.path.join(out_dir, "drives"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "thumbnails"), exist_ok=True)
    for filename in STATIC_FILES:
        shutil.copyfile(os.path.join(TEMPLATES_DIR, filename), os.path.join(out_dir, filename))


def has_sigma(predictions_by_predictor: dict[str, Predictions], predictors: list[str]) -> bool:
    """True if at least one of the predictors has sigma."""
    for predictor in predictors:
        if predictions_by_predictor[predictor].sigma is not None:
            return True
    return False


def predictors_without_sigma(predictions_by_predictor: dict[str, Predictions], predictors: list[str]) -> list[str]:
    """The predictors without sigma: while one of them is selected, the legend hides "1σ per step"."""
    result = []
    for predictor in predictors:
        if predictions_by_predictor[predictor].sigma is None:
            result.append(predictor)
    return result


def page_frames(samples: Samples, drive: str) -> tuple[int | None, list[int]]:
    """The frame the page opens with, and all frames of the page in frame order. (None, []): no samples."""
    first_frame = frame_with_most_turning_samples(samples, drive)
    if first_frame is None:
        return None, []
    frames = sorted([first_frame] + additional_frames(samples, drive, first_frame, MIN_MOVING_CARS))
    return first_frame, frames


def frame_entry(tracks: list[VehicleTrack], frame: int) -> FrameEntry:
    cars = world_bev.cars_at_frame(tracks, frame)
    ego_xy = None
    for car in cars:
        if car.track.object_type == "Ego":
            ego_xy = (float(car.xy[0]), float(car.xy[1]))
    return FrameEntry(frame=frame, vehicle_count=len(cars), ego_xy=ego_xy)


def predictions_in_world_by_frame(samples: Samples, predictions_by_predictor: dict[str, Predictions],
                                  predictors: list[str], drive: str,
                                  frames: list[int]) -> dict[int, dict[str, list[world_bev.PredictionInWorld]]]:
    """frame -> predictor -> the predictions made at the frame, in the world."""
    predictions_world_by_frame = {}
    for frame in frames:
        predictions_world_by_frame[frame] = {}
        for predictor in predictors:
            predictions_world_by_frame[frame][predictor] = world_bev.predictions_in_world(
                samples, predictions_by_predictor[predictor], drive, frame)
    return predictions_world_by_frame


def write_drive_page(drive: str, all_tracks: list[VehicleTrack], samples: Samples,
                     predictions_by_predictor: dict[str, Predictions], predictors: list[str],
                     chart_predictor_entries: dict[str, LegendEntry], drive_template: jinja2.Template,
                     out_dir: str) -> DriveCard:
    """The page and the thumbnail of one drive. Returns its card for the index page.
    samples and predictions_by_predictor: of the drive's split."""
    file_name = drive_file_name(drive)
    tracks = world_bev.tracks_of_drive(all_tracks, drive)
    summary = world_bev.drive_summary(tracks)
    with_sigma = has_sigma(predictions_by_predictor, predictors)
    first_frame, frames = page_frames(samples, drive)
    frame_entries = []
    for frame in frames:
        frame_entries.append(frame_entry(tracks, frame))
    predictions_world_by_frame = predictions_in_world_by_frame(samples, predictions_by_predictor, predictors,
                                                               drive, frames)
    map_svg = world_bev.site_map_svg(tracks, frames, predictions_world_by_frame)
    dot_step = world_bev.median_dot_step(tracks)
    panels = car_panels(tracks, drive, frames, samples, predictions_by_predictor)
    input_steps = samples.past.shape[1]
    output_steps = samples.future.shape[1]

    page = drive_template.render(root="../",
                                 label=drive_label(drive),
                                 summary=summary,
                                 first_frame=first_frame,
                                 frame_entries=frame_entries,
                                 predictors=predictors,
                                 predictor_names=PREDICTOR_NAMES,
                                 predictors_without_sigma=predictors_without_sigma(predictions_by_predictor,
                                                                                   predictors),
                                 drive_legend_entries=drive_legend_entries(),
                                 frame_legend_entries=frame_legend_entries(with_sigma, output_steps,
                                                                           samples.seconds_per_step),
                                 input_steps=input_steps,  # for the intro in the panel
                                 output_steps=output_steps,
                                 past_seconds=(input_steps - 1) * samples.seconds_per_step,
                                 future_seconds=output_steps * samples.seconds_per_step,
                                 velocity_steps=VELOCITY_STEPS,
                                 slow_from_speed=SLOW_FROM_SPEED,
                                 fast_from_speed=FAST_FROM_SPEED,
                                 swatch_width=SWATCH_WIDTH,
                                 swatch_height=SWATCH_HEIGHT,
                                 map_svg=inline_svg(map_svg.svg),
                                 map_area=map_svg,
                                 label_offset=world_bev.EGO_LABEL_OFFSET,
                                 dot_step=round(dot_step, 3),
                                 dot_size=world_bev.TRACK_DOT_SIZE,
                                 car_panels=panels,
                                 chart_legend_entries=chart_legend_entries(with_sigma),
                                 chart_predictor_entries=chart_predictor_entries,
                                 dot_rms=world_bev.DOT_RMS,
                                 svg_pan_zoom_url=SVG_PAN_ZOOM_URL)
    with open(os.path.join(out_dir, "drives", f"{file_name}.html"), "w") as f:
        f.write(page)

    thumbnail_path = os.path.join(out_dir, "thumbnails", f"{file_name}.png")
    thumbnail_width, thumbnail_height = world_bev.write_thumbnail_png(thumbnail_path, tracks)

    prediction_count = 0  # per predictor, all frames: all predictors have the same samples
    for frame in frames:
        prediction_count += len(predictions_world_by_frame[frame][predictors[0]])
    print(f"{drive}: {world_bev.split_of_drive(drive)}, frames {frames} (opens with {first_frame}), "
          f"{prediction_count} predictions per predictor, dot step {dot_step:.2f} m")
    return DriveCard(file_name=file_name,
                     label=drive_label(drive),
                     labeled_track_count=summary.labeled_track_count,
                     first_frame=first_frame,
                     frame_count=len(frames),
                     thumbnail_width=thumbnail_width,
                     thumbnail_height=thumbnail_height)


def headline(drives: list[str], samples: Samples, predictions_by_predictor: dict[str, Predictions],
             predictors: list[str]) -> Headline | None:
    """samples and predictions_by_predictor: of the test split.
    None if kalman or constant_velocity is not among the predictors."""
    if "kalman" not in predictors or "constant_velocity" not in predictors:
        return None
    test_drive_count = 0
    for drive in drives:
        if world_bev.split_of_drive(drive) == "test":
            test_drive_count += 1
    moving = sample_groups(samples)["moving"]
    future_xy = samples.future[moving, :, :2]
    return Headline(test_drive_count=test_drive_count,
                    seconds_ahead=samples.future.shape[1] * samples.seconds_per_step,
                    kalman_fde=final_displacement_error(predictions_by_predictor["kalman"].mu[moving], future_xy),
                    constant_velocity_fde=final_displacement_error(
                        predictions_by_predictor["constant_velocity"].mu[moving], future_xy),
                    sample_count=int(moving.sum()))


def write_index_page(index_template: jinja2.Template, cards: list[DriveCard], headline_result: Headline | None,
                     samples: Samples, out_dir: str):
    """The index page: the intro (with the Kalman filter), the headline result, the thumbnails.
    samples: for the steps of a sample in the intro, any split."""
    input_steps = samples.past.shape[1]
    output_steps = samples.future.shape[1]
    index_path = os.path.join(out_dir, "index.html")
    with open(index_path, "w") as f:
        f.write(index_template.render(root="",
                                      cards=cards,
                                      headline=headline_result,
                                      input_steps=input_steps,
                                      output_steps=output_steps,
                                      past_seconds=(input_steps - 1) * samples.seconds_per_step,
                                      future_seconds=output_steps * samples.seconds_per_step,
                                      velocity_steps=VELOCITY_STEPS,
                                      slow_from_speed=SLOW_FROM_SPEED,
                                      fast_from_speed=FAST_FROM_SPEED))
    print(f"wrote {index_path} and {len(cards)} drive pages")


def main():
    args = parse_arguments()
    all_tracks = read_vehicle_tracks()
    drives = drives_of_tracks(all_tracks)
    samples_by_split, predictions_by_split = read_samples_and_predictions(args.predictors)
    chart_predictor_entries = {}  # predictor -> its line in the error chart, before its name in the info panel
    for predictor_index, predictor in enumerate(args.predictors):
        chart_predictor_entries[predictor] = legend_chart_predictor(predictor_index, PREDICTOR_NAMES[predictor])
    environment = template_environment()
    prepare_site_folder(args.out_dir)

    cards = []
    for drive in drives:
        split = world_bev.split_of_drive(drive)
        card = write_drive_page(drive, all_tracks, samples_by_split[split], predictions_by_split[split],
                                args.predictors, chart_predictor_entries,
                                environment.get_template("drive.html"), args.out_dir)
        cards.append(card)
    headline_result = headline(drives, samples_by_split["test"], predictions_by_split["test"], args.predictors)
    write_index_page(environment.get_template("index.html"), cards, headline_result, samples_by_split["training"],
                     args.out_dir)
    write_about_page(environment.get_template("about.html"), drives, samples_by_split, predictions_by_split,
                     args.predictors, chart_predictor_entries, args.out_dir)


if __name__ == "__main__":
    main()
