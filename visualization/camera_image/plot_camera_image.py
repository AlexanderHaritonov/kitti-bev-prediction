"""Camera image of one frame, with the cars in it drawn on top.

Each car in the image (truncation 0 or 1) as its 3D box: only the edges the box does not hide itself, the front face with a thicker line.
Parts of these edges that something nearer covers are left out, see stereo_occlusion.py.
With a predictor: the prediction of each other car with sigma as a swept volume.
Shape of a step: the car's footprint (yaw at t) widened by the step's 1σ ellipse.
The volume is the union of the convex hulls of each two shapes in a row, the first the footprint at t, upright from the z of the car at t to the car's height.
Violet, half transparent, fainter where stereo shows something nearer than the volume and inside the box outline of the car itself.
The ego car and parked cars get no volume.

draw_camera_frame() takes an axes and a frame, so the video can call it for each frame.

Script: one PNG per frame, a table of the cars in the terminal.
Output: plots/camera_image_<drive>_frame<F>[_<predictor>].png
Reads raw_data/<drive>/<drive>_sync/image_02/data/<frame>.png, raw_data/<drive>/calib/calib_cam_to_cam.txt, samples/ego_poses.csv, samples/vehicle_poses_world.csv,
disparity/<drive>/<frame>.png if it exists, with --predictor also samples/samples_<split>.npz and predictions/<predictor>_<split>.npz.
"""
import argparse
import os
from dataclasses import dataclass

import cv2
import matplotlib.image
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from data_model.camera import Camera
from data_model.data_classes import EgoPoses, VehicleTrack
from data_model.disparity_io import disparity_path, read_disparity
from data_model.drive_split import TEST_DRIVES
from data_model.poses_io import read_ego_poses, read_vehicle_tracks
from data_model.predictions_io import load_predictions
from data_model.samples_io import read_samples
from visualization.camera_image.camera_projection import (FRONT_EDGES, RAW_DIR, box_corners_in_image,
                                                          box_corners_world, convex_hull, points_in_image,
                                                          prism_outline_in_image, read_camera, visible_box_edges,
                                                          world_to_camera)
from visualization.camera_image.stereo_occlusion import uncovered_edge_parts, uncovered_share
from visualization.world_bev.plot_world_bev import (PredictionInWorld, car_size, predictions_in_world,
                                                     predictions_of_moving_cars, split_of_drive, track_colors,
                                                     tracks_of_drive)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots")

IN_IMAGE_TRUNCATIONS = [0, 1]  # 2: outside the image, 99: behind it or unclear
DEFAULT_CAR_HEIGHT = 1.5  # m, box of a track without a size
PNG_DPI = 100  # the figure has the size of the image: one image pixel is one PNG pixel
OUTSIDE_LIST_LENGTH = 10  # positions outside the image printed by the drive check
VOLUME_COLOR = "#6250d6"  # violet of the world BEV's TRACK_COLORS
VOLUME_OPACITY = 0.33
VOLUME_HIDDEN_OPACITY = 0.1  # where something nearer covers the volume, and inside the box outline of the car itself
MASK_SHIFT = 4  # polygon corners for OpenCV with 4 fractional bits: 1/16 pixel

# Marks, in points
BOX_LINE_WIDTH = 1.0
BOX_FRONT_LINE_WIDTH = 2.0


# Geometry: numpy only, no plotting

def camera_image_path(drive: str, frame: int, raw_dir: str = RAW_DIR) -> str:
    return os.path.join(raw_dir, drive, f"{drive}_sync", "image_02", "data", f"{frame:010d}.png")


def read_camera_image(drive: str, frame: int) -> np.ndarray:
    """(height, width, 3) RGB, floats 0..1."""
    return matplotlib.image.imread(camera_image_path(drive, frame))


def track_index(track: VehicleTrack, frame: int) -> int | None:
    """Index of the frame in the track. None if the track does not have the frame."""
    if frame < track.frames[0] or frame > track.frames[-1]:
        return None
    return int(frame - track.frames[0])  # frames of a track are consecutive


def car_height(track: VehicleTrack) -> float:
    if track.height is None:
        return DEFAULT_CAR_HEIGHT
    return track.height


@dataclass
class CarInImage:
    """A car with truncation 0 or 1 at a frame."""
    track: VehicleTrack
    index: int  # of the frame in the track
    corners: np.ndarray | None  # (8, 2) pixels, order of box_corners_world(). None: a corner is behind the camera
    corner_depths: np.ndarray | None  # (8,) m, z_cam2 of the corners. None like corners
    visible_edges: list[tuple[int, int]]  # edges the box does not hide itself, as corner indices
    bottom_middle: np.ndarray  # (2,) pixel of the track position. NaN if behind the camera
    depth: float  # m, z of the track position in the camera 2 frame


def cars_in_image(tracks: list[VehicleTrack], frame: int, T_world_cam2: np.ndarray,
                  camera: Camera) -> list[CarInImage]:
    """The cars with truncation 0 or 1 at the frame, with their boxes in the image."""
    cars = []
    for track in tracks:
        index = track_index(track, frame)
        if index is None:
            continue
        if int(track.truncations[index]) not in IN_IMAGE_TRUNCATIONS:
            continue
        position = track.positions[index]
        length, width = car_size(track)
        corners_world = box_corners_world(position, float(track.yaws[index]), length, width, car_height(track))
        corners = box_corners_in_image(corners_world, T_world_cam2, camera)
        corner_depths = None
        if corners is not None:
            corner_depths = world_to_camera(corners_world, T_world_cam2)[:, 2]
        position_camera = world_to_camera(position[np.newaxis], T_world_cam2)[0]
        cars.append(CarInImage(track=track,
                               index=index,
                               corners=corners,
                               corner_depths=corner_depths,
                               visible_edges=visible_box_edges(corners_world, T_world_cam2),
                               bottom_middle=points_in_image(position[np.newaxis], T_world_cam2, camera)[0],
                               depth=float(position_camera[2])))
    return cars


def is_inside_image(pixel: np.ndarray, camera: Camera) -> bool:
    """False for NaN."""
    return bool(0 <= pixel[0] < camera.image_width and 0 <= pixel[1] < camera.image_height)



def pair_hulls_world(prediction: PredictionInWorld, footprint: np.ndarray) -> list[np.ndarray]:
    """Convex hulls of each two step shapes in a row, (M, 2) world x, y each. Their union is the volume's footprint.

    footprint: (4, 2) corners of the car's footprint relative to its position.
    First shape: the footprint at t. Then per step: the footprint widened by the 1σ ellipse,
    as the ellipse moved to each footprint corner.
    """
    shapes = [prediction.start + footprint]
    for ellipse in prediction.ellipses:
        widened = []
        for corner in footprint:
            widened.append(ellipse + corner)
        shapes.append(np.vstack(widened))
    hulls = []
    for index in range(len(shapes) - 1):
        hulls.append(convex_hull(np.vstack([shapes[index], shapes[index + 1]])))
    return hulls


@dataclass
class VolumeInImage:
    """The swept volume of one prediction in the image."""
    track_id: int
    outlines: list[np.ndarray]  # (M, 2) pixels each, convex. Their union is the volume
    nearest_depths: list[float]  # m, one per outline: nearest z_cam2 of its prism's part in front of the camera


def swept_volumes_in_image(predictions_world: list[PredictionInWorld], tracks: list[VehicleTrack], frame: int,
                           T_world_cam2: np.ndarray, camera: Camera) -> list[VolumeInImage]:
    """The swept volumes of the predictions with sigma, without the ego car. Parts behind the camera are cut off."""
    track_by_id = {}
    for track in tracks:
        track_by_id[track.track_id] = track

    volumes = []
    for prediction in predictions_world:
        if prediction.ellipses is None:
            continue
        track = track_by_id[prediction.track_id]
        if track.object_type == "Ego":
            continue
        index = track_index(track, frame)
        position = track.positions[index]
        length, width = car_size(track)
        footprint = box_corners_world(np.zeros(3), float(track.yaws[index]), length, width, 0.0)[:4, :2]
        outlines = []
        nearest_depths = []
        for hull in pair_hulls_world(prediction, footprint):
            prism = prism_outline_in_image(hull, float(position[2]), float(position[2]) + car_height(track),
                                           T_world_cam2, camera)
            if prism is not None:
                outline, nearest_depth = prism
                outlines.append(outline)
                nearest_depths.append(nearest_depth)
        volumes.append(VolumeInImage(track_id=track.track_id, outlines=outlines, nearest_depths=nearest_depths))
    return volumes


# Masks: OpenCV, one value per image pixel

def coverage_mask(polygons: list[np.ndarray], camera: Camera) -> np.ndarray:
    """(height, width) share of each pixel inside the union of the convex polygons (pixels), 0..1, smooth edges."""
    mask = np.zeros((camera.image_height, camera.image_width), np.uint8)
    for polygon in polygons:
        # one call per polygon: one call with overlapping polygons leaves holes where they overlap
        corners = np.round(polygon * 2 ** MASK_SHIFT).astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 255, lineType=cv2.LINE_AA, shift=MASK_SHIFT)
    return mask / 255.0


def image_with_volumes(image: np.ndarray, volumes: list[VolumeInImage], cars: list[CarInImage], camera: Camera,
                       disparity_map: np.ndarray | None) -> np.ndarray:
    """The image with each volume blended in VOLUME_COLOR: VOLUME_OPACITY where it is visible, VOLUME_HIDDEN_OPACITY in the rest of it.
    Visible: inside a prism outline where stereo shows nothing nearer than that prism (uncovered_share()), and outside the box outline of the volume's own car.
    disparity_map None: only the own car's box outline is hidden."""
    color = np.array(to_rgb(VOLUME_COLOR))
    result = image[:, :, :3].astype(np.float64)
    for volume in volumes:
        visible = np.zeros((camera.image_height, camera.image_width))
        for outline, nearest_depth in zip(volume.outlines, volume.nearest_depths):
            prism_visible = coverage_mask([outline], camera)
            if disparity_map is not None:
                prism_visible = uncovered_share(prism_visible, nearest_depth, camera, disparity_map)
            visible = np.maximum(visible, prism_visible)
        own_car_outlines = []
        for car in cars:
            if car.track.track_id == volume.track_id and car.corners is not None:
                own_car_outlines.append(convex_hull(car.corners))
        visible = visible * (1 - coverage_mask(own_car_outlines, camera))
        hidden = np.maximum(coverage_mask(volume.outlines, camera) - visible, 0.0)
        opacity = VOLUME_OPACITY * visible + VOLUME_HIDDEN_OPACITY * hidden
        opacity = opacity[:, :, np.newaxis]
        result = result * (1 - opacity) + color * opacity
    return result


# Drawing: matplotlib, each function takes an axes

def draw_boxes_in_image(axes: Axes, cars: list[CarInImage], colors: dict[int, str], camera: Camera,
                        disparity_map: np.ndarray | None):
    """Each car's 3D box: only the uncovered parts of its visible edges, those of the front face thicker.
    No box if a corner is behind the camera. disparity_map None: the whole visible edges."""
    for car in cars:
        if car.corners is None:
            continue
        color = colors[car.track.track_id]
        for first, second in car.visible_edges:
            line_width = BOX_LINE_WIDTH
            if (first, second) in FRONT_EDGES:
                line_width = BOX_FRONT_LINE_WIDTH
            if disparity_map is None:
                parts = [car.corners[[first, second]]]
            else:
                parts = uncovered_edge_parts(car.corners[first], car.corners[second], float(car.corner_depths[first]),
                                             float(car.corner_depths[second]), camera, disparity_map)
            for part in parts:
                axes.plot(part[:, 0], part[:, 1], color=color, linewidth=line_width)


def draw_camera_frame(axes: Axes, image: np.ndarray, tracks: list[VehicleTrack], frame: int,
                      T_world_cam2: np.ndarray, camera: Camera, colors: dict[int, str],
                      predictions_world: list[PredictionInWorld], disparity_map: np.ndarray | None):
    """The camera image of the frame with the swept volumes of the predictions made at the frame, and the boxes of
    the cars in it on top. Shows the whole image and nothing outside it.

    tracks: all tracks of the drive. colors: track_colors() of the world BEV.
    predictions_world: predictions_in_world() of the world BEV for this frame, empty for none.
    disparity_map: read_disparity() of the frame. None: whole visible edges, and the volumes hidden only inside their own car's box outline.
    """
    if image.shape[0] != camera.image_height or image.shape[1] != camera.image_width:
        raise ValueError(f"frame {frame}: image is {image.shape[1]}x{image.shape[0]}, "
                         f"calibration says {camera.image_width}x{camera.image_height}")
    if disparity_map is not None and disparity_map.shape != image.shape[:2]:
        raise ValueError(f"frame {frame}: disparity map is {disparity_map.shape[1]}x{disparity_map.shape[0]}, "
                         f"image is {image.shape[1]}x{image.shape[0]}")
    cars = cars_in_image(tracks, frame, T_world_cam2, camera)
    volumes = swept_volumes_in_image(predictions_of_moving_cars(predictions_world, tracks), tracks, frame,
                                     T_world_cam2, camera)
    axes.imshow(image_with_volumes(image, volumes, cars, camera, disparity_map))
    draw_boxes_in_image(axes, cars, colors, camera, disparity_map)
    # plot() widens the limits for points outside the image: set them back
    axes.set_xlim(-0.5, camera.image_width - 0.5)
    axes.set_ylim(camera.image_height - 0.5, -0.5)
    axes.axis("off")


def write_camera_png(png_path: str, image: np.ndarray, tracks: list[VehicleTrack], frame: int,
                     T_world_cam2: np.ndarray, camera: Camera, colors: dict[int, str],
                     predictions_world: list[PredictionInWorld], disparity_map: np.ndarray | None):
    """The camera frame as a PNG of the image's size."""
    figure = Figure(figsize=(camera.image_width / PNG_DPI, camera.image_height / PNG_DPI))
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    draw_camera_frame(axes, image, tracks, frame, T_world_cam2, camera, colors, predictions_world, disparity_map)
    figure.savefig(png_path, dpi=PNG_DPI)


# Script

def print_drive_check(tracks: list[VehicleTrack], ego_poses: EgoPoses, camera: Camera):
    """Positions of cars with truncation 0 over the whole drive, and how many of them fall inside the image."""
    total = 0
    outside = []  # (track_id, frame, pixel)
    for track in tracks:
        for index in range(len(track.frames)):
            if track.truncations[index] != 0:
                continue
            frame = int(track.frames[index])
            T_world_cam2 = ego_poses[(track.drive, frame)].T_world_cam2
            pixel = points_in_image(track.positions[index][np.newaxis], T_world_cam2, camera)[0]
            total += 1
            if not is_inside_image(pixel, camera):
                outside.append((track.track_id, frame, pixel))
    print(f"positions of cars with truncation 0 inside the image: {total - len(outside)} of {total}")
    for track_id, frame, pixel in outside[:OUTSIDE_LIST_LENGTH]:
        print(f"  outside: track {track_id}, frame {frame}, u {pixel[0]:.0f}, v {pixel[1]:.0f}")


def print_cars_table(cars: list[CarInImage], camera: Camera):
    print(f"{'track':>5}  {'type':<5} {'trunc':>5} {'depth m':>7} {'u':>6} {'v':>6}  box")
    for car in cars:
        if car.corners is None:
            box = "no: a corner is behind the camera"
        else:
            box = "yes"
        if not is_inside_image(car.bottom_middle, camera):
            box += ", position outside the image"
        truncation = int(car.track.truncations[car.index])
        print(f"{car.track.track_id:>5}  {car.track.object_type:<5} {truncation:>5} {car.depth:>7.1f} "
              f"{car.bottom_middle[0]:>6.0f} {car.bottom_middle[1]:>6.0f}  {box}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drive", default=TEST_DRIVES[0], help=f"drive to plot (default: {TEST_DRIVES[0]})")
    parser.add_argument("--frames", type=int, nargs="+", required=True, help="frames to plot, one PNG each")
    parser.add_argument("--predictor", default=None,
                        help="also show the swept volumes of the predictions made at each frame, "
                             "from predictions/<predictor>_<split>.npz")
    args = parser.parse_args()

    tracks = tracks_of_drive(read_vehicle_tracks(), args.drive)
    ego_poses = read_ego_poses()
    camera = read_camera(args.drive)
    colors = track_colors(tracks)
    print(f"{args.drive}: camera image {camera.image_width}x{camera.image_height}")
    print_drive_check(tracks, ego_poses, camera)

    samples = None
    predictions = None
    if args.predictor is not None:
        split = split_of_drive(args.drive)
        samples = read_samples(split)
        predictions = load_predictions(args.predictor, split, samples.past.shape[0], samples.future.shape[1])
        if predictions.sigma is None:
            print(f"{args.predictor} has no sigma: no swept volumes")

    os.makedirs(PLOTS_DIR, exist_ok=True)
    for frame in args.frames:
        T_world_cam2 = ego_poses[(args.drive, frame)].T_world_cam2
        cars = cars_in_image(tracks, frame, T_world_cam2, camera)
        print(f"\nframe {frame}: {len(cars)} cars with truncation 0 or 1")
        print_cars_table(cars, camera)
        predictions_world = []
        if samples is not None:
            predictions_world = predictions_in_world(samples, predictions, args.drive, frame)
            print(f"{len(predictions_world)} samples with t at this frame")

        name = f"camera_image_{args.drive}_frame{frame}"
        if args.predictor is not None:
            name += f"_{args.predictor}"
        png_path = os.path.join(PLOTS_DIR, name + ".png")
        image = read_camera_image(args.drive, frame)
        disparity_map = None
        if os.path.exists(disparity_path(args.drive, frame)):
            disparity_map = read_disparity(args.drive, frame)
        else:
            print(f"no {disparity_path(args.drive, frame)}: whole visible edges drawn")
        write_camera_png(png_path, image, tracks, frame, T_world_cam2, camera, colors, predictions_world,
                         disparity_map)
        print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
