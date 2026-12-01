"""Camera image of one frame, with the cars in it drawn on top.

Each car in the image (truncation 0 or 1) as its 3D box: only the edges the box does not hide itself,
the front face with a thicker line.

draw_camera_frame() takes an axes and a frame, so the video can call it for each frame.

Script: one PNG per frame, a table of the cars in the terminal.
Output: plots/camera_image_<drive>_frame<F>.png
Reads raw_data/<drive>/<drive>_sync/image_02/data/<frame>.png, raw_data/<drive>/calib/calib_cam_to_cam.txt, samples/ego_poses.csv, samples/vehicle_poses_world.csv.
"""
import argparse
import os
from dataclasses import dataclass

import matplotlib.image
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from data_model.camera import Camera
from data_model.data_classes import EgoPoses, VehicleTrack
from data_model.drive_split import TEST_DRIVES
from data_model.poses_io import read_ego_poses, read_vehicle_tracks
from visualization.camera_image.camera_projection import (FRONT_EDGES, RAW_DIR, box_corners_in_image,
                                                          box_corners_world, points_in_image, read_camera,
                                                          visible_box_edges, world_to_camera)
from visualization.world_bev.plot_world_bev import car_size, track_colors, tracks_of_drive

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots")

IN_IMAGE_TRUNCATIONS = [0, 1]  # 2: outside the image, 99: behind it or unclear
DEFAULT_CAR_HEIGHT = 1.5  # m, box of a track without a size
PNG_DPI = 100  # the figure has the size of the image: one image pixel is one PNG pixel
OUTSIDE_LIST_LENGTH = 10  # positions outside the image printed by the drive check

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
        position_camera = world_to_camera(position[np.newaxis], T_world_cam2)[0]
        cars.append(CarInImage(track=track,
                               index=index,
                               corners=box_corners_in_image(corners_world, T_world_cam2, camera),
                               visible_edges=visible_box_edges(corners_world, T_world_cam2),
                               bottom_middle=points_in_image(position[np.newaxis], T_world_cam2, camera)[0],
                               depth=float(position_camera[2])))
    return cars


def is_inside_image(pixel: np.ndarray, camera: Camera) -> bool:
    """False for NaN."""
    return bool(0 <= pixel[0] < camera.image_width and 0 <= pixel[1] < camera.image_height)


# Drawing: matplotlib, each function takes an axes

def draw_boxes_in_image(axes: Axes, cars: list[CarInImage], colors: dict[int, str]):
    """Each car's 3D box: only its visible edges, those of the front face thicker.
    No box if a corner is behind the camera."""
    for car in cars:
        if car.corners is None:
            continue
        color = colors[car.track.track_id]
        for first, second in car.visible_edges:
            line_width = BOX_LINE_WIDTH
            if (first, second) in FRONT_EDGES:
                line_width = BOX_FRONT_LINE_WIDTH
            axes.plot(car.corners[[first, second], 0], car.corners[[first, second], 1], color=color,
                      linewidth=line_width)


def draw_camera_frame(axes: Axes, image: np.ndarray, tracks: list[VehicleTrack], frame: int,
                      T_world_cam2: np.ndarray, camera: Camera, colors: dict[int, str]):
    """The camera image of the frame with the boxes of the cars in it. Shows the whole image and nothing outside it.

    tracks: all tracks of the drive. colors: track_colors() of the world BEV.
    """
    if image.shape[0] != camera.image_height or image.shape[1] != camera.image_width:
        raise ValueError(f"frame {frame}: image is {image.shape[1]}x{image.shape[0]}, "
                         f"calibration says {camera.image_width}x{camera.image_height}")
    axes.imshow(image)
    draw_boxes_in_image(axes, cars_in_image(tracks, frame, T_world_cam2, camera), colors)
    # plot() widens the limits for points outside the image: set them back
    axes.set_xlim(-0.5, camera.image_width - 0.5)
    axes.set_ylim(camera.image_height - 0.5, -0.5)
    axes.axis("off")


def write_camera_png(png_path: str, image: np.ndarray, tracks: list[VehicleTrack], frame: int,
                     T_world_cam2: np.ndarray, camera: Camera, colors: dict[int, str]):
    """The camera frame as a PNG of the image's size."""
    figure = Figure(figsize=(camera.image_width / PNG_DPI, camera.image_height / PNG_DPI))
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    draw_camera_frame(axes, image, tracks, frame, T_world_cam2, camera, colors)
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
    args = parser.parse_args()

    tracks = tracks_of_drive(read_vehicle_tracks(), args.drive)
    ego_poses = read_ego_poses()
    camera = read_camera(args.drive)
    colors = track_colors(tracks)
    print(f"{args.drive}: camera image {camera.image_width}x{camera.image_height}")
    print_drive_check(tracks, ego_poses, camera)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    for frame in args.frames:
        T_world_cam2 = ego_poses[(args.drive, frame)].T_world_cam2
        cars = cars_in_image(tracks, frame, T_world_cam2, camera)
        print(f"\nframe {frame}: {len(cars)} cars with truncation 0 or 1")
        print_cars_table(cars, camera)
        png_path = os.path.join(PLOTS_DIR, f"camera_image_{args.drive}_frame{frame}.png")
        image = read_camera_image(args.drive, frame)
        write_camera_png(png_path, image, tracks, frame, T_world_cam2, camera, colors)
        print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
