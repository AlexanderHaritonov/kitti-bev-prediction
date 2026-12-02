"""Check the labeled boxes against the stereo disparity.

Cars: every labeled vehicle (Car, Van, Truck) with truncation 0, in all drives with ego poses.
For each car-frame: shrink the box outline in the image by SHRINK_FACTOR toward its center, take the disparities inside it, remove outliers with filter_outliers() and take the median.
Expected range: from the disparity of the box's farthest corner to that of its nearest corner, ± RANGE_TOLERANCE px.
Diff: the median minus the disparity of the box center.

Prints:
- a table per distance (z_cam2 of the box center) for each tracklet occlusion value, and one for all car-frames
- for visible cars (occlusion 0): the share of pixels with a disparity above the nearest corner's + margin, and the worst car-frames

Reads disparity/, samples/ego_poses.csv, samples/vehicle_poses_world.csv and raw_data/<drive>/calib/.
"""
import argparse
import math
from dataclasses import dataclass

import cv2
import numpy as np

from data_model.camera import Camera
from data_model.data_classes import VehicleTrack
from data_model.disparity_io import read_disparity
from data_model.poses_io import read_ego_poses, read_vehicle_tracks
from stereo.comparison import filter_outliers
from visualization.camera_image.camera_projection import (box_corners_world, camera_to_pixels, convex_hull,
                                                          in_front_of_camera, read_camera, world_to_camera)
from visualization.camera_image.plot_camera_image import MASK_SHIFT, car_height
from visualization.world_bev.plot_world_bev import car_size

SHRINK_FACTOR = 0.2  # shrink_factor of points_in_boxes_mask() in the course code
RANGE_TOLERANCE = 1.0  # px
DISTANCE_BINS = [(0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, math.inf)]  # m
WORST_LIST_LENGTH = 30
PIXEL_MARGINS = [1.0, 2.0, 3.0, 5.0]  # px above the nearest corner's disparity
OCCLUSION_NAMES = {0: "visible", 1: "partly covered", 2: "fully covered", -1: "not set"}  # tracklet occlusion


@dataclass
class CarFrameCheck:
    """One car at one frame."""
    drive: str
    track_id: int
    object_type: str
    frame: int
    occlusion: int  # of the tracklet, see OCCLUSION_NAMES
    depth: float  # m, z_cam2 of the box center
    pixel_count: int  # pixels with disparity inside the shrunk outline
    pixels_above_nearest: list[int]  # of these, pixels with disparity > nearest + margin, one per PIXEL_MARGINS
    stereo: float  # px, median after filter_outliers(). NaN: no pixel with disparity
    nearest: float  # px, disparity of the nearest corner
    farthest: float  # px, disparity of the farthest corner
    center: float  # px, disparity of the box center


def outside_range(check: CarFrameCheck) -> float:
    """px by which the stereo median is outside the expected range. + larger (nearer), − smaller (farther), 0 inside."""
    if check.stereo > check.nearest + RANGE_TOLERANCE:
        return check.stereo - (check.nearest + RANGE_TOLERANCE)
    if check.stereo < check.farthest - RANGE_TOLERANCE:
        return check.stereo - (check.farthest - RANGE_TOLERANCE)
    return 0.0


def shrunk_outline(corners: np.ndarray) -> np.ndarray:
    """(M, 2) convex outline of the 8 corner pixels, shrunk by SHRINK_FACTOR toward the mean of the corners."""
    center = corners.mean(axis=0)
    outline = convex_hull(corners)
    return center + (outline - center) * (1 - SHRINK_FACTOR)


def outline_mask(outline: np.ndarray, camera: Camera) -> np.ndarray:
    """(height, width) bool, True inside the convex outline."""
    mask = np.zeros((camera.image_height, camera.image_width), np.uint8)
    corners = np.round(outline * 2 ** MASK_SHIFT).astype(np.int32)
    cv2.fillConvexPoly(mask, corners, 1, shift=MASK_SHIFT)
    return mask.astype(bool)


def check_car_frame(track: VehicleTrack, index: int, T_world_cam2: np.ndarray, camera: Camera,
                    disparity_map: np.ndarray) -> CarFrameCheck | None:
    """None if a corner of the box is behind the camera."""
    length, width = car_size(track)
    corners_world = box_corners_world(track.positions[index], float(track.yaws[index]), length, width,
                                      car_height(track))
    corners_camera = world_to_camera(corners_world, T_world_cam2)
    if not np.all(in_front_of_camera(corners_camera)):
        return None
    corners = camera_to_pixels(corners_camera, camera)
    mask = outline_mask(shrunk_outline(corners), camera)
    values = disparity_map[mask & (disparity_map > 0)]
    stereo = math.nan
    if len(values) > 0:
        stereo = float(np.median(filter_outliers(values)))
    fx_baseline = camera.K[0, 0] * camera.baseline
    depth = float(corners_camera[:, 2].mean())
    nearest = fx_baseline / float(corners_camera[:, 2].min())
    pixels_above_nearest = []
    for margin in PIXEL_MARGINS:
        pixels_above_nearest.append(int(np.sum(values > nearest + margin)))
    return CarFrameCheck(drive=track.drive, track_id=track.track_id, object_type=track.object_type,
                         frame=int(track.frames[index]), occlusion=int(track.occlusions[index]), depth=depth,
                         pixel_count=len(values), pixels_above_nearest=pixels_above_nearest, stereo=stereo,
                         nearest=nearest,
                         farthest=fx_baseline / float(corners_camera[:, 2].max()),
                         center=fx_baseline / depth)


def check_drive(drive: str, tracks: list[VehicleTrack], ego_poses) -> tuple[list[CarFrameCheck], int]:
    """Checks of the drive's car-frames with truncation 0, and the count of boxes with a corner behind the camera."""
    camera = read_camera(drive)
    car_frames_by_frame = {}  # frame -> [(track, index)]
    for track in tracks:
        if track.drive != drive or track.object_type == "Ego":
            continue
        for index in range(len(track.frames)):
            if track.truncations[index] != 0:
                continue
            frame = int(track.frames[index])
            if frame not in car_frames_by_frame:
                car_frames_by_frame[frame] = []
            car_frames_by_frame[frame].append((track, index))

    checks = []
    behind_camera = 0
    for frame in sorted(car_frames_by_frame):
        disparity_map = read_disparity(drive, frame)
        T_world_cam2 = ego_poses[(drive, frame)].T_world_cam2
        for track, index in car_frames_by_frame[frame]:
            check = check_car_frame(track, index, T_world_cam2, camera, disparity_map)
            if check is None:
                behind_camera += 1
                continue
            checks.append(check)
    return checks, behind_camera


def print_table(checks: list[CarFrameCheck]):
    print(f"{'distance m':<10} {'car-frames':>10} {'no stereo':>9} {'inside':>7} {'larger':>7} {'smaller':>7} "
          f"{'median diff px':>14} {'10% px':>7} {'90% px':>7}")
    rows = []
    for low, high in DISTANCE_BINS:
        rows.append((f"{low:.0f}-{high:.0f}" if high != math.inf else f"from {low:.0f}", low, high))
    rows.append(("all", 0.0, math.inf))
    for name, low, high in rows:
        car_frames = 0
        no_stereo = 0
        inside = larger = smaller = 0
        differences = []
        for check in checks:
            if not low <= check.depth < high:
                continue
            car_frames += 1
            if math.isnan(check.stereo):
                no_stereo += 1
                continue
            outside = outside_range(check)
            if outside > 0:
                larger += 1
            elif outside < 0:
                smaller += 1
            else:
                inside += 1
            differences.append(check.stereo - check.center)
        with_stereo = car_frames - no_stereo
        if with_stereo == 0:
            print(f"{name:<10} {car_frames:>10} {no_stereo:>9}")
            continue
        print(f"{name:<10} {car_frames:>10} {no_stereo:>9} {inside / with_stereo:>7.1%} {larger / with_stereo:>7.1%} "
              f"{smaller / with_stereo:>7.1%} {np.median(differences):>14.2f} {np.percentile(differences, 10):>7.2f} "
              f"{np.percentile(differences, 90):>7.2f}")


def print_pixel_table(checks: list[CarFrameCheck]):
    header = f"{'distance m':<10} {'pixels':>10}"
    for margin in PIXEL_MARGINS:
        label = f"+{margin:.0f} px"
        header += f" {label:>7}"
    print(header)
    for low, high in DISTANCE_BINS + [(0.0, math.inf)]:
        pixel_count = 0
        above = [0] * len(PIXEL_MARGINS)
        for check in checks:
            if not low <= check.depth < high:
                continue
            pixel_count += check.pixel_count
            for margin_index in range(len(PIXEL_MARGINS)):
                above[margin_index] += check.pixels_above_nearest[margin_index]
        if high == math.inf and low == 0.0:
            name = "all"
        elif high == math.inf:
            name = f"from {low:.0f}"
        else:
            name = f"{low:.0f}-{high:.0f}"
        line = f"{name:<10} {pixel_count:>10}"
        for count in above:
            line += f" {count / pixel_count:>7.2%}"
        print(line)


def print_worst(checks: list[CarFrameCheck], title: str):
    with_stereo = []
    for check in checks:
        if not math.isnan(check.stereo):
            with_stereo.append(check)
    with_stereo.sort(key=lambda check: abs(outside_range(check)), reverse=True)
    print(f"\nworst {WORST_LIST_LENGTH} car-frames of the {title}, by px outside the range:")
    print(f"{'drive':<22} {'track':>5} {'type':<5} {'frame':>5} {'depth m':>7} {'pixels':>6} {'stereo px':>9} "
          f"{'range px':>13} {'outside px':>10}")
    for check in with_stereo[:WORST_LIST_LENGTH]:
        range_text = f"{check.farthest - RANGE_TOLERANCE:.1f}-{check.nearest + RANGE_TOLERANCE:.1f}"
        print(f"{check.drive:<22} {check.track_id:>5} {check.object_type:<5} {check.frame:>5} {check.depth:>7.1f} "
              f"{check.pixel_count:>6} {check.stereo:>9.1f} {range_text:>13} {outside_range(check):>10.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drives", nargs="+", help="only these drives, e.g. 2011_09_26_drive_0011")
    args = parser.parse_args()

    tracks = read_vehicle_tracks()
    ego_poses = read_ego_poses()
    drives = args.drives
    if drives is None:
        drives = []
        for track in tracks:
            if track.drive not in drives:
                drives.append(track.drive)
        drives.sort()

    checks = []
    behind_camera = 0
    for drive in drives:
        drive_checks, drive_behind_camera = check_drive(drive, tracks, ego_poses)
        checks.extend(drive_checks)
        behind_camera += drive_behind_camera
        print(f"{drive}: {len(drive_checks)} car-frames", flush=True)
    print(f"\n{len(drives)} drives, {len(checks)} car-frames with truncation 0, "
          f"{behind_camera} more with a box corner behind the camera (not checked)")
    print(f"inside: stereo median within the corners' disparities ± {RANGE_TOLERANCE:.0f} px; "
          f"larger, smaller: outside it. diff: stereo median − box center")
    for occlusion in [0, 1, 2, -1]:
        group = []
        for check in checks:
            if check.occlusion == occlusion:
                group.append(check)
        print(f"\nocclusion {occlusion}, {OCCLUSION_NAMES[occlusion]}: {len(group)} car-frames")
        print_table(group)
    print(f"\nall: {len(checks)} car-frames")
    print_table(checks)

    visible = []
    for check in checks:
        if check.occlusion == 0:
            visible.append(check)
    print("\npixels of the visible cars (occlusion 0) with disparity > nearest corner + margin:")
    print_pixel_table(visible)
    print_worst(visible, "visible cars (occlusion 0)")


if __name__ == "__main__":
    main()
