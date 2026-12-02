"""SGBM disparity for every frame of every drive, from image_02 (left) and image_03 (right).

Output: disparity/<drive>/<frame:010d>.png, see data_model/disparity_io.py. Reruns skip frames whose PNG exists.
Prints per drive: frames, seconds per frame, share of pixels with disparity, MB. Progress every PROGRESS_FRAMES frames.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np

from data_model.disparity_io import disparity_path, save_disparity
from stereo.data_loading import load_image
from stereo.stereo_2_depth import get_depth_and_disparity
from visualization.camera_image.camera_projection import RAW_DIR, read_camera

PROGRESS_FRAMES = 100  # a progress line per drive after this many new frames


@dataclass
class DriveResult:
    frames: int  # all frames of the drive
    new_frames: int  # computed in this run
    seconds: float  # for the new frames
    disparity_share: float  # share of pixels with disparity, mean over the new frames
    megabytes: float  # all PNGs of the drive


def list_drives() -> list[str]:
    """Drives in raw_data/ with an image_03 folder."""
    drives = []
    for drive in sorted(os.listdir(RAW_DIR)):
        if os.path.isdir(os.path.join(RAW_DIR, drive, f"{drive}_sync", "image_03")):
            drives.append(drive)
    return drives


def image_path(drive: str, camera_folder: str, frame: int) -> str:
    """raw_data/<drive>/<drive>_sync/<camera_folder>/data/<frame:010d>.png"""
    return os.path.join(RAW_DIR, drive, f"{drive}_sync", camera_folder, "data", f"{frame:010d}.png")


def list_frames(drive: str) -> list[int]:
    """Frame numbers of the drive's image_02 PNGs."""
    frames = []
    for filename in sorted(os.listdir(os.path.join(RAW_DIR, drive, f"{drive}_sync", "image_02", "data"))):
        if filename.endswith(".png"):
            frames.append(int(filename[:-len(".png")]))
    return frames


def compute_drive(drive: str) -> DriveResult:
    """Disparity for the drive's frames that have no PNG yet."""
    camera = read_camera(drive)
    fx = camera.K[0, 0]
    frames = list_frames(drive)
    frames_to_compute = []
    for frame in frames:
        if not os.path.exists(disparity_path(drive, frame)):
            frames_to_compute.append(frame)
    new_frames = 0
    disparity_share_sum = 0.0
    start = time.time()
    for frame in frames_to_compute:
        left = load_image(image_path(drive, "image_02", frame))
        right = load_image(image_path(drive, "image_03", frame))
        _, disparity_map = get_depth_and_disparity(left, right, fx, camera.baseline)
        save_disparity(drive, frame, disparity_map)
        new_frames += 1
        disparity_share_sum += float(np.mean(disparity_map > 0))
        if new_frames % PROGRESS_FRAMES == 0:
            print(f"{drive}: {new_frames} of {len(frames_to_compute)} frames", flush=True)
    seconds = time.time() - start

    megabytes = 0.0
    for frame in frames:
        megabytes += os.path.getsize(disparity_path(drive, frame)) / 1e6
    disparity_share = disparity_share_sum / new_frames if new_frames > 0 else float("nan")
    return DriveResult(frames=len(frames), new_frames=new_frames, seconds=seconds,
                       disparity_share=disparity_share, megabytes=megabytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drives", nargs="+", help="only these drives, e.g. 2011_09_26_drive_0011")
    parser.add_argument("--workers", type=int, default=4, help="drives computed in parallel, one process each")
    args = parser.parse_args()

    drives = args.drives or list_drives()
    print(f"{len(drives)} drives", flush=True)
    total_frames = total_new_frames = 0
    total_megabytes = 0.0
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {}
        for drive in drives:
            futures[pool.submit(compute_drive, drive)] = drive
        for done, future in enumerate(as_completed(futures), 1):
            drive = futures[future]
            result = future.result()
            total_frames += result.frames
            total_new_frames += result.new_frames
            total_megabytes += result.megabytes
            if result.new_frames == 0:
                print(f"{drive}: {result.frames} frames, all exist, {result.megabytes:.0f} MB, {len(drives) - done} drives left",
                      flush=True)
                continue
            print(f"{drive}: {result.frames} frames ({result.new_frames} new), "
                  f"{result.seconds / result.new_frames:.3f} s per frame, "
                  f"{result.disparity_share:.1%} of pixels with disparity, {result.megabytes:.0f} MB, "
                  f"{len(drives) - done} drives left", flush=True)
    print(f"all: {total_frames} frames ({total_new_frames} new), {time.time() - start:.0f} s, {total_megabytes / 1e3:.2f} GB")


if __name__ == "__main__":
    main()
