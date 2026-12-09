# Samples

Car tracks from the [KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php), seen from above (bird's-eye view), cut into samples for motion prediction.
One sample is one car at one frame t. The input is its last 10 positions, from t − 0.93 s to t.
The truth to predict is its next 15 positions, up to t + 1.55 s. Frames are 0.1035 s apart.

These are the samples behind the website [kitti-bev-predictions.pages.dev](https://kitti-bev-predictions.pages.dev/). Release: `samples-v1`.

## Download

```bash
mkdir -p samples
curl -L -o samples/samples_training.npz https://github.com/AlexanderHaritonov/kitti-bev-prediction/releases/download/samples-v1/samples_training.npz
curl -L -o samples/samples_validation.npz https://github.com/AlexanderHaritonov/kitti-bev-prediction/releases/download/samples-v1/samples_validation.npz
curl -L -o samples/samples_test.npz https://github.com/AlexanderHaritonov/kitti-bev-prediction/releases/download/samples-v1/samples_test.npz
```

## Files

| File | Drives | Samples | Size |
|---|---|---|---|
| `samples_training.npz` | 34 | 32,538 | 10.1 MB |
| `samples_validation.npz` | 1: `2011_09_26_drive_0018` | 670 | 0.2 MB |
| `samples_test.npz` | 1: `2011_09_26_drive_0011` | 1,084 | 0.3 MB |

The split is by drive, so a car is never in two splits. Fit and tune on training and validation, score on test.

Samples by type, all splits: Car 18,378, Ego 11,600, Van 3,092, Truck 1,222.

## Arrays

Each file is a NumPy `.npz`, read with `np.load` (no pickle needed):

```python
import numpy as np

samples = np.load("samples/samples_test.npz")
past = samples["past"]      # (1084, 10, 3)
future = samples["future"]  # (1084, 15, 3)
```

| Array | Shape | Type | Meaning |
|---|---|---|---|
| `past` | (N, 10, 3) | float32 | x, y (m) and yaw (rad) at frames t − 9 … t, in the car frame at t. The last row is (0, 0, 0). |
| `future` | (N, 15, 3) | float32 | x, y and yaw at frames t + 1 … t + 15, in the car frame at t: the truth to predict. The scores use x and y. |
| `anchor_pose` | (N, 4) | float64 | x, y, z (m) and yaw (rad) of the car at t, in the world frame of its drive |
| `drive` | (N,) | str | the drive, e.g. `2011_09_26_drive_0011` |
| `track_id` | (N,) | int64 | the car's track in its drive; −1 is the ego car |
| `object_type` | (N,) | str | `Car`, `Van`, `Truck` or `Ego` |
| `frame` | (N,) | int64 | the video frame of t |
| `displacement` | (N,) | float32 | metres from the first input to the last output position |
| `yaw_change` | (N,) | float32 | radians from the first input to the last output frame, + is a left turn |
| `seconds_per_step` | () | float64 | 0.1035, the median time between frames |

**Car frame:** the origin is the car's position at t, +x is where its nose points at t, +y is to its left.
Yaw is the car's yaw minus its yaw at t, with no jump between +π and −π.

**World frame:** one per drive, x East, y North, z up, in metres, with the origin at the drive's first GPS position.
Yaw is counter-clockwise from East. `car_frame_to_world()` in [data_model/car_frame.py](data_model/car_frame.py) takes car frame positions back to the world.

Good to know:
- One sample per frame of each track: two samples of the same car one frame apart share 24 of their 25 positions.
- The positions are the KITTI labels as they are, not smoothed. The ego car's positions come from its GPS/IMU (OXTS).
- Label errors (a car's position jumps) are cut out, and the track is split there. The parts keep their `track_id`.
  Tracks shorter than 25 frames give no sample.

## How they were made

The scripts in [data_prep/](data_prep/), in this order, each run as `venv/bin/python -m data_prep.<script>`:

1. `fetch_kitti_raw`: downloads the tracklets, calibration, OXTS and images of all drives with tracklets.
2. `compute_ego_poses`: the ego car's pose at each frame, from OXTS, in a fixed world frame per drive → `samples/ego_poses.csv`.
3. `extract_vehicle_poses`: the Car, Van and Truck tracklets → `samples/vehicle_poses_velo.csv`.
4. `transform_vehicle_poses_to_world`: the vehicle poses in the world frame, and the ego car as one more track → `samples/vehicle_poses_world.csv`.
5. `cut_tracks_into_samples`: label errors cut out, tracks cut into samples → `samples/samples_<split>.npz`.

The drives of each split are in [data_model/drive_split.py](data_model/drive_split.py).

## Score your own predictor

Your predictor gets the samples' `past` and predicts the next 15 positions.
The same code as on the website scores it against the baselines: constant velocity and two Kalman filters.
The scores (ADE, FDE, NLL, 1σ coverage) are explained on the website's [About page](https://kitti-bev-predictions.pages.dev/about.html#metrics).

**1. Get the code and the samples**

```bash
git clone https://github.com/AlexanderHaritonov/kitti-bev-prediction.git
cd kitti-bev-prediction
python -m venv venv
venv/bin/pip install -r requirements.txt
```

Then download the samples as above.

**2. Make the baseline predictions**

```bash
venv/bin/python -m evaluation.constant_baselines
venv/bin/python -m evaluation.kalman_baseline
venv/bin/python -m evaluation.kalman_speed_baseline
```

They write `predictions/<predictor>_<split>.npz` for all three splits.

**3. Write your predictions** to `predictions/<name>_test.npz`:

- `mu`: (N, 15, 2), float32, the predicted x, y at frames t + 1 … t + 15, in the car frame at t.
  Row i belongs to sample i of `samples_test.npz`.
- `sigma`, if your predictor has one: the same shape, all values > 0, the standard deviation of x and of y.
  Each is scored as a normal distribution of its own. Without `sigma`, there is no NLL and no 1σ coverage.

An example: constant velocity from the last two positions.

```python
import numpy as np

samples = np.load("samples/samples_test.npz")
past_xy = samples["past"][:, :, :2]          # (N, 10, 2), the car at t is at (0, 0)
last_move = past_xy[:, -1] - past_xy[:, -2]  # (N, 2), from frame t - 1 to t
output_steps = samples["future"].shape[1]    # 15
mu = np.zeros((past_xy.shape[0], output_steps, 2), dtype=np.float32)
for step in range(output_steps):
    mu[:, step] = past_xy[:, -1] + (step + 1) * last_move
np.savez_compressed("predictions/my_method_test.npz", mu=mu)
```

With `sigma`: `np.savez_compressed("predictions/my_method_test.npz", mu=mu, sigma=sigma)`.

**4. Score**

```bash
venv/bin/python -m evaluation.metrics --splits test --predictors my_method constant_velocity kalman kalman_speed
```

It prints one row per group of samples and predictor:

| Group | Samples |
|---|---|
| `all` | all samples |
| `parked` | the car moves 1.5 m or less from the first input to the last output position ("not moving" on the website) |
| `moving` | more than 1.5 m |
| `turning` | moving, and it turns by more than 15° |
| `labeled` | all cars but the ego car |
| `ego` | the ego car |

A file with the wrong shape stops the script with a message.

## License and credit

The samples come from the KITTI raw data, so they are under the same license:
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
Credit KITTI, no commercial use, and share changed versions under the same license.
If you use the samples, please cite the KITTI paper:

```bibtex
@article{Geiger2013IJRR,
  author = {Andreas Geiger and Philip Lenz and Christoph Stiller and Raquel Urtasun},
  title = {Vision meets Robotics: The KITTI Dataset},
  journal = {International Journal of Robotics Research (IJRR)},
  year = {2013}
}
```

The code of this repository is under the MIT license, see [LICENSE](LICENSE).
