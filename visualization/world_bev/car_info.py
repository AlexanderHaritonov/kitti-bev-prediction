"""Data of the info panel of a drive page: one entry per car the page can show. Numbers only, no drawing.

Parked cars: how much their positions jitter around their mean.
The ego car and the moving cars at each frame of the page: size, frames, motion, the sample with t at the frame,
and the scores of each predictor on that sample.
Positions are raw, not smoothed: speeds, accelerations and yaw rates are differences between the positions
MOTION_HALF_WINDOW_FRAMES before and after a frame, about 1 s apart.
"""
import math
from dataclasses import dataclass

import numpy as np

import visualization.world_bev.plot_world_bev as world_bev
from data_model.data_classes import Predictions, Samples, VehicleTrack
from evaluation.kalman_baseline import FORWARD_PROCESS_VARIANCE, MEASUREMENT_VARIANCE, SIDEWAYS_PROCESS_VARIANCE
from evaluation.kalman_speed_baseline import (FAST_FROM_SPEED, FAST_PROCESS_VARIANCES, SLOW_FROM_SPEED,
                                              SLOW_PROCESS_VARIANCES, STANDING_PROCESS_VARIANCES,
                                              SpeedDependentKalmanPredictor, SpeedGroups)
from evaluation.metrics import (average_displacement_error, displacement_errors, final_displacement_error,
                                negative_log_likelihood, one_sigma_coverage)

MOTION_HALF_WINDOW_FRAMES = 5  # frames before and after a frame, about 0.5 s each


@dataclass
class ParkedCarInfo:
    key: str  # "ego" or the track id, for HTML ids
    track_id: int
    object_type: str  # Car, Van or Truck
    color: str
    length: float | None  # m, None: no size in the data
    width: float | None  # m
    frame_count: int
    duration: float  # s, from the first to the last frame
    rms: float  # m, RMS distance of the positions from their mean
    largest: float  # m, largest distance from the mean


@dataclass
class TrackMotion:
    """Motion of a track at one frame and over the whole track."""
    speed: float  # m/s at the frame
    acceleration: float  # m/s² at the frame
    yaw_rate: float  # degrees/s at the frame, + = left
    distance_driven: float  # m, whole track
    mean_speed: float  # m/s, whole track
    max_speed: float  # m/s, whole track


@dataclass
class SampleFacts:
    """The sample with t at the page's frame."""
    past_seconds: float  # from the first input position to t
    future_seconds: float  # from t to the last output position
    displacement: float  # m, from the first input to the last output position
    yaw_change: float  # degrees, from the first input to the last output frame, + = left


@dataclass
class PredictorScores:
    """Scores of one predictor on one sample."""
    predictor: str
    ade: float  # m
    fde: float  # m
    nll: float | None  # None: no sigma
    coverage: float | None  # share of x and y errors under 1σ. None: no sigma
    last_sigma_forward: float | None  # m, 1σ at the last output step, along x of the car at t
    last_sigma_sideways: float | None  # m, along y of the car at t
    errors: np.ndarray  # (output_steps,) m, from mu to the true position
    sigma_radii: np.ndarray | None  # (output_steps,) m, 1σ radius toward the true position
    speed_group: str | None  # kalman_speed only: "standing", "slow" or "fast"
    filter_speed: float | None  # m/s, kalman_speed only: speed of the filter at t, it picks the group


@dataclass
class MovingCarInfo:
    """The ego car or a moving car at one frame of the page."""
    key: str  # "<frame>_ego" or "<frame>_<track id>", for HTML ids
    frame: int  # the motion, the sample and the scores are at this frame
    track_id: int
    object_type: str  # Car, Van, Truck or Ego
    color: str
    length: float | None  # m, None: no size in the data
    width: float | None  # m
    first_frame: int
    last_frame: int
    duration: float  # s, from the first to the last frame
    motion: TrackMotion
    distance_to_ego: float | None  # m, centre to centre. None for the ego car
    sample: SampleFacts | None  # None: no sample at this frame
    scores: list[PredictorScores]  # one per predictor, empty without a sample


def parked_car_info(track: VehicleTrack, color: str) -> ParkedCarInfo:
    rms, largest = world_bev.track_spread(track)
    return ParkedCarInfo(key=world_bev.car_key(track),
                         track_id=track.track_id,
                         object_type=track.object_type,
                         color=color,
                         length=track.length,
                         width=track.width,
                         frame_count=len(track.frames),
                         duration=float(track.times[-1] - track.times[0]),
                         rms=rms,
                         largest=largest)


# Motion

def window_indices(track: VehicleTrack, index: int) -> tuple[int, int]:
    """First and last index of the window around index: MOTION_HALF_WINDOW_FRAMES before and after,
    shorter at the ends of the track."""
    start = max(index - MOTION_HALF_WINDOW_FRAMES, 0)
    end = min(index + MOTION_HALF_WINDOW_FRAMES, len(track.frames) - 1)
    return start, end


def track_speeds(track: VehicleTrack) -> np.ndarray:
    """(N,) m/s at every frame: distance between the ends of the window around it, over the window's time.
    0 for a track of one frame."""
    speeds = np.zeros(len(track.frames))
    for index in range(len(track.frames)):
        start, end = window_indices(track, index)
        if end == start:
            continue
        difference = track.positions[end, :2] - track.positions[start, :2]
        speeds[index] = math.hypot(difference[0], difference[1]) / (track.times[end] - track.times[start])
    return speeds


def distance_driven(track: VehicleTrack) -> float:
    """Metres along the track: straight lines between positions one window apart, and to the last position."""
    window_frames = 2 * MOTION_HALF_WINDOW_FRAMES
    indices = list(range(0, len(track.frames), window_frames))
    if indices[-1] != len(track.frames) - 1:
        indices.append(len(track.frames) - 1)
    distance = 0.0
    for i in range(1, len(indices)):
        difference = track.positions[indices[i], :2] - track.positions[indices[i - 1], :2]
        distance += math.hypot(difference[0], difference[1])
    return distance


def track_motion(track: VehicleTrack, frame: int) -> TrackMotion:
    """Motion at the frame, from the window around it, and over the whole track."""
    speeds = track_speeds(track)
    index = frame - track.frames[0]  # frames of a track are consecutive
    start, end = window_indices(track, index)
    acceleration = 0.0
    yaw_rate = 0.0
    if end > start:
        window_seconds = track.times[end] - track.times[start]
        acceleration = (speeds[end] - speeds[start]) / window_seconds
        yaw_rate = math.degrees(track.yaws[end] - track.yaws[start]) / window_seconds  # yaws are unwrapped
    distance = distance_driven(track)
    duration = track.times[-1] - track.times[0]
    mean_speed = 0.0
    if duration > 0:
        mean_speed = distance / duration
    return TrackMotion(speed=float(speeds[index]),
                       acceleration=float(acceleration),
                       yaw_rate=float(yaw_rate),
                       distance_driven=distance,
                       mean_speed=float(mean_speed),
                       max_speed=float(speeds.max()))


# Sample and predictions

def sample_index_at(samples: Samples, drive: str, track_id: int, frame: int) -> int | None:
    """Index of the sample of this track with t at the frame. None: no such sample."""
    indices = np.nonzero((samples.drive == drive) & (samples.track_id == track_id) & (samples.frame == frame))[0]
    if len(indices) == 0:
        return None
    if len(indices) > 1:
        raise ValueError(f"{drive} track {track_id}: {len(indices)} samples at frame {frame}")
    return int(indices[0])


def sample_facts(samples: Samples, sample_index: int) -> SampleFacts:
    input_steps = samples.past.shape[1]
    output_steps = samples.future.shape[1]
    return SampleFacts(past_seconds=(input_steps - 1) * samples.seconds_per_step,
                       future_seconds=output_steps * samples.seconds_per_step,
                       displacement=float(samples.displacement[sample_index]),
                       yaw_change=math.degrees(float(samples.yaw_change[sample_index])))


def sigma_radii_toward_truth(mu: np.ndarray, sigma: np.ndarray, true_future: np.ndarray) -> np.ndarray:
    """Radius of each step's 1σ ellipse in the direction from mu to the true position, m.
    The true position is inside the ellipse if its distance from mu is smaller.

    mu, sigma, true_future: (output_steps, 2), x, y in the car frame at t. Returns (output_steps,).
    """
    difference = true_future - mu
    angles = np.arctan2(difference[:, 1], difference[:, 0])
    return 1 / np.sqrt((np.cos(angles) / sigma[:, 0]) ** 2 + (np.sin(angles) / sigma[:, 1]) ** 2)


def kalman_speed_group(past: np.ndarray, seconds_per_step: float) -> tuple[str, float]:
    """Speed group of the car at t and the filter's speed there (m/s), as kalman_speed_baseline.py finds them."""
    speed_groups = SpeedGroups(seconds_per_step=seconds_per_step,
                               slow_from_speed=SLOW_FROM_SPEED,
                               fast_from_speed=FAST_FROM_SPEED,
                               standing=STANDING_PROCESS_VARIANCES,
                               slow=SLOW_PROCESS_VARIANCES,
                               fast=FAST_PROCESS_VARIANCES)
    predictor = SpeedDependentKalmanPredictor(MEASUREMENT_VARIANCE,
                                              FORWARD_PROCESS_VARIANCE,
                                              SIDEWAYS_PROCESS_VARIANCE,
                                              speed_groups)
    estimate = predictor.past_predictor.filter_past(past)
    speed = float(np.linalg.norm(estimate.velocity)) / seconds_per_step
    return predictor.speed_group_at_t(estimate), speed


def predictor_scores(samples: Samples, sample_index: int, predictor: str,
                     predictions: Predictions) -> PredictorScores:
    # one sample, shapes (1, output_steps, 2) as the functions of metrics.py take them
    mu = predictions.mu[sample_index:sample_index + 1]
    true_future = samples.future[sample_index:sample_index + 1, :, :2]
    nll = None
    coverage = None
    last_sigma_forward = None
    last_sigma_sideways = None
    sigma_radii = None
    if predictions.sigma is not None:
        sigma = predictions.sigma[sample_index:sample_index + 1]
        nll = negative_log_likelihood(mu, sigma, true_future)
        coverage = one_sigma_coverage(mu, sigma, true_future)
        last_sigma_forward = float(sigma[0, -1, 0])
        last_sigma_sideways = float(sigma[0, -1, 1])
        sigma_radii = sigma_radii_toward_truth(mu[0], sigma[0], true_future[0])
    speed_group = None
    filter_speed = None
    if predictor == "kalman_speed":
        speed_group, filter_speed = kalman_speed_group(samples.past[sample_index], samples.seconds_per_step)
    return PredictorScores(predictor=predictor,
                           ade=average_displacement_error(mu, true_future),
                           fde=final_displacement_error(mu, true_future),
                           nll=nll,
                           coverage=coverage,
                           last_sigma_forward=last_sigma_forward,
                           last_sigma_sideways=last_sigma_sideways,
                           errors=displacement_errors(mu, true_future)[0],
                           sigma_radii=sigma_radii,
                           speed_group=speed_group,
                           filter_speed=filter_speed)


def moving_car_info(car: world_bev.CarPose, ego: world_bev.CarPose | None, color: str, drive: str, frame: int,
                    samples: Samples, predictions_by_predictor: dict[str, Predictions]) -> MovingCarInfo:
    """car: the ego car or a moving car at the frame. ego: the ego car at the frame, None if it is not there."""
    track = car.track
    distance_to_ego = None
    if ego is not None and track.object_type != "Ego":
        difference = car.xy - ego.xy
        distance_to_ego = math.hypot(difference[0], difference[1])

    sample = None
    scores = []
    sample_index = sample_index_at(samples, drive, track.track_id, frame)
    if sample_index is not None:
        sample = sample_facts(samples, sample_index)
        for predictor in predictions_by_predictor:
            scores.append(predictor_scores(samples, sample_index, predictor, predictions_by_predictor[predictor]))

    return MovingCarInfo(key=f"{frame}_{world_bev.car_key(track)}",
                         frame=frame,
                         track_id=track.track_id,
                         object_type=track.object_type,
                         color=color,
                         length=track.length,
                         width=track.width,
                         first_frame=int(track.frames[0]),
                         last_frame=int(track.frames[-1]),
                         duration=float(track.times[-1] - track.times[0]),
                         motion=track_motion(track, frame),
                         distance_to_ego=distance_to_ego,
                         sample=sample,
                         scores=scores)
