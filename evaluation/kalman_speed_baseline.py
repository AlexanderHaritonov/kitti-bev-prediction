"""Kalman filter baseline whose process noise in the output steps depends on the speed of the car at t.

The past is filtered as in kalman_baseline.py, so mu is the same as there. Only sigma is different.
The speed of the filter at t picks one of three speed groups: standing, slow, fast.
Each group has its own forward and sideways process variance.

Output: predictions/kalman_speed_<split>.npz, for training, validation and test.
"""
import argparse
from dataclasses import dataclass

import numpy as np

from data_model.data_classes import Prediction, Predictions
from data_model.predictions_io import predictions_path, save_predictions
from data_model.samples_io import read_samples
from evaluation.linear_kalman import LinearKalman
from evaluation.kalman_baseline import (ConstantVarianceKalmanPredictor, MEASUREMENT_VARIANCE,
                                        FORWARD_PROCESS_VARIANCE, SIDEWAYS_PROCESS_VARIANCE)


@dataclass
class ProcessVariances:
    forward: float  # m² per step³, along x of the car at t
    sideways: float  # m² per step³, along y of the car at t


@dataclass
class SpeedGroups:
    """Three groups by the speed of the car at t, each with its own process variances in the output steps."""
    seconds_per_step: float
    slow_from_speed: float  # m/s. Under it: standing
    fast_from_speed: float  # m/s. From slow_from_speed to under it: slow. From it on: fast
    standing: ProcessVariances
    slow: ProcessVariances
    fast: ProcessVariances


SPEED_GROUP_NAMES = ["standing", "slow", "fast"]

# obtained from best NLL (negative log-likelihood) on training set, from evaluation/kalman_speed_sweep.py
SLOW_FROM_SPEED = 0.5  # m/s
FAST_FROM_SPEED = 8.0  # m/s
STANDING_PROCESS_VARIANCES = ProcessVariances(forward=3e-5, sideways=2e-5)
SLOW_PROCESS_VARIANCES = ProcessVariances(forward=1e-3, sideways=5e-4)
FAST_PROCESS_VARIANCES = ProcessVariances(forward=4e-4, sideways=1.5e-4)


class SpeedDependentKalmanPredictor:
    """Filters the past as ConstantVarianceKalmanPredictor. The output steps use the q of the car's speed group at t."""

    def __init__(self,
                 measurement_variance: float,
                 forward_process_variance: float,
                 sideways_process_variance: float,
                 speed_groups: SpeedGroups):
        """forward_process_variance, sideways_process_variance: for the past steps, m² per step³."""
        self.speed_groups = speed_groups
        self.past_predictor = ConstantVarianceKalmanPredictor(measurement_variance,
                                                              forward_process_variance,
                                                              sideways_process_variance)
        self.standing_predictor = ConstantVarianceKalmanPredictor(measurement_variance,
                                                                  speed_groups.standing.forward,
                                                                  speed_groups.standing.sideways)
        self.slow_predictor = ConstantVarianceKalmanPredictor(measurement_variance,
                                                              speed_groups.slow.forward,
                                                              speed_groups.slow.sideways)
        self.fast_predictor = ConstantVarianceKalmanPredictor(measurement_variance,
                                                              speed_groups.fast.forward,
                                                              speed_groups.fast.sideways)

    def speed_group_at_t(self, estimate: LinearKalman.Estimate) -> str:
        """"standing", "slow" or "fast", from the velocity of the estimate at t."""
        speed = float(np.linalg.norm(estimate.velocity)) / self.speed_groups.seconds_per_step  # m/s
        if speed < self.speed_groups.slow_from_speed:
            return "standing"
        elif speed < self.speed_groups.fast_from_speed:
            return "slow"
        else:
            return "fast"

    def predict(self, past: np.ndarray, output_steps: int) -> Prediction:
        """Filter the past positions of one sample, then predict output_steps steps in the future.

        past: (input steps, 3), x, y, yaw in the car frame at t. At least 2 steps. Yaw is not used.
        Returns Prediction with mu and sigma, both (output_steps, 2): x, y in the car frame at t.
        """
        estimate = self.past_predictor.filter_past(past)
        group = self.speed_group_at_t(estimate)
        if group == "standing":
            future_predictor = self.standing_predictor
        elif group == "slow":
            future_predictor = self.slow_predictor
        else:
            future_predictor = self.fast_predictor
        return future_predictor.predict_future(estimate, output_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    for split in ["training", "validation", "test"]:
        samples = read_samples(split)
        sample_count = samples.past.shape[0]
        output_steps = samples.future.shape[1]

        speed_groups = SpeedGroups(seconds_per_step=samples.seconds_per_step,
                                   slow_from_speed=SLOW_FROM_SPEED,
                                   fast_from_speed=FAST_FROM_SPEED,
                                   standing=STANDING_PROCESS_VARIANCES,
                                   slow=SLOW_PROCESS_VARIANCES,
                                   fast=FAST_PROCESS_VARIANCES)
        predictor = SpeedDependentKalmanPredictor(MEASUREMENT_VARIANCE,
                                                  FORWARD_PROCESS_VARIANCE,
                                                  SIDEWAYS_PROCESS_VARIANCE,
                                                  speed_groups)

        mu = np.zeros((sample_count, output_steps, 2))
        sigma = np.zeros((sample_count, output_steps, 2))
        for sample_index in range(sample_count):
            prediction = predictor.predict(samples.past[sample_index], output_steps)
            mu[sample_index] = prediction.mu
            sigma[sample_index] = prediction.sigma

        save_predictions("kalman_speed", split, Predictions(mu=mu, sigma=sigma))
        print(f"{split}: wrote {predictions_path('kalman_speed', split)}")


if __name__ == "__main__":
    main()
