"""Kalman filter baseline whose process noise in the output steps depends on the speed of the car at t.

The past is filtered as in kalman_baseline.py, so mu is the same as there. Only sigma is different.
The speed of the filter at t picks a speed group. Each group has its own forward and sideways process variance.
"""
import numpy as np

from data_model.data_classes import Prediction
from evaluation.kalman_baseline import ConstantVarianceKalmanPredictor


class SpeedDependentKalmanPredictor:
    """Filters the past as ConstantVarianceKalmanPredictor. The output steps use the q of the car's speed group at t."""

    def __init__(self,
                 measurement_variance: float,
                 forward_process_variance: float,
                 sideways_process_variance: float,
                 seconds_per_step: float,
                 speed_group_edges: list[float],
                 forward_process_variances_by_group: list[float],
                 sideways_process_variances_by_group: list[float]):
        """forward_process_variance, sideways_process_variance: for the past steps, m² per step³.
        speed_group_edges: m/s, ascending. With n edges there are n + 1 groups.
        forward_process_variances_by_group, sideways_process_variances_by_group: one q per group, m² per step³.
        """
        group_count = len(speed_group_edges) + 1
        if len(forward_process_variances_by_group) != group_count:
            raise ValueError(f"{len(forward_process_variances_by_group)} forward process variances "
                             f"for {group_count} speed groups")
        if len(sideways_process_variances_by_group) != group_count:
            raise ValueError(f"{len(sideways_process_variances_by_group)} sideways process variances "
                             f"for {group_count} speed groups")

        self.seconds_per_step = seconds_per_step
        self.speed_group_edges = speed_group_edges
        self.forward_process_variances_by_group = forward_process_variances_by_group
        self.sideways_process_variances_by_group = sideways_process_variances_by_group
        self.past_predictor = ConstantVarianceKalmanPredictor(measurement_variance,
                                                              forward_process_variance,
                                                              sideways_process_variance)
        self.future_predictors = []  # one per speed group
        for group in range(group_count):
            self.future_predictors.append(ConstantVarianceKalmanPredictor(measurement_variance,
                                                                          forward_process_variances_by_group[group],
                                                                          sideways_process_variances_by_group[group]))

    def speed_group(self, speed: float) -> int:
        """Group of a speed in m/s: 0 under the first edge, 1 from the first to the second edge, and so on."""
        group = 0
        for edge in self.speed_group_edges:
            if speed >= edge:
                group += 1
        return group

    def predict(self, past: np.ndarray, output_steps: int) -> Prediction:
        """Filter the past positions of one sample, then predict output_steps steps in the future.

        past: (input steps, 3), x, y, yaw in the car frame at t. At least 2 steps. Yaw is not used.
        Returns Prediction with mu and sigma, both (output_steps, 2): x, y in the car frame at t.
        """
        estimate = self.past_predictor.filter_past(past)
        speed = float(np.linalg.norm(estimate.velocity)) / self.seconds_per_step  # m/s
        group = self.speed_group(speed)
        return self.future_predictors[group].predict_future(estimate, output_steps)
