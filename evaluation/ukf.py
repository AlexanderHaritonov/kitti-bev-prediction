from dataclasses import dataclass
import numpy as np


class Ukf:
    """Unscented Kalman filter with a CTRV model (constant turn rate and velocity). One step is one frame."""

    def __init__(self,
                 measurement_variance: float,
                 yaw_measurement_variance: float,
                 acceleration_variance: float,
                 turn_acceleration_variance: float):
        self.measurement_variance = measurement_variance
        self.yaw_measurement_variance = yaw_measurement_variance
        self.acceleration_variance = acceleration_variance
        self.turn_acceleration_variance = turn_acceleration_variance

    @dataclass
    class Estimate:
        state: np.ndarray        # (5,)   [px, py, speed, heading, turn rate]
        covariance: np.ndarray   # (5, 5)

        @property
        def position(self):
            return self.state[0:2]

    def predict(self, estimate: Estimate) -> Estimate:
        raise NotImplementedError

    def update(self, prediction: Estimate, measurement: np.ndarray) -> Estimate:
        """measurement: (3,), x, y, yaw."""
        raise NotImplementedError
