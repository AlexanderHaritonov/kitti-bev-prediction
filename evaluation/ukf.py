from dataclasses import dataclass
import numpy as np


@dataclass
class Ukf:
    """Unscented Kalman filter with a CTRV model (constant turn rate and velocity). One step is one frame."""
    measurement_variance: float
    yaw_measurement_variance: float
    acceleration_variance: float
    turn_acceleration_variance: float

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
