from dataclasses import dataclass
import numpy as np

StateType = np.ndarray       # (5,)   [px, py, speed, heading, turn rate]
CovarianceType = np.ndarray  # (5, 5)


@dataclass
class Ukf:
    """Unscented Kalman filter with a CTRV model (constant turn rate and velocity). One step is one frame."""
    measurement_variance: float
    yaw_measurement_variance: float
    acceleration_variance: float
    turn_acceleration_variance: float

    @dataclass
    class Estimate:
        state: StateType
        covariance: CovarianceType

        @property
        def position(self):
            return self.state[0:2]

    def motion_model(self, state: StateType) -> StateType:
        """Move one state one step with CTRV."""
        px, py, speed, heading, turn_rate = state

        if abs(turn_rate) > 1e-6:
            new_px = px + speed / turn_rate * (np.sin(heading + turn_rate) - np.sin(heading))
            new_py = py + speed / turn_rate * (np.cos(heading) - np.cos(heading + turn_rate))
        else:
            # straight line
            new_px = px + speed * np.cos(heading)
            new_py = py + speed * np.sin(heading)

        return np.array([new_px, new_py, speed, heading + turn_rate, turn_rate])

    # picks px, py, heading out of the state
    measurement_model = np.array([
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
    ])

    def predict(self, estimate: Estimate) -> Estimate:
        raise NotImplementedError

    def update(self, prediction: Estimate, measurement: np.ndarray) -> Estimate:
        """measurement: (3,), x, y, yaw."""
        raise NotImplementedError
