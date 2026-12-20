"""Kalman filter baseline with a constant-velocity model. It writes mu and sigma.

The filter starts from the first two past positions, filters the other past positions up to t, then predicts the output steps.
The process noise is the same in the past and in the output steps.

Output: predictions/kalman_<split>.npz, for training, validation and test.
"""
import argparse

import numpy as np

from data_model.data_classes import Prediction, Predictions
from data_model.predictions_io import predictions_path, save_predictions
from data_model.samples_io import read_samples
from evaluation.linear_kalman import LinearKalman

# obtained from best NLL (negative log-likelihood) on training set, from evaluation/kalman_sweep.py
MEASUREMENT_VARIANCE = 0.0001  # m²
FORWARD_PROCESS_VARIANCE = 0.0004  # m² per step³, along x of the car at t
SIDEWAYS_PROCESS_VARIANCE = 0.0002  # m² per step³, along y of the car at t


class ConstantVarianceKalmanPredictor:
    """Kalman filter with the same process noise in the past and in the output steps."""

    def __init__(self,
                 measurement_variance: float,
                 forward_process_variance: float,
                 sideways_process_variance: float):
        self.measurement_variance = measurement_variance
        self.forward_process_variance = forward_process_variance
        self.sideways_process_variance = sideways_process_variance
        self.kalman = LinearKalman(measurement_variance, forward_process_variance, sideways_process_variance)

    def filter_past(self, past: np.ndarray) -> LinearKalman.Estimate:
        """Filter the past positions of one sample. Returns the estimate at t.

        past: (input steps, 3), x, y, yaw in the car frame at t. At least 2 steps. Yaw is not used.
        """
        positions = past[:, :2].astype(np.float64)  # (input steps, 2)
        input_steps = past.shape[0]

        # start from the first two positions
        state = np.zeros(4)
        state[0:2] = positions[1]
        state[2:4] = positions[1] - positions[0]
        r = self.measurement_variance
        covariance = np.array([
            [r, 0, r,     0    ],
            [0, r, 0,     r    ],
            [r, 0, 2 * r, 0    ],
            [0, r, 0,     2 * r],
        ])
        estimate = LinearKalman.Estimate(state, covariance)

        for step in range(2, input_steps):
            predicted_estimate = self.kalman.predict(estimate)
            estimate = self.kalman.update(predicted_estimate, positions[step])
        return estimate

    def predict_future(self, estimate: LinearKalman.Estimate, output_steps: int) -> Prediction:
        """Predict output_steps steps from the estimate at t.

        Returns Prediction with mu and sigma, both (output_steps, 2): x, y in the car frame at t.
        """
        mu = np.zeros((output_steps, 2))
        sigma = np.zeros((output_steps, 2))
        for step in range(output_steps):
            estimate = self.kalman.predict(estimate)
            mu[step] = estimate.position
            # sigma includes the measurement noise of the future labels
            sigma[step, 0] = np.sqrt(estimate.covariance[0, 0] + self.measurement_variance)
            sigma[step, 1] = np.sqrt(estimate.covariance[1, 1] + self.measurement_variance)
        return Prediction(mu=mu, sigma=sigma)

    def predict(self, past: np.ndarray, output_steps: int) -> Prediction:
        """Filter the past positions of one sample, then predict output_steps steps in the future.

        past: (input steps, 3), x, y, yaw in the car frame at t. At least 2 steps. Yaw is not used.
        Returns Prediction with mu and sigma, both (output_steps, 2): x, y in the car frame at t.
        """
        estimate = self.filter_past(past)
        return self.predict_future(estimate, output_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    predictor = ConstantVarianceKalmanPredictor(MEASUREMENT_VARIANCE,
                                                FORWARD_PROCESS_VARIANCE,
                                                SIDEWAYS_PROCESS_VARIANCE)
    for split in ["training", "validation", "test"]:
        samples = read_samples(split)
        sample_count = samples.past.shape[0]
        output_steps = samples.future.shape[1]

        mu = np.zeros((sample_count, output_steps, 2))
        sigma = np.zeros((sample_count, output_steps, 2))
        for sample_index in range(sample_count):
            prediction = predictor.predict(samples.past[sample_index], output_steps)
            mu[sample_index] = prediction.mu
            sigma[sample_index] = prediction.sigma

        save_predictions("kalman", split, Predictions(mu=mu, sigma=sigma))
        print(f"{split}: wrote {predictions_path('kalman', split)}")


if __name__ == "__main__":
    main()
