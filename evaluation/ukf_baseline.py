"""UKF baseline with a CTRV model (constant turn rate and velocity). It writes mu and sigma.

The filter starts from the first two past frames, filters the other past frames up to t, then predicts the output steps.
It measures x, y and the yaw of the box.

Output: predictions/ukf_<split>.npz, for training, validation and test.
"""
import argparse

import numpy as np

from data_model.data_classes import Prediction, Predictions
from data_model.predictions_io import predictions_path, save_predictions
from data_model.samples_io import read_samples
from evaluation.ukf import Ukf

MEASUREMENT_VARIANCE = 0.0001  # m², x and y
YAW_MEASUREMENT_VARIANCE = 0.0  # rad²
ACCELERATION_VARIANCE = 0.0  # (m per step²)²
TURN_ACCELERATION_VARIANCE = 0.0  # (rad per step²)²


class UkfPredictor:
    """Unscented Kalman filter with a CTRV model."""

    def __init__(self,
                 measurement_variance: float,
                 yaw_measurement_variance: float,
                 acceleration_variance: float,
                 turn_acceleration_variance: float):
        self.measurement_variance = measurement_variance
        self.yaw_measurement_variance = yaw_measurement_variance
        self.acceleration_variance = acceleration_variance
        self.turn_acceleration_variance = turn_acceleration_variance
        self.ukf = Ukf(measurement_variance, yaw_measurement_variance,
                       acceleration_variance, turn_acceleration_variance)

    def filter_past(self, past: np.ndarray) -> Ukf.Estimate:
        """Filter the past frames of one sample. Returns the estimate at t.

        past: (input steps, 3), x, y, yaw in the car frame at t. At least 2 steps.
        """
        raise NotImplementedError

    def predict_future(self, estimate: Ukf.Estimate, output_steps: int) -> Prediction:
        """Predict output_steps steps from the estimate at t.

        Returns Prediction with mu and sigma, both (output_steps, 2): x, y in the car frame at t.
        """
        raise NotImplementedError

    def predict(self, past: np.ndarray, output_steps: int) -> Prediction:
        """Filter the past frames of one sample, then predict output_steps steps in the future.

        past: (input steps, 3), x, y, yaw in the car frame at t. At least 2 steps.
        Returns Prediction with mu and sigma, both (output_steps, 2): x, y in the car frame at t.
        """
        estimate = self.filter_past(past)
        return self.predict_future(estimate, output_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args()

    predictor = UkfPredictor(MEASUREMENT_VARIANCE,
                             YAW_MEASUREMENT_VARIANCE,
                             ACCELERATION_VARIANCE,
                             TURN_ACCELERATION_VARIANCE)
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

        save_predictions("ukf", split, Predictions(mu=mu, sigma=sigma))
        print(f"{split}: wrote {predictions_path('ukf', split)}")


if __name__ == "__main__":
    main()
