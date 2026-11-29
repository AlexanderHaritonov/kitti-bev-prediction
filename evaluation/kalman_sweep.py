"""Grid sweep of the noise values of the Kalman filter.

measurement variance r: noise of one labeled position, m².
process variance q: velocity variance added per step, m² per step³. One q forward (x), one q sideways (y).

In the filter x and y do not mix: x uses only r and q forward, y only r and q sideways.
So each grid row uses one q for both, and scores x and y apart. Per r, the best q for x and the best q for y are taken.

Script: one row per (r, q) with ADE, FDE, NLL and 1σ coverage of x and y on one split.
Then the (r, q forward, q sideways) with the lowest NLL, on this split and on a second split.
Output: printed in the terminal only, no file. Reads samples/samples_<split>.npz.
"""
import argparse
import math

import numpy as np

from data_model.samples_io import read_samples
from evaluation.kalman_baseline import ConstantVarianceKalmanPredictor
from evaluation.metrics import (average_displacement_error, final_displacement_error,
                                negative_log_likelihood, one_sigma_coverage)

DEFAULT_MEASUREMENT_VARIANCES = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
DEFAULT_PROCESS_VARIANCES = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def kalman_predictions(past: np.ndarray,
                       output_steps: int,
                       measurement_variance: float,
                       forward_process_variance: float,
                       sideways_process_variance: float) -> tuple[np.ndarray, np.ndarray]:
    """mu and sigma of all samples, both (N, output steps, 2). past: (N, input steps, 3)."""
    predictor = ConstantVarianceKalmanPredictor(measurement_variance,
                                                forward_process_variance,
                                                sideways_process_variance)
    sample_count = past.shape[0]
    mu = np.zeros((sample_count, output_steps, 2))
    sigma = np.zeros((sample_count, output_steps, 2))
    for sample_index in range(sample_count):
        prediction = predictor.predict(past[sample_index], output_steps)
        mu[sample_index] = prediction.mu
        sigma[sample_index] = prediction.sigma
    return mu, sigma


def grid_row_scores(mu: np.ndarray, sigma: np.ndarray, future_xy: np.ndarray) -> dict[str, float]:
    """ADE, FDE, and NLL and coverage of x and of y. All arrays (N, output steps, 2)."""
    return {"ade": average_displacement_error(mu, future_xy),
            "fde": final_displacement_error(mu, future_xy),
            "nll_x": negative_log_likelihood(mu[:, :, 0:1], sigma[:, :, 0:1], future_xy[:, :, 0:1]),
            "nll_y": negative_log_likelihood(mu[:, :, 1:2], sigma[:, :, 1:2], future_xy[:, :, 1:2]),
            "coverage_x": one_sigma_coverage(mu[:, :, 0:1], sigma[:, :, 0:1], future_xy[:, :, 0:1]),
            "coverage_y": one_sigma_coverage(mu[:, :, 1:2], sigma[:, :, 1:2], future_xy[:, :, 1:2])}


def result_scores(mu: np.ndarray, sigma: np.ndarray, future_xy: np.ndarray) -> dict[str, float]:
    """ADE, FDE, NLL, coverage, and sigma x and y of the last step. All arrays (N, output steps, 2)."""
    return {"ade": average_displacement_error(mu, future_xy),
            "fde": final_displacement_error(mu, future_xy),
            "nll": negative_log_likelihood(mu, sigma, future_xy),
            "coverage": one_sigma_coverage(mu, sigma, future_xy),
            "last_sigma_x": float(sigma[0, -1, 0]),
            "last_sigma_y": float(sigma[0, -1, 1])}


def print_grid_header():
    print(f"{'r m²':>7} {'q m²/step³':>10}  {'ADE m':>6} {'FDE m':>6} "
          f"{'NLL x':>6} {'NLL y':>6} {'cov x':>6} {'cov y':>6}")


def print_grid_row(measurement_variance: float, process_variance: float, scores: dict[str, float]):
    print(f"{measurement_variance:>7.3g} {process_variance:>10.3g}  "
          f"{scores['ade']:>6.3f} {scores['fde']:>6.3f} "
          f"{scores['nll_x']:>6.3f} {scores['nll_y']:>6.3f} "
          f"{scores['coverage_x']:>6.3f} {scores['coverage_y']:>6.3f}")


def print_result_header():
    print(f"{'r m²':>7} {'q fwd':>8} {'q side':>8}  {'ADE m':>6} {'FDE m':>6} {'NLL':>6} {'cover':>6} "
          f"{'σx last':>7} {'σy last':>7}")


def print_result_row(measurement_variance: float, forward_process_variance: float,
                     sideways_process_variance: float, scores: dict[str, float]):
    print(f"{measurement_variance:>7.3g} {forward_process_variance:>8.3g} {sideways_process_variance:>8.3g}  "
          f"{scores['ade']:>6.3f} {scores['fde']:>6.3f} {scores['nll']:>6.3f} {scores['coverage']:>6.3f} "
          f"{scores['last_sigma_x']:>7.3f} {scores['last_sigma_y']:>7.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", default="training", help="split for the sweep (default: training)")
    parser.add_argument("--check-split", default="validation",
                        help="split for the best values (default: validation)")
    parser.add_argument("--measurement-variances", type=float, nargs="+",
                        default=DEFAULT_MEASUREMENT_VARIANCES, help="r values, m²")
    parser.add_argument("--process-variances", type=float, nargs="+",
                        default=DEFAULT_PROCESS_VARIANCES, help="q values, m² per step³, for x and y")
    args = parser.parse_args()

    samples = read_samples(args.split)
    past = samples.past
    future_xy = samples.future[:, :, :2]
    output_steps = future_xy.shape[1]
    print(f"\n{args.split}: {past.shape[0]} samples, {past.shape[1]} past steps, {output_steps} output steps")
    print("one q for x and y in each row. x forward, y sideways")
    print_grid_header()

    best_nll = math.inf
    best_measurement_variance = None
    best_forward_process_variance = None
    best_sideways_process_variance = None
    for measurement_variance in args.measurement_variances:
        best_nll_x = math.inf
        best_nll_y = math.inf
        best_q_x = None
        best_q_y = None
        for process_variance in args.process_variances:
            mu, sigma = kalman_predictions(past, output_steps, measurement_variance,
                                           process_variance, process_variance)
            scores = grid_row_scores(mu, sigma, future_xy)
            print_grid_row(measurement_variance, process_variance, scores)
            if scores["nll_x"] < best_nll_x:
                best_nll_x = scores["nll_x"]
                best_q_x = process_variance
            if scores["nll_y"] < best_nll_y:
                best_nll_y = scores["nll_y"]
                best_q_y = process_variance

        nll = best_nll_x + best_nll_y
        print(f"  r = {measurement_variance:g}: best q forward {best_q_x:g}, q sideways {best_q_y:g}, NLL {nll:.3f}")
        if nll < best_nll:
            best_nll = nll
            best_measurement_variance = measurement_variance
            best_forward_process_variance = best_q_x
            best_sideways_process_variance = best_q_y

    print(f"\nlowest NLL on {args.split}: r = {best_measurement_variance:g} m², "
          f"q forward = {best_forward_process_variance:g}, q sideways = {best_sideways_process_variance:g} m²/step³")

    print(f"\n{args.split}: {past.shape[0]} samples")
    print_result_header()
    mu, sigma = kalman_predictions(past,
                                   output_steps,
                                   best_measurement_variance,
                                   best_forward_process_variance, best_sideways_process_variance)
    print_result_row(best_measurement_variance, best_forward_process_variance, best_sideways_process_variance,
                     result_scores(mu, sigma, future_xy))

    check_samples = read_samples(args.check_split)
    check_past = check_samples.past
    check_future_xy = check_samples.future[:, :, :2]
    print(f"\n{args.check_split}: {check_past.shape[0]} samples")
    print_result_header()
    check_mu, check_sigma = kalman_predictions(check_past,
                                               output_steps,
                                               best_measurement_variance,
                                               best_forward_process_variance, best_sideways_process_variance)
    print_result_row(best_measurement_variance, best_forward_process_variance, best_sideways_process_variance,
                     result_scores(check_mu, check_sigma, check_future_xy))


if __name__ == "__main__":
    main()
