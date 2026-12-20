"""Sweep of the process variances of the output steps of kalman_speed, one pair per speed group.

The past is filtered as in kalman_baseline.py, with its r and q. The speed of the filter at t picks the speed group.
In the output steps x and y do not mix, and each sample is in one group.
So each grid row uses one q for all groups and both axes, and scores each group and axis apart.
Per group, the best q for x (forward) and the best q for y (sideways) are taken.

Script: one row per q with the NLL of x and y in each speed group, on one split. Then the best q per group,
and kalman against kalman_speed with these q, on this split and on a second split.
Output: printed in the terminal only, no file. Reads samples/samples_<split>.npz.
"""
import argparse
import math

import numpy as np

from data_model.data_classes import Samples
from data_model.samples_io import read_samples
from evaluation.linear_kalman import LinearKalman
from evaluation.kalman_baseline import (ConstantVarianceKalmanPredictor, MEASUREMENT_VARIANCE,
                                        FORWARD_PROCESS_VARIANCE, SIDEWAYS_PROCESS_VARIANCE)
from evaluation.kalman_speed_baseline import (ProcessVariances, SpeedGroups, SpeedDependentKalmanPredictor,
                                              SPEED_GROUP_NAMES, SLOW_FROM_SPEED, FAST_FROM_SPEED,
                                              STANDING_PROCESS_VARIANCES, SLOW_PROCESS_VARIANCES,
                                              FAST_PROCESS_VARIANCES)
from evaluation.metrics import (average_displacement_error, final_displacement_error,
                                negative_log_likelihood, one_sigma_coverage)

DEFAULT_PROCESS_VARIANCES = [0.0, 1e-5, 2e-5, 3e-5, 5e-5, 7e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 4e-4, 5e-4,
                             7e-4, 1e-3, 1.5e-3, 2e-3, 3e-3]


def speed_groups_with(seconds_per_step: float,
                      standing: ProcessVariances,
                      slow: ProcessVariances,
                      fast: ProcessVariances) -> SpeedGroups:
    """SpeedGroups with the speeds of kalman_speed_baseline.py and the given process variances."""
    return SpeedGroups(seconds_per_step=seconds_per_step,
                       slow_from_speed=SLOW_FROM_SPEED,
                       fast_from_speed=FAST_FROM_SPEED,
                       standing=standing,
                       slow=slow,
                       fast=fast)


def filtered_past(samples: Samples) -> tuple[list[LinearKalman.Estimate], np.ndarray]:
    """Estimate at t and speed group name of each sample. The q of the output steps is not used here."""
    speed_groups = speed_groups_with(samples.seconds_per_step,
                                     STANDING_PROCESS_VARIANCES,
                                     SLOW_PROCESS_VARIANCES,
                                     FAST_PROCESS_VARIANCES)
    predictor = SpeedDependentKalmanPredictor(MEASUREMENT_VARIANCE,
                                              FORWARD_PROCESS_VARIANCE,
                                              SIDEWAYS_PROCESS_VARIANCE,
                                              speed_groups)
    sample_count = samples.past.shape[0]
    estimates = []
    groups = []
    for sample_index in range(sample_count):
        estimate = predictor.past_predictor.filter_past(samples.past[sample_index])
        estimates.append(estimate)
        groups.append(predictor.speed_group_at_t(estimate))
    return estimates, np.array(groups)


def future_predictions(estimates: list[LinearKalman.Estimate],
                       output_steps: int,
                       forward_process_variance: float,
                       sideways_process_variance: float) -> tuple[np.ndarray, np.ndarray]:
    """mu and sigma of all samples from their estimates at t, both (N, output steps, 2)."""
    predictor = ConstantVarianceKalmanPredictor(MEASUREMENT_VARIANCE,
                                                forward_process_variance,
                                                sideways_process_variance)
    sample_count = len(estimates)
    mu = np.zeros((sample_count, output_steps, 2))
    sigma = np.zeros((sample_count, output_steps, 2))
    for sample_index in range(sample_count):
        prediction = predictor.predict_future(estimates[sample_index], output_steps)
        mu[sample_index] = prediction.mu
        sigma[sample_index] = prediction.sigma
    return mu, sigma


def axis_nll(mu: np.ndarray, sigma: np.ndarray, future_xy: np.ndarray, axis: int) -> float:
    """NLL of one axis, 0 = x, 1 = y. All arrays (N, output steps, 2)."""
    return negative_log_likelihood(mu[:, :, axis:axis + 1],
                                   sigma[:, :, axis:axis + 1],
                                   future_xy[:, :, axis:axis + 1])


def print_comparison(split: str,
                     samples: Samples,
                     standing: ProcessVariances,
                     slow: ProcessVariances,
                     fast: ProcessVariances):
    """kalman and kalman_speed on one split: ADE, FDE, NLL and coverage, and NLL per speed group."""
    past = samples.past
    future_xy = samples.future[:, :, :2]
    sample_count = past.shape[0]
    output_steps = future_xy.shape[1]
    estimates, groups = filtered_past(samples)

    kalman_mu, kalman_sigma = future_predictions(estimates, output_steps,
                                                 FORWARD_PROCESS_VARIANCE, SIDEWAYS_PROCESS_VARIANCE)

    speed_predictor = SpeedDependentKalmanPredictor(MEASUREMENT_VARIANCE,
                                                    FORWARD_PROCESS_VARIANCE,
                                                    SIDEWAYS_PROCESS_VARIANCE,
                                                    speed_groups_with(samples.seconds_per_step, standing, slow, fast))
    speed_mu = np.zeros((sample_count, output_steps, 2))
    speed_sigma = np.zeros((sample_count, output_steps, 2))
    for sample_index in range(sample_count):
        prediction = speed_predictor.predict(past[sample_index], output_steps)
        speed_mu[sample_index] = prediction.mu
        speed_sigma[sample_index] = prediction.sigma

    counts = ""
    for group in SPEED_GROUP_NAMES:
        counts += f", {group}: {int((groups == group).sum())}"
    print(f"\n{split}: {sample_count} samples{counts}")
    header = f"{'predictor':<13} {'ADE m':>6} {'FDE m':>6} {'NLL':>6} {'cover':>6}"
    for group in SPEED_GROUP_NAMES:
        header += f" {'NLL ' + group:>12}"
    print(header)

    rows = [("kalman", kalman_mu, kalman_sigma), ("kalman_speed", speed_mu, speed_sigma)]
    for name, mu, sigma in rows:
        row = (f"{name:<13} {average_displacement_error(mu, future_xy):>6.3f} "
               f"{final_displacement_error(mu, future_xy):>6.3f} "
               f"{negative_log_likelihood(mu, sigma, future_xy):>6.3f} "
               f"{one_sigma_coverage(mu, sigma, future_xy):>6.3f}")
        for group in SPEED_GROUP_NAMES:
            in_group = groups == group
            if in_group.sum() == 0:
                row += f" {'-':>12}"
            else:
                group_nll = negative_log_likelihood(mu[in_group], sigma[in_group], future_xy[in_group])
                row += f" {group_nll:>12.3f}"
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", default="training", help="split for the sweep (default: training)")
    parser.add_argument("--check-split", default="validation",
                        help="split for the best values (default: validation)")
    parser.add_argument("--process-variances", type=float, nargs="+",
                        default=DEFAULT_PROCESS_VARIANCES, help="q values of the output steps, m² per step³")
    args = parser.parse_args()

    samples = read_samples(args.split)
    future_xy = samples.future[:, :, :2]
    output_steps = future_xy.shape[1]
    estimates, groups = filtered_past(samples)
    for group in SPEED_GROUP_NAMES:
        if (groups == group).sum() == 0:
            raise ValueError(f"no {args.split} samples in speed group {group}")

    print(f"\n{args.split}: {samples.past.shape[0]} samples. Past filtered with r = {MEASUREMENT_VARIANCE:g}, "
          f"q forward = {FORWARD_PROCESS_VARIANCE:g}, q sideways = {SIDEWAYS_PROCESS_VARIANCE:g}")
    print(f"speed groups: standing under {SLOW_FROM_SPEED:g} m/s, slow {SLOW_FROM_SPEED:g} to {FAST_FROM_SPEED:g} m/s, "
          f"fast from {FAST_FROM_SPEED:g} m/s")
    print("NLL of x (forward) and y (sideways) per speed group. One q for all groups and both axes in each row")
    header = f"{'q m²/step³':>10}"
    for group in SPEED_GROUP_NAMES:
        header += f" {group + ' x':>10} {group + ' y':>10}"
    print(header)

    best_nll_x = {}
    best_nll_y = {}
    best_q_x = {}
    best_q_y = {}
    for group in SPEED_GROUP_NAMES:
        best_nll_x[group] = math.inf
        best_nll_y[group] = math.inf
        best_q_x[group] = 0.0
        best_q_y[group] = 0.0
    # the same for all samples: the covariance does not depend on the positions
    last_sigma_x_by_q = {}
    last_sigma_y_by_q = {}
    for process_variance in args.process_variances:
        mu, sigma = future_predictions(estimates, output_steps, process_variance, process_variance)
        last_sigma_x_by_q[process_variance] = float(sigma[0, -1, 0])
        last_sigma_y_by_q[process_variance] = float(sigma[0, -1, 1])
        row = f"{process_variance:>10.3g}"
        for group in SPEED_GROUP_NAMES:
            in_group = groups == group
            nll_x = axis_nll(mu[in_group], sigma[in_group], future_xy[in_group], 0)
            nll_y = axis_nll(mu[in_group], sigma[in_group], future_xy[in_group], 1)
            row += f" {nll_x:>10.3f} {nll_y:>10.3f}"
            if nll_x < best_nll_x[group]:
                best_nll_x[group] = nll_x
                best_q_x[group] = process_variance
            if nll_y < best_nll_y[group]:
                best_nll_y[group] = nll_y
                best_q_y[group] = process_variance
        print(row)

    print(f"\nbest q per speed group on {args.split}")
    print(f"{'group':>8} {'samples':>7} {'q fwd':>8} {'q side':>8} {'NLL x':>6} {'NLL y':>6} "
          f"{'σx last':>7} {'σy last':>7}")
    for group in SPEED_GROUP_NAMES:
        print(f"{group:>8} {int((groups == group).sum()):>7} {best_q_x[group]:>8.3g} {best_q_y[group]:>8.3g} "
              f"{best_nll_x[group]:>6.3f} {best_nll_y[group]:>6.3f} "
              f"{last_sigma_x_by_q[best_q_x[group]]:>7.3f} {last_sigma_y_by_q[best_q_y[group]]:>7.3f}")

    standing = ProcessVariances(forward=best_q_x["standing"], sideways=best_q_y["standing"])
    slow = ProcessVariances(forward=best_q_x["slow"], sideways=best_q_y["slow"])
    fast = ProcessVariances(forward=best_q_x["fast"], sideways=best_q_y["fast"])
    print_comparison(args.split, samples, standing, slow, fast)
    print_comparison(args.check_split, read_samples(args.check_split), standing, slow, fast)


if __name__ == "__main__":
    main()
