"""Error against horizon: mean distance between predicted and true position at each output step, per group of samples.

Groups as in metrics.py: all, parked, moving, turning, labeled, ego.
The plot of these numbers is in visualization/error_horizon/plot_error_horizon.py.

Script: one table per split, with a row per group and predictor, the error at a few output steps.
Output: printed in the terminal only, no file. Reads samples/samples_<split>.npz and predictions/<predictor>_<split>.npz.
"""
import argparse
import os
from dataclasses import dataclass

import numpy as np

from data_model.predictions_io import load_predictions, predictions_path
from data_model.samples_io import read_samples
from evaluation.metrics import displacement_errors, sample_groups

DEFAULT_SPLITS = ["validation", "test"]
DEFAULT_PREDICTORS = ["kalman", "constant_velocity"]  # kalman_speed has the same mu as kalman
TABLE_STEP_SPACING = 5  # the table shows the first output step, every 5th and the last


@dataclass
class GroupErrors:
    """Mean error at each output step of each predictor, for one group of samples."""
    group: str  # all, parked, moving, turning, labeled or ego
    sample_count: int
    errors_by_predictor: dict[str, np.ndarray]  # predictor -> (output_steps,) metres. Empty if the group has no samples


@dataclass
class ErrorHorizon:
    """Mean error at each output step, for all groups of one split."""
    split: str
    seconds_ahead: np.ndarray  # (output_steps,) seconds after t
    groups: list[GroupErrors]


def mean_error_per_step(predicted_mu: np.ndarray, actual_future: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean distance between predicted and true x, y at each output step, over the samples in mask.

    predicted_mu, actual_future: (N, output steps, 2), x, y. mask: (N,) True for the samples to use.
    Returns (output steps,), in metres.
    """
    return displacement_errors(predicted_mu[mask], actual_future[mask]).mean(axis=0)


def error_horizon(split: str, predictors: list[str]) -> ErrorHorizon:
    """Mean error at each output step of each predictor, for each group of one split.

    A predictor without a predictions file is skipped.
    """
    samples = read_samples(split)
    future_xy = samples.future[:, :, :2]
    sample_count = future_xy.shape[0]
    output_steps = future_xy.shape[1]

    mu_by_predictor = {}
    for predictor in predictors:
        filepath = predictions_path(predictor, split)
        if not os.path.exists(filepath):
            print(f"no file {os.path.basename(filepath)}, skipped")
            continue
        mu_by_predictor[predictor] = load_predictions(predictor, split, sample_count, output_steps).mu

    seconds_ahead = np.arange(1, output_steps + 1) * samples.seconds_per_step
    masks = sample_groups(samples)
    groups = []
    for group in masks:
        mask = masks[group]
        group_count = int(mask.sum())
        errors_by_predictor = {}
        if group_count > 0:
            for predictor in mu_by_predictor:
                errors_by_predictor[predictor] = mean_error_per_step(mu_by_predictor[predictor], future_xy, mask)
        groups.append(GroupErrors(group=group, sample_count=group_count, errors_by_predictor=errors_by_predictor))
    return ErrorHorizon(split=split, seconds_ahead=seconds_ahead, groups=groups)


def table_steps(output_steps: int) -> list[int]:
    """Output steps for the table, counted from 1: the first, every TABLE_STEP_SPACING-th and the last."""
    steps = [1]
    for step in range(TABLE_STEP_SPACING, output_steps + 1, TABLE_STEP_SPACING):
        if step not in steps:
            steps.append(step)
    if output_steps not in steps:
        steps.append(output_steps)
    return steps


def print_error_horizon_table(horizon: ErrorHorizon):
    """Error in metres at the table_steps() of each predictor, for each group."""
    steps = table_steps(len(horizon.seconds_ahead))
    print(f"\n{horizon.split}: mean error in m, columns are seconds after t (output steps {steps})")
    header = f"{'group':<8} {'samples':>7}  {'predictor':<18}"
    for step in steps:
        seconds_text = f"{horizon.seconds_ahead[step - 1]:.2f} s"
        header += f" {seconds_text:>7}"
    print(header)
    for group_errors in horizon.groups:
        if group_errors.sample_count == 0:
            print(f"{group_errors.group:<8} {0:>7}")
            continue
        for predictor in group_errors.errors_by_predictor:
            errors = group_errors.errors_by_predictor[predictor]
            line = f"{group_errors.group:<8} {group_errors.sample_count:>7}  {predictor:<18}"
            for step in steps:
                line += f" {errors[step - 1]:>7.2f}"
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS,
                        help=f"splits to score (default: {' '.join(DEFAULT_SPLITS)})")
    parser.add_argument("--predictors", nargs="+", default=DEFAULT_PREDICTORS,
                        help=f"predictors to score (default: {' '.join(DEFAULT_PREDICTORS)})")
    args = parser.parse_args()

    for split in args.splits:
        print_error_horizon_table(error_horizon(split, args.predictors))


if __name__ == "__main__":
    main()
