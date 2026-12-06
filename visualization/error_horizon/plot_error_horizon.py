"""Error against horizon: mean error of each predictor at each output step, one panel per group of samples.

The numbers come from evaluation/error_horizon.py. Each predictor has the same color as in the error chart of the site.

Script: one PNG per split.
Output: plots/error_horizon_<split>.png
Reads samples/samples_<split>.npz and predictions/<predictor>_<split>.npz.
"""
import argparse
import math
import os

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from evaluation.error_horizon import DEFAULT_PREDICTORS, DEFAULT_SPLITS, ErrorHorizon, GroupErrors, error_horizon
from visualization.world_bev.plot_world_bev import (AXIS_COLOR, CHART_COLORS, GRID_COLOR, MUTED_COLOR, PLOTS_DIR,
                                                    SURFACE_COLOR, TEXT_COLOR)
from visualization.world_bev.world_bev_site import PREDICTOR_NAMES

PREDICTOR_COLORS = {  # as in the error chart of the site; constant_position is not on the site
    "kalman": CHART_COLORS[0],
    "kalman_speed": CHART_COLORS[1],
    "constant_velocity": CHART_COLORS[2],
    "constant_position": CHART_COLORS[3],
}
LINE_WIDTH = 1.5

PANEL_COLUMNS = 3
FIGURE_WIDTH = 10.0  # inches
PANEL_ROW_HEIGHT = 3.0  # inches
PNG_DPI = 100


def draw_error_horizon(axes: Axes, seconds_ahead: np.ndarray, group_errors: GroupErrors):
    """One line per predictor: mean error in metres against seconds after t. Title: the group and its sample count."""
    for predictor in group_errors.errors_by_predictor:
        axes.plot(seconds_ahead, group_errors.errors_by_predictor[predictor], color=PREDICTOR_COLORS[predictor],
                  linewidth=LINE_WIDTH, label=PREDICTOR_NAMES[predictor])
    axes.set_title(f"{group_errors.group}, {group_errors.sample_count} samples", fontsize=9, color=TEXT_COLOR)
    axes.set_xlim(0, seconds_ahead[-1])
    axes.set_ylim(bottom=0)
    axes.set_facecolor(SURFACE_COLOR)
    axes.tick_params(labelsize=7, colors=MUTED_COLOR)
    axes.grid(color=GRID_COLOR, linewidth=0.5)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_color(AXIS_COLOR)
        spine.set_linewidth(0.5)


def write_error_horizon_png(png_path: str, horizon: ErrorHorizon):
    """All groups of one split, PANEL_COLUMNS panels per row. The legend is in the first panel."""
    row_count = math.ceil(len(horizon.groups) / PANEL_COLUMNS)
    figure = Figure(figsize=(FIGURE_WIDTH, row_count * PANEL_ROW_HEIGHT), layout="constrained",
                    facecolor=SURFACE_COLOR)
    figure.suptitle(f"{horizon.split}: mean error at each step after t", fontsize=10, color=TEXT_COLOR)
    axes_grid = figure.subplots(row_count, PANEL_COLUMNS, squeeze=False)
    for index in range(row_count * PANEL_COLUMNS):
        row = index // PANEL_COLUMNS
        column = index % PANEL_COLUMNS
        axes = axes_grid[row][column]
        if index >= len(horizon.groups):
            axes.set_visible(False)
            continue
        draw_error_horizon(axes, horizon.seconds_ahead, horizon.groups[index])
        if row == row_count - 1:
            axes.set_xlabel("seconds after t", fontsize=8, color=TEXT_COLOR)
        if column == 0:
            axes.set_ylabel("m", fontsize=8, color=TEXT_COLOR)
    axes_grid[0][0].legend(loc="upper left", fontsize=7, frameon=False, labelcolor=TEXT_COLOR)
    figure.savefig(png_path, dpi=PNG_DPI)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS,
                        help=f"splits to plot, one PNG each (default: {' '.join(DEFAULT_SPLITS)})")
    parser.add_argument("--predictors", nargs="+", default=DEFAULT_PREDICTORS,
                        help=f"predictors to plot (default: {' '.join(DEFAULT_PREDICTORS)})")
    args = parser.parse_args()
    for predictor in args.predictors:
        if predictor not in PREDICTOR_COLORS:
            raise ValueError(f"no color for predictor {predictor} in PREDICTOR_COLORS")
        if predictor not in PREDICTOR_NAMES:
            raise ValueError(f"no name for predictor {predictor} in PREDICTOR_NAMES of world_bev_site.py")

    os.makedirs(PLOTS_DIR, exist_ok=True)
    for split in args.splits:
        horizon = error_horizon(split, args.predictors)
        png_path = os.path.join(PLOTS_DIR, f"error_horizon_{split}.png")
        write_error_horizon_png(png_path, horizon)
        print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
