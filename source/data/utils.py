import logging
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def visualise_data(data_arr_labeled: np.ndarray, output_path: Path):
    """Scatter plot of the labeled data, saved to output_path (nothing is displayed)."""
    data_red = np.array([item[0: 2] for item in data_arr_labeled if item[2] == 1])
    data_green = np.array([item[0: 2] for item in data_arr_labeled if item[2] == 0])

    # Figure is used directly instead of pyplot: no GUI backend is involved and
    # no global figure state is left behind
    fig = Figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(data_red[:, 0], data_red[:, 1], c='darkred', s=1.2, label='class 1')
    ax.scatter(data_green[:, 0], data_green[:, 1], c='green', s=1.2, label='class 0')

    fig.legend(loc='center right', bbox_to_anchor=(0.95, 0.2))
    fig.tight_layout(rect=[0, 0, 0.75, 1])

    fig.savefig(output_path)
    logging.info('saved figure to %s', output_path)
