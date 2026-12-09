"""Download and read MONIPAR recordings and their label cells."""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.io import loadmat


EXERCISE_LABEL_COLUMN = 4  # Column 5 in the MATLAB dataset; Python index is 4.
TREMOR_LABEL_COLUMN = 0
DATASET_FILES = {
    "supervised": {
        "data_file": "MONIPAR_PD_SUPERVISED.mat",
        "label_file": "MONIPAR_PD_SUPERVISED_TREMOR_LABEL.mat",
        "data_key": "SUPERVISED_RAWDATA",
        "label_key": "SUPERVISED_TREMOR_LABEL",
    },
    "remote": {
        "data_file": "MONIPAR_PD_REMOTE.mat",
        "label_file": "MONIPAR_PD_REMOTE_TREMOR_LABEL.mat",
        "data_key": "REMOTE_RAWDATA",
        "label_key": "REMOTE_TREMOR_LABEL",
    },
}
ZENODO_BASE_URL = "https://zenodo.org/records/8104853/files"


def download_monipar_dataset(data_directory="data"):
    """Download the supervised and remote MONIPAR MATLAB files."""
    data_directory = Path(data_directory)
    data_directory.mkdir(parents=True, exist_ok=True)

    file_names = [
        "MONIPAR_PD_SUPERVISED.mat",
        "MONIPAR_PD_SUPERVISED_TREMOR_LABEL.mat",
        "MONIPAR_PD_REMOTE.mat",
        "MONIPAR_PD_REMOTE_TREMOR_LABEL.mat",
    ]
    for file_name in file_names:
        output_path = data_directory / file_name
        if not output_path.exists():
            file_url = f"{ZENODO_BASE_URL}/{file_name}?download=1"
            print(f"Downloading {file_name}...")
            urlretrieve(file_url, output_path)
        else:
            print(f"Using existing {file_name}")

    return data_directory


def load_monipar_cells(data_directory="data", dataset="supervised"):
    """Load nested subject/week recording and tremor-label cells."""
    if dataset not in DATASET_FILES:
        raise ValueError("dataset must be 'supervised' or 'remote'")

    data_directory = Path(data_directory)
    files = DATASET_FILES[dataset]
    data_mat = loadmat(data_directory / files["data_file"])
    label_mat = loadmat(data_directory / files["label_file"])
    return data_mat[files["data_key"]], label_mat[files["label_key"]]


def get_monipar_cell(cells, subject_index, week_index):
    """Return one numeric array from a MATLAB subject/week cell array."""
    cell_value = cells[subject_index, week_index]
    while isinstance(cell_value, np.ndarray) and cell_value.dtype == object:
        if cell_value.size != 1:
            break
        cell_value = cell_value.item()
    return np.asarray(cell_value, dtype=float)


def get_exercise_labels(file_data):
    """Read exercise labels from Column 5 of one raw MONIPAR data cell.

    Label 1 means resting. Every other finite label (0 and 2 through 8 in the
    dataset description) is treated as movement.
    """
    file_data = _as_samples_by_columns(file_data, EXERCISE_LABEL_COLUMN)
    exercise_labels = file_data[:, EXERCISE_LABEL_COLUMN]
    valid = np.isfinite(exercise_labels)
    movement = valid & (exercise_labels != 1)
    resting = valid & (exercise_labels == 1)
    return exercise_labels, movement, resting, valid


def get_tremor_labels(label_data):
    """Return the samplewise tremor labels from the label-file cell."""
    label_data = np.asarray(label_data, dtype=float)
    if label_data.ndim == 2:
        label_data = label_data[:, TREMOR_LABEL_COLUMN]
    return label_data.reshape(-1)


def _as_samples_by_columns(file_data, last_column):
    """Handle a transposed cell and ensure the requested column is present."""
    file_data = np.asarray(file_data, dtype=float)
    if file_data.ndim != 2:
        raise ValueError("file_data must be a two-dimensional array")
    if file_data.shape[0] < file_data.shape[1] and file_data.shape[0] <= 20:
        return file_data.T
    if file_data.shape[1] > last_column:
        return file_data
    if file_data.shape[0] > last_column:
        return file_data.T
    raise ValueError("file_data does not contain the requested MONIPAR column")


def plot_class_detection_bar(
    y_true,
    y_pred,
    start=0,
    end=None,
    class_names=None,
    figsize=(12, 3),
    title="Ground truth vs prediction",
    xlabel="Sample index",
    legend_title="Classes",
    cmap_name="tab10",
    show=True):
    
    """Plot ground truth and prediction as compact categorical time bars."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if start < 0:
        raise ValueError("start must be non-negative")

    end = len(y_true) if end is None else min(end, len(y_true))
    if end <= start:
        raise ValueError("Selected segment is empty")
    y_true, y_pred = y_true[start:end], y_pred[start:end]

    classes = list(dict.fromkeys(np.concatenate((y_true, y_pred)).tolist()))
    colors = plt.get_cmap(cmap_name, max(len(classes), 1))
    class_colors = {value: colors(i) for i, value in enumerate(classes)}
    class_names = class_names or {value: f"Class {value}" for value in classes}

    fig, ax = plt.subplots(figsize=figsize)
    for row, values in ((15, y_true), (3, y_pred)):
        for value in classes:
            mask = values == value
            edges = np.diff(np.r_[False, mask, False].astype(int))
            run_starts, run_ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            spans = [(start + left, right - left) for left, right in zip(run_starts, run_ends)]
            if spans:
                ax.broken_barh(spans, (row, 8), facecolors=class_colors[value])

    ax.set(
        xlim=(start, end),
        ylim=(0, 26),
        yticks=(19, 7),
        yticklabels=("Ground truth", "Prediction"),
        xlabel=xlabel,
        title=title,
    )
    handles = [
        Patch(color=class_colors[value], label=class_names.get(value, f"Class {value}"))
        for value in classes
    ]
    ax.legend(handles=handles, title=legend_title, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax
