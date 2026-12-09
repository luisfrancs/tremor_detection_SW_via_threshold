# Threshold Based Resting Tremor Detection

A small Python project for detecting resting tremor from one MONIPAR smartwatch accelerometer recording cell at a time. Detection uses triaxial vector magnitude, Butterworth bandpass filters, positive moving RMS envelopes, and user-supplied thresholds. It does not use artificial intelligence or machine learning.

## Repository files

- `tremor_detection.py`: the single-cell movement and tremor detection algorithm.
- `monipar_data.py`: MONIPAR download, MATLAB loading, cell and label reading helpers, and ground-truth comparison plots.
- `evaluate_threshold_detector.ipynb`: per-cell comparison of detector metrics with tremor and exercise ground truth.
- `requirements.txt`: Python dependencies.

## Dataset and loading

The reference workflow uses the MONIPAR supervised and remote files hosted on [Zenodo record 8104853](https://zenodo.org/records/8104853). Run the downloader to save the four `.mat` files under `data/`; dataset files are excluded from Git.

```python
from monipar_data import download_monipar_dataset, load_monipar_cells, get_monipar_cell

download_monipar_dataset("data")
data_cells, tremor_label_cells = load_monipar_cells("data", dataset="supervised")
one_recording = get_monipar_cell(data_cells, subject_index=0, week_index=0)
```

Supported dataset names are `"supervised"` and `"remote"`. Cells are nested by subject and week, using zero-based Python indices.

## Detector

```python
from tremor_detection import detect_tremor

result = detect_tremor(
    one_recording,
    tremor_threshold=0.01,
    movement_threshold=0.02,
    rms_window_seconds=1.0,
)
print(result["constancy_percent"])
print(result["amplitude_percentile"])
```

Threshold values above are examples only. The detector reads acceleration from columns 1, 2, and 3, sampled at 50 Hz, and divides by 9.8 as in the source notebook. It computes the Euclidean vector magnitude, filters it into the movement band (default 0.3–3 Hz) and tremor band (default 3–8 Hz), and computes a positive moving RMS envelope for each filtered band. Each RMS envelope is compared directly with its non-negative threshold. Thresholds therefore use g RMS units. The RMS window defaults to one second and can be changed with `rms_window_seconds`.

The returned `movement_detected` and `tremor_detected` arrays are sample masks. Per-cell metrics are:

- **Constancy (%)**: detected tremor-at-rest samples divided by all algorithmically resting samples.
- **Amplitude**: the selected percentile (default 75th) of tremor RMS at samples detected as both tremor and rest, in g RMS. It is `NaN` if no tremor-at-rest samples are detected.

The default filter edges and example thresholds are starting points, not validated clinical settings. Filtering uses zero-phase `sosfiltfilt`, so recordings must be long enough for the selected filters.

## MONIPAR ground-truth labels

`monipar_data.get_exercise_labels` reads exercise labels from Column 5 of each raw data cell (Python index 4). Label `1` is rest. All other finite labels (`0`, `2`, `3`, `4`, `5`, `6`, `7`, and `8`) are treated as movement. Tremor labels are read from the separate tremor-label cell; label `2` is tremor. The evaluation notebook computes tremor constancy and amplitude during exercise-label rest and evaluates movement detection with accuracy, sensitivity, and specificity.

## Install and run

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
jupyter notebook evaluate_threshold_detector.ipynb
```

The notebook downloads dataset files when they are missing, then processes each available subject/week cell. It compares measurements descriptively and does not tune thresholds or establish clinical validity.


## Plot ground truth and detections

`plot_class_detection_bar` in `monipar_data.py` draws compact ground-truth and prediction rows for a selected sample range. Consecutive samples of the same class are grouped into bars. For example, after computing the one-cell outputs in the evaluation notebook:

```python
from monipar_data import plot_class_detection_bar

plot_end = min(2500, common_length)  # plot at most 50 seconds at 50 Hz
plot_class_detection_bar(
    one_movement_gt[:common_length],
    one_result["movement_detected"][:common_length],
    end=plot_end,
    class_names={False: "Rest", True: "Movement"},
    title="Movement: ground truth vs detection",
)
```
