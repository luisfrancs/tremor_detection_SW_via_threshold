# Threshold-Based Resting Tremor Detection

A Python project for detecting resting tremor from smartwatch accelerometer. Detection uses triaxial vector magnitude, Butterworth band-pass filters, moving RMS envelopes, and user-defined thresholds. MONIPAR dataset is used to evalute the algorithm.

## Repository files

- `tremor_detection.py`: Single-recording movement and tremor detection algorithm.
- `monipar_data.py`: MONIPAR dataset download, MATLAB loading, cell and label reading helpers, and ground-truth comparison plots.
- `evaluate_threshold_detector.ipynb`: Per-cell comparison of detector outputs with tremor and exercise ground truth.
- `requirements.txt`: Python dependencies.

## Dataset and loading

The reference workflow uses the MONIPAR supervised and remote files hosted on [Zenodo record 8104853](https://zenodo.org/records/8104853).

Run the downloader to save the four `.mat` files under `data/`. Dataset files are excluded from Git.

```python
from monipar_data import (
    download_monipar_dataset,
    load_monipar_cells,
    get_monipar_cell
)

download_monipar_dataset("data")

data_cells, tremor_label_cells = load_monipar_cells(
    "data",
    dataset="supervised"
)

one_recording = get_monipar_cell(
    data_cells,
    subject_index=0,
    week_index=0
)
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

Threshold values above are examples only.

### Signal processing

The detector reads acceleration from columns 1, 2, and 3, sampled at 50 Hz, and divides by 9.8 as in the source notebook.

The processing pipeline consists of:

1. **Vector magnitude:** Computes the Euclidean magnitude of the three acceleration axes.
2. **Movement filtering:** Applies a Butterworth band-pass filter (default: 0.3–3 Hz).
3. **Tremor filtering:** Applies a Butterworth band-pass filter (default: 3–8 Hz).
4. **RMS calculation:** Computes a moving RMS envelope for each filtered signal.
5. **Threshold-based detection:** Compares each RMS envelope directly with its corresponding non-negative threshold.

Thresholds therefore use g RMS units. The RMS window defaults to one second and can be changed through `rms_window_seconds`.

### Output metrics

The returned `movement_detected` and `tremor_detected` arrays are sample-level Boolean masks.

The per-recording metrics are:

- **Constancy (%):** Percentage of algorithmically resting samples that are also detected as tremor:

  `100 × (tremor-detected resting samples / all algorithmically resting samples)`

- **Amplitude:** The selected percentile (default: 75th) of tremor RMS values at samples detected as both tremor and rest, expressed in g RMS. It is `NaN` if no tremor-at-rest samples are detected.

These are algorithm-specific measurements. In particular, the amplitude output is expressed as acceleration RMS rather than the acceleration level in dB described in the complementary paper below.

The default filter edges and example thresholds are starting points, not validated clinical settings. Filtering uses zero-phase `sosfiltfilt`, so recordings must be sufficiently long for the selected filters.

## Complementary reading: Tremor amplitude and constancy assessment

For additional methodological background on the computation of resting tremor amplitude and constancy using smartwatch accelerometers, see:

**Sigcha, L. et al. (2021).** Automatic Resting Tremor Assessment in Parkinson’s Disease Using Smartwatches and Multitask Convolutional Neural Networks. *Sensors*, 21(1), 291.

[https://doi.org/10.3390/s21010291](https://doi.org/10.3390/s21010291)

The paper describes methods to derive objective tremor assessment indicators from smartwatch accelerometer signals, using resting-context detection and tremor detection.

### 1. Tremor amplitude

The proposed approach calculates the RMS acceleration of the tremor-band signal for each analysis window (3.5–7.5 Hz).

The RMS acceleration is then converted into an acceleration level:

\[
L_a = 20\log_{10}\left(\frac{a}{a_0}\right)
\]

where:

- \(a\): RMS acceleration in m/s².
- \(a_0\): Reference acceleration of 1 µm/s² (10⁻⁶ m/s²).
- \(L_a\): Acceleration level in dB.

The amplitude indicator is obtained by calculating the 75th percentile of the acceleration levels across windows classified as both resting and tremor-positive.

This percentile was selected because it showed better agreement with the clinical assessment using UPDRS item 3.17.

**Implementation note:** The current threshold-based detector returns the 75th percentile of tremor RMS directly in g, rather than converting it to an acceleration level in dB. The two measurements represent related amplitude indicators but have different units and should not be interpreted interchangeably.

### 2. Tremor constancy

Tremor constancy quantifies the proportion of time during which resting tremor is present.

The paper derives this indicator by combining resting-context detection and tremor detection. The percentage of tremor occurrence is reported instead of relying exclusively on the discrete UPDRS item 3.18 scale (0–4).

In the current implementation, constancy is calculated as the proportion of algorithmically resting samples that are also classified as tremor-positive.

This provides a sample-level estimate of tremor occurrence during detected resting periods. It should be distinguished from an examination-wide percentage, where the denominator is the complete examination duration.

### 3. Relationship with clinical assessment

The paper evaluates the proposed amplitude and constancy indicators against clinical assessments performed according to:

- **UPDRS 3.17:** Resting tremor amplitude.
- **UPDRS 3.18:** Constancy of resting tremor.

The results demonstrate a strong association between the automated indicators and clinical assessments, supporting their potential use in objective smartwatch-based tremor monitoring.

The paper provides complementary methodological background; its reported clinical validation should not be interpreted as validation of the threshold-based implementation in this repository.

## MONIPAR ground-truth labels

`monipar_data.get_exercise_labels` reads exercise labels from Column 5 of each raw data cell (Python index 4).

- Label `1`: Rest.
- All other finite labels (`0`, `2`, `3`, `4`, `5`, `6`, `7`, and `8`): Movement.

Tremor labels are read from the separate tremor-label cell; label `2` indicates tremor.

The evaluation notebook computes tremor constancy and amplitude during exercise-label rest and evaluates movement detection using accuracy, sensitivity, and specificity.

## Install and run

Python 3.9 or newer is recommended.

```bash
python -m venv .venv

# Activate the environment
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
python -m pip install -r requirements.txt

# Launch the evaluation notebook
jupyter notebook evaluate_threshold_detector.ipynb
```

The notebook downloads dataset files when they are missing, then processes each available subject/week cell.

It compares measurements descriptively and does not tune thresholds or establish clinical validity.

## Plot ground truth and detections

`plot_class_detection_bar` in `monipar_data.py` draws compact ground-truth and prediction rows for a selected sample range. Consecutive samples of the same class are grouped into bars.

For example, after computing the one-cell outputs in the evaluation notebook:

```python
from monipar_data import plot_class_detection_bar

plot_class_detection_bar(
    one_movement_gt[:common_length],
    one_result["movement_detected"][:common_length],
    class_names={False: "Rest", True: "Movement"},
    title="Movement: ground truth vs detection",
)
```
