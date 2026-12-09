"""Threshold-based resting tremor detector"""

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d


SAMPLE_RATE = 50
ACCELERATION_COLUMNS = (1, 2, 3)


def _as_samples_by_columns(file_data):
    """Return a numeric array with samples in rows and axes in columns."""
    file_data = np.asarray(file_data, dtype=float)
    if file_data.ndim != 2:
        raise ValueError("file_data must be a two-dimensional array")
    if file_data.shape[0] < file_data.shape[1] and file_data.shape[0] <= 20:
        return file_data.T
    if file_data.shape[1] > max(ACCELERATION_COLUMNS):
        return file_data
    if file_data.shape[0] > max(ACCELERATION_COLUMNS):
        return file_data.T
    raise ValueError("file_data does not contain x, y, and z acceleration columns")


def _bandpass_filter(data, low_hz, high_hz, sample_rate, filter_order):
    """Apply a zero-phase Butterworth bandpass filter."""
    nyquist = sample_rate / 2.0
    if low_hz <= 0 or high_hz >= nyquist or low_hz >= high_hz:
        raise ValueError("Filter cutoffs must satisfy 0 < low_hz < high_hz < Nyquist")
    sos = signal.butter(
        filter_order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    return signal.sosfiltfilt(sos, data)


def _rms_envelope(data, window_samples):
    """Compute a moving RMS envelope using a centered window."""
    squared_mean = uniform_filter1d(data ** 2, size=window_samples, mode="nearest")
    return np.sqrt(np.maximum(squared_mean, 0.0))


def detect_tremor(
    file_data,
    tremor_threshold,
    movement_threshold,
    sample_rate=SAMPLE_RATE,
    sensitivity=9.8,
    movement_band=(0.3, 3.0),
    tremor_band=(3.0, 8.0),
    filter_order=4,
    rms_window_seconds=1.0,
    amplitude_percentile=75,
):
    """Detect movement and tremor in one recording cell using RMS thresholds.

    The x, y, and z columns (1, 2, and 3) are converted from m/s² to g by
    dividing by ``sensitivity``. Their vector magnitude is bandpass filtered,
    then converted to a positive moving RMS envelope. Thresholds are applied
    directly to these RMS envelopes; no positive/negative threshold pair is
    needed.

    Constancy is the percentage of algorithmically resting samples at which
    tremor is detected. Amplitude is the selected percentile of tremor RMS
    values during detected tremor and rest.
    """
    if sensitivity <= 0:
        raise ValueError("sensitivity must be greater than zero")
    if sample_rate <= 0 or rms_window_seconds <= 0:
        raise ValueError("sample_rate and rms_window_seconds must be positive")
    if filter_order < 1:
        raise ValueError("filter_order must be at least 1")
    if not 0 <= amplitude_percentile <= 100:
        raise ValueError("amplitude_percentile must be between 0 and 100")
    if tremor_threshold < 0 or movement_threshold < 0:
        raise ValueError("RMS thresholds must be non-negative")

    file_data = _as_samples_by_columns(file_data)
    acceleration = file_data[:, ACCELERATION_COLUMNS] / sensitivity
    vector_magnitude = np.sqrt(np.sum(acceleration ** 2, axis=1)) #Compute vector magnitude of acceleration

    # Bandpass filter the vector magnitude to isolate movement and tremor frequency bands
    movement_signal = _bandpass_filter( vector_magnitude, movement_band[0], movement_band[1], sample_rate, filter_order  )
    tremor_signal = _bandpass_filter( vector_magnitude, tremor_band[0], tremor_band[1], sample_rate, filter_order  )

    # RMS envelope computation
    rms_window_samples = max(1, int(round(rms_window_seconds * sample_rate)))
    movement_rms = _rms_envelope(movement_signal, rms_window_samples)
    tremor_rms = _rms_envelope(tremor_signal, rms_window_samples)

    #Threshold-based detection
    movement_detected = movement_rms >= movement_threshold
    tremor_detected = tremor_rms >= tremor_threshold
    resting = ~movement_detected
    tremor_at_rest = tremor_detected & resting

    # Compute constancy and amplitude metrics
    resting_samples = np.count_nonzero(resting)
    constancy_percent = (
        100.0 * np.count_nonzero(tremor_at_rest) / resting_samples
        if resting_samples
        else np.nan)
    
    amplitude = (
        float(np.percentile(tremor_rms[tremor_at_rest], amplitude_percentile))
        if np.any(tremor_at_rest)
        else np.nan  )

    return {
        "vector_magnitude": vector_magnitude,
        "movement_signal": movement_signal,
        "tremor_signal": tremor_signal,
        "movement_rms": movement_rms,
        "tremor_rms": tremor_rms,
        "movement_detected": movement_detected,
        "tremor_detected": tremor_detected,
        "tremor_at_rest": tremor_at_rest,
        "resting": resting,
        "constancy_percent": float(constancy_percent),
        "amplitude_percentile": amplitude,
        "amplitude_percentile_level": float(amplitude_percentile),
        "amplitude_unit": "g RMS",
        "rms_window_samples": rms_window_samples,
    }
