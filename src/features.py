"""Audio normalization and fixed-length feature extraction using librosa."""

from __future__ import annotations

import librosa
import numpy as np
from numpy.typing import NDArray

from src.config import (
    CLIP_SAMPLES,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    N_MFCC,
    SAMPLE_RATE,
    SILENCE_RMS_THRESHOLD,
    TARGET_RMS,
)

FloatArray = NDArray[np.float32]


def is_near_silent(
    audio: NDArray[np.floating],
    threshold: float = SILENCE_RMS_THRESHOLD,
) -> bool:
    """Return whether raw audio is too quiet to classify reliably."""
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim == 2:
        signal = librosa.to_mono(signal.T)
    if signal.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono signal or two-channel array.")
    if signal.size == 0:
        raise ValueError("Audio is empty.")
    if not np.isfinite(signal).all():
        raise ValueError("Audio contains non-finite samples.")
    if threshold < 0:
        raise ValueError("Silence threshold cannot be negative.")
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    return rms < threshold


def normalize_audio(audio: NDArray[np.floating]) -> FloatArray:
    """Convert audio to finite mono float32 and normalize it to a target RMS."""
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim == 2:
        signal = librosa.to_mono(signal.T)
    if signal.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono signal or two-channel array.")
    if signal.size == 0:
        raise ValueError("Audio is empty.")
    if not np.isfinite(signal).all():
        raise ValueError("Audio contains non-finite samples.")

    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    if rms <= 1e-8:
        return np.zeros_like(signal, dtype=np.float32)
    normalized = signal * (TARGET_RMS / rms)
    peak = float(np.max(np.abs(normalized)))
    if peak > 1.0:
        normalized = normalized / peak
    return np.asarray(normalized, dtype=np.float32)


def pad_or_trim(audio: NDArray[np.floating], length: int = CLIP_SAMPLES) -> FloatArray:
    """Return a mono signal with exactly ``length`` samples."""
    if length <= 0:
        raise ValueError("Target length must be positive.")
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim == 2:
        signal = librosa.to_mono(signal.T)
    if signal.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono signal or two-channel array.")
    if signal.size >= length:
        return np.asarray(signal[:length], dtype=np.float32)
    return np.pad(signal, (0, length - signal.size)).astype(np.float32)


def feature_names() -> list[str]:
    """Return feature names in the same order as :func:`extract_features`."""
    names: list[str] = []
    for group, count in (
        ("mfcc_mean", N_MFCC),
        ("mfcc_std", N_MFCC),
        ("spectral_centroid_mean", 1),
        ("spectral_centroid_std", 1),
        ("spectral_rolloff_mean", 1),
        ("spectral_rolloff_std", 1),
        ("spectral_bandwidth_mean", 1),
        ("spectral_bandwidth_std", 1),
        ("spectral_flatness_mean", 1),
        ("spectral_flatness_std", 1),
        ("zero_crossing_rate_mean", 1),
        ("zero_crossing_rate_std", 1),
        ("rms_mean", 1),
        ("rms_std", 1),
        ("spectral_contrast_mean", 7),
        ("spectral_contrast_std", 7),
        ("mel_mean", N_MELS),
        ("mel_std", N_MELS),
    ):
        names.extend(f"{group}_{index}" for index in range(count))
    names.extend(
        (
            "peak_to_mean_rms_ratio",
            "decay_time_after_peak_seconds",
            "energy_share_below_200hz",
        )
    )
    return names


def extract_features(
    audio: NDArray[np.floating],
    sample_rate: int = SAMPLE_RATE,
) -> FloatArray:
    """Extract a normalized, fixed-length feature vector from one audio clip."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim == 2:
        signal = librosa.to_mono(signal.T)
    if signal.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono signal or two-channel array.")
    if sample_rate != SAMPLE_RATE:
        signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    signal = normalize_audio(pad_or_trim(signal))

    mfcc = librosa.feature.mfcc(
        y=signal, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    centroid = librosa.feature.spectral_centroid(
        y=signal, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=signal, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=signal, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    flatness = librosa.feature.spectral_flatness(
        y=signal, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    zero_crossing = librosa.feature.zero_crossing_rate(
        y=signal, frame_length=N_FFT, hop_length=HOP_LENGTH
    )
    rms = librosa.feature.rms(
        y=signal, frame_length=N_FFT, hop_length=HOP_LENGTH
    )
    contrast = librosa.feature.spectral_contrast(
        y=signal, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )

    rms_values = rms.ravel()
    peak_index = int(np.argmax(rms_values))
    peak_rms = float(rms_values[peak_index])
    mean_rms = float(np.mean(rms_values))
    decay_threshold = peak_rms * 0.1
    below_threshold = np.flatnonzero(rms_values[peak_index:] <= decay_threshold)
    if peak_rms <= 1e-8:
        decay_seconds = 0.0
    elif below_threshold.size:
        decay_seconds = float(below_threshold[0] * HOP_LENGTH / SAMPLE_RATE)
    else:
        decay_seconds = float((len(rms_values) - peak_index - 1) * HOP_LENGTH / SAMPLE_RATE)

    spectrum = np.abs(librosa.stft(signal, n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2
    frequencies = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)
    total_energy = float(np.sum(spectrum))
    low_frequency_energy = float(np.sum(spectrum[frequencies < 200.0]))
    low_frequency_share = low_frequency_energy / total_energy if total_energy > 1e-12 else 0.0

    parts: list[NDArray[np.floating]] = [
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
    ]
    for values in (centroid, rolloff, bandwidth, flatness, zero_crossing, rms):
        parts.extend((np.mean(values, axis=1), np.std(values, axis=1)))
    parts.extend((np.mean(contrast, axis=1), np.std(contrast, axis=1)))
    parts.extend((np.mean(mel, axis=1), np.std(mel, axis=1)))
    parts.append(
        np.asarray(
            [
                peak_rms / (mean_rms + 1e-8),
                decay_seconds,
                low_frequency_share,
            ],
            dtype=np.float32,
        )
    )
    vector = np.concatenate(parts).astype(np.float32)
    if vector.size != len(feature_names()):
        raise RuntimeError(f"Feature count mismatch: got {vector.size}.")
    if not np.isfinite(vector).all():
        raise ValueError("Feature extraction produced non-finite values.")
    return vector
