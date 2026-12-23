"""Dataset loading and deterministic synthetic examples for the demo."""

from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
from numpy.typing import NDArray

from src.config import AUDIO_EXTENSIONS, CLASS_NAMES, CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE
from src.features import extract_features, pad_or_trim

logger = logging.getLogger(__name__)
FloatArray = NDArray[np.float32]


def load_audio_file(path: Path, *, pad: bool = True) -> FloatArray:
    """Load audio with librosa, convert to mono, and optionally pad/trim to 3 seconds."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    signal = np.asarray(audio, dtype=np.float32)
    return pad_or_trim(signal) if pad else signal


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[FloatArray, NDArray[np.str_]]:
    """Load class folders into a feature matrix and string label array."""
    features, labels, _ = load_dataset_with_audio(data_dir)
    return features, labels


def load_dataset_with_audio(
    data_dir: Path = DATA_DIR,
) -> tuple[FloatArray, NDArray[np.str_], list[FloatArray]]:
    """Load features, labels, and aligned clips for training-only augmentation."""
    feature_rows: list[FloatArray] = []
    labels: list[str] = []
    audio_clips: list[FloatArray] = []
    root = Path(data_dir)
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        if not class_dir.is_dir():
            logger.warning("Missing class folder: %s", class_dir)
            continue
        files = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        )
        for path in files:
            try:
                audio = load_audio_file(path)
                feature_rows.append(extract_features(audio, SAMPLE_RATE))
                labels.append(class_name)
                audio_clips.append(audio)
            except (OSError, ValueError, RuntimeError) as error:
                logger.warning("Skipping unreadable audio file %s: %s", path, error)

    if not feature_rows:
        raise ValueError(
            f"No readable audio clips found under {root}. Add audio to "
            "data/{gunshot,explosion,vehicle,ambient}/ or train with --demo."
        )
    return (
        np.vstack(feature_rows).astype(np.float32),
        np.asarray(labels, dtype=str),
        audio_clips,
    )


def make_demo_dataset(
    clips_per_class: int = 20,
    seed: int = 42,
) -> tuple[FloatArray, NDArray[np.str_]]:
    """Generate reproducible synthetic clips to exercise the complete ML pipeline."""
    if clips_per_class < 1:
        raise ValueError("clips_per_class must be at least one.")
    rng = np.random.default_rng(seed)
    features: list[FloatArray] = []
    labels: list[str] = []
    for class_name in CLASS_NAMES:
        for _ in range(clips_per_class):
            audio = _synthetic_clip(class_name, rng)
            features.append(extract_features(audio, SAMPLE_RATE))
            labels.append(class_name)
    return np.vstack(features).astype(np.float32), np.asarray(labels, dtype=str)


def _synthetic_clip(class_name: str, rng: np.random.Generator) -> FloatArray:
    """Create a short illustrative sound; it is not a substitute for real training data."""
    time = np.arange(CLIP_SAMPLES, dtype=np.float32) / SAMPLE_RATE
    signal = rng.normal(0.0, 0.006, CLIP_SAMPLES).astype(np.float32)
    onset = int(rng.uniform(0.25, 1.3) * SAMPLE_RATE)

    if class_name == "gunshot":
        duration = min(int(rng.uniform(0.02, 0.08) * SAMPLE_RATE), CLIP_SAMPLES - onset)
        burst = rng.normal(0.0, 1.0, duration).astype(np.float32)
        envelope = np.exp(-np.arange(duration, dtype=np.float32) / (SAMPLE_RATE * 0.012))
        signal[onset : onset + duration] += 0.9 * burst * envelope
        tail_duration = min(int(0.18 * SAMPLE_RATE), CLIP_SAMPLES - onset - duration)
        if tail_duration > 0:
            tail = rng.normal(0.0, 0.15, tail_duration).astype(np.float32)
            signal[onset + duration : onset + duration + tail_duration] += (
                tail * np.exp(-np.arange(tail_duration) / (SAMPLE_RATE * 0.05))
            )
    elif class_name == "explosion":
        duration = min(int(rng.uniform(0.35, 0.9) * SAMPLE_RATE), CLIP_SAMPLES - onset)
        noise = rng.normal(0.0, 1.0, duration).astype(np.float32)
        lowpassed = np.empty_like(noise)
        lowpassed[0] = noise[0]
        for index in range(1, duration):
            lowpassed[index] = 0.92 * lowpassed[index - 1] + 0.08 * noise[index]
        envelope = np.exp(-np.arange(duration, dtype=np.float32) / (SAMPLE_RATE * 0.22))
        signal[onset : onset + duration] += 1.2 * lowpassed * envelope
    elif class_name == "vehicle":
        # A simple engine-like hum with changing revs and a short horn tone.
        duration = min(int(rng.uniform(1.0, 2.2) * SAMPLE_RATE), CLIP_SAMPLES - onset)
        local_time = np.arange(duration, dtype=np.float32) / SAMPLE_RATE
        rev_rate = float(rng.uniform(1.0, 3.0))
        phase = 2 * np.pi * (
            85.0 * local_time
            + (18.0 / (2 * np.pi * rev_rate)) * np.sin(2 * np.pi * rev_rate * local_time)
        )
        engine = sum(
            (1.0 / harmonic) * np.sin(harmonic * phase)
            for harmonic in (1, 2, 3, 4)
        )
        signal[onset : onset + duration] += (0.18 * engine).astype(np.float32)
        horn_onset = min(onset + duration // 2, CLIP_SAMPLES - 1)
        horn_duration = min(SAMPLE_RATE // 3, CLIP_SAMPLES - horn_onset)
        horn_time = np.arange(horn_duration, dtype=np.float32) / SAMPLE_RATE
        signal[horn_onset : horn_onset + horn_duration] += (
            0.12 * np.sin(2 * np.pi * 440.0 * horn_time)
        ).astype(np.float32)
    elif class_name == "ambient":
        hard_negative = int(rng.integers(0, 4))
        if hard_negative == 0:  # Fireworks: several short, bright crackles.
            for burst_onset in (onset, min(onset + SAMPLE_RATE // 5, CLIP_SAMPLES - 1)):
                duration = min(SAMPLE_RATE // 25, CLIP_SAMPLES - burst_onset)
                signal[burst_onset : burst_onset + duration] += rng.normal(
                    0.0, 0.35, duration
                ).astype(np.float32)
        elif hard_negative == 1:  # Car backfire: one brief, slightly lower burst.
            duration = min(SAMPLE_RATE // 12, CLIP_SAMPLES - onset)
            signal[onset : onset + duration] += rng.normal(
                0.0, 0.5, duration
            ).astype(np.float32)
        elif hard_negative == 2:  # Door slam: a short low-frequency thump.
            duration = min(SAMPLE_RATE // 6, CLIP_SAMPLES - onset)
            envelope = np.exp(-np.arange(duration) / (SAMPLE_RATE * 0.035))
            signal[onset : onset + duration] += (
                0.45 * np.sin(2 * np.pi * 85 * time[:duration]) * envelope
            )
        else:  # Thunder: a soft, rolling low-frequency swell.
            duration = min(int(0.8 * SAMPLE_RATE), CLIP_SAMPLES - onset)
            envelope = np.sin(np.linspace(0, np.pi, duration, dtype=np.float32)) ** 2
            signal[onset : onset + duration] += (
                0.18 * rng.normal(0.0, 1.0, duration).astype(np.float32) * envelope
            )
        signal += (0.008 * np.sin(2 * np.pi * rng.uniform(90, 500) * time)).astype(
            np.float32
        )
    else:
        raise ValueError(f"Unsupported demo class: {class_name}")
    return signal
