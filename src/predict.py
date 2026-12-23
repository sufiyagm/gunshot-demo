"""Command-line prediction for an audio file or directory."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import librosa
import numpy as np
from numpy.typing import NDArray

from src.config import (
    AUDIO_EXTENSIONS,
    CLIP_SECONDS,
    DEFAULT_MODEL_PATH,
    SAMPLE_RATE,
)
from src.features import extract_features, is_near_silent, pad_or_trim

logger = logging.getLogger(__name__)


def predict_audio(
    audio: NDArray[np.floating],
    model_bundle: dict[str, object],
    sample_rate: int = SAMPLE_RATE,
) -> tuple[str, float, str]:
    """Average sliding-window probabilities and return label, confidence, and message."""
    model = model_bundle["model"]
    clip_samples = int(float(model_bundle.get("clip_seconds", CLIP_SECONDS)) * SAMPLE_RATE)
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim == 2:
        signal = librosa.to_mono(signal.T)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Prediction input must be non-empty mono audio.")
    if sample_rate != SAMPLE_RATE:
        signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

    classes = np.asarray(model_bundle["classes"], dtype=str)
    if is_near_silent(signal):
        quiet_label = "ambient" if "ambient" in classes else "background"
        message = "Near-silent audio was skipped before feature normalization."
        return quiet_label, 0.0, message

    stride = max(1, int(1.5 * SAMPLE_RATE))
    if signal.size <= clip_samples:
        starts = [0]
    else:
        starts = list(range(0, signal.size - clip_samples + 1, stride))
        last_start = signal.size - clip_samples
        if starts[-1] != last_start:
            starts.append(last_start)
    probabilities: list[NDArray[np.float64]] = []
    for start in starts:
        clip = pad_or_trim(signal[start : start + clip_samples], clip_samples)
        vector = extract_features(clip, SAMPLE_RATE).reshape(1, -1)
        probabilities.append(np.asarray(model.predict_proba(vector)[0], dtype=np.float64))
    mean_probabilities = np.mean(probabilities, axis=0)
    best_index = int(np.argmax(mean_probabilities))
    label = str(classes[best_index])
    confidence = float(mean_probabilities[best_index])
    message = format_prediction(label, confidence)
    return label, confidence, message


def format_prediction(label: str, confidence: float) -> str:
    """Create a cautious, plain-English prediction with a fixed confidence threshold."""
    if confidence < 0.5:
        return (
            f"I'm not sure; the strongest match is {label} "
            f"({confidence:.0%} confidence)."
        )
    reasons = {
        "gunshot": "it hits suddenly and fades almost instantly.",
        "explosion": "it has a broad burst with a longer, lower-frequency decay.",
        "vehicle": "it matches the learned engine, road, or horn sound patterns.",
        "ambient": "it matches learned ordinary sounds and non-target hard negatives.",
        "background": "it does not strongly match the learned target sound patterns.",
    }
    return (
        f"I think this is a {label} ({confidence:.0%} confident). "
        f"Why: {reasons.get(label, 'its audio features match this class.')}"
    )


def predict_file(path: Path, model_bundle: dict[str, object]) -> str:
    """Load and classify one audio file."""
    audio, sample_rate = librosa.load(path, sr=None, mono=True)
    _, _, message = predict_audio(audio, model_bundle, sample_rate)
    return message


def main() -> None:
    """Run the prediction CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="Audio file to classify.")
    source.add_argument("--folder", type=Path, help="Folder of audio files to classify recursively.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    try:
        bundle = joblib.load(args.model)
        if args.file is not None:
            if not args.file.is_file():
                raise FileNotFoundError(f"Audio file not found: {args.file}")
            logger.info("%s: %s", args.file.name, predict_file(args.file, bundle))
        else:
            if not args.folder.is_dir():
                raise FileNotFoundError(f"Audio folder not found: {args.folder}")
            files = sorted(
                path
                for path in args.folder.rglob("*")
                if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
            )
            if not files:
                raise ValueError(f"No supported audio files found in {args.folder}.")
            for path in files:
                try:
                    logger.info("%s: %s", path, predict_file(path, bundle))
                except (OSError, ValueError, RuntimeError) as error:
                    logger.warning("Skipping %s: %s", path, error)
        logger.warning("A human must confirm any gunshot or explosion detection.")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
