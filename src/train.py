"""Train and save the RandomForest sound classifier."""

from __future__ import annotations

import argparse
import logging
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    CLASS_NAMES,
    CLIP_SECONDS,
    DATA_DIR,
    DATA_TEST_DIR,
    DEFAULT_MODEL_PATH,
    SAMPLE_RATE,
)
from src.dataset import load_dataset
from src.features import feature_names

logger = logging.getLogger(__name__)
FloatArray = NDArray[np.float32]


def _backup_existing_model(destination: Path) -> Path | None:
    """Preserve an existing model under a unique name before replacing it."""
    if not destination.is_file():
        return None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = destination.with_name(
        f"{destination.stem}.backup-{timestamp}{destination.suffix}"
    )
    shutil.copy2(destination, backup_path)
    return backup_path


def train_model(
    features: FloatArray,
    labels: NDArray[np.str_],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, object]:
    """Fit on all prepared training clips and persist the classifier."""
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("Features must be a 2D matrix aligned with a 1D label array.")
    if not np.isfinite(features).all():
        raise ValueError("Training features must contain only finite values.")
    class_counts = {label: int(np.sum(labels == label)) for label in CLASS_NAMES}
    if set(labels.tolist()) != set(CLASS_NAMES):
        raise ValueError(
            f"Training data must contain exactly these classes: {CLASS_NAMES}. "
            f"Found: {sorted(set(labels.tolist()))}"
        )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(features, labels)
    bundle: dict[str, object] = {
        "model": model,
        "classes": list(model.classes_),
        "feature_names": feature_names(),
        "sample_rate": SAMPLE_RATE,
        "clip_seconds": CLIP_SECONDS,
        "training_clip_count": len(labels),
        "training_class_counts": class_counts,
    }
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup_path = _backup_existing_model(destination)
    if backup_path is not None:
        logger.warning("Existing model preserved at %s.", backup_path)
    joblib.dump(bundle, destination)
    logger.info("Saved model and holdout evaluation data to %s", destination)
    return bundle


def build_parser() -> argparse.ArgumentParser:
    """Build the training command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root containing the four class folders.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Output joblib model path.")
    return parser


def main() -> None:
    """Run the training CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        resolved_data_dir = args.data_dir.resolve()
        resolved_test_dir = DATA_TEST_DIR.resolve()
        if (
            resolved_data_dir == resolved_test_dir
            or resolved_test_dir in resolved_data_dir.parents
        ):
            raise ValueError(
                "The held-out data_test folder cannot be used for training. "
                "Use the prepared data folder instead."
            )
        features, labels = load_dataset(args.data_dir)
        logger.info("Loaded %d real audio clips from %s.", len(labels), args.data_dir)
        train_model(features, labels, args.model)
        logger.info("Training used all available clips; no test clips were used.")
        logger.info("Human confirmation is required for any gunshot or explosion detection.")
    except (OSError, ValueError, RuntimeError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
