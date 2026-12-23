"""Evaluate a saved classifier and write a confusion matrix and importance plot."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import CLASS_NAMES, DATA_DIR, DATA_TEST_DIR, DEFAULT_MODEL_PATH, REPORT_DIR
from src.dataset import load_dataset

logger = logging.getLogger(__name__)


def evaluate(
    model_path: Path = DEFAULT_MODEL_PATH,
    output_dir: Path = REPORT_DIR,
    data_dir: Path = DATA_TEST_DIR,
) -> None:
    """Evaluate only on an external held-out dataset and save its reports."""
    evaluation_root = Path(data_dir).resolve()
    training_root = DATA_DIR.resolve()
    if evaluation_root == training_root or training_root in evaluation_root.parents:
        raise ValueError(
            "Evaluation data must be separate from the training data/ folder. "
            "Use the prepared data_test/ folder."
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    features, labels = load_dataset(Path(data_dir))
    missing_classes = set(CLASS_NAMES) - set(labels.tolist())
    if missing_classes:
        raise ValueError(
            "Held-out test data is missing these classes: "
            f"{', '.join(sorted(missing_classes))}. Prepare data_test/ with all four classes."
        )

    predictions = model.predict(features)
    logger.info("Test clips evaluated: %d", len(labels))
    logger.info("Accuracy: %.3f", accuracy_score(labels, predictions))
    logger.info(
        "Per-class precision, recall, and F1:\n%s",
        classification_report(labels, predictions, labels=CLASS_NAMES, zero_division=0),
    )
    matrix = confusion_matrix(labels, predictions, labels=CLASS_NAMES)
    output_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=axis, cmap="Blues", colorbar=False, values_format="d"
    )
    axis.set_title("Acoustic Threat and Sound Classifier")
    figure.tight_layout()
    matrix_path = output_dir / "confusion_matrix.png"
    figure.savefig(matrix_path, dpi=160)
    plt.close(figure)

    importances = np.asarray(model.feature_importances_)
    names = np.asarray(bundle["feature_names"], dtype=str)
    top_indices = np.argsort(importances)[-20:]
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.barh(names[top_indices], importances[top_indices], color="#4169a1")
    axis.set_xlabel("RandomForest importance")
    axis.set_title("Top 20 feature importances")
    figure.tight_layout()
    importance_path = output_dir / "feature_importance.png"
    figure.savefig(importance_path, dpi=160)
    plt.close(figure)
    logger.info("Saved plots: %s and %s", matrix_path, importance_path)


def main() -> None:
    """Run the evaluation CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_TEST_DIR,
        help="Separate held-out test data (default: data_test/).",
    )
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    try:
        evaluate(args.model, args.output_dir, args.data_dir)
    except (OSError, ValueError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error
    logger.warning("A human must confirm all gunshot or explosion detections.")


if __name__ == "__main__":
    main()
