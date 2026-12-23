"""Alert confirmation, cooldown, and detection record helpers."""

from __future__ import annotations

import csv
import os
import tempfile
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from src.config import (
    ALERT_CONFIDENCE_THRESHOLD,
    ALERT_CONSECUTIVE_WINDOWS,
    ALERT_COOLDOWN_SECONDS,
    DETECTIONS_CSV_PATH,
    DETECTIONS_DIR,
    SAMPLE_RATE,
)

ALERT_CLASSES = frozenset(("gunshot", "explosion"))
CSV_FIELDS = ("id", "timestamp", "category", "confidence", "audio_file", "status")
FloatArray = NDArray[np.float32]
_CSV_LOCK = threading.RLock()


class AlertGenerator:
    """Create confirmed, non-repeating alerts and save their audio evidence."""

    def __init__(
        self,
        csv_path: Path = DETECTIONS_CSV_PATH,
        clips_dir: Path = DETECTIONS_DIR,
        *,
        confidence_threshold: float = ALERT_CONFIDENCE_THRESHOLD,
        consecutive_windows: int = ALERT_CONSECUTIVE_WINDOWS,
        cooldown_seconds: float = ALERT_COOLDOWN_SECONDS,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("Alert confidence threshold must be between 0 and 1.")
        if consecutive_windows < 1:
            raise ValueError("At least one confirming window is required.")
        if cooldown_seconds < 0:
            raise ValueError("Alert cooldown cannot be negative.")
        self.csv_path = Path(csv_path)
        self.clips_dir = Path(clips_dir)
        self.confidence_threshold = confidence_threshold
        self.consecutive_windows = consecutive_windows
        self.cooldown = timedelta(seconds=cooldown_seconds)
        self._streak_class: str | None = None
        self._streak_count = 0
        self._last_alert: dict[str, datetime] = {}
        self._event_latched = False
        self._clear_streak_count = 0

    def consider(
        self,
        category: str,
        confidence: float,
        audio: FloatArray,
        *,
        now: datetime | None = None,
    ) -> dict[str, str] | None:
        """Return a new alert only after confirmation and cooldown checks."""
        moment = now or datetime.now().astimezone()
        qualifies_for_alert = (
            category in ALERT_CLASSES and confidence >= self.confidence_threshold
        )
        if not qualifies_for_alert:
            self._streak_class = None
            self._streak_count = 0
            if self._event_latched:
                if category in ALERT_CLASSES:
                    self._clear_streak_count = 0
                else:
                    self._clear_streak_count += 1
                    if self._clear_streak_count >= self.consecutive_windows:
                        self._event_latched = False
                        self._clear_streak_count = 0
            return None

        self._clear_streak_count = 0
        if self._event_latched:
            return None

        if category == self._streak_class:
            self._streak_count += 1
        else:
            self._streak_class = category
            self._streak_count = 1
        if self._streak_count < self.consecutive_windows:
            return None

        self._streak_count = 0
        previous = self._last_alert.get(category)
        if previous is not None and moment - previous < self.cooldown:
            return None

        alert_id = uuid.uuid4().hex
        timestamp = moment.isoformat(timespec="seconds")
        clip_name = f"{moment.strftime('%Y%m%d_%H%M%S')}_{category}_{alert_id[:8]}.wav"
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        clip_path = self.clips_dir / clip_name
        sf.write(clip_path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE)

        alert = {
            "id": alert_id,
            "timestamp": timestamp,
            "category": category,
            "confidence": f"{confidence:.6f}",
            "audio_file": str(Path("detections") / clip_name),
            "status": "Pending",
        }
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with _CSV_LOCK:
            needs_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
                if needs_header:
                    writer.writeheader()
                writer.writerow(alert)
        self._last_alert[category] = moment
        self._event_latched = True
        return alert


def load_detection_history(csv_path: Path = DETECTIONS_CSV_PATH) -> list[dict[str, str]]:
    """Read previous alert records for display in the live history table."""
    path = Path(csv_path)
    with _CSV_LOCK:
        if not path.exists():
            return []
        with path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None or not set(CSV_FIELDS).issubset(reader.fieldnames):
                raise ValueError(f"Detection log has an invalid header: {path}")
            return [
                {field: str(row.get(field, "")) for field in CSV_FIELDS}
                for row in reader
            ]


def update_alert_status(
    alert_id: str,
    status: str,
    csv_path: Path = DETECTIONS_CSV_PATH,
) -> None:
    """Persist an acknowledgement or dismissal in the alert CSV."""
    if status not in {"Acknowledged", "Dismissed"}:
        raise ValueError("Alert status must be Acknowledged or Dismissed.")
    path = Path(csv_path)
    with _CSV_LOCK:
        rows = load_detection_history(path)
        found = False
        for row in rows:
            if row["id"] == alert_id:
                row["status"] = status
                found = True
                break
        if not found:
            raise ValueError(f"Alert {alert_id} was not found in {path}.")

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                newline="",
                encoding="utf-8",
                dir=path.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                writer = csv.DictWriter(temporary_file, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)
