"""Background microphone capture and rolling-window classification."""

from __future__ import annotations

import argparse
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sounddevice as sd
from numpy.typing import NDArray

from src.alerts import AlertGenerator, load_detection_history, update_alert_status
from src.config import (
    ALERT_CONFIDENCE_THRESHOLD,
    CLASS_NAMES,
    CLIP_SAMPLES,
    DETECTIONS_CSV_PATH,
    LIVE_MODEL_PATH,
    SAMPLE_RATE,
)
from src.predict import predict_audio

FloatArray = NDArray[np.float32]
logger = logging.getLogger(__name__)


def list_input_devices() -> list[tuple[int, str]]:
    """Return available input devices as (device index, display name)."""
    try:
        devices = sd.query_devices()
    except sd.PortAudioError as error:
        raise RuntimeError(f"Could not list microphone devices: {error}") from error
    return [
        (index, str(device["name"]))
        for index, device in enumerate(devices)
        if int(device["max_input_channels"]) > 0
    ]


class LiveMonitor:
    """Capture microphone audio and analyze one overlapping window per second."""

    def __init__(
        self,
        model_bundle: dict[str, Any],
        device: int | None = None,
        *,
        csv_path: Path = DETECTIONS_CSV_PATH,
        clips_dir: Path | None = None,
        confidence_threshold: float = ALERT_CONFIDENCE_THRESHOLD,
    ) -> None:
        model_classes = set(str(name) for name in model_bundle.get("classes", []))
        if model_classes != set(CLASS_NAMES):
            raise ValueError(
                "The live monitor needs a freshly trained four-class model. "
                f"Expected {CLASS_NAMES}; found {sorted(model_classes)}. "
                "Add clips for every class and run python -m src.train."
            )
        self.model_bundle = model_bundle
        self.device = device
        self.csv_path = csv_path
        if clips_dir is None:
            self._alert_generator = AlertGenerator(
                csv_path=csv_path,
                confidence_threshold=confidence_threshold,
            )
        else:
            self._alert_generator = AlertGenerator(
                csv_path=csv_path,
                clips_dir=clips_dir,
                confidence_threshold=confidence_threshold,
            )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._audio_queue: queue.Queue[FloatArray] = queue.Queue(maxsize=12)
        self._stream: sd.InputStream | None = None
        self._worker: threading.Thread | None = None
        self._active = False
        self._error: str | None = None
        self._warning: str | None = None
        self._dropped_audio_blocks = 0
        self._classification = "Waiting for audio"
        self._confidence = 0.0
        self._processed_windows = 0
        self._alerts = load_detection_history(csv_path)

    def start(self) -> None:
        """Open the selected microphone and start the capture worker."""
        with self._lock:
            if self._active:
                return
            self._error = None
            self._warning = None
            self._classification = "Waiting for audio"
            self._confidence = 0.0
            self._processed_windows = 0
            self._stop_event.clear()
            self._audio_queue = queue.Queue(maxsize=12)

        stream: sd.InputStream | None = None
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=SAMPLE_RATE,
                device=self.device,
                callback=self._audio_callback,
            )
            stream.start()
        except (sd.PortAudioError, OSError) as error:
            if stream is not None:
                try:
                    stream.close()
                except sd.PortAudioError as cleanup_error:
                    raise RuntimeError(
                        f"Microphone startup failed ({error}); cleanup also failed "
                        f"({cleanup_error})."
                    ) from error
            raise RuntimeError(
                "Could not start microphone capture. Check the selected input device, "
                f"system microphone permission, and whether another app is using it. Details: {error}"
            ) from error

        with self._lock:
            self._stream = stream
            self._active = True
        self._worker = threading.Thread(
            target=self._process_audio,
            name="acoustic-threat-monitor",
            daemon=True,
        )
        self._worker.start()

    def stop(self) -> None:
        """Stop microphone capture without starting or queuing another prediction."""
        self._stop_event.set()
        with self._lock:
            self._active = False
            stream = self._stream
            self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except (sd.PortAudioError, OSError) as error:
                with self._lock:
                    self._error = f"Microphone stop error: {error}"
        worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of the current status and alert history."""
        with self._lock:
            return {
                "active": self._active,
                "error": self._error,
                "warning": self._warning,
                "dropped_audio_blocks": self._dropped_audio_blocks,
                "classification": self._classification,
                "confidence": self._confidence,
                "processed_windows": self._processed_windows,
                "alerts": [dict(alert) for alert in self._alerts],
            }

    def set_alert_status(self, alert_id: str, status: str) -> None:
        """Acknowledge or dismiss an alert and update the detection log."""
        update_alert_status(alert_id, status, self.csv_path)
        with self._lock:
            for alert in self._alerts:
                if alert["id"] == alert_id:
                    alert["status"] = status
                    return
        raise ValueError(f"Alert {alert_id} is not present in the current history.")

    def _audio_callback(
        self,
        indata: NDArray[np.floating],
        frames: int,
        timing: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Copy each one-second microphone block into a non-blocking queue."""
        if status:
            with self._lock:
                self._warning = str(status)
        block = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            self._audio_queue.put_nowait(block)
        except queue.Full:
            with self._lock:
                self._dropped_audio_blocks += 1

    def _process_audio(self) -> None:
        """Build rolling windows and classify them away from the Streamlit thread."""
        rolling_audio = np.empty(0, dtype=np.float32)
        try:
            while not self._stop_event.is_set():
                try:
                    block = self._audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                rolling_audio = np.concatenate((rolling_audio, block))[-CLIP_SAMPLES:]
                if rolling_audio.size < CLIP_SAMPLES or self._stop_event.is_set():
                    continue

                window = rolling_audio.copy()
                if self._stop_event.is_set():
                    break
                label, confidence, message = predict_audio(
                    window, self.model_bundle, SAMPLE_RATE
                )
                if self._stop_event.is_set():
                    break
                display_label = (
                    "Silence (skipped)"
                    if message.startswith("Near-silent audio")
                    else label
                )
                alert = self._alert_generator.consider(
                    label, confidence, window
                )
                with self._lock:
                    self._classification = display_label
                    self._confidence = confidence
                    self._processed_windows += 1
                    if alert is not None:
                        self._alerts.append(alert)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            with self._lock:
                self._error = f"Monitoring stopped: {error}"
        finally:
            self._stop_event.set()
            with self._lock:
                self._active = False
                stream = self._stream
                self._stream = None
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except (sd.PortAudioError, OSError) as error:
                    with self._lock:
                        self._error = f"Microphone cleanup error: {error}"


def build_parser() -> argparse.ArgumentParser:
    """Build the microphone-monitoring command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphone input devices and exit.",
    )
    parser.add_argument(
        "--device",
        type=int,
        help="Input device index from --list-devices; defaults to the system device.",
    )
    parser.add_argument("--model", type=Path, default=LIVE_MODEL_PATH)
    return parser


def main() -> None:
    """List microphones or run continuous monitoring until Ctrl+C."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    monitor: LiveMonitor | None = None
    try:
        if args.list_devices:
            devices = list_input_devices()
            if not devices:
                logger.warning("No microphone input devices were found.")
            else:
                for index, name in devices:
                    logger.info("Device %d: %s", index, name)
            return

        if args.device is not None:
            devices = dict(list_input_devices())
            if args.device not in devices:
                raise ValueError(
                    f"Input device {args.device} is not available. "
                    "Run `python -m src.live --list-devices` to see valid indices."
                )
        if not args.model.is_file():
            raise FileNotFoundError(
                f"Four-class model not found: {args.model}. "
                "Prepare real clips for all four classes and run `python -m src.train`."
            )

        model_bundle = joblib.load(args.model)
        monitor = LiveMonitor(model_bundle, device=args.device)
        monitor.start()
        logger.info("Microphone monitoring is active. Press Ctrl+C to stop.")
        previous_windows = -1
        while True:
            snapshot = monitor.snapshot()
            if snapshot["error"]:
                raise RuntimeError(str(snapshot["error"]))
            if snapshot["processed_windows"] != previous_windows:
                previous_windows = int(snapshot["processed_windows"])
                if previous_windows:
                    logger.info(
                        "%s (%.1f%% confidence)",
                        snapshot["classification"],
                        100 * float(snapshot["confidence"]),
                    )
            if not snapshot["active"]:
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        logger.info("Stopping microphone monitoring.")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error
    finally:
        if monitor is not None:
            monitor.stop()


if __name__ == "__main__":
    main()
