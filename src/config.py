"""Shared project configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_TEST_DIR = PROJECT_ROOT / "data_test"
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "sound_classifier_4class.joblib"
LIVE_MODEL_PATH = MODEL_DIR / "sound_classifier_ambient1200.joblib"
REPORT_DIR = PROJECT_ROOT / "reports"
DETECTIONS_DIR = PROJECT_ROOT / "detections"
DETECTIONS_CSV_PATH = REPORT_DIR / "detections.csv"

SAMPLE_RATE = 22_050
CLIP_SECONDS = 3.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
CLASS_NAMES = ("gunshot", "explosion", "vehicle", "ambient")
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}

TARGET_RMS = 0.1
SILENCE_RMS_THRESHOLD = 0.003
ALERT_CONFIDENCE_THRESHOLD = 0.7
ALERT_CONSECUTIVE_WINDOWS = 2
ALERT_COOLDOWN_SECONDS = 10.0
N_MFCC = 13
N_MELS = 32
N_FFT = 2048
HOP_LENGTH = 512
