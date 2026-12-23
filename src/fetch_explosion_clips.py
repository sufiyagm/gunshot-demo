"""Fetch labelled explosion clips from the small Hugging Face preview dataset."""

from __future__ import annotations

import argparse
import io
import logging
import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import librosa
import numpy as np
import requests
import soundfile as sf
from datasets import load_dataset
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data_raw" / "explosion"
HF_REPO_ID = "tnnanh1005/audioset-ver-1"
HF_REVISION = "520c1b19496b6a0baec6fb0b5e85f5d562075d6b"
HF_METADATA_FILE = "metadata.csv"
HF_CARD_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}"
HF_LICENSE = "CC BY 4.0 (per the dataset card)"
FREESOUND_SEARCH_URL = "https://freesound.org/apiv2/search/"
FREESOUND_API_KEY_ENV = "FREESOUND_API_KEY"
REQUIRED_METADATA_FIELDS = {"file_name", "label", "role", "ytid", "split"}
LOGGER = logging.getLogger(__name__)

_ALLOWED_FREESOUND_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0 1.0",
    "https://creativecommons.org/publicdomain/zero/1.0/": "CC0 1.0",
    "http://creativecommons.org/licenses/by/3.0/": "CC BY 3.0",
    "https://creativecommons.org/licenses/by/3.0/": "CC BY 3.0",
    "http://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
    "https://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
}


def allowed_freesound_license(license_url: str) -> str | None:
    """Return a short license label only for explicitly allowed CC0/CC-BY URLs."""
    return _ALLOWED_FREESOUND_LICENSES.get(license_url.strip().lower())


def load_explosion_metadata() -> list[dict[str, Any]]:
    """Load the small repository metadata CSV and select explosion-labelled rows."""
    metadata_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_METADATA_FILE,
        repo_type="dataset",
        revision=HF_REVISION,
    )
    table = load_dataset("csv", data_files=metadata_path, split="train")
    fields = set(table.column_names)
    missing = REQUIRED_METADATA_FIELDS - fields
    if missing:
        raise ValueError(
            "The Hugging Face metadata schema changed; missing fields: "
            + ", ".join(sorted(missing))
        )
    LOGGER.info("Hugging Face metadata fields: %s", ", ".join(table.column_names))
    selected = [
        dict(row)
        for row in table
        if str(row["label"]).strip().casefold() == "explosion"
    ]
    LOGGER.info("Explosion-labelled metadata rows: %d", len(selected))
    return selected


def _validated_repo_filename(value: str) -> str:
    """Reject metadata paths that could escape the Hugging Face repository."""
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or not value.startswith("data/")
        or path.suffix.lower() != ".wav"
    ):
        raise ValueError(f"Unexpected audio path in Hugging Face metadata: {value!r}")
    return path.as_posix()


def _append_source_entry(output_dir: Path, filename: str, details: list[str]) -> None:
    """Append provenance for a saved clip without replacing existing source notes."""
    sources_path = output_dir / "SOURCES.txt"
    existing_text = (
        sources_path.read_text(encoding="utf-8")
        if sources_path.is_file()
        else ""
    )
    marker = f"=== {filename} ==="
    if marker in existing_text:
        return
    with sources_path.open("a", encoding="utf-8", newline="\n") as source_file:
        if existing_text and not existing_text.endswith("\n"):
            source_file.write("\n")
        source_file.write(marker + "\n")
        for detail in details:
            source_file.write(detail + "\n")
        source_file.write("\n")


def _has_source_entry(output_dir: Path, filename: str) -> bool:
    sources_path = output_dir / "SOURCES.txt"
    return (
        sources_path.is_file()
        and f"=== {filename} ===" in sources_path.read_text(encoding="utf-8")
    )


def _save_audio_as_wav(
    audio_source: Path | io.BytesIO,
    destination: Path,
) -> None:
    """Decode with librosa and write a mono WAV while retaining its sample rate."""
    audio, sample_rate = librosa.load(audio_source, sr=None, mono=True)
    signal = np.asarray(audio, dtype=np.float32)
    if signal.size == 0 or sample_rate <= 0 or not np.isfinite(signal).all():
        raise ValueError(f"Audio is empty or invalid: {destination.name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.stem}_",
            suffix=".wav",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        sf.write(temporary_path, signal, sample_rate, format="WAV")
        sf.info(temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def fetch_huggingface_explosions(output_dir: Path) -> int:
    """Download only the WAV files named by explosion-labelled metadata rows."""
    rows = load_explosion_metadata()
    saved = 0
    for row in rows:
        if str(row["role"]).strip().casefold() != "positive":
            LOGGER.info("Skipping non-positive explosion row: %s", row["file_name"])
            continue
        repo_filename = _validated_repo_filename(str(row["file_name"]))
        ytid = str(row["ytid"]).strip()
        if not ytid or not re.fullmatch(r"[A-Za-z0-9_-]+", ytid):
            raise ValueError(f"Unexpected YouTube ID in metadata: {ytid!r}")

        filename = f"hf_{ytid}.wav"
        destination = output_dir / filename
        if destination.exists():
            if not _has_source_entry(output_dir, filename):
                raise FileExistsError(
                    f"{destination} exists without a matching SOURCES.txt entry; "
                    "preserving it and stopping to avoid losing provenance."
                )
            LOGGER.info("Already present; leaving unchanged: %s", destination)
            continue

        cached_audio = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=repo_filename,
            repo_type="dataset",
            revision=HF_REVISION,
        )
        _save_audio_as_wav(Path(cached_audio), destination)
        file_url = (
            f"{HF_CARD_URL}/blob/{HF_REVISION}/"
            f"{repo_filename}"
        )
        source_details = [
            f"Dataset: AudioSet Emergency Sound Crops v1 ({HF_REPO_ID})",
            f"Dataset file: {file_url}",
            f"Original YouTube source: https://www.youtube.com/watch?v={ytid}",
            f"Dataset license: {HF_LICENSE}",
            "Attribution: tnnanh1005, AudioSet Emergency Sound Crops v1; "
            "retain the dataset and source links.",
        ]
        try:
            _append_source_entry(output_dir, filename, source_details)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
        LOGGER.info("Saved %s", destination)
        saved += 1
    return saved


def _freesound_page_url(url: str) -> str:
    """Validate pagination URLs before sending an API token to them."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {
        "freesound.org",
        "www.freesound.org",
    }:
        raise ValueError(f"Unexpected Freesound API pagination URL: {url}")
    return url


def _freesound_preview_url(sound: dict[str, Any]) -> str | None:
    previews = sound.get("previews")
    if not isinstance(previews, dict):
        return None
    preview = previews.get("preview-hq-mp3") or previews.get("preview-hq-ogg")
    if not isinstance(preview, str):
        return None
    parsed = urlparse(preview)
    if (
        parsed.scheme != "https"
        or parsed.hostname is None
        or not (
            parsed.hostname == "freesound.org"
            or parsed.hostname.endswith(".freesound.org")
        )
    ):
        raise ValueError("Freesound returned an unexpected preview URL.")
    return preview


def fetch_freesound_explosions(output_dir: Path, limit: int) -> int:
    """Search and download only short Freesound previews with CC0 or CC-BY."""
    if limit < 1:
        raise ValueError("Freesound clip limit must be at least one.")
    api_key = os.environ.get(FREESOUND_API_KEY_ENV, "").strip()
    if not api_key:
        raise ValueError(
            f"Set {FREESOUND_API_KEY_ENV} before using the --freesound option."
        )

    session = requests.Session()
    session.headers.update({"Authorization": f"Token {api_key}"})
    next_url: str | None = FREESOUND_SEARCH_URL
    params: dict[str, str | int] | None = {
        "query": "explosion",
        "filter": "duration:[0 TO 30]",
        "fields": "id,name,username,license,duration,url,previews",
        "page_size": "150",
    }
    saved = 0
    seen_ids: set[str] = set()
    while next_url and saved < limit:
        response = session.get(
            _freesound_page_url(next_url),
            params=params,
            timeout=(10, 30),
        )
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError("Freesound search response has no results list.")
        params = None

        for sound in results:
            sound_id = str(sound.get("id", "")).strip()
            if not sound_id or sound_id in seen_ids:
                continue
            seen_ids.add(sound_id)
            try:
                duration = float(sound["duration"])
            except (KeyError, TypeError, ValueError):
                LOGGER.warning("Skipping Freesound result with invalid duration.")
                continue
            license_url = str(sound.get("license", "")).strip()
            license_name = allowed_freesound_license(license_url)
            if not (0 < duration < 30) or license_name is None:
                continue
            preview_url = _freesound_preview_url(sound)
            if preview_url is None:
                LOGGER.info("No supported preview URL for Freesound sound %s.", sound_id)
                continue

            filename = f"freesound_{sound_id}.wav"
            destination = output_dir / filename
            if destination.exists():
                if not _has_source_entry(output_dir, filename):
                    raise FileExistsError(
                        f"{destination} exists without a matching SOURCES.txt entry; "
                        "preserving it and stopping to avoid losing provenance."
                    )
                LOGGER.info("Already present; leaving unchanged: %s", destination)
                continue
            preview_response = requests.get(preview_url, timeout=(10, 60))
            preview_response.raise_for_status()
            try:
                _save_audio_as_wav(
                    io.BytesIO(preview_response.content),
                    destination,
                )
            except (OSError, ValueError, RuntimeError) as error:
                LOGGER.warning("Could not decode sound %s preview: %s", sound_id, error)
                continue

            source_url = f"https://freesound.org/s/{sound_id}/"
            details = [
                f"Freesound sound: {sound.get('name', '')}",
                f"Creator: {sound.get('username', '')}",
                f"Source: {source_url}",
                f"License: {license_name} ({license_url})",
                f"Duration: {duration:g} seconds",
                f"Preview downloaded from: {preview_url}",
            ]
            try:
                _append_source_entry(output_dir, filename, details)
            except OSError:
                destination.unlink(missing_ok=True)
                raise
            LOGGER.info("Saved %s", destination)
            saved += 1
            if saved >= limit:
                break

        next_value = payload.get("next")
        next_url = (
            _freesound_page_url(str(next_value))
            if next_value
            else None
        )
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder for downloaded WAVs and SOURCES.txt.",
    )
    parser.add_argument(
        "--freesound",
        action="store_true",
        help=f"Also search Freesound using {FREESOUND_API_KEY_ENV}.",
    )
    parser.add_argument(
        "--freesound-limit",
        type=int,
        default=20,
        help="Maximum number of Freesound previews to download (default: 20).",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    if args.freesound and not os.environ.get(FREESOUND_API_KEY_ENV, "").strip():
        raise SystemExit(
            f"Set {FREESOUND_API_KEY_ENV} before running with --freesound."
        )
    if args.freesound_limit < 1:
        raise SystemExit("--freesound-limit must be at least one.")

    hf_saved = fetch_huggingface_explosions(args.output_dir)
    freesound_saved = (
        fetch_freesound_explosions(args.output_dir, args.freesound_limit)
        if args.freesound
        else 0
    )
    total_wavs = sum(
        path.is_file() and path.suffix.lower() == ".wav"
        for path in args.output_dir.glob("*.wav")
    )
    LOGGER.info("New Hugging Face clips: %d", hf_saved)
    LOGGER.info("New Freesound clips: %d", freesound_saved)
    LOGGER.info("WAV clips in %s: %d", args.output_dir, total_wavs)


if __name__ == "__main__":
    main()
