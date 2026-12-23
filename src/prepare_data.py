"""Prepare locally downloaded sound datasets for the four-class project."""

from __future__ import annotations

import argparse
import csv
import logging
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from src.config import (
    AUDIO_EXTENSIONS,
    CLASS_NAMES,
    DATA_DIR,
    DATA_TEST_DIR,
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
)

logger = logging.getLogger(__name__)
FloatArray = NDArray[np.float32]
CLIP_SECONDS = 3.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
DEFAULT_MAX_WINDOWS_PER_FILE = 5
DEFAULT_SEED = 42
TEST_FRACTION = 0.2
SILENCE_RMS_THRESHOLD = 1e-8

# These are the only source labels copied into each project class.
# Keep the destination names identical to CLASS_NAMES in src/config.py.
CLASS_MAPPING: dict[str, dict[str, tuple[str, ...]]] = {
    "urbansound8k": {
        "gunshot": ("gun_shot",),
        "vehicle": ("car_horn", "engine_idling"),
        "ambient": (
            "children_playing",
            "dog_bark",
            "street_music",
            "air_conditioner",
            "drilling",
            "jackhammer",
            "siren",
        ),
    },
    "esc50": {
        "vehicle": ("car_horn", "engine", "train"),
        "ambient": (
            "fireworks",
            "thunderstorm",
            "door_wood_knock",
            "wind",
            "rain",
            "dog",
            "siren",
        ),
    },
    "sesa": {
        "gunshot": ("gunshot",),
        "explosion": ("explosion",),
        "ambient": ("casual", "siren"),
    },
    "explosion_raw": {
        "explosion": ("*",),
    },
}


@dataclass(frozen=True)
class SourceRecord:
    """One original recording and its fixed destination split."""

    class_name: str
    dataset: str
    source_label: str
    source_path: Path
    source_name: str
    source_id: str
    split: str


@dataclass(frozen=True)
class PreparedClip:
    """A segment planned for one training or test folder."""

    class_name: str
    split: str
    source_path: Path
    output_path: Path


def _mapped_class(dataset: str, source_label: str) -> str | None:
    """Map one dataset label to the exact project class name."""
    for project_class, source_labels in CLASS_MAPPING.get(dataset, {}).items():
        if source_label in source_labels:
            return project_class
    return None


def _read_metadata(path: Path, required_columns: set[str]) -> list[dict[str, str]]:
    """Read a dataset CSV and report a useful error when expected columns are absent."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset metadata file not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as metadata_file:
        reader = csv.DictReader(metadata_file)
        columns = set(reader.fieldnames or ())
        missing = required_columns - columns
        if missing:
            raise ValueError(
                f"Metadata file {path} is missing columns: {', '.join(sorted(missing))}"
            )
        return [dict(row) for row in reader]


def collect_urbansound_records(root: Path) -> list[SourceRecord]:
    """Collect mapped UrbanSound8K recordings using its official fold numbers."""
    dataset_root = Path(root)
    metadata_path = dataset_root / "metadata" / "UrbanSound8K.csv"
    rows = _read_metadata(metadata_path, {"class", "fold", "slice_file_name"})
    records: list[SourceRecord] = []
    for row in rows:
        source_label = str(row.get("class", "") or "").strip()
        class_name = _mapped_class("urbansound8k", source_label)
        if class_name is None:
            continue
        try:
            fold = int(row.get("fold", ""))
        except (TypeError, ValueError):
            logger.warning("Skipping row with an invalid UrbanSound8K fold: %s", row)
            continue
        filename = str(row.get("slice_file_name", "") or "").strip()
        if fold not in range(1, 11) or not filename:
            logger.warning("Skipping invalid UrbanSound8K metadata row: %s", row)
            continue
        source_path = dataset_root / "audio" / f"fold{fold}" / filename
        if not source_path.is_file():
            logger.warning("UrbanSound8K audio file is missing: %s", source_path)
            continue
        records.append(
            SourceRecord(
                class_name=class_name,
                dataset="urbansound",
                source_label=source_label,
                source_path=source_path,
                source_name=Path(filename).stem,
                source_id=f"fold{fold}/{filename}",
                split="test" if fold == 10 else "train",
            )
        )
    return records


def collect_esc50_records(root: Path) -> list[SourceRecord]:
    """Collect mapped ESC-50 recordings using its official fold numbers."""
    dataset_root = Path(root)
    metadata_path = dataset_root / "meta" / "esc50.csv"
    rows = _read_metadata(metadata_path, {"category", "fold", "filename"})
    records: list[SourceRecord] = []
    for row in rows:
        source_label = str(row.get("category", "") or "").strip()
        class_name = _mapped_class("esc50", source_label)
        if class_name is None:
            continue
        try:
            fold = int(row.get("fold", ""))
        except (TypeError, ValueError):
            logger.warning("Skipping row with an invalid ESC-50 fold: %s", row)
            continue
        filename = str(row.get("filename", "") or "").strip()
        if fold not in range(1, 6) or not filename:
            logger.warning("Skipping invalid ESC-50 metadata row: %s", row)
            continue
        source_path = dataset_root / "audio" / filename
        if not source_path.is_file():
            logger.warning("ESC-50 audio file is missing: %s", source_path)
            continue
        records.append(
            SourceRecord(
                class_name=class_name,
                dataset="esc50",
                source_label=source_label,
                source_path=source_path,
                source_name=Path(filename).stem,
                source_id=filename,
                split="test" if fold == 5 else "train",
            )
        )
    return records


def collect_sesa_records(root: Path) -> list[SourceRecord]:
    """Collect SESA recordings while preserving its train and test directories."""
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"SESA dataset folder not found: {dataset_root}")

    records: list[SourceRecord] = []
    for split in ("train", "test"):
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"SESA {split} folder not found: {split_dir}")
        for source_path in sorted(split_dir.iterdir()):
            if (
                not source_path.is_file()
                or source_path.suffix.lower() not in AUDIO_EXTENSIONS
            ):
                continue
            source_label = source_path.stem.split("_", maxsplit=1)[0].lower()
            class_name = _mapped_class("sesa", source_label)
            if class_name is None:
                logger.warning(
                    "Skipping SESA file with an unknown class prefix: %s",
                    source_path,
                )
                continue
            records.append(
                SourceRecord(
                    class_name=class_name,
                    dataset="sesa",
                    source_label=source_label,
                    source_path=source_path,
                    source_name=source_path.stem,
                    source_id=f"{split}/{source_path.name}",
                    split=split,
                )
            )
    return records


def split_source_files(
    source_files: list[Path],
    *,
    seed: int = DEFAULT_SEED,
    test_fraction: float = TEST_FRACTION,
) -> tuple[list[Path], list[Path]]:
    """Split whole source recordings before any of their audio is segmented."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1.")
    ordered_files = sorted((Path(path) for path in source_files), key=lambda path: str(path))
    if len(ordered_files) < 2:
        return ordered_files, []

    shuffled_files = ordered_files.copy()
    random.Random(seed).shuffle(shuffled_files)
    test_count = min(
        len(shuffled_files) - 1,
        max(1, math.ceil(len(shuffled_files) * test_fraction)),
    )
    test_files = shuffled_files[:test_count]
    train_files = shuffled_files[test_count:]
    return sorted(train_files), sorted(test_files)


def collect_explosion_records(
    root: Path,
    *,
    seed: int = DEFAULT_SEED,
) -> list[SourceRecord]:
    """Split explosion source files first, then record each file's split."""
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Explosion source folder not found: {dataset_root}")
    source_files = sorted(
        path
        for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not source_files:
        logger.warning("No supported explosion audio files found under %s.", dataset_root)
        return []
    train_files, test_files = split_source_files(source_files, seed=seed)
    if not test_files:
        logger.warning(
            "Explosion holdout needs at least two source recordings; "
            "all %d available file(s) are assigned to training.",
            len(train_files),
        )

    records: list[SourceRecord] = []
    for split, files in (("train", train_files), ("test", test_files)):
        for source_path in files:
            relative_name = source_path.relative_to(dataset_root).with_suffix("")
            source_name = "_".join(relative_name.parts)
            records.append(
                SourceRecord(
                    class_name="explosion",
                    dataset="explosion",
                    source_label="explosion",
                    source_path=source_path,
                    source_name=source_name,
                    source_id=relative_name.as_posix(),
                    split=split,
                )
            )
    return records


def load_source_audio(path: Path) -> FloatArray:
    """Load, resample, and mix one source recording to mono with librosa."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    signal = np.asarray(audio, dtype=np.float32)
    if signal.size == 0:
        raise ValueError("audio is empty")
    if not np.isfinite(signal).all():
        raise ValueError("audio contains non-finite samples")
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    if rms <= SILENCE_RMS_THRESHOLD:
        raise ValueError("audio is silent")
    return signal


def segment_audio(audio: FloatArray, max_windows: int) -> list[FloatArray]:
    """Return loud, centered, non-overlapping three-second windows."""
    if max_windows < 1:
        raise ValueError("max_windows must be at least one.")
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Audio must be a non-empty mono signal.")
    if not np.isfinite(signal).all():
        raise ValueError("Audio contains non-finite samples.")
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    if rms <= SILENCE_RMS_THRESHOLD:
        raise ValueError("Audio is silent.")

    if signal.size <= CLIP_SAMPLES:
        padded = librosa.util.fix_length(signal, size=CLIP_SAMPLES)
        return [np.asarray(padded, dtype=np.float32)]

    frame_rms = librosa.feature.rms(
        y=signal,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
        center=True,
    )[0]
    candidate_frames = np.lexsort((np.arange(frame_rms.size), -frame_rms))
    selected: list[tuple[int, int, FloatArray]] = []
    seen_starts: set[int] = set()
    max_start = signal.size - CLIP_SAMPLES

    for frame_index in candidate_frames:
        peak_sample = min(int(frame_index) * HOP_LENGTH, signal.size - 1)
        start = min(max(peak_sample - CLIP_SAMPLES // 2, 0), max_start)
        end = start + CLIP_SAMPLES
        if start in seen_starts:
            continue
        seen_starts.add(start)
        overlaps = any(start < selected_end and end > selected_start
                       for selected_start, selected_end, _ in selected)
        if overlaps:
            continue
        # librosa frames this exact offset into a fixed-length output window.
        framed_audio = librosa.util.frame(
            signal[start:],
            frame_length=CLIP_SAMPLES,
            hop_length=CLIP_SAMPLES,
        )
        window = np.array(framed_audio[:, 0], dtype=np.float32, copy=True)
        if window.size != CLIP_SAMPLES:
            window = librosa.util.fix_length(window, size=CLIP_SAMPLES)
        selected.append((start, end, np.asarray(window, dtype=np.float32)))
        if len(selected) >= max_windows:
            break

    selected.sort(key=lambda item: item[0])
    return [window for _, _, window in selected]


def _safe_filename(value: str) -> str:
    """Make source names safe and readable on Windows and POSIX systems."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned or "clip"


def _split_quotas(
    records: list[SourceRecord],
    max_per_class: int | None,
) -> dict[tuple[str, str], int | None]:
    """Divide each class cap between train and test in proportion to source files."""
    quotas: dict[tuple[str, str], int | None] = {}
    for class_name in CLASS_NAMES:
        train_records = sum(
            record.class_name == class_name and record.split == "train"
            for record in records
        )
        test_records = sum(
            record.class_name == class_name and record.split == "test"
            for record in records
        )
        total_records = train_records + test_records
        if max_per_class is None:
            quotas[(class_name, "train")] = None
            quotas[(class_name, "test")] = None
        elif total_records == 0:
            quotas[(class_name, "train")] = 0
            quotas[(class_name, "test")] = 0
        else:
            train_quota = round(max_per_class * train_records / total_records)
            train_quota = min(max_per_class, max(0, train_quota))
            quotas[(class_name, "train")] = train_quota
            quotas[(class_name, "test")] = max_per_class - train_quota
    return quotas


def _balanced_quotas(labels: list[str], maximum: int) -> dict[str, int]:
    """Divide a training cap evenly among represented source labels."""
    if not labels:
        return {}
    base, remainder = divmod(maximum, len(labels))
    return {
        label: base + (index < remainder)
        for index, label in enumerate(sorted(labels))
    }


def prepare_records(
    records: list[SourceRecord],
    *,
    data_dir: Path = DATA_DIR,
    data_test_dir: Path = DATA_TEST_DIR,
    max_per_class: int | None = None,
    max_train_per_class: int | None = None,
    max_windows_per_file: int = DEFAULT_MAX_WINDOWS_PER_FILE,
    seed: int = DEFAULT_SEED,
    dry_run: bool = False,
) -> dict[str, dict[str, int]]:
    """Process source recordings and write or preview the mapped class clips."""
    if max_per_class is not None and max_per_class < 1:
        raise ValueError("max_per_class must be at least one.")
    if max_train_per_class is not None and max_train_per_class < 1:
        raise ValueError("max_train_per_class must be at least one.")
    if max_per_class is not None and max_train_per_class is not None:
        raise ValueError("Use either max_per_class or max_train_per_class, not both.")
    if max_windows_per_file < 1:
        raise ValueError("max_windows_per_file must be at least one.")
    invalid_classes = {record.class_name for record in records} - set(CLASS_NAMES)
    if invalid_classes:
        raise ValueError(f"Source records contain unknown project classes: {invalid_classes}")
    invalid_splits = {record.split for record in records} - {"train", "test"}
    if invalid_splits:
        raise ValueError(f"Source records contain invalid splits: {invalid_splits}")

    quotas = _split_quotas(records, max_per_class)
    grouped_records: dict[tuple[str, str], list[SourceRecord]] = {
        (class_name, split): []
        for class_name in CLASS_NAMES
        for split in ("train", "test")
    }
    for record in records:
        grouped_records[(record.class_name, record.split)].append(record)

    planned_counts = {
        split: {class_name: 0 for class_name in CLASS_NAMES}
        for split in ("train", "test")
    }
    for class_index, class_name in enumerate(CLASS_NAMES):
        for split_index, split in enumerate(("train", "test")):
            records_for_class = grouped_records[(class_name, split)]
            if (
                max_train_per_class is not None
                and class_name == "ambient"
                and split == "train"
                and max_per_class is None
            ):
                label_groups: dict[str, list[SourceRecord]] = {}
                for record in records_for_class:
                    label_groups.setdefault(record.source_label, []).append(record)
                balanced_limits = _balanced_quotas(
                    list(label_groups), max_train_per_class
                )
                candidate_groups = [
                    (label_groups[label], balanced_limits[label])
                    for label in sorted(label_groups)
                ]
            else:
                candidates = sorted(
                    records_for_class,
                    key=lambda record: (record.dataset, record.source_id),
                )
                if max_per_class is not None:
                    quota = quotas[(class_name, split)]
                elif split == "train":
                    quota = max_train_per_class
                else:
                    quota = None
                candidate_groups = [(candidates, quota)]

            for group_index, (candidates, quota) in enumerate(candidate_groups):
                random.Random(
                    seed + class_index * 100 + split_index * 10 + group_index
                ).shuffle(candidates)
                clip_count = 0
                for record in candidates:
                    if quota is not None and clip_count >= quota:
                        break
                    try:
                        audio = load_source_audio(record.source_path)
                        windows = segment_audio(audio, max_windows_per_file)
                    except (OSError, ValueError, RuntimeError) as error:
                        logger.warning("Skipping %s: %s", record.source_path, error)
                        continue

                    for segment_index, window in enumerate(windows, start=1):
                        if quota is not None and clip_count >= quota:
                            break
                        segment_suffix = (
                            f"_segment{segment_index:02d}" if len(windows) > 1 else ""
                        )
                        output_root = data_dir if split == "train" else data_test_dir
                        filename = (
                            f"{record.dataset}_{_safe_filename(record.source_name)}"
                            f"{segment_suffix}.wav"
                        )
                        output_path = output_root / record.class_name / filename
                        if dry_run:
                            print(
                                f"Would save [{split}/{record.class_name}]: "
                                f"{record.source_path} -> {output_path}"
                            )
                        else:
                            output_path.parent.mkdir(parents=True, exist_ok=True)
                            sf.write(output_path, window, SAMPLE_RATE)
                        clip_count += 1
                        planned_counts[split][class_name] += 1
    return planned_counts


def _count_clips(root: Path) -> dict[str, int]:
    """Count supported audio clips in each configured class folder."""
    counts: dict[str, int] = {}
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        counts[class_name] = sum(
            path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
            for path in class_dir.rglob("*")
        ) if class_dir.is_dir() else 0
    return counts


def print_counts(
    train_counts: dict[str, int],
    test_counts: dict[str, int],
) -> None:
    """Print class totals and warn about small or imbalanced splits."""
    print(f"{'class':<12}{'train':>10}{'test':>10}")
    for class_name in CLASS_NAMES:
        print(f"{class_name:<12}{train_counts[class_name]:>10}{test_counts[class_name]:>10}")

    for class_name in CLASS_NAMES:
        minimum_train = 60 if class_name == "explosion" else 100
        minimum_test = 15 if class_name == "explosion" else 20
        if train_counts[class_name] < minimum_train:
            logger.warning(
                "%s has fewer than %d training clips (%d).",
                class_name,
                minimum_train,
                train_counts[class_name],
            )
        if test_counts[class_name] < minimum_test:
            logger.warning(
                "%s has fewer than %d test clips (%d).",
                class_name,
                minimum_test,
                test_counts[class_name],
            )

    nonzero_train = [count for count in train_counts.values() if count > 0]
    if len(nonzero_train) > 1 and max(nonzero_train) / min(nonzero_train) > 2.0:
        logger.warning(
            "Training classes are badly imbalanced: the largest class has over "
            "twice as many clips as the smallest."
        )
    if any(count == 0 for count in train_counts.values()):
        logger.warning("At least one class has no training clips.")


def count_existing_data(
    data_dir: Path = DATA_DIR,
    data_test_dir: Path = DATA_TEST_DIR,
) -> tuple[dict[str, int], dict[str, int]]:
    """Count currently prepared train and test clips."""
    return _count_clips(Path(data_dir)), _count_clips(Path(data_test_dir))


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface."""
    parser = argparse.ArgumentParser(
        description=(
            "Map local UrbanSound8K, ESC-50, SESA, and explosion audio "
            "into project classes."
        )
    )
    parser.add_argument("--urbansound", type=Path, help="UrbanSound8K dataset root.")
    parser.add_argument("--esc50", type=Path, help="ESC-50 dataset root.")
    parser.add_argument(
        "--sesa",
        type=Path,
        help="SESA dataset root containing its original train/ and test/ folders.",
    )
    parser.add_argument(
        "--explosion-raw",
        type=Path,
        help="Optional folder of manually downloaded explosion source recordings.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        help="Legacy cap across train and test; avoid when test counts must remain unchanged.",
    )
    parser.add_argument(
        "--max-train-per-class",
        type=int,
        help="Maximum training clips per class; never reduces test-set clips.",
    )
    parser.add_argument(
        "--max-windows-per-file",
        type=int,
        default=DEFAULT_MAX_WINDOWS_PER_FILE,
        help=f"Maximum non-overlapping windows from each file (default: {DEFAULT_MAX_WINDOWS_PER_FILE}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixed split seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned output paths and counts without writing audio.",
    )
    parser.add_argument(
        "--count",
        action="store_true",
        help="Print counts for the existing data/ and data_test/ folders.",
    )
    return parser


def main() -> None:
    """Run data preparation or print current prepared-clip counts."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.count:
            if (
                args.urbansound
                or args.esc50
                or args.sesa
                or args.explosion_raw
                or args.dry_run
            ):
                parser.error("--count cannot be combined with source folders or --dry-run.")
            train_counts, test_counts = count_existing_data()
            print_counts(train_counts, test_counts)
            return
        if not (args.urbansound or args.esc50 or args.sesa or args.explosion_raw):
            parser.error("Provide at least one source folder, or use --count.")

        records: list[SourceRecord] = []
        if args.urbansound is not None:
            records.extend(collect_urbansound_records(args.urbansound))
        if args.esc50 is not None:
            records.extend(collect_esc50_records(args.esc50))
        if args.sesa is not None:
            records.extend(collect_sesa_records(args.sesa))
        if args.explosion_raw is not None:
            records.extend(collect_explosion_records(args.explosion_raw, seed=args.seed))

        if not records:
            raise ValueError("No mapped, readable source recordings were found.")
        if args.max_per_class is not None and args.max_per_class < 1:
            raise ValueError("--max-per-class must be at least one.")
        if args.max_train_per_class is not None and args.max_train_per_class < 1:
            raise ValueError("--max-train-per-class must be at least one.")
        if args.max_per_class is not None and args.max_train_per_class is not None:
            raise ValueError(
                "Use either --max-per-class or --max-train-per-class, not both."
            )
        if args.max_windows_per_file < 1:
            raise ValueError("--max-windows-per-file must be at least one.")

        if not args.dry_run:
            existing_train, existing_test = count_existing_data()
            if sum(existing_train.values()) or sum(existing_test.values()):
                raise FileExistsError(
                    "data/ or data_test/ already contains audio. Move or back up those "
                    "clips first; refusing to mix runs and risk stale or leaked splits."
                )

        planned_counts = prepare_records(
            records,
            max_per_class=args.max_per_class,
            max_train_per_class=args.max_train_per_class,
            max_windows_per_file=args.max_windows_per_file,
            seed=args.seed,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            logger.info("Dry run complete; no files or folders were written.")
            train_counts = planned_counts["train"]
            test_counts = planned_counts["test"]
        else:
            logger.info("Prepared audio clips under data/ and data_test/.")
            train_counts, test_counts = count_existing_data()
        print_counts(train_counts, test_counts)
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
