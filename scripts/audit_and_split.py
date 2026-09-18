"""Audit a class-folder image dataset and produce a deterministic stratified split.

The input directory must contain one immediate child directory per class.  The
script deliberately has no scikit-learn dependency so the dataset contract can
be established before the training environment is created.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_images(data_dir: Path) -> Iterable[tuple[str, Path]]:
    for class_dir in sorted(path for path in data_dir.iterdir() if path.is_dir()):
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                yield class_dir.name, image_path


def allocate_counts(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Allocate n items with largest-remainder rounding, preserving the total."""
    raw = [n * ratio for ratio in ratios]
    counts = [int(value) for value in raw]
    for index in sorted(range(3), key=lambda i: raw[i] - counts[i], reverse=True)[: n - sum(counts)]:
        counts[index] += 1
    return tuple(counts)  # type: ignore[return-value]


def build_split(records: list[dict[str, str]], seed: int, ratios: tuple[float, float, float]) -> None:
    """Assign hash-identical same-label images together to prevent split leakage."""
    by_class: dict[str, list[list[dict[str, str]]]] = defaultdict(list)
    hash_groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for record in records:
        hash_groups[(record["label"], record["sha256"])].append(record)
    for (label, _), group in hash_groups.items():
        by_class[label].append(group)

    for label, groups in sorted(by_class.items()):
        ordered = sorted(groups, key=lambda group: group[0]["relative_path"])
        random.Random(f"{seed}:{label}").shuffle(ordered)
        # Targets must be calculated per class.  Retain a quota for each split
        # and assign every duplicate group to the largest quota that can still
        # accommodate it.  Minimising the post-assignment distance to the
        # target would incorrectly fill the *smallest* target first.
        remaining = list(allocate_counts(sum(len(group) for group in groups), ratios))
        for group in ordered:
            size = len(group)
            split_index = min(
                range(3),
                key=lambda index: (remaining[index] < size, -remaining[index], index),
            )
            split = ("train", "validation", "test")[split_index]
            for item in group:
                item["split"] = split
            remaining[split_index] -= size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Raw dataset root containing class directories.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dataset_audit"))
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ratios = (args.train_ratio, args.validation_ratio, args.test_ratio)
    if any(ratio <= 0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        print("ERROR: train, validation, and test ratios must be positive and sum to 1.", file=sys.stderr)
        return 2
    if not args.data_dir.is_dir():
        print(f"ERROR: dataset directory does not exist: {args.data_dir}", file=sys.stderr)
        return 2

    class_dirs = sorted(path.name for path in args.data_dir.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        print("ERROR: expected at least two immediate class directories.", file=sys.stderr)
        return 2

    records: list[dict[str, str]] = []
    invalid_files: list[dict[str, str]] = []
    hashes: dict[str, list[str]] = defaultdict(list)
    size_counts: Counter[str] = Counter()

    for label, image_path in discover_images(args.data_dir):
        relative_path = image_path.relative_to(args.data_dir).as_posix()
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
                mode = image.mode
            file_hash = sha256(image_path)
        except (UnidentifiedImageError, OSError, ValueError) as error:
            invalid_files.append({"relative_path": relative_path, "error": str(error)})
            continue
        hashes[file_hash].append(relative_path)
        size_counts[f"{width}x{height}"] += 1
        records.append(
            {
                "relative_path": relative_path,
                "label": label,
                "width": str(width),
                "height": str(height),
                "mode": mode,
                "sha256": file_hash,
                "split": "",
            }
        )

    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    conflicting_hashes = {
        file_hash
        for file_hash, paths in hashes.items()
        if len({record["label"] for record in records if record["sha256"] == file_hash}) > 1
    }
    excluded_conflicts = [record for record in records if record["sha256"] in conflicting_hashes]
    split_records = [record for record in records if record["sha256"] not in conflicting_hashes]
    audit = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(args.data_dir.resolve()),
        "class_directories": class_dirs,
        "image_count": len(records),
        "images_per_class": dict(sorted(Counter(record["label"] for record in records).items())),
        "image_sizes": dict(sorted(size_counts.items())),
        "invalid_files": invalid_files,
        "exact_duplicate_groups": duplicate_groups,
        "duplicate_image_count": sum(len(group) for group in duplicate_groups),
        "cross_label_duplicate_groups": [
            paths for file_hash, paths in hashes.items() if file_hash in conflicting_hashes
        ],
        "excluded_cross_label_duplicate_images": [record["relative_path"] for record in excluded_conflicts],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    with (args.output_dir / "inventory.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()) if records else ["relative_path", "label", "width", "height", "mode", "sha256", "split"])
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda record: record["relative_path"]))

    print(f"Audited {len(records)} valid images across {len(class_dirs)} class directories.")
    print(f"Invalid files: {len(invalid_files)} | exact duplicate groups: {len(duplicate_groups)}")
    if not split_records:
        print("ERROR: no supported image files were found.", file=sys.stderr)
        return 3

    build_split(split_records, args.seed, ratios)
    with (args.output_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(sorted(split_records, key=lambda record: record["relative_path"]))
    split_summary = {
        "seed": args.seed,
        "ratios": {"train": ratios[0], "validation": ratios[1], "test": ratios[2]},
        "images_per_split": dict(sorted(Counter(record["split"] for record in split_records).items())),
        "images_per_class_and_split": {
            label: dict(sorted(Counter(record["split"] for record in split_records if record["label"] == label).items()))
            for label in sorted({record["label"] for record in split_records})
        },
        "invalid_files_excluded": len(invalid_files),
        "cross_label_duplicate_images_excluded": len(excluded_conflicts),
        "same_label_duplicates_grouped": sum(
            len(paths) - 1
            for file_hash, paths in hashes.items()
            if len(paths) > 1 and file_hash not in conflicting_hashes
        ),
    }
    (args.output_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    print(f"Wrote immutable split manifest to {args.output_dir / 'split_manifest.csv'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
