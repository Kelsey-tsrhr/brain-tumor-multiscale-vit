from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_CLASSES = {"glioma", "meningioma", "notumor", "pituitary"}


@dataclass
class ImageRecord:
    zip_member: str
    original_split: str
    class_name: str
    pixel_sha256: str
    width: int
    height: int
    source_mode: str
    representative: bool = False
    assigned_split: str = ""
    output_path: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic, globally deduplicated brain MRI split."
    )
    parser.add_argument("--zip_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing prepared dataset directory.",
    )
    return parser.parse_args()


def parse_member(member: str) -> tuple[str, str] | None:
    path = PurePosixPath(member.replace("\\", "/"))
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return None

    lowered = [part.lower() for part in path.parts]
    for split_name in ("training", "testing"):
        if split_name not in lowered:
            continue
        split_index = lowered.index(split_name)
        if split_index + 1 >= len(path.parts):
            return None
        class_name = path.parts[split_index + 1].lower()
        return split_name, class_name
    return None


def decoded_pixel_hash(payload: bytes) -> tuple[str, int, int, str]:
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        source_mode = image.mode
        rgb = image.convert("RGB")
        width, height = rgb.size
        digest = hashlib.sha256()
        digest.update(f"RGB:{width}x{height}:".encode("ascii"))
        digest.update(rgb.tobytes())
    return digest.hexdigest(), width, height, source_mode


def safe_stem(member: str) -> str:
    stem = PurePosixPath(member).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned[:64] or "image"


def split_counts(total: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    n_test = total - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError(f"Class with {total} samples is too small for three splits")
    return n_train, n_val, n_test


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    zip_path = args.zip_path.resolve()
    output_dir = args.output_dir.resolve()

    if not zip_path.is_file():
        raise FileNotFoundError(f"Dataset ZIP not found: {zip_path}")
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    records: list[ImageRecord] = []
    payload_by_member: dict[str, bytes] = {}
    corrupt_members: list[dict[str, str]] = []

    print(f"Reading and hashing images from {zip_path} ...")
    with zipfile.ZipFile(zip_path) as archive:
        for info in sorted(archive.infolist(), key=lambda item: item.filename.lower()):
            parsed = parse_member(info.filename)
            if parsed is None:
                continue
            original_split, class_name = parsed
            try:
                payload = archive.read(info)
                pixel_hash, width, height, source_mode = decoded_pixel_hash(payload)
            except Exception as exc:  # Records corrupt inputs instead of silently skipping them.
                corrupt_members.append({"zip_member": info.filename, "error": str(exc)})
                continue
            records.append(
                ImageRecord(
                    zip_member=info.filename,
                    original_split=original_split,
                    class_name=class_name,
                    pixel_sha256=pixel_hash,
                    width=width,
                    height=height,
                    source_mode=source_mode,
                )
            )
            payload_by_member[info.filename] = payload

    if corrupt_members:
        raise RuntimeError(
            f"Found {len(corrupt_members)} unreadable images. See the in-memory audit before retrying."
        )
    discovered_classes = {record.class_name for record in records}
    if discovered_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected classes: {sorted(discovered_classes)}; expected {sorted(EXPECTED_CLASSES)}"
        )

    by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_hash[record.pixel_sha256].append(record)

    conflicting = {
        digest: sorted({record.class_name for record in group})
        for digest, group in by_hash.items()
        if len({record.class_name for record in group}) > 1
    }
    if conflicting:
        preview = dict(list(conflicting.items())[:5])
        raise ValueError(f"Identical pixels have conflicting labels: {preview}")

    representatives_by_class: dict[str, list[ImageRecord]] = defaultdict(list)
    duplicate_groups: list[dict] = []
    for digest, group in sorted(by_hash.items()):
        group.sort(key=lambda record: record.zip_member.lower())
        representative = group[0]
        representative.representative = True
        representatives_by_class[representative.class_name].append(representative)
        if len(group) > 1:
            duplicate_groups.append(
                {
                    "pixel_sha256": digest,
                    "class_name": representative.class_name,
                    "copies": len(group),
                    "original_splits": sorted({record.original_split for record in group}),
                    "members": [record.zip_member for record in group],
                }
            )

    rng = random.Random(args.seed)
    assigned_hashes: dict[str, set[str]] = {name: set() for name in ("train", "val", "test")}
    class_split_counts: dict[str, dict[str, int]] = {}

    for class_name in sorted(representatives_by_class):
        class_records = sorted(
            representatives_by_class[class_name], key=lambda record: record.pixel_sha256
        )
        rng.shuffle(class_records)
        n_train, n_val, n_test = split_counts(
            len(class_records), args.train_ratio, args.val_ratio
        )
        split_slices = {
            "train": class_records[:n_train],
            "val": class_records[n_train : n_train + n_val],
            "test": class_records[n_train + n_val :],
        }
        class_split_counts[class_name] = {
            name: len(split_records) for name, split_records in split_slices.items()
        }
        assert class_split_counts[class_name]["test"] == n_test

        for split_name, split_records in split_slices.items():
            class_dir = output_dir / split_name / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for record in split_records:
                suffix = PurePosixPath(record.zip_member).suffix.lower()
                filename = f"{record.pixel_sha256[:16]}_{safe_stem(record.zip_member)}{suffix}"
                destination = class_dir / filename
                destination.write_bytes(payload_by_member[record.zip_member])
                record.assigned_split = split_name
                record.output_path = destination.relative_to(output_dir).as_posix()
                assigned_hashes[split_name].add(record.pixel_sha256)

    # Every duplicate copy inherits the representative's final assignment in the manifest.
    assignment_by_hash = {
        record.pixel_sha256: (record.assigned_split, record.output_path)
        for record in records
        if record.representative
    }
    for record in records:
        record.assigned_split, record.output_path = assignment_by_hash[record.pixel_sha256]

    overlap = {
        "train_val": sorted(assigned_hashes["train"] & assigned_hashes["val"]),
        "train_test": sorted(assigned_hashes["train"] & assigned_hashes["test"]),
        "val_test": sorted(assigned_hashes["val"] & assigned_hashes["test"]),
    }
    if any(overlap.values()):
        raise AssertionError("Pixel hashes overlap between prepared splits")

    manifest_rows = [asdict(record) for record in sorted(records, key=lambda r: r.zip_member.lower())]
    write_csv(
        output_dir / "manifest.csv",
        manifest_rows,
        list(ImageRecord.__dataclass_fields__.keys()),
    )
    write_csv(
        output_dir / "unique_manifest.csv",
        [row for row in manifest_rows if row["representative"]],
        list(ImageRecord.__dataclass_fields__.keys()),
    )
    (output_dir / "duplicate_groups.json").write_text(
        json.dumps(duplicate_groups, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    original_split_counts = Counter(record.original_split for record in records)
    original_class_counts = Counter(record.class_name for record in records)
    prepared_split_counts = {
        split: sum(per_class[split] for per_class in class_split_counts.values())
        for split in ("train", "val", "test")
    }
    report = {
        "source_zip": str(zip_path),
        "seed": args.seed,
        "split_ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": 1.0 - args.train_ratio - args.val_ratio,
        },
        "source_image_count": len(records),
        "unique_pixel_image_count": len(by_hash),
        "removed_duplicate_copy_count": len(records) - len(by_hash),
        "duplicate_group_count": len(duplicate_groups),
        "cross_original_split_duplicate_group_count": sum(
            len(group["original_splits"]) > 1 for group in duplicate_groups
        ),
        "corrupt_image_count": len(corrupt_members),
        "original_split_counts": dict(sorted(original_split_counts.items())),
        "original_class_counts": dict(sorted(original_class_counts.items())),
        "prepared_split_counts": prepared_split_counts,
        "prepared_class_split_counts": class_split_counts,
        "pixel_hash_overlap": {name: len(values) for name, values in overlap.items()},
        "classes": sorted(discovered_classes),
    }
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Prepared dataset written to: {output_dir}")


if __name__ == "__main__":
    main()
