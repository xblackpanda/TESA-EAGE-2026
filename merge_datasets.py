"""Legacy utility to merge DATASET/GRADE and DATASET/WASTE into DATASET/ALL.

Run from any directory with:
    python merge_datasets.py

The current coffee bean dataset is already combined; training uses its
DATASET/coffee-bean-defect.v3i.yolo26/data.yaml directly.

All images are kept in their original train/validation/test splits.

By default, all images from both datasets are kept. Use --overwrite to move an
existing ALL dataset to a timestamped backup before creating a fresh one.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = (("train", "train"), ("valid", "valid"), ("test", "test"))


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    source: str
    class_offset: int


def read_class_names(dataset_dir: Path) -> list[str]:
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {yaml_path}")

    text = yaml_path.read_text(encoding="utf-8")
    count_match = re.search(r"^\s*nc\s*:\s*(\d+)\s*$", text, re.MULTILINE)
    names_match = re.search(r"^\s*names\s*:\s*(\[.*\])\s*$", text, re.MULTILINE)
    if count_match is None or names_match is None:
        raise ValueError(f"{yaml_path} must define nc and a list of names")

    names = ast.literal_eval(names_match.group(1))
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{yaml_path} names must be a list of strings")
    if int(count_match.group(1)) != len(names):
        raise ValueError(f"{yaml_path} nc does not match the number of names")
    return names


def read_label_classes(label_path: Path, class_count: int) -> frozenset[int]:
    classes: set[int] = set()
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            class_id = int(parts[0])
        except (ValueError, IndexError) as error:
            raise ValueError(f"Invalid label at {label_path}:{line_number}") from error
        if not 0 <= class_id < class_count:
            raise ValueError(
                f"Class id {class_id} is outside 0..{class_count - 1} "
                f"at {label_path}:{line_number}"
            )
        classes.add(class_id)
    return frozenset(classes)


def find_split_dir(dataset_dir: Path, split_name: str) -> Path:
    candidates = ("valid", "val") if split_name == "valid" else (split_name,)
    for candidate in candidates:
        split_dir = dataset_dir / candidate
        if (split_dir / "images").is_dir() and (split_dir / "labels").is_dir():
            return split_dir
    raise FileNotFoundError(
        f"Expected {dataset_dir}\\{split_name}\\images and labels "
        f"(valid may be named val)"
    )


def load_samples(
    dataset_dir: Path,
    source: str,
    class_count: int,
    class_offset: int,
    split_name: str,
) -> list[Sample]:
    split_dir = find_split_dir(dataset_dir, split_name)
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"
    samples: list[Sample] = []

    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing annotation for image: {image_path}")
        read_label_classes(label_path, class_count)
        samples.append(
            Sample(
                image=image_path,
                label=label_path,
                source=source,
                class_offset=class_offset,
            )
        )

    if not samples:
        raise ValueError(f"No images found in {image_dir}")
    return samples


def copy_samples(samples: list[Sample], destination: Path) -> None:
    image_dir = destination / "images"
    label_dir = destination / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    seen_images: set[str] = set()
    seen_labels: set[str] = set()
    for sample in samples:
        image_name = f"{sample.source}__{sample.image.name}"
        label_name = f"{sample.source}__{sample.label.name}"
        if image_name in seen_images or label_name in seen_labels:
            raise ValueError(f"Duplicate output filename for sample: {sample.image}")
        seen_images.add(image_name)
        seen_labels.add(label_name)
        shutil.copy2(sample.image, image_dir / image_name)

        with sample.label.open("r", encoding="utf-8") as source_file:
            rewritten_lines = []
            for line in source_file:
                parts = line.split()
                if parts:
                    parts[0] = str(int(parts[0]) + sample.class_offset)
                    rewritten_lines.append(" ".join(parts))
                else:
                    rewritten_lines.append("")
        (label_dir / label_name).write_text(
            "\n".join(rewritten_lines) + ("\n" if rewritten_lines else ""),
            encoding="utf-8",
        )


def write_data_yaml(
    output_dir: Path,
    class_names: list[str],
    dataset_root: Path,
) -> None:
    names = json.dumps(class_names, ensure_ascii=False)
    content = (
        f"path: {dataset_root.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(class_names)}\n"
        f"names: {names}\n"
    )
    (output_dir / "data.yaml").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "DATASET",
        help="Folder containing GRADE and WASTE (default: ./DATASET)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Back up an existing ALL directory before creating a fresh dataset",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    output_dir = dataset_dir / "ALL"
    backup_dir: Path | None = None
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(
                f"{output_dir} already contains files. Move or rename it before creating "
                "a new ALL dataset, or rerun with --overwrite to keep it as a backup."
            )
        if any(output_dir.iterdir()):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_dir = dataset_dir / f"ALL_backup_{timestamp}"
            suffix = 1
            while backup_dir.exists():
                backup_dir = dataset_dir / f"ALL_backup_{timestamp}_{suffix}"
                suffix += 1
        else:
            output_dir.rmdir()

    grade_dir = dataset_dir / "GRADE"
    waste_dir = dataset_dir / "WASTE"
    grade_names = read_class_names(grade_dir)
    waste_names = read_class_names(waste_dir)
    duplicate_names = set(grade_names).intersection(waste_names)
    if duplicate_names:
        raise ValueError(f"Class names must be unique across datasets: {sorted(duplicate_names)}")
    class_names = grade_names + waste_names

    with tempfile.TemporaryDirectory(prefix="ALL_", dir=dataset_dir) as temporary_dir:
        staging_dir = Path(temporary_dir)
        for split_name, output_split in SPLITS:
            grade_samples = load_samples(
                grade_dir, "grade", len(grade_names), 0, split_name
            )
            waste_samples = load_samples(
                waste_dir, "waste", len(waste_names), len(grade_names), split_name
            )
            samples = grade_samples + waste_samples

            if split_name == "train":
                print(
                    f"Train: keeping all {len(samples)} images "
                    f"(GRADE: {len(grade_samples)}, WASTE: {len(waste_samples)})"
                )

            copy_samples(samples, staging_dir / output_split)

        write_data_yaml(staging_dir, class_names, output_dir)
        if backup_dir is not None:
            output_dir.rename(backup_dir)
        staging_dir.rename(output_dir)

    print(f"Created merged dataset: {output_dir}")
    print(f"YOLO config: {output_dir / 'data.yaml'}")
    if backup_dir is not None:
        print(f"Previous dataset backed up to: {backup_dir}")


if __name__ == "__main__":
    main()
