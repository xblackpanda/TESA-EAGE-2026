"""Evaluate the trained YOLO model on the held-out test split."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from ultralytics import YOLO
from ultralytics.utils import YAML


def main() -> None:
    workspace = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=workspace / "MODEL" / "runs" / "all_yolo11n" / "weights" / "best.pt",
        help="Trained model checkpoint",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=workspace / "DATASET" / "coffee-bean-defect.v3i.yolo26" / "data.yaml",
        help="Dataset configuration containing the test split",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--device",
        default="0",
        help="Evaluation device (default: first GPU; use 'cpu' for CPU)",
    )
    parser.add_argument(
        "--include-overlaps",
        action="store_true",
        help="Include test images that also appear in train or validation",
    )
    args = parser.parse_args()

    weights = args.weights.resolve()
    data_yaml = args.data.resolve()
    if not weights.is_file():
        raise FileNotFoundError(
            f"Trained model checkpoint not found: {weights}\n"
            "Train the model first with train_yolo11.py, or pass an existing checkpoint "
            "with --weights."
        )
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    data = YAML.load(data_yaml)
    dataset_root = Path(data.get("path") or data_yaml.parent).resolve()

    def split_images(split: str) -> list[Path]:
        split_path = Path(data[split])
        if not split_path.is_absolute():
            split_path = dataset_root / split_path
        if not split_path.is_dir():
            raise NotADirectoryError(f"Expected {split} image directory, got: {split_path}")
        return sorted(path for path in split_path.iterdir() if path.is_file())

    train_and_valid_hashes = {
        hashlib.sha256(path.read_bytes()).digest()
        for split in ("train", "val")
        for path in split_images(split)
    }
    test_images = split_images("test")
    clean_test_images = [
        path
        for path in test_images
        if hashlib.sha256(path.read_bytes()).digest() not in train_and_valid_hashes
    ]
    excluded_count = len(test_images) - len(clean_test_images)
    if args.include_overlaps:
        clean_test_images = test_images
        excluded_count = 0
    elif not clean_test_images:
        raise ValueError("No test images remain after excluding train/validation duplicates")

    model = YOLO(str(weights))
    project = str(workspace / "MODEL" / "runs")
    if args.include_overlaps:
        metrics = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=project,
            name="coffee_defect_test",
        )
    else:
        with TemporaryDirectory(prefix="yolo26-test-") as temp_dir:
            temp_path = Path(temp_dir)
            image_list = temp_path / "test_images.txt"
            image_list.write_text(
                "".join(f"{path.resolve().as_posix()}\n" for path in clean_test_images),
                encoding="utf-8",
            )
            data["path"] = dataset_root.as_posix()
            data["test"] = image_list.as_posix()
            filtered_data_yaml = temp_path / "data.yaml"
            YAML.save(filtered_data_yaml, data)
            metrics = model.val(
                data=str(filtered_data_yaml),
                split="test",
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                project=project,
                name="coffee_defect_test_deduplicated",
            )

    print(f"\nTest images excluded due to train/validation overlap: {excluded_count}")

    print("\nTest split metrics:")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
