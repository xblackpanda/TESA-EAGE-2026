"""Train YOLO11n on the coffee bean defect dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    workspace = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=workspace / "DATASET" / "coffee-bean-defect.v3i.yolo26" / "data.yaml",
        help="Dataset configuration",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--device",
        default="0",
        help="Training device (default: first GPU; use 'cpu' for CPU)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Model architecture (e.g., yolo11n.pt or yolov8n.pt)",
    )
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    # โหลด weights (ใช้ yolo11n.pt หรือ yolov8n.pt)
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=4,  # ปรับเป็น 4 บน Linux เพื่อความรวดเร็วในการโหลด DataLoader
        project=str(workspace / "MODEL" / "runs"),
        name="all_yolo11n",
        exist_ok=True,  # ป้องกันโฟลเดอร์งอกใหม่ทุกครั้งที่รัน
        seed=42,
    )


if __name__ == "__main__":
    main()