from collections import defaultdict
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).parent
    model_path = base_dir / "runs" / "detect" / "train4" / "weights" / "best.pt"

    if not model_path.exists():
        print(f"Trained model not found at: {model_path}")
        return

    video_path_str = input("Enter full path to the video: ").strip()
    if not video_path_str:
        print("No video path provided.")
        return

    video_path = Path(video_path_str)
    if not video_path.exists():
        print(f"File not found: {video_path}")
        return

    device = "0" if torch.cuda.is_available() else "cpu"
    output_dir = base_dir / "runs" / "frames"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running on: {video_path} (device: {device})")
    model = YOLO(model_path)

    # Keep a running index per class for file naming
    class_counts = defaultdict(int)

    for result in model(source=str(video_path), stream=True, conf=0.25, imgsz=640, device=device):
        frame = result.orig_img  # BGR numpy array

        for box in result.boxes:
            cls_idx = int(box.cls[0])
            cls_name = model.names[cls_idx]
            cls_count = class_counts[cls_idx]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Clamp to frame bounds
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            out_path = output_dir / f"{cls_name}_{cls_count:04d}.jpg"
            cv2.imwrite(str(out_path), crop)
            class_counts[cls_idx] += 1

    print(f"Done. Crops saved to: {output_dir}")


if __name__ == "__main__":
    main()
