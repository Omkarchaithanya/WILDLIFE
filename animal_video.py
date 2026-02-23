from pathlib import Path
import torch
from ultralytics import YOLO

def main():
    base_dir = Path(__file__).parent
    model = YOLO(base_dir / "runs" / "detect" / "train4" / "weights" / "best.pt")

    video_path = input("Enter full path to video: ").strip()
    if not video_path:
        print("No video path provided."); return

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Running on {video_path} (device: {device})")

    model.predict(
        source=video_path,
        conf=0.25,
        imgsz=640,
        save=True,
        project=str(base_dir / "runs" / "predict"),
        name="video_test",
        exist_ok=True,
        device=device,
    )
    print("Done. Check runs/predict/video_test for the output.")

if __name__ == "__main__":
    main()
                                                                                           