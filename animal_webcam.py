from pathlib import Path
from datetime import datetime
import torch
from ultralytics import YOLO


def main():
    # Resolve base directory safely
    base_dir = Path(__file__).resolve().parent

    # Load trained model
    model_path = base_dir / "runs" / "detect" / "train4" / "weights" / "best.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")

    model = YOLO(str(model_path))

    # Device selection
    device = 0 if torch.cuda.is_available() else "cpu"

    # Webcam source
    source = 0  # default system camera

    # Output run name
    run_name = f"webcam_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"Running webcam inference on device: {device}")

    # Run prediction
    model.predict(
        source=source,
        conf=0.25,
        imgsz=640,
        save=True,
        project=str(base_dir / "runs" / "predict"),
        name=run_name,
        exist_ok=True,
        device=device,
        stream=False  # IMPORTANT for webcam on Windows
    )

    out_dir = base_dir / "runs" / "predict" / run_name
    print(f"Done. Output saved to: {out_dir}")


if __name__ == "__main__":
    main()
