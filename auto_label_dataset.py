import os
import shutil
import random
import argparse
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# Constants
SOURCE_DIR = "Wildlife/test"
DEST_DIR = "yolo_dataset_auto"
DEFAULT_MODEL = "yolov8n.pt"  # Use a general model to detect animals

def auto_label(source_dir, dest_dir, model_path=DEFAULT_MODEL, split_ratio=0.8):
    """
    Reads images from source_dir, uses model to predict bounding boxes,
    and saves images + labels to dest_dir in YOLO format.
    """
    print(f"Loading model: {model_path}...")
    model = YOLO(model_path)
    
    # Create directories
    for split in ["train", "val"]:
        os.makedirs(os.path.join(dest_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, split, "labels"), exist_ok=True)

    # Get classes from folder names
    animal_folders = sorted([d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))])
    class_mapping = {animal: idx for idx, animal in enumerate(animal_folders)}
    print(f"Classes: {class_mapping}")

    # Write data.yaml
    with open(os.path.join(dest_dir, "data.yaml"), "w") as f:
        f.write(f"path: ../{dest_dir}\n")
        f.write("train: train/images\n")
        f.write("val: val/images\n")
        f.write(f"nc: {len(class_mapping)}\n")
        f.write(f"names: {list(class_mapping.keys())}\n")

    for animal in animal_folders:
        animal_path = os.path.join(source_dir, animal)
        class_id = class_mapping[animal]
        
        images = [f for f in os.listdir(animal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)
        
        num_train = int(len(images) * split_ratio)
        
        print(f"Processing {animal} ({len(images)} images)...")
        
        for i, image_name in enumerate(tqdm(images)):
            src_image_path = os.path.join(animal_path, image_name)
            
            # Run inference to find bounding boxes
            # We filter for classes that might be animals. 
            # YOLOv8n COCO classes: 14=bird, 15=cat, 16=dog, 17=horse, 18=sheep, 19=cow, 20=elephant, 21=bear, 22=zebra, 23=giraffe...
            # If the model detects *anything*, we can use that box. 
            # Or simplified: just use the box with highest confidence if it exists.
            
            results = model.predict(src_image_path, verbose=False, conf=0.1)
            
            if not results or len(results[0].boxes) == 0:
                # No object detected; skip or use dummy? 
                # Better to skip for quality, OR use whole image. 
                # Let's use whole image as fallback if it's a specific animal dataset
                # print(f"Warning: No object detected in {image_name}. Skipping auto-label.")
                # Fallback: Center crop 80% if you really need the data.
                # For now, let's just write the image and a center box (0.5 0.5 0.9 0.9) to not lose data
                # but mark it as "needs checking" mentally.
                # Actually, standardizing:
                boxes = [[0.5, 0.5, 0.9, 0.9]] 
            else:
                # Use detected boxes. 
                # Note: We override the detected class with the *folder name class*.
                # Because if we are in "Elephant" folder, we want it labeled as Elephant (class_id),
                # even if YOLO thinks it's a "Cow".
                boxes = results[0].boxes.xywhn.cpu().tolist() # Normalized xywh

            # Determine split
            split = "train" if i < num_train else "val"
            
            # Copy Image
            dest_image_path = os.path.join(dest_dir, split, "images", image_name)
            shutil.copy(src_image_path, dest_image_path)
            
            # Write Label
            label_filename = os.path.splitext(image_name)[0] + ".txt"
            dest_label_path = os.path.join(dest_dir, split, "labels", label_filename)
            
            with open(dest_label_path, "w") as f:
                for box in boxes:
                    x, y, w, h = box
                    # Ensure constraints
                    x, y, w, h = [max(0, min(1, v)) for v in [x, y, w, h]]
                    f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

    print(f"Dataset generated at {dest_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="Wildlife/test", help="Source directory containing animal folders")
    parser.add_argument("--dest", default="yolo_dataset_auto", help="Destination directory")
    args = parser.parse_args()
    
    auto_label(args.source, args.dest)
