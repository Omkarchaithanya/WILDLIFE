import os
import shutil
import random
from pathlib import Path

# Define paths
source_dir = "Wildlife/test"  # Path to your 'test' folder
dest_dir = "yolo_dataset"

# Create YOLO directories
os.makedirs(f"{dest_dir}/train/images", exist_ok=True)
os.makedirs(f"{dest_dir}/train/labels", exist_ok=True)
os.makedirs(f"{dest_dir}/val/images", exist_ok=True)
os.makedirs(f"{dest_dir}/val/labels", exist_ok=True)

# Define class mapping (e.g., "Bear" -> 0, "Brown bear" -> 1, etc.)
animal_folders = sorted(os.listdir(source_dir))
class_mapping = {animal: idx for idx, animal in enumerate(animal_folders)}

# Split ratio (e.g., 80% train, 20% val)
split_ratio = 0.8

# Process each animal folder
for animal in animal_folders:
    animal_path = os.path.join(source_dir, animal)
    if not os.path.isdir(animal_path):
        continue

    # Get all images in the animal folder
    images = [f for f in os.listdir(animal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)
    num_train = int(len(images) * split_ratio)

    for i, image in enumerate(images):
        # Determine phase (train or val)
        phase = "train" if i < num_train else "val"

        # Copy image
        src_image_path = os.path.join(animal_path, image)
        dest_image_path = os.path.join(dest_dir, phase, "images", image)
        shutil.copy(src_image_path, dest_image_path)

        # Create label file
        label_filename = os.path.splitext(image)[0] + ".txt"
        dest_label_path = os.path.join(dest_dir, phase, "labels", label_filename)

        # Write class ID to label file (YOLO format)
        # Note: Replace with actual bounding box coordinates if available
        with open(dest_label_path, "w") as f:
            f.write(f"{class_mapping[animal]} 0.5 0.5 0.8 0.8\n")  # Dummy bounding box

print("Dataset processing complete!")
print("Class mapping:", class_mapping)
