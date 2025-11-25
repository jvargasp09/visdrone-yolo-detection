import os
import shutil
from glob import glob
from PIL import Image

# Paths
RAW_DIR = "data/raw"
YOLO_DIR = "data/yolo"

SPLITS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev"
}

# Class mapping (VisDrone categories 1–10 to YOLO 0–9)
CLASS_MAPPING = {
    0: 0,   # pedestrian
    1: 1,   # people
    2: 2,   # bicycle
    3: 3,   # car
    4: 4,   # van
    5: 5,   # truck
    6: 6,   # tricycle
    7: 7,   # awning-tricycle
    8: 8,   # bus
    9: 9,   # motor
}


def convert_annotation(input_file, image_w, image_h):
    """Convert a single VisDrone annotation to YOLO format."""
    yolo_annotations = []

    with open(input_file, "r") as f:
        for line in f.readlines():
            items = line.strip().split(",")

            x = float(items[0])
            y = float(items[1])
            w = float(items[2])
            h = float(items[3])
            cls_id = int(items[5]) - 1  # VisDrone categories start at 1

            if cls_id not in CLASS_MAPPING:
                continue

            x_center = (x + w / 2) / image_w
            y_center = (y + h / 2) / image_h
            w_norm = w / image_w
            h_norm = h / image_h

            yolo_annotations.append(
                f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
            )
    
    return yolo_annotations


def process_split(split_name, folder_name):
    """Convert dataset split (train/val/test)."""

    print(f"\nProcessing {split_name} split...")

    src_images = os.path.join(RAW_DIR, folder_name, "images")
    src_annots = os.path.join(RAW_DIR, folder_name, "annotations")

    dst_images = os.path.join(YOLO_DIR, split_name, "images")
    dst_labels = os.path.join(YOLO_DIR, split_name, "labels")

    os.makedirs(dst_images, exist_ok=True)
    os.makedirs(dst_labels, exist_ok=True)

    image_files = glob(os.path.join(src_images, "*.jpg"))

    for img_file in image_files:
        img_name = os.path.basename(img_file)
        annot_file = os.path.join(
            src_annots, img_name.replace(".jpg", ".txt")
        )

        # Copy image
        shutil.copy(img_file, os.path.join(dst_images, img_name))

        # If no annotation exists
        if not os.path.exists(annot_file):
            continue

        # Read image size
        with Image.open(img_file) as img:
            w, h = img.size

        yolo_ann = convert_annotation(annot_file, w, h)

        label_out = os.path.join(
            dst_labels, img_name.replace(".jpg", ".txt")
        )

        with open(label_out, "w") as f:
            f.write("\n".join(yolo_ann))

    print(f"Done: {split_name}")


def generate_yaml():
    yaml_content = """
        path: ../data/yolo

        train: train/images
        val: val/images
        test: test/images

        names:
        0: pedestrian
        1: people
        2: bicycle
        3: car
        4: van
        5: truck
        6: tricycle
        7: awning-tricycle
        8: bus
        9: motor
        """

    with open("data/yolo/dataset.yaml", "w") as f:
        f.write(yaml_content.strip())

    print("dataset.yaml generated")


if __name__ == "__main__":
    print("Converting VisDrone dataset to YOLO format...")

    # Clean output folder
    if os.path.exists(YOLO_DIR):
        print("Cleaning old YOLO dataset...")
        shutil.rmtree(YOLO_DIR)

    os.makedirs(YOLO_DIR, exist_ok=True)

    for split, folder in SPLITS.items():
        process_split(split, folder)

    generate_yaml()
    print("\nConversion completed!")