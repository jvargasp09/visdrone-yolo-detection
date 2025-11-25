import os
import random
import cv2

# Path to YOLO dataset
DATASET_DIR = "data/yolo"
SPLIT = "train"   # change to "val" or "test" if needed

# Class names (must match your dataset.yaml)
CLASS_NAMES = [
    "pedestrian",
    "people",
    "car",
    "van",
    "truck",
    "bus",
    "motor"
]


def load_yolo_annotations(label_path, img_width, img_height):
    """
    Reads a YOLO annotation file and converts
    normalized values back to pixel coordinates.
    """
    boxes = []

    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split()

            cls = int(parts[0])
            x_center = float(parts[1]) * img_width
            y_center = float(parts[2]) * img_height
            w = float(parts[3]) * img_width
            h = float(parts[4]) * img_height

            # Convert from center to top-left coordinates
            x1 = int(x_center - w / 2)
            y1 = int(y_center - h / 2)
            x2 = int(x_center + w / 2)
            y2 = int(y_center + h / 2)

            boxes.append((cls, x1, y1, x2, y2))

    return boxes


def visualize_random_image():
    """
    Selects a random image from the dataset split and visualizes annotations.
    """

    img_dir = os.path.join(DATASET_DIR, SPLIT, "images")
    label_dir = os.path.join(DATASET_DIR, SPLIT, "labels")

    image_files = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]

    if len(image_files) == 0:
        print("No images found in dataset.")
        return

    # Pick random image
    img_name = random.choice(image_files)
    img_path = os.path.join(img_dir, img_name)
    label_path = os.path.join(label_dir, img_name.replace(".jpg", ".txt"))

    print(f"Showing: {img_name}")

    # Load image
    image = cv2.imread(img_path)
    h, w = image.shape[:2]

    if not os.path.exists(label_path):
        print("No annotation for this image.")
        return

    # Load YOLO annotations
    boxes = load_yolo_annotations(label_path, w, h)

    # Draw bounding boxes
    for cls, x1, y1, x2, y2 in boxes:
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f"cls {cls}"
        cv2.putText(
            image,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Display the image
    cv2.imshow("YOLO Annotation Viewer", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    visualize_random_image()
