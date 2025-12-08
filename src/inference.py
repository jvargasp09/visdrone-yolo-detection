from ultralytics import YOLO
import os
import cv2


def main():

    # Project root path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    model_path = os.path.join(project_root, "results", "yolo11_visdrone", "weights", "best.pt")
    images_path = os.path.join(project_root, "data", "yolo", "test", "images")
    output_path = os.path.join(project_root, "results", "inference_outputs")

    os.makedirs(output_path, exist_ok=True)

    # Check files
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    if not os.path.exists(images_path):
        raise FileNotFoundError(f"Images folder not found at: {images_path}")

    # Load model
    print("Loading trained model...")
    model = YOLO(model_path)

    # Run inference
    print("Running inference...\n")

    results = model.predict(
        source=images_path,
        save=False,
        imgsz=640,
        conf=0.25,
        device="cuda"
    )

    # save output images
    for r in results:
        img = r.plot()
        filename = os.path.basename(r.path)
        save_path = os.path.join(output_path, filename)
        cv2.imwrite(save_path, img)

    print("\nInference finished.")
    print(f"Results saved at:\n{output_path}")


if __name__ == "__main__":
    main()
