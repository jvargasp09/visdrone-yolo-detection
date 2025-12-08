from ultralytics import YOLO
import os


def main():
    # Path to dataset.yaml
    dataset_yaml = "data/yolo/dataset.yaml"

    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(f"dataset.yaml not found at: {dataset_yaml}")

    print("Starting training...")
    print(f"Using dataset: {dataset_yaml}")

    # Load a pre-trained YOLOv11 model 
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(proj_root, "models", "pretrained", "yolo11s.pt")

    model = YOLO(model_path)

    # Train
    model.train(
        data=dataset_yaml,
        epochs=100,  
        imgsz=640,
        batch=-1,   
        workers=4, 
        device="cuda",
        project="results",
        name="yolo11_visdrone",
        amp=False
    )

    print("\nTraining finished!")
    print("Results saved in: results/yolov11_visdrone/")


if __name__ == "__main__":
    main()
