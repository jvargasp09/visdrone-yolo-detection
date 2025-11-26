from ultralytics import YOLO
import os


def main():
    # Path to dataset.yaml
    dataset_yaml = os.path.join("data", "yolo", "dataset.yaml")

    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(f"dataset.yaml not found at: {dataset_yaml}")

    print("Starting YOLOv11 training...")
    print(f"Using dataset: {dataset_yaml}")

    # Load a pre-trained YOLOv11 model 
    model = YOLO("yolo11n.pt")  

    # Train
    model.train(
        data=dataset_yaml,
        epochs=50,  
        imgsz=640,
        batch=-1,   
        workers=4, 
        device="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
        project="results",
        name="yolo11_visdrone",
        pretrained=True
    )

    print("\nTraining finished!")
    print("Results saved in: results/yolo11_visdrone/")


if __name__ == "__main__":
    main()
