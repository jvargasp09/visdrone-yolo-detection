from ultralytics import YOLO
import os


def main():
    # Get project root path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Path to trained model
    model_path = os.path.join(
        project_root, "results", "yolo11_visdrone", "weights", "best.pt"
    )

    # Path to dataset.yaml
    dataset_yaml = os.path.join(
        project_root, "data", "yolo", "dataset.yaml"
    )

    # Load trained model
    model = YOLO(model_path)

    # Run evaluation on test set
    metrics = model.val(
        data=dataset_yaml,
        split="test",
        device="cuda",
        project="results",
        name="test_evaluation"
    )

    # Print main metrics
    print("\nTest set evaluation results:")
    print(f"mAP50: {metrics.box.map50}")
    print(f"mAP50-95: {metrics.box.map}")
    print(f"Precision: {metrics.box.mp}")
    print(f"Recall: {metrics.box.mr}")


if __name__ == "__main__":
    main()
