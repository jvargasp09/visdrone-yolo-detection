# VisDrone YOLO Detection

This repository provides a complete pipeline to train, evaluate, and perform inference for person and vehicle detection from drone imagery using the VisDrone2019-DET dataset and YOLOv11 Small (YOLOv11s).

The project covers:

- Conversion from VisDrone annotations to YOLO format.
- Dataset visualization.
- Model training.
- Test-set evaluation.
- Inference on unseen images.


## Results

The trained model performance was evaluated on the test set, and the following results were obtained:

| Metric | Value | 
| :--- | :--- | 
| mAP@50 | 0.512 | 
| mAP@50:95 | 0.287|
| Precision | 0.692|
| Recall | 0.462|

These results show that the model achieves reasonable detection performance on the VisDrone test set, with higher precision than recall. The lower test performance compared to validation is expected given the challenging characteristics of aerial imagery, such as small object sizes and occlusions.

The following images show qualitative inference results on the test set, highlighting detected persons and vehicles in representative aerial scenes.


<p align="center">
  <img 
    src="results/inference_outputs/0000353_02000_d_0000192.jpg" 
    width="400" 
    height="auto" 
    style="display: block; margin: 0 auto;"
  />
</p>

<p align="center">
  <img 
    src="results/inference_outputs/0000006_00611_d_0000002.jpg"  
    width="400" 
    height="auto" 
    style="display: block; margin: 0 auto;"
  />
</p>

<p align="center">
  <img 
    src="results/inference_outputs/0000272_04500_d_0000010.jpg" 
    width="400" 
    height="auto" 
    style="display: block; margin: 0 auto;"
  />
</p>



## Project Structure

```text
visdrone-yolo-detection/
├── data/
│   ├── raw/                  # Original VisDrone dataset
│   │   ├── VisDrone2019-DET-train/
│   │   ├── VisDrone2019-DET-val/
│   │   └── VisDrone2019-DET-test-dev/
│   └── yolo/                 # Converted YOLO dataset
│       ├── train/
│       ├── val/
│       ├── test/
│       └── dataset.yaml
├── models/
│   └── pretrained/
│       └── yolo11s.pt
├── results/
│   ├── inference_outputs/
│   ├── test_evaluation/
│   └── yolo11_visdrone/      
├── src/
│   ├── utils/
│   │   └── convert_visdrone_to_yolo.py
│   ├── visualization/
│   │   └── visualize_annotations.py
│   ├── train.py
│   ├── evaluate_test.py
│   └── inference.py
├── requirements.txt
└── README.md
```


## Data

This project uses the VisDrone2019-DET dataset, which is composed of drone imagery for object detection across multiple classes. For simplicity, this project focuses on person and vehicle detection; therefore, the original VisDrone classes are adjusted accordingly.

| Class ID | Name | Original VisDrone Categories |
| :--- | :--- | :--- |
| 0 | Person | pedestrian, people |
| 1 | Vehicle | car, van, truck, bus, motor |




## Environment Setup

### 1. Create virtual environment (optional but recommended)

```bash
python -m venv venv
source venv/bin/activate # Linux / macOS
venv\Scripts\activate # Windows
```

### 2. Install dependencies

This project uses the following libraries (see `requirements.txt` for details):

- ultralytics
- opencv-python
- numpy
- matplotlib
- Pillow
- tqdm

To install them use:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

### 1. Download VisDrone2019-DET

Download the dataset from the official site:

- https://github.com/VisDrone/VisDrone-Dataset

Unzip and place it as follows:

```text
data/raw/
├── VisDrone2019-DET-train/
├── VisDrone2019-DET-val/
└── VisDrone2019-DET-test-dev/
```

### 2. Convert to YOLO format

Run the conversion script:

```bash
python src/utils/convert_visdrone_to_yolo.py
```

This will:
- Convert annotations to YOLO format
- Create train / val / test splits
- Generate data/yolo/dataset.yaml

### 3. Visualize Annotations

To verify annotation correctness:

```bash
python src/visualization/visualize_annotations.py
```

A random image with bounding boxes from the train-set will be displayed.


## Training

Start training YOLOv11 on the VisDrone dataset:

```bash
python src/train.py
```

Training configuration:

- Model: YOLOv11 Small (yolo11s.pt pretrained)
- Image size: 640
- Epochs: 100
- Batch size: Auto
- Device: CUDA (NVIDIA GPU)

Results are saved in:

```bash
results/yolo11_visdrone/
``` 

<p align="center">
  <img 
    src="results/yolo11_visdrone/results.png" 
    width="550" 
    height="auto" 
    style="display: block; margin: 0 auto;"
  />
</p>



## Evaluation (Test Set)

Evaluate the trained model on the test split:

```bash
python src/evaluate_test.py
``` 


## Inference

Run inference on test images:

```bash
python src/inference.py
``` 

Output images with detections are saved to:

```bash
results/inference_outputs/
``` 