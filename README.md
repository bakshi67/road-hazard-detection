# Road Hazard Detection for ADAS

A computer-vision pipeline that detects road hazards (e.g. potholes / road
damage) from images using **YOLOv8**, then layers on severity estimation,
risk prediction, hazard prioritization, a road-level risk index, and
Grad-CAM explainability — aimed at supporting Advanced Driver-Assistance
Systems (ADAS).

## Pipeline overview

1. **Dataset preparation** — load a YOLO-format annotated dataset, identify
   classes, split into train/val, and generate a `data.yaml` for training.
2. **Detection model** — train a YOLOv8 (`yolov8n.pt` base) model on the
   road hazard dataset.
3. **Evaluation** — training/validation loss curves, precision/recall
   curves, and confusion matrix.
4. **Severity estimation** — score each detection by hazard class, its
   bounding-box area relative to the frame, and detection confidence.
5. **Risk prediction** — convert severity into a per-hazard risk score.
6. **Hazard prioritization** — rank hazards within a frame and flag
   high-priority ones.
7. **Road Risk Index** — aggregate all hazards in a frame into a single
   `Low` / `Medium` / `High` risk category.
8. **Explainable AI (Grad-CAM)** — visualize which regions of the image the
   model attended to for a given detection.

## Repository structure

```
.
├── notebooks/
│   └── road_hazard_detection.ipynb   # Full end-to-end Colab notebook
├── src/
│   ├── dataset_prep.py               # Dataset splitting + data.yaml generation
│   ├── severity.py                   # Hazard severity scoring
│   ├── risk.py                       # Risk scoring, prioritization, Road Risk Index
│   └── gradcam.py                    # Grad-CAM explainability for YOLOv8
├── assets/                           # Sample output plots / figures (optional)
├── data/                             # Dataset goes here locally (not committed)
├── requirements.txt
└── README.md
```

The notebook in `notebooks/` was originally developed in Google Colab and
contains the full experimentation history (including debugging steps). The
`src/` modules are cleaned-up, reusable extractions of the core logic for
anyone who wants to import the pipeline into their own scripts rather than
run the notebook end-to-end.

## Getting started

### 1. Clone and install dependencies

```bash
git clone <this-repo-url>
cd <repo-name>
pip install -r requirements.txt
```

### 2. Prepare your dataset

Place a YOLO-format dataset (images + matching `.txt` annotation files) in
`data/obj/`, then run:

```python
from src.dataset_prep import split_and_prepare_dataset

data_yaml = split_and_prepare_dataset("data/obj", output_dir="data/prepared")
```

### 3. Train YOLOv8

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(data=data_yaml, epochs=100, imgsz=640, name="road_hazard_detection")
```

### 4. Run severity / risk / prioritization on an image

```python
from ultralytics import YOLO
from src.severity import visualize_severity
from src.risk import visualize_prioritized_hazards, visualize_road_risk_index

model = YOLO("runs/detect/road_hazard_detection/weights/best.pt")

visualize_severity("path/to/image.jpg", model)
visualize_prioritized_hazards("path/to/image.jpg", model)
visualize_road_risk_index("path/to/image.jpg", model)
```

### 5. Grad-CAM explainability

```python
from src.gradcam import visualize_gradcam

visualize_gradcam("path/to/image.jpg", model, target_class=1)
```

## Notes

- The dataset used for training is **not included** in this repository.
  Point `dataset_prep` at your own YOLO-format annotated data.
- Model weights (`*.pt`) are also excluded from version control — see
  `.gitignore`. Store/share them separately (e.g. via Git LFS, Google
  Drive, or a release asset) if needed.
- The severity/risk formulas here are intentionally simple (a linear
  combination of class weight, relative bounding-box area, and confidence)
  and are meant as a baseline that can be extended with more sophisticated
  domain-specific modeling.

## License

Released under the MIT License — see [LICENSE](LICENSE).
