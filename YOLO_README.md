# YOLO model for MudraPragyan

Two YOLO11 models, trained on our ASL alphabet images:

| Model | What it does | Used for |
|---|---|---|
| **detect** (`yolo11n.pt`) | box around the hand + letter A–Z | static letters |
| **pose** (`yolo11n-pose.pt`) | box + 21 hand keypoints | tracking fingertips for **J** and **Z** (moving letters) |

## Steps

| # | Script | Where | What it does |
|---|---|---|---|
| 7 | `scripts/7_make_yolo_dataset.py` | laptop, normal Python | Auto-annotates ~300 images/letter with MediaPipe → `yolo_data/` (YOLO format) + `yolo_data.zip` |
| 8 | `scripts/8_train_yolo.py detect` / `pose` | **Colab GPU** (`notebooks/train_yolo_colab.ipynb`) | Trains, saves `runs_yolo/<task>/weights/best.pt` and `best.onnx` |
| 9 | `scripts/9_evaluate_yolo.py detect` / `pose` | Colab or laptop | Test-set mAP50, mAP50-95, precision, recall, accuracy, mean/median/mode, confusion matrix → `runs_yolo/<task>_test/report.json` |
| 10 | `scripts/10_live_yolo_jz.py` | laptop, webcam | Live letters + J/Z motion; press `j`/`z`/`o` to record motion examples to `motion_data.csv` |

Laptop commands use the YOLO environment: `.venv-yolo\Scripts\python scripts\...`

## Annotation
Labels are made automatically from MediaPipe hand landmarks (box = landmarks + 15% padding;
keypoints = the 21 landmarks). To review or fix them in **Roboflow**, create an Object Detection
(or Keypoint) project and drag in `yolo_data/detect` (or `yolo_data/pose`). Roboflow reads YOLO
format directly. **LabelImg** can also open the folders (format: YOLO).

## Switching to YOLO26
In `scripts/8_train_yolo.py` change `yolo11n.pt` → `yolo26n.pt` and `yolo11n-pose.pt` → `yolo26n-pose.pt`.
Everything else stays the same.
