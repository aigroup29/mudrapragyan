"""
Step 8 — Train a YOLO model
===========================
  detect : finds the hand and says which letter (A..Z)
  pose   : finds the hand and its 21 keypoints (used for J / Z motion)

Run (inside the YOLO environment):
  .venv-yolo\\Scripts\\python scripts/8_train_yolo.py detect
  .venv-yolo\\Scripts\\python scripts/8_train_yolo.py pose

  Quick test that everything works (1 epoch, small images):
  .venv-yolo\\Scripts\\python scripts/8_train_yolo.py detect --quick

Time: on a laptop CPU, ~5-10 min per epoch. On a Colab GPU, ~20-40 s per epoch.
      For the real training use Colab (notebooks/train_yolo_colab.ipynb).
"""

import sys
from pathlib import Path

from ultralytics import YOLO

# ---------------- settings ----------------
ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    'detect': 'yolo11s.pt',        # "s" = small (more accurate than "n" = nano). 'yolo26s.pt' = newest YOLO
    'pose':   'yolo11n-pose.pt',   # change to 'yolo26n-pose.pt' to try the newest YOLO
}
EPOCHS = 80
IMAGE_SIZE = 320                   # dataset photos are only 200-224 px, so 320 is plenty
BATCH = 32
# ------------------------------------------

task = sys.argv[1] if len(sys.argv) > 1 else 'detect'
quick = '--quick' in sys.argv
if task not in MODELS:
    sys.exit('usage: 8_train_yolo.py detect|pose [--quick]')

data_yaml = ROOT / 'yolo_data' / task / 'data.yaml'
model = YOLO(MODELS[task])         # downloads pre-trained weights the first time

model.train(
    data=str(data_yaml),
    epochs=1 if quick else EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH,
    fraction=0.1 if quick else 1.0,    # quick test uses 10% of the images
    patience=20,                       # stop early if it stops improving
    # augmentation: show the model harder, more varied versions of each photo
    fliplr=0.5,                        # mirror images = left-handed signers
    degrees=15,                        # tilt the hand a little
    scale=0.6,                         # hand closer / further from the camera
    hsv_h=0.03, hsv_s=0.8, hsv_v=0.5,  # different skin tones, lighting, colour cameras
    erasing=0.3,                       # hide random patches, so it can't rely on one detail
    mixup=0.1,                         # blend photos together, makes backgrounds matter less
    project=str(ROOT / 'runs_yolo'),
    name=f'{task}_quick' if quick else task,
    exist_ok=True,
    plots=True,
)

best = Path(model.trainer.best)
print(f'\nBest model saved to: {best}')

# Export so the website / other programs can use it
onnx_path = YOLO(str(best)).export(format='onnx', imgsz=IMAGE_SIZE)
print(f'ONNX model for the website: {onnx_path}')
