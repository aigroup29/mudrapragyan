"""
Step 3 — Extract landmarks from the second dataset
==================================================
Kaggle "American Sign Language Dataset" (chaitanyakakade77), folders like
ASL_Data/A-samples/0.jpg. Uses exactly the same detector settings and
normalisation as 1_extract_landmarks.py so both CSVs can be combined.
Runs on several CPU cores at once.

Run:  python -I scripts/3_extract_landmarks_v2.py <ASL_Data folder> <output csv> <hand_landmarker.task>
"""

import sys
sys.modules['tensorflow'] = None   # mediapipe imports TF optionally; the installed TF/protobuf clash breaks it

import csv
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

_detector = None


def init_worker(model_path):
    global _detector
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _detector = mp_vision.HandLandmarker.create_from_options(mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
    ))


def process(job):
    import mediapipe as mp
    img_path, label = job
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, (224, 224))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
    sc = max(float(np.linalg.norm(pts[9] - pts[0])), 1e-4)
    return [f'{v:.6g}' for v in ((pts - pts[0]) / sc).flatten()] + [label]


if __name__ == '__main__':
    data_dir, out_csv, model_path = (Path(a) for a in sys.argv[1:4])
    jobs = []
    for class_dir in sorted(data_dir.iterdir()):
        if class_dir.is_dir() and class_dir.name.endswith('-samples'):
            label = class_dir.name.split('-')[0].upper()
            jobs += [(str(p), label) for p in sorted(class_dir.glob('*.jpg'))]
    print(f'{len(jobs)} images to process', flush=True)

    start, done, kept = time.time(), 0, 0
    workers = max(1, (os.cpu_count() or 2) - 2)
    header = [f'{ax}{i}' for i in range(21) for ax in ['x', 'y', 'z']] + ['label']
    with open(out_csv, 'w', newline='') as f, Pool(workers, init_worker, (str(model_path),)) as pool:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in pool.imap(process, jobs, chunksize=32):
            done += 1
            if row:
                writer.writerow(row)
                kept += 1
            if done % 2000 == 0:
                print(f'  {done}/{len(jobs)} images, {kept} hands found, {time.time() - start:.0f}s', flush=True)

    print(f'\nDone: {kept} rows saved, {done - kept} images skipped (no hand found), '
          f'{(time.time() - start) / 60:.1f} min')
