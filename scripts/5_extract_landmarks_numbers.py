"""
Step 5 — Extract landmarks from the numbers dataset
===================================================
Kaggle "Synthetic ASL Numbers" (Lexset): Train_Nums/<1..10>/*.png and
Test_Nums/<1..10>/*.png. Same detector settings and normalisation as the
letter scripts. Writes one CSV with an extra 'split' column (train/test).

Images are 512×512 synthetic scenes where the hand can be small, so they are
not shrunk to 224 like the letter photos (the landmark normalisation does not
depend on image size).

Run:  python -I scripts/5_extract_landmarks_numbers.py <dataset folder> <output csv> <hand_landmarker.task>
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
    img_path, label, split = job
    img = cv2.imread(img_path)
    if img is None:
        return None
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    result = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return (label, split, None)
    pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
    sc = max(float(np.linalg.norm(pts[9] - pts[0])), 1e-4)
    return (label, split, [f'{v:.6g}' for v in ((pts - pts[0]) / sc).flatten()])


def find_split(root, name):
    hits = [p for p in root.rglob(name) if p.is_dir()]
    return hits[0] if hits else None


if __name__ == '__main__':
    data_dir, out_csv, model_path = (Path(a) for a in sys.argv[1:4])
    jobs = []
    for split_name, folder in (('train', 'Train_Nums'), ('test', 'Test_Nums')):
        split_dir = find_split(data_dir, folder)
        if split_dir is None:
            print(f'  {folder} not found, skipping')
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if not (class_dir.is_dir() and class_dir.name.isdigit()):
                print(f'  skipping folder: {class_dir.name}')
                continue
            imgs = sorted(class_dir.glob('*.png')) + sorted(class_dir.glob('*.jpg'))
            jobs += [(str(p), class_dir.name, split_name) for p in imgs]
    print(f'{len(jobs)} images to process', flush=True)

    start, done = time.time(), 0
    found, missed = {}, {}
    workers = max(1, (os.cpu_count() or 2) - 2)
    header = [f'{ax}{i}' for i in range(21) for ax in ['x', 'y', 'z']] + ['label', 'split']
    with open(out_csv, 'w', newline='') as f, Pool(workers, init_worker, (str(model_path),)) as pool:
        writer = csv.writer(f)
        writer.writerow(header)
        for res in pool.imap(process, jobs, chunksize=16):
            done += 1
            if res is None:
                continue
            label, split, vec = res
            key = (split, label)
            if vec is None:
                missed[key] = missed.get(key, 0) + 1
            else:
                writer.writerow(vec + [label, split])
                found[key] = found.get(key, 0) + 1
            if done % 1000 == 0:
                print(f'  {done}/{len(jobs)} images, {time.time() - start:.0f}s', flush=True)

    for key in sorted(set(found) | set(missed), key=lambda k: (k[0], int(k[1]))):
        print(f'  {key[0]:5s} {key[1]:>2s}: {found.get(key, 0):4d} hands found, {missed.get(key, 0):4d} missed')
    print(f'\nDone in {(time.time() - start) / 60:.1f} min')
