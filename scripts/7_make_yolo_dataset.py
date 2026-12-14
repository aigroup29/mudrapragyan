"""
Step 7 — Build YOLO datasets automatically (no manual annotation)
=================================================================
Instead of drawing 8,000 boxes by hand in LabelImg / Roboflow, this script
runs MediaPipe on each image and turns the 21 hand landmarks into labels:

  yolo_data/detect/  -> box around the hand + letter (A..Z)   for YOLO detect
  yolo_data/pose/    -> box + 21 hand keypoints, class "hand" for YOLO pose

Both use the standard YOLO format, so you can also upload them to Roboflow
to check / fix boxes (Roboflow > Upload > drag the folder in).

It samples SAMPLES_PER_SOURCE images per letter from each of the two
datasets, and splits them 80% train / 10% val / 10% test.
At the end it zips everything to yolo_data.zip for Google Colab.

Run (with the normal Python that has mediapipe, NOT .venv-yolo):
  python -I scripts/7_make_yolo_dataset.py
Time: ~5-10 minutes
"""

import sys
sys.modules['tensorflow'] = None   # mediapipe imports TF optionally; the installed TF/protobuf clash breaks it

import os
import random
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

# ---------------- settings ----------------
ROOT = Path(__file__).resolve().parent.parent
SOURCES = [
    # (name, folder, how to get the letter from a sub-folder name)
    ('d1', ROOT / 'dataset/asl_alphabet_train/asl_alphabet_train', lambda n: n),
    ('d2', ROOT / 'dataset2_download/ASL_Data', lambda n: n.split('-')[0]),
    ('d3', ROOT / 'dataset3_download', lambda n: n),  # Kaggle "ayuraj/asl-dataset" (asl_dataset/a..z, 0..9)
    ('me', ROOT / 'my_webcam_data', lambda n: n),     # your own webcam photos (scripts/11_record_my_data.py)
]
IMAGE_TYPES = ('.jpg', '.jpeg', '.png')


def class_root(folder):
    """Zips often have extra folders (asl_dataset/asl_dataset/a/...). Find the one holding the letter folders."""
    for d in [folder] + sorted(p for p in folder.rglob('*') if p.is_dir()):
        if (d / 'A').is_dir() or (d / 'a').is_dir() or (d / 'A-samples').is_dir():
            return d
    return folder


SOURCES = [(tag, class_root(f), fn) for tag, f, fn in SOURCES if f.exists()]
LANDMARKER = ROOT / 'scripts/hand_landmarker.task'
OUT = ROOT / 'yolo_data'
ROBOFLOW_DIR = ROOT / 'dataset_roboflow_download'   # Roboflow export, format "YOLOv11" (already annotated)
SAMPLES_PER_SOURCE = 250        # per letter per dataset
BACKGROUND_IMAGES = 150         # "nothing" images with no hand (teaches the model to say nothing)
BOX_PADDING = 0.15              # landmarks sit inside the hand, so grow the box a bit
SPLITS = {'train': 0.8, 'val': 0.1, 'test': 0.1}
SEED = 42
# ------------------------------------------

LETTERS = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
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


def find_hand(job):
    """Return (job, 21 (x, y) points in 0..1) or (job, None) if no hand found."""
    import mediapipe as mp
    img = cv2.imread(job['src'])
    if img is None:
        return job, None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return job, None
    return job, [(p.x, p.y) for p in result.hand_landmarks[0]]


def clip(v):
    return min(max(v, 0.0), 1.0)


def hand_box(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    pad = BOX_PADDING * max(w, h)
    x1, y1 = clip(min(xs) - pad), clip(min(ys) - pad)
    x2, y2 = clip(max(xs) + pad), clip(max(ys) + pad)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1   # YOLO: x_center y_center width height


def write_sample(job, points):
    for task in ('detect', 'pose'):
        if task == 'pose' and points is None:
            continue                                   # pose set: only images with a hand
        img_dir = OUT / task / 'images' / job['split']
        lbl_dir = OUT / task / 'labels' / job['split']
        shutil.copy(job['src'], img_dir / job['name'])
        line = ''
        if points is not None:
            box = ' '.join(f'{v:.6f}' for v in hand_box(points))
            if task == 'detect':
                line = f"{LETTERS.index(job['letter'])} {box}\n"
            else:
                kpts = []
                for x, y in points:
                    inside = 0 <= x <= 1 and 0 <= y <= 1
                    kpts += [f'{x:.6f}', f'{y:.6f}', '2'] if inside else ['0', '0', '0']
                line = f"0 {box} {' '.join(kpts)}\n"
        (lbl_dir / (Path(job['name']).stem + '.txt')).write_text(line)


def split_list(items):
    """Shuffle and cut a list into train / val / test."""
    random.shuffle(items)
    n_train = int(len(items) * SPLITS['train'])
    n_val = int(len(items) * SPLITS['val'])
    for i, it in enumerate(items):
        it['split'] = 'train' if i < n_train else 'val' if i < n_train + n_val else 'test'
    return items


def read_names(yaml_file):
    """Read the class names from a Roboflow data.yaml (no extra libraries needed)."""
    text = yaml_file.read_text(encoding='utf-8')
    block = text.split('names:', 1)[1]
    if block.strip().startswith('['):                              # names: ['A', 'B', ...]
        inside = block.split('[', 1)[1].split(']', 1)[0]
        return [n.strip().strip('\'"') for n in inside.split(',') if n.strip()]
    names = []                                                      # names:\n  - A\n  - B   or  0: A
    for line in block.splitlines()[1:]:
        if not line.startswith((' ', '-')):
            break
        names.append(line.split('-', 1)[-1].split(':', 1)[-1].strip().strip('\'"'))
    return names


def import_roboflow():
    """Add a dataset exported from Roboflow in YOLO format (already has boxes): detect set only."""
    yamls = sorted(ROBOFLOW_DIR.rglob('data.yaml')) if ROBOFLOW_DIR.exists() else []
    if not yamls:
        return 0
    root = yamls[0].parent
    names = read_names(yamls[0])
    added = 0
    for rf_split, split in (('train', 'train'), ('valid', 'val'), ('test', 'test')):
        img_dir = root / rf_split / 'images'
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.iterdir()):
            label = root / rf_split / 'labels' / (img.stem + '.txt')
            if img.suffix.lower() not in IMAGE_TYPES or not label.exists():
                continue
            lines = []
            for row in label.read_text().splitlines():
                parts = row.split()
                letter = names[int(parts[0])].strip().upper() if parts else ''
                if letter in LETTERS and len(parts) == 5:
                    lines.append(f'{LETTERS.index(letter)} {" ".join(parts[1:])}\n')
            if not lines:
                continue
            name = f'rf_{img.stem[:40]}'
            shutil.copy(img, OUT / 'detect/images' / split / (name + img.suffix.lower()))
            (OUT / 'detect/labels' / split / (name + '.txt')).write_text(''.join(lines))
            added += 1
    print(f'Roboflow: added {added} images from {root}')
    return added


def write_yaml():
    names = '\n'.join(f'  {i}: {l}' for i, l in enumerate(LETTERS))
    (OUT / 'detect/data.yaml').write_text(
        f'# ASL letters, hand box + letter\ntrain: images/train\nval: images/val\ntest: images/test\n'
        f'names:\n{names}\n')
    (OUT / 'pose/data.yaml').write_text(
        '# hand keypoints (same 21 points as MediaPipe)\ntrain: images/train\nval: images/val\n'
        'test: images/test\nkpt_shape: [21, 3]\n'
        f'flip_idx: {list(range(21))}\nnames:\n  0: hand\n')


if __name__ == '__main__':
    random.seed(SEED)
    if OUT.exists():
        shutil.rmtree(OUT)
    for task in ('detect', 'pose'):
        for split in SPLITS:
            (OUT / task / 'images' / split).mkdir(parents=True)
            (OUT / task / 'labels' / split).mkdir(parents=True)

    jobs = []
    for tag, folder, to_letter in SOURCES:
        for class_dir in sorted(folder.iterdir()):
            letter = to_letter(class_dir.name).upper()
            if not class_dir.is_dir() or letter not in LETTERS:
                continue
            files = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES)
            # take extra in case MediaPipe misses the hand in some
            picked = random.sample(files, min(len(files), int(SAMPLES_PER_SOURCE * 1.5)))
            jobs += [{'src': str(p), 'letter': letter, 'tag': tag,
                      'name': f'{tag}_{letter}_{p.stem}{p.suffix.lower()}'} for p in picked]
    print(f'{len(jobs)} candidate images, running MediaPipe ...', flush=True)

    start = time.time()
    found = {}
    workers = max(1, (os.cpu_count() or 2) - 2)
    with Pool(workers, init_worker, (str(LANDMARKER),)) as pool:
        for job, points in pool.imap(find_hand, jobs, chunksize=16):
            if points is not None:
                found.setdefault((job['tag'], job['letter']), []).append((job, points))

    total = 0
    for key in sorted(found):
        group = found[key][:SAMPLES_PER_SOURCE]
        split_list([job for job, _ in group])
        for job, points in group:
            write_sample(job, points)
        total += len(group)

    bg_dir = SOURCES[0][1] / 'nothing'
    if bg_dir.exists():
        bg = [{'src': str(p), 'name': f'bg_{p.stem}.jpg'}
              for p in random.sample(sorted(bg_dir.glob('*.jpg')), BACKGROUND_IMAGES)]
        for job in split_list(bg):
            write_sample(job, None)

    import_roboflow()
    write_yaml()
    print('\nImages per letter:')
    print('  ' + '  '.join(f'{l}:{sum(len(found.get((t, l), [])[:SAMPLES_PER_SOURCE]) for t, _, _ in SOURCES)}'
                           for l in LETTERS))
    for task in ('detect', 'pose'):
        counts = {s: len(list((OUT / task / 'images' / s).iterdir())) for s in SPLITS}
        print(f'{task:6s}: {counts}')

    shutil.make_archive(str(ROOT / 'yolo_data'), 'zip', OUT)
    print(f'\nDone in {(time.time() - start) / 60:.1f} min: {total} labelled hands. '
          f'Zipped to yolo_data.zip (upload this to Colab).')
