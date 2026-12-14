"""
Step 12 — Hand landmarks from the J / Z motion videos
=====================================================
Runs MediaPipe (the same hand tracker the website uses) on every frame of
every video in the SignAlphaSet "ASL_dynamic" dataset (Mendeley Data,
CC BY 4.0, Garg et al., Bharati Vidyapeeth Pune) and saves the 21 hand
points per frame to motion_landmarks.json.

That file is used by 13_test_motion.py to measure how well J and Z are
detected (and how often they fire by mistake on the other signs).

Run (normal Python with mediapipe):
  python -I scripts/12_extract_motion_landmarks.py
Time: ~5-10 minutes
"""

import sys
sys.modules['tensorflow'] = None   # mediapipe imports TF optionally; the installed TF/protobuf clash breaks it

import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = ROOT / 'dataset_motion_download' / 'ASL_dynamic'
LANDMARKER = ROOT / 'scripts' / 'hand_landmarker.task'
OUT = ROOT / 'motion_landmarks.json'


def process(video):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    detector = mp_vision.HandLandmarker.create_from_options(mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(LANDMARKER)),
        running_mode=mp_vision.RunningMode.VIDEO,      # tracks the hand from frame to frame, like the website
        num_hands=1,
        min_hand_detection_confidence=0.7,             # same settings as index.html
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    ))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
        frames.append([[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in res.hand_landmarks[0]]
                      if res.hand_landmarks else None)
        i += 1
    detector.close()
    return video.stem, {'label': video.parent.name, 'fps': fps, 'width': w, 'height': h, 'frames': frames}


if __name__ == '__main__':
    videos = sorted(VIDEOS.glob('*/*.avi'))
    print(f'{len(videos)} videos', flush=True)
    start, data = time.time(), {}
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for n, (name, clip) in enumerate(pool.imap_unordered(process, videos), 1):
            data[name] = clip
            if n % 25 == 0:
                print(f'  {n}/{len(videos)}  {time.time() - start:.0f}s', flush=True)
    OUT.write_text(json.dumps(data))
    found = sum(f is not None for c in data.values() for f in c['frames'])
    total = sum(len(c['frames']) for c in data.values())
    print(f'Done: hand found in {found}/{total} frames -> {OUT.name} ({(time.time() - start) / 60:.1f} min)')
