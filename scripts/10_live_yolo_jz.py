"""
Step 10 — Live demo: YOLO letters + J / Z motion detection
==========================================================
J and Z are the only letters that MOVE, so one photo is not enough.
This script uses two models on every webcam frame:

  detect model -> letter for the still hand shape (A..Z)
  pose model   -> 21 hand keypoints; we remember where the fingertips
                  were over the last ~1 second and look at the path:

  J : pinky up (other fingers folded), pinky tip moves DOWN then hooks sideways
  Z : index up (other fingers folded), index tip zig-zags: across, back diagonally, across

Keys while running:
  q            quit
  j / z / o    save the last second of fingertip movement as a J / Z / other
               example in motion_data.csv  (data to train a motion model later)

Run (inside the YOLO environment):
  .venv-yolo\\Scripts\\python scripts/10_live_yolo_jz.py            (webcam)
  .venv-yolo\\Scripts\\python scripts/10_live_yolo_jz.py my_video.mp4
"""

import csv
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- settings ----------------
ROOT = Path(__file__).resolve().parent.parent
DETECT_MODEL = ROOT / 'runs_yolo/detect/weights/best.pt'
POSE_MODEL = ROOT / 'runs_yolo/pose/weights/best.pt'
HISTORY = 30                  # frames to remember (~1 second at 30 fps)
MIN_MOVE = 0.6                # fingertip must travel > 0.6 x hand size to count as motion
MOTION_DATA = ROOT / 'motion_data.csv'
SMOOTH_FRAMES = 10            # show the letter seen most often in the last 10 frames
CROP_ZOOM = 1.6               # crop = hand box x 1.6, so the hand fills the crop like in training
# ------------------------------------------

WRIST, INDEX_PIP, INDEX_TIP, PINKY_PIP, PINKY_TIP = 0, 6, 8, 18, 20
FINGERS = [(6, 8), (10, 12), (14, 16), (18, 20)]   # (middle joint, tip) for index, middle, ring, pinky


def finger_up(kp, pip, tip):
    """A finger is 'up' if its tip is further from the wrist than its middle joint."""
    return np.linalg.norm(kp[tip] - kp[WRIST]) > np.linalg.norm(kp[pip] - kp[WRIST]) * 1.1


def hand_shape(kp):
    up = [finger_up(kp, p, t) for p, t in FINGERS]
    if up == [False, False, False, True]:
        return 'pinky'        # I / J shape
    if up == [True, False, False, False]:
        return 'index'        # D / Z shape
    return 'other'


def direction_changes(values, min_step):
    """Count how many times a 1-D path turns around (ignoring tiny wiggles)."""
    changes, last_dir, anchor = 0, 0, values[0]
    for v in values[1:]:
        if abs(v - anchor) < min_step:
            continue
        d = 1 if v > anchor else -1
        if last_dir and d != last_dir:
            changes += 1
        last_dir, anchor = d, v
    return changes


def classify_motion(path, shape):
    """path: Nx2 fingertip positions divided by hand size. Returns 'J', 'Z' or None."""
    if len(path) < 10:
        return None
    path = np.array(path)
    travel = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    if travel < MIN_MOVE:
        return None
    xs, ys = path[:, 0], path[:, 1]
    width, height = xs.max() - xs.min(), ys.max() - ys.min()

    if shape == 'index':
        # Z: across, diagonal back, across -> x turns around twice, ends lower than it started
        if direction_changes(xs, 0.15) >= 2 and ys[-1] - ys[0] > 0.2 and width > 0.3:
            return 'Z'
    if shape == 'pinky':
        # J: goes down, then hooks sideways at the bottom
        lowest = int(np.argmax(ys))
        went_down = ys[lowest] - ys[0] > 0.25
        hook = np.ptp(xs[lowest:]) > 0.15
        no_zigzag = direction_changes(xs, 0.15) <= 1
        if went_down and no_zigzag and (hook or width > 0.25) and height > 0.25:
            return 'J'
    return None


def crop_hand(frame, box):
    """Square crop around the hand box. Returns the crop and its top-left corner in the frame."""
    x1, y1, x2, y2 = box
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * CROP_ZOOM / 2
    h, w = frame.shape[:2]
    a, b = int(max(cx - half, 0)), int(max(cy - half, 0))
    c, d = int(min(cx + half, w)), int(min(cy + half, h))
    return frame[b:d, a:c], (a, b)


def save_example(label, index_path, pinky_path):
    new = not MOTION_DATA.exists()
    with open(MOTION_DATA, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['label'] + [f'{f}{a}{i}' for i in range(HISTORY) for f in ('index_', 'pinky_') for a in 'xy'])
        row = []
        for i in range(HISTORY):
            for p in (index_path, pinky_path):
                row += list(p[i]) if i < len(p) else [0, 0]
        w.writerow([label] + [f'{v:.4f}' for v in row])
    print(f'saved a "{label}" example to {MOTION_DATA.name}')


def main():
    detect = YOLO(str(DETECT_MODEL))
    pose = YOLO(str(POSE_MODEL))
    cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)

    index_path, pinky_path = deque(maxlen=HISTORY), deque(maxlen=HISTORY)   # fingertip pixels
    sizes = deque(maxlen=HISTORY)                                            # hand size in pixels
    shapes = deque(maxlen=HISTORY)
    shown, shown_for = '', 0
    recent = deque(maxlen=SMOOTH_FRAMES)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if len(sys.argv) <= 1:
            frame = cv2.flip(frame, 1)       # mirror the webcam like a selfie

        # 1) find the hand (pose model, full frame)
        res = pose.predict(frame, imgsz=640, conf=0.4, verbose=False)[0]
        hand_found = res.keypoints is not None and len(res.boxes) > 0

        # 2) read the letter from a close-up crop of the hand (like the training photos)
        letter, conf = '', 0.0
        if hand_found:
            crop, (ox, oy) = crop_hand(frame, res.boxes.xyxy[0].tolist())
            det = detect.predict(crop, imgsz=320, conf=0.3, verbose=False)[0]
        else:
            crop, (ox, oy) = frame, (0, 0)
            det = detect.predict(frame, imgsz=640, conf=0.4, verbose=False)[0]
        if len(det.boxes):
            best = int(det.boxes.conf.argmax())
            letter, conf = det.names[int(det.boxes.cls[best])], float(det.boxes.conf[best])
            x1, y1, x2, y2 = map(int, det.boxes.xyxy[best])
            cv2.rectangle(frame, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), (0, 200, 0), 2)

        # 3) smooth: show the most common (mode) letter of the last few frames
        recent.append(letter)
        stable = max(set(recent), key=recent.count)
        if not stable or recent.count(stable) < SMOOTH_FRAMES * 0.6:
            stable = ''

        if hand_found:
            kp = res.keypoints.xy[0].cpu().numpy()
            size = max(float(np.linalg.norm(kp[9] - kp[WRIST])), 1.0)   # wrist -> middle knuckle = hand size
            if index_path and np.linalg.norm(kp[INDEX_TIP] - index_path[-1]) > 1.5 * size:
                index_path.clear(), pinky_path.clear(), sizes.clear(), shapes.clear()   # tracking jumped: start over
            index_path.append(kp[INDEX_TIP])
            pinky_path.append(kp[PINKY_TIP])
            sizes.append(size)
            shapes.append(hand_shape(kp))
            for x, y in kp.astype(int):
                cv2.circle(frame, (x, y), 3, (255, 120, 0), -1)
            for pts, col in ((index_path, (0, 255, 255)), (pinky_path, (255, 0, 255))):
                trail = np.array(pts).astype(np.int32)
                cv2.polylines(frame, [trail], False, col, 2)

            shape = max(set(shapes), key=shapes.count)               # the most common (mode) shape lately
            steady_size = float(np.median(sizes))                     # one hand size for the whole path
            path = np.array(index_path if shape == 'index' else pinky_path) / steady_size
            motion = classify_motion(path, shape)
            if motion:
                shown, shown_for = motion, 30                        # keep J / Z on screen for a second
                index_path.clear(), pinky_path.clear(), sizes.clear(), shapes.clear()

        if shown_for > 0:
            text, shown_for = f'{shown}  (motion)', shown_for - 1
        else:
            text = f'{stable}  ({letter} {conf:.0%})' if stable else (f'? ({letter} {conf:.0%})' if letter else 'no hand')
        cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.imshow('MudraPragyan YOLO  (q = quit, j/z/o = save motion example)', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key in (ord('j'), ord('z'), ord('o')) and len(index_path) > 5:
            steady_size = float(np.median(sizes))
            save_example(chr(key).upper(), list(np.array(index_path) / steady_size),
                         list(np.array(pinky_path) / steady_size))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
