"""
Step 11 — Record your own training photos from the webcam
=========================================================
The downloaded datasets are close-up photos in other people's rooms.
Adding photos from YOUR webcam, YOUR lighting and YOUR hands is the
biggest accuracy boost for the live demo.

How to use:
  1. Press a letter key (a..z) and hold that sign.
  2. After a 2-second countdown it saves PHOTOS_PER_LETTER photos.
     While it records, move your hand a little: closer, further, left,
     right, slightly turned. Variety is what helps the model.
  3. Do every letter (ideally twice: different lighting / position / person).
  4. Press ESC to quit.

Photos go to my_webcam_data/<LETTER>/. Then:
  python -I scripts/7_make_yolo_dataset.py        (labels them automatically)
  -> upload the new yolo_data.zip to Colab and train again.

Run (inside the YOLO environment):
  .venv-yolo\\Scripts\\python scripts/11_record_my_data.py
"""

import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'my_webcam_data'
PHOTOS_PER_LETTER = 60
SAVE_EVERY = 3            # save every 3rd frame, so photos are not all identical
COUNTDOWN = 2.0           # seconds to get your hand ready

cap = cv2.VideoCapture(0)
letter, saved, frame_no, start = None, 0, 0, 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        print('Could not read the webcam')
        break
    frame = cv2.flip(frame, 1)
    show = frame.copy()

    if letter:
        wait = COUNTDOWN - (time.time() - start)
        if wait > 0:
            msg = f'{letter}: get ready... {wait:.1f}'
        else:
            frame_no += 1
            if frame_no % SAVE_EVERY == 0:
                folder = OUT / letter
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f'{letter}_{int(time.time() * 1000)}.jpg'), frame)
                saved += 1
            msg = f'{letter}: recording {saved}/{PHOTOS_PER_LETTER}  - move your hand a little'
            if saved >= PHOTOS_PER_LETTER:
                print(f'{letter}: saved {saved} photos (total now {len(list((OUT / letter).glob("*.jpg")))})')
                letter = None
        cv2.putText(show, msg, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    else:
        cv2.putText(show, 'Press a letter key to record it, ESC to quit', (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 150, 0), 2)
        done = sorted(p.name for p in OUT.iterdir()) if OUT.exists() else []
        cv2.putText(show, 'done: ' + ' '.join(done), (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 100, 0), 2)

    cv2.imshow('Record my data', show)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:                                   # ESC
        break
    if letter is None and ord('a') <= key <= ord('z'):
        letter, saved, frame_no, start = chr(key).upper(), 0, 0, time.time()

cap.release()
cv2.destroyAllWindows()
