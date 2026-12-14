"""
Step 9 — Evaluate a trained YOLO model on the TEST images
=========================================================
Prints and saves:
  * YOLO metrics: mAP50, mAP50-95, precision, recall (+ confusion matrix image)
  * simple accuracy: is the top prediction the right letter?
  * mean / median / mode of the per-letter scores and of the confidences
  * the letters the model gets wrong most often

Run (inside the YOLO environment):
  .venv-yolo\\Scripts\\python scripts/9_evaluate_yolo.py detect
  .venv-yolo\\Scripts\\python scripts/9_evaluate_yolo.py pose
  .venv-yolo\\Scripts\\python scripts/9_evaluate_yolo.py detect path\\to\\best.pt
"""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median, mode

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
task = sys.argv[1] if len(sys.argv) > 1 else 'detect'
weights = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'runs_yolo' / task / 'weights' / 'best.pt'
data_yaml = ROOT / 'yolo_data' / task / 'data.yaml'
out_dir = ROOT / 'runs_yolo' / f'{task}_test'

model = YOLO(str(weights))
r2 = lambda v: round(float(v), 4)

# ---------- 1. official YOLO metrics on the test split ----------
metrics = model.val(data=str(data_yaml), split='test', imgsz=320, plots=True,
                    project=str(out_dir.parent), name=out_dir.name, exist_ok=True, verbose=False)
m = metrics.pose if task == 'pose' else metrics.box
report = {
    'model': str(weights),
    'mAP50': r2(m.map50), 'mAP50-95': r2(m.map),
    'precision': r2(m.mp), 'recall': r2(m.mr),
}
if task == 'pose':
    report['box_mAP50'] = r2(metrics.box.map50)

# ---------- 2. per-letter scores + simple accuracy (detect only) ----------
if task == 'detect':
    names = model.names
    per_letter_ap = {names[int(c)]: r2(ap) for c, ap in zip(m.ap_class_index, m.ap50)}

    images = sorted(p for p in (ROOT / 'yolo_data/detect/images/test').iterdir()
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    correct, confidences, mistakes = Counter(), [], Counter()
    totals = Counter()
    src_total, src_correct = Counter(), Counter()     # accuracy per dataset (d1, d2, rf, ...)
    for img, res in zip(images, model.predict([str(p) for p in images], imgsz=320,
                                              stream=True, verbose=False)):
        label_text = (img.parent.parent.parent / 'labels/test' / (img.stem + '.txt')).read_text().split()
        if not label_text:
            continue                                         # background image, no letter
        true = names[int(label_text[0])]
        totals[true] += 1
        src = img.name.split('_')[0]
        src_total[src] += 1
        if len(res.boxes) == 0:
            mistakes[f'{true} -> (nothing)'] += 1
            continue
        best = int(res.boxes.conf.argmax())
        pred = names[int(res.boxes.cls[best])]
        confidences.append(float(res.boxes.conf[best]))
        if pred == true:
            correct[true] += 1
            src_correct[src] += 1
        else:
            mistakes[f'{true} -> {pred}'] += 1

    per_letter_acc = {l: r2(correct[l] / totals[l]) for l in sorted(totals)}
    ap_values = list(per_letter_ap.values())
    acc_values = list(per_letter_acc.values())
    report.update({
        'accuracy': r2(sum(correct.values()) / sum(totals.values())),
        'per_letter_AP50': {'mean': r2(mean(ap_values)), 'median': r2(median(ap_values)),
                            'mode': r2(mode([round(v, 2) for v in ap_values]))},
        'per_letter_accuracy': {'mean': r2(mean(acc_values)), 'median': r2(median(acc_values)),
                                'mode': r2(mode([round(v, 2) for v in acc_values]))},
        'confidence': {'mean': r2(mean(confidences)), 'median': r2(median(confidences)),
                       'mode': r2(mode([round(c, 2) for c in confidences]))},
        'accuracy_per_dataset': {s: f'{src_correct[s] / src_total[s]:.1%} of {src_total[s]}' for s in sorted(src_total)},
        'worst_5_letters': sorted(per_letter_acc, key=per_letter_acc.get)[:5],
        'most_common_mistakes': mistakes.most_common(8),
        'letters': {l: {'AP50': per_letter_ap.get(l), 'accuracy': per_letter_acc[l], 'test_images': totals[l]}
                    for l in sorted(totals)},
    })

# ---------- 3. print + save ----------
print('\n================ RESULTS ================')
for k, v in report.items():
    if k != 'letters':
        print(f'{k:22s}: {v}')
if 'letters' in report:
    print('\nletter   AP50   accuracy')
    for l, d in report['letters'].items():
        print(f'  {l}     {d["AP50"] or 0:.3f}   {d["accuracy"]:.3f}')

out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / 'report.json').write_text(json.dumps(report, indent=2))
print(f'\nSaved: {out_dir / "report.json"}')
print(f'Confusion matrix and plots: {out_dir}')
