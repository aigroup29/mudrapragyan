"""
Step 6 — Train the numbers model (1–10) and export it for the browser
=====================================================================
Reads landmarks_numbers.csv (from step 5), trains on the 'train' rows with the
same augmentation as the letter model, tests on the dataset's own 'test' rows,
and writes model/model_weights_numbers.json (same format as the letters model).

Numbers get their own model because several ASL numbers share a handshape with
letters (0/O, 2/V, 6/W, 9/F); the website switches between the two models.

Run:  python scripts/6_train_numbers_model.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / 'landmarks_numbers.csv'
OUT = ROOT / 'model' / 'model_weights_numbers.json'
RNG = np.random.default_rng(42)


def augment(X, copies=1):
    out = []
    for _ in range(copies):
        P = X.reshape(-1, 21, 3).copy()
        n = len(P)
        mirror = RNG.random(n) < 0.5
        P[mirror, :, 0] *= -1
        ang = np.radians(RNG.uniform(-15, 15, n))
        c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
        x, y = P[:, :, 0].copy(), P[:, :, 1].copy()
        P[:, :, 0] = (x * c - y * s) * RNG.uniform(0.9, 1.1, (n, 1))
        P[:, :, 1] = (x * s + y * c) * RNG.uniform(0.9, 1.1, (n, 1))
        P += RNG.normal(0, 0.03, P.shape).astype(np.float32)
        P -= P[:, :1, :]
        P /= np.maximum(np.linalg.norm(P[:, 9, :], axis=1), 1e-4)[:, None, None]
        out.append(P.reshape(n, -1))
    return np.vstack(out)


df = pd.read_csv(CSV)
df['label'] = df['label'].astype(str)
tr, te = df[df.split == 'train'], df[df.split == 'test']
feat = [c for c in df.columns if c not in ('label', 'split')]
print(f'Train rows: {len(tr)}   Test rows: {len(te)}')
print('Rows per number (train):', tr.label.value_counts().sort_index(key=lambda s: s.astype(int)).to_dict())

# order labels numerically: 1, 2, …, 10
le = LabelEncoder().fit(sorted(df.label.unique(), key=int))
le.classes_ = np.array(sorted(le.classes_, key=int))

Xtr, ytr = tr[feat].values.astype(np.float32), le.transform(tr.label)
Xte, yte = te[feat].values.astype(np.float32), le.transform(te.label)

COPIES = 3   # smaller dataset, so more augmented copies
Xa = np.vstack([Xtr, augment(Xtr, COPIES)])
ya = np.concatenate([ytr] * (COPIES + 1))
scaler = StandardScaler().fit(Xa)
clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', alpha=1e-4,
                    max_iter=300, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=15, random_state=42).fit(scaler.transform(Xa), ya)

pred = clf.predict(scaler.transform(Xte))
acc = (pred == yte).mean() * 100
acc_m = (clf.predict(scaler.transform(augment(Xte, 1))) == yte).mean() * 100
print(f'\nTest accuracy: {acc:.1f}%   mirrored/rotated test (left-hand check): {acc_m:.1f}%')
print('Per number: ' + '  '.join(f'{lab}:{(pred[yte == k] == k).mean() * 100:.0f}'
                                 for k, lab in enumerate(le.classes_) if (yte == k).any()))

OUT.write_text(json.dumps({
    'labels': list(le.classes_),
    'scaler_mean': scaler.mean_.tolist(),
    'scaler_std': scaler.scale_.tolist(),
    'coefs': [w.tolist() for w in clf.coefs_],
    'intercepts': [b.tolist() for b in clf.intercepts_],
    'activation': 'relu',
}))
report = ROOT / 'model' / 'training_report.json'
r = json.loads(report.read_text()) if report.exists() else {}
r.update({'numbers_test': round(acc, 1), 'numbers_test_mirrored': round(acc_m, 1)})
report.write_text(json.dumps(r, indent=2))
print(f'Saved {OUT.relative_to(ROOT)}')
