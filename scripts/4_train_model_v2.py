"""
Step 4 — Train on both datasets and export weights for the browser
==================================================================
Combines landmarks.csv (Kaggle "ASL Alphabet", signer 1) and landmarks_v2.csv
(Kaggle "American Sign Language Dataset", signer 2), adds augmentation, and
exports model/model_weights.json in the same format the website already reads.

Augmentation (applied to copies of the training rows):
  • mirror left↔right, so left-handed signers are recognised too
  • rotate ±15° and stretch width/height ±10%, for camera angle and lens differences
  • small random noise on every point, for landmark jitter

Run:  python scripts/4_train_model_v2.py
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV_1 = ROOT / 'landmarks.csv'
CSV_2 = ROOT / 'landmarks_v2.csv'
MODEL_OUT = ROOT / 'model' / 'model_weights.json'
BACKUP = ROOT / 'model' / 'model_weights_v1_backup.json'
QUICK = '--quick' in sys.argv          # fewer epochs, for testing the script
RNG = np.random.default_rng(42)


def load(path):
    df = pd.read_csv(path)
    return df.drop(columns='label').values.astype(np.float32), df['label'].values


def augment(X, copies=1):
    """Return `copies` randomly mirrored/rotated/stretched/noisy versions of X."""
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
        # re-normalise exactly like the browser: wrist at origin, wrist→middle knuckle = 1
        P -= P[:, :1, :]
        P /= np.maximum(np.linalg.norm(P[:, 9, :], axis=1), 1e-4)[:, None, None]
        out.append(P.reshape(n, -1))
    return np.vstack(out)


def make_clf(max_iter=200):
    return MLPClassifier(hidden_layer_sizes=(256, 256, 128), activation='relu',
                         alpha=1e-4, max_iter=20 if QUICK else max_iter,
                         early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=12, random_state=42, verbose=False)


def fit(X, y, aug_copies=1):
    Xa = np.vstack([X, augment(X, aug_copies)]) if aug_copies else X
    ya = np.concatenate([y] * (aug_copies + 1)) if aug_copies else y
    scaler = StandardScaler().fit(Xa)
    clf = make_clf().fit(scaler.transform(Xa), ya)
    return scaler, clf


def acc(scaler, clf, X, y, mask=None):
    if mask is not None:
        X, y = X[mask], y[mask]
    return (clf.predict(scaler.transform(X)) == y).mean() * 100


def old_model_predict(path, X):
    m = json.loads(Path(path).read_text())
    h = (X - np.array(m['scaler_mean'])) / np.array(m['scaler_std'])
    for i, (W, b) in enumerate(zip(m['coefs'], m['intercepts'])):
        h = h @ np.array(W) + np.array(b)
        if i < len(m['coefs']) - 1:
            h = np.maximum(h, 0)
    return np.array(m['labels'])[h.argmax(1)]


# ── Load ───────────────────────────────────────────────────────────────────────
X1, y1 = load(CSV_1)
X2, y2 = load(CSV_2)
print(f'Signer 1 (landmarks.csv):    {len(X1):6d} rows, {len(set(y1))} classes')
print(f'Signer 2 (landmarks_v2.csv): {len(X2):6d} rows, {len(set(y2))} classes\n')

le = LabelEncoder().fit(np.concatenate([y1, y2]))
e1, e2 = le.transform(y1), le.transform(y2)
letters_only = ~np.isin(e1, le.transform(['space']))  # signer 2 has no 'space'

# ── Baseline: the current website model on the new signer ──────────────────────
old_path = BACKUP if BACKUP.exists() else MODEL_OUT
pred = old_model_predict(old_path, X2)
base = (pred == y2).mean() * 100
print(f'[Baseline] current model on signer 2 (never seen): {base:.1f}%')

# ── Generalisation to an unseen signer ─────────────────────────────────────────
print('\n[Unseen signer] train on one signer, test on the other')
s, c = fit(X1, e1, aug_copies=1)
cross_12 = acc(s, c, X2, e2)
print(f'  train signer 1 → test signer 2: {cross_12:.1f}%')
s, c = fit(X2, e2, aug_copies=1)
cross_21 = acc(s, c, X1[letters_only], e1[letters_only])
print(f'  train signer 2 → test signer 1: {cross_21:.1f}%')

# ── Final model: both signers, 10% of each held out for testing ────────────────
X1tr, X1te, e1tr, e1te = train_test_split(X1, e1, test_size=0.1, random_state=42, stratify=e1)
X2tr, X2te, e2tr, e2te = train_test_split(X2, e2, test_size=0.1, random_state=42, stratify=e2)
# signer 2 has ~40% as many rows, so repeat it to give both signers similar weight
Xtr = np.vstack([X1tr, X2tr, X2tr])
etr = np.concatenate([e1tr, e2tr, e2tr])
print('\n[Final] training on both signers ...')
scaler, clf = fit(Xtr, etr, aug_copies=1)
a1, a2 = acc(scaler, clf, X1te, e1te), acc(scaler, clf, X2te, e2te)
mirrored = augment(X2te, 1)
a_m = acc(scaler, clf, mirrored, e2te)
print(f'  held-out signer 1: {a1:.1f}%   held-out signer 2: {a2:.1f}%   '
      f'signer 2 mirrored/rotated (left-hand test): {a_m:.1f}%')

print('\n  Per-letter accuracy on held-out signer 2:')
p2 = clf.predict(scaler.transform(X2te))
row = []
for k, lab in enumerate(le.classes_):
    m = e2te == k
    if m.any():
        row.append(f'{lab}:{(p2[m] == k).mean() * 100:3.0f}')
print('  ' + '  '.join(row))

if QUICK:
    print('\n--quick run: not exporting.')
    sys.exit()

# ── Export (same format the website reads) ─────────────────────────────────────
if not BACKUP.exists() and MODEL_OUT.exists():
    shutil.copy(MODEL_OUT, BACKUP)
    print(f'\nOld model backed up to {BACKUP.name}')
export = {
    'labels': list(le.classes_),
    'scaler_mean': scaler.mean_.tolist(),
    'scaler_std': scaler.scale_.tolist(),
    'coefs': [w.tolist() for w in clf.coefs_],
    'intercepts': [b.tolist() for b in clf.intercepts_],
    'activation': 'relu',
}
MODEL_OUT.write_text(json.dumps(export))
print(f'Saved {MODEL_OUT.relative_to(ROOT)}')

summary = {
    'baseline_old_model_on_signer2': round(base, 1),
    'unseen_signer_train1_test2': round(cross_12, 1),
    'unseen_signer_train2_test1': round(cross_21, 1),
    'final_heldout_signer1': round(a1, 1),
    'final_heldout_signer2': round(a2, 1),
    'final_signer2_mirrored': round(a_m, 1),
}
(ROOT / 'model' / 'training_report.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
