"""
Step 14 — Hand-shape ranges for the Learning Tool
=================================================
The Learning Tool tells you how to fix a sign ("straighten your index finger",
"touch your thumb to your index finger", ...). To know what "right" looks like,
this script measures a few easy-to-explain hand features on every labelled
sample in the landmark CSVs and saves, for each letter, the range most real
signers fall in (10th, 50th and 90th percentile).

Features (all work for left and right hands, and near or far from the camera):
  curl_index .. curl_pinky : how bent each finger is (degrees, 0 = straight)
  thumb_out                : thumb tip to index knuckle (hand sizes)
  pinch                    : thumb tip to index tip   (hand sizes)
  spread                   : index tip to middle tip  (hand sizes)
  hand_up                  : wrist -> middle knuckle direction, 1 = up, 0 = sideways, -1 = down
  index_up                 : index knuckle -> tip direction,   1 = up, 0 = sideways, -1 = down

index.html (LEARNING TOOL section) computes exactly the same features.

Run:  python -I scripts/14_make_learning_stats.py landmarks.csv landmarks_v2.csv
Writes learn-data.js next to index.html and prints a self-check.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ['curl_index', 'curl_middle', 'curl_ring', 'curl_pinky',
            'thumb_out', 'pinch', 'spread', 'hand_up', 'index_up']
# Smallest gap (outside the range) that counts as a real mistake, per feature
MARGIN = {'curl_index': 15, 'curl_middle': 15, 'curl_ring': 15, 'curl_pinky': 15,
          'thumb_out': 0.08, 'pinch': 0.08, 'spread': 0.08, 'hand_up': 0.15, 'index_up': 0.15}


def bend(a, b, c):
    """Angle (degrees) the path a -> b -> c turns at b. 0 = straight line."""
    u, v = b - a, c - b
    cos = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def up(a, b):
    """How much a -> b points up in the image (y grows downward): 1 up, -1 down."""
    d = b[:, :2] - a[:, :2]
    return -d[:, 1] / np.maximum(np.linalg.norm(d, axis=-1), 1e-6)


def features(p):
    """p: (n, 21, 3) landmarks, wrist at 0, scaled to wrist->middle-knuckle = 1."""
    f = {}
    for name, (m, q, d, t) in zip(['index', 'middle', 'ring', 'pinky'],
                                  [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]):
        f['curl_' + name] = bend(p[:, 0], p[:, m], p[:, q]) + bend(p[:, m], p[:, q], p[:, d]) + bend(p[:, q], p[:, d], p[:, t])
    dist = lambda i, j: np.linalg.norm(p[:, i] - p[:, j], axis=-1)
    f['thumb_out'] = dist(4, 5)
    f['pinch'] = dist(4, 8)
    f['spread'] = dist(8, 12)
    f['hand_up'] = up(p[:, 0], p[:, 9])
    f['index_up'] = up(p[:, 5], p[:, 8])
    return f


def main():
    frames = [pd.read_csv(path) for path in sys.argv[1:]]
    df = pd.concat(frames, ignore_index=True)
    df = df[df['label'].astype(str).str.fullmatch('[A-Z]')]
    p = df[[f'{ax}{i}' for i in range(21) for ax in 'xyz']].to_numpy(np.float32).reshape(-1, 21, 3)
    # same normalisation as landmarksToVector() in index.html
    p = p - p[:, :1]
    p = p / np.maximum(np.linalg.norm(p[:, 9], axis=-1), 1e-4)[:, None, None]
    feats = pd.DataFrame(features(p))
    feats['label'] = df['label'].to_numpy()

    stats = {}
    for letter, g in feats.groupby('label'):
        stats[letter] = {k: [round(float(v), 3) for v in np.percentile(g[k], [10, 50, 90])] for k in FEATURES}

    # Self-check: how often does a sample of letter X get no tips against X (want high),
    # and at least one tip against a different letter Y (want high)?
    def flags(row, s):
        return sum(1 for k in FEATURES
                   if row[k] < s[k][0] - MARGIN[k] or row[k] > s[k][2] + MARGIN[k])
    sample = pd.concat(g.sample(min(len(g), 150), random_state=0) for _, g in feats.groupby('label'))
    own = np.mean([flags(r, stats[r['label']]) == 0 for _, r in sample.iterrows()])
    other = np.mean([flags(r, stats[o]) > 0 for _, r in sample.iterrows() for o in stats if o != r['label']])
    print(f'{len(feats)} samples, {len(stats)} letters')
    print(f'correct sign gets no tips:        {own:.1%}')
    print(f'wrong sign gets at least one tip: {other:.1%}')

    out = Path(__file__).resolve().parent.parent / 'learn-data.js'
    out.write_text('// Made by scripts/14_make_learning_stats.py: per letter, [10th, 50th, 90th] percentile of each\n'
                   '// hand feature over real signers. Used by the Learning Tool in index.html.\n'
                   'window.LEARN_STATS = ' + json.dumps({'margin': MARGIN, 'letters': stats}, separators=(',', ':')) + ';\n',
                   encoding='utf-8')
    print('wrote', out)


if __name__ == '__main__':
    main()
