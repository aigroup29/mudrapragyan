"""
Step 13 — Test the website's J / Z motion detection on real videos
==================================================================
Takes the hand points from 12_extract_motion_landmarks.py and runs them
through the REAL JavaScript from index.html (letter model -> geometric
fixes -> J/Z state machine -> "hold to type"), frame by frame, exactly
like the website does with a webcam.

For every video it records what letters got TYPED, then reports:
  * J videos: how many typed a J        (recall, higher = better)
  * Z videos: how many typed a Z        (recall, higher = better)
  * the other 28 signs: how many typed a J or Z by mistake (false alarms, lower = better)

Each video is tested twice: as recorded, and mirrored (like a left-handed signer).

Run (YOLO environment, needs: pip install quickjs):
  .venv-yolo\\Scripts\\python scripts/13_test_motion.py                 (tests index.html)
  .venv-yolo\\Scripts\\python scripts/13_test_motion.py old_index.html  (tests another copy)
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import quickjs

ROOT = Path(__file__).resolve().parent.parent
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
HTML = Path(ARGS[0]) if ARGS else ROOT / 'index.html'
LANDMARKS = ROOT / 'motion_landmarks.json'
MODEL = json.loads((ROOT / 'model' / 'model_weights.json').read_text())

FUNCTIONS = ['geometricFix', 'updateJZ', 'isJShape', 'isZShape', 'onHandResults',
             'frameAspect', 'landmarksToVector', 'updateLetter']
STATE = ['jzState', 'jzTimer', 'jzFlicker', 'frameHistory', 'sentence', 'lastLetter',
         'holdFrames', 'cooldown', 'HOLD_NEEDED', 'debugVisible', 'testActive', 'testBuffer', 'MODE']


def js_block(src, start):
    """Return the text from `start` to its matching closing brace."""
    depth, i = 0, src.index('{', start)
    while True:
        depth += {'{': 1, '}': -1}.get(src[i], 0)
        if depth == 0:
            return src[start:i + 1]
        i += 1


def website_code(html):
    src = html.read_text(encoding='utf-8')
    parts = []
    for name in STATE:                                   # top-level let/const lines
        m = re.search(rf'^(?:let|const) {name}\b.*$', src, re.M)
        if m:
            parts.append(m.group(0).replace('const ', 'var ').replace('let ', 'var '))
    for name in FUNCTIONS:
        m = re.search(rf'^function {name}\s*\(', src, re.M)
        if m:
            parts.append(js_block(src, m.start()))
    # extra helpers the new motion code may use (declared as `const NAME = ` / `function`)
    for m in re.finditer(r'^// @motion-helper\n((?:function|const|let) (\w+).*)$', src, re.M):
        start = m.start(1)
        parts.append(js_block(src, start) if src[start:].startswith('function') else
                     src[start:src.index(';\n', start) + 1].replace('const ', 'var ').replace('let ', 'var '))
    return '\n'.join(parts)


STUBS = """
var el = {style: {}, textContent: '', className: '', classList: {toggle() {}, add() {}}};
var document = {getElementById: () => el};
function renderSentence() {}
var PRED = null;                        // filled from Python for each frame
function mlpForward() { return PRED; }
function resetAll() {
  if (typeof frameHistory !== 'undefined') { jzState = 'idle'; jzTimer = 0; jzFlicker = 0; frameHistory.length = 0; }
  sentence = ''; lastLetter = ''; holdFrames = 0; cooldown = 0;
  if (typeof resetMotion === 'function') resetMotion();
}
"""


def mlp(vec):
    """Same maths as mlpForward() in index.html (done in numpy for speed)."""
    x = (np.asarray(vec) - MODEL['scaler_mean']) / MODEL['scaler_std']
    for l, (W, b) in enumerate(zip(MODEL['coefs'], MODEL['intercepts'])):
        x = x @ np.asarray(W) + np.asarray(b)
        if l < len(MODEL['coefs']) - 1:
            x = np.maximum(x, 0)
    p = np.exp(x - x.max()); p /= p.sum()
    k = int(p.argmax())
    return {'letter': MODEL['labels'][k], 'confidence': float(p[k])}


def to_vector(lm, aspect):
    pts = np.array(lm) * [aspect, 1, aspect]
    sc = max(np.linalg.norm(pts[9] - pts[0]), 1e-4)
    return ((pts - pts[0]) / sc).flatten()


def run_clip(ctx, clip, mirror):
    ctx.eval('resetAll()')
    aspect = clip['width'] / clip['height']
    for lm in clip['frames']:
        if lm is None:
            ctx.eval('onHandResults({multiHandLandmarks: []})')
            continue
        if mirror:
            lm = [[1 - x, y, z] for x, y, z in lm]
        pred = mlp(to_vector(lm, aspect))
        pts = json.dumps([{'x': x, 'y': y, 'z': z} for x, y, z in lm])
        ctx.eval(f'PRED = {json.dumps(pred)}; '
                 f'onHandResults({{multiHandLandmarks: [{pts}], image: {{width: {clip["width"]}, height: {clip["height"]}}}}})')
    return ctx.eval('sentence')


def main():
    clips = json.loads(LANDMARKS.read_text())
    ctx = quickjs.Context()
    ctx.eval(STUBS)
    ctx.eval(website_code(HTML))

    typed = {}
    for name in sorted(clips):
        for mirror in (False, True):
            typed[(name, mirror)] = run_clip(ctx, clips[name], mirror)

    def count(label, letter):
        keys = [k for k in typed if clips[k[0]]['label'] == label]
        return sum(letter in typed[k] for k in keys), len(keys)

    j_hit, j_n = count('J', 'J')
    z_hit, z_n = count('Z', 'Z')
    others = [k for k in typed if clips[k[0]]['label'] not in ('J', 'Z')]
    false_j = [k for k in others if 'J' in typed[k]]
    false_z = [k for k in others if 'Z' in typed[k]]

    print(f'\n===== {HTML.name} =====')
    print(f'J videos that typed J : {j_hit}/{j_n}  ({j_hit / j_n:.0%})')
    print(f'Z videos that typed Z : {z_hit}/{z_n}  ({z_hit / z_n:.0%})')
    print(f'Other signs typing J by mistake: {len(false_j)}/{len(others)}  ({len(false_j) / len(others):.1%})')
    print(f'Other signs typing Z by mistake: {len(false_z)}/{len(others)}  ({len(false_z) / len(others):.1%})')
    for title, ks in (('false J', false_j), ('false Z', false_z)):
        labels = {}
        for k in ks:
            labels[clips[k[0]]['label']] = labels.get(clips[k[0]]['label'], 0) + 1
        print(f'  {title} came from: {dict(sorted(labels.items()))}')
    if '--verbose' in sys.argv:
        for k in sorted(typed):
            if clips[k[0]]['label'] in ('J', 'Z'):
                print(f'  {k[0]:14s} {"mirrored" if k[1] else "original"}: typed "{typed[k]}"')
    return typed


if __name__ == '__main__':
    main()
