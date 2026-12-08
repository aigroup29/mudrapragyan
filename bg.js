// ═══════════════════════════════════════════════════════════════════════════
// ANIMATED BACKGROUND
//   • flowing teal→purple light ribbons with slowly drifting colours
//   • light pulses travelling along the ribbons
//   • particles that link into constellations (stronger near the cursor)
//   • glowing hand skeletons (real handshapes from landmarks.csv) that drift and
//     fingerspell words letter by letter, painting light trails with their fingertips
//   • slowly turning lotus mandalas (a nod to "mudra")
//   • cursor spotlight, click ripples; click a hand and it spells HI back
// Kept light (capped frame rate and resolution) so hand tracking stays smooth.
// ═══════════════════════════════════════════════════════════════════════════
(function () {
  const canvas = document.getElementById('bgCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let FPS = 30;              // lowered automatically if drawing is slow on this device
  const LINES = 30;          // strands per ribbon
  const STEP = 14;           // px between points along a strand
  const LINK_DIST = 110;     // px — particles closer than this get connected
  const DPR = Math.min(window.devicePixelRatio || 1, 1.5);

  let W = 0, H = 0, particles = [], pulses = [], ripples = [];
  let mouseX = 0.5, mouseY = 0.5, targetX = 0.5, targetY = 0.5, mouseActive = 0;

  const RIBBONS = [
    { y: 0.62, amp: 0.15, freq: 1.1, speed: 0.35,  phase: 0,   width: 1.1, alpha: 0.30, glow: true },
    { y: 0.56, amp: 0.10, freq: 1.6, speed: -0.25, phase: 2,   width: 0.9, alpha: 0.14 },
    { y: 0.30, amp: 0.06, freq: 0.8, speed: 0.18,  phase: 4.2, width: 0.7, alpha: 0.08, lines: 14 },
  ];

  function resize() {
    W = window.innerWidth; H = window.innerHeight;
    canvas.width = W * DPR; canvas.height = H * DPR;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    const count = Math.round(Math.min(60, (W * H) / 20000));
    particles = Array.from({ length: count }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      r: Math.random() * 1.5 + 0.3,
      vx: (Math.random() - 0.5) * 0.2, vy: -Math.random() * 0.25 - 0.05,
      tw: Math.random() * Math.PI * 2,
    }));
    pulses = Array.from({ length: 4 }, (_, i) => newPulse(i / 4));
    makeHands();
  }

  // ── Fingerspelling hands ──
  // 21-point hand skeleton, same layout MediaPipe uses in the translator.
  const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                 [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
  const TIPS = [4, 8, 12, 16, 20];
  const SPELL = ['HELLO', 'MUDRA', 'ASL', 'LOVE', 'HI', 'SIGN', 'FRIEND', 'THANKS', 'WELCOME', 'YES', 'HOPE'];
  const SLOTS = [[0.10, 0.24], [0.90, 0.20], [0.08, 0.82], [0.92, 0.84], [0.50, 0.90]];
  const HOLD = 1.5, MORPH = 0.55;                    // seconds per letter
  const HAND_DATA = window.ASL_HANDS || {};
  let hands = [];

  function makeHands() {
    if (!Object.keys(HAND_DATA).length) { hands = []; return; }
    const n = W < 700 ? 2 : W < 1100 ? 4 : 5;
    hands = SLOTS.slice(0, n).map((slot, i) => {
      const word = SPELL[(i * 3) % SPELL.length];
      return {
        slot, word, idx: 0, timer: -i * 0.45, wordGap: 0,
        phase: Math.random() * 10, tilt: (Math.random() - 0.5) * 0.4,
        pts: HAND_DATA[word[0]].slice(), from: null, to: null,
        trails: TIPS.map(() => []), center: [0, 0],
      };
    });
  }

  const ease = k => k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;

  function updateHand(h, dt) {
    h.timer += dt;
    if (h.wordGap > 0) {                              // short pause, then next word
      h.wordGap -= dt;
      if (h.wordGap <= 0) {
        h.word = SPELL[(SPELL.indexOf(h.word) + hands.length) % SPELL.length];
        h.idx = 0; h.timer = 0;
        h.from = h.pts.slice(); h.to = HAND_DATA[h.word[0]];
      }
    } else if (h.timer > HOLD && !h.to) {
      if (h.idx + 1 < h.word.length) {
        h.idx++; h.timer = 0;
        h.from = h.pts.slice(); h.to = HAND_DATA[h.word[h.idx]];
      } else {
        h.wordGap = 1.4;
      }
    }
    if (h.to) {
      const k = ease(Math.min(1, h.timer / MORPH));
      for (let j = 0; j < h.pts.length; j++) h.pts[j] = h.from[j] + (h.to[j] - h.from[j]) * k;
      if (k >= 1) { h.from = h.to = null; h.timer = 0; }
    }
  }

  function drawHands(t, cols, dt) {
    const unit = Math.min(W, H) * 0.075;
    for (const h of hands) {
      updateHand(h, dt);
      const cx = W * h.slot[0] + Math.sin(t * 0.3 + h.phase) * 18;
      const cy = H * h.slot[1] + Math.cos(t * 0.25 + h.phase) * 14 + unit;
      const ang = h.tilt + Math.sin(t * 0.4 + h.phase) * 0.08;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      const px = j => cx + (h.pts[2 * j] * ca - h.pts[2 * j + 1] * sa) * unit;
      const py = j => cy + (h.pts[2 * j] * sa + h.pts[2 * j + 1] * ca) * unit;
      const near = mouseActive * Math.max(0, 1 - Math.hypot(cx - mouseX * W, cy - unit - mouseY * H) / 300);
      const a = 0.32 + 0.45 * near;
      const c = colourAt(cols, cx / W);
      const rgb = `${c[0]},${c[1]},${c[2]}`;
      h.center = [cx, cy - unit, unit];

      // fingertip light trails — signing paints the air
      ctx.lineCap = 'round';
      TIPS.forEach((j, k) => {
        const tr = h.trails[k];
        tr.push([px(j), py(j)]);
        if (tr.length > 22) tr.shift();
        for (let s = 1; s < tr.length; s++) {
          const f = s / tr.length;
          ctx.lineWidth = 0.6 + 2.2 * f;
          ctx.strokeStyle = `rgba(${rgb},${0.35 * f * f * (0.6 + near)})`;
          ctx.beginPath(); ctx.moveTo(tr[s - 1][0], tr[s - 1][1]); ctx.lineTo(tr[s][0], tr[s][1]); ctx.stroke();
        }
      });

      // aura
      const g = ctx.createRadialGradient(cx, cy - unit, 0, cx, cy - unit, unit * 2.6);
      g.addColorStop(0, `rgba(${rgb},${0.07 + 0.08 * near})`); g.addColorStop(1, `rgba(${rgb},0)`);
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(cx, cy - unit, unit * 2.6, 0, Math.PI * 2); ctx.fill();

      // bones (wide faint pass + thin bright pass)
      ctx.lineCap = 'round';
      for (const [w, al] of [[5, a * 0.18], [1.4, a]]) {
        ctx.lineWidth = w; ctx.strokeStyle = `rgba(${rgb},${al})`;
        ctx.beginPath();
        for (const [p, q] of BONES) { ctx.moveTo(px(p), py(p)); ctx.lineTo(px(q), py(q)); }
        ctx.stroke();
      }
      // joints + glowing fingertips
      ctx.fillStyle = `rgba(${rgb},${a + 0.15})`;
      ctx.beginPath();
      for (let j = 0; j < 21; j++) { ctx.moveTo(px(j) + 2, py(j)); ctx.arc(px(j), py(j), 2, 0, Math.PI * 2); }
      ctx.fill();
      ctx.fillStyle = `rgba(255,255,255,${0.35 + 0.4 * near + 0.15 * Math.sin(t * 3 + h.phase)})`;
      ctx.beginPath();
      for (const j of TIPS) { ctx.moveTo(px(j) + 2.6, py(j)); ctx.arc(px(j), py(j), 2.6, 0, Math.PI * 2); }
      ctx.fill();

      // word being spelled, current letter highlighted
      const fs = Math.max(11, unit * 0.32);
      ctx.font = `600 ${fs}px Inter, sans-serif`;
      ctx.textBaseline = 'top';
      const letters = h.word.split('');
      const widths = letters.map(l => ctx.measureText(l).width + fs * 0.35);
      let x = cx - widths.reduce((s, v) => s + v, 0) / 2;
      const ty = cy + unit * 0.55;
      letters.forEach((l, i) => {
        const cur = i === h.idx && h.wordGap <= 0, done = i < h.idx || h.wordGap > 0;
        ctx.fillStyle = cur ? `rgba(255,255,255,${0.75 + 0.2 * near})`
                      : `rgba(${rgb},${done ? 0.45 : 0.18})`;
        ctx.fillText(l, x, ty);
        x += widths[i];
      });
    }
  }

  // ── Colours: the palette slowly breathes between teal/green, blue, violet, pink ──
  function palette(t) {
    const k = 0.5 + 0.5 * Math.sin(t * 0.12);
    const mix = (a, b) => a.map((v, i) => Math.round(v + (b[i] - v) * k));
    return [
      mix([16, 220, 150], [0, 220, 220]),
      mix([0, 212, 200],  [40, 170, 255]),
      mix([59, 130, 246], [120, 90, 250]),
      mix([139, 92, 246], [220, 90, 220]),
    ];
  }
  function gradient(cols, alpha) {
    const g = ctx.createLinearGradient(0, 0, W, 0);
    cols.forEach((c, i) => g.addColorStop(i / (cols.length - 1), `rgba(${c[0]},${c[1]},${c[2]},${alpha})`));
    return g;
  }
  function colourAt(cols, u) {
    const f = Math.min(0.999, Math.max(0, u)) * (cols.length - 1), i = Math.floor(f), k = f - i;
    return cols[i].map((v, j) => Math.round(v + (cols[i + 1][j] - v) * k));
  }

  // ── Ribbon geometry (shared by strands and pulses) ──
  function ribbonY(cfg, x, t, s, i) {
    const u = x / W;
    const cy = H * cfg.y + (mouseY - 0.5) * H * 0.06;
    const amp = H * cfg.amp * (0.85 + mouseX * 0.3);
    const spread = (0.25 + Math.abs(Math.sin(u * Math.PI * 1.3 + t * 0.2)) * 0.9) * H * 0.07;
    // strands bulge away from the cursor a little
    const dx = x - mouseX * W, bulge = mouseActive * Math.exp(-(dx * dx) / (2 * 140 * 140)) * 40 * s;
    return cy
      + Math.sin(u * cfg.freq * Math.PI * 2 + t * cfg.speed + cfg.phase) * amp
      + Math.sin(u * 7.0 - t * 0.6 + i * 0.12) * H * 0.012
      + s * spread + bulge
      + Math.sin(t * 0.8 + i * 0.4 + u * 3) * 3;
  }

  function drawRibbon(t, cfg, cols, width, alpha) {
    const n = cfg.lines || LINES;
    ctx.lineWidth = width;
    ctx.strokeStyle = gradient(cols, alpha);
    for (let i = 0; i < n; i++) {
      const s = i / (n - 1) - 0.5;
      ctx.beginPath();
      for (let x = -STEP; x <= W + STEP; x += STEP) {
        const y = ribbonY(cfg, x, t, s, i);
        x === -STEP ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }

  // ── Light pulses: bright comets gliding along random strands of the main ribbon ──
  function newPulse(startU) {
    return {
      u: startU ?? -0.1,
      speed: 0.0025 + Math.random() * 0.003,
      strand: Math.floor(Math.random() * LINES),
      ribbon: Math.random() < 0.75 ? 0 : 1,
      size: 1.5 + Math.random() * 1.5,
    };
  }
  function drawPulses(t, cols) {
    for (let p = 0; p < pulses.length; p++) {
      const pl = pulses[p], cfg = RIBBONS[pl.ribbon];
      pl.u += pl.speed;
      if (pl.u > 1.1) { pulses[p] = newPulse(); continue; }
      const s = pl.strand / (LINES - 1) - 0.5;
      const c = colourAt(cols, pl.u);
      // trail
      ctx.lineWidth = pl.size;
      ctx.lineCap = 'round';
      for (let k = 0; k < 10; k++) {
        const u0 = pl.u - k * 0.012, u1 = pl.u - (k + 1) * 0.012;
        ctx.strokeStyle = `rgba(${c[0]},${c[1]},${c[2]},${0.5 * (1 - k / 10)})`;
        ctx.beginPath();
        ctx.moveTo(u0 * W, ribbonY(cfg, u0 * W, t, s, pl.strand));
        ctx.lineTo(u1 * W, ribbonY(cfg, u1 * W, t, s, pl.strand));
        ctx.stroke();
      }
      // head glow
      const x = pl.u * W, y = ribbonY(cfg, x, t, s, pl.strand);
      const g = ctx.createRadialGradient(x, y, 0, x, y, 18);
      g.addColorStop(0, `rgba(255,255,255,0.9)`);
      g.addColorStop(0.2, `rgba(${c[0]},${c[1]},${c[2]},0.6)`);
      g.addColorStop(1, `rgba(${c[0]},${c[1]},${c[2]},0)`);
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.arc(x, y, 18, 0, Math.PI * 2); ctx.fill();
    }
  }

  function drawGlow(t) {
    const blob = (x, y, r, rgb, a) => {
      const g = ctx.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, `rgba(${rgb},${a})`); g.addColorStop(1, `rgba(${rgb},0)`);
      ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    };
    const R = Math.max(W, H);
    blob(W * (0.3 + 0.2 * Math.sin(t * 0.15)), H * (0.6 + 0.08 * Math.cos(t * 0.2)), R * 0.45, '0,200,160', 0.10);
    blob(W * (0.8 + 0.1 * Math.cos(t * 0.12)), H * (0.4 + 0.1 * Math.sin(t * 0.17)), R * 0.40, '110,70,240', 0.12);
    blob(W * (0.55 + 0.25 * Math.sin(t * 0.07)), H * (0.15 + 0.05 * Math.sin(t * 0.1)), R * 0.30, '200,80,220', 0.05);
    // cursor spotlight
    if (mouseActive > 0.01) blob(mouseX * W, mouseY * H, 260, '90,170,255', 0.09 * mouseActive);
  }

  // Lotus mandala: layered rings of petals turning in opposite directions.
  function lotus(x, y, r, t, dir, rgb, a) {
    ctx.save();
    ctx.translate(x, y);
    ctx.lineWidth = 1;
    const layers = [[16, 1.0, 0.34], [12, 0.72, 0.42], [8, 0.46, 0.5]];
    layers.forEach(([n, scale, width], li) => {
      ctx.save();
      ctx.rotate(dir * t * (0.04 + li * 0.025) + li * 0.3);
      const R = r * scale * (1 + 0.015 * Math.sin(t * 0.6 + li));
      ctx.strokeStyle = `rgba(${rgb},${a * (1 - li * 0.15)})`;
      ctx.beginPath();
      for (let k = 0; k < n; k++) {
        const th = (k / n) * Math.PI * 2, half = (Math.PI / n) * width * 2;
        const ix = Math.cos(th) * R * 0.45, iy = Math.sin(th) * R * 0.45;
        const ox = Math.cos(th) * R, oy = Math.sin(th) * R;
        ctx.moveTo(ix, iy);
        ctx.quadraticCurveTo(Math.cos(th - half) * R * 0.85, Math.sin(th - half) * R * 0.85, ox, oy);
        ctx.quadraticCurveTo(Math.cos(th + half) * R * 0.85, Math.sin(th + half) * R * 0.85, ix, iy);
      }
      ctx.stroke();
      ctx.restore();
    });
    // outer circle of dots + inner ring
    ctx.rotate(-dir * t * 0.03);
    ctx.fillStyle = `rgba(${rgb},${a * 1.4})`;
    ctx.beginPath();
    for (let k = 0; k < 48; k++) {
      const th = (k / 48) * Math.PI * 2, rr = r * 1.12;
      ctx.moveTo(Math.cos(th) * rr + 1.2, Math.sin(th) * rr);
      ctx.arc(Math.cos(th) * rr, Math.sin(th) * rr, 1.2, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.strokeStyle = `rgba(${rgb},${a})`;
    ctx.beginPath(); ctx.arc(0, 0, r * 0.18, 0, Math.PI * 2); ctx.stroke();
    ctx.restore();
  }

  // ── Swirls: flowing lines that curl into loops and spirals ──
  // Each swirl is traced by steering a pen whose turning rate rises and falls,
  // so it sweeps along, coils into a loop, then unwinds.
  const SWIRLS = [
    { x: -0.05, y: 0.18, dir: 0.25,  len: 170, curl: 0.075, freq: 0.045, speed: 0.30, phase: 0.0, strands: 4 },
    { x: 1.05,  y: 0.32, dir: 2.95,  len: 150, curl: 0.070, freq: 0.050, speed: -0.25, phase: 1.7, strands: 3 },
    { x: 0.30,  y: 1.05, dir: -1.25, len: 140, curl: 0.080, freq: 0.055, speed: 0.22, phase: 3.1, strands: 3 },
    { x: 1.05,  y: 0.92, dir: 3.50,  len: 160, curl: 0.065, freq: 0.040, speed: 0.28, phase: 4.4, strands: 4 },
    { x: -0.05, y: 0.70, dir: -0.15, len: 130, curl: 0.085, freq: 0.060, speed: -0.20, phase: 5.6, strands: 3 },
    { x: 0.62,  y: -0.05, dir: 1.85, len: 120, curl: 0.070, freq: 0.050, speed: 0.26, phase: 2.4, strands: 3 },
  ];

  function drawSwirls(t, cols) {
    const step = Math.max(5, Math.min(W, H) / 130);
    ctx.lineCap = 'round';
    SWIRLS.forEach((sw, si) => {
      const c1 = colourAt(cols, ((si * 0.37) % 1)), c2 = colourAt(cols, ((si * 0.37 + 0.45) % 1));
      for (let k = 0; k < sw.strands; k++) {
        let x = sw.x * W + k * 7 * Math.cos(sw.dir + 1.57);
        let y = sw.y * H + k * 7 * Math.sin(sw.dir + 1.57);
        let ang = sw.dir + Math.sin(t * 0.15 + sw.phase) * 0.25;
        const g = ctx.createLinearGradient(x, y, x + Math.cos(sw.dir) * W * 0.6, y + Math.sin(sw.dir) * H * 0.6);
        const a = (0.34 - k * 0.06) * (1 + 0.2 * Math.sin(t * 0.7 + si));
        g.addColorStop(0,   `rgba(${c1[0]},${c1[1]},${c1[2]},0)`);
        g.addColorStop(0.25, `rgba(${c1[0]},${c1[1]},${c1[2]},${a})`);
        g.addColorStop(0.7, `rgba(${c2[0]},${c2[1]},${c2[2]},${a})`);
        g.addColorStop(1,   `rgba(${c2[0]},${c2[1]},${c2[2]},0)`);
        ctx.strokeStyle = g;
        ctx.lineWidth = 1.8 - k * 0.3;
        ctx.beginPath();
        ctx.moveTo(x, y);
        for (let i = 0; i < sw.len; i++) {
          // turning rate: gentle drift, with bursts strong enough to coil into a loop
          const burst = Math.pow(Math.max(0, Math.sin(i * sw.freq + t * sw.speed + sw.phase)), 3);
          ang += sw.curl * (0.15 + 2.6 * burst) * (si % 2 ? -1 : 1) + k * 0.0015;
          x += Math.cos(ang) * step;
          y += Math.sin(ang) * step;
          ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    });
  }

  function drawMandalas(t) {
    const m = Math.min(W, H);
    lotus(W * 0.26, H * 0.42, m * 0.34, t, 1, '0,212,200', 0.11);
    lotus(W * 0.78, H * 0.62, m * 0.25, t, -1, '130,100,245', 0.11);
  }

  function drawParticles(cols) {
    const mx = mouseX * W, my = mouseY * H;
    for (const p of particles) {
      p.x += p.vx; p.y += p.vy; p.tw += 0.04;
      // gentle attraction to the cursor
      const dx = mx - p.x, dy = my - p.y, d2 = dx * dx + dy * dy;
      if (mouseActive > 0.01 && d2 < 200 * 200) { p.x += dx * 0.002 * mouseActive; p.y += dy * 0.002 * mouseActive; }
      if (p.y < -5) { p.y = H + 5; p.x = Math.random() * W; }
      if (p.x < -5) p.x = W + 5; else if (p.x > W + 5) p.x = -5;
    }
    // constellation lines
    ctx.lineWidth = 0.6;
    for (let a = 0; a < particles.length; a++) {
      const p = particles[a];
      for (let b = a + 1; b < particles.length; b++) {
        const q = particles[b], dx = p.x - q.x, dy = p.y - q.y, d2 = dx * dx + dy * dy;
        if (d2 > LINK_DIST * LINK_DIST) continue;
        const cx = (p.x + q.x) / 2 - mx, cy = (p.y + q.y) / 2 - my;
        const near = mouseActive * Math.max(0, 1 - Math.hypot(cx, cy) / 220);
        const a1 = (1 - Math.sqrt(d2) / LINK_DIST) * (0.06 + 0.35 * near);
        const c = colourAt(cols, p.x / W);
        ctx.strokeStyle = `rgba(${c[0]},${c[1]},${c[2]},${a1})`;
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
      }
    }
    for (const p of particles) {
      const a = 0.25 + 0.5 * (0.5 + 0.5 * Math.sin(p.tw));
      const c = colourAt(cols, p.x / W);
      ctx.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},${a})`;
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
    }
  }

  function drawRipples() {
    ripples = ripples.filter(r => r.life > 0);
    for (const r of ripples) {
      r.radius += 4; r.life -= 0.02;
      for (let k = 0; k < 3; k++) {
        const rad = r.radius - k * 18;
        if (rad <= 0) continue;
        ctx.strokeStyle = `rgba(${k === 1 ? '139,92,246' : '0,212,200'},${0.45 * r.life})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(r.x, r.y, rad, 0, Math.PI * 2); ctx.stroke();
      }
    }
  }

  let prevT = null;
  function frame(t) {
    const dt = prevT === null ? 0 : Math.min(0.1, t - prevT);
    prevT = t;
    mouseX += (targetX - mouseX) * 0.05;
    mouseY += (targetY - mouseY) * 0.05;
    mouseActive *= 0.995;
    const cols = palette(t);

    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = '#050510';
    ctx.fillRect(0, 0, W, H);
    drawGlow(t);
    drawMandalas(t);

    ctx.globalCompositeOperation = 'lighter';
    drawRibbon(t, RIBBONS[0], cols, 5, 0.03);               // soft glow pass
    drawSwirls(t, cols);
    for (const r of RIBBONS) drawRibbon(t, r, cols, r.width, r.alpha);
    drawPulses(t, cols);
    drawParticles(cols);
    drawHands(t, cols, dt);
    drawRipples();
  }

  let last = 0, drawAvg = 0, frameCount = 0;
  function loop(now) {
    requestAnimationFrame(loop);
    if (now - last < 1000 / FPS) return;
    last = now;
    const a = performance.now();
    frame(now / 1000);
    // adapt: keep the background cheap so camera hand tracking stays smooth
    drawAvg = drawAvg * 0.95 + (performance.now() - a) * 0.05;
    if (++frameCount % 60 === 0) FPS = drawAvg > 20 ? 12 : drawAvg > 10 ? 20 : 30;
  }

  window.addEventListener('resize', () => { resize(); if (reduceMotion) frame(0); });
  window.addEventListener('pointermove', e => {
    targetX = e.clientX / W; targetY = e.clientY / H; mouseActive = 1;
  });
  window.addEventListener('pointerdown', e => {
    // clicking near a hand makes it sign "HI" back
    for (const h of hands) {
      const [hx, hy, u] = h.center;
      if (u && Math.hypot(e.clientX - hx, e.clientY - hy) < u * 2) {
        h.word = 'HI'; h.idx = 0; h.timer = 0; h.wordGap = 0;
        h.from = h.pts.slice(); h.to = HAND_DATA.H;
      }
    }
    if (!reduceMotion) ripples.push({ x: e.clientX, y: e.clientY, radius: 0, life: 1 });
  });

  resize();
  if (reduceMotion) frame(0);           // single still frame for users who prefer less motion
  else requestAnimationFrame(loop);
})();
