"""The dashboard's live LiDAR view (/lidar): a top-down map of what the 360° LiDAR
sees, polled from /api/lidar about 8 times a second. Zoom, drag, hover a point for
its angle and distance, pin one, a fading trail, "mark the empty room" to show
what is new in red, and a rotate slider that gives the hardware.lidar_front_deg
value once the LiDAR is mounted. Self-contained (no external scripts)."""

LIDAR_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ name }} — LiDAR</title>
<style>
  :root { --bg:#0f1117; --panel:#1a1d27; --line:#2a2d37; --text:#e0e0e0; --muted:#8b93a7;
          --accent:#4fc3f7; --new:#ff5252; --ring:#262a36; }
  * { margin:0; padding:0; box-sizing:border-box; }
  html, body { height:100%; }
  body { font-family:'Segoe UI', system-ui, sans-serif; background:var(--bg); color:var(--text);
         display:flex; flex-direction:column; }
  header { background:var(--panel); padding:10px 16px; display:flex; align-items:center; gap:14px;
           border-bottom:1px solid var(--line); flex-wrap:wrap; }
  header h1 { font-size:1.15rem; color:var(--accent); font-weight:600; }
  header a { color:var(--muted); font-size:.85rem; text-decoration:none; }
  header a:hover { color:var(--text); }
  #stat { margin-left:auto; font-size:.85rem; color:var(--muted); font-variant-numeric:tabular-nums; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; background:#555;
         margin-right:6px; vertical-align:middle; }
  .dot.ok { background:#4caf50; } .dot.bad { background:#f44336; }
  main { flex:1; display:flex; min-height:0; }
  #wrap { flex:1; position:relative; min-width:0; }
  canvas { display:block; width:100%; height:100%; cursor:grab; touch-action:none; }
  canvas.drag { cursor:grabbing; }
  #tip { position:absolute; pointer-events:none; background:rgba(26,29,39,.95); border:1px solid var(--line);
         padding:4px 8px; border-radius:6px; font-size:.8rem; display:none; white-space:nowrap;
         font-variant-numeric:tabular-nums; }
  aside { width:300px; background:var(--panel); border-left:1px solid var(--line); padding:14px 16px;
          overflow-y:auto; display:flex; flex-direction:column; gap:18px; font-size:.88rem; }
  aside h2 { font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; color:var(--muted);
             margin-bottom:8px; font-weight:600; }
  .row { display:flex; gap:6px; flex-wrap:wrap; }
  .col { display:flex; flex-direction:column; gap:7px; margin-top:10px; }
  button { background:var(--ring); color:var(--text); border:1px solid var(--line); border-radius:6px;
           padding:6px 11px; font:inherit; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.on { background:var(--accent); color:#0f1117; border-color:var(--accent); }
  label { display:flex; align-items:center; gap:7px; cursor:pointer; }
  input[type=checkbox] { accent-color:var(--accent); }
  input[type=range] { width:100%; accent-color:var(--accent); }
  table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
  td { padding:4px 0; border-bottom:1px solid var(--line); }
  td:last-child { text-align:right; }
  .muted { color:var(--muted); font-size:.8rem; line-height:1.45; }
  .hot { color:var(--new); }
  code { background:var(--ring); padding:1px 5px; border-radius:4px; color:var(--text); }
  @media (max-width: 760px) {
    main { flex-direction:column; }
    #wrap { height:62vh; flex:none; }
    aside { width:auto; border-left:none; border-top:1px solid var(--line); }
  }
</style>
</head>
<body>
<header>
  <h1>{{ name }} · LiDAR</h1>
  <a href="/">← dashboard</a>
  <span id="stat"><span class="dot" id="dot"></span><span id="stxt">connecting…</span></span>
</header>
<main>
  <div id="wrap"><canvas id="c"></canvas><div id="tip"></div></div>
  <aside>
    <section>
      <h2>View</h2>
      <div class="row" id="ranges"></div>
      <div class="row" style="margin-top:8px">
        <button id="pause">Pause</button><button id="center">Re-centre</button>
      </div>
      <div class="col">
        <label><input type="checkbox" id="trail"> Trail (older scans fade)</label>
        <label><input type="checkbox" id="lines" checked> Join neighbouring points</label>
        <label><input type="checkbox" id="byInt"> Colour by echo strength</label>
      </div>
    </section>
    <section>
      <h2>Nearest in each direction</h2>
      <table id="sect"></table>
    </section>
    <section>
      <h2>What's new</h2>
      <div class="row"><button id="base">Mark empty room</button><button id="clear">Clear</button></div>
      <p class="muted" id="baseTxt" style="margin-top:8px">Step out of view and press it, then walk in:
        anything that wasn't there turns red.</p>
    </section>
    <section>
      <h2>Line up her front</h2>
      <input type="range" id="rot" min="-180" max="180" step="1" value="0">
      <p class="muted" style="margin-top:6px">Turn until the arrow points where her camera looks.
        Then set <code id="rotTxt">lidar_front_deg: 0</code> in config.yaml.</p>
      <div class="col"><label><input type="checkbox" id="flip"> Mirror left / right</label></div>
    </section>
    <p class="muted">Hover a point for its angle and distance, click to pin it.
      Wheel or pinch to zoom, drag to move.</p>
  </aside>
</main>
<script>
const cv = document.getElementById('c'), ctx = cv.getContext('2d'), tip = document.getElementById('tip');
const $ = id => document.getElementById(id);
const RANGES = [1, 2, 4, 8, 12];
const SECT = ['front', 'front-right', 'right', 'back-right', 'back', 'back-left', 'left', 'front-left'];
const NEW_M = 0.15, BASE_SCANS = 10;

let scan = null, front = 0, trail = [], paused = false, inflight = false;
let range = 4, panX = 0, panY = 0, rot = 0, flip = false, pin = null;
let base = null, learn = null;               // baseline: median distance per 1-degree bin

// ---------- geometry ----------
function box() { return cv.getBoundingClientRect(); }
function pxPerM() { const r = box(); return Math.min(r.width, r.height) / 2 / range * 0.92; }
function centre() { const r = box(); return [r.width / 2 + panX, r.height / 2 + panY]; }
function view(a) {                           // LiDAR angle (her front = 0, clockwise) -> shown angle
  let v = a + rot; if (flip) v = -v;
  return ((v % 360) + 360) % 360;
}
function toXY(a, d) {
  const t = view(a) * Math.PI / 180, [cx, cy] = centre(), s = pxPerM();
  return [cx + Math.sin(t) * d * s, cy - Math.cos(t) * d * s];
}
function bin(a) { return Math.floor(((a % 360) + 360) % 360); }
function isNew(a, d) {
  if (!base || d <= 0) return false;
  const b = base[bin(a)];
  return b === null ? d < 6 : d < b - NEW_M;
}

// ---------- colours ----------
function colDist(d) { return 'hsl(' + Math.round(Math.min(1, d / 6) * 220) + ',90%,60%)'; }
function colInt(i) { return 'hsl(190,85%,' + Math.round(28 + Math.min(1, i / 160) * 55) + '%)'; }

// ---------- drawing ----------
function draw() {
  const r = box(), dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(r.width * dpr) || cv.height !== Math.round(r.height * dpr)) {
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, r.width, r.height);
  const [cx, cy] = centre(), s = pxPerM();

  // range rings + spokes
  const step = range <= 1.5 ? 0.25 : range <= 3 ? 0.5 : range <= 6 ? 1 : 2;
  ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'left';
  for (let m = step; m <= range * 2; m += step) {
    ctx.strokeStyle = (Math.abs(m - Math.round(m)) < 1e-6) ? '#2f3442' : '#22262f';
    ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, m * s, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#5c6478'; ctx.fillText(m + ' m', cx + 4, cy - m * s - 3);
  }
  ctx.strokeStyle = '#1f232c';
  for (let k = 0; k < 8; k++) {
    const t = k * Math.PI / 4; ctx.beginPath(); ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.sin(t) * 2 * range * s, cy - Math.cos(t) * 2 * range * s); ctx.stroke();
  }

  // trail
  if ($('trail').checked) {
    trail.forEach((pts, i) => {
      ctx.fillStyle = 'rgba(79,195,247,' + (0.05 + 0.25 * i / trail.length) + ')';
      for (const p of pts) if (p[1] > 0) { const [x, y] = toXY(p[0], p[1]); ctx.fillRect(x - 1, y - 1, 2, 2); }
    });
  }

  if (scan) {
    const pts = scan.points, byInt = $('byInt').checked;
    if ($('lines').checked) {               // join neighbours on the same surface
      ctx.lineWidth = 1.2; ctx.strokeStyle = 'rgba(160,170,190,.28)'; ctx.beginPath();
      for (let i = 1; i < pts.length; i++) {
        const a = pts[i - 1], b = pts[i];
        if (a[1] > 0 && b[1] > 0 && Math.abs(a[1] - b[1]) < 0.25 && Math.abs(b[0] - a[0]) < 3) {
          const [x1, y1] = toXY(a[0], a[1]), [x2, y2] = toXY(b[0], b[1]);
          ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
        }
      }
      ctx.stroke();
    }
    for (const p of pts) {
      if (p[1] <= 0) continue;
      const [x, y] = toXY(p[0], p[1]);
      if (isNew(p[0], p[1])) { ctx.fillStyle = '#ff5252'; ctx.beginPath(); ctx.arc(x, y, 3.6, 0, Math.PI * 2); ctx.fill(); }
      else { ctx.fillStyle = byInt ? colInt(p[2]) : colDist(p[1]); ctx.beginPath(); ctx.arc(x, y, 2.3, 0, Math.PI * 2); ctx.fill(); }
    }
  }

  // Stella + the way her camera looks (always up)
  ctx.fillStyle = '#4fc3f7'; ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#4fc3f7'; ctx.lineWidth = 2; ctx.beginPath();
  ctx.moveTo(cx, cy - 8); ctx.lineTo(cx, cy - 34); ctx.moveTo(cx - 6, cy - 27); ctx.lineTo(cx, cy - 35);
  ctx.lineTo(cx + 6, cy - 27); ctx.stroke();
  ctx.fillStyle = '#4fc3f7'; ctx.textAlign = 'center'; ctx.fillText('camera', cx, cy - 40);

  // pinned point
  if (pin) {
    const [x, y] = toXY(pin[0], pin[1]);
    ctx.setLineDash([5, 4]); ctx.strokeStyle = '#ffd54f'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = '#ffd54f'; ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill();
    ctx.textAlign = 'left'; ctx.font = '12px system-ui, sans-serif';
    ctx.fillText(pin[1].toFixed(2) + ' m  ' + view(pin[0]).toFixed(1) + '°', x + 8, y - 8);
  }
}

// ---------- side panel ----------
function panel() {
  const best = SECT.map(() => null);
  let nNew = 0, nearNew = null;
  if (scan) for (const p of scan.points) {
    if (p[1] <= 0) continue;
    const k = Math.floor(((view(p[0]) + 22.5) % 360) / 45);
    if (best[k] === null || p[1] < best[k]) best[k] = p[1];
    if (isNew(p[0], p[1])) { nNew++; if (!nearNew || p[1] < nearNew[1]) nearNew = p; }
  }
  $('sect').innerHTML = SECT.map((n, k) =>
    '<tr><td>' + n + '</td><td>' + (best[k] === null ? '—' : best[k].toFixed(2) + ' m') + '</td></tr>').join('');
  if (learn) $('baseTxt').textContent = 'Learning the empty room… ' + learn.n + ' / ' + BASE_SCANS;
  else if (base) $('baseTxt').innerHTML = nNew
    ? '<span class="hot">' + nNew + ' new points</span>, nearest ' + nearNew[1].toFixed(2) + ' m at ' + view(nearNew[0]).toFixed(0) + '°'
    : 'Nothing new since you marked the room.';
  const fd = (((front - rot) % 360) + 360) % 360;
  $('rotTxt').textContent = 'lidar_front_deg: ' + Math.round(fd);
}

// ---------- empty-room baseline ----------
function feedBase(pts) {
  if (!learn) return;
  for (const p of pts) if (p[1] > 0) learn.bins[bin(p[0])].push(p[1]);
  if (++learn.n < BASE_SCANS) return;
  base = learn.bins.map(v => { if (!v.length) return null; v.sort((a, b) => a - b); return v[v.length >> 1]; });
  learn = null; $('base').classList.remove('on');
}
$('base').onclick = () => { learn = { n: 0, bins: Array.from({ length: 360 }, () => []) }; base = null; $('base').classList.add('on'); panel(); };
$('clear').onclick = () => { base = null; learn = null; $('base').classList.remove('on');
  $('baseTxt').textContent = "Step out of view and press it, then walk in: anything that wasn't there turns red."; draw(); panel(); };

// ---------- data ----------
function setStat(ok, txt) { $('dot').className = 'dot ' + (ok ? 'ok' : 'bad'); $('stxt').textContent = txt; }
async function poll() {
  if (paused || document.hidden || inflight) return;
  inflight = true;
  try {
    const j = await (await fetch('/api/lidar', { cache: 'no-store' })).json();
    if (j.ok) {
      scan = j; front = j.front_deg || 0;
      trail.push(j.points); if (trail.length > 12) trail.shift();
      feedBase(j.points);
      setStat(true, j.status.turns_per_s + ' turns/s · ' + j.points.length + ' points · ' + Math.round(j.age * 1000) + ' ms old');
    } else setStat(false, j.error || 'no data');
  } catch (e) { setStat(false, 'Stella is not answering'); }
  inflight = false; draw(); panel();
}
setInterval(poll, 125);

// ---------- controls ----------
RANGES.forEach(m => {
  const b = document.createElement('button'); b.textContent = m + ' m';
  b.onclick = () => { range = m; marks(); draw(); }; $('ranges').appendChild(b);
});
function marks() { [...$('ranges').children].forEach((b, i) => b.classList.toggle('on', RANGES[i] === range)); }
marks();
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; $('pause').classList.toggle('on', paused); };
$('center').onclick = () => { panX = panY = 0; draw(); };
['trail', 'lines', 'byInt'].forEach(id => $(id).onchange = draw);
$('rot').oninput = e => { rot = +e.target.value; draw(); panel(); };
$('flip').onchange = e => { flip = e.target.checked; draw(); panel(); };

function nearestPoint(mx, my) {
  if (!scan) return null;
  let best = null, bd = 12 * 12;
  for (const p of scan.points) {
    if (p[1] <= 0) continue;
    const [x, y] = toXY(p[0], p[1]), d = (x - mx) ** 2 + (y - my) ** 2;
    if (d < bd) { bd = d; best = p; }
  }
  return best;
}
const ptrs = new Map(); let drag = null, pinch = null;
cv.addEventListener('pointerdown', e => {
  cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.offsetX, e.offsetY]);
  if (ptrs.size === 1) drag = { x: e.offsetX, y: e.offsetY, px: panX, py: panY, moved: false };
  if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), r: range }; drag = null; }
});
cv.addEventListener('pointermove', e => {
  if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, [e.offsetX, e.offsetY]);
  if (pinch && ptrs.size === 2) {
    const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    range = Math.min(14, Math.max(0.5, pinch.r * pinch.d / Math.max(d, 1))); marks(); draw(); return;
  }
  if (drag) {
    const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) { drag.moved = true; cv.classList.add('drag'); }
    if (drag.moved) { panX = drag.px + dx; panY = drag.py + dy; draw(); }
    tip.style.display = 'none'; return;
  }
  const p = nearestPoint(e.offsetX, e.offsetY);
  if (p) {
    tip.innerHTML = view(p[0]).toFixed(1) + '° · <b>' + p[1].toFixed(2) + ' m</b> · echo ' + Math.round(p[2]) +
      (isNew(p[0], p[1]) ? ' · <span class="hot">new</span>' : '');
    tip.style.left = (e.offsetX + 14) + 'px'; tip.style.top = (e.offsetY + 14) + 'px'; tip.style.display = 'block';
  } else tip.style.display = 'none';
});
function release(e) {
  ptrs.delete(e.pointerId);
  if (drag && !drag.moved && e.type === 'pointerup') { pin = nearestPoint(e.offsetX, e.offsetY); draw(); }
  if (ptrs.size < 2) pinch = null;
  if (ptrs.size === 0) { drag = null; cv.classList.remove('drag'); }
}
cv.addEventListener('pointerup', release);
cv.addEventListener('pointercancel', release);
cv.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
cv.addEventListener('wheel', e => {
  e.preventDefault();
  range = Math.min(14, Math.max(0.5, range * (e.deltaY > 0 ? 1.15 : 1 / 1.15))); marks(); draw();
}, { passive: false });
cv.addEventListener('dblclick', () => { panX = panY = 0; draw(); });
window.addEventListener('resize', draw);
document.addEventListener('visibilitychange', poll);
draw(); panel(); poll();
</script>
</body>
</html>
"""
