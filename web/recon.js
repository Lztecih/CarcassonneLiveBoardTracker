// Canvas board views. Two roles share one geometry:
//   "recon"  — the reconstruction drawn from state (tile art, meeples, ghosts, marks)
//   "camera" — the straightened camera image (/board.jpg) with the same marks
// Every cell edge lands on a whole device pixel: cell size is an integer and the
// origin is rounded, so tiles butt with no seams and both panes line up exactly.
import { faceImage } from "./art.js";
import { MEEPLE_PATH, luminance } from "./tiles.js";

const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const MEEPLE = typeof Path2D !== "undefined" ? new Path2D(MEEPLE_PATH) : null;

// ---------------------------------------------------------------- colour helpers
function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || "");
  const n = m ? parseInt(m[1], 16) : 0x888888;
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function shade(hex, k) {           // k<0 darker, k>0 lighter
  const c = hexToRgb(hex).map((v) => (k < 0 ? v * (1 + k) : v + (255 - v) * k));
  return `rgb(${c.map((v) => Math.round(Math.max(0, Math.min(255, v)))).join(",")})`;
}

// ---------------------------------------------------------------- meeple with volume
/**
 * Standing figure seen slightly from above: thickness (darker, extruded up-right),
 * front face with a top-lit gradient, a rim highlight and a soft contact shadow.
 * Farmers lie flat with a thinner slab and a wide, flat shadow.
 * (cx, cy) is the figure's centre; h its height in device pixels.
 */
export function drawMeeple(ctx, cx, cy, h, color, lying = false) {
  if (!MEEPLE) return;
  const s = h / 24;
  const dark = luminance(color) < 0.06;
  const outline = dark ? "rgba(235,235,235,.85)" : "rgba(10,12,14,.85)";
  ctx.save();

  // contact shadow
  const sh = lying
    ? { x: cx + h * 0.06, y: cy + h * 0.12, rx: h * 0.62, ry: h * 0.42 }
    : { x: cx + h * 0.1, y: cy + h * 0.44, rx: h * 0.5, ry: h * 0.17 };
  ctx.save();
  ctx.translate(sh.x, sh.y);
  ctx.scale(1, sh.ry / sh.rx);
  const g = ctx.createRadialGradient(0, 0, 0, 0, 0, sh.rx);
  g.addColorStop(0, "rgba(0,0,0,.55)");
  g.addColorStop(0.55, "rgba(0,0,0,.3)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(0, 0, sh.rx, 0, Math.PI * 2); ctx.fill();
  ctx.restore();

  ctx.translate(cx, cy);
  if (lying) ctx.rotate(Math.PI / 2);
  ctx.scale(s, s);
  // thickness: extrude toward the back (up-right on screen)
  const depth = lying ? 2.4 : 3.6;                 // in figure units (thin enough to keep the silhouette at 20 px)
  const dir = lying ? [0.95, -0.3] : [0.35, -0.95]; // lying: rotated frame -> screen (0.3, 0.95), the slab edge below the face
  ctx.fillStyle = shade(color, -0.45);
  const steps = Math.max(3, Math.ceil(depth * s));
  for (let i = steps; i >= 1; i--) {
    const t = (depth * i) / steps;
    ctx.save(); ctx.translate(dir[0] * t, dir[1] * t); ctx.fill(MEEPLE); ctx.restore();
  }
  // back edge outline for crisp separation from the tile
  ctx.save(); ctx.translate(dir[0] * depth, dir[1] * depth);
  ctx.lineWidth = 1.3 / s; ctx.strokeStyle = outline; ctx.stroke(MEEPLE); ctx.restore();

  // front face
  const fg = lying ? ctx.createLinearGradient(-12, 0, 12, 0) : ctx.createLinearGradient(0, -11, 0, 12);
  fg.addColorStop(0, shade(color, 0.32));
  fg.addColorStop(0.45, color);
  fg.addColorStop(1, shade(color, -0.22));
  ctx.fillStyle = fg;
  ctx.fill(MEEPLE);
  ctx.lineWidth = Math.max(1.4 / s, 0.9);
  ctx.strokeStyle = outline;
  ctx.stroke(MEEPLE);
  // rim highlight on head and shoulder
  ctx.strokeStyle = "rgba(255,255,255,.7)";
  ctx.lineWidth = Math.max(1 / s, 0.9);
  ctx.lineCap = "round";
  ctx.beginPath(); ctx.arc(0, -7.3, 2.7, Math.PI * 1.05, Math.PI * 1.6); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-9.2, -0.4); ctx.quadraticCurveTo(-6.6, -2.2, -3.8, -3); ctx.stroke();
  ctx.restore();
}

// ---------------------------------------------------------------- view
export class BoardView {
  constructor(canvas, role, { onHover } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.role = role;
    this.state = null;
    this.colors = {};
    this.win = null;            // current (possibly tweening) window {x, y, w, h} in cells
    this.target = null;
    this.forcedCell = 0;        // shared integer cell size (device px), set by the controller
    this.hover = null;
    this.highlight = [];
    this.grid = false;
    this.bitmap = null;         // camera image
    this.bitmapView = null;
    this.tiles = new Map();     // camera pane: "x,y" -> where that tile lies in the picture (see setCamera)
    this.pre = new Map();       // prerendered rotated faces at the current cell size
    this.preCell = 0;
    this.anims = [];            // {kind, x, y, t0, dur, color}
    this.dirty = true;
    this.raf = 0;
    this.knownTiles = null;
    this.lastFlashId = null;
    this.emptyText = "";
    canvas.addEventListener("pointermove", (e) => onHover && onHover(this.cellAt(e)));
    canvas.addEventListener("pointerleave", () => onHover && onHover(null));
  }

  // ---- inputs
  setState(state, { animate }) {
    this.state = state;
    for (const p of state.players || []) this.colors[p.id] = p.color;
    if (this.role === "recon") {
      const tiles = state.board?.tiles || [];
      const keys = new Set(tiles.map((t) => `${t.x},${t.y}`));
      if (this.knownTiles && animate && !reduceMotion()) {
        for (const t of tiles) if (!this.knownTiles.has(`${t.x},${t.y}`)) this.anims.push({ kind: "drop", x: t.x, y: t.y, t0: performance.now(), dur: 450 });
      }
      this.knownTiles = keys;
      // newest score event -> flash its cells
      const evs = state.events || [];
      let sc = null;
      for (let i = evs.length - 1; i >= 0; i--) if (evs[i].kind === "score") { sc = evs[i]; break; }
      const id = sc ? sc.id : -1;
      if (this.lastFlashId !== null && animate && id > this.lastFlashId) {
        for (const [x, y] of sc.cells || []) this.anims.push({ kind: "flash", x, y, t0: performance.now(), dur: 1800, color: this.colors[sc.player] || "#ffd166" });
      }
      this.lastFlashId = id;
    }
    this.invalidate();
  }
  setWindow(w, animate) {
    const t = { x: w.min_x, y: w.min_y, w: w.cols, h: w.rows };
    if (this.target && ["x", "y", "w", "h"].every((k) => this.target[k] === t[k])) return;
    this.target = t;
    if (!this.win || !animate || reduceMotion()) this.win = { ...t };
    this.invalidate();
  }
  setCamera(bitmap, view) {
    const old = this.bitmap;
    this.bitmap = bitmap; this.bitmapView = view;
    // view.tiles: [x, y, cx, cy, degrees, box] = a tile's cell, its centre in cells, its turn, and
    // whether that is the tile detector's box (else the lattice cell moved by the art alignment)
    this.tiles = new Map();
    for (const [x, y, cx, cy, deg, box] of view?.tiles || []) {
      const a = (deg * Math.PI) / 180;
      this.tiles.set(`${x},${y}`, { x, y, cx, cy, c: Math.cos(a), s: Math.sin(a), box });
    }
    if (old && old !== bitmap && old.close) old.close();
    this.invalidate();
  }
  setHover(cell) { this.hover = cell; this.invalidate(); }
  setHighlight(cells) { this.highlight = cells || []; this.invalidate(); }
  setGrid(on) { this.grid = on; this.invalidate(); }
  setEmptyText(t) { if (t !== this.emptyText) { this.emptyText = t; this.invalidate(); } }
  invalidate() {
    this.dirty = true;
    if (!this.raf) this.raf = requestAnimationFrame(() => this.frame());
  }

  // ---- geometry (all in device pixels)
  sizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const r = this.canvas.getBoundingClientRect();
    const W = Math.max(1, Math.round(r.width * dpr)), H = Math.max(1, Math.round(r.height * dpr));
    if (this.canvas.width !== W || this.canvas.height !== H) { this.canvas.width = W; this.canvas.height = H; }
    return { W, H, dpr };
  }
  /** integer cell size this view would choose on its own */
  naturalCell() {
    if (!this.target) return 0;
    const r = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    return Math.max(4, Math.floor(Math.min((r.width * dpr) / this.target.w, (r.height * dpr) / this.target.h)));
  }
  geom() {
    const { W, H } = this.sizeCanvas();
    const w = this.win;
    if (!w) return null;
    // own fit for the (possibly tweening) window; a shared cell from the controller can only shrink it
    let cell = Math.floor(Math.min(W / w.w, H / w.h));
    if (this.forcedCell) cell = Math.min(cell, this.forcedCell);
    cell = Math.max(4, cell);
    const cx = w.x + w.w / 2, cy = w.y + w.h / 2;
    const ox = Math.round(W / 2 - cx * cell), oy = Math.round(H / 2 - cy * cell);
    return { W, H, cell, ox, oy, px: (x) => ox + x * cell, py: (y) => oy + y * cell };
  }
  cellAt(e) {
    const g = this.lastGeom;
    if (!g) return null;
    const r = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const fx = ((e.clientX - r.left) * dpr - g.ox) / g.cell, fy = ((e.clientY - r.top) * dpr - g.oy) / g.cell;
    for (const t of this.tiles.values()) {      // camera pane: the tile under the pointer, where it lies
      const dx = fx - t.cx, dy = fy - t.cy;
      if (Math.abs(dx * t.c + dy * t.s) <= 0.5 && Math.abs(dy * t.c - dx * t.s) <= 0.5) return [t.x, t.y];
    }
    const x = Math.floor(fx), y = Math.floor(fy);
    const w = this.target;
    if (!w || x < w.x || y < w.y || x >= w.x + w.w || y >= w.y + w.h) return null;
    return [x, y];
  }

  /** the square that marks cell (x, y), in cells: in the camera pane the tile where it lies in the
      picture, else the lattice cell itself */
  square(x, y) {
    return this.tiles.get(`${x},${y}`) || { cx: x + 0.5, cy: y + 0.5, c: 1, s: 0 };
  }
  /** start a path round that square, `inset` device px inside it */
  trace(x, y, { cell, px, py }, inset = 0) {
    const { cx, cy, c, s } = this.square(x, y);
    const h = cell / 2 - inset, X = px(cx), Y = py(cy), ctx = this.ctx;
    ctx.beginPath();
    for (const [u, v] of [[-h, -h], [h, -h], [h, h], [-h, h]]) ctx.lineTo(X + u * c - v * s, Y + u * s + v * c);
    ctx.closePath();
  }
  /** top-left corner of that square, for the tags and flags drawn on it */
  corner(x, y, { cell, px, py }) {
    const { cx, cy } = this.square(x, y);
    return [px(cx) - cell / 2, py(cy) - cell / 2];
  }

  // ---- drawing
  frame() {
    this.raf = 0;
    const now = performance.now();
    let again = false;
    if (this.win && this.target) {
      for (const k of ["x", "y", "w", "h"]) {
        const d = this.target[k] - this.win[k];
        if (Math.abs(d) < 0.01) this.win[k] = this.target[k];
        else { this.win[k] += d * 0.16; again = true; }
      }
    }
    this.anims = this.anims.filter((a) => now - a.t0 < a.dur);
    if (this.anims.length) again = true;
    this.draw(now);
    if (again) this.raf = requestAnimationFrame(() => this.frame());
  }

  face(type, rot, cell) {
    if (cell !== this.preCell) { this.pre.clear(); this.preCell = cell; }
    const f = faceImage(type);
    if (!f) return null;
    const key = `${f.key}|${rot}`;
    let c = this.pre.get(key);
    if (!c) {
      c = document.createElement("canvas");
      c.width = c.height = cell;
      const x = c.getContext("2d");
      x.imageSmoothingEnabled = true;
      x.imageSmoothingQuality = "high";
      x.fillStyle = "#6b8a3e";
      x.fillRect(0, 0, cell, cell);
      x.translate(cell / 2, cell / 2);
      x.rotate(((rot % 4) * Math.PI) / 2);
      x.drawImage(f.img, -cell / 2, -cell / 2, cell, cell);
      this.pre.set(key, c);
    }
    return c;
  }

  draw(now) {
    const ctx = this.ctx;
    const g = this.geom();
    this.lastGeom = g;
    const { W, H } = this.sizeCanvas();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!g) { this.drawEmpty(W, H); return; }
    const { cell, px, py } = g;
    const s = this.state;

    if (this.role === "camera") {
      if (this.bitmap && this.bitmapView) {
        const v = this.bitmapView;
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(this.bitmap, px(v.min_x), py(v.min_y), v.cols * cell, v.rows * cell);
      } else this.drawEmpty(W, H);
      if (this.grid && this.target) this.drawGrid(g);
    } else {
      const tiles = s?.board?.tiles || [];
      if (!tiles.length) this.drawEmpty(W, H);
      this.drawGhosts(g);
      this.drawDead(g);
      for (const t of tiles) {
        const img = this.face(t.type, t.rot, cell);
        const x = px(t.x), y = py(t.y);
        const drop = this.anims.find((a) => a.kind === "drop" && a.x === t.x && a.y === t.y);
        if (drop) {
          const k = Math.min(1, (now - drop.t0) / drop.dur);
          const e = 1 - (1 - k) ** 3;
          const sc = 1.18 - 0.18 * e;
          ctx.save();
          ctx.globalAlpha = Math.min(1, k * 1.6);
          ctx.translate(x + cell / 2, y + cell / 2);
          ctx.scale(sc, sc);
          if (img) ctx.drawImage(img, -cell / 2, -cell / 2);
          ctx.restore();
          continue;
        }
        if (img && t.tentative) {
          // not committed yet: drawn faded and desaturated
          ctx.save(); ctx.filter = "saturate(.35) brightness(.92)"; ctx.drawImage(img, x, y); ctx.restore();
          ctx.fillStyle = "rgba(20,30,40,.18)"; ctx.fillRect(x, y, cell, cell);
        } else if (img) ctx.drawImage(img, x, y);
        else { ctx.fillStyle = "#2b3a2a"; ctx.fillRect(x, y, cell, cell); }
      }
      this.drawHidden(g, tiles);
      // deliberate, uniform cardboard edge on every placed tile
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(25,20,12,.45)";
      ctx.beginPath();
      for (const t of tiles) ctx.rect(px(t.x) + 0.5, py(t.y) + 0.5, cell - 1, cell - 1);
      ctx.stroke();
      // score flash
      for (const a of this.anims) {
        if (a.kind !== "flash") continue;
        const k = (now - a.t0) / a.dur;
        ctx.globalAlpha = reduceMotion() ? 0.4 : 0.6 * (1 - k) * (0.6 + 0.4 * Math.cos(k * Math.PI * 4));
        ctx.fillStyle = a.color;
        ctx.fillRect(px(a.x), py(a.y), cell, cell);
        ctx.globalAlpha = 1;
      }
      // meeples
      for (const m of s?.board?.meeples || []) {
        // pose as seen by the camera when it could tell; otherwise farmers lie, everyone else stands
        const lying = typeof m.lying === "boolean" ? m.lying : m.feature_type === "field";
        drawMeeple(ctx, px(m.x) + m.u * cell, py(m.y) + m.v * cell, Math.max(16, cell * 0.5), this.colors[m.player] || "#bbb", lying);
      }
    }
    this.drawMarks(g);
  }

  drawEmpty(W, H) {
    if (!this.emptyText) return;
    const ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    ctx.fillStyle = "#7f8c98";
    ctx.font = `${Math.round(22 * dpr)}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(this.emptyText, W / 2, H / 2);
  }

  drawGrid(g) {
    const { cell, px, py } = g;
    const ctx = this.ctx, w = this.target;
    ctx.strokeStyle = "rgba(255,255,255,.42)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= w.w; i++) { const x = px(w.x + i) + 0.5; ctx.moveTo(x, py(w.y)); ctx.lineTo(x, py(w.y + w.h)); }
    for (let j = 0; j <= w.h; j++) { const y = py(w.y + j) + 0.5; ctx.moveTo(px(w.x), y); ctx.lineTo(px(w.x + w.w), y); }
    ctx.stroke();
    // each tile where it lies: orange = the tile detector's box, white = the lattice cell moved by the art alignment
    ctx.lineWidth = Math.max(1.5, cell * 0.025);
    for (const t of this.tiles.values()) {
      ctx.strokeStyle = t.box ? "#ffa500" : "rgba(255,255,255,.9)";
      this.trace(t.x, t.y, g, 1);
      ctx.stroke();
    }
  }

  drawGhosts({ cell, px, py }) {
    const s = this.state;
    const cells = new Map();
    for (const a of s?.aside || []) {
      if (a.status !== "drawn") continue;
      for (const p of a.placements || []) {
        const k = `${p.x},${p.y}`;
        if (!cells.has(k)) cells.set(k, { x: p.x, y: p.y, type: a.type, rot: p.rot, n: 0 });
        cells.get(k).n++;
      }
    }
    const ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    for (const c of cells.values()) {
      const x = px(c.x), y = py(c.y);
      const img = this.face(c.type, c.rot, cell);
      ctx.globalAlpha = 0.3;
      if (img) ctx.drawImage(img, x, y);
      ctx.globalAlpha = 1;
      ctx.fillStyle = "rgba(255,207,90,.08)";
      ctx.fillRect(x, y, cell, cell);
      const lw = Math.max(2, Math.round(cell * 0.035));
      ctx.lineWidth = lw;
      ctx.strokeStyle = "#ffcf5a";
      ctx.setLineDash([lw * 3, lw * 2]);
      ctx.strokeRect(x + lw, y + lw, cell - 2 * lw, cell - 2 * lw);
      ctx.setLineDash([]);
      if (c.n > 1 && cell >= 48) this.label(`×${c.n}`, x + cell - lw * 3, y + lw * 3 + 7 * dpr, "#ffcf5a", Math.max(11 * dpr, cell * 0.17), "right");
    }
  }

  /** a tile was laid where the camera cannot read it: dashed placeholder with "?" until its type arrives */
  drawHidden({ cell, px, py }, tiles) {
    const moves = this.state?.moves;
    if (!Array.isArray(moves)) return;
    const taken = new Set(tiles.map((t) => `${t.x},${t.y}`));
    const ctx = this.ctx;
    for (const m of moves) {
      if (m.board_moved || !Array.isArray(m.cell) || m.type != null) continue;
      const [cx, cy] = m.cell;
      if (taken.has(`${cx},${cy}`)) continue;
      const x = px(cx), y = py(cy);
      const lw = Math.max(2, Math.round(cell * 0.035));
      ctx.save();
      ctx.fillStyle = "rgba(40, 48, 58, .85)";
      ctx.fillRect(x, y, cell, cell);
      ctx.lineWidth = lw;
      ctx.strokeStyle = this.colors[m.player] || "#c9d2da";
      ctx.setLineDash([lw * 3, lw * 2]);
      ctx.strokeRect(x + lw, y + lw, cell - 2 * lw, cell - 2 * lw);
      ctx.setLineDash([]);
      ctx.fillStyle = "#e9eef2";
      ctx.font = `900 ${Math.round(cell * 0.5)}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("?", x + cell / 2, y + cell / 2 + cell * 0.03);
      ctx.restore();
    }
  }

  drawDead({ cell, px, py }) {
    const s = this.state;
    if (!s || (s.bag && s.bag.remaining === 0) || s.turn?.phase === "over") return;
    const ctx = this.ctx;
    ctx.strokeStyle = "rgba(255,111,97,.4)";
    ctx.lineWidth = Math.max(2, cell * 0.035);
    ctx.lineCap = "round";
    for (const f of s.board?.frontier || []) {
      if (!f.dead) continue;
      const x = px(f.x) + cell / 2, y = py(f.y) + cell / 2, r = cell * 0.12;
      ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke();
    }
  }

  label(text, x, y, color, size, align = "left") {
    const ctx = this.ctx;
    ctx.font = `800 ${Math.round(size)}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
    ctx.textAlign = align; ctx.textBaseline = "middle";
    ctx.lineWidth = Math.max(3, size * 0.25); ctx.strokeStyle = "rgba(0,0,0,.85)"; ctx.lineJoin = "round";
    ctx.strokeText(text, x, y);
    ctx.fillStyle = color; ctx.fillText(text, x, y);
  }

  /** marks shared by both panes: last placed tile, low-confidence flags, highlights, hover */
  drawMarks(g) {
    const { cell } = g;
    const ctx = this.ctx;
    const s = this.state;
    const tiles = s?.board?.tiles || [];
    const lw = Math.max(3, Math.round(cell * 0.05));
    // tentative tile: dashed white/ink outline + "TENTATIVE" tag (takes precedence over the last-placed ring)
    for (const t of tiles) {
      if (!t.tentative) continue;
      const [x, y] = this.corner(t.x, t.y, g);
      const tw = Math.max(2, Math.round(cell * 0.035));
      ctx.save();
      this.trace(t.x, t.y, g, tw);
      ctx.lineWidth = tw + 2; ctx.strokeStyle = "rgba(0,0,0,.8)";
      ctx.stroke();
      ctx.lineWidth = tw; ctx.strokeStyle = "#f4f7fb";
      ctx.setLineDash([tw * 3, tw * 2.2]);
      ctx.stroke();
      ctx.setLineDash([]);
      const fs = Math.max(9, Math.round(cell * 0.13));
      ctx.font = `800 ${fs}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
      const label = cell >= 46 ? "TENTATIVE" : "TENT.";
      const lw2 = Math.min(cell - 4 * tw, ctx.measureText(label).width + fs * 0.8);
      const bx = x + (cell - lw2) / 2, by = y + cell - tw * 2 - fs * 1.5;
      ctx.fillStyle = "rgba(12,16,20,.88)";
      ctx.fillRect(bx, by, lw2, fs * 1.4);
      ctx.fillStyle = "#f4f7fb"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(label, bx + lw2 / 2, by + fs * 0.72, lw2 - 4);
      ctx.restore();
    }
    const last = tiles.find((t) => t.last && !t.tentative);
    if (last) {
      this.trace(last.x, last.y, g, lw / 2);
      ctx.lineWidth = lw + 2; ctx.strokeStyle = "rgba(0,0,0,.75)";
      ctx.stroke();
      ctx.lineWidth = lw; ctx.strokeStyle = this.colors[last.player] || "#ffcf5a";
      ctx.stroke();
      this.trace(last.x, last.y, g, lw * 1.4);
      ctx.lineWidth = Math.max(1, lw / 3); ctx.strokeStyle = "#fff";
      ctx.stroke();
    }
    // conf < 0.5: amber corner flag with "?"
    for (const t of tiles) {
      if (!(typeof t.conf === "number" && t.conf < 0.5)) continue;
      const [x0, y] = this.corner(t.x, t.y, g);
      const x = x0 + cell, f = Math.max(16, Math.round(cell * 0.3));
      ctx.fillStyle = "#ffb020";
      ctx.beginPath(); ctx.moveTo(x - f, y); ctx.lineTo(x, y); ctx.lineTo(x, y + f); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = "rgba(0,0,0,.7)"; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = "#1a1204";
      ctx.font = `900 ${Math.round(f * 0.5)}px ui-sans-serif, system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("?", x - f * 0.3, y + f * 0.3);
    }
    for (const [hx, hy] of this.highlight) {
      ctx.lineWidth = lw + 1; ctx.strokeStyle = "#fff";
      ctx.fillStyle = "rgba(255,255,255,.14)";
      this.trace(hx, hy, g);
      ctx.fill();
      this.trace(hx, hy, g, lw / 2);
      ctx.stroke();
    }
    if (this.hover) {
      const [hx, hy] = this.hover;
      const [x, y] = this.corner(hx, hy, g);
      this.trace(hx, hy, g, 1);
      ctx.lineWidth = lw + 2; ctx.strokeStyle = "rgba(0,0,0,.8)";
      ctx.stroke();
      ctx.lineWidth = lw; ctx.strokeStyle = "#7fe3ff";
      ctx.stroke();
      const dpr = window.devicePixelRatio || 1;
      this.label(`${hx},${hy}`, x + lw * 2, y + cell - lw * 2 - 6 * dpr, "#7fe3ff", Math.max(11 * dpr, cell * 0.15));
    }
  }
}
