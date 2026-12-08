// Tile renderer: tile type + rotation -> inline SVG, driven purely by carcassonne/tiles.json.
//
// Every tile is drawn in a 0..100 box in BOARD orientation. The rot-0 definition is first
// rotated into board sides by `tileGeometry` (the single rotation step), and everything that
// is drawn comes from that rotated geometry.

const SIDE_INDEX = { N: 0, E: 1, S: 2, W: 3 };

// corners clockwise from top-left; side i runs from corner i to corner i+1
const CORNER = [[0, 0], [100, 0], [100, 100], [0, 100]];
const MID = [[50, 0], [100, 50], [50, 100], [0, 50]];
const INWARD = [[0, 1], [-1, 0], [0, -1], [1, 0]];
const CENTER = [50, 50];

let DEFS = null;
let RAW = null;

export function setTileDefs(json) {
  RAW = json;
  DEFS = json.tiles;
  cache.clear();
}
export async function loadTileDefs(url = "/api/tiles") {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`tiles.json: HTTP ${res.status}`);
  setTileDefs(await res.json());
  return DEFS;
}
export const tileDefs = () => DEFS;
export const meeplesPerPlayer = () => (RAW && RAW.meeples_per_player) || 7;

/** rot-0 side index -> side index on the board after `rot` clockwise quarter turns. */
export function rotateSide(side, rot) {
  return (side + norm(rot)) % 4;
}
const norm = (r) => (((r | 0) % 4) + 4) % 4;

/** Rotated, board-frame description of a tile. The renderer draws only from this. */
export function tileGeometry(type, rot) {
  const def = DEFS && DEFS[type];
  if (!def) return null;
  const r = norm(rot);
  const toBoard = (edges) => edges.map((e) => rotateSide(SIDE_INDEX[e], r)).sort((a, b) => a - b);
  const g = { type, rot: r, name: def.name, cities: [], roads: [], monastery: false };
  for (const f of def.features) {
    if (f.type === "city") g.cities.push({ id: f.id, sides: toBoard(f.edges), shield: !!f.shield });
    else if (f.type === "road") g.roads.push({ id: f.id, sides: toBoard(f.edges) });
    else if (f.type === "monastery") g.monastery = true;
  }
  return g;
}

// ---------- geometry helpers ----------
const add = (p, q, k = 1) => [p[0] + q[0] * k, p[1] + q[1] * k];
const lerp = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
const unit = (p, q) => {
  const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy) || 1;
  return [dx / l, dy / l];
};
const f = (n) => +n.toFixed(2);
const pt = (p) => `${f(p[0])} ${f(p[1])}`;

/** A side replaced by an inward-bulging curve, as cubic control points from corner s to s+1. */
function sideCurve(s, depth, pull) {
  const p0 = CORNER[s], p1 = CORNER[(s + 1) % 4], t = unit(p0, p1), n = INWARD[s];
  return { from: p0, to: p1, c1: add(add(p0, n, depth), t, pull), c2: add(add(p1, n, depth), t, -pull) };
}

/** City region for a set of board sides -> {fill, walls[], anchor} */
function cityShape(sides, separateCaps) {
  const k = sides.length;
  if (k === 4) return { fill: "M0 0H100V100H0Z", walls: [], anchor: [50, 50] };

  const anchorFromSides = () => {
    let a = [0, 0];
    for (const s of sides) a = add(a, MID[s], 1 / k);
    return lerp(a, CENTER, 0.22);
  };

  if (k === 1) {
    const s = sides[0];
    const p0 = CORNER[s], p1 = CORNER[(s + 1) % 4], t = unit(p0, p1), n = INWARD[s];
    // caps on tiles with more than one city keep a field wedge at shared corners
    // (tangent at the corner is atan(depth/pull); < 45deg leaves a field wedge between two caps)
    const depth = separateCaps ? 27 : 30, pull = separateCaps ? 38 : 20;
    const c1 = add(add(p1, n, depth), t, -pull), c2 = add(add(p0, n, depth), t, pull);
    return {
      fill: `M${pt(p0)} L${pt(p1)} C${pt(c1)} ${pt(c2)} ${pt(p0)}Z`,
      walls: [`M${pt(p1)} C${pt(c1)} ${pt(c2)} ${pt(p0)}`],
      anchor: anchorFromSides(),
    };
  }

  if (k === 2 && (sides[1] - sides[0]) === 2) {
    // one band joining two opposite sides; the two other sides become pinched curves
    const a = sides[0];
    const s1 = sideCurve((a + 1) % 4, 32, 30), s3 = sideCurve((a + 3) % 4, 32, 30);
    const fill = `M${pt(CORNER[a])} L${pt(CORNER[(a + 1) % 4])} C${pt(s1.c1)} ${pt(s1.c2)} ${pt(s1.to)}` +
      ` L${pt(CORNER[(a + 3) % 4])} C${pt(s3.c1)} ${pt(s3.c2)} ${pt(s3.to)}Z`;
    return {
      fill,
      walls: [`M${pt(s1.from)} C${pt(s1.c1)} ${pt(s1.c2)} ${pt(s1.to)}`, `M${pt(s3.from)} C${pt(s3.c1)} ${pt(s3.c2)} ${pt(s3.to)}`],
      anchor: anchorFromSides(),
    };
  }

  if (k === 2) {
    // two adjacent sides: run first -> first+1 around their shared corner
    const first = (sides[1] - sides[0]) === 1 ? sides[0] : sides[1];
    const start = CORNER[first], shared = CORNER[(first + 1) % 4], end = CORNER[(first + 2) % 4];
    const ctl = lerp(CENTER, shared, 0.25);
    return {
      fill: `M${pt(start)} L${pt(shared)} L${pt(end)} Q${pt(ctl)} ${pt(start)}Z`,
      walls: [`M${pt(end)} Q${pt(ctl)} ${pt(start)}`],
      anchor: anchorFromSides(),
    };
  }

  // k === 3: everything except one side, which becomes an inward curve
  const missing = [0, 1, 2, 3].find((s) => !sides.includes(s));
  const c = sideCurve(missing, 34, 22);
  let d = `M${pt(CORNER[(missing + 1) % 4])}`;
  for (let i = 2; i <= 4; i++) d += ` L${pt(CORNER[(missing + i) % 4])}`;
  d += ` C${pt(c.c1)} ${pt(c.c2)} ${pt(c.to)}Z`;
  return { fill: d, walls: [`M${pt(c.from)} C${pt(c.c1)} ${pt(c.c2)} ${pt(c.to)}`], anchor: anchorFromSides() };
}

function roadPath(sides) {
  if (sides.length === 2) {
    const [a, b] = sides;
    if (b - a === 2) return `M${pt(MID[a])} L${pt(MID[b])}`;
    // quarter circle around the shared corner
    const k = 0.5523;
    return `M${pt(MID[a])} C${pt(lerp(MID[a], CENTER, k))} ${pt(lerp(MID[b], CENTER, k))} ${pt(MID[b])}`;
  }
  // a road that ends on this tile runs to the centre (junction / monastery / under a city wall)
  return sides.map((s) => `M${pt(MID[s])} L50 50`).join(" ");
}

const SHIELD_PATH = "M-1 -1.1 H1 V0.05 C1 0.62 0.5 0.98 0 1.15 C-0.5 0.98 -1 0.62 -1 0.05Z";

function shieldMarkup(at, size) {
  return `<g class="t-shield" transform="translate(${f(at[0])} ${f(at[1])}) scale(${size})">` +
    `<path d="${SHIELD_PATH}" fill="#24418f" stroke="#f4ead2" stroke-width="0.16"/>` +
    `<path d="M0 -0.75 L0.22 -0.18 L0.8 -0.18 L0.33 0.16 L0.5 0.72 L0 0.38 L-0.5 0.72 L-0.33 0.16 L-0.8 -0.18 L-0.22 -0.18Z" fill="#f4ead2"/></g>`;
}

function monasteryMarkup() {
  // cloister garth + chapel with a bell turret (original, simplified)
  return `<g class="t-monastery">` +
    `<circle cx="50" cy="52" r="27" fill="#86b25a" stroke="#3f5f26" stroke-width="1.4" stroke-dasharray="3 2.4"/>` +
    `<rect x="35" y="45" width="30" height="21" rx="1.5" fill="#efe3c8" stroke="#3a2a1d" stroke-width="2"/>` +
    `<path d="M32 46.5 L50 33 L68 46.5Z" fill="#9b3d2a" stroke="#3a2a1d" stroke-width="2" stroke-linejoin="round"/>` +
    `<rect x="45.5" y="22" width="9" height="15" fill="#efe3c8" stroke="#3a2a1d" stroke-width="2"/>` +
    `<path d="M44 23 L50 16 L56 23Z" fill="#9b3d2a" stroke="#3a2a1d" stroke-width="1.8" stroke-linejoin="round"/>` +
    `<path d="M46.5 66 V57 a3.5 3.5 0 0 1 7 0 V66Z" fill="#3a2a1d"/>` +
    `<circle cx="50" cy="28.5" r="1.8" fill="#3a2a1d"/></g>`;
}

function junctionMarkup() {
  // small village at the end of roads
  return `<g class="t-junction">` +
    `<circle cx="50" cy="50" r="11.5" fill="#d9c79f" stroke="#3a2a1d" stroke-width="2"/>` +
    `<rect x="44.5" y="48" width="11" height="8" fill="#efe3c8" stroke="#3a2a1d" stroke-width="1.6"/>` +
    `<path d="M43 48.5 L50 42.5 L57 48.5Z" fill="#9b3d2a" stroke="#3a2a1d" stroke-width="1.6" stroke-linejoin="round"/></g>`;
}

const cache = new Map();

/** Inner SVG markup for a tile in a 0..100 box (no <svg> wrapper). */
export function tileInner(type, rot) {
  const key = `${type}:${norm(rot)}`;
  if (cache.has(key)) return cache.get(key);
  const g = tileGeometry(type, rot);
  if (!g) {
    const unknown = `<rect width="100" height="100" fill="#333"/><text x="50" y="62" font-size="36" text-anchor="middle" fill="#aaa">?</text>`;
    return unknown;
  }
  let s = `<rect width="100" height="100" fill="url(#cz-field)"/>`;

  // roads first so city walls and buildings sit on top of their dead ends
  const singleRoads = g.roads.filter((r) => r.sides.length === 1).length;
  for (const r of g.roads) {
    const d = roadPath(r.sides);
    s += `<path d="${d}" fill="none" stroke="#3a2a1d" stroke-width="15" stroke-linecap="butt"/>`;
    s += `<path d="${d}" fill="none" stroke="#eadcb9" stroke-width="10" stroke-linecap="butt"/>`;
    s += `<path d="${d}" fill="none" stroke="#c9b68c" stroke-width="1.2" stroke-dasharray="4 5"/>`;
  }

  const separate = g.cities.length > 1;
  let coversCentre = false;
  for (const c of g.cities) {
    const shape = cityShape(c.sides, separate);
    if (c.sides.length >= 3 || (c.sides.length === 2 && c.sides[1] - c.sides[0] === 2)) coversCentre = true;
    s += `<path d="${shape.fill}" fill="url(#cz-city)"/>`;
    for (const w of shape.walls) {
      s += `<path d="${w}" fill="none" stroke="#3a2a1d" stroke-width="4.5" stroke-linecap="round"/>`;
      s += `<path d="${w}" fill="none" stroke="#f0dcae" stroke-width="1.4" stroke-dasharray="3.2 2.2" stroke-linecap="butt"/>`;
    }
    if (c.shield) s += shieldMarkup(shape.anchor, c.sides.length === 1 ? 6 : 8.5);
  }

  if (g.monastery) s += monasteryMarkup();
  else if (singleRoads > 0 && !coversCentre) s += junctionMarkup();

  s += `<rect x="0.5" y="0.5" width="99" height="99" fill="none" stroke="#0b0f0c" stroke-opacity="0.45" stroke-width="1"/>`;
  cache.set(key, s);
  return s;
}

/** Shared pattern defs, injected once per document (all tile SVGs reference them). */
const DEFS_MARKUP = `<defs>
    <pattern id="cz-field" patternUnits="userSpaceOnUse" width="12" height="12">
      <rect width="12" height="12" fill="#5f8f3c"/>
      <path d="M2 9 l2 -3 M8 4 l2 -3" stroke="#77a84e" stroke-width="1.3" stroke-linecap="round"/>
      <circle cx="9" cy="10" r="0.8" fill="#4e7a30"/>
    </pattern>
    <pattern id="cz-city" patternUnits="userSpaceOnUse" width="14" height="12">
      <rect width="14" height="12" fill="#d8b47a"/>
      <path d="M1 6 h5 l-2.5 -3z" fill="#b5653f"/>
      <path d="M8 12 h5 l-2.5 -3z" fill="#b5653f"/>
      <rect x="1.5" y="6" width="4" height="3" fill="#ecd6a6"/>
      <rect x="8.5" y="0" width="4" height="1.6" fill="#ecd6a6"/>
    </pattern>
  </defs>`;

export function ensureTileDefs(doc = document) {
  if (doc.getElementById("cz-tile-defs")) return;
  const holder = doc.createElement("div");
  holder.innerHTML = `<svg id="cz-tile-defs" aria-hidden="true" style="position:absolute;width:0;height:0;overflow:hidden">${DEFS_MARKUP}</svg>`;
  doc.body.prepend(holder.firstElementChild);
}

/** Self-contained SVG document (defs inlined) — usable as an <img>/canvas image source. */
export function tileSVGDocument(type, rot = 0, size = 256) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 100 100">${DEFS_MARKUP}${tileInner(type, rot)}</svg>`;
}

// ---------- meeples ----------
// Classic meeple silhouette: small round head, broad sloping arms, stout legs. Fits x -12..12, y -11.4..12.
export const MEEPLE_PATH =
  "M0 -11.4 C2.3 -11.4 4.1 -9.6 4.1 -7.3 C4.1 -6.1 3.6 -5.1 2.8 -4.4 C5.9 -3.9 9.1 -2.8 10.8 -1.4 C12.1 -0.3 11.8 2.1 10.2 2.6 C8.8 3 6.6 2.4 5 1.8 C5.7 4.7 7.5 8.2 8.9 10.3 C9.5 11.3 9 12 8 12 " +
  "L2.8 12 C2.1 12 1.8 11.7 1.5 11.1 L0 6.4 L-1.5 11.1 C-1.8 11.7 -2.1 12 -2.8 12 " +
  "L-8 12 C-9 12 -9.5 11.3 -8.9 10.3 C-7.5 8.2 -5.7 4.7 -5 1.8 C-6.6 2.4 -8.8 3 -10.2 2.6 C-11.8 2.1 -12.1 -0.3 -10.8 -1.4 C-9.1 -2.8 -5.9 -3.9 -2.8 -4.4 C-3.6 -5.1 -4.1 -6.1 -4.1 -7.3 C-4.1 -9.6 -2.3 -11.4 0 -11.4Z";

export function luminance(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || "");
  if (!m) return 0.5;
  const n = parseInt(m[1], 16);
  const ch = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => {
    v /= 255;
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
}
