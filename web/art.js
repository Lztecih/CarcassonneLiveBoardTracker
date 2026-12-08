// Tile face images: the server's photographic art (/art/<edition>/<TYPE>.png, rot 0)
// with the vector renderer as a fallback when no edition (or a single face) is available.
import { tileSVGDocument } from "./tiles.js";

const listeners = new Set();
const images = new Map();      // key -> {img, ready, failed}
let editions = [];
let edition = null;            // null => vector

export const onArtChange = (fn) => listeners.add(fn);
const notify = () => listeners.forEach((fn) => fn());

export async function initArt() {
  try {
    const res = await fetch("/api/art");
    if (res.ok) editions = (await res.json()).editions || [];
  } catch (e) { editions = []; }
  edition = editions[0] || null;
  return editions;
}

/** Follow the edition the vision detected (state.meta.art); ignored when not installed. */
export function setEdition(ed) {
  const want = ed && editions.includes(ed) ? ed : (editions[0] || null);
  if (want !== edition) { edition = want; notify(); }
}

/** URL for an <img> of the face at rot 0 (art when available, else an SVG data URL). */
export function faceURL(type) {
  const rec = edition && images.get(`${edition}/${type}`);
  if (edition && !(rec && rec.failed)) return `/art/${edition}/${type}.png`;
  return vectorURL(type);
}

const vecURLs = new Map();
function vectorURL(type) {
  if (!vecURLs.has(type)) vecURLs.set(type, "data:image/svg+xml;charset=utf-8," + encodeURIComponent(tileSVGDocument(type, 0, 256)));
  return vecURLs.get(type);
}

/**
 * Decoded face image for canvas drawing, or null while loading (a redraw is
 * requested through onArtChange when it arrives). Returns {img, key}.
 */
export function faceImage(type) {
  const artKey = edition ? `${edition}/${type}` : null;
  if (artKey) {
    const rec = images.get(artKey);
    if (!rec) { load(artKey, `/art/${edition}/${type}.png`); return null; }
    if (rec.ready) return { img: rec.img, key: artKey };
    if (!rec.failed) return null;
  }
  const vKey = `vec/${type}`;
  const rec = images.get(vKey);
  if (!rec) { load(vKey, vectorURL(type)); return null; }
  return rec.ready ? { img: rec.img, key: vKey } : null;
}

function load(key, url) {
  const img = new Image();
  const rec = { img, ready: false, failed: false };
  images.set(key, rec);
  img.src = url;
  img.decode().then(() => { rec.ready = true; notify(); })
    .catch(() => { rec.failed = true; notify(); });
}
