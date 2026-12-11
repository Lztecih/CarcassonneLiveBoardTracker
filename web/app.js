import { loadTileDefs, tileDefs, ensureTileDefs, meeplesPerPlayer, luminance, MEEPLE_PATH } from "./tiles.js";
import { initArt, setEdition, faceURL, onArtChange } from "./art.js";
import { BoardView } from "./recon.js";
import { MovesPanel, boardCheckSentence } from "./moves.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const inkOn = (hex) => (luminance(hex) > 0.36 ? "#101317" : "#ffffff");

const PHASE = {
  draw: "is drawing a tile",
  place: "is placing the tile",
  meeple: "may place a meeple",
  over: "game over",
};
const KIND_LABEL = { threat: "Threat", race: "Race", dead: "Dead spot", bag: "Bag", lead: "Lead", meeples: "Meeples" };
const EVENT_GLYPH = { tile: "▦", meeple: "♟", score: "★", return: "↩", discard: "✕", info: "ℹ", final: "⚑" };
const BAG_GROUPS = [
  ["Cities", ["C", "E", "F", "G", "H", "I", "M", "N", "Q", "R"]],
  ["City + road", ["D", "J", "K", "L", "O", "P", "S", "T"]],
  ["Roads", ["U", "V", "W", "X"]],
  ["Monasteries", ["A", "B"]],
];

let tilesReady = false;
let pending = null;
let recon, cam;
let first = true;
let layout = "stage";          // "stage" | "desk"
let hasCamera = false;
let camView = null;            // X-Board-View of the image on screen
let prev = {};
let pinnedInsight = null;
let lastState = null;
let movesPanel = null;
let showScores = true;

// ---------------------------------------------------------------- boot
async function boot() {
  const hover = (cell) => { recon.setHover(cell); cam.setHover(cell); };
  recon = new BoardView($("recon-canvas"), "recon", { onHover: hover });
  cam = new BoardView($("cam-canvas"), "camera", { onHover: hover });
  window.__cz = { get recon() { return recon; }, get cam() { return cam; }, get camView() { return camView; } };   // for debugging in devtools
  recon.setEmptyText("Waiting for the first game state…");
  cam.setEmptyText("Waiting for the camera…");
  try {
    await Promise.all([loadTileDefs("/api/tiles"), initArt()]);
    ensureTileDefs();
    tilesReady = true;
    buildBag();
  } catch (e) {
    setConn("error", "Tile data unavailable");
  }
  onArtChange(() => { refreshArtImages(); recon.pre.clear(); recon.invalidate(); });
  try { const saved = localStorage.getItem("cz-layout"); if (saved === "desk" || saved === "stage") layout = saved; } catch (e) { /* no storage */ }
  try { showScores = localStorage.getItem("cz-scores") !== "off"; } catch (e) { showScores = true; }
  applyScores();
  movesPanel = new MovesPanel($("moves"), {
    onSelect: (cell) => highlightCells(cell ? [cell] : []),
    jumpButton: $("mv-jump"),
  });
  applyLayout();
  new ResizeObserver(() => syncGeometry()).observe($("stage"));
  connect();
  pollCamera();
  wireControls();
  if (pending) render(pending);
}

// ---------------------------------------------------------------- websocket
let ws = null, retry = 0, lastMsgAt = 0;
function connect() {
  setConn("connecting", retry ? "Reconnecting…" : "Connecting…");
  const proto = location.protocol === "https:" ? "wss" : "ws";
  try {
    ws = new WebSocket(`${proto}://${location.host}/ws`);
  } catch (e) {
    return scheduleReconnect();
  }
  ws.onopen = () => { retry = 0; setConn("open", "Live"); };
  ws.onmessage = (ev) => {
    lastMsgAt = Date.now();
    let s;
    try { s = JSON.parse(ev.data); } catch (e) { return; }
    if (!tilesReady) { pending = s; return; }
    render(s);
  };
  ws.onclose = () => scheduleReconnect();
  ws.onerror = () => { /* onclose follows */ };
}
function scheduleReconnect() {
  ws = null;
  retry++;
  const wait = Math.min(8000, 500 * 2 ** Math.min(retry, 4));
  setConn("closed", `Offline · retrying in ${Math.round(wait / 1000)}s`);
  setTimeout(connect, wait);
}
function setConn(state, text) {
  const c = $("conn");
  c.dataset.state = state;
  $("conn-text").textContent = text;
}
// a live socket that has gone quiet for a long time is still "live" — but say when we last heard
setInterval(() => {
  if (ws && ws.readyState === 1 && lastMsgAt) {
    const age = (Date.now() - lastMsgAt) / 1000;
    setConn(age > 30 ? "stale" : "open", age > 30 ? `Live · idle ${Math.round(age)}s` : "Live");
  }
}, 2000);

// ---------------------------------------------------------------- render
// Dev-only mock (?mock=tentative,lost): rewrites incoming states to exercise optional fields.
const MOCK = new URLSearchParams(location.search).get("mock") || "";
function applyMock(s) {
  if (!MOCK) return s;
  s = JSON.parse(JSON.stringify(s));
  if (MOCK.includes("tentative")) {
    const tiles = s.board?.tiles || [];
    const t = tiles.find((x) => x.last) || tiles[tiles.length - 1];
    if (t) t.tentative = true;
    const p = (s.players || []).find((x) => x.id === (t && t.player)) || (s.players || [])[0];
    if (p) p.pending = 4;
  }
  if (MOCK.includes("moves")) mockMoves(s);
  if (MOCK.includes("late")) s.meta = { ...(s.meta || {}), joined_after: 3 };     // joined after three moves
  if (MOCK.includes("final") && !s.final) {
    const scores = Object.fromEntries((s.players || []).map((x) => [x.id, x.score ?? 0]));
    const top = Math.max(...Object.values(scores), 0);
    s.final = { scores, breakdown: {}, winner: Object.keys(scores).filter((k) => scores[k] === top) };
  }
  if (MOCK.includes("lost")) {
    s.meta = { ...(s.meta || {}), status: "lost" };
    s.insights = [{ kind: "bag", player: null, cells: [], text: "The board is being moved — holding the last read." }, ...(s.insights || [])];
  }
  return s;
}

// a handful of move records covering every case the tracker emits
function mockMoves(s) {
  const ps = (s.players || []).map((p) => p.id);
  const A = ps[0] || "red", B = ps[1] || A;
  const tiles = (s.board?.tiles || []).filter((t) => t.turn > 0).sort((a, b) => a.turn - b.turn);
  const T = (i) => tiles[i] || { x: i, y: 0, type: "U", rot: 1 };
  const free = (s.board?.frontier || [])[0] || { x: 5, y: 5 };
  const mv = (n, i, extra) => ({ n, t0: 280 + n * 9, t1: 280 + n * 9 + 4.5, player: n % 2 ? A : B, cell: [T(i).x, T(i).y],
    type: T(i).type, rot: T(i).rot, meeple: null, returned: [], points: {}, flags: [], ...extra });
  const n0 = Math.max(1, tiles.length - 7);
  const P = (n) => (n % 2 ? A : B);
  s.moves = [
    mv(n0, n0 - 1, { meeple: { colour: P(n0), feature_type: "city", feature_id: "c1", seen: true }, flags: ["placer_inferred"] }),
    mv(n0 + 1, n0, { returned: [{ cell: [T(n0 - 1).x, T(n0 - 1).y], colour: P(n0) }], points: { [P(n0)]: 4 } }),
    mv(n0 + 2, n0 + 1, { meeple: { colour: P(n0 + 2), feature_type: "road", feature_id: "r3", seen: false }, points: { [P(n0 + 2)]: 2 }, flags: ["scored_by_unseen_meeple"] }),
    mv(n0 + 3, n0 + 2, { flags: ["moved"], meeple: { colour: P(n0 + 3), feature_type: "field", feature_id: "f1", seen: true } }),
    { t0: 280 + (n0 + 3) * 9 + 6, t1: 280 + (n0 + 3) * 9 + 8.5, board_moved: true, how: "det_locate", tiles: 55, confirmed: 48, differ: 0, unchecked: 7, hidden_read: 3, new: 0 },
    mv(n0 + 4, n0 + 3, { flags: ["read_late"], meeple: { colour: P(n0 + 4), feature_type: "monastery", feature_id: "m1", seen: true }, points: { [A]: 3, [B]: 9 } }),
    { n: n0 + 5, t0: 280 + (n0 + 5) * 9, t1: 280 + (n0 + 5) * 9 + 3, player: P(n0 + 5), cell: [free.x, free.y], type: null, rot: null, hidden: true,
      meeple: null, returned: [], points: {}, flags: [] },
    mv(n0 + 6, n0 + 4, { t1: null, flags: ["open"], meeple: null }),
  ];
  s.meta = { ...(s.meta || {}), verify: { t0: 400.5, t1: 403, how: "det_locate", tiles: 55, confirmed: 48, differ: 0, unchecked: 7, hidden_read: 3, new: 0 } };
}

let heldBoard = null;
function render(s) {
  if (!s || typeof s !== "object") return;
  s = applyMock(s);
  // while the board is out of view never let tiles vanish: keep the last good board
  const lost = s.meta?.status === "lost";
  const nTiles = (s.board?.tiles || []).length;
  if (lost && heldBoard && nTiles < (heldBoard.tiles || []).length) s = { ...s, board: heldBoard, aside: [] };
  else if (nTiles) heldBoard = s.board;
  lastState = s;
  document.body.classList.remove("no-state");
  const animate = !first;

  // reset detection (new game): events shrink
  const evs = s.events || [];
  const maxId = evs.length ? evs[evs.length - 1].id : -1;
  if (prev.maxEventId !== undefined && maxId < prev.maxEventId) {
    $("log").replaceChildren();
    prev.logIds = new Set();
  }
  prev.maxEventId = maxId;

  followLateJoin(s);
  renderTop(s, animate);
  renderScores(s);
  renderDrawn(s);
  setEdition(s.meta?.art);
  recon.setState(s, { animate });
  cam.setState(s, { animate });
  recon.setEmptyText((s.board?.tiles || []).length ? "" : "Waiting for the start tile…");
  syncGeometry();
  renderNow(s);
  renderInsights(s);
  renderLog(s, animate);
  renderMoves(s);
  renderBag(s);
  renderFinal(s);
  first = false;
}

function setText(id, v) {
  const n = $(id);
  const t = String(v);
  if (n.textContent !== t) n.textContent = t;
}

function playerById(s, id) {
  return (s.players || []).find((p) => p.id === id);
}

function renderTop(s, animate) {
  const t = s.turn || {};
  const p = playerById(s, t.player);
  setText("turn-no", t.number ?? "–");
  const over = t.phase === "over" || s.final;
  setText("whose-name", over ? "Game over" : p ? p.name : (t.player || "—"));
  setText("phase", over ? "final scores are in" : PHASE[t.phase] || t.phase || "");
  const sw = $("whose-swatch");
  sw.style.background = !over && p ? p.color : "transparent";
  sw.hidden = over || !p;
  const top = $("topbar");
  if (p && !over) top.style.setProperty("--active", p.color);
  const key = `${t.number}|${t.player}`;
  if (animate && prev.turnKey && key !== prev.turnKey) retrigger($("whose"), "turn-change");
  prev.turnKey = key;
  setText("bag-left", s.bag ? s.bag.remaining : "–");

  // vision status (camera / video only)
  const v = $("vision");
  const st = s.meta?.status;
  const showVision = s.meta && s.meta.source !== "replay" && st && st !== "stable";
  v.hidden = !showVision;
  if (showVision) {
    v.dataset.status = st;
    setText("vision", st === "motion" ? "Hands over the board" : st === "lost" ? "Board not visible" : st);
  }

  // calm banner over the board panes while the board is out of view
  const banner = $("stage-banner");
  banner.hidden = st !== "lost";
  if (st === "lost") {
    const ins = (s.insights || []).find((i) => /mov|board/i.test(i.text || ""));
    setText("stage-banner-text", ins ? ins.text : "Board not visible — showing the last confirmed read.");
  }
  document.body.classList.toggle("board-lost", st === "lost");

  // controls only for replay / video
  const src = s.meta?.source;
  $("controls").hidden = !(src === "replay" || src === "video");
}

function retrigger(node, cls) {
  node.classList.remove(cls);
  void node.offsetWidth;
  node.classList.add(cls);
}

// ---- scoreboard
const scoreCards = new Map();
function renderScores(s) {
  const players = s.players || [];
  const host = $("scores");
  const ids = players.map((p) => p.id).join(",");
  if (ids !== prev.playerIds) {
    host.replaceChildren();
    scoreCards.clear();
    for (const p of players) {
      const card = document.createElement("article");
      card.className = "score-card";
      card.innerHTML = `
        <div class="sc-head"><span class="sc-chip"></span><span class="sc-name"></span>
          <span class="sc-tags"><span class="tag tag-turn">To play</span><span class="tag tag-lead">Leads</span></span></div>
        <div class="sc-nums"><span class="sc-score"></span><span class="sc-since" hidden></span><span class="pend" hidden></span><span class="sc-proj"><span class="arrow">→</span><span class="pv"></span><span class="pk">if it ended now</span></span></div>
        <div class="sc-pips" aria-label="meeples in hand"></div>`;
      host.appendChild(card);
      scoreCards.set(p.id, card);
    }
    prev.playerIds = ids;
  }
  renderSideScores(s, players);
  const scores = players.map((p) => p.score ?? 0);
  const best = Math.max(...scores, 0);
  const from = scoresFrom(s);
  const leaders = from ? [] : players.filter((p) => (p.score ?? 0) === best && best > 0).map((p) => p.id);
  const total = meeplesPerPlayer();
  for (const p of players) {
    const card = scoreCards.get(p.id);
    if (!card) continue;
    card.style.setProperty("--pc", p.color);
    card.style.setProperty("--pc-ink", inkOn(p.color));
    const active = s.turn && s.turn.player === p.id && s.turn.phase !== "over" && !s.final;
    card.classList.toggle("active", !!active);
    card.classList.toggle("leader", leaders.includes(p.id));
    card.querySelector(".sc-name").textContent = p.name || p.id;
    const sc = card.querySelector(".sc-score");
    const old = sc.textContent;
    sc.textContent = pts(p.score ?? 0, from);
    if (old !== "" && old !== sc.textContent) retrigger(sc, "bump");
    card.querySelector(".pv").textContent = pts(p.projected ?? p.score ?? 0, from);
    setSince(card.querySelector(".sc-since"), from);
    setPending(card.querySelector(".pend"), p.pending);
    const pipKey = `${p.meeples_left}`;
    if (card.dataset.pips !== pipKey) {
      card.dataset.pips = pipKey;
      const left = p.meeples_left ?? 0;
      const n = Math.max(total, left);
      let h = "";
      for (let i = 0; i < n; i++) {
        h += `<svg class="pip ${i < left ? "in" : "out"}" viewBox="-12 -12 24 25"><path d="${MEEPLE_PATH}"/></svg>`;
      }
      const pips = card.querySelector(".sc-pips");
      pips.innerHTML = h + `<span class="pip-n">${left}<small>/${total} in hand</small></span>`;
      pips.setAttribute("aria-label", `${left} of ${total} meeples in hand`);
    }
  }
}

// ---- a game joined in progress: the tracker counts points from the first move it watched
// (meta.joined_after moves were already on the table), so a score is shown as "+58", never as a total -
// unless the players' own score track was read at the join (meta.score_base): then the scores are totals
function scoresFrom(s) { const n = s?.meta?.joined_after | 0; return n > 0 && !s.meta.score_base ? n + 1 : 0; }
function pts(v, from) { return from ? `+${v}` : String(v); }
function setSince(node, from) {
  if (!node) return;
  node.hidden = !from;
  node.textContent = !from ? "" : showScores ? `since move ${from}` : `no total: joined after ${from - 1} move${from > 2 ? "s" : ""}`;
  node.title = from ? `The camera joined after ${from - 1} move${from > 2 ? "s" : ""}: points scored before that are unknown` : "";
}

// ---- stage side panel score block: meeple, "67 (77)", name, meeples in hand
const sideRows = new Map();
function renderSideScores(s, players) {
  const host = $("side-scores");
  document.documentElement.style.setProperty("--np", String(Math.max(1, players.length)));
  const ids = players.map((p) => p.id).join(",");
  if (ids !== prev.sideIds) {
    host.replaceChildren(); sideRows.clear();
    for (const p of players) {
      const row = document.createElement("div");
      row.className = "ss-row";
      row.innerHTML = `<svg class="ss-meeple" viewBox="-13 -13 26 27" aria-hidden="true"><path d="${MEEPLE_PATH}" transform="translate(1.2 1.2)" class="ss-m-side"/><path d="${MEEPLE_PATH}" class="ss-m-face"/></svg>
        <div class="ss-nums"><span class="ss-score"></span><span class="ss-proj"></span></div>
        <span class="pend ss-pend" hidden></span>
        <div class="ss-name"><span class="ss-n"></span><span class="tag tag-turn">To play</span></div>
        <div class="ss-pips"></div>`;
      host.appendChild(row); sideRows.set(p.id, row);
    }
    const since = document.createElement("p");
    since.className = "ss-since"; since.hidden = true;
    host.appendChild(since);
    prev.sideIds = ids;
  }
  const from = scoresFrom(s);
  setSince(host.querySelector(".ss-since"), from);
  const total = meeplesPerPlayer();
  for (const p of players) {
    const row = sideRows.get(p.id);
    if (!row) continue;
    row.style.setProperty("--pc", p.color);
    row.style.setProperty("--pc-ink", inkOn(p.color));
    row.classList.toggle("active", !!(s.turn && s.turn.player === p.id && s.turn.phase !== "over" && !s.final));
    row.querySelector(".ss-score").textContent = pts(p.score ?? 0, from);
    row.querySelector(".ss-proj").textContent = `(${pts(p.projected ?? p.score ?? 0, from)})`;
    setPending(row.querySelector(".pend"), p.pending);
    row.querySelector(".ss-n").textContent = p.name || p.id;
    const left = p.meeples_left ?? 0;
    if (row.dataset.pips !== String(left)) {
      row.dataset.pips = String(left);
      let h = "";
      for (let i = 0; i < Math.max(total, left); i++) h += `<svg class="pip ${i < left ? "in" : "out"}" viewBox="-12 -12 24 25"><path d="${MEEPLE_PATH}"/></svg>`;
      const pe = row.querySelector(".ss-pips");
      pe.innerHTML = h;
      pe.setAttribute("aria-label", `${left} of ${total} meeples in hand`);
      pe.title = `${left} of ${total} meeples in hand`;
    }
  }
}

function setPending(el, n) {
  const v = Number(n) > 0 ? Math.round(Number(n)) : 0;
  el.hidden = !v;
  const t = v ? `+${v} pending` : "";
  if (el.textContent !== t) el.textContent = t;
  el.title = v ? `${v} points will be banked when the tentative tile is confirmed` : "";
}

// ---- moves panel + board-check notice
function renderMoves(s) {
  const n = movesPanel.update(s.moves, s.players);
  const real = Array.isArray(s.moves) ? s.moves.filter((m) => !m.board_moved).length : 0;
  setText("mv-count", real ? String(real) : "");
  document.body.classList.toggle("has-moves", n > 0);

  const v = s.meta?.verify;
  const key = v && v.t1 != null ? String(v.t1) : null;
  if (key !== null && key !== prev.verifyKey && (prev.verifyKey !== undefined || MOCK.includes("moves"))) showNotice(boardCheckSentence(v));
  prev.verifyKey = key;
}
let noticeTimer = 0;
function showNotice(text) {
  if (!text) return;
  setText("stage-notice-text", text);
  const n = $("stage-notice");
  n.hidden = false;
  retrigger(n, "fresh");
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { n.hidden = true; }, 6000);
}

// ---- scores on/off (meeple counts stay)
function applyScores() {
  document.body.classList.toggle("scores-off", !showScores);
  $("btn-scores").setAttribute("aria-pressed", String(showScores));
}
function toggleScores() {
  showScores = !showScores;
  try { localStorage.setItem("cz-scores", showScores ? "on" : "off"); } catch (e) { /* ignore */ }
  applyScores();
  if (lastState) renderScores(lastState);              // the late-join caption says which of the two it is
}
// A game joined in progress has no true score: the numbers go off when the join is first seen
// (S brings back the points since the join); a game watched from its start returns to the user's choice.
let lateJoin = 0;
function followLateJoin(s) {
  const from = scoresFrom(s);
  if (from === lateJoin) return;
  if (from && !lateJoin) showScores = false;
  else if (!from) { try { showScores = localStorage.getItem("cz-scores") !== "off"; } catch (e) { showScores = true; } }
  lateJoin = from;
  applyScores();
}

// ---- drawn tile
function renderDrawn(s) {
  const aside = s.aside || [];
  const sig = aside.map((a) => `${a.type}:${a.status}:${(a.placements || []).length}:${a.conf}`).join("|");
  if (sig === prev.drawnSig) return;
  prev.drawnSig = sig;
  const host = $("drawn");
  if (!aside.length) {
    const phase = s.turn?.phase;
    host.innerHTML = `<p class="empty">${phase === "draw" ? "Waiting for the next draw" : "No tile in hand"}</p>`;
    return;
  }
  host.innerHTML = aside.map((a) => {
    const n = (a.placements || []).length;
    const cells = new Set((a.placements || []).map((p) => `${p.x},${p.y}`)).size;
    const fits = a.status === "discarded" ? `<span class="fits bad">Discarded — no legal spot</span>`
      : n === 0 ? `<span class="fits bad">Fits nowhere</span>`
      : `<span class="fits">Fits in <b>${cells}</b> place${cells === 1 ? "" : "s"}${n !== cells ? ` <small>(${n} ways)</small>` : ""}</span>`;
    const conf = typeof a.conf === "number" && a.conf < 0.85 ? `<span class="conf">read ${(a.conf * 100) | 0}% sure</span>` : "";
    return `<div class="drawn-item ${a.status}"><img class="drawn-tile art-img" data-t="${esc(a.type)}" src="${faceURL(a.type)}" alt="${esc(a.type)}">
      <div class="drawn-meta"><span class="drawn-type">${esc(tileDefs()?.[a.type]?.name || a.type)}</span>${fits}${conf}</div></div>`;
  }).join("");
}

// ---- now line
function renderNow(s) {
  const evs = s.events || [];
  const e = evs[evs.length - 1];
  const t = e ? e.text : "—";
  if (t === prev.nowText) return;
  prev.nowText = t;
  const n = $("now-text");
  n.textContent = t;
  const p = e && playerById(s, e.player);
  n.style.setProperty("--pc", p ? p.color : "transparent");
  if (!first) retrigger(n, "fresh");
}

// ---- insights
function renderInsights(s) {
  const list = s.insights || [];
  const sig = JSON.stringify(list);
  if (sig === prev.insightSig) return;
  prev.insightSig = sig;
  const host = $("insights");
  if (!list.length) { host.innerHTML = `<li class="empty">Nothing notable yet</li>`; return; }
  host.innerHTML = list.map((ins, i) => {
    const p = playerById(s, ins.player);
    const hasCells = (ins.cells || []).length > 0;
    return `<li class="insight k-${esc(ins.kind)}${hasCells ? " has-cells" : ""}" data-i="${i}" ${hasCells ? 'tabindex="0"' : ""}
        style="--pc:${p ? p.color : "var(--line-strong)"}">
      <span class="ins-kind">${esc(KIND_LABEL[ins.kind] || ins.kind)}</span>
      <span class="ins-text">${esc(ins.text)}</span>${hasCells ? `<span class="ins-loc" aria-hidden="true">⌖</span>` : ""}</li>`;
  }).join("");
  // keep a pinned highlight if the same text is still there
  if (pinnedInsight) {
    const idx = list.findIndex((x) => x.text === pinnedInsight);
    if (idx >= 0) { host.querySelector(`[data-i="${idx}"]`)?.classList.add("pinned"); highlightCells(list[idx].cells); }
    else { pinnedInsight = null; highlightCells([]); }
  }
}
function wireInsights() {
  const host = $("insights");
  const cellsOf = (li) => {
    const ins = lastState?.insights?.[+li.dataset.i];
    return ins ? ins : null;
  };
  host.addEventListener("pointerover", (e) => {
    const li = e.target.closest(".insight.has-cells");
    if (li) highlightCells(cellsOf(li)?.cells);
  });
  host.addEventListener("pointerout", (e) => {
    const li = e.target.closest(".insight.has-cells");
    if (li && !li.contains(e.relatedTarget)) restorePinned();
  });
  host.addEventListener("focusin", (e) => {
    const li = e.target.closest(".insight.has-cells");
    if (li) highlightCells(cellsOf(li)?.cells);
  });
  host.addEventListener("focusout", restorePinned);
  const toggle = (li) => {
    const ins = cellsOf(li);
    if (!ins) return;
    host.querySelectorAll(".pinned").forEach((n) => n.classList.remove("pinned"));
    if (pinnedInsight === ins.text) { pinnedInsight = null; highlightCells([]); return; }
    pinnedInsight = ins.text;
    li.classList.add("pinned");
    highlightCells(ins.cells);
  };
  host.addEventListener("click", (e) => { const li = e.target.closest(".insight.has-cells"); if (li) toggle(li); });
  host.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const li = e.target.closest(".insight.has-cells");
    if (li) { e.preventDefault(); toggle(li); }
  });
}
function restorePinned() {
  const ins = pinnedInsight && (lastState?.insights || []).find((x) => x.text === pinnedInsight);
  highlightCells(ins ? ins.cells : []);
}

// ---- event log (keyed by id, newest first)
function renderLog(s, animate) {
  const host = $("log");
  prev.logIds ||= new Set();
  const evs = s.events || [];
  const fresh = [];
  for (let i = evs.length - 1; i >= 0 && fresh.length < 200; i--) {
    if (prev.logIds.has(evs[i].id)) break;
    fresh.push(evs[i]);
  }
  if (!fresh.length) return;
  const frag = document.createDocumentFragment();
  for (const e of fresh.reverse()) {
    prev.logIds.add(e.id);
    const li = document.createElement("li");
    li.className = `ev ev-${e.kind}` + (animate ? " enter" : "");
    const p = playerById(s, e.player);
    if (p) li.style.setProperty("--pc", p.color);
    let badge = "";
    if ((e.kind === "score" || e.kind === "final") && e.points) {
      badge = `<span class="pts" style="background:${p ? p.color : "#666"};color:${inkOn(p ? p.color : "#666")}">+${e.points}</span>`;
      if (e.kind === "final") badge = `<span class="pts final-pts">${e.points}</span>`;
    }
    li.innerHTML = `<span class="ev-t">T${e.turn ?? ""}</span><span class="ev-g" aria-hidden="true">${EVENT_GLYPH[e.kind] || "·"}</span>` +
      `<span class="ev-text">${esc(e.text)}</span>${badge}`;
    frag.prepend(li);
  }
  host.prepend(frag);
  while (host.children.length > 200) host.lastElementChild.remove();
}

// ---- bag
const bagCells = new Map();
function buildBag() {
  const host = $("bag-groups");
  host.innerHTML = BAG_GROUPS.map(([name, types]) => `<div class="bag-group"><span class="bag-gname">${name}</span><div class="bag-tiles">` +
    types.map((t) => `<div class="bag-tile" data-t="${t}"><img class="bag-svg art-img" data-t="${t}" src="${faceURL(t)}" alt="${t}"><span class="bag-n">–</span></div>`).join("") +
    `</div></div>`).join("");
  host.querySelectorAll(".bag-tile").forEach((n) => bagCells.set(n.dataset.t, n));
  // Stage side panel: 3 x 8 grid, related tiles together
  const grid = $("tilegrid");
  grid.innerHTML = BAG_GROUPS.flatMap(([, types]) => types).map((t) =>
    `<div class="tg-tile" data-t="${t}"><img class="art-img" data-t="${t}" src="${faceURL(t)}" alt="${t}"><span class="tg-n"></span></div>`).join("");
  grid.querySelectorAll(".tg-tile").forEach((n) => gridCells.set(n.dataset.t, n));
}
const gridCells = new Map();
function renderBag(s) {
  const bag = s.bag;
  if (!bag) return;
  setText("bag-total", bag.remaining);
  for (const [t, n] of bagCells) {
    const info = bag.by_type?.[t];
    const left = info ? info.left : 0;
    const label = String(left);
    const badge = n.lastElementChild;
    if (badge.textContent !== label) badge.textContent = label;
    n.classList.toggle("gone", left === 0);
    n.title = info ? `${t}: ${left} of ${info.total} left` : t;
  }
  for (const [t, n] of gridCells) {
    const info = bag.by_type?.[t];
    const left = info ? info.left : 0;
    const badge = n.lastElementChild;
    const label = left ? String(left) : "";
    if (badge.textContent !== label) badge.textContent = label;
    n.classList.toggle("gone", left === 0);
    n.title = info ? `${tileDefs()?.[t]?.name || t}: ${left} of ${info.total} left` : t;
  }
}

// ---- final
function renderFinal(s) {
  const f = s.final;
  const box = $("final");
  if (!f) { box.hidden = true; prev.finalSig = ""; return; }
  const from = scoresFrom(s);
  const sig = JSON.stringify(f) + from;
  if (sig === prev.finalSig) return;
  prev.finalSig = sig;
  // joined late: the points before the camera came are unknown, so there is no total and no winner to name
  const winners = from ? [] : (f.winner || []).map((id) => playerById(s, id)?.name || id);
  box.querySelector(".final-k").textContent = from ? `Points since move ${from}` : "Final result";
  box.querySelector(".final-hint").textContent = (from ? `The first ${from - 1} move${from > 2 ? "s were" : " was"} played before the camera came: no final total. ` : "") +
    "Click anywhere to see the final board";
  $("final-winner").textContent = winners.length > 1 ? `${winners.join(" & ")} share the win` : winners.length ? `${winners[0]} wins` : "Game over";
  const rows = Object.entries(f.scores || {}).sort((a, b) => b[1] - a[1]);
  $("final-scores").innerHTML = rows.map(([id, sc]) => {
    const p = playerById(s, id);
    const bd = f.breakdown?.[id];
    const parts = bd ? ["city", "road", "monastery", "field"].filter((k) => typeof bd[k] === "number")
      .map((k) => `<span>${k === "field" ? "farms" : k === "city" ? "cities" : k === "road" ? "roads" : "monasteries"} ${bd[k]}</span>`).join("") : "";
    return `<li style="--pc:${p ? p.color : "#888"}" class="${!from && (f.winner || []).includes(id) ? "win" : ""}">
      <span class="fs-chip"></span><span class="fs-name">${esc(p?.name || id)}</span><span class="fs-score">${pts(sc, from)}</span>
      <span class="fs-bd">${parts}</span></li>`;
  }).join("");
  box.hidden = false;
}
$("final").addEventListener("click", () => { $("final").hidden = true; });

// ---------------------------------------------------------------- art + geometry
function refreshArtImages() {
  document.querySelectorAll("img.art-img").forEach((img) => {
    const u = faceURL(img.dataset.t);
    if (img.getAttribute("src") !== u) img.src = u;
  });
}
function highlightCells(cells) { recon.setHighlight(cells); cam.setHighlight(cells); }

/** decide the cell window for both panes and give them one shared integer cell size */
function syncGeometry() {
  if (!recon) return;
  const showCam = layout === "stage" && hasCamera && camView;
  document.body.classList.toggle("has-camera", !!showCam);
  if (showCam) {
    recon.setWindow(camView, false);
    cam.setWindow(camView, false);
    const c = Math.min(recon.naturalCell(), cam.naturalCell());
    recon.forcedCell = cam.forcedCell = c;
  } else {
    const b = lastState?.board?.bounds;
    if (b && (lastState.board.tiles || []).length) {
      recon.setWindow({ min_x: b.min_x - 1, min_y: b.min_y - 1, cols: b.max_x - b.min_x + 3, rows: b.max_y - b.min_y + 3 }, !first);
    }
    recon.forcedCell = cam.forcedCell = 0;
  }
  recon.invalidate(); cam.invalidate();
}

// ---------------------------------------------------------------- camera (/board.jpg)
function pollCamera() {
  let busy = false;
  const tick = async () => {
    if (busy) return;
    busy = true;
    let next = 400;
    try {
      const res = await fetch(`/board.jpg?t=${Date.now()}`, { cache: "no-store" });
      if (res.status === 200) {
        let view = null;
        try { view = JSON.parse(res.headers.get("X-Board-View") || "null"); } catch (e) { view = null; }
        const blob = await res.blob();
        if (view && view.cols > 0 && view.rows > 0) {
          // decode first, then swap: the old picture stays up until the new one is ready
          const bmp = await createImageBitmap(blob);
          cam.setCamera(bmp, view);
          camView = view;
          hasCamera = true;
          syncGeometry();
        }
      } else {
        if (hasCamera) { hasCamera = false; camView = null; cam.setCamera(null, null); syncGeometry(); }
        next = 2000;
      }
    } catch (e) {
      next = 3000;
    }
    busy = false;
    setTimeout(tick, next);
  };
  tick();
}

// ---------------------------------------------------------------- layout
function applyLayout() {
  document.body.classList.toggle("layout-stage", layout === "stage");
  document.body.classList.toggle("layout-desk", layout === "desk");
  $("btn-layout").innerHTML = layout === "stage" ? "Desk view <kbd>D</kbd>" : "Stage view <kbd>D</kbd>";
  try { localStorage.setItem("cz-layout", layout); } catch (e) { /* ignore */ }
  requestAnimationFrame(syncGeometry);
}
function toggleLayout() { layout = layout === "stage" ? "desk" : "stage"; applyLayout(); }
function toggleGrid() {
  cam.setGrid(!cam.grid);
  $("btn-grid").setAttribute("aria-pressed", String(cam.grid));
}

// ---------------------------------------------------------------- controls
function wireControls() {
  const post = (body) => fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => {});
  $("controls").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-action]");
    if (b) post({ action: b.dataset.action, speed: +$("speed").value });
  });
  $("speed").addEventListener("change", () => post({ speed: +$("speed").value }));
  $("btn-layout").addEventListener("click", toggleLayout);
  $("btn-grid").addEventListener("click", toggleGrid);
  $("btn-scores").addEventListener("click", toggleScores);
  document.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("input, select, textarea")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "d") toggleLayout();
    else if (k === "g") toggleGrid();
    else if (k === "s") toggleScores();
    else if (e.key === "Escape") { pinnedInsight = null; restorePinned(); movesPanel.select(null); }
  });
  wireInsights();
}

boot();
