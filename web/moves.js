// Moves panel: the game record (state.moves), one row per move keyed by `n`,
// board-check separators in time order. Rebuilt from the whole list on every state,
// but only rows whose content changed are touched.
import { faceURL } from "./art.js";
import { MEEPLE_PATH, tileDefs, luminance } from "./tiles.js";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const inkOn = (hex) => (luminance(hex) > 0.36 ? "#101317" : "#ffffff");

const FLAG_TAG = { hidden: "tile not readable yet", read_late: "read late", moved: "moved", scored_by_unseen_meeple: "scored by unseen meeple",
  before_camera: "before the camera", claim_not_booked: "claim not booked" };
const FLAG_TIP = {
  placer_inferred: "player inferred from the turn order",
  moved: "first laid somewhere else, then moved",
  read_late: "read after the camera lost the board",
  scored_by_unseen_meeple: "points scored by a meeple nobody saw",
  hidden: "laid where the camera cannot read it yet",
  open: "turn not closed yet",
  before_camera: "already on the table when the camera came: the turn was not watched, so a meeple placed and taken back in it is unknown",
  claim_not_booked: "a claim was assumed for this move, but the players never booked its points on their score track: taken back",
};

export function fmtTime(t) {
  if (typeof t !== "number" || !isFinite(t)) return "–";
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

/** The one sentence used for both the separator row and the board-check notice. */
export function boardCheckSentence(v) {
  if (!v) return "";
  const parts = ["Board moved"];
  if (typeof v.tiles === "number") parts.push(`${v.confirmed ?? 0} of ${v.tiles} tiles confirmed`);
  if (v.differ) parts.push(`${v.differ} differ${v.differ === 1 ? "s" : ""}`);
  if (v.hidden_read) parts.push(`${v.hidden_read} hidden tile${v.hidden_read === 1 ? "" : "s"} read`);
  if (v.new) parts.push(`${v.new} new`);
  return parts.join(" · ");
}

function meepleGlyph(color, { unseen = false, lying = false } = {}) {
  const tr = lying ? ' transform="rotate(90)"' : "";
  return unseen
    ? `<svg class="mv-mg unseen" viewBox="-13 -13 26 26" aria-hidden="true"><path d="${MEEPLE_PATH}"${tr} fill="none" stroke="${color}" stroke-width="2" stroke-dasharray="3 2.4"/></svg>`
    : `<svg class="mv-mg" viewBox="-13 -13 26 26" aria-hidden="true"><path d="${MEEPLE_PATH}" transform="translate(1.2 1.2)${lying ? " rotate(90)" : ""}" fill="rgba(0,0,0,.55)"/><path d="${MEEPLE_PATH}"${tr} fill="${color}" stroke="rgba(0,0,0,.7)" stroke-width="1.2"/></svg>`;
}

export class MovesPanel {
  constructor(list, { onSelect, jumpButton } = {}) {
    this.list = list;
    this.rows = new Map();       // key -> {li, sig}
    this.onSelect = onSelect;
    this.selected = null;        // key of the clicked row
    this.jump = jumpButton;
    this.stick = true;           // follow the newest row unless the user scrolled up
    list.addEventListener("scroll", () => {
      this.stick = list.scrollHeight - list.scrollTop - list.clientHeight < 24;
      if (this.jump) this.jump.hidden = this.stick;
    });
    // a layout switch or resize must not leave the newest move out of view
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(() => { if (this.stick) this.scrollToEnd(); }).observe(list);
    if (this.jump) this.jump.addEventListener("click", () => { this.stick = true; this.scrollToEnd(); this.jump.hidden = true; });
    list.addEventListener("click", (e) => {
      const li = e.target.closest("li[data-key]");
      if (!li || !li.dataset.cell) return;
      const key = li.dataset.key;
      if (this.selected === key) { this.select(null); return; }
      this.select(key);
    });
    list.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      const li = e.target.closest("li[data-key]");
      if (li && li.dataset.cell) { e.preventDefault(); li.click(); }
    });
  }

  select(key) {
    if (this.selected) this.rows.get(this.selected)?.li.classList.remove("selected");
    this.selected = key;
    const rec = key && this.rows.get(key);
    if (rec) rec.li.classList.add("selected");
    this.onSelect && this.onSelect(rec ? JSON.parse(rec.li.dataset.cell) : null);
  }

  scrollToEnd() { this.list.scrollTop = this.list.scrollHeight; }

  /** moves: state.moves (may be undefined); players: state.players */
  update(moves, players) {
    const byId = new Map((players || []).map((p) => [p.id, p]));
    const items = (Array.isArray(moves) ? moves : []).map((m, i) => ({ m, i }));
    // time order, list order breaks ties (separators carry t0 as well)
    items.sort((a, b) => ((a.m.t0 ?? Infinity) - (b.m.t0 ?? Infinity)) || (a.i - b.i));
    const wanted = [];
    for (const { m } of items) {
      const key = m.board_moved ? `bm:${m.t0}:${m.t1}` : `n:${m.n}`;
      const p = byId.get(m.player);
      const sig = JSON.stringify(m) + (p ? p.name + p.color : "");
      let rec = this.rows.get(key);
      if (!rec) { rec = { li: document.createElement("li"), sig: "" }; rec.li.dataset.key = key; this.rows.set(key, rec); }
      if (rec.sig !== sig) {
        rec.sig = sig;
        if (m.board_moved) this.fillSeparator(rec.li, m);
        else this.fillMove(rec.li, m, p, byId);
        if (key === this.selected) rec.li.classList.add("selected");
      }
      wanted.push(rec.li);
    }
    const keep = new Set(wanted);
    for (const [key, rec] of this.rows) if (!keep.has(rec.li)) { rec.li.remove(); this.rows.delete(key); if (key === this.selected) this.select(null); }
    // put rows in order, moving only the ones out of place
    let changed = false;
    wanted.forEach((li, i) => {
      if (this.list.children[i] !== li) { this.list.insertBefore(li, this.list.children[i] || null); changed = true; }
    });
    const empty = !wanted.length;
    this.list.classList.toggle("is-empty", empty);
    if ((changed || empty) && this.stick) this.scrollToEnd();
    return wanted.length;
  }

  fillSeparator(li, m) {
    li.className = "mv-sep";
    li.removeAttribute("data-cell");
    li.removeAttribute("tabindex");
    li.title = `Board check ${fmtTime(m.t0)}–${fmtTime(m.t1)}` + (m.how ? ` (${m.how})` : "") +
      (m.unchecked ? ` · ${m.unchecked} unchecked` : "");
    li.innerHTML = `<span>${esc(boardCheckSentence(m))}</span>`;
  }

  fillMove(li, m, p, byId) {
    const flags = Array.isArray(m.flags) ? m.flags : [];
    const open = m.t1 == null || flags.includes("open");
    const hidden = !!m.hidden || (m.type == null && Array.isArray(m.cell));
    const color = p ? p.color : "#8d99a4";
    const name = p ? p.name : (m.player || "Unknown player");
    li.className = "mv" + (open ? " open" : "") + (hidden ? " hidden-tile" : "");
    li.style.setProperty("--pc", color);
    if (Array.isArray(m.cell)) { li.dataset.cell = JSON.stringify(m.cell); li.tabIndex = 0; }
    else { li.removeAttribute("data-cell"); li.removeAttribute("tabindex"); }

    const def = m.type && tileDefs()?.[m.type];
    const tile = hidden
      ? `<span class="mv-tile unknown" aria-label="tile not readable yet">?</span>`
      : `<span class="mv-tile"><img class="art-img" data-t="${esc(m.type)}" src="${faceURL(m.type)}" alt="${esc(m.type)}" style="transform:rotate(${((m.rot | 0) % 4) * 90}deg)"></span>`;
    const cell = Array.isArray(m.cell) ? `(${m.cell[0]},${m.cell[1]})` : "";

    let meeple;
    if (m.meeple) {
      const mc = byId.get(m.meeple.colour)?.color || color;
      const unseen = m.meeple.seen === false;
      const word = m.meeple.feature_type === "field" ? "farmer" : m.meeple.feature_type || "meeple";
      meeple = `${meepleGlyph(mc, { unseen, lying: m.meeple.feature_type === "field" })}<span class="mv-word">${esc(word)}</span>` +
        (unseen ? `<span class="mv-unseen">unseen</span>` : "");
    } else meeple = `<span class="mv-none">${flags.includes("before_camera") ? "not watched" : "no meeple"}</span>`;

    const tags = flags.filter((f) => FLAG_TAG[f]).map((f) => `<span class="mv-tag t-${f}">${FLAG_TAG[f]}</span>`);
    if (hidden && !flags.includes("hidden")) tags.unshift(`<span class="mv-tag t-hidden">${FLAG_TAG.hidden}</span>`);
    const back = Array.isArray(m.returned) ? m.returned : [];
    if (back.length) tags.push(`<span class="mv-tag t-back">${back.length} meeple${back.length === 1 ? "" : "s"} back</span>`);
    if (open) tags.unshift(`<span class="mv-tag t-open">in progress</span>`);

    const pts = Object.entries(m.points || {}).filter(([, v]) => v).map(([pid, v]) => {
      const pc = byId.get(pid)?.color || "#666";
      const pn = byId.get(pid)?.name || pid;
      return `<span class="mv-pt" style="background:${pc};color:${inkOn(pc)}" title="${esc(pn)} +${v}">+${v}</span>`;
    }).join("");

    const tips = [
      `Move ${m.n}: ${name}${def ? ` · ${def.name}` : hidden ? " · tile not readable yet" : ""}${cell ? ` at ${cell}` : ""}`,
      `laid ${fmtTime(m.t0)}${open ? " · turn still open" : ` · closed ${fmtTime(m.t1)}`}`,
      ...flags.filter((f) => FLAG_TIP[f]).map((f) => FLAG_TIP[f]),
      ...back.map((r) => `${byId.get(r.colour)?.name || r.colour} meeple back from (${r.cell})`),
    ];
    li.title = tips.join("\n");
    li.innerHTML =
      `<span class="mv-n">${m.n ?? ""}</span>${tile}` +
      `<span class="mv-who"><span class="mv-chip"></span><span class="mv-name">${esc(name)}</span><span class="mv-cell">${cell}</span></span>` +
      `<span class="mv-what">${meeple}${tags.join("")}</span>` +
      `<span class="mv-pts">${pts}</span>`;
  }
}
