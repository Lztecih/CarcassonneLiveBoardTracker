"""Test the learned tile classifier against the template classifier on an unseen game.

    python -u -m vision.eval_cnn crops --test-game wc2026_semi      # accuracy, shield twins, glare, timing, figures
    python -u -m vision.eval_cnn runs  --game wc2026_final:data/tiles/wc2026_final/run.json:data/runs/wc2026_final_cnn.json \
                                       --game wc2026_semi:data/tiles/wc2026_semi/run.json:data/runs/wc2026_semi_cnn.json

Every number goes into data/runs/cnn_results.json; figures into docs/figures/.
Nothing here is tuned: fusion weights and the shipped variant come from
data/runs/cnn_train.json (chosen on game-A held-out tiles).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .augment import augment, jpeg, rot_image, stress_glare, train_glare, _meeple
from .classify import CAND_INDEX, CANDS, TileClassifier
from .dataset import apply_calib, patch_to_lab
from .evaluate import shape
from .solve import BAG, edge_conflicts
from .templates import TYPES, canon

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "runs" / "cnn_results.json"
FIG = ROOT / "docs" / "figures"
SHAPE_OF = np.array([CANDS.index(shape(*c)) for c in CANDS])
TWIN_PAIRS = [("M", "N"), ("O", "P"), ("Q", "R"), ("S", "T"), ("F", "G")]
SHIELDED = {"M", "O", "Q", "S", "F"}
VARIANT_NAMES = {"syn": "CNN synthetic", "real": "CNN real (A)", "syn_real": "CNN syn+real"}
STRENGTHS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# slide style
COL = {"template": "#7f7f7f", "syn": "#9ecae1", "real": "#4292c6", "syn_real": "#08519c", "fused": "#e6550d"}


def results() -> dict:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save(res: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=1, default=float))


def load(name: str) -> dict:
    d = np.load(ROOT / "data" / "tiles" / name / "crops.npz")
    return {k: d[k] for k in d.files}


def acc(pred: np.ndarray, label: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is not None:
        pred, label = pred[mask], label[mask]
    if not len(label):
        return {"n": 0, "exact": None, "shape": None}
    return {"n": int(len(label)), "exact": float((pred == label).mean()),
            "shape": float((SHAPE_OF[pred] == SHAPE_OF[label]).mean())}


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 19, "axes.labelsize": 17, "legend.fontsize": 14,
                         "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 110, "savefig.bbox": "tight"})
    return plt


# =========================================================================== crops
def scorers():
    from .cnn_model import CnnScorer
    train = json.loads((ROOT / "data" / "runs" / "cnn_train.json").read_text())
    out = {}
    for v in train["variants"]:
        s = CnnScorer(ROOT / "models" / "variants" / f"{v}.pt", threads=4)
        s.weight = float(train["variants"][v]["fusion"]["weight"])
        out[v] = s
    return out, train


def label_quality(run_path: Path) -> dict:
    run = json.loads(run_path.read_text())
    assign = {(b["x"], b["y"]): CAND_INDEX[canon(b["type"], b["rot"])] for b in run["board"]}
    used = Counter(b["type"] for b in run["board"])
    over = {t: f"{used[t]}/{int(BAG[TYPES.index(t)])}" for t in used if used[t] > BAG[TYPES.index(t)]}
    tl = run["timeline"]
    return {"tiles": len(assign), "bag_left": run["final_state"]["bag"]["remaining"], "edge_conflicts": edge_conflicts(assign),
            "types_over_count": over, "final_scoring_reached": any(e["ev"] == "final" for e in tl),
            "start_t": next((e["t"] for e in tl if e["ev"] == "start"), None),
            "last_tile_t": max((e["t"] for e in tl if e["ev"] == "tile"), default=None),
            "corrections": sum(e["ev"] == "correct" for e in tl), "retractions": sum(e["ev"] == "retract" for e in tl)}


def cmd_crops(a) -> None:
    res = results()
    sc, train = scorers()
    shipped = train["shipped"]
    B = load(a.test_game)
    A = load(a.train_game)
    label = B["label"].astype(int)
    first = B["first"]
    n_tiles = len({tuple(c) for c in B["cell"].tolist()})
    print(f"test game {a.test_game}: {len(label)} crops, {n_tiles} tiles", flush=True)

    # ---- dataset sizes
    res["datasets"] = {
        g: {"crops": int(len(d["label"])), "tiles": len({tuple(c) for c in d["cell"].tolist()}),
            "meta": json.loads((ROOT / "data" / "tiles" / g / "meta.json").read_text())}
        for g, d in ((a.train_game, A), (a.test_game, B))}
    res["datasets"]["synthetic"] = train["synthetic"]
    res["split_A"] = train["split"]
    res["train"] = {v: {k: train["variants"][v][k] for k in ("best_epoch", "val_exact", "val_shape", "train_s")}
                    | {"fusion_weight": train["variants"][v]["fusion"]["weight"],
                       "fused_val_exact": train["variants"][v]["fusion"]["val_exact"]}
                    for v in train["variants"]}
    res["train"]["template_on_A_val"] = train["template_on_val"]
    res["shipped_variant"] = shipped
    res["label_quality_B"] = label_quality(ROOT / "data" / "tiles" / a.test_game / "run.json")

    # ---- predictions
    preds = {"template": B["cost"].argmin(1)}
    nll = {}
    for v, s in sc.items():
        nll[v] = s.nll(B["patch"]) if len(B["patch"]) < 4000 else np.concatenate(
            [s.nll(B["patch"][i:i + 2000]) for i in range(0, len(B["patch"]), 2000)])
        preds[v] = nll[v].argmin(1)
        preds[f"fused_{v}"] = (B["cost"] + s.weight * np.minimum(nll[v], s.cap)).argmin(1)
    table = {}
    for m, p in preds.items():
        table[m] = {"all_crops": acc(p, label), "first_look": acc(p, label, first)}
        # per physical tile: majority over that tile's crops would be another view; we report first look
    res["accuracy_B"] = table
    for m, r in table.items():
        print(f"  {m:16s} all {r['all_crops']['exact']:.3f}/{r['all_crops']['shape']:.3f}   "
              f"first {r['first_look']['exact']:.3f}/{r['first_look']['shape']:.3f}", flush=True)

    # ---- shield twins
    ttype = np.array([CANDS[k][0] for k in label])
    twin = {}
    for s_, p_ in TWIN_PAIRS:
        m = (ttype == s_) | (ttype == p_)
        row = {"n_crops": int(m.sum()), "n_tiles": len({tuple(c) for c in B["cell"][m].tolist()}),
               "n_first": int((m & first).sum())}
        for meth, p in preds.items():
            ptype = np.array([CANDS[k][0] for k in p[m]])
            row[meth] = {"exact": float((p[m] == label[m]).mean()) if m.any() else None,
                         "shield_ok": float(np.mean(np.isin(ptype, list(SHIELDED)) == np.isin(ttype[m], list(SHIELDED))))
                         if m.any() else None,
                         "exact_first": float((p[m & first] == label[m & first]).mean()) if (m & first).any() else None}
        twin[f"{s_}/{p_}"] = row
    mall = np.isin(ttype, [t for pr in TWIN_PAIRS for t in pr])
    twin["all twins"] = {"n_crops": int(mall.sum()), "n_tiles": len({tuple(c) for c in B["cell"][mall].tolist()}),
                         "n_first": int((mall & first).sum())}
    for meth, p in preds.items():
        ptype = np.array([CANDS[k][0] for k in p[mall]])
        twin["all twins"][meth] = {"exact": float((p[mall] == label[mall]).mean()),
                                   "shield_ok": float(np.mean(np.isin(ptype, list(SHIELDED)) == np.isin(ttype[mall], list(SHIELDED)))),
                                   "exact_first": float((p[mall & first] == label[mall & first]).mean())}
    res["shield_twins_B"] = twin

    # ---- confusions (type level, shipped variant fused vs template)
    def top_conf(p):
        c = Counter((CANDS[t][0] + str(CANDS[t][1]), CANDS[q][0] + str(CANDS[q][1])) for t, q in zip(label, p) if t != q)
        return [{"truth": k[0], "said": k[1], "n": n} for k, n in c.most_common(12)]
    res["top_confusions_B"] = {m: top_conf(preds[m]) for m in ("template", shipped, f"fused_{shipped}")}
    save(res)

    # ---- glare stress test
    rng = np.random.default_rng(1)
    idx = np.nonzero(first)[0]
    rest = np.setdiff1d(np.arange(len(label)), idx)
    idx = np.sort(np.concatenate([idx, rng.choice(rest, size=min(len(rest), max(0, a.glare_n - len(idx))), replace=False)]))
    clf = TileClassifier(cnn=False)
    s = sc[shipped]
    gl = {"n_crops": int(len(idx)), "n_tiles": len({tuple(c) for c in B["cell"][idx].tolist()}), "strengths": STRENGTHS,
          "variant": shipped, "fusion_weight": s.weight, "curves": {}}
    t0 = time.time()
    recomputed0 = None
    curves = {m: {"exact": [], "shape": [], "twin_exact": []} for m in ("template", shipped, "fused")}
    examples = []
    for st in STRENGTHS:
        deg = np.stack([stress_glare(B["patch"][i], st, seed=int(i)) for i in idx])
        cost = np.empty((len(idx), len(CANDS)), np.float32)
        for n_, i in enumerate(idx):
            apply_calib(clf, B["calib"][i])                # the calibration in force when the crop was taken
            cost[n_] = clf.costs(patch_to_lab(deg[n_]))[0]
        if st == 0:
            recomputed0 = float(np.abs(cost - B["cost"][idx]).max())
        q = s.nll(deg)
        fused = cost + s.weight * np.minimum(q, s.cap)
        lab = label[idx]
        tw = mall[idx]
        for m, p in (("template", cost.argmin(1)), (shipped, q.argmin(1)), ("fused", fused.argmin(1))):
            r = acc(p, lab)
            curves[m]["exact"].append(r["exact"])
            curves[m]["shape"].append(r["shape"])
            curves[m]["twin_exact"].append(float((p[tw] == lab[tw]).mean()) if tw.any() else None)
        examples.append(deg[:6])
        print(f"  glare {st:.1f}: template {curves['template']['exact'][-1]:.3f}  cnn {curves[shipped]['exact'][-1]:.3f}  "
              f"fused {curves['fused']['exact'][-1]:.3f}   ({time.time() - t0:.0f}s)", flush=True)
    gl["curves"] = curves
    gl["max_abs_diff_recomputed_vs_saved_costs_at_0"] = recomputed0
    res["glare_B"] = gl
    save(res)

    # ---- timing (CPU)
    res["timing"] = timing(s, B)
    save(res)

    # ---- figures
    figures(res, A, B, preds, label, shipped, examples, idx)
    print("saved", RESULTS)


def timing(s, B) -> dict:
    import torch
    out = {}
    patches = B["patch"][:72]
    for th in (1, 4):
        torch.set_num_threads(th)
        s.nll(patches[:1])
        ts = []
        for i in range(100):
            t0 = time.perf_counter()
            s.nll(patches[i % 72])
            ts.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for _ in range(5):
            s.nll(patches)
        batch = (time.perf_counter() - t0) / 5 / 72
        out[f"threads_{th}"] = {"single_crop_ms_median": 1e3 * float(np.median(ts)), "batch72_ms_per_crop": 1e3 * batch}
    clf = TileClassifier(cnn=False)
    apply_calib(clf, B["calib"][0])
    labs = [patch_to_lab(p) for p in patches[:40]]
    ts = []
    for lab in labs:
        t0 = time.perf_counter()
        clf.costs(lab)
        ts.append(time.perf_counter() - t0)
    out["template_costs_ms_median"] = 1e3 * float(np.median(ts))
    out["n_params"] = int(sum(p.numel() for p in s.net.parameters()))
    out["note"] = "measured on a shared, heavily loaded machine (load average ~100 on 12 cores); expect faster on an idle one"
    return out


# ========================================================================= figures
def figures(res, A, B, preds, label, shipped, glare_examples, glare_idx) -> None:
    plt = plt_setup()
    FIG.mkdir(parents=True, exist_ok=True)
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    # 1. augmentation examples
    rng = np.random.default_rng(5)
    syn = np.load(ROOT / "data" / "tiles" / "synthetic" / "crops.npz")
    base = A["patch"][int(np.nonzero(A["first"])[0][len(np.nonzero(A["first"])[0]) // 3])]
    ops = [("camera crop", base),
           ("glare (train)", np.clip(train_glare(base, rng), 0, 255).astype(np.uint8)),
           ("blur", cv2.GaussianBlur(base, (0, 0), 1.4)),
           ("exposure / WB", np.clip(base * np.array([0.75, 0.95, 1.25]) * 1.15, 0, 255).astype(np.uint8)),
           ("shadow", (base * np.where(np.arange(64)[None, :, None] > 30, 0.55, 1.0)).astype(np.uint8)),
           ("JPEG q=15", jpeg(base, 15)),
           ("meeple", np.clip(_meeple(base.astype(np.float32), np.random.default_rng(3)), 0, 255).astype(np.uint8)),
           ("turn 90°", rot_image(base, 1)),
           ("all, random", augment(base, rng)),
           ("all, random", augment(base, rng))]
    synk = [int(np.nonzero(syn["label"] == CAND_INDEX[(t, r)])[0][0]) for t, r in (("M", 1), ("D", 0), ("V", 2), ("B", 0))]
    synthetic_row = [(f"synthetic {CANDS[syn['label'][k]][0]}{CANDS[syn['label'][k]][1]}", syn["patch"][k]) for k in synk]
    synthetic_row += [("synthetic + aug", augment(syn["patch"][synk[0]], rng))]
    test_row = [(f"test glare {s_:.1f}", stress_glare(base, s_, seed=11)) for s_ in STRENGTHS[1:]]
    rows = [ops[:5], ops[5:], synthetic_row, test_row]
    fig, axes = plt.subplots(len(rows), 5, figsize=(15, 3.4 * len(rows)))
    for r, row in enumerate(rows):
        for c in range(5):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(row):
                ax.imshow(rgb(row[c][1]), interpolation="nearest")
                ax.set_title(row[c][0], fontsize=16)
    fig.suptitle("Training augmentation (rows 1-2), synthetic patches (row 3), test-only glare (row 4)", fontsize=19)
    fig.savefig(FIG / "cnn_augmentation.png")
    plt.close(fig)

    # 2. accuracy comparison
    acc_b = res["accuracy_B"]
    methods = ["template"] + [v for v in ("syn", "real", "syn_real") if v in acc_b] + [f"fused_{shipped}"]
    names = ["Templates\n(hand-built)"] + [VARIANT_NAMES[v].replace("CNN ", "CNN\n") for v in methods[1:-1]] + \
            [f"Fusion\n(templates +\n{VARIANT_NAMES[shipped].replace('CNN ', 'CNN ')})"]
    colors = [COL["template"]] + [COL[v] for v in methods[1:-1]] + [COL["fused"]]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    for ax, key, title in ((axes[0], "exact", "Exact (type + rotation)"), (axes[1], "shape", "Shape (shield twins merged)")):
        vals = [100 * acc_b[m]["all_crops"][key] for m in methods]
        firsts = [100 * acc_b[m]["first_look"][key] for m in methods]
        x = np.arange(len(methods))
        ax.bar(x - 0.2, vals, 0.4, color=colors, label="all crops")
        ax.bar(x + 0.2, firsts, 0.4, color=colors, alpha=0.45, hatch="//", label="first look per tile")
        for xi, v in zip(x, vals):
            ax.text(xi - 0.2, v + 0.8, f"{v:.1f}", ha="center", fontsize=13)
        for xi, v in zip(x, firsts):
            ax.text(xi + 0.2, v + 0.8, f"{v:.1f}", ha="center", fontsize=13, color="#444")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=13)
        ax.set_title(title)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("accuracy on game B (%)")
    axes[0].legend(loc="lower left")
    nb = res["datasets"][list(res["datasets"])[1]]
    fig.suptitle(f"Unseen game B: {nb['crops']} crops of {nb['tiles']} tiles", fontsize=19)
    fig.savefig(FIG / "cnn_accuracy.png")
    plt.close(fig)

    # 3. shield twins
    tw = res["shield_twins_B"]
    pairs = [p for p in tw if p != "all twins" and tw[p]["n_crops"] > 0] + ["all twins"]
    meths = [("template", "Templates", COL["template"]), (shipped, VARIANT_NAMES[shipped], COL[shipped]),
             (f"fused_{shipped}", "Fusion", COL["fused"])]
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(pairs))
    for i, (m, nm, c) in enumerate(meths):
        vals = [100 * tw[p][m]["shield_ok"] for p in pairs]
        ax.bar(x + (i - 1) * 0.27, vals, 0.27, color=c, label=nm)
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 1) * 0.27, v + 0.6, f"{v:.0f}", ha="center", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}\n{tw[p]['n_tiles']} tiles / {tw[p]['n_crops']} crops" for p in pairs], fontsize=13)
    ax.set_ylabel("shield present/absent correct (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right")
    ax.set_title("Shield twins on game B: is the coat of arms there?")
    fig.savefig(FIG / "cnn_shield_twins.png")
    plt.close(fig)

    # 4. glare robustness
    gl = res["glare_B"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    for m, nm, c in (("template", "Templates (hand-built)", COL["template"]), (shipped, VARIANT_NAMES[shipped], COL[shipped]),
                     ("fused", "Fusion", COL["fused"])):
        ax.plot(gl["strengths"], [100 * v for v in gl["curves"][m]["exact"]], "-o", color=c, lw=3, ms=9, label=nm)
        ax.plot(gl["strengths"], [100 * v for v in gl["curves"][m]["twin_exact"]], "--", color=c, lw=2, alpha=0.7)
    ax.set_xlabel("synthetic glare strength")
    ax.set_ylabel("exact accuracy on game B (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left")
    ax.set_title(f"Glare stress test ({gl['n_crops']} crops; dashed = shield-twin tiles)", fontsize=17)
    ex = np.vstack([np.hstack(list(e[:3])) for e in glare_examples])
    axes[1].imshow(rgb(ex), interpolation="nearest")
    axes[1].set_yticks([32 + 64 * k for k in range(len(gl["strengths"]))])
    axes[1].set_yticklabels([f"{s_:.1f}" for s_ in gl["strengths"]])
    axes[1].set_xticks([])
    axes[1].set_title("same crops, same glare", fontsize=17)
    for sp in axes[1].spines.values():
        sp.set_visible(False)
    fig.savefig(FIG / "cnn_glare.png")
    plt.close(fig)

    # 5. confusion summary: where errors go, by tile type (rows = truth), template vs fused
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.5))
    for ax, (m, nm) in zip(axes, (("template", "Templates"), (f"fused_{shipped}", "Fusion"))):
        p = preds[m]
        M = np.zeros((24, 24))
        for t_, q_ in zip(label, p):
            M[TYPES.index(CANDS[t_][0]), TYPES.index(CANDS[q_][0])] += 1
        present = M.sum(1) > 0
        rows_ = np.nonzero(present)[0]
        Mn = M[rows_] / M[rows_].sum(1, keepdims=True)
        rot_err = np.array([np.mean([(CANDS[t_][0] == CANDS[q_][0]) and t_ != q_ for t_, q_ in zip(label, p)
                                     if TYPES.index(CANDS[t_][0]) == r]) for r in rows_])
        off = Mn.copy()
        off[np.arange(len(rows_)), rows_] = 0
        im = ax.imshow(100 * off, cmap="Reds", vmin=0, vmax=max(10, 100 * off.max()), aspect="auto")
        ax.set_yticks(range(len(rows_)))
        ax.set_yticklabels([f"{TYPES[r]}  ({100 * (1 - Mn[k, r]):.0f}% type err, {100 * rot_err[k]:.0f}% rot err)"
                            for k, r in enumerate(rows_)], fontsize=10)
        ax.set_xticks(range(24))
        ax.set_xticklabels(TYPES, fontsize=12)
        ax.set_xlabel("predicted type")
        tot = acc(p, label)
        ax.set_title(f"{nm}: {100 * tot['exact']:.1f}% exact\n(off-diagonal = wrong type, % of row)", fontsize=16)
        fig.colorbar(im, ax=ax, fraction=0.04)
    axes[0].set_ylabel("true type")
    fig.savefig(FIG / "cnn_confusion.png")
    plt.close(fig)

    # 6. training curves (A validation) - handy for the methods slide
    train = json.loads((ROOT / "data" / "runs" / "cnn_train.json").read_text())
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for v, d in train["variants"].items():
        ax.plot([c["epoch"] for c in d["curve"]], [100 * c["val_exact"] for c in d["curve"]], "-o", color=COL[v],
                lw=2.5, label=VARIANT_NAMES[v])
    ax.axhline(100 * train["template_on_val"]["exact"], color=COL["template"], ls="--", lw=2, label="Templates")
    ax.set_xlabel("epoch")
    ax.set_ylabel("exact accuracy, game-A held-out tiles (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right")
    ax.set_title("Training: validation on held-out PHYSICAL tiles of game A")
    fig.savefig(FIG / "cnn_training.png")
    plt.close(fig)


# ============================================================================ runs
def first_reads(run_path: Path, truth_path: Path) -> dict:
    """How often the tracker's first label at placement was already the final one."""
    run = json.loads(run_path.read_text())
    truth = {(b["x"], b["y"]): canon(b["type"], b["rot"]) for b in json.loads(truth_path.read_text())["board"]}
    tl = run["timeline"]
    last = {}
    for e in tl:
        if e["ev"] == "tile" and not e.get("bootstrap"):
            last[(e["x"], e["y"])] = e                       # the placement that stayed
    placed_ok = raw_ok = n = 0
    for g, e in last.items():
        if g not in truth:
            continue
        n += 1
        placed_ok += canon(e["type"], e["rot"]) == truth[g]
        rt, rr = e["raw"][0], int(e["raw"][1:])
        raw_ok += canon(rt, rr) == truth[g]
    board = {(b["x"], b["y"]): canon(b["type"], b["rot"]) for b in run["board"]}
    return {"tiles_placed": n, "first_label_right": placed_ok, "first_raw_classifier_right": raw_ok,
            "corrections": sum(e["ev"] == "correct" for e in tl),
            "corrections_by_count_rule": sum(e["ev"] == "correct" and e.get("why") == "count" for e in tl),
            "retractions": sum(e["ev"] == "retract" for e in tl),
            "final_tiles": len(board), "final_agrees_with_reference": sum(board.get(g) == t for g, t in truth.items()),
            "reference_tiles": len(truth)}


def cmd_runs(a) -> None:
    res = results()
    out = res.setdefault("integration", {})
    for spec in a.game:
        name, before, after = spec.split(":")
        ref = ROOT / before                                   # labels = the (CNN-off) harvest run's final board
        out[name] = {"before_template_only": first_reads(ROOT / before, ref),
                     "after_with_cnn": first_reads(ROOT / after, ref),
                     "label_reference": before}
        if (ROOT / after).exists():
            out[name]["after_label_quality"] = label_quality(ROOT / after)
        print(name, json.dumps(out[name], indent=1))
    save(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--train-game", default="wc2026_final")
    c.add_argument("--test-game", default="wc2026_semi")
    c.add_argument("--glare-n", type=int, default=1500)
    r = sub.add_parser("runs")
    r.add_argument("--game", action="append", required=True, help="name:before_run.json:after_run.json")
    a = ap.parse_args()
    {"crops": cmd_crops, "runs": cmd_runs}[a.cmd](a)


if __name__ == "__main__":
    main()
