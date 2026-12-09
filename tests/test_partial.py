"""read_partial pieces that need no video: the visible mask, the masked template match and
the margin gate."""
import numpy as np

from vision.classify import CANDS, PAD, S, W_LAB, TileClassifier
from vision.grid import Lattice
from vision.tracking.board import STATIC_RANGE, changed_mask, seen_points, visible_mask, visible_share
from vision.tracking.tiles import legal_margin, partial_match_ok

P = 60.0
LAT = Lattice(angle=0.0, pitch=P, ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(600, 400), score=1.0)


def _fake_classifier(seed=0):
    """A TileClassifier with one random template per candidate (no reference art needed)."""
    clf = TileClassifier.__new__(TileClassifier)
    rng = np.random.default_rng(seed)
    T = rng.uniform(0, 255, (len(CANDS), S, S, 3)).astype(np.float32)
    clf.edition, clf.templates, clf.tw = "x", {"x": T}, {"x": np.ascontiguousarray(T * W_LAB)}
    clf.tpl_cand = np.arange(len(CANDS))
    clf.gain, clf.bias = np.ones(3, np.float32), np.zeros(3, np.float32)
    return clf, T, rng


def test_margin_gate():
    legal = np.zeros(len(CANDS), bool)
    legal[[3, 7]] = True
    c = np.full(len(CANDS), 900.0, np.float32)
    c[3], c[7] = 200.0, 290.0
    assert legal_margin(c, legal) == 90.0
    assert partial_match_ok(c, legal, 450.0, 60.0)
    assert not partial_match_ok(c, legal, 450.0, 100.0)            # two legal tiles fit about as well: unread
    c[5] = 150.0                                                   # an illegal tile fits better
    assert not partial_match_ok(c, legal, 450.0, 60.0)
    one = np.zeros(len(CANDS), bool)
    one[3] = True
    assert legal_margin(c, one) == float("inf")


def test_changed_mask():
    lo = np.full((20, 30), 100, np.uint8)
    hi = lo.copy()
    hi[:, :15] = 100 + STATIC_RANGE                                # the left half changed, the right never did
    vis = changed_mask(lo, hi)
    assert vis[:, :12].all() and not vis[:, 13:].any()             # never-changed part grown by HIDDEN_GROW


def test_visible_mask():
    changed = np.zeros((20, 30), np.uint8)
    changed[:10] = 1                                               # a tile laid on the top half
    is_table = np.zeros((20, 30), np.uint8)
    is_table[10:, :10] = 1                                         # untouched cloth bottom left; graphic bottom right
    vis = visible_mask(changed, is_table, (0, 0, 25, 20))
    assert vis[:10, :25].all() and vis[10:, :10].all()
    assert not vis[10:, 10:].any() and not vis[:, 25:].any()       # the graphic, and outside the box


def test_visible_share_and_points():
    vis = np.ones((400, 600), np.uint8)
    vis[90:, :] = 0                                                # a graphic over the bottom of the picture
    assert visible_share(vis, LAT, (2, 0)) == 1.0
    assert visible_share(vis, LAT, (2, 1)) == 0.5                  # rows 60..120: top half visible
    assert visible_share(vis, LAT, (9, 3)) == 0.0
    q = seen_points(LAT, (8, -1), np.linspace(0.0, 1.0, 3), vis.shape, np.ones_like(vis))
    assert len(q) == 3 and (q[:, 1] == 0).all()                    # off the picture above: only its bottom row
    assert len(seen_points(LAT, (8, -1), np.linspace(0.0, 1.0, 3), vis.shape)) == 9   # no mask: clipped, as before


def test_crop_weights_picture_edge():
    clf, _, _ = _fake_classifier()
    vis = np.ones((400, 600), np.uint8)
    w = clf.crop_weights(vis, LAT, 3, 6)                           # rows 360..420 of a 400-row picture
    inner = w[PAD:PAD + S, PAD:PAD + S]
    assert abs(inner.mean() - 40 / 60) < 0.05
    assert inner[0].min() > 0.99 and inner[-1].max() < 0.01


def test_masked_costs_ignore_hidden_part():
    clf, T, rng = _fake_classifier()
    k = 17
    crop = np.zeros((S + 2 * PAD, S + 2 * PAD, 3), np.float32)
    crop[PAD:PAD + S, PAD:PAD + S] = T[k]
    crop[PAD + S // 2:] = rng.uniform(0, 255, crop[PAD + S // 2:].shape)   # bottom half: something else on top
    w = np.ones(crop.shape[:2], np.float32)
    w[PAD + S // 2:] = 0.0
    c, sh = clf.masked_costs(crop, w)
    assert int(np.argmin(c)) == k and c[k] < 1.0 and tuple(sh[k]) == (0, 0)
    full, _ = clf.masked_costs(crop, np.ones_like(w))
    assert full[k] > 100.0                                         # the whole crop: the hidden half costs a lot
