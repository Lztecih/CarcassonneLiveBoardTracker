"""The shield-aimed meeple occluder of vision/augment.py (augment occ=1/2): where the shield
spots are, and that the occluder only paints - shape and dtype stay, the input is untouched."""
import numpy as np
import pytest

from vision.augment import P, TILE_OFF, TILE_PX, augment, occluder, real_meeple, rot_label, shield_spots
from vision.classify import CAND_INDEX, CANDS

TWINS = [k for k, (t, _) in enumerate(CANDS) if t in "MNOPQRSTFG"]


def _turn(pt, q):
    """A patch point after q clockwise quarter turns of the picture (as rot_image)."""
    x, y = pt
    for _ in range(q % 4):
        x, y = P - y, x
    return x, y


def _same(a, b):
    return np.allclose(sorted(a), sorted(b), atol=1e-6)


def test_shield_spot_at_rotation_0():
    assert _same(shield_spots(CAND_INDEX[("M", 0)]), [(TILE_OFF + 0.11 * TILE_PX, TILE_OFF + 0.11 * TILE_PX)])
    # F is 2-fold symmetric: both art orientations
    assert _same(shield_spots(CAND_INDEX[("F", 0)]), [(TILE_OFF + 0.87 * TILE_PX, TILE_OFF + 0.53 * TILE_PX),
                                                       (TILE_OFF + 0.13 * TILE_PX, TILE_OFF + 0.47 * TILE_PX)])


@pytest.mark.parametrize("k", TWINS)
def test_shield_spots_turn_with_the_picture(k):
    for q in range(1, 4):
        assert _same(shield_spots(rot_label(k, q)), [_turn(p, q) for p in shield_spots(k)])


def test_plain_twin_has_its_shielded_twins_spot():
    for plain, shielded, off in (("N", "M", 0), ("P", "O", 0), ("R", "Q", 0), ("T", "S", 0), ("G", "F", 1)):
        for r in range(4):
            if (plain, r) in CAND_INDEX:
                k = CAND_INDEX[(shielded, (r - off) % (2 if shielded == "F" else 4))]
                assert _same(shield_spots(CAND_INDEX[(plain, r)]), shield_spots(k))


def test_no_spot_for_other_types():
    assert all(shield_spots(k) == [] for k in range(len(CANDS)) if k not in TWINS)


def test_occluder_keeps_shape_and_dtype():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (P, P, 3)).astype(np.uint8)
    keep = img.copy()
    for i in range(40):
        k = TWINS[i % len(TWINS)] if i % 2 else int(rng.integers(len(CANDS)))
        m = real_meeple(img, rng, None if i % 3 else (P / 2, P / 2))
        assert m.shape == (P, P, 3) and m.dtype.kind == "f"
        o = occluder(img.astype(np.float32), rng, k, context=0.35 if i % 2 else 0.0)
        assert o.shape == (P, P, 3) and o.dtype.kind == "f"
        for occ in (0, 1, 2):
            a = augment(img, rng, label=k, occ=occ)
            assert a.shape == (P, P, 3) and a.dtype == np.uint8
    assert np.array_equal(img, keep)


def test_occ0_ignores_the_label():
    img = np.full((P, P, 3), 120, np.uint8)
    a = augment(img, np.random.default_rng(3))
    b = augment(img, np.random.default_rng(3), label=TWINS[0], occ=0)
    assert np.array_equal(a, b)
