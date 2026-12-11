"""vision.grid.table_like: the old one-distance test on a dark coloured cloth, bit for bit; on a pale
table a shadow is table, a pale tile at the table's lightness is not, a dark sleeve is not."""
import cv2
import numpy as np

from vision.grid import table_like, table_mask

BLUE_CLOTH = np.array([63.0, 153.0, 76.0], np.float32)     # the broadcast's cloth
WHITE = np.array([193.0, 125.0, 128.0], np.float32)        # game K's table


def _old(lab, colour):
    return (((lab - colour) * np.array([0.35, 1.0, 1.0], np.float32)) ** 2).sum(axis=2) < 18.0 ** 2


def _px(*lab):
    return np.array([[lab]], np.float32)


def test_a_dark_coloured_cloth_is_judged_as_before():
    rng = np.random.default_rng(0)
    lab = rng.uniform(0, 255, (300, 300, 3)).astype(np.float32)
    lab[:150] = BLUE_CLOTH + rng.normal(0, 14, (150, 300, 3)).astype(np.float32)    # many pixels near the bound
    for cloth in (BLUE_CLOTH, np.array([59.0, 154.0, 76.0], np.float32), np.array([66.0, 157.0, 71.0], np.float32)):
        assert np.array_equal(table_like(lab, cloth), _old(lab, cloth))
    assert 0.2 < table_like(lab, BLUE_CLOTH)[:150].mean() < 0.8                     # the test does decide something


def test_a_shadow_on_a_pale_table_is_table():
    assert table_like(_px(193, 125, 128), WHITE)[0, 0]
    assert table_like(_px(130, 125, 127), WHITE)[0, 0] and not _old(_px(130, 125, 127), WHITE)[0, 0]   # grey shadow
    assert table_like(_px(135, 124, 118), WHITE)[0, 0]      # a deep shadow, turned bluish (10 off in chroma)
    assert not table_like(_px(188, 124, 118), WHITE)[0, 0]  # the same chroma where the table is lit: not table
    assert not table_like(_px(40, 127, 128), WHITE)[0, 0]   # a black sleeve: darker than any shadow
    assert table_like(_px(230, 126, 128), WHITE)[0, 0]      # glare


def test_a_pale_tile_at_the_tables_lightness_is_not_table():
    pale_city = _px(182, 133, 142)                          # K turn 53: 16 from the table's chroma, 11 darker
    assert _old(pale_city, WHITE)[0, 0] and not table_like(pale_city, WHITE)[0, 0]
    assert not table_like(_px(150, 105, 170), WHITE)[0, 0]  # field green


def test_table_mask_uses_it():
    bgr = cv2.cvtColor(np.full((60, 80, 3), WHITE, np.float32).astype(np.uint8), cv2.COLOR_LAB2BGR)
    bgr[10:30, 10:40] = cv2.cvtColor(np.uint8([[[130, 125, 127]]]), cv2.COLOR_LAB2BGR)[0, 0]          # a shadow
    bgr[35:55, 50:70] = cv2.cvtColor(np.uint8([[[150, 105, 170]]]), cv2.COLOR_LAB2BGR)[0, 0]          # a tile
    mask, colour = table_mask(bgr)
    assert np.allclose(colour, WHITE, atol=3)
    assert mask[10:30, 10:40].all() and not mask[35:55, 50:70].any()
