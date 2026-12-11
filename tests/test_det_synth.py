"""det_synth: the boards of the live training set are unchanged without `wide`, and `wide` boards
(synth2) have what it adds: either edition, a neutral table, a low-bitrate picture, labels inside."""
import cv2
import numpy as np

from vision.det_synth import render, soften, table_colour


def test_render_is_deterministic_and_wide_only_adds():
    a, ia, la = render(1234)
    b, ib, lb = render(1234)
    assert np.array_equal(a, b) and np.array_equal(ia, ib) and la == lb
    c, _, lc = render(1234, wide=True, edition="c3", table="blue", soft=False, shadows=False)
    assert c.shape == a.shape and lc                                        # the same frame size, tiles labelled


def test_wide_boards():
    for seed in (5, 6):
        img, ign, labels = render(seed, wide=True, edition="c2", table="neutral", soft=True, shadows=True)
        H, W = img.shape[:2]
        assert labels and all(0 <= l["x"] < W and 0 <= l["y"] < H and not ign[int(l["y"]), int(l["x"])] for l in labels)


def test_neutral_tables_have_little_colour():
    rng = np.random.default_rng(0)
    sats = [cv2.cvtColor(np.uint8([[table_colour(rng, "neutral")]]), cv2.COLOR_BGR2HSV)[0, 0, 1] for _ in range(200)]
    assert np.percentile(sats, 90) < 100                                    # white, grey, black, pale wood


def test_soften_keeps_the_frame():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out = soften(img, rng)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.abs(cv2.Laplacian(out, cv2.CV_32F)).mean() < np.abs(cv2.Laplacian(img, cv2.CV_32F)).mean()   # softer
