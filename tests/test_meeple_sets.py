"""Fast checks of the pure helpers behind the meeple pose sets and their training scripts."""
import numpy as np
import pytest

from vision import build_meeple_set as bms
from vision.meeple_cnn import SIDE
from vision.train_meeple_cnn import augment, jitter_pixels, sampling_weights


def test_sampling_weights_balance_poses_and_figures():
    key = np.array(['a'] * 8 + ['b'] * 2 + ['c'] * 2)
    y = np.array([0] * 8 + [1] * 2 + [1] * 2)
    w = sampling_weights(key, y)
    assert w.sum() == pytest.approx(1.0)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    assert w[key == 'b'].sum() == pytest.approx(w[key == 'c'].sum())


def test_augment_keeps_shape_and_is_seeded():
    x = np.random.default_rng(0).integers(0, 255, (3, SIDE, SIDE, 3), dtype=np.uint8)
    a = augment(x, np.random.default_rng(5))
    assert a.shape == x.shape and a.dtype == np.uint8
    assert np.array_equal(a, augment(x, np.random.default_rng(5)))
    assert jitter_pixels(x[0], np.random.default_rng(1)).shape == x[0].shape


def test_wanted_frames_spacing_and_cap():
    items = {(0, 0, 'blue'): (0, 10.0, 40.0, (0, 0), 'end'), (1, 0, 'blue'): (1, 10.0, 11.0, (0, 0), 'end')}
    keys = sorted(items)
    frames = bms.wanted_frames(items, keys, fps=4.0, max_crops=5)
    assert sum(v.count(0) for v in frames.values()) == 5          # capped
    assert 1 not in [i for v in frames.values() for i in v]       # too short a span: nothing after the start delay
    first = min(frames)
    assert first == round((10.0 + bms.START_DELAY_S) * 4.0)


def test_seam_neighbour_only_when_unique():
    event = {'t': 5.0, 'cam': (1, 1)}
    sight = bms.Sightings({(1, 1, 'blue'): [event]}, {}, {}, 120.0)
    end_key = {'t': 10.0, 'meeples': []}
    assert bms.seam_neighbour((0, 0, 'blue'), sight, end_key, (0, 0)) == (1, 1, 'blue')
    sight.events[(0, 1, 'blue')] = [event]
    assert bms.seam_neighbour((0, 0, 'blue'), sight, end_key, (0, 0)) is None


def test_add_samples_until_removal_or_window():
    sight = bms.Sightings({(0, 0, 'blue'): [{'t': 3.0, 'first': 2.0, 'cam': (5, 6)}]}, {(0, 0, 'blue'): [50.0]}, {}, 120.0)
    items = {}
    sight.add(items, (0, 0, 'blue'), True)
    assert items[(0, 0, 'blue')] == (1, 2.0, 50.0, (5, 6), '')
    sight.add(items, (9, 9, 'blue'), True)                         # never seen: not added
    assert len(items) == 1


def test_build_refuses_game_i(monkeypatch):
    monkeypatch.setattr('sys.argv', ['build_meeple_set', 'out', 'a,i'])
    with pytest.raises(SystemExit):
        bms.main()
