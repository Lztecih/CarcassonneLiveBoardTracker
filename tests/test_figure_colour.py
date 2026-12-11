"""figure_lab (--figure-colour) pieces that need no video: a colour measured on the footage replaces
the built-in test for that colour only, the orange-disc rule follows it, and the option's parsing."""
import argparse

import cv2
import numpy as np
import pytest

from vision.grid import Lattice
from vision.meeples import DEFAULT_LAB, MeepleDetector, lab_hue, patch_lab
from vision.run_video import add_args, build_config
from vision.scoretrack import ScoreTrack
from vision.tracking.meeples import ORANGE_REDDER, orange_disc

P = 60
AMBER = (143.0, 127.0, 186.0)                              # game K's yellow figures (the built-in: 200,110,194)


def _bgr(lab):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[lab]]), cv2.COLOR_LAB2BGR)[0, 0])


def _board(figure_lab):
    """One dull green tile at cell (1, 1) of a 3 x 3 board, a figure-sized block of `figure_lab` on it."""
    bgr = np.zeros((3 * P, 3 * P, 3), np.uint8)
    bgr[...] = (90, 150, 120)
    cv2.rectangle(bgr, (P + 20, P + 22), (P + 38, P + 38), _bgr(figure_lab), -1)
    return bgr


def _found(det, bgr):
    lat = Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(3 * P, 3 * P))
    return [(m.cell, m.colour) for m in det.detect(bgr, lat, {(1, 1): (0.0, 0.0)})]


def test_an_amber_figure_needs_the_footage_colour():
    amber = _board(AMBER)
    assert _found(MeepleDetector(["yellow", "blue"]), amber) == []                     # darker than the built-in yellow allows
    assert _found(MeepleDetector(["yellow", "blue"], lab={"yellow": AMBER}), amber) == [((1, 1), "yellow")]


def test_the_built_in_yellow_is_untouched_without_a_given_colour():
    lemon = _board(DEFAULT_LAB["yellow"])
    for lab in (None, {}, {"blue": (70.0, 131.0, 100.0)}):                              # a colour given for another player
        det = MeepleDetector(["yellow", "blue"], lab=lab)
        assert "yellow" not in det.given
        assert _found(det, lemon) == [((1, 1), "yellow")]
    given = MeepleDetector(["yellow", "blue"], lab={"yellow": AMBER})
    assert given.given == {"yellow"} and _found(given, lemon) == []                    # the footage's colour replaces it


def test_the_orange_rule_follows_the_figures_colour():
    assert lab_hue(DEFAULT_LAB["yellow"]) - ORANGE_REDDER == 25.0                      # the broadcast's bound, as before
    amber_hue = lab_hue(AMBER)
    assert amber_hue == 25.0
    assert orange_disc("yellow", [24.0], lab_hue(DEFAULT_LAB["yellow"]))               # a disc on the broadcast
    assert not orange_disc("yellow", [24.0], amber_hue)                                # K's own figures measure 23-25
    assert orange_disc("yellow", [18.0], amber_hue)


def test_patch_lab_reads_a_figure():
    assert np.allclose(patch_lab(_board(AMBER), P + 29, P + 30), AMBER, atol=2.0)


def test_the_score_track_reader_takes_the_colour():
    rd = ScoreTrack((0, 0, 10, 10), ["yellow", "blue"], lab={"yellow": AMBER})
    assert rd._md.given == {"yellow"} and np.allclose(rd._md.lab["yellow"], AMBER)


def _cfg(*argv):
    ap = argparse.ArgumentParser()
    add_args(ap)
    return build_config(ap.parse_args(["--players", "yellow,blue", *argv]))


def test_the_option():
    assert _cfg().figure_lab == {}
    assert _cfg("--figure-colour", "yellow=143,127,186").figure_lab == {"yellow": AMBER}
    two = _cfg("--figure-colour", "yellow=143,127,186", "blue=70,131,100").figure_lab
    assert two == {"yellow": AMBER, "blue": (70.0, 131.0, 100.0)}
    for bad in ("red=143,127,186", "yellow=143,127", "yellow=a,b,c", "yellow=143,127,300", "yellow"):
        with pytest.raises(ValueError):
            _cfg("--figure-colour", bad)
