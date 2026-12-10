"""feature_fixes pieces that need no video: the rule that an occupied feature cannot be claimed,
and the pose read late for a meeple whose feature was decided without one."""
import numpy as np

from vision.features import claim
from vision.tracker import TrackerConfig
from vision.tracking.meeples import MeepleMixin


def _square(u0, u1, v0, v1, n=20):
    uu, vv = np.meshgrid(np.linspace(u0, u1, n), np.linspace(v0, v1, n))
    return np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float32)


def test_an_occupied_feature_cannot_be_claimed():
    """G turn 42: a farmer put down beside the city the same player's knight already holds; most of the
    figure shows over the city."""
    pts = _square(0.40, 0.76, 0.08, 0.44)                  # tile D: city along the top, a road across the middle
    assert claim("D", 0, pts, 0.57, 0.24)[1] == "city"
    assert claim("D", 0, pts, 0.57, 0.24, taken={"c1"})[1] == "city"        # the old nudge is not enough
    fid, ftype, _ = claim("D", 0, pts, 0.57, 0.24, taken={"c1"}, taken_hard=True)
    assert ftype == "field" and fid != "c1"
    # a standing figure there: the next feature a standing figure can be on
    assert claim("D", 0, pts, 0.57, 0.24, lying=False, taken={"c1"}, pose_decides=True, taken_hard=True)[1] == "road"


def test_the_rule_gives_way_when_nothing_is_free():
    """Every feature of the tile occupied: the board we hold is wrong somewhere, so the
    figure is judged as before."""
    pts = _square(0.40, 0.76, 0.08, 0.44)
    everything = {"c1", "r1", "f1", "f2"}
    assert claim("D", 0, pts, 0.57, 0.24, taken=everything, taken_hard=True) == \
        claim("D", 0, pts, 0.57, 0.24, taken=everything)


class _Late(MeepleMixin):
    """Just enough of a tracker for _late_pose."""
    def __init__(self, looks):
        self.cfg = TrackerConfig(players=["blue", "yellow"], feature_fixes=True)
        self.looks = list(looks)
        self.t = 100.0
        self.timeline = []
        self.m_frames = {}
        self.decided = []

    def _pose_readable(self, cell, colour=None):
        return True

    def _pose_look(self, board, m):
        return self.looks.pop(0)

    def _cam_point(self, cell, u=0.5, v=0.5):
        return [0.0, 0.0]

    def _decide_feature(self, key, foot, late=False):
        self.decided.append((key, foot["lying"], late))


def test_a_pose_read_late_decides_once():
    need = 2 * TrackerConfig(players=["blue", "yellow"]).meeple_refine_reads
    key = (-3, -4, "blue")
    # unreadable looks (the figure hangs over the board's edge) do not count
    tr = _Late([None] * 5 + [-0.2] * need + [-0.02] * need)
    foot = {"done": True, "lying": None, "u": 0.1, "v": 0.5}
    for _ in range(5 + need - 1):
        tr._late_pose(key, None, None, foot)
    assert tr.decided == [] and not foot.get("posed")
    tr._late_pose(key, None, None, foot)
    assert tr.decided == [(key, False, True)] and foot["lying"] is False     # standing
    ev = tr.timeline[-1]
    assert ev["ev"] == "pose" and ev["late"] and ev["pose"] is False and ev["n"] == need
    for _ in range(need):                                  # later looks (lying!) change nothing
        tr._late_pose(key, None, None, foot)
    assert len(tr.decided) == 1 and len(tr.looks) == need


def test_a_late_pose_between_the_two_marks_changes_nothing():
    need = 2 * TrackerConfig(players=["blue", "yellow"]).meeple_refine_reads
    tr = _Late([-0.11] * need)                             # neither lying (> -0.09) nor standing (< -0.13)
    foot = {"done": True, "lying": None, "u": 0.5, "v": 0.5}
    for _ in range(need):
        tr._late_pose((0, 1, "blue"), None, None, foot)
    assert tr.decided == [] and foot["posed"] and foot["lying"] is None
    assert tr.timeline[-1]["pose"] is None


def test_a_late_lying_is_logged_and_changes_nothing():
    """B 1304 s and D 397 s: knights at the edge of their tile, pooled -0.089 and -0.086."""
    need = 2 * TrackerConfig(players=["blue", "yellow"]).meeple_refine_reads
    tr = _Late([-0.086] * need)
    foot = {"done": True, "lying": None, "u": 0.4, "v": 0.86}
    for _ in range(need):
        tr._late_pose((3, 12, "blue"), None, None, foot)
    assert tr.decided == [] and foot["posed"] and foot["lying"] is None
    assert tr.timeline[-1]["pose"] is True and tr.timeline[-1]["late"]


def test_a_pose_known_at_the_decision_is_not_read_again():
    tr = _Late([-0.02] * 100)
    foot = {"done": True, "lying": False, "u": 0.5, "v": 0.5}
    for _ in range(60):
        tr._late_pose((0, 1, "blue"), None, None, foot)
    assert tr.decided == [] and len(tr.looks) == 100 and foot["lying"] is False
