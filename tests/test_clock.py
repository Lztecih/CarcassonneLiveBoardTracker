"""Synthetic tests for vision.clock: a drawn chess clock (dark body, two blue
sideways 7-segment displays counting down, a white indicator dot beside the running
display) on a blue table, sampled at 4 frames/s."""
import cv2
import numpy as np

from vision import clock as C

FPS = 4.0
H, W = 360, 420
SEG_BGR = (255, 110, 100)       # LED blue as measured on the footage
# segments a..g of a 7-segment digit, as (x0, y0, x1, y1) in a 12x20 cell
SEGS = {"a": (2, 1, 10, 2), "b": (10, 2, 11, 9), "c": (10, 11, 11, 18), "d": (2, 18, 10, 19),
        "e": (1, 11, 2, 18), "f": (1, 2, 2, 9), "g": (2, 9, 10, 10)}
DIGITS = {0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg", 6: "acdefg",
          7: "abc", 8: "abcdefg", 9: "abcdfg"}
DISP_A = (200, 60)              # top-left corner of display a (x, y); b is 110 px lower
DISP_B = (200, 170)
DOT_DX = -36                    # dot: left of the display centre


def _display(time_left: float) -> np.ndarray:
    """4 upright digits (mm ss) on a dark window, rotated to lie sideways (22 x 66).
    Under one minute the clock shows seconds and tenths ("58.2"): the leading digit
    position is blank, the end digit is the tenths."""
    img = np.full((22, 66, 3), (45, 18, 18), np.uint8)
    if time_left < 60:
        tl = max(0.0, time_left)
        ss, tenths = int(tl), int(tl * 10 + 1e-6) % 10
        digits = [None, ss // 10, ss % 10, tenths]
    else:
        mm, ss = divmod(int(np.ceil(time_left)), 60)
        digits = [mm // 10, mm % 10, ss // 10, ss % 10]
    for k, d in enumerate(digits):
        x = 1 + k * 16 + (2 if k >= 2 else 0)
        for sg in DIGITS.get(d, ""):
            x0, y0, x1, y1 = SEGS[sg]
            cv2.rectangle(img, (x + x0, 1 + y0), (x + x1, 1 + y1), SEG_BGR, -1)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)   # 66 tall x 22 wide, seconds on top


def render(ta: float, tb: float, dot: str | None, cover: bool = False, rng=None, gain: float = 1.0):
    f = np.full((H, W, 3), (150, 45, 15), np.uint8)                      # blue cloth
    cv2.rectangle(f, (120, 30), (290, 290), (48, 44, 44), -1)            # dark clock body
    cv2.circle(f, (140, 60), 16, (200, 200, 200), -1)                    # silver buttons
    cv2.circle(f, (140, 260), 16, (200, 200, 200), -1)
    for (x, y), tl in ((DISP_A, ta), (DISP_B, tb)):
        cv2.rectangle(f, (x - 3, y - 3), (x + 24, y + 68), (30, 30, 30), -1)   # bezel
        d = _display(tl)
        f[y:y + 66, x:x + 22] = np.clip(d.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    for side, (x, y) in (("a", DISP_A), ("b", DISP_B)):
        c = (x + 11 + DOT_DX, y + 33)
        col = (245, 245, 245) if dot == side else (70, 70, 70)
        cv2.circle(f, c, 2, col, -1)
    if cover:
        cv2.rectangle(f, (150, 40), (300, 250), (120, 150, 210), -1)     # a hand (skin)
    if rng is not None:
        f = np.clip(f.astype(np.int16) + rng.integers(-6, 7, f.shape), 0, 255).astype(np.uint8)
    return f


def simulate(script, t_end, start=(600.0, 600.0), seed=0):
    """script: list of (t, running) changes, running in {"a", "b", None}; the dot shows
    the running side (or `dot_override` when given as a third tuple item).
    Extra: (t, "cover", duration).  Yields (t, frame)."""
    rng = np.random.default_rng(seed)
    times = {"a": start[0], "b": start[1]}
    running, dot = None, None
    covers = [(s[0], s[0] + s[2]) for s in script if s[1] == "cover"]
    changes = sorted([s for s in script if s[1] != "cover"], key=lambda s: s[0])
    dt = 1.0 / FPS
    t_prev = 0.0
    for i in range(int(round(t_end * FPS))):
        t = i * dt
        # advance the clock exactly, including changes between frames
        for s in changes:
            if t_prev < s[0] <= t or (i == 0 and s[0] == 0):
                if running is not None:
                    times[running] -= s[0] - t_prev
                    t_prev = s[0]
                running = s[1]
                dot = s[2] if len(s) > 2 else s[1]
        if running is not None:
            times[running] -= t - t_prev
        t_prev = t
        cov = any(c0 <= t < c1 for c0, c1 in covers)
        gain = 1.0 + 0.2 * np.sin(i * 1.7)          # the LEDs flicker in brightness
        yield t, render(times["a"], times["b"], dot, cov, rng, gain)


def run(script, t_end, **kw):
    frames = list(simulate(script, t_end, **kw))
    geo = C.find_clock([f for _, f in frames[::4]][:24])
    assert geo is not None
    r = C.ClockReader(fps=FPS, geometry=geo)
    rows = [r.update(f, t) for t, f in frames]
    return r, rows, r.finish()


def test_find_clock_geometry():
    frames = [f for _, f in simulate([(0, "a"), (6, "b")], 12)][::2]
    geo = C.find_clock(frames)
    assert geo is not None and geo.axis == "v"
    assert geo.a[1] < geo.b[1]                       # a is the top display
    ca, cb = geo.centre("a"), geo.centre("b")
    assert abs(ca[0] - (DISP_A[0] + 11)) <= 3 and abs(ca[1] - (DISP_A[1] + 33)) <= 6
    assert abs(cb[1] - (DISP_B[1] + 33)) <= 6
    for d, (x, y) in ((geo.dot_a, DISP_A), (geo.dot_b, DISP_B)):
        assert d is not None
        assert abs(d[0] - (x + 11 + DOT_DX)) <= 2 and abs(d[1] - (y + 33)) <= 2


def test_running_side_detected():
    r, rows, ev = run([(0, "a")], 20)
    late = [x for x in rows if x["t"] >= 4]
    assert all(x["running"] == "a" for x in late)
    assert all(x["visible"] for x in late)
    r, rows, ev = run([(0, "b")], 20)
    assert all(x["running"] == "b" for x in rows if x["t"] >= 4)


def test_switch_timed_within_half_second():
    t_sw = 10.3
    r, rows, ev = run([(0, "a"), (t_sw, "b")], 25)
    sw = [e for e in ev if e["from"] == "a" and e["to"] == "b"]
    assert len(sw) == 1
    assert abs(sw[0]["t"] - t_sw) <= 0.5
    assert sw[0]["flags"] == []


def test_switch_without_dot_uses_ticks():
    # dot unreadable (never lit): the ticks alone still find the switch, about 1 s late
    t_sw = 10.3
    r, rows, ev = run([(0, "a", None), (t_sw, "b", None)], 25)
    sw = [e for e in ev if e["from"] == "a" and e["to"] == "b"]
    assert len(sw) == 1 and 0 <= sw[0]["t"] - t_sw <= 2.0


def test_covered_displays_hold_state():
    r, rows, ev = run([(0, "a"), (10, "cover", 2.0)], 20)
    cov = [x for x in rows if 10 <= x["t"] < 12]
    assert cov and all(not x["visible"] for x in cov)
    assert all(x["running"] == "a" for x in cov)
    assert all(x["running"] == "a" for x in rows if x["t"] >= 4)
    assert [e for e in ev if e["t"] > 4] == []
    assert len(r.covers) == 1 and not r.covers[0]["switch"]


def test_press_under_hand_is_found_after_it():
    # the switch happens while the hand covers the clock: reported when it leaves
    r, rows, ev = run([(0, "a"), (10, "cover", 1.5), (10.6, "b")], 20)
    sw = [e for e in ev if e["from"] == "a" and e["to"] == "b"]
    assert len(sw) == 1 and 10.0 <= sw[0]["t"] <= 12.0
    assert r.covers[0]["switch"]


def test_quick_reversal_is_two_switches_flagged_bounce():
    r, rows, ev = run([(0, "a"), (10.1, "b"), (11.3, "a")], 22)
    sw = [e for e in ev if e["t"] > 5]
    assert [(e["from"], e["to"]) for e in sw] == [("a", "b"), ("b", "a")]
    assert all("bounce" in e["flags"] for e in sw)
    assert abs(sw[0]["t"] - 10.1) <= 0.5 and abs(sw[1]["t"] - 11.3) <= 0.5


def test_very_short_reversal_is_kept_as_short():
    # b runs only 0.6 s: shorter than the debounce, still reported (flag "short")
    r, rows, ev = run([(0, "a"), (10.1, "b"), (10.7, "a")], 20)
    sw = [e for e in ev if e["t"] > 5]
    assert len(sw) == 2
    assert all("short" in e["flags"] and "bounce" in e["flags"] for e in sw)


def test_nothing_running_is_none():
    # before the start: both displays show their time, no dot, nothing counts
    r, rows, ev = run([(0, None)], 12)
    assert all(x["running"] is None for x in rows)
    assert ev == []


def test_pause_with_dot_still_lit_is_none():
    # paused clock: the dot stays lit on a, nothing counts -> None, then resume
    r, rows, ev = run([(0, "a"), (10, None, "a"), (20, "a")], 30)
    kinds = [(e["from"], e["to"]) for e in ev if e["t"] > 5]
    assert kinds == [("a", None), (None, "a")]
    pause, resume = [e for e in ev if e["t"] > 5]
    assert "pause" in pause["flags"] and "resume" in resume["flags"]
    assert 9.5 <= pause["t"] <= 11.5          # first evidence: just after the last change
    assert 19.5 <= resume["t"] <= 22.0        # needs the display to count again
    # the per-frame state turns None only once the pause is confirmed (last tick window + NONE_AFTER + DEBOUNCE)
    assert all(x["running"] is None for x in rows if 10 + 1.5 + C.NONE_AFTER + C.DEBOUNCE + 1.0 <= x["t"] < 20.5)


def test_label_events_flags():
    ev = [{"t": 0, "from": None, "to": "a"},
          {"t": 10, "from": "a", "to": "b"}, {"t": 11, "from": "b", "to": "a"},   # bounce
          {"t": 30, "from": "a", "to": "b"}, {"t": 34, "from": "b", "to": "a"},   # quick
          {"t": 60, "from": "a", "to": "b"}, {"t": 61.5, "from": "b", "to": "a"},
          {"t": 63, "from": "a", "to": "b"},                                       # flip run
          {"t": 90, "from": "b", "to": None}]
    out = C.label_events(ev)
    assert out[0]["flags"] == ["start"]
    assert "bounce" in out[1]["flags"] and "bounce" in out[2]["flags"]
    assert "quick" in out[3]["flags"] and "bounce" not in out[3]["flags"]
    assert all("flip_run" in out[i]["flags"] for i in (5, 6, 7))
    assert "flip_run" not in out[3]["flags"]
    assert out[8]["flags"] == ["pause"]


def test_cost_per_frame_is_small():
    import time
    frames = list(simulate([(0, "a")], 6))
    geo = C.find_clock([f for _, f in frames])
    big = np.zeros((1080, 1920, 3), np.uint8)
    r = C.ClockReader(fps=FPS, geometry=geo)
    t0 = time.perf_counter()
    for t, f in frames:
        big[:H, :W] = f
        r.update(big, t)
    ms = 1000 * (time.perf_counter() - t0) / len(frames)
    assert ms < 5.0


# ---------------------------------------------------------------- frame-by-frame start
def _events_key(ev):
    return [(e["t"], e["from"], e["to"], tuple(e["flags"])) for e in ev]


def test_frame_by_frame_finds_clock_and_replays_the_start():
    # displays lit (10:00, no dot) for 15 s, then a starts, b at 30 s, a at 42 s
    script = [(0, None), (15.2, "a"), (30.1, "b"), (42.3, "a")]
    frames = list(simulate(script, 55))
    live = C.ClockReader(fps=FPS)
    rows, seen = [], []
    for t, f in frames:
        rows.append(live.update(f, t))
        seen.append(len(live.events))
    assert live.geo is not None and live.geo.dot_a is not None and live.geo.dot_b is not None
    # geometry from the displays alone, long before the start; dots once a counts
    assert live.geo_log[0]["t"] < 6.0
    assert 15.2 < live.acquired_at < 15.2 + 8.0
    # nothing was reported before the reading began; the start came late, by replay
    first = next(i for i, n in enumerate(seen) if n)
    assert frames[first][0] == live.acquired_at
    ev = live.finish()
    assert [(e["from"], e["to"]) for e in ev] == [(None, "a"), ("a", "b"), ("b", "a")]
    assert abs(ev[0]["t"] - 15.2) <= 0.5 and "start" in ev[0]["flags"]
    # confirmed_at keeps increasing along the list (also across the replay)
    ca = [e["confirmed_at"] for e in ev]
    assert ca == sorted(ca)
    # the replayed rows replaced the placeholders: one row per frame, in order
    assert [r["t"] for r in live.rows] == [t for t, _ in frames]
    assert all(r["running"] == "a" for r in live.rows if 18 <= r["t"] < 30)
    # same events as a reader given the geometry beforehand (batch mode)
    geo = C.find_clock([f for _, f in frames[60::4]][:24],
                       later=[f for _, f in frames[64::4]][:24])
    batch = C.ClockReader(fps=FPS, geometry=geo)
    for t, f in frames:
        batch.update(f, t)
    assert _events_key(batch.finish()) == _events_key(ev)


def test_frame_by_frame_ignores_a_hand_before_the_start():
    # a hand over the clock before the start must not be taken for a running display
    script = [(0, None), (6, "cover", 1.5), (12, "cover", 1.0), (20.1, "b")]
    live = C.ClockReader(fps=FPS)
    for t, f in simulate(script, 34):
        live.update(f, t)
    assert live.acquired_at is not None and live.acquired_at > 20.1
    ev = live.finish()
    assert [(e["from"], e["to"]) for e in ev] == [(None, "b")]
    assert abs(ev[0]["t"] - 20.1) <= 0.5


def test_frame_by_frame_without_clock_finds_nothing():
    live = C.ClockReader(fps=FPS)
    blank = np.full((H, W, 3), (150, 45, 15), np.uint8)
    for i in range(80):
        live.update(blank, i / FPS)
    assert live.geo is None and live.events == []


# ---------------------------------------------------------------- the last minute
def test_last_minute_tenths_defeat_the_end_digit():
    # seconds and tenths: the end digit (tenths) is the same one second later at 4 fps
    f0, f1 = _display(44.75), _display(43.75)
    pad = 6
    big = lambda d: cv2.copyMakeBorder(d, pad, pad, 3, 3, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    a, b = big(f0), big(f1)
    m, om = C.seg_mask(a), C.seg_mask(b)
    ba, bb = a[..., 0].astype(np.int16), b[..., 0].astype(np.int16)
    assert C.end_change(ba, m, bb, om, "v") < C.TICK_PIX           # the old cue sees nothing
    assert C.last_minute_slot(m, om, "v", pad) is not None
    assert C.end_change(ba, m, bb, om, "v", pad) >= C.TICK_PIX      # the seconds digit does
    # minutes:seconds is not taken for the last minute
    c, d = big(_display(185.0)), big(_display(184.0))
    assert C.last_minute_slot(C.seg_mask(c), C.seg_mask(d), "v", pad) is None


def test_last_minute_running_side_from_ticks_alone():
    # a display runs below one minute and its dot is unreadable: the ticks alone must
    # find it, and the stopped display (also in its last minute) must not tick.  The
    # display boxes come from minutes:seconds frames, as in a game.
    geo = C.find_clock([f for _, f in simulate([(0, "a"), (6, "b")], 12)][::2])
    for script, side in (([(0, "a", None)], "a"), ([(0, "b", None)], "b")):
        frames = list(simulate(script, 20, start=(50.0, 40.0)))
        r = C.ClockReader(fps=FPS, geometry=C.Geometry(a=geo.a, b=geo.b, axis=geo.axis))
        rows = [r.update(f, t) for t, f in frames]
        late = [x for x in rows if x["t"] >= 4]
        assert all(x["running"] == side for x in late)
        other = 1 if side == "a" else 0
        assert sum((x["tick"][other] or 0) >= C.TICK_PIX for x in late) <= 1
