"""The whole-game move decoder on synthetic games played with the engine: tiles removed,
read late, hidden, a missed press, a pause, a reversed press.  What is deducible must be
restored; what is not must say "unknown"; no move without a tile behind it."""
import json
import random

import pytest

from carcassonne import tiles as T
from carcassonne.engine import Game
from vision import compare_turns as CT
from vision.decode_moves import decode

PLAYERS = ["yellow", "blue"]
SEATS = {"yellow": "south", "blue": "north"}
SIDE = {"yellow": "b", "blue": "a"}


def play(seed):
    """A full legal game of 71 moves (yellow first): [{n, t, cell, type, rot, player, meeple}]."""
    for s in range(seed, seed + 200):
        rng = random.Random(s)
        bag = [t for t in T.TYPES for _ in range(T.COUNTS[t] - (t == T.START))]
        rng.shuffle(bag)
        g = Game(PLAYERS)
        moves, t, ok = [], 100.0, True
        for n in range(1, 72):
            me = g.current_player
            ttype = bag.pop()
            opts = g.legal_placements(ttype)
            if not opts:
                ok = False
                break
            x, y, r = opts[rng.randrange(len(opts))]
            t += rng.uniform(8, 30)
            g.place_tile(x, y, ttype, r)
            meeple = None
            if rng.random() < 0.3 and g.meeples_left(me) > 0:
                for f in T.features(ttype, r):
                    root = g.group_of(x, y, f["id"])
                    if not g.group_meeples(root) and not g.groups[root]["complete"] and f["type"] != "field":
                        g.place_meeple(x, y, me, feature=f["id"])
                        u, v = T.primary_anchor(ttype, r, f["id"])
                        meeple = {"colour": me, "feature_type": f["type"], "feature_id": f["id"], "uv": [u, v]}
                        break
            g.end_turn()
            moves.append({"n": n, "t": round(t, 2), "cell": [x, y], "type": ttype, "rot": r, "player": me,
                          "meeple": meeple})
        if ok:
            return moves
    raise RuntimeError("no full game")


def make_run(moves, drop=(), hidden=(), filled=(), late=None, final=True, at_end=None, outage=None):
    """A run file as the tracker writes it.  drop: turn numbers never read; hidden: turns seen
    as hidden moves, tile never read; filled: hidden moves whose tile was read later; late:
    {n: read time} tiles read late with no date of their own."""
    late = late or {}
    tl = [{"t": 90.0, "ev": "start", "x": 0, "y": 0, "type": T.START, "rot": 0}]
    for m in moves:
        n, (x, y) = m["n"], m["cell"]
        if n in drop:
            continue
        lay = m["t"]
        if n in hidden or n in filled:
            tl.append({"t": lay + 8, "ev": "hidden", "x": x, "y": y, "t0": lay + 0.5, "t_lo": lay + 0.5,
                       "player": m["player"], "turn": n})
            if n in filled:
                tl.append({"t": lay + 60, "ev": "tile", "x": x, "y": y, "type": m["type"], "rot": m["rot"],
                           "filled": True, "first": lay + 60})
            continue
        rt = late.get(n, lay + 1.25)
        tl.append({"t": rt + 0.25, "ev": "tile", "x": x, "y": y, "type": m["type"], "rot": m["rot"], "player": None,
                   "first": rt, "from": SEATS[m["player"]] if n not in late else None,
                   "edge": ["south"] if n > 20 else []})
        mp = m["meeple"]
        if mp and n not in late:
            tl.append({"t": rt + 1.0, "ev": "meeple", "x": x, "y": y, "player": mp["colour"],
                       "feature": mp["feature_id"], "ftype": mp["feature_type"], "retro": False,
                       "u": mp["uv"][0], "v": mp["uv"][1]})
    if outage:                                          # the tracker lost the board (lost, found again)
        tl.append({"t": outage[0], "ev": "lost"})
        tl.append({"t": outage[1], "ev": "relocate", "since": outage[0]})
    end = at_end or moves[-1]["t"] + 40
    if final:
        tl.append({"t": end, "ev": "final"})
    tl.sort(key=lambda e: e["t"])
    return {"timeline": tl, "final_state": {"players": [{"id": p, "seat": SEATS[p]} for p in PLAYERS]},
            "moves": [{"n": m["n"], "cell": m["cell"], "flags": ["read_late"]} for m in moves if m["n"] in late],
            "roi": None, "near_blobs": []}


def make_clock(moves, missed=None, pause=None, reversal=None):
    """Chess clock events: each mover presses ~1.75 s after laying.  missed: turn whose press
    failed; pause: (turn, seconds) paused and resumed inside that turn; reversal: turn during
    which the next player's clock is started and stopped again within 3 s."""
    ev = [{"t": moves[0]["t"] - 15, "from": None, "to": SIDE[moves[0]["player"]], "flags": ["start"]}]
    for i, m in enumerate(moves):
        nxt = moves[i + 1]["player"] if i + 1 < len(moves) else None
        prev_t = moves[i - 1]["t"] + 1.75 if i else moves[0]["t"] - 15
        if pause and pause[0] == m["n"]:
            p0 = (prev_t + m["t"]) / 2 - pause[1] / 2
            ev.append({"t": p0, "from": SIDE[m["player"]], "to": None, "flags": ["pause"]})
            ev.append({"t": p0 + pause[1], "from": None, "to": SIDE[m["player"]], "flags": ["resume"]})
        if reversal == m["n"]:
            r0 = (prev_t + m["t"]) / 2
            other = "a" if SIDE[m["player"]] == "b" else "b"
            ev.append({"t": r0, "from": SIDE[m["player"]], "to": other, "flags": ["quick"]})
            ev.append({"t": r0 + 2.5, "from": other, "to": SIDE[m["player"]], "flags": ["quick"]})
        if nxt is None:
            ev.append({"t": m["t"] + 4, "from": SIDE[m["player"]], "to": None, "flags": ["pause"]})
            break
        if missed == m["n"]:
            continue
        ev.append({"t": m["t"] + 1.75, "from": SIDE[m["player"]], "to": SIDE[nxt], "flags": []})
    ev.sort(key=lambda e: e["t"])
    return {"events": ev, "timeline": [{"t": int(moves[-1]["t"]) + 5}]}


def by_n(res):
    return {t["n"]: t for t in res["turns"]}


@pytest.fixture(scope="module")
def game():
    return play(7)


def test_everything_seen(game):
    res = decode(make_run(game), make_clock(game))
    assert len(res["turns"]) == 71
    for t, m in zip(res["turns"], game):
        assert (t["cell"], t["type"], t["rot"], t["player"]) == (m["cell"], m["type"], m["rot"], m["player"])
        assert t["source"] == "read"
    assert res["count"]["game_ended"] and res["count"]["count_conflict"] is None


def test_unread_tiles_with_clock(game):
    drop = {30, 31, 50}
    res = decode(make_run(game, drop=drop), make_clock(game))
    assert len(res["turns"]) == 71
    out = by_n(res)
    for m in game:
        assert out[m["n"]]["player"] == m["player"], m["n"]
    for n in drop:
        t = out[n]
        assert t["source"] == "unknown" and t["cell"] is None and t["meeple_source"] == "unknown"
        assert game[n - 1]["type"] in t["candidates"]["types"]
    for m in game:                                      # every read tile keeps its own turn number
        if m["n"] not in drop:
            assert out[m["n"]]["cell"] == m["cell"]


def test_unread_tiles_without_clock_never_invents(game):
    drop = {30, 31}
    res = decode(make_run(game, drop=drop, final=False))
    assert len(res["turns"]) == 69                      # no tile evidence for the other two
    assert all(t["source"] == "read" for t in res["turns"])
    assert "evidence only" in res["count"]["basis"]


def test_unread_tiles_game_end_without_clock(game):
    res = decode(make_run(game, drop={40}))
    assert len(res["turns"]) == 71                      # the game ended: the whole box
    assert sum(t["source"] == "unknown" for t in res["turns"]) == 1
    assert res["count"]["moves_from_game_end_only"] == 1


def _unique_fit_turn(game):
    """A turn whose tile is the only way to fill its cell, given the finished board."""
    board = {(0, 0): (T.START, 0)}
    for m in game:
        board[tuple(m["cell"])] = (m["type"], m["rot"])
    for m in game[20:]:
        c = tuple(m["cell"])
        pat = []
        for s, (dx, dy) in T.DELTA.items():
            nb = board.get((c[0] + dx, c[1] + dy))
            pat.append(T.rot_edges(*nb)[T.opposite(s)] if nb else "?")
        fits = [(t, r) for t, r in T.fitting("".join(pat)) if t == m["type"]]
        if pat.count("?") == 0 and len(fits) == 1 and T.unique_rotations(m["type"]).count(m["rot"]):
            return m
    pytest.skip("no fully surrounded tile")


def test_hidden_move_deduced_from_box_and_edges(game):
    m = _unique_fit_turn(game)
    res = decode(make_run(game, hidden={m["n"]}), make_clock(game))
    t = by_n(res)[m["n"]]
    assert t["cell"] == m["cell"] and t["player"] == m["player"]
    assert t["source"] == "deduced" and t["type"] == m["type"]
    assert CT.canon(t["type"], t["rot"]) == CT.canon(m["type"], m["rot"])
    assert "why" in t


def test_hidden_move_ambiguous_says_unknown(game):
    m = _unique_fit_turn(game)
    other = next(x for x in game[5:] if x["type"] != m["type"] and x["n"] != m["n"])
    res = decode(make_run(game, hidden={m["n"]}, drop={other["n"]}), make_clock(game))
    t = by_n(res)[m["n"]]
    # two unread tiles in the box: the hidden cell is deduced only if just one of them fits
    assert t["source"] in ("deduced", "unknown")
    if t["source"] == "unknown":
        assert t["candidates"]
    assert by_n(res)[other["n"]]["source"] == "unknown"


def test_hidden_filled_is_read_late(game):
    res = decode(make_run(game, filled={25}), make_clock(game))
    t = by_n(res)[25]
    assert t["source"] == "read late" and t["cell"] == game[24]["cell"] and t["player"] == game[24]["player"]


def test_undated_late_tile_goes_into_an_empty_turn(game):
    m = game[34]                                        # turn 35, read after an outage, with no date
    lost = game[36]["t"] + 1.0
    res = decode(make_run(game, late={35: lost + 13}, outage=(lost, lost + 12)), make_clock(game))
    t = by_n(res)[35]
    assert t["cell"] == m["cell"] and t["source"] == "read late" and t["player"] == m["player"]
    assert [x["cell"] for x in res["turns"]] == [x["cell"] for x in game]


def test_missed_press(game):
    res = decode(make_run(game, drop={44}), make_clock(game, missed=40))
    out = by_n(res)
    assert all(out[m["n"]]["player"] == m["player"] for m in game)
    assert "press was missed" in out[41]["why"]


def test_pause_does_not_split_a_turn(game):
    res = decode(make_run(game), make_clock(game, pause=(33, 60)))
    assert len(res["turns"]) == 71
    assert all(t["player"] == m["player"] for t, m in zip(res["turns"], game))


def test_reversed_press_is_not_a_turn(game):
    res = decode(make_run(game, final=False), make_clock(game, reversal=20))
    assert len(res["turns"]) == 71 - 0 and res["count"]["clock_turns_no_tile"] == 0
    assert all(t["player"] == m["player"] for t, m in zip(res["turns"], game))


def test_clock_counts_unseen_turns_in_progress(game):
    drop = {30}
    run = make_run(game, drop=drop, final=False)
    res = decode(run, make_clock(game))
    assert len(res["turns"]) == 71 and res["count"]["clock_turns_no_tile"] == 1
    t = game[45]["t"] + 3.0                             # decode up to turn 46 (read, clock pressed): moves = tiles down
    res = decode(run, make_clock(game), at=t)
    assert len(res["turns"]) == 46
    assert [x["player"] for x in res["turns"]] == [m["player"] for m in game[:46]]


def test_scoring_decoded(game, tmp_path):
    drop = {30}
    res = decode(make_run(game, drop=drop), make_clock(game))
    dec = tmp_path / "dec.json"
    key = tmp_path / "key.json"
    dec.write_text(json.dumps(res))
    key.write_text(json.dumps({"turns": game}))
    sc = CT.compare_decoded(str(dec), str(key), verbose=False)
    assert sc["moves"]["right"] == 70
    assert sc["separate"]["tile_right"] == 70 and sc["separate"]["player_right"] == 71
    assert sc["sources"]["unknown"] == 1


def test_clock_beyond_the_box_is_a_conflict(game):
    clock = make_clock(game)
    end = clock["events"].pop()                         # the closing pause
    last = game[-1]
    # the clock goes on as if two more turns were played, with no tile anywhere
    clock["events"] += [{"t": last["t"] + 1.75, "from": SIDE[last["player"]], "to": "a" if SIDE[last["player"]] == "b" else "b", "flags": []},
                        {"t": last["t"] + 40, "from": None, "to": SIDE[last["player"]], "flags": []},
                        {"t": last["t"] + 80, "from": None, "to": "a" if SIDE[last["player"]] == "b" else "b", "flags": []},
                        dict(end, t=last["t"] + 120)]
    res = decode(make_run(game, at_end=last["t"] + 130), clock)
    assert len(res["turns"]) == 71                      # never more moves than tiles
    assert res["count"]["count_conflict"]


def test_two_late_tiles_with_interchangeable_turns_say_so(game):
    # two tiles read late together, both laid while their neighbours were down: either could
    # be the earlier one unless the board's growth says otherwise
    lost = game[37]["t"] + 1.0
    late = {35: lost + 13, 37: lost + 13.5}
    res = decode(make_run(game, late=late, outage=(lost, lost + 12)), make_clock(game))
    out = by_n(res)
    cells = {tuple(out[n]["cell"]) for n in (35, 37)}
    assert cells == {tuple(game[34]["cell"]), tuple(game[36]["cell"])}
    for n in (35, 37):
        assert out[n]["source"] == "read late"
    # both moves land in the two turns with no tile of their own; if both orders are possible
    # the decoder must list them instead of pretending
    if out[35]["cell"] != game[34]["cell"]:
        assert "candidates" in out[35] and 37 in out[35]["candidates"]["turns"]


def test_hidden_false_alarm_keeps_the_live_read(game):
    # a `hidden` event raised long before the tile is laid there (an edge flicker), the tile
    # then read live at its own turn: the turn is the live read, not the hidden date
    run = make_run(game)
    m = game[29]
    run["timeline"].append({"t": game[20]["t"] + 9, "ev": "hidden", "x": m["cell"][0], "y": m["cell"][1],
                            "t0": game[20]["t"] + 1.0})
    run["timeline"].sort(key=lambda e: e["t"])
    res = decode(run, make_clock(game))
    t = by_n(res)[30]
    assert t["cell"] == m["cell"] and t["source"] == "read" and t["player"] == m["player"]
    assert [x["cell"] for x in res["turns"]] == [x["cell"] for x in game]


def test_weak_read_late_flag_keeps_the_live_date(game):
    # the tracker flags a tile read 1 s after it was laid as "read late" (a blink of an outage)
    run = make_run(game)
    run["moves"] = [{"n": 33, "cell": game[32]["cell"], "flags": ["read_late"]}]
    res = decode(run, make_clock(game))
    assert by_n(res)[33]["cell"] == game[32]["cell"]
    assert [x["player"] for x in res["turns"]] == [x["player"] for x in game]


def test_tile_laid_during_a_pause_keeps_its_date(game):
    # players pause the clock and lay a tile meanwhile: a pause is no evidence of a late read
    m = game[39]
    clock = make_clock(game)
    clock["events"] += [{"t": m["t"] - 5, "from": SIDE[m["player"]], "to": None, "flags": ["pause"]},
                        {"t": m["t"] + 3, "from": None, "to": SIDE[m["player"]], "flags": ["resume"]}]
    clock["events"].sort(key=lambda e: e["t"])
    res = decode(make_run(game), clock)
    assert all(t["source"] == "read" for t in res["turns"])
    assert [x["cell"] for x in res["turns"]] == [x["cell"] for x in game]


def test_guard_prefers_direct_evidence_backed_by_the_tracker():
    from vision.decode_moves import P_NEW, direct_evidence_guard
    run = {"board": [{"x": 1, "y": 0, "player": "blue"}]}
    events = [{"cell": (1, 0), "ev": [("blue", P_NEW, "blue meeple seen placed")]}]
    turns = [{"act": ("E", 0), "seg": None, "player": "yellow"}]
    rows = direct_evidence_guard(run, {}, turns, events, [], [], {})
    assert turns[0]["player"] == "blue" and rows[0]["kept"] == "blue"


def _with_meeple(game, n, colour, feature, ftype, gone=None, claim=None, retro=False):
    run = make_run(game)
    m = game[n - 1]
    x, y = m["cell"]
    tl = run["timeline"]
    tl[:] = [e for e in tl if not (e["ev"] == "meeple" and (e["x"], e["y"]) == (x, y))]
    if claim:
        tl.append({"t": m["t"] + 3, "ev": "claim", "x": x, "y": y, "player": colour, "feature": claim[0],
                   "ftype": claim[1], "inferred": True})
    tl.append({"t": m["t"] + (60 if retro else 2), "ev": "meeple", "x": x, "y": y, "player": colour,
               "feature": feature, "ftype": ftype, "retro": retro, "u": 0.5, "v": 0.5})
    if gone:
        tl.append({"t": gone[0], "ev": "meeple_gone", "x": x, "y": y, "player": colour, "why": gone[1]})
    tl.sort(key=lambda e: e["t"])
    return run


def _field_turn(game):
    for m in game[5:40]:
        f = next((f for f in T.features(m["type"], m["rot"]) if f["type"] == "field"), None)
        r = next((f for f in T.features(m["type"], m["rot"]) if f["type"] == "road"), None)
        if f and r and not m["meeple"]:
            return m, f["id"], r["id"]
    pytest.skip("no tile with a field and a road")


def test_meeple_seen_leaving_unscored_was_never_placed(game):
    m, fid, rid = _field_turn(game)
    run = _with_meeple(game, m["n"], m["player"], fid, "field", gone=(m["t"] + 120, "absent"),
                       claim=(rid, "road"), retro=True)
    t = by_n(decode(run, make_clock(game)))[m["n"]]
    assert t["meeple"] and t["meeple"]["feature_type"] == "road" and t["meeple"].get("instant")
    assert "leave" in t["why"]


def test_tracker_bookkeeping_is_not_a_sighting(game):
    # "eighth": the tracker took a meeple off its books for having an eighth one out -
    # nobody saw it leave, so the reading stands
    m, fid, rid = _field_turn(game)
    run = _with_meeple(game, m["n"], m["player"], fid, "field", gone=(m["t"] + 120, "eighth"))
    t = by_n(decode(run, make_clock(game)))[m["n"]]
    assert t["meeple"]["feature_type"] == "field" and t.get("meeple_source") != "deduced"


def test_meeple_reading_stands_without_a_rule_against_it(game):
    m, fid, rid = _field_turn(game)
    run = _with_meeple(game, m["n"], m["player"], fid, "field")
    t = by_n(decode(run, make_clock(game)))[m["n"]]
    assert t["meeple"]["feature_type"] == "field" and t.get("meeple_source") != "deduced"


def test_tiles_first_seen_in_one_frame_do_not_break_the_search_for_unseen_turns():
    # a game the camera joins late shows several tiles at once: their first times tie
    from vision.decode_moves import orphan_asides
    events = [{"first": 42.5, "t": 42.5, "type": "L"}, {"first": 42.5, "t": 42.5, "type": "R"},
              {"first": None, "t": 60.0, "type": "V"}]
    assert orphan_asides({"asides": [(50.0, "V"), (41.0, "U")]}, events) == [(41.0, "U")]


def _withdrawn_hidden(run, cell, t0, t_raised, t_withdrawn):
    """The tracker raises a hidden move at `cell` and takes it back (bare table again)."""
    run["timeline"] += [{"t": t_raised, "ev": "hidden", "x": cell[0], "y": cell[1], "t0": t0},
                        {"t": t_withdrawn, "ev": "hidden_withdrawn", "x": cell[0], "y": cell[1]}]
    run["timeline"].sort(key=lambda e: e["t"])
    return run


def test_withdrawn_hidden_moves_are_no_moves(game):
    # J 1264-1297 s: drawn tiles parked on the cloth beside the board raised four hidden moves,
    # all withdrawn; every tile of the box was read.  No move may come from them.
    t = game[40]["t"]
    run = make_run(game)
    for k, cell in enumerate([(40, 40), (41, 40), (-40, -40), (-41, -40)]):
        _withdrawn_hidden(run, cell, t + 0.5 + k, t + 12 + k, t + 30 + k)
    res = decode(run)
    assert len(res["turns"]) == 71 and res["count"]["count_conflict"] is None
    assert [x["cell"] for x in res["turns"]] == [x["cell"] for x in game]
    assert all(x["source"] == "read" for x in res["turns"])
    assert any("withdrew" in n and "(40, 40)" in n for n in res["notes"])


def test_withdrawn_hidden_move_then_its_tile_read_live(game):
    # J (-4,4): a hidden move raised (1207 s), withdrawn (1223 s), the tile read there live at
    # its own turn (1230 s): a plain read, not a tile with two dates
    m = game[29]
    run = _withdrawn_hidden(make_run(game), m["cell"], m["t"] - 20, m["t"] - 10, m["t"] - 5)
    t = by_n(decode(run, make_clock(game)))[30]
    assert t["cell"] == m["cell"] and t["source"] == "read" and t["player"] == m["player"]


def test_hidden_move_raised_again_after_a_withdrawal_stands(game):
    m = _unique_fit_turn(game)
    run = make_run(game, hidden={m["n"]})
    c = m["cell"]
    run["timeline"] += [{"t": m["t"] - 30, "ev": "hidden", "x": c[0], "y": c[1], "t0": m["t"] - 40},
                        {"t": m["t"] - 20, "ev": "hidden_withdrawn", "x": c[0], "y": c[1]}]
    run["timeline"].sort(key=lambda e: e["t"])
    res = decode(run, make_clock(game))
    t = by_n(res)[m["n"]]
    assert t["cell"] == m["cell"] and t["source"] == "deduced" and len(res["turns"]) == 71
    assert not any("withdrew" in n for n in res["notes"])
