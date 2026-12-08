import json
from collections import Counter

import pytest

from carcassonne import tiles as T
from carcassonne.engine import Game, IllegalMove
from carcassonne.simulate import play

CONTRACT_KEYS = {"meta", "turn", "players", "board", "aside", "bag", "features", "events", "insights", "final"}


# ------------------------------------------------------------------ tiles.json
def test_tile_counts():
    assert len(T.TYPES) == 24
    assert T.TOTAL == 72
    assert T.START == "D"


@pytest.mark.parametrize("t", T.TYPES)
def test_feature_edges_match_edge_string(t):
    d = T.TILES[t]
    covered = {}
    for f in d["features"]:
        if f["type"] in ("city", "road"):
            want = "C" if f["type"] == "city" else "R"
            for s in f["edges"]:
                assert d["edges"][T.SIDE_INDEX[s]] == want, (t, f["id"], s)
                assert s not in covered, f"{t}: side {s} in two features"
                covered[s] = f["id"]
    # every C/R side belongs to exactly one city/road feature
    for i, c in enumerate(d["edges"]):
        if c in "CR":
            assert T.SIDES[i] in covered, (t, T.SIDES[i])


@pytest.mark.parametrize("t", T.TYPES)
def test_field_halves_partition(t):
    d = T.TILES[t]
    expected = {h for h in range(8) if d["edges"][h // 2] in "FR"}
    seen = []
    for f in d["features"]:
        if f["type"] == "field":
            seen += f["halves"]
            ids = {g["id"] for g in d["features"] if g["type"] == "city"}
            assert set(f["cities"]) <= ids
    assert len(seen) == len(set(seen)), f"{t}: a half-edge is in two fields"
    assert set(seen) == expected


def test_unique_rotations():
    want = dict.fromkeys(T.TYPES, 4)
    want.update({"B": 1, "C": 1, "X": 1, "F": 2, "G": 2, "H": 2, "U": 2})
    assert {t: len(T.unique_rotations(t)) for t in T.TYPES} == want


def test_rotation_conventions():
    assert T.rot_edges("E", 1) == "FCFF"         # city N turns to E
    assert T.rot_feature_edges(["N", "W"], 1) == ["N", "E"]
    assert T.half_partner(0) == 5 and T.half_partner(1) == 4
    assert T.half_partner(2) == 7 and T.half_partner(3) == 6


@pytest.mark.parametrize("t", T.TYPES)
def test_anchors_resolve_to_own_feature(t):
    for r in range(4):
        for fid, pts in T.anchors(t, r).items():
            assert pts
            for (u, v) in pts:
                assert 0 <= u <= 1 and 0 <= v <= 1
                assert T.feature_at(t, r, u, v) == fid


def test_anchor_geometry():
    a = T.anchors("D", 0)
    assert a["c1"] == [(0.5, 0.15)]
    assert (0.5, 0.5) in a["r1"]
    a = T.anchors("B", 0)
    assert a["m1"] == [(0.5, 0.5)]
    assert T.feature_at("E", 1, 0.9, 0.5) == "c1"      # city now on the east side
    assert T.feature_at("A", 0, 0.5, 0.8) == "r1"


# ------------------------------------------------------------------- helpers
def new():
    return Game(["red", "blue"])


def score_events(g):
    return [(e["player"], e["points"]) for e in g.events if e["kind"] == "score"]


def assert_meeple_invariant(g):
    s = g.to_state()
    for p in s["players"]:
        assert p["meeples_left"] + p["meeples_on_board"] == 7


# ----------------------------------------------------------------- scenarios
def test_start_state():
    g = new()
    s = g.to_state()
    assert set(s) == CONTRACT_KEYS
    assert s["bag"]["remaining"] == 71
    assert s["bag"]["by_type"]["D"] == {"left": 3, "total": 4}
    assert s["turn"] == {"number": 1, "player": "red", "phase": "draw", "activity": None}
    assert s["board"]["tiles"][0] == {"x": 0, "y": 0, "type": "D", "rot": 0, "conf": 1.0, "turn": 0,
                                      "player": None, "last": False}
    assert {(f["x"], f["y"]) for f in s["board"]["frontier"]} == {(0, -1), (1, 0), (0, 1), (-1, 0)}


def test_two_tile_city_scores_4_and_returns_meeple():
    g = new()
    g.place_tile(0, -1, "E", 2)
    g.place_meeple(0, -1, "red", feature="c1")
    assert g.to_state()["players"][0]["meeples_left"] == 6
    assert g.to_state()["players"][0]["projected"] == 4
    g.end_turn()
    assert g.scores == {"red": 4, "blue": 0}
    s = g.to_state()
    assert s["players"][0]["meeples_left"] == 7 and s["players"][0]["meeples_on_board"] == 0
    assert s["board"]["meeples"] == []
    assert any(e["kind"] == "return" and e["player"] == "red" for e in g.events)
    city = [f for f in s["features"] if f["type"] == "city"][0]
    assert city["complete"] and city["tiles"] == 2 and city["points_if_completed"] == 4
    assert s["turn"]["player"] == "blue" and s["turn"]["number"] == 2


def test_city_with_shield_scored_for_meeple_owner_not_completer():
    g = new()
    g.place_tile(0, -1, "M", 2)          # city S,E with shield
    g.place_meeple(0, -1, "red", feature="c1")
    g.end_turn()
    g.place_tile(1, -1, "E", 3)          # blue closes it
    g.end_turn()
    assert g.scores == {"red": 8, "blue": 0}  # 3 tiles * 2 + shield 2
    assert g.meeples_left("red") == 7


def test_closed_road():
    g = new()
    g.place_tile(1, 0, "W", 0)
    g.place_meeple(1, 0, "red", feature="r3")
    g.end_turn()
    assert g.scores["red"] == 0
    g.place_tile(-1, 0, "W", 0)
    g.end_turn()
    assert g.scores == {"red": 3, "blue": 0}
    road = g.groups[g.group_of(0, 0, "r1")]
    assert road["complete"] and len(road["cells"]) == 3


def test_monastery_reaches_9():
    g = new()
    g.place_tile(0, 1, "B", 0)
    g.place_meeple(0, 1, "red", feature="m1")
    g.end_turn()
    seq = [(1, 0, "U", 1), (-1, 0, "U", 1), (-1, 1, "B", 0), (1, 1, "B", 0),
           (0, 2, "E", 2), (-1, 2, "E", 2)]
    for x, y, t, r in seq:
        g.place_tile(x, y, t, r)
        g.end_turn()
    assert g.scores["red"] == 0
    assert g.to_state()["players"][0]["projected"] == 8   # 1 + 7 neighbours
    g.place_tile(1, 2, "E", 2)
    g.end_turn()
    assert g.scores == {"red": 9, "blue": 0}
    assert g.meeples_left("red") == 7


def test_tie_shares_full_points():
    g = new()
    g.place_tile(1, 0, "U", 1); g.place_meeple(1, 0, "red", feature="r1"); g.end_turn()
    g.place_tile(1, -1, "V", 2); g.place_meeple(1, -1, "blue", feature="r1"); g.end_turn()
    g.place_tile(2, -1, "V", 0); g.end_turn()
    g.place_tile(2, 0, "V", 1); g.end_turn()           # joins the two roads
    root = g.group_of(0, 0, "r1")
    assert g.group_meeples(root) == Counter({"red": 1, "blue": 1})
    assert g.scores == {"red": 0, "blue": 0}
    g.place_tile(-1, 0, "W", 0); g.end_turn()
    g.place_tile(1, -2, "W", 0); g.end_turn()          # closes it: 7 tiles
    assert g.scores == {"red": 7, "blue": 7}
    assert sorted(score_events(g)) == [("blue", 7), ("red", 7)]
    assert g.meeples_left("red") == 7 and g.meeples_left("blue") == 7


def test_majority_beats_minority():
    g = new()
    g.place_tile(0, -1, "N", 2); g.place_meeple(0, -1, "red", feature="c1"); g.end_turn()
    g.place_tile(1, 0, "K", 0); g.place_meeple(1, 0, "blue", feature="c1"); g.end_turn()
    g.place_tile(2, 0, "B", 0); g.end_turn()
    g.place_tile(0, 1, "B", 0); g.end_turn()
    g.place_tile(2, -1, "E", 3); g.place_meeple(2, -1, "red", feature="c1"); g.end_turn()
    s = g.to_state()
    assert s["players"][0]["meeples_on_board"] == 2
    g.place_tile(1, -1, "R", 2); g.end_turn()          # blue merges all three cities
    assert g.scores == {"red": 10, "blue": 0}            # 5 tiles, no shield
    assert g.meeples_left("red") == 7 and g.meeples_left("blue") == 7
    assert_meeple_invariant(g)


def test_farmer_scores_completed_cities_only():
    g = new()
    g.place_tile(1, 0, "U", 1)
    g.place_meeple(1, 0, "red", feature="f1")            # north field, borders D's city
    g.end_turn()
    g.place_tile(0, -1, "E", 2); g.end_turn()           # completes D's city (no owner)
    g.place_tile(1, -1, "E", 0); g.end_turn()           # incomplete city also bordering the field
    root = g.group_of(1, 0, "f1")
    assert len(g.field_cities(root, completed_only=False)) == 2
    assert len(g.field_cities(root)) == 1
    assert g.projected()["red"] == 3
    g.final_scoring()
    assert g.scores == {"red": 3, "blue": 0}
    assert g.final["breakdown"]["red"]["field"] == 3
    assert g.final["winner"] == ["red"]
    assert g.to_state()["turn"]["phase"] == "over"


def test_farmer_without_completed_city_scores_nothing():
    g = new()
    g.place_tile(1, 0, "U", 1); g.place_meeple(1, 0, "red", feature="f1"); g.end_turn()
    g.final_scoring()
    assert g.scores["red"] == 0


def test_incomplete_features_end_game_values():
    g = new()
    g.place_tile(0, -1, "M", 2); g.place_meeple(0, -1, "red", feature="c1"); g.end_turn()   # city 2 tiles + shield
    g.place_tile(1, 0, "U", 1); g.place_meeple(1, 0, "blue", feature="r1"); g.end_turn()    # road 2 tiles
    g.place_tile(0, 1, "B", 0); g.place_meeple(0, 1, "red", feature="m1"); g.end_turn()     # monastery + 2 nbrs
    proj = g.projected()
    assert proj == {"red": 6, "blue": 2}
    feats = {f["type"]: f for f in g.to_state()["features"] if f["meeples"]}
    assert feats["city"]["points_now"] == 3 and feats["city"]["points_if_completed"] == 6
    assert feats["road"]["points_now"] == 2
    assert feats["monastery"]["points_now"] == 3
    g.final_scoring()
    assert g.scores == {"red": 6, "blue": 2}
    assert g.final["scores"] == {"red": 6, "blue": 2}


def test_feature_counts_tile_once_and_smaller_id_survives():
    g = new()
    g.place_tile(1, 0, "U", 1)
    r = g.group_of(1, 0, "r1")
    assert r == g.group_of(0, 0, "r1") == min(g.node_of[(0, 0, "r1")], g.node_of[(1, 0, "r1")])


# --------------------------------------------------------------- illegal moves
@pytest.mark.parametrize("x,y,t,r", [
    (0, 0, "E", 0),        # occupied
    (5, 5, "E", 0),        # no neighbour
    (1, 0, "E", 0),        # W edge F against D's road
])
def test_illegal_tile_strict_raises_nonstrict_info(x, y, t, r):
    g = new()
    with pytest.raises(IllegalMove):
        g.place_tile(x, y, t, r)
    evs = g.place_tile(x, y, t, r, strict=False)
    assert any(e["kind"] == "info" for e in evs)
    json.dumps(g.to_state())


def test_type_exhausted():
    g = new()
    g.place_tile(0, -1, "C", 0); g.end_turn()
    with pytest.raises(IllegalMove):
        g.place_tile(1, -1, "C", 0)
    g.place_tile(-1, -1, "C", 0, strict=False)
    assert g.to_state()["bag"]["by_type"]["C"]["left"] == 0


def test_illegal_meeples():
    g = new()
    g.place_tile(0, -1, "N", 2)
    g.place_meeple(0, -1, "red", feature="c1")
    g.end_turn()
    g.place_tile(1, 0, "U", 1)
    with pytest.raises(IllegalMove):             # tile from an earlier turn
        g.place_meeple(0, -1, "blue", feature="c1")
    with pytest.raises(IllegalMove):             # wrong player
        g.place_meeple(1, 0, "red", feature="r1")
    g2 = new()
    g2.place_tile(0, -1, "N", 2); g2.place_meeple(0, -1, "red", feature="c1"); g2.end_turn()
    g2.place_tile(1, -1, "E", 3)          # blue extends red's city
    with pytest.raises(IllegalMove):
        g2.place_meeple(1, -1, "blue", feature="c1")
    evs = g2.place_meeple(1, -1, "blue", feature="c1", strict=False)
    assert any(e["kind"] == "info" for e in evs)
    assert_meeple_invariant(g2)


def test_meeple_by_uv():
    g = new()
    g.place_tile(0, -1, "E", 2)
    g.place_meeple(0, -1, "red", uv=(0.5, 0.8))   # city is at the south after rot 2
    s = g.to_state()
    assert s["board"]["meeples"][0]["feature_type"] == "city"
    assert s["board"]["meeples"][0]["u"] == 0.5


def test_place_tile_ends_previous_turn_implicitly():
    g = new()
    g.place_tile(0, -1, "E", 2)
    g.place_meeple(0, -1, "red", feature="c1")
    evs = g.place_tile(1, 0, "U", 1)
    assert g.scores["red"] == 4
    assert any(e["kind"] == "score" for e in evs)
    assert g.board[(1, 0)]["player"] == "blue"


def test_aside_and_discard_bag_accounting():
    g = new()
    g.set_aside("V")
    s = g.to_state()
    assert s["turn"]["phase"] == "place"
    assert s["bag"]["remaining"] == 70 and s["bag"]["by_type"]["V"]["left"] == 8
    assert s["aside"][0]["status"] == "drawn" and s["aside"][0]["placements"]
    assert len(s["aside"][0]["placements"]) == len(g.legal_placements("V"))
    g.clear_aside()
    assert g.to_state()["bag"]["remaining"] == 71
    g.set_aside("X")
    g.discard("X")
    s = g.to_state()
    assert s["bag"]["remaining"] == 70 and s["bag"]["by_type"]["X"]["left"] == 0
    assert s["aside"][0]["status"] == "discarded"
    assert s["turn"]["player"] == "red"
    g.set_aside("U")
    g.place_tile(1, 0, "U", 1)
    s = g.to_state()
    assert s["bag"]["remaining"] == 69
    assert s["turn"]["phase"] == "meeple"


def test_frontier_dead_cell():
    g = new()
    # surround (1,-1) so it needs C on S? build a cell needing city on two opposite sides + road
    g.place_tile(0, -1, "G", 0); g.end_turn()   # city band N-S above D: W/E fields
    s = g.to_state()
    fr = {(f["x"], f["y"]): f for f in s["board"]["frontier"]}
    assert fr[(0, -2)]["fit_count"] > 0
    assert all(f["fit_count"] == sum(s["bag"]["by_type"][t]["left"] for t in f["fits"]) for f in fr.values())
    assert all(f["dead"] == (f["fit_count"] == 0) for f in fr.values())


# ---------------------------------------------------------------- replay
def _strip(s):
    s = dict(s)
    s.pop("meta")
    return s


def test_from_log_replay_identical():
    g = new()
    g.set_aside("E"); g.place_tile(0, -1, "E", 2); g.place_meeple(0, -1, "red", uv=(0.5, 0.85))
    g.set_aside("U"); g.place_tile(1, 0, "U", 1); g.place_meeple(1, 0, "blue", feature="f1")
    g.end_turn(); g.set_aside("A"); g.discard("A"); g.set_aside("V"); g.place_tile(-1, 0, "V", 3)
    g.place_tile(5, 5, "B", 0, strict=False)
    g.place_meeple(5, 5, "blue", feature="m1", strict=False)
    g.final_scoring()
    r = Game.from_log(["red", "blue"], g.log)
    assert _strip(r.to_state()) == _strip(g.to_state())
    assert r.log == g.log


def test_from_log_replay_of_simulated_game():
    import carcassonne.simulate as sim
    captured = {}
    orig = sim.Game

    class Spy(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            captured["g"] = self
    sim.Game = Spy
    try:
        last = list(sim.play(seed=3))[-1]
    finally:
        sim.Game = orig
    g = captured["g"]
    r = Game.from_log(["red", "blue"], g.log)
    assert _strip(r.to_state()) == _strip(g.to_state())
    assert r.final == last["final"]


def test_replace_tile_changes_outcome():
    g = new()
    g.place_tile(0, -1, "E", 2)
    g.place_meeple(0, -1, "red", uv=(0.5, 0.85))
    g.end_turn()
    g.place_tile(1, 0, "U", 1)
    g.end_turn()
    assert g.scores["red"] == 4
    evs = g.replace_tile(0, -1, "N", 2)     # actually a corner: city not closed
    assert evs and evs[0]["kind"] == "info"
    assert g.scores["red"] == 0
    assert g.meeples_left("red") == 6
    s = g.to_state()
    assert s["board"]["meeples"][0]["feature_type"] == "city"
    assert s["turn"]["player"] == "red" and s["turn"]["number"] == 3
    # replaying the corrected log gives the same thing
    r = Game.from_log(["red", "blue"], g.log)
    assert _strip(r.to_state()) == _strip(s)
    # and correcting back restores the score
    g.replace_tile(0, -1, "E", 2)
    assert g.scores["red"] == 4


# ---------------------------------------------------------- simulated games
def _check_edges(state):
    board = {(t["x"], t["y"]): t for t in state["board"]["tiles"]}
    for (x, y), t in board.items():
        e = T.rot_edges(t["type"], t["rot"])
        for s in range(4):
            dx, dy = T.DELTA[s]
            n = board.get((x + dx, y + dy))
            if n:
                assert e[s] == T.rot_edges(n["type"], n["rot"])[T.opposite(s)]


@pytest.mark.parametrize("seed", range(30))
def test_simulated_game(seed):
    players = ("red", "blue") if seed % 3 else ("red", "blue", "yellow", "green")
    prev = None
    last = None
    n = 0
    for s in play(seed=seed, players=players):
        n += 1
        assert set(s) == CONTRACT_KEYS
        json.dumps(s)
        for p in s["players"]:
            assert p["meeples_left"] + p["meeples_on_board"] == 7
            assert p["meeples_left"] >= 0
            assert p["projected"] >= p["score"]
        if prev:
            for a, b in zip(prev["players"], s["players"]):
                assert b["score"] >= a["score"]
        assert s["bag"]["remaining"] == sum(v["left"] for v in s["bag"]["by_type"].values())
        assert set(s["bag"]["by_type"]) == set(T.TYPES)
        on_board = len(s["board"]["tiles"])
        aside_drawn = sum(1 for a in s["aside"] if a["status"] == "drawn")
        assert s["bag"]["remaining"] + on_board + aside_drawn <= 72
        assert len(s["insights"]) <= 8
        prev = last = s
    assert n > 100
    _check_edges(last)
    assert last["bag"]["remaining"] == 0
    discards = sum(1 for e in last["events"] if e["kind"] == "discard")
    assert len(last["board"]["tiles"]) + discards == 72
    assert last["final"] is not None
    assert last["final"]["scores"] == {p["id"]: p["score"] for p in last["players"]}
    assert last["turn"]["phase"] == "over"
    ids = [e["id"] for e in last["events"]]
    assert ids == list(range(1, len(ids) + 1))
    assert all(e["text"] for e in last["events"])


def test_carry_scores_survive_replay():
    g = Game(["red", "blue"])
    g.carry_scores({"red": 12, "blue": 7})
    g.place_tile(1, 0, "V", 0, strict=False)
    g.end_turn()
    assert g.scores["red"] >= 12 and g.scores["blue"] >= 7
    g2 = Game.from_log(g.players, g.log)
    assert g2.scores == g.scores
    assert any(e["op"] == "carry" for e in g2.log)
