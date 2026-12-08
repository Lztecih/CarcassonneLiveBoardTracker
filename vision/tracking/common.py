"""Constants shared by the tracker's parts."""
from ..classify import CAND_INDEX

NEIGH = ((0, -1), (1, 0), (0, 1), (-1, 0))
SEAT_DIR = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}
D_CANDS = [CAND_INDEX[("D", r)] for r in range(4)]
CLOCK_SIDE = {"north": "a", "west": "a", "south": "b", "east": "b"}   # display a = top / left (vision.clock)
