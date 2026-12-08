"""The hazards' inputs hold what their descriptions say, on Lost World (lava: 124 of 424 sampled standing spots read one): 'lava or
slime at <a> deg, <r> units' is 1 when the floor under the point r units out at bearing a (left +) from his facing, traced down up to
1,200 units from his height, is lava or slime. Checked with the engine's box trace down and its contents at the floor. Feeds:
whether the hazard inputs can be trusted by their names (CARRY_PLAN stage 7)."""
import math

import numpy as np
import pytest

from tests.names import game as T

MAP = "lostworld"
HAZ = [(nm, float(nm.split(" at ")[1].split(" deg")[0]), float(nm.split(", ")[1].split(" units")[0])) for nm in T.names("hazards")]


def hazard_at(env, pos, yaw, a, r):
    y = math.radians(yaw + a)
    p = np.asarray(pos, np.float64) + [r * math.cos(y), r * math.sin(y), 0.0]
    f = env.w.trace(p.astype(np.float32), (p - [0, 0, 1200]).astype(np.float32), mins=np.full(3, -1.0), maxs=np.full(3, 1.0))
    if f["fraction"] >= 0.999:
        return 0.0
    floor = p[2] - f["fraction"] * 1200
    c = int(env.w.contents_n(np.array([[p[0], p[1], floor + 4.0]], np.float32))[0])
    return float((c & (8 | 16)) != 0)


@pytest.mark.parametrize("nm,a,r", HAZ)
def test_hazard(env, nm, a, r):
    """each bearing and distance, over 60 standing spots and two facings: the input equals lava or slime at that floor point (one
    disagreement in a hundred allowed for a point on a liquid's edge); at least one spot reads 1"""
    N = T.standing_spots(env)[::7][:60]
    bad, ones = 0, 0
    for p in N:
        for yaw in (0.0, 130.0):
            T.place(env, 0, p, yaw=yaw)
            got = T.v(env.observe(), "hazards", nm)
            want = hazard_at(env, env.state[0, :3], float(env.yaw[0]), a, r)
            bad += got != want
            ones += got == 1.0
    assert bad <= 2, bad
    assert ones > 0
