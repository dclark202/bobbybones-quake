"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md sections 2 and 3) The rocket's own rules as functions over many rows at once: where it leaves,
how its first stretch runs, where it bursts, and what its splash deals. The game's rocket (game_weapons_proj.py: _shot_projectile,
_fly_point, _explode_ql) calls them with one row, the judged rocket (cf_rocket.py) and the rockets' inputs (rocket_row.py) with many: one
rule, and a row's numbers do not depend on the other rows (tests/ex303/test_rocket_flight.py: the same to the bit as one row at a time, and
the game's as before ex_3.0_3)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)

RL_SPEED = float(P_SPEED[RL])                                # units a second
RL_STRETCH = RL_AHEAD_PT + DT * P_SPEED[RL]                  # units: the first stretch's trace (it meets a thing within RL_AHEAD_PT of it)
RL_BACK = RL_AHEAD_PT - DT * P_SPEED[RL]                     # units beyond the muzzle where the first frame's flight starts
SIDES = ((15.0, 15.0), (15.0, -15.0), (-15.0, 15.0), (-15.0, -15.0))


def row_norm(x):
    """[k] each row's length, float32: the numbers of fastnp.norm of one vector of three (numpy's dot: the products in float32, summed in
    float64)"""
    x = np.asarray(x, np.float32)
    return np.sqrt(np.einsum("...i->...", (x * x).astype(np.float64)).astype(np.float32))


def muzzle_of(before, after, duck, aim_dir):
    """[k, 3] float32: a rocket's muzzle, cut to whole units: the shooter's place at the first of the frame's three moves (before, after
    [k, 3] his origin at the frame's start and after its moves), the muzzle's height (lower crouched), 14 units along the view"""
    k = len(aim_dir)
    up = np.zeros((k, 3), np.float32)
    up[:, 2] = RL_EYE_PT - (VIEW_H - VIEW_H_DUCK) * np.asarray(duck, np.float64)
    before, after = np.asarray(before, np.float32), np.asarray(after, np.float32)
    return np.trunc(before + (after - before) / 3.0 + up + np.asarray(aim_dir, np.float32) * 14.0).astype(np.float32)


def velocity_of(aim_dir):
    """[k, 3] float32: a rocket's velocity, cut to whole units a second (SnapVector on trDelta)"""
    return np.trunc(np.asarray(aim_dir, np.float32) * P_SPEED[RL])


def box_entry(p0, p1, c, top):
    """[k, 3] float32: where each segment p0 -> p1 enters the player box at c (its top `top` above the origin), backed off by
    SURFACE_CLIP_EPSILON (0.125) as the game's trace ends; p0 itself when it starts inside"""
    p0, p1, c = (np.asarray(x, np.float32) for x in (p0, p1, c))
    top = np.asarray(top, np.float32)
    lo = c + MINS - 0.125
    hi = (c + MAXS + 0.125).copy()
    hi[:, 2] = c[:, 2] + top + 0.125
    d = p1 - p0
    still = np.abs(d) < 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        near = np.minimum((lo - p0) / d, (hi - p0) / d)
    tn = np.maximum(np.where(still, np.float32(0.0), near).max(1), np.float32(0.0))
    return (p0 + d * np.minimum(tn, np.float32(1.0))[:, None]).astype(np.float32)


def snap_towards(v, to):
    """Quake 3's SnapVectorTowards: each axis cut to a whole unit ((int), toward zero), plus one where `to` lies above"""
    t_ = np.trunc(np.asarray(v, np.float64))
    return np.where(np.asarray(to, np.float64) <= np.asarray(v, np.float64), t_, t_ + 1.0).astype(np.float32)


def snap_back(ep, way):
    """a rocket that bursts in its first stretch: its point cut to whole units toward where it came from ((int), plus one on an axis it
    flew down); way [k, 3] the way it flew"""
    whole = np.trunc(np.asarray(ep, np.float64))
    return np.where(np.asarray(way) >= 0, whole, whole + 1.0).astype(np.float32)


def splash_dist(ep, body, duck):
    """[k] float32: the distance a rocket's splash is measured by: from the burst ep [k, 3] to the player's box at body [k, 3] (his origin),
    crouched `duck`, the box RL_BOX_PT (1.5) units wider on every side"""
    ep, body = np.asarray(ep, np.float32), np.asarray(body, np.float32)
    hi = body + MAXS + RL_BOX_PT
    hi[:, 2] = np.where(np.asarray(duck, bool), body[:, 2] + TOP_DUCK + RL_BOX_PT, hi[:, 2])
    return row_norm(ep - _clip(ep, body + MINS - RL_BOX_PT, hi))


def splash_points(dist):
    """[k] float64: the whole points of a rocket's splash at that distance: 84 at 0, falling straight to 0 at 120"""
    off = 1.0 - np.asarray(dist, np.float64) / P_RADIUS[RL]
    return np.where(off > 0, np.trunc(P_SPLASH[RL] * off), 0.0)


def taken_points(points, own):
    """[k] float64: the points a body reached by the blast is dealt (G_Damage: at least 1); own [k] or a bool: his own blast, halved"""
    points = np.asarray(points, np.float64)
    return np.maximum(1.0, np.where(own, np.trunc(points * SELF_FACTOR), np.trunc(points)))


def splash_open(w, mask, ep, body):
    """[k] bool: the blast at ep reaches the player at body: a clear line to his origin or to one of four points 15 units beside it"""
    ep, body = np.asarray(ep, np.float32), np.asarray(body, np.float32)
    ok = w.lines(ep, body, mask=mask) >= 0.999
    left = np.nonzero(~ok)[0]
    if len(left):
        ends = (body[left][:, None, :] + np.array([[a, b, 0.0] for a, b in SIDES], np.float32)[None]).reshape(-1, 3)
        ok[left] = (w.lines(np.repeat(ep[left], len(SIDES), 0), ends, mask=mask) >= 0.999).reshape(-1, len(SIDES)).any(1)
    return ok


def splash_on(w, mask, ep, body, duck):
    """a rocket's burst at ep [k, 3] against the player at body [k, 3], crouched `duck` [k] -> (dist [k] float32, points [k] float64: whole
    points at that distance, reached [k] bool: within the radius and not shielded by a wall)"""
    dist = splash_dist(ep, body, duck)
    reached = dist < P_RADIUS[RL]
    near = np.nonzero(reached)[0]
    if len(near):
        reached[near] = splash_open(w, mask, np.asarray(ep)[near], np.asarray(body)[near])
    return dist, splash_points(dist), reached
