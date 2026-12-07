"""The names' suite's shared parts: one game a process, built as training builds it (game/duel_env_ffa.new_game), and the means to
put it in a state whose answer is known: a seat placed at a point facing a bearing, his hand still, frames stepped with no keys
pressed; the inputs read by their declared names (never by column number)."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p_ in (os.path.join(ROOT, "game"), ROOT):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import inputs_declared as D  # noqa: E402

COL = {(g.name, x.name): k for g in D.GROUPS for k, x in enumerate(g.inputs)}
DECL = {(g.name, x.name): x for g in D.GROUPS for x in g.inputs}
GROUP = {g.name: g for g in D.GROUPS}
_BUILT = []


def build(map_name="aerowalk", matches=1, seed=1):
    """the one game of this process: built as training builds it, then one frame with nothing pressed (the rounds begin)"""
    assert not _BUILT, "one game a process (the engine keeps state between worlds of one process)"
    import duel_env_ffa as E
    env = E.new_game(map_name, matches, seed)
    _BUILT.append(env)
    step(env)
    return env


def E():
    import duel_env_ffa
    return duel_env_ffa


def null(env):
    """the action of every seat that presses nothing: no movement key, no turn, no fire, no weapon key, no goal"""
    import duel_env_ffa as G
    a = np.zeros((env.n, len(G.ACTION_DIMS)), np.int64)
    a[:, 0] = 1                                            # forward / back: neither
    a[:, 1] = 1                                            # strafe: neither
    a[:, 3] = int(np.nonzero(G.TURN == 0)[0][0])           # turn: 0 degrees
    a[:, 4] = int(np.nonzero(G.PITCH == 0)[0][0])          # pitch: 0 degrees
    return a


def step(env, frames=1, act=None, hold_still=True):
    """frames with the given action (default: nothing pressed); his hand kept still first (no turn left over in it) when hold_still.
    -> the last frame's (inputs by group, pay, done, info)"""
    out = None
    for _ in range(frames):
        if hold_still:
            still(env)
        out = env.step(null(env) if act is None else act)
    return out


def alive(env, frames=200):
    """steps until every seat is alive and out of the respawn wait (a frag in an earlier test leaves a body waiting)"""
    for _ in range(frames):
        if (env.hp > 0).all() and (env.rsp_wait <= 0).all():
            return
        step(env)
    raise AssertionError("a seat stays dead")


def still(env, seats=None):
    """his hand at rest: no view movement carried into the next frame (the mouse's inertia, the hand's bandwidth stage, the pad)"""
    ii = np.arange(env.n) if seats is None else np.asarray(seats)
    for k in ("mv", "hb", "cmd"):
        a = getattr(env, k, None)
        if a is not None:
            a[ii] = 0.0
    env.pad[ii] = 0.0
    env.pad_lift[ii] = 0


def place(env, i, pos, yaw=0.0, pitch=0.0, vel=(0.0, 0.0, 0.0)):
    """seat i at pos (his origin), facing yaw (degrees; 0 = +x, 90 = +y), pitch (degrees, + = down), moving at vel"""
    env.w.reset(int(i), [float(x) for x in pos], [float(x) for x in vel], float(yaw))
    env.state = env.w.state()
    env.yaw[i] = env.state[i, 7]
    env.pitch[i] = pitch
    still(env, [i])


def look_at(env, i, p):
    """seat i's yaw and pitch to look from his eye straight at the point p"""
    eye = env._eye(env.state)[i]
    d = np.asarray(p, np.float64) - eye
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pit = -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    env.yaw[i], env.pitch[i] = yaw, pit
    env.w.reset(int(i), [float(x) for x in env.state[i, :3]], [float(x) for x in env.state[i, 3:6]], float(yaw))
    env.state = env.w.state()
    env.yaw[i] = env.state[i, 7]
    return yaw, pit


def v(obs, group, name, i=0):
    """the input named (group, name) of seat i, from observe()'s or step()'s {group: block}"""
    return float(obs[group][i, COL[(group, name)]])


def names(group):
    return [x.name for x in GROUP[group].inputs]


def rel(env, i, p):
    """the point p from seat i's origin, turned to his facing: (forward, left, up), units"""
    d = np.asarray(p, np.float64) - env.state[i, :3]
    y = math.radians(float(env.yaw[i]))
    return np.array([math.cos(y) * d[0] + math.sin(y) * d[1], -math.sin(y) * d[0] + math.cos(y) * d[1], d[2]])


def clear(env, a, b):
    """a clear line between two points (the game's own line test)"""
    return bool(env.w.lines(np.asarray([a], np.float32), np.asarray([b], np.float32))[0] >= 0.999)


def standing_spots(env):
    """the walking graph's nodes (where a player stands, his origin), as an array"""
    return np.asarray(env.route.nodes, np.float64)


def open_pair(env, lo=300.0, hi=700.0, away_from_items=120.0):
    """two standing spots lo to hi units apart with a clear line eye to eye, neither within away_from_items of an item"""
    N = standing_spots(env)
    ip = np.asarray(env.item_pos, np.float64)
    far = np.linalg.norm(N[:, None, :] - ip[None], axis=2).min(1) > away_from_items
    N = N[far]
    rng = np.random.default_rng(7)
    for _ in range(20000):
        a, b = N[rng.integers(len(N))], N[rng.integers(len(N))]
        d = np.linalg.norm(a - b)
        if lo <= d <= hi and abs(a[2] - b[2]) < 8 and clear(env, a + [0, 0, 26], b + [0, 0, 26]):
            return a, b
    raise AssertionError("no open pair of spots found")


def eye_h():
    import duel_env_ffa as G
    return float(G.VIEW_H)
