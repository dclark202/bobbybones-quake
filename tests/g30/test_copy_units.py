"""(3.0g G1b; CLAUDE.md rule 8) The copy's names each do what they say, on the bare game (no network). Feeds the decision: is the copy
call sound before the trainer's proof (tests/g30/copy_proof.py) plays it?

    python -m tests.g30.test_copy_units [--frames 400]

  rowdot          fastnp.rowdot: x times w as numpy's @ (within float rounding), and a row's numbers the same to the bit whatever the batch's
                  size and the row's place in it
  walk, layout    match_walk.walk / get_all: every path of a played game has a kind (match_copy.check_layout: none left over); get_all
                  finds a list's elements and a tuple's members
  copy slots      set_copy_slots marks matches; copy_into refuses a real match as the copy, a copy slot as the source, slots of other
                  networks or blocks (the league's seats); copy_match refuses a copy into itself
  copy_match      a 3-match game played 300 frames, match 0 copied into copy slot 1: at once every piece of match 1's own state (match_view)
                  and the engine's two players equal match 0's, seat numbers made match 1's (shot_src); then both matches given the same
                  actions for --frames frames: every frame match 1's state, pay and inputs equal match 0's to the bit; match 2's state
                  untouched by the copy
  seat_phase      a copy keeps its source's phase in the cycles read a seat at a time (the left hand's reading)"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402


def test_rowdot():
    from fastnp import rowdot
    rng = np.random.default_rng(3)
    for dt in (np.float32, np.float64):
        W = rng.standard_normal((66, 256)).astype(dt)
        X = rng.standard_normal((120, 66)).astype(dt)
        ok = np.allclose(rowdot(X, W), X @ W, rtol=1e-4 if dt == np.float32 else 1e-10, atol=1e-4 if dt == np.float32 else 1e-10)
        alone = rowdot(X[7:8], W)[0].tobytes()
        same = all(rowdot(np.concatenate([X[:m], X[7:8], X[:k]]), W)[m].tobytes() == alone for m in (0, 1, 5, 31) for k in (0, 3, 64))
        v = rng.standard_normal(66).astype(dt)
        C.check(ok and same and np.allclose(rowdot(X, v), X @ v, rtol=1e-4, atol=1e-4),
                "rowdot ({}): x @ w within rounding; a row's numbers to the bit whatever the batch around it".format(dt.__name__))


def _play(env, F, acts, after=None):
    import game30 as E
    D = np.array(E.ACTION_DIMS)
    rows = []
    for f in range(F):
        a = acts(env, f)
        out = env.step(a)
        if after is not None:
            rows.append(after(env, out))
    return rows


def test_copy(frames):
    import game30 as E
    import match_copy as MC
    import match_walk as MW
    from tests.replay import common as Dg
    D = np.array(E.ACTION_DIMS)

    def acts(env, f):                                        # (the same actions for every match: keyed by the seat's side and the frame)
        a = np.zeros((env.n, len(D)), np.int64)
        for s in range(env.n):
            a[s] = np.random.default_rng([s % 2, f]).integers(0, D)
        return a
    env = E.new_game("campgrounds", 4, 41)                   # (matches 0 and 1 his network on both seats; 2 and 3 the league's on the odd)
    _play(env, 300, acts)
    left = MC.check_layout(env)
    C.check(not left, "every path of the played game has a kind (the layout and HAND): {} left {}".format(len(MW.walk(env)), left[:5]))
    pl = MW.get_all(env, "opp_hist[][0]")
    C.check(len(pl) == len(env.opp_hist) and all(isinstance(c, tuple) and k == 0 for c, k in pl),
            "get_all: a list's every element, a tuple's member ({} places)".format(len(pl)))
    m = env.set_copy_slots([1])
    C.check(m.tolist() == [False, True, False, False] and env.copy_slot.tolist() == [False, True, False, False], "set_copy_slots marks match 1")
    for i, j, why in ((1, 0, "a copy slot as the source"), (0, 2, "a real match as the copy"), (0, 0, "into itself")):
        try:
            env.copy_into(i, j)
            C.check(False, "copy_into refuses {}".format(why))
        except ValueError:
            C.check(True, "copy_into refuses {}".format(why))
    try:
        MC.copy_match(env, 1, 1)
        C.check(False, "copy_match refuses a copy into itself")
    except ValueError:
        C.check(True, "copy_match refuses a copy into itself")
    env.set_copy_slots([1, 2])
    try:                                                     # (match 2's odd seat is the league's: another network)
        env.copy_into(0, 2)
        C.check(False, "copy_into refuses a slot whose seats another network plays")
    except ValueError:
        C.check(True, "copy_into refuses a slot whose seats another network plays")
    env.set_copy_slots([1])
    env.shot_src[0], env.shot_src[1] = 1, -1
    env.seat_phase[2:4] = (7, 8)
    view2 = MC.views_digest(env, [2])[2]
    env.copy_into(0, 1)
    a0, a1 = MC.match_view(env, 0), MC.match_view(env, 1)
    diff = sorted(k for k in set(a0) | set(a1) if Dg.digest(a0.get(k)) != Dg.digest(a1.get(k)))
    C.check(not diff and env.shot_src[2] == 3 and env.shot_src[3] == -1 and env.seat_phase[2:4].tolist() == [0, 1],
            "copy_match: match 1's own state ({} paths, the engine's players) equal match 0's at once; a seat number made match 1's "
            "(shot_src 1 -> 3); the phase its source's {}".format(len(a0), diff[:5]))
    C.check(MC.views_digest(env, [2])[2] == view2, "copy_match: match 2's state untouched")

    def after(env_, out):
        obs, rew, done, info = out
        v = MC.views_digest(env_, [0, 1])
        return (v[0] == v[1], rew[0:2].tobytes() == rew[2:4].tobytes(),
                all(np.asarray(g)[0:2].tobytes() == np.asarray(g)[2:4].tobytes() for g in obs.values()))
    res = _play(env, frames, lambda e, f: acts(e, 300 + f), after)
    bad = [f for f, r in enumerate(res) if not all(r)]
    C.check(not bad, "copy_match: {} frames of the same actions, match 1's state, pay and inputs equal match 0's every frame{}".format(
        frames, "" if not bad else "; first not at frame {}: {}".format(bad[0], res[bad[0]])))
    # (G4) a piece of state of no kind: copy_matches raises UnknownState before writing anything, and the worker's landing
    # (teacher/train/worker30.py _land) lands nothing that frame and reports the path
    v1 = MC.views_digest(env, [1])[1]
    env.g4_probe_state = np.zeros(env.M)                     # (a made-up piece of the game's state no layout names)
    try:
        MC.copy_matches(env, [(0, 1)])
        C.check(False, "copy_matches refuses a game holding state of no kind")
    except MC.UnknownState as e_:
        del env.g4_probe_state
        C.check(MC.views_digest(env, [1])[1] == v1 and any("g4_probe_state" in p for p in e_.paths),
                "copy_matches refuses a game holding state of no kind (UnknownState, paths {}) and writes nothing".format(e_.paths[:3]))
    env.g4_probe_state = np.zeros(env.M)
    from teacher.train import worker30 as W

    class _M30:                                              # (a moment the sampler would give: match 0 into slot 1)
        @staticmethod
        def sample(env_, aux, ix, msg, pad, rng):
            return [dict(m=0, slots=[1], gifts=[])], np.zeros(3, np.int64)
    import teacher.train.moments30g as M30
    s0 = M30.sample
    M30.sample = _M30.sample
    try:
        rec = type("R", (), {"info": {"aux": np.zeros((env.n, len(E.AUX_COLS)), np.float32)}})()
        out = W._land(env, rec, None, None, E)
    finally:
        M30.sample = s0
        del env.g4_probe_state
    C.check(out["moments"] == [] and out.get("refused_n") == 1 and any("g4_probe_state" in p for p in out.get("refused", []))
            and MC.views_digest(env, [1])[1] == v1,
            "the worker's landing with state of no kind: nothing landed, 1 moment reported refused with its path, the slot untouched")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=400)
    a = ap.parse_args()
    test_rowdot()
    test_copy(a.frames)
    C.finish()


if __name__ == "__main__":
    main()
