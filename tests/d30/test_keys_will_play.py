"""(3.0d, CARD B2) The keys that will play (game/keys_will_play.py) against the keys the game then plays, on every frame of recorded
games. Feeds the decision: may the aim's add read "the keys that will play" worked out before the game's step (are they the keys
the game plays)?

    python -m tests.d30.test_keys_will_play [<recording.npz> ...] [--jobs 4] [--frames N]

Default: four of the carry's reference recordings (data/carry/rec: two with the random player, two with 3.0c's start network), each
in a process of its own, every frame. Before each step: the answer from the game's state for the frame's actions; in it: the
keys the game played (what limit_keys hands on to the move: forward/back, strafe, jump/crouch, walk; read by wrapping the game's
limit_keys, which runs unchanged) on every seat his network plays. (Not key_last after the step: a respawn later in the same step
sets it back to "no keys".) Also: the game's
inputs equal the reference's on every frame (the answer changed nothing; 3.0g G2: the reference is this code's own run of the same
recording with no answer asked, made first in the same process: the recordings were made with the random streams stage G1a replaced,
so the game no longer plays their inputs), and how often the answer differs from the keys drawn
(a test that would pass with the drawn keys alone proves nothing); and that the answer needs only the keys and walk (fire, the
weapon key and zoom set to 0 give the same answer: in the frame's order they are drawn after the aim)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

DEFAULT = ("r_bloodrun", "n_bloodrun", "r_cure", "n_hektik")


def one(path, out, frames):
    C.setup()
    from tests.d30.replay_30c import use_30c                 # (the recording is 3.0c's game: every seat at 3.0c's values)
    use_30c(C.ROOT)
    import numpy as np
    from tests.d30.drive import drive
    import keys_will_play as K
    import game_base3 as B
    acc = dict(seat_frames=0, differ=[0, 0, 0, 0], drawn_differ=[0, 0, 0, 0], first=None, locked=0, no_rest_differ=0, ref_differ=[])
    pend = {}
    import hashlib
    from tests.replay import play as P_
    ref = []                                                 # (3.0g G2: the reference, this code's own run with no answer asked)
    drive(path, None, lambda t, env, act, obs: ref.append(hashlib.sha1(np.ascontiguousarray(P_._row(obs)).tobytes()).hexdigest()),
          frames=frames)

    def before(t, env, act):
        a = np.asarray(act)
        if a.ndim == 2 and a.shape[1] == len(B.ACTION_DIMS) + 1:
            a = a[:, :-1]
        who = np.asarray(env.script) == 0
        pend["who"] = who
        pend["ans"] = K.keys_will_play(env, a, who)
        a0 = a.copy()                                        # (the answer from the keys alone: fire, the weapon key and zoom not yet drawn)
        a0[:, [5, 6, 8]] = 0
        acc["no_rest_differ"] += int((K.keys_will_play(env, a0, who) != pend["ans"]).any(1).sum())
        pend["drawn"] = np.stack([a[:, 0], a[:, 1], a[:, 2], a[:, 7]], 1)
        pend["ready"] = (env.key_hold + 1 >= B.FINGER_HOLD[None, :]).all(1)
        if "wrapped" not in pend:                            # the keys the game plays: limit_keys' own result, as step() hands it on
            orig = env.limit_keys

            def limit_keys(a_, who=None):
                orig(a_, who)
                pend["played"] = np.stack([a_[:, 0], a_[:, 1], a_[:, 2], a_[:, 7]], 1).astype(np.int64).copy()
            env.limit_keys = limit_keys
            pend["wrapped"] = True

    def after(t, env, act, obs):
        if hashlib.sha1(np.ascontiguousarray(P_._row(obs)).tobytes()).hexdigest() != ref[t] and len(acc["ref_differ"]) < 20:
            acc["ref_differ"].append(t)
        who = pend["who"]
        played = pend.pop("played")
        d = (pend["ans"] != played) & who[:, None]
        acc["seat_frames"] += int(who.sum())
        acc["locked"] += int((who & ~pend["ready"]).sum())
        for j in range(4):
            acc["differ"][j] += int(d[:, j].sum())
            acc["drawn_differ"][j] += int(((pend["drawn"][:, j] != played[:, j]) & who).sum())
        if d.any() and acc["first"] is None:
            i = int(np.nonzero(d.any(1))[0][0])
            acc["first"] = dict(frame=t, seat=i, answer=pend["ans"][i].tolist(), played=played[i].tolist(), drawn=pend["drawn"][i].tolist())

    rep = drive(path, before, after, frames=frames)
    rep.update(acc)
    json.dump(rep, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--one", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        one(a.one[0], a.one[1], a.frames)
        return
    main_ = C.setup()
    recs = a.recordings or [os.path.join(main_, "data", "carry", "rec", r + ".npz") for r in DEFAULT]
    tmp = tempfile.mkdtemp(prefix="d30_keys_")
    todo, run, reps = list(recs), [], []
    while todo or run:
        while todo and len(run) < min(a.jobs, 6):
            p = todo.pop(0)
            out = os.path.join(tmp, os.path.basename(p) + ".json")
            cmd = [sys.executable, "-m", "tests.d30.test_keys_will_play", "--one", p, out] + (["--frames", str(a.frames)] if a.frames else [])
            run.append((p, out, subprocess.Popen(cmd, cwd=C.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=C.child_flags())))
        time.sleep(2)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                err = r[2].stderr.read().decode(errors="replace")
                if os.path.exists(r[1]):
                    reps.append(json.load(open(r[1])))
                else:
                    C.check(False, "{}: failed: {}".format(os.path.basename(r[0]), err[-1500:]))
    for r in reps:
        nm = os.path.basename(r["recording"])
        C.check(sum(r["differ"]) == 0, "{}: {} frames, {} seat-frames of his network: the answer equals the keys played on every one "
                "(differ: forward/back {}, strafe {}, jump/crouch {}, walk {}){}".format(
                    nm, r["frames"], r["seat_frames"], *r["differ"], "" if r["first"] is None else "; first " + json.dumps(r["first"])))
        C.check(sum(r["drawn_differ"]) > 0, "{}: the keys drawn differ from the keys played on {} seat-frames (forward/back {}, strafe {}, "
                "jump/crouch {}, walk {}): the answer is not the draw".format(nm, sum(r["drawn_differ"]), *r["drawn_differ"]))
        C.check(r["no_rest_differ"] == 0, "{}: the answer is the same with fire, the weapon key and zoom left out (they are drawn after the aim): "
                "{} seat-frames differ".format(nm, r["no_rest_differ"]))
        C.check(not r["ref_differ"], "{}: the game's inputs equal the reference's (this code's own run with no answer asked) on every "
                "frame (the answer changed nothing); against the recording's inputs (the old random streams) {} frames differ of the first "
                "20 listed".format(nm, len(r["inputs_differ"])))
    C.finish()


if __name__ == "__main__":
    main()
