"""3.0c's play-test server (WORKLOG W-053): the simulator's new `fresh_hands` (the hands of a new life, now one method that _fresh and the
server plugin both call) plays exactly as the code 3.0c trained with. Decision it feeds: whether the refactor may go into the image that
serves 3.0c (and stay in the first repository's simulator).

The 3.0c tree (`git archive 47f2017`, with the built qsim.dll) against the working tree, both under 3.0c's whole command at its ramp's held
values (every 3.0c switch on: FINGER_IN, KEY_SETS, OWN_PROJ_VIEW, DODGE_SEEN, MIX_FIRST, FIRE_HOLD 4, WKEY_FREE ...), the play loop of
3.0c's own identity test (first repository data/sim_runs/scratch_30c_ident/ident_30c.py: 16 seats, random actions turned toward the enemy
70% of the time, a hash per frame of every input of the full list, the pay, round ends, health, armor, place, velocity, view, frags,
weapon), two maps, each replay its own hidden process. Deaths and respawns happen in it (frags counted), so _fresh runs.

The replays rarely kill (no frag in 2,000 frames on either map), so a second part calls _fresh directly: in each tree the simulator plays
100 frames, then every seat's hand is set to random values (inertia, stages, turn direction, keys, holds, stamina, fire, zoom, pad, walk,
jump, the weapon keys' hold) and _fresh(i) is called for every seat; a hash of every array the simulator holds and its random streams'
state must be the same in both trees.

    python fresh_ident_30c.py <old tree>          (Anaconda Python; the old tree: git archive 47f2017 sim tools docs/INPUTS.csv + sim/qsim.dll)
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

ROOT = r"C:\Users\dacla\Documents\gh\BobbyBones"
IDENT = os.path.join(ROOT, "data", "sim_runs", "scratch_30c_ident")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


HAND = ("mv", "hb", "h6", "h7", "cmd", "turn_dir", "rev_wait", "key_last", "key_hold", "key_tok", "key_req", "zoom", "fire_last", "mouse_hold",
        "pad", "pad_lift", "walk_last", "jump_held", "wkey_hold")


def fresh(tree, envf, out):
    """(a hidden process) the simulator of <tree>: 100 frames, every seat's hand scrambled, _fresh for every seat, a hash of its state"""
    ev = json.loads(open(envf).read())
    ev.update(OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", QLBOT_ROOT=ROOT)
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(tree, "sim"))
    import importlib
    E = importlib.import_module("duel_env_ffa")
    assert os.path.normcase(os.path.dirname(os.path.abspath(E.__file__))) == os.path.normcase(os.path.join(tree, "sim")), E.__file__
    env = E.DuelEnv(os.path.join(ROOT, "data", "maps", "bloodrun.bsp"), n_matches=8, seed=3, loadout="all",
                    nav=os.path.join(ROOT, "data", "maps", "nav_bloodrun_sim.json"))
    rng = np.random.default_rng(11)
    for _ in range(100):
        env.step(np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1))
    for nm in HAND:                                          # every seat's hand to random values of its own type
        x = getattr(env, nm)
        if x.dtype == bool:
            x[...] = rng.random(x.shape) < 0.5
        elif np.issubdtype(x.dtype, np.integer):
            x[...] = rng.integers(0, 3, x.shape)
        else:
            x[...] = rng.normal(0, 5, x.shape)
    before = {nm: np.array(getattr(env, nm), copy=True) for nm in HAND}
    for i in range(env.n):
        env._fresh(i, 30.0)
    m = hashlib.sha1()
    for k in sorted(vars(env)):
        v = getattr(env, k)
        if isinstance(v, np.ndarray) and v.dtype != object:
            m.update(k.encode())
            m.update(np.ascontiguousarray(v).tobytes())
    m.update(json.dumps(env.rng.bit_generator.state, default=str, sort_keys=True).encode())
    changed = sum(int(not np.array_equal(before[nm], getattr(env, nm))) for nm in HAND)
    json.dump(dict(hash=m.hexdigest(), changed=changed, wkey=np.asarray(env.wkey_hold).tolist()), open(out, "w"))
    print("state hash {} ; {} of {} hand arrays reset by _fresh".format(m.hexdigest()[:16], changed, len(HAND)))


def main():
    if sys.argv[1] == "fresh":
        fresh(*sys.argv[2:5])
        return
    old = os.path.abspath(sys.argv[1])
    out = os.path.join(os.path.dirname(old), "fresh_ident")
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, IDENT)
    import ident_30c as I
    ec = I.env_of("3.0c", "ramp_30c")                      # 3.0c's command at its ramp's held values, nothing unset
    envf = os.path.join(out, "env_30c_held.json")
    json.dump(ec, open(envf, "w"), indent=0)
    print("3.0c's command, held values: {} names; FINGER_IN {} KEY_SETS {} OWN_PROJ_VIEW {} DODGE_SEEN {} MIX_FIRST {} FIRE_HOLD {} WKEY_FREE {}".format(
        len(ec), *(ec.get(k, "<unset>") for k in ("FINGER_IN", "KEY_SETS", "OWN_PROJ_VIEW", "DODGE_SEEN", "MIX_FIRST", "FIRE_HOLD", "WKEY_FREE"))))
    maps = [("bloodrun", 7), ("campgrounds", 13)]
    procs = []
    for mp, sd in maps:
        for tag, tree in (("old", old), ("new", ROOT)):
            f = os.path.join(out, "{}_{}.npz".format(tag, mp))
            cmd = [sys.executable, os.path.join(IDENT, "ident_30c.py"), "play", tree, f, envf, "--map", mp, "--seed", str(sd), "--cols", "1248"]
            procs.append(subprocess.Popen(cmd, creationflags=NOWIN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    for p in procs:
        o_, _ = p.communicate()
        txt = o_.decode(errors="replace").strip().splitlines()
        print(txt[-1] if txt else "(no output)", "| exit", p.returncode)
    ok = True
    for mp, _ in maps:
        A, B = (np.load(os.path.join(out, "{}_{}.npz".format(t_, mp))) for t_ in ("old", "new"))
        same = A["h"] == B["h"]
        ok &= bool(same.all())
        print("{:12s}: {} ({} of {} frames equal; first differing {}); frags {:.0f} / {:.0f}; damage {:.0f} / {:.0f}".format(
            mp, "IDENTICAL" if same.all() else "DIFFERENT", int(same.sum()), len(same), int(np.argmin(same)) if not same.all() else -1,
            float(A["frags"]), float(B["frags"]), float(A["dmg"]), float(B["dmg"])))
    res = {}
    for tag, tree in (("old", old), ("new", ROOT)):
        f = os.path.join(out, "fresh_{}.json".format(tag))
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "fresh", tree, envf, f], creationflags=NOWIN, capture_output=True, text=True)
        print(tag, (p.stdout.strip().splitlines() or [p.stderr.strip()[-300:]])[-1], "| exit", p.returncode)
        res[tag] = json.load(open(f))
    same_ = res["old"]["hash"] == res["new"]["hash"]
    ok &= same_ and res["new"]["changed"] == len(HAND) and set(res["new"]["wkey"]) == {4}
    print("_fresh on scrambled hands: {} (hash {} / {}); hand arrays reset {} of {}; weapon keys' hold after it {}".format(
        "IDENTICAL" if same_ else "DIFFERENT", res["old"]["hash"][:16], res["new"]["hash"][:16], res["new"]["changed"], len(HAND),
        sorted(set(res["new"]["wkey"]))))
    print("FRESH_HANDS = 3.0c's code: " + ("IDENTICAL" if ok else "NOT IDENTICAL"))


if __name__ == "__main__":
    main()
