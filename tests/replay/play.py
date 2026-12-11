"""The replay: this repository's game fed a reference recording's seeds and action stream, compared on every frame.

    python -m tests.replay <recording.npz> [<recording.npz> ...] [--frames N] [--jobs 4] [--report <json>] [--work <folder>]

The recordings: data/carry/rec (the first repository's game at 47f2017 under 3.0c's command). Under the settings file as it stands
the game holds 3.0d's changes, so a plain replay differs from those recordings by them; the check that a seat at 3.0c's values still
plays 3.0c's game to the bit is tests/d30/replay_30c.py, which runs this file's main() with those values. tests/d30/drive.py drives a
recorded game through build() and _row() here.

The game's data folder is `data/game/` at the repository's root or QLBOT2_DATA; the engine's library `data/game/qsim.dll` or
QLBOT2_QSIM. Compared on every frame: 3.0c's inputs of every seat that the game still makes (899 of its 907: the eight 3.0d deleted, the
seven 'ways' and the gauntlet's ammo, are checked to be 0 in the recording, which alone holds them), the movement network's inputs, the pay, the done flags, and the
hash of every attribute of the game object (a static attribute, such as the route fields, on the frames the reference hashed it: every
100th and the last). An attribute the reference has and the game no longer has is listed, not failed (a cut removes state); one whose
value differs is a difference, unless tests/replay/narrowed.py names it as narrowed on purpose. Exit 0 when every recording replays
identical, 1 otherwise.

The interpreter is pinned (settings/interpreter.toml: Python 3.12.7, numpy 2.0.2, scipy 1.13.1, Anaconda's, the one 3.0c trained
with): the settings loader refuses another, and this tool refuses before it starts (exit 2), with the same check."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.replay.common import pin, state_digest, digest, SKIPPED  # noqa: E402

ENTRY = "duel_env_ffa"              # the game's module that builds a game (new_game)


def env_check(paths):
    """the interpreter against the pin (settings/interpreter.toml, the settings loader's own check) and against each recording's
    versions where it stores them: a list of the differences"""
    import numpy as np
    import settings
    out = list(settings.interpreter_differences())
    have = settings.interpreter_versions()
    for p in paths:
        want = json.loads(str(np.load(p)["meta"])).get("versions") or {}
        bad = ["{} {} here, {} in the recording".format(k, have.get(k), v) for k, v in want.items() if have.get(k) != v]
        if bad:
            out.append("{}: {}".format(os.path.basename(p), ", ".join(bad)))
    return out


def build(meta):
    """the game set up as the reference recording's was: the game's new_game, from the settings file; a file's path hashes as if it
    lay under the reference tree's root (common.PATH_ROOTS)"""
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import importlib
    import paths as P
    from tests.replay import common as C
    ref = meta.get("ref_root") or os.path.dirname(os.path.dirname(os.path.dirname(meta["worker_args"]["bsp"])))
    C.PATH_ROOTS[:] = [(P.REPO, ref)]
    E = importlib.import_module(ENTRY)
    wa = meta["worker_args"]
    env = E.new_game(meta["map"], int(wa["matches"]), int(wa["seed"]))
    return E, env, (lambda c: None)       # (the curriculum's values are the settings file's: the trainer's message changes nothing)


def replay(path, frames=None, quiet=False):
    import numpy as np
    from tests.replay.renamed import as_old
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    E, env, curriculum = build(meta)
    T = int(frames or meta["frames"])
    names = [str(x) for x in z["state_names"]]
    ref_state = z["state"]
    rep = dict(recording=os.path.basename(path), map=meta["map"], seats=int(meta["n"]), frames=T, diffs=[], first=None,
               missing_attrs=[], new_attrs=[])
    diffs = rep["diffs"]

    def fail(t, what, detail):
        if rep["first"] is None:
            rep["first"] = dict(frame=t, what=what, detail=detail)
        if len(diffs) < 200:
            diffs.append(dict(frame=t, what=what, detail=detail))

    o0 = _row(env.observe())
    lx0 = env.legs_prep() if getattr(E, "LEGS_IN", False) else None
    _cmp_arr(fail, -1, "inputs", _ref(z["obs0"]), o0)
    if lx0 is not None:
        _cmp_arr(fail, -1, "legs inputs", z["legs_x0"], lx0)
    s0 = as_old(state_digest(env))                          # (attributes renamed since: under the recording's names, renamed.py)
    for k_ in FIRST_MESSAGE:                                  # (built from the settings, the game holds the curriculum's values from the
        if k_ in names and k_ in s0:                          # start; the reference's frame -1 was hashed before the trainer's first
            s0[k_] = z["state0"][names.index(k_)].decode()   # message: not compared on frame -1, compared from frame 0 on)
    _cmp_state(fail, -1, names, z["state0"], s0, rep)
    act, lgn = z["act"], z["lgn"]
    ans_k = ("bel", "ok", "band", "ztop", "fut")
    ans_v = {k: z[k] for k in ans_k}
    fsn, fsn_on = z["fsn"], z["fsn_on"]
    want = z["want"]
    hev_call = z["hev_call"] if "hev_call" in z.files else None
    hev_ref = z["hev"] if "hev" in z.files else None
    obs_r, rew_r, done_r, lx_r = z["obs"], z["rew"], z["done"], z["legs_x"]
    rep["deleted_inputs_values"] = _deleted_constant(obs_r[:T])     # (3.0d's deleted eight in the recording: must be [0.0])
    if rep["deleted_inputs_values"] != [0.0]:
        fail(-1, "deleted inputs", "the recording's eight deleted columns hold {}, not 0 alone".format(rep["deleted_inputs_values"][:8]))
    rollout = int(meta["rollout"])
    gate = float(meta["brain_g"])
    t0 = time.perf_counter()
    tstep = 0.0
    maxd = dict(inputs=0.0, pay=0.0, legs=0.0)
    for t in range(T):
        if t % rollout == 0:
            curriculum((0.0, 120.0, float(meta["trainer_live"].get("DMG_REWARD", 0.005)), 1.0))
            env.set_brain_g(np.full(env.n, gate, np.float32))
        if hev_call is not None and hev_call[t]:              # (the network's head ticked: its events fetched before the step)
            hv = digest(np.asarray(env.head_events(), np.float32))
            if hv != hev_ref[t].decode():
                fail(t, "head events", "differ")
        if fsn_on[t]:
            env.fg_score = np.asarray(fsn[t], np.float32)
        env.brain_in({k: ans_v[k][t] for k in ans_k})
        env.legs_lg = lgn[t]
        ts = time.perf_counter()
        obs, rew, done, info = env.step(act[t])
        obs = _row(obs)
        if want[t]:                                           # (the trainer's worker on a tick's frame, FG22: the fight options' numbers
            env.fight_feat()                                  # for the coming readings, which the game keeps)
        lx = env.legs_prep() if lx0 is not None else None
        tstep += time.perf_counter() - ts
        maxd["inputs"] = max(maxd["inputs"], _cmp_arr(fail, t, "inputs", _ref(obs_r[t]), obs))
        maxd["pay"] = max(maxd["pay"], _cmp_arr(fail, t, "pay", rew_r[t], rew))
        _cmp_arr(fail, t, "done", done_r[t], done)
        if lx is not None:
            maxd["legs"] = max(maxd["legs"], _cmp_arr(fail, t, "legs inputs", lx_r[t], lx))
        full = (ref_state[t] != SKIPPED.encode()).all() if len(ref_state) > t else True
        st = state_digest(env, slow=set(n for n, v in zip(names, ref_state[t]) if v == SKIPPED.encode()), full=False) if not full else state_digest(env)
        _cmp_state(fail, t, names, ref_state[t], as_old(st), rep)
        if not quiet and (t + 1) % 1000 == 0:
            print("  {} frame {}: {} differences so far ({:.0f} s)".format(meta["map"], t + 1, len(diffs), time.perf_counter() - t0), flush=True)
    rep["seconds"] = time.perf_counter() - t0
    rep["step_seconds"] = tstep
    rep["seat_frames"] = T * int(meta["n"])
    rep["largest"] = maxd
    rep["identical"] = rep["first"] is None
    return rep


def _row(obs):
    """the game's inputs as list 30c's columns that the game still makes, a row a seat (teacher/train/inputs_30d.py flatten_30c_kept:
    3.0c's 907 without the eight 3.0d deleted, 899, in 3.0c's order, under the game's names now); an older game's row is its own"""
    if isinstance(obs, dict):
        from teacher.train.inputs_30d import flatten_30c_kept
        return flatten_30c_kept(obs)
    return obs


def _ref(row):
    """a recording's row (3.0c's 907 as its game made them) cut to the columns _row compares: KEPT_30C"""
    import numpy as np
    from teacher.train.inputs_30d import KEPT_30C
    return np.asarray(row)[..., KEPT_30C]


def _deleted_constant(obs_r):
    """the recording's eight columns 3.0d deleted (the seven 'ways', the gauntlet's ammo): their distinct values over every frame
    and seat (the game no longer makes them; 3.0c's game made each one number: 0)"""
    import numpy as np
    from teacher.train.inputs_30d import KEPT_30C
    drop = np.setdiff1d(np.arange(np.asarray(obs_r).shape[-1]), KEPT_30C)
    return sorted(set(np.unique(np.asarray(obs_r)[..., drop]).tolist()))


def _cmp_arr(fail, t, what, ref, new):
    import numpy as np
    ref = np.asarray(ref)
    new = np.asarray(new)
    if ref.shape != new.shape:
        fail(t, what, "shape {} against the reference's {}".format(new.shape, ref.shape))
        return float("inf")
    if ref.dtype != new.dtype and not (ref.dtype.kind == new.dtype.kind == "b"):
        fail(t, what, "dtype {} against the reference's {}".format(new.dtype, ref.dtype))
    if ref.dtype.kind == "b":
        bad = ref != new
        if bad.any():
            fail(t, what, "{} entries differ".format(int(bad.sum())))
            return 1.0
        return 0.0
    a, b = ref.astype(np.float64), new.astype(np.float64)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if not same.all():
        d = np.where(same, 0.0, np.abs(a - b))
        d = np.where(np.isnan(d), np.inf, d)
        idx = np.unravel_index(int(np.argmax(d)), d.shape)
        fail(t, what, "{} entries differ, largest {:.6g} at {}".format(int((~same).sum()), float(d.max()), tuple(int(i) for i in idx)))
        return float(d.max())
    return 0.0


FIRST_MESSAGE = ("close_p", "round_len", "dmg_reward", "intent_seek")     # the trainer's curriculum message's attributes
NOT_COMPARED = {
    "_pvs_key": "a cache key that holds id() of the state array: it differs between any two processes, the reference against itself too",
}


def _cmp_state(fail, t, names, ref_row, st, rep):
    from tests.replay.narrowed import NARROWED
    bad = []
    for k, h in zip(names, ref_row):
        if k in NOT_COMPARED:
            continue
        h = h.decode() if isinstance(h, bytes) else str(h)
        if h == SKIPPED:
            continue
        if k not in st:
            if h != "<absent>" and k not in rep["missing_attrs"]:
                rep["missing_attrs"].append(k)
            continue
        if st[k] == SKIPPED:
            continue
        if h == "<absent>":
            continue
        if st[k] != h:
            if k in NARROWED:                                 # (narrowed on purpose: narrowed.py names what was cut from it)
                if k not in rep.setdefault("narrowed_attrs", []):
                    rep["narrowed_attrs"].append(k)
                continue
            bad.append(k)
    for k in st:
        if k not in names and k not in rep["new_attrs"]:
            rep["new_attrs"].append(k)
    if bad:
        fail(t, "state", "{} attributes differ: {}".format(len(bad), ", ".join(bad[:20])))


def run_each(a):
    """every recording replayed by a child process of its own (at most a.jobs at once); their reports"""
    import subprocess
    import tempfile
    from tests.replay.common import child_flags
    todo = list(a.recordings)
    run, reps = [], []
    tmp = a.work or tempfile.mkdtemp(prefix="replay_")
    os.makedirs(tmp, exist_ok=True)
    k = 0
    while todo or run:
        while todo and len(run) < a.jobs:
            p = todo.pop(0)
            k += 1
            rp = os.path.join(tmp, "r{}.json".format(k))
            cmd = [sys.executable, "-m", "tests.replay.play", p, "--report", rp, "--show", "0"]   # (tests/d30/replay_30c.py swaps the module)
            if a.frames:
                cmd += ["--frames", str(a.frames)]
            run.append((p, rp, subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=child_flags())))
        time.sleep(1)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                err = r[2].stderr.read().decode(errors="replace")
                if os.path.exists(r[1]):
                    reps.extend(json.load(open(r[1])))
                else:
                    reps.append(dict(recording=os.path.basename(r[0]), map="?", frames=0, seats=0, seat_frames=0, identical=False,
                                     first=dict(frame=-1, what="the replay failed", detail=err[-1500:]), diffs=[], largest=dict(inputs=0, pay=0, legs=0),
                                     seconds=0, step_seconds=0, missing_attrs=[], new_attrs=[]))
    reps.sort(key=lambda r: r["recording"])
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--report", default=None, help="write the reports here (json)")
    ap.add_argument("--show", type=int, default=12, help="print this many of the first differences")
    ap.add_argument("--jobs", type=int, default=4, help="recordings replayed at once, each in its own process (on cores 14 to 17)")
    ap.add_argument("--work", default=None, help="a folder for the child processes' reports (default: a new temporary folder)")
    a = ap.parse_args()
    pin()
    bad = env_check(a.recordings)
    if bad:
        print("REFUSED: this interpreter is not the pinned one (settings/interpreter.toml; the game's numbers depend on numpy's and "
              "scipy's versions):\n  " + "\n  ".join(bad))
        sys.exit(2)
    if len(a.recordings) > 1:                                # (each recording in a process of its own, as each reference was recorded)
        reps = run_each(a)
    else:
        reps = [replay(a.recordings[0], a.frames)]
    for r in reps:
        print("{} ({}): {} frames x {} seats = {} seat-frames; {}; largest difference inputs {} pay {} legs inputs {}; {:.0f} s ({:.0f} s stepping)".format(
            r["recording"], r["map"], r["frames"], r["seats"], r["seat_frames"],
            "IDENTICAL" if r["identical"] else "DIFFERENT from frame {} ({}: {})".format(r["first"]["frame"], r["first"]["what"], r["first"]["detail"]),
            r["largest"]["inputs"], r["largest"]["pay"], r["largest"]["legs"], r["seconds"], r["step_seconds"]), flush=True)
        for d_ in r["diffs"][:a.show]:
            print("    frame {frame}: {what}: {detail}".format(**d_))
        if r["missing_attrs"]:
            print("  attributes the game no longer has: {}: {}".format(len(r["missing_attrs"]), ", ".join(sorted(r["missing_attrs"]))))
        if r.get("narrowed_attrs"):
            print("  attributes narrowed on purpose (tests/replay/narrowed.py): {}".format(", ".join(sorted(r["narrowed_attrs"]))))
        if r["new_attrs"]:
            print("  attributes the reference does not have: {}".format(", ".join(r["new_attrs"][:30])))
    if a.report:
        json.dump(reps, open(a.report, "w"), indent=1)
    ok = all(r["identical"] for r in reps)
    print("REPLAY: " + ("IDENTICAL on every recording" if ok else "NOT IDENTICAL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
