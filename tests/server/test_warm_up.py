"""(CLAUDE.md rule 8; the server's stalls, 2026-12-19) The brain's warm-up (server/seat.py ServerGame.warm_up) does what its name says and
changes no number he computes. Feeds the decision: may the server's brain make and check its network's trace while it loads, so that no
played frame carries the trace's making (the 271 to 937 ms frames of the public server's brain swaps)?

    python -m tests.server.test_warm_up [--frames 2000]

  warmed               ServerGame(save, map): before it is ready its network's trace is made and checked to the bit against the eager step
                       on TRACE_CHECK_FRAMES calls, then plays alone (TracedStep's state "on", checked TRACE_CHECK_FRAMES); its first
                       played frame calls the trace alone (no eager step, no trace made)
  a cold brain's state a recorded game (data/server_checks: 3.0d on Aerowalk, and the rail specialist ex_3.0_2 at update 260 on Aerowalk,
                       each recorded by a check game of this branch's server) played free (his own draws) by a warmed brain and by a brain
                       that did no warm-up (its game built once, as before the warm-up: the trace made on its first frame and checked
                       on its first 80, the eager step playing them): every frame from the first, his inputs, his output scores, his
                       actions and the command sent to the game equal to the bit
  its frames' time     on one core (this process's torch thread): the first played frame of a warmed brain against a cold brain's
                       (printed; the cold one makes the trace)"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

RECORDED = (("3.0d", ("runs", "duel_gru_3_0d", "policy.pt"), ("server_checks", "20261219-134814", "record", "20261219-194833_aerowalk_*.pkl")),
            ("ex_3.0_2", ("exploiters", "ex_3.0_2", "policy_u260.pt"),
             ("server_checks", "20261219-135729", "record", "20261219-195745_aerowalk_*.pkl")))


def recorded(root, pattern, frames):
    """(snapshots, the game's seed, map and run): the first frames of a recording"""
    import glob
    import pickle
    files = sorted(glob.glob(os.path.join(root, "data", *pattern)))
    out, head = [], None
    for f in files:
        d = pickle.load(open(f, "rb"))
        head = head or (int(d["seed"]), d["map"], (d.get("desc") or {}).get("run"))
        for r in d["rec"]:
            out.append(r["snap"])
            if len(out) >= frames:
                return out, head
    return out, head


def child(save, pattern, frames, warm, path):
    """(a child process: one ServerGame a process) the recorded snapshots played free by a warmed brain, or by one that did no warm-up
    (warm_up not run and the game built once: the code before the warm-up); each frame's numbers hashed, the first frames' times -> json"""
    import time
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from server import seat as SE
    from checks import torch_seats as TS
    root = C.main_checkout()
    snaps, (seed, mp, run) = recorded(root, pattern, frames)
    if not warm:
        built = [0]
        build0 = SE.ServerGame.build

        def build_once(self, seed_, ways_make):
            built[0] += 1
            if built[0] == 1:
                return build0(self, seed_, ways_make)
        SE.ServerGame.build = build_once
        SE.ServerGame.warm_up = lambda self: None
    g = SE.ServerGame(save, mp, seed=seed, run=run)
    ts = g.side.traced
    st0 = dict(state=ts.state, checked=ts.checked)
    eager, made = [0], [0]
    eager0, make0 = ts._eager, ts._make

    def eager_c(*a, **k):
        eager[0] += 1
        return eager0(*a, **k)

    def make_c(*a, **k):
        made[0] += 1
        return make0(*a, **k)
    ts._eager, ts._make = eager_c, make_c
    rows, ms, first_calls = [], [], None
    for k, snap in enumerate(snaps):
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = g.frame(snap)
        ms.append(1000.0 * (time.perf_counter() - t0))
        if k == 0:
            first_calls = dict(eager=eager[0], made=made[0])
        obs = g.side.statement.flatten(out["groups"])[0].astype(np.float32)
        lg = np.zeros(0, np.float32) if out["logits"] is None else np.asarray(out["logits"], np.float32)
        rows.append([hashlib.sha256(obs.tobytes()).hexdigest(), hashlib.sha256(lg.tobytes()).hexdigest(),
                     hashlib.sha256(np.asarray(out["a"], np.int64).tobytes()).hexdigest(),
                     hashlib.sha256(repr(tuple(out["cmd"])).encode()).hexdigest()])
    json.dump(dict(rows=rows, ms=ms[:10], st0=st0, first_calls=first_calls, trace_frames=TS.TRACE_CHECK_FRAMES, warm=g.__dict__.get("warm"),
                   seed=seed, map=mp), open(path, "w"))


def run_child(save, pattern, frames, warm):
    op = os.path.join(tempfile.mkdtemp(prefix="warm_up_"), "out.json")
    r = subprocess.run([sys.executable, "-m", "tests.server.test_warm_up", "--child", save, json.dumps(pattern), str(frames), str(int(warm)), op],
                       cwd=C.ROOT, capture_output=True, text=True, creationflags=C.child_flags())
    if r.returncode != 0 or not os.path.exists(op):
        C.check(False, "the child ({}) failed (exit {}): {}".format("warmed" if warm else "cold", r.returncode, r.stderr[-1500:]))
        return None
    return json.load(open(op))


def check_save(root, name, save_rel, pattern, frames):
    save = os.path.join(root, "data", *save_rel)
    w = run_child(save, list(pattern), frames, True)
    c = run_child(save, list(pattern), frames, False)
    if w is None or c is None:
        return
    nT = w["trace_frames"]
    C.check(w["st0"] == dict(state="on", checked=nT) and w["warm"] and w["warm"]["trace"] == "on",
            "{}: warmed, before its first frame the trace is made and checked on {} calls and on ({}; the warm-up {})".format(
                name, nT, w["st0"], w["warm"]))
    C.check(w["first_calls"] == dict(eager=0, made=0),
            "{}: the warmed brain's first played frame runs the trace alone: no eager step, no trace made ({})".format(name, w["first_calls"]))
    C.check(c["st0"]["state"] == "new" and c["first_calls"] == dict(eager=1, made=1),
            "{}: the brain without the warm-up makes its trace on its first frame and plays the eager step ({}, {})".format(
                name, c["st0"], c["first_calls"]))
    n = min(len(w["rows"]), len(c["rows"]))
    parts = ("his inputs", "his output scores", "his actions", "the command")
    diff = [next((k for k in range(n) if w["rows"][k][j] != c["rows"][k][j]), None) for j in range(4)]
    C.check(n == frames and all(d is None for d in diff),
            "{}: {} of {} recorded frames ({}, seed {}) played free by the warmed brain and by the brain without the warm-up: {} equal to "
            "the bit from the first frame (first differing frame: {})".format(
                name, n, frames, w["map"], w["seed"], ", ".join(parts), dict(zip(parts, diff))))
    print("   {}: the first frames' ms (one core): warmed {} ; without the warm-up {}".format(
        name, [round(x, 1) for x in w["ms"][:4]], [round(x, 1) for x in c["ms"][:4]]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--child", nargs=5, default=None, help="(the child process: save, pattern, frames, warm, out)")
    a = ap.parse_args()
    root = C.setup()
    if a.child:
        save, pattern, frames, warm, out = a.child
        child(save, json.loads(pattern), int(frames), warm == "1", out)
        return
    for name, save_rel, pattern in RECORDED:
        check_save(root, name, save_rel, pattern, a.frames)
    C.finish()


if __name__ == "__main__":
    main()
