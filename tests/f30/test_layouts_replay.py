"""(3.0f, stage S3, the review's F-04; CLAUDE.md rule 20, "off = identical") Moving the network's layouts from the module onto each
network (teacher/torch_policy.py Policy.layouts, teacher/policy_check.py LAYOUTS, PARTS) leaves every save playing to the bit as
before: 3.0d's end (data/runs/start_30e_from_30d/control_30d_end.pt, its part version 1) and 3.0e's end
(data/runs/duel_gru_3_0e/policy.pt, its part version 2) each play one seeded game against itself through the checks' player
(checks/arena.py, checks/torch_seats.py) in the tree before the change (a worktree of the commit before it) and in the tree with it.
Feeds the decision: may 3.0f's network, its checks and its league be built on per-network layouts without changing how any existing
save plays?

    python -m tests.f30.test_layouts_replay <tree before the change> [--after <tree with it>] [--map bloodrun] [--frames 600]
                                           [--seed 711] [--work <folder>]

--after defaults to this tree. Each game in a process of its own, below normal, no window; each tree's own checks build the job from the
save (checks/run.py build_jobs) and play it. Every frame compared: the actions drawn, every input group, the pay, the done flags, the
info, every attribute of the game (hashed, tests/replay/common.py state_digest; the slow ones on every 200th frame, the ways' caches
keyed by objects' ids by their values, as tests/e30/test_identical_30e.py), and each side's final scores (the logits after every
add, the draw's) and fast memory after the frame (hashed to the bit)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SAVES = (os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt"),
         os.path.join("data", "runs", "duel_gru_3_0e", "policy.pt"))


def child(tree, save, map_name, seed, frames, out_path):
    """one game of the save against itself in <tree>: its own checks build the job and play it; every frame hashed"""
    sys.path.insert(0, os.path.join(tree, "game"))
    sys.path.insert(0, tree)
    sys.dont_write_bytecode = True
    import importlib.util
    spec = importlib.util.spec_from_file_location("_digest", os.path.join(ROOT, "tests", "replay", "common.py"))
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    import numpy as np
    from checks.run import lower_priority, build_jobs
    lower_priority()
    gs = os.path.join(tree, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=map_name, games=1, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="layouts_job_"))
    job = {k: v for k, v in jobs[0].items() if k != "_out"}
    job["settings"] = gs
    import checks.d30_readouts as R
    import checks.torch_seats as TS
    out = dict(tree=tree, save=save, frames=[])
    LEAVE = ("events_kept", "item_rows", "_pvs_key")
    BY_ID = {                                                # (the ways' caches keyed by objects' ids: their values, as tests/e30's)
        "_en_ways_tables": lambda d: list(d.values()),
        "_en_row_cache": lambda d: [(k[1], v) for k, v in d.items()],
        "_en_way": lambda d: dict(slot=d["slot"], place=d["place"], seat=d["seat"], ext=list(d["ext"].values())),
    }
    nets = {}

    class Stop(Exception):
        pass

    def bits(t):
        import torch
        a = t.detach().cpu().contiguous()
        iv = {torch.float32: torch.int32, torch.float16: torch.int16, torch.float64: torch.int64}.get(a.dtype)
        return D.digest((a.view(iv) if iv is not None else a).numpy())

    class Dig:
        def __init__(self, E_, env, side):
            self.slow = set()
            orig = env.step

            def step(a):
                o, r, d, info = orig(a)
                st = D.state_digest(env, slow=self.slow, full=(len(out["frames"]) % 200 == 0))
                for x in LEAVE:
                    st.pop(x, None)
                for x, f_ in BY_ID.items():
                    if x in st and st[x] != D.SKIPPED and getattr(env, x, None) is not None:
                        st[x] = D.digest(f_(getattr(env, x)))
                st.pop("stats", None)
                for sk, sv in env.stats.items():
                    st["stats: " + sk] = D.digest(sv)
                out["frames"].append(dict(act=D.digest(a), obs={g: D.digest(v) for g, v in o.items()}, pay=D.digest(r), done=D.digest(d),
                                          info=D.digest(info), state=st, net=dict(nets)))
                if len(out["frames"]) >= frames:
                    raise Stop()
                return o, r, d, info
            env.step = step

        def frame(self, env, drv, o_, kf):
            nets.clear()
            for i, (_, side, _) in enumerate(drv.sides):
                nets["logits {}".format(i)] = D.digest(np.asarray(drv.last[i]["logits"]).view(np.int32))
                nets["memory {}".format(i)] = bits(side.h)

        def after(self, env, events):
            pass

        def result(self):
            return {}
    R.Watch = Dig
    from checks import arena
    try:
        arena.play(job)
    except Stop:
        pass
    out["torch_seats"] = TS.__file__
    with open(out_path, "w") as fh:
        json.dump(out, fh)


def compare(A, B):
    n = min(len(A["frames"]), len(B["frames"]))
    diffs, counts = [], dict(frames=n, groups=0, attributes=0, nets=0)
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        for key in ("act", "pay", "done", "info"):
            if a[key] != b[key]:
                diffs.append((t, key))
        for g in set(a["obs"]) | set(b["obs"]):
            counts["groups"] += 1
            if a["obs"].get(g) != b["obs"].get(g):
                diffs.append((t, "inputs " + g))
        for k in set(a["state"]) | set(b["state"]):
            if "<skipped>" in (a["state"].get(k), b["state"].get(k)):   # (a slow attribute, hashed on the full digests only: every
                continue                                     # 200 frames; which are slow is timed in each process)
            counts["attributes"] += 1
            if a["state"].get(k) != b["state"].get(k):
                diffs.append((t, "attribute " + k))
        for k in set(a["net"]) | set(b["net"]):
            counts["nets"] += 1
            if a["net"].get(k) != b["net"].get(k):
                diffs.append((t, k))
    return diffs, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", nargs="?")
    ap.add_argument("--after", default=ROOT)
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--seed", type=int, default=711)
    ap.add_argument("--work", default=None)
    ap.add_argument("--child", nargs=6, default=None)
    o = ap.parse_args()
    if o.child:
        tree, save, mp, seed, frames, out = o.child
        return child(tree, save, mp, int(seed), int(frames), out)
    main_root = C.setup()
    work = o.work or tempfile.mkdtemp(prefix="layouts_")
    os.makedirs(work, exist_ok=True)
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    runs = []
    t0 = time.time()
    for save in SAVES:
        for k, tree in enumerate((os.path.abspath(o.tree), os.path.abspath(o.after))):
            out = os.path.join(work, "layouts_{}_{}.json".format(os.path.basename(os.path.dirname(save)), k))
            runs.append((save, k, out, subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--child", tree, os.path.join(main_root, save), o.map, str(o.seed),
                 str(o.frames), out], cwd=tree, creationflags=C.child_flags(), stdout=open(out + ".log", "w"),
                stderr=subprocess.STDOUT, env=env_)))
    for r in runs:
        r[3].wait()
    print("games played ({:.0f} s): exits {}; work folder {}".format(time.time() - t0, [r[3].returncode for r in runs], work), flush=True)
    for save in SAVES:
        paths = [r[2] for r in runs if r[0] == save]
        if not all(os.path.exists(p) for p in paths):
            C.check(False, "{}: a game did not finish (logs: {})".format(save, [p + ".log" for p in paths]))
            continue
        A, B = (json.load(open(p)) for p in paths)
        C.check(A["torch_seats"] != B["torch_seats"], "{}: the two games ran different trees' players ({} / {})".format(
            save, A["torch_seats"], B["torch_seats"]))
        diffs, counts = compare(A, B)
        first = {}
        for t_, what in diffs:
            first.setdefault(what, [t_, 0])[1] += 1
        C.check(counts["frames"] >= o.frames and not first,
                "{} on {}: {} frames; every action, pay, done and info, {} input-group hashes, {} attribute hashes, {} hashes of the sides' "
                "final scores and memory compared with the tree before; differences (by name: first frame, frames): {}".format(
                    save, o.map, counts["frames"], counts["groups"], counts["attributes"], counts["nets"], first or "none"))
    C.finish()


if __name__ == "__main__":
    main()
