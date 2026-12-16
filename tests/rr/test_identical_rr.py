"""(3.0d-rr; CLAUDE.md rule 20) "Off = identical" for NO_LG and the fight readouts. Feeds the decision: may 3.0d-rr's changes go into the
game: with NO_LG false (every save made before 3.0d-rr) is the game the reference tree's to the bit, and with it true on one side does that
side never own the lightning gun while the other side's play is the game's own?

    python -m tests.rr.test_identical_rr <reference tree: the commit before 3.0d-rr's> [--maps bloodrun,campgrounds] [--frames 2000]

Each game: 3.0d's end (data/runs/duel_gru_3_0d/keep/policy_end_30d.pt, its own saved block: no NO_LG, so false) playing itself through
the checks' arena (checks/arena.py play(): the tree's own checks, settings file and game), one seeded game a map in a process of its own,
below normal, no window. Three games a map: the reference tree; this tree as the save's block has it (off); this tree with NO_LG true laid
over his side's block (on). Every frame: every input group hashed, the actions drawn, the pay, the done flags, the info, every attribute
of the game hashed (tests/replay/common.py state_digest), the stats by name.

  off: everything equal; the attributes and stats only this tree has listed, not compared (the fight readouts' own: NEW_ATTRS, NEW_STATS,
      and the per-seat name NO_LG; the damage book is the step's record, not the game's: its new keys by_w and direct are not hashed).
  on: his side owns the lightning gun on no frame; the other side owns it on some (the map has its pad); the games differ (else the
      ban did nothing)."""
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

SAVE_30D = os.path.join("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")
NEW_ATTRS = ("wsplit_rr", "_fr_contact", "_fr_c_stack", "_fr_quiet", "_fr_his", "_fr_his_w")
NEW_STATS = ("stats: wsplit_rr", "stats: wsplit_side")
NEW_NAMES = ("seat_settings: NO_LG",)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


def child(tree, save, map_name, seed, frames, out_path, mode):
    sys.path.insert(0, os.path.join(tree, "game"))
    sys.path.insert(0, tree)
    sys.dont_write_bytecode = True
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("_digest", os.path.join(ROOT, "tests", "replay", "common.py"))
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    from checks.run import lower_priority, build_jobs
    lower_priority()
    import settings
    gs = os.path.join(tree, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=map_name, games=1, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="identrr_job_"))
    job = {k: v for k, v in jobs[0].items() if k != "_out"}
    contact = float(settings.read(gs).CONTACT_FREE)
    for side in ("he", "opp"):
        job["seat_settings"][side] = dict(job["seat_settings"][side], contact=contact, wown=1.0)
    if mode == "on":                                         # (his side's seats under NO_LG; the other side's block unchanged)
        job["blocks"]["he"] = dict(job["blocks"]["he"], NO_LG=True)
    import checks.d30_readouts as R
    out = dict(tree=tree, save=save, mode=mode, frames=[])
    LEAVE = ("events_kept", "item_rows", "_pvs_key")
    BY_ID = {
        "_en_ways_tables": lambda d: list(d.values()),
        "_en_row_cache": lambda d: [(k[1], v) for k, v in d.items()],
        "_en_way": lambda d: dict(slot=d["slot"], place=d["place"], seat=d["seat"], ext=list(d["ext"].values())),
    }

    class Stop(Exception):
        pass

    class Dig:
        def __init__(self, E_, env, side):
            self.slow = set()
            B_LG = int(E_.LG)                                # (the game's own index of the lightning gun; settings load with the game)
            orig = env.step

            def step(a):
                o, r, d, info = orig(a)
                k = len(out["frames"])
                st = D.state_digest(env, slow=self.slow, full=(k % 500 == 0))
                for x in LEAVE:
                    st.pop(x, None)
                for x, f_ in BY_ID.items():
                    if x in st and st[x] != D.SKIPPED and getattr(env, x, None) is not None:
                        st[x] = D.digest(f_(getattr(env, x)))
                if isinstance(getattr(env, "seat_settings", None), dict):   # (by name: a name one tree alone has is listed, not compared)
                    st.pop("seat_settings", None)
                    for k_, v_ in env.seat_settings.items():
                        st["seat_settings: " + k_] = D.digest(v_)
                if isinstance(getattr(env, "evd_hist", None), dict):   # (by name, as the per-seat names)
                    st.pop("evd_hist", None)
                    for k_, v_ in env.evd_hist.items():
                        st["evd_hist: " + k_] = D.digest(v_)
                st.pop("stats", None)
                for sk, sv in env.stats.items():
                    st["stats: " + sk] = D.digest(sv)
                side_ = (np.arange(env.n) + int(job["swap"])) % 2         # (his side 0, as checks/arena.py play() lays the blocks)
                lg_his = int((np.asarray(env.has, bool)[side_ == 0, B_LG]).sum() + (np.asarray(env.weapon)[side_ == 0] == B_LG).sum())
                lg_opp = int((np.asarray(env.has, bool)[side_ == 1, B_LG]).sum())
                out["frames"].append(dict(act=D.digest(a), obs={g: D.digest(v) for g, v in o.items()}, pay=D.digest(r), done=D.digest(d),
                                          info=D.digest(info), state=st, lg_his=lg_his, lg_opp=lg_opp))
                if len(out["frames"]) >= frames:
                    raise Stop()
                return o, r, d, info
            env.step = step

        def frame(self, *a, **k):
            pass

        def after(self, env, events):
            pass

        def result(self):
            return {}
    R.Watch = Dig
    from checks import arena
    job["settings"] = gs
    try:
        arena.play(job)
    except Stop:
        pass
    with open(out_path, "w") as fh:
        json.dump(out, fh)


def compare(A, B):
    """(differences [(frame, what)], counts, attributes only in one tree)"""
    n = min(len(A["frames"]), len(B["frames"]))
    diffs, counts, only = [], dict(frames=n, groups=0, attributes=0), set()
    skip = set(NEW_ATTRS) | set(NEW_STATS) | set(NEW_NAMES)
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
            if (k in a["state"]) != (k in b["state"]):
                only.add(("reference" if k in a["state"] else "this tree") + ": " + k)
                continue
            if k in skip or a["state"][k] == "<skipped>" or b["state"][k] == "<skipped>":
                continue
            counts["attributes"] += 1
            if a["state"][k] != b["state"][k]:
                diffs.append((t, "attribute " + k))
    return diffs, counts, sorted(only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", nargs="?")
    ap.add_argument("--maps", default="bloodrun,campgrounds")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--work", default=None)
    ap.add_argument("--child", nargs=7, default=None)
    o = ap.parse_args()
    if o.child:
        tree, save, mp, seed, frames, out, mode = o.child
        return child(tree, save, mp, int(seed), int(frames), out, mode)
    main_root = C.setup()
    work = o.work or tempfile.mkdtemp(prefix="identrr_")
    os.makedirs(work, exist_ok=True)
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    save = os.path.join(main_root, SAVE_30D)
    runs = []
    t0 = time.time()
    for mp in o.maps.split(","):
        for tag, tree, mode in (("ref", os.path.abspath(o.tree), "file"), ("off", ROOT, "file"), ("on", ROOT, "on")):
            out = os.path.join(work, "ident_{}_{}.json".format(mp, tag))
            runs.append((mp, tag, out, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", tree, save, mp, str(o.seed),
                                                         str(o.frames), out, mode], cwd=tree, creationflags=NO_WINDOW | BELOW_NORMAL,
                                                        stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, env=env_)))
    for r in runs:
        r[3].wait()
    print("games played ({:.0f} s): exits {}".format(time.time() - t0, [(r[0], r[1], r[3].returncode) for r in runs]), flush=True)
    for mp in o.maps.split(","):
        paths = {r[1]: r[2] for r in runs if r[0] == mp}
        if not all(os.path.exists(p) for p in paths.values()):
            C.check(False, "{}: a game did not finish (logs: {})".format(mp, [p + ".log" for p in paths.values()]))
            continue
        A, B, Cn = (json.load(open(paths[k])) for k in ("ref", "off", "on"))
        diffs, counts, only = compare(A, B)
        first = {}
        for t_, what in diffs:
            first.setdefault(what, [t_, 0])[1] += 1
        C.check(counts["frames"] >= o.frames and not first,
                "{} off: {} frames, {} input-group hashes, {} attribute hashes compared (actions, pay, done, info every frame); "
                "differences (by name: first frame, frames): {}".format(mp, counts["frames"], counts["groups"], counts["attributes"],
                                                                        first or "none"))
        new_ = {x.split(": ", 1)[1] for x in only if x.startswith("this tree")}
        C.check(not [x for x in only if x.startswith("reference")] and new_ <= set(NEW_ATTRS) | set(NEW_STATS) | set(NEW_NAMES),
                "{} off: what one tree alone has: {}".format(mp, only))
        diffs, counts, _ = compare(A, Cn)
        his = sum(f["lg_his"] for f in Cn["frames"])
        opp = sum(f["lg_opp"] for f in Cn["frames"])
        C.check(his == 0 and opp > 0 and len(diffs) > 0,
                "{} on: his side's seat-frames owning or holding the gun {}, the other side's owning it {} (of {} frames); the game "
                "differs from the reference on {} frame-items (first at frame {})".format(
                    mp, his, opp, len(Cn["frames"]), len(diffs), diffs[0][0] if diffs else None))
    C.finish()


if __name__ == "__main__":
    main()
