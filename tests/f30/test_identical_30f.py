"""(3.0f S1; CLAUDE.md rule 20) "Off = identical" for the side tables, and "on changes nothing it should not". Feeds the decision: may the
side tables (SIDE_TABLES) go into 3.0f's game: with the name false (every save made before 3.0f) is the game the commit before's to the
bit, and with it true are the flat inputs, the actions, the pay and the old weapon rows of owned weapons unchanged, only the new arrays
and the rows of weapons he does not own differing?

    python -m tests.f30.test_identical_30f <reference tree at the commit before> [--maps bloodrun,lostworld] [--frames 2000]

Each game: 3.0d's end (data/runs/duel_gru_3_0d/keep/policy_end_30d.pt, its own saved block: SIDE_TABLES absent, so false) playing itself
through the checks' arena (checks/arena.py play(): the tree's own checks, settings file and game), one seeded game a map in a process of
its own, below normal, no window. Three games a map: the reference tree; this tree as the save's block has it (false); this tree with
SIDE_TABLES true laid over both sides' blocks. Every frame: every input group hashed, the actions drawn, the pay, the done flags, the
info, every attribute of the game hashed (tests/replay/common.py state_digest), the weapon rows and the aim points of owned weapons
hashed apart (wrows x owned, waim x owned).

  off: everything equal; the attributes only this tree has listed (the new arrays, None); the per-seat names and the delay lines compared
      by name (a name one tree alone has, SIDE_TABLES and another stage's, listed).
  on: inputs, actions, pay, done, info, owned rows equal; every attribute equal but the side tables' own (NEW_ATTRS), the frame's scratch
      (_wr: the rows' kept values), the delay lines' new keys ("fr shots", "fr hum"), wrows and waim (compared owned-only), game/weapon_readouts.py's
      readout ring _ws_on (the crosshair on every weapon's point, from waim's rows; its counters compared in stats); the frames where an
      unowned row differs from the reference counted (it must, somewhere: else the change did nothing). The rocket's floor point columns
      of an owned launcher not in his hand are compared apart: made off hand with the name on (asked), equal with it off."""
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
NEW_NAMES = ("SIDE_TABLES",)
NEW_LINES = ("fr shots", "fr hum")
NEW_ATTRS = ("fr_w", "fr_age", "fr_poss", "fr_seen_t", "fr_sw_w", "fr_sw_left", "fr_prev_seen_w", "fr_prev_elife", "erows", "erows_known",
             "sit", "sit_known", "wrows_add", "wrows_known", "waim_floor")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)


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
    jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="ident30f_job_"))
    job = {k: v for k, v in jobs[0].items() if k != "_out"}
    contact = float(settings.read(gs).CONTACT_FREE)
    for side in ("he", "opp"):
        job["seat_settings"][side] = dict(job["seat_settings"][side], contact=contact, wown=1.0)
        if mode == "on":
            job["blocks"][side] = dict(job["blocks"][side], SIDE_TABLES=True)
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
            orig = env.step

            def step(a):
                wr0, wa0 = np.array(env.wrows, copy=True), np.array(env.waim, copy=True)   # (the rows the actions were drawn from)
                has0 = np.asarray(env.has, bool).copy()
                w_in0 = np.asarray(env.weapon).copy()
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
                owned = has0[:, :, None]
                wr_full = np.asarray(env.wrows)
                # (the rocket's floor point is made off hand with the name on: an owned launcher not in hand gains its floor columns, as
                # asked; compared apart)
                import weapon_rows as WR_
                fcols = list(range(WR_.IX["floor point error left-right, coarse"], WR_.IX["the floor point is known"] + 1))
                keep = np.ones(wr0.shape, bool)
                in_hand = (np.asarray(w_in0) == WR_.RL)
                for c_ in fcols:
                    keep[~in_hand, WR_.RL, c_] = False
                rows = dict(wrows_owned=D.digest(np.where(owned & keep, wr0, 0.0).astype(np.float32)),
                            floor_off_hand=D.digest(np.where(owned & ~keep, wr0, 0.0).astype(np.float32)),
                            waim_owned=D.digest(np.where(owned, wa0, 0.0).astype(np.float32)),
                            wrows_all=D.digest(wr0), waim_all=D.digest(wa0), wrows_now=D.digest(wr_full))
                tables = None
                if getattr(env, "sit", None) is not None:
                    tables = dict(sit_known=float(np.asarray(env.sit_known).mean()), erows_known=float(np.asarray(env.erows_known).mean()))
                out["frames"].append(dict(act=D.digest(a), obs={g: D.digest(v) for g, v in o.items()}, pay=D.digest(r), done=D.digest(d),
                                          info=D.digest(info), state=st, rows=rows, tables=tables))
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


def compare(A, B, mode):
    """(differences [(frame, what)], counts, attributes only in one tree, frames an unowned row differs)"""
    n = min(len(A["frames"]), len(B["frames"]))
    diffs, counts, only, unowned = [], dict(frames=n, groups=0, attributes=0), set(), 0
    skip = set()
    if mode == "on":
        skip = set(NEW_ATTRS) | {"_wr", "wrows", "waim", "wr_now", "_ws_on"}   # (_ws_on: game/weapon_readouts.py's readout ring of the crosshair
        #                                                    on every weapon's point, made from waim's rows; its counters, stats, compared)
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        for key in ("act", "pay", "done", "info"):
            if a[key] != b[key]:
                diffs.append((t, key))
        for g in set(a["obs"]) | set(b["obs"]):
            counts["groups"] += 1
            if a["obs"].get(g) != b["obs"].get(g):
                diffs.append((t, "inputs " + g))
        for key in ("wrows_owned", "waim_owned"):
            if a["rows"][key] != b["rows"][key]:
                diffs.append((t, key))
        if mode == "off":
            for key in ("wrows_all", "waim_all", "floor_off_hand"):
                if a["rows"][key] != b["rows"][key]:
                    diffs.append((t, key))
        else:
            if a["rows"]["wrows_all"] != b["rows"]["wrows_all"] or a["rows"]["waim_all"] != b["rows"]["waim_all"]:
                unowned += 1
            if a["rows"]["floor_off_hand"] != b["rows"]["floor_off_hand"]:
                counts["floor_off_hand"] = counts.get("floor_off_hand", 0) + 1
        for k in set(a["state"]) | set(b["state"]):
            if (k in a["state"]) != (k in b["state"]):
                only.add(("reference" if k in a["state"] else "this tree") + ": " + k)
                continue
            if k in skip or a["state"][k] == "<skipped>" or b["state"][k] == "<skipped>":
                continue
            counts["attributes"] += 1
            if a["state"][k] != b["state"][k]:
                diffs.append((t, "attribute " + k))
    return diffs, counts, sorted(only), unowned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", nargs="?")
    ap.add_argument("--maps", default="bloodrun,lostworld")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--work", default=None)
    ap.add_argument("--child", nargs=7, default=None)
    o = ap.parse_args()
    if o.child:
        tree, save, mp, seed, frames, out, mode = o.child
        return child(tree, save, mp, int(seed), int(frames), out, mode)
    main_root = C.setup()
    work = o.work or tempfile.mkdtemp(prefix="ident30f_")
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
        for mode, X in (("off", B), ("on", Cn)):
            diffs, counts, only, unowned = compare(A, X, mode)
            first = {}
            for t_, what in diffs:
                first.setdefault(what, [t_, 0])[1] += 1
            C.check(counts["frames"] >= o.frames and not first,
                    "{} {}: {} frames, {} input-group hashes, {} attribute hashes compared (actions, pay, done, info, owned rows every "
                    "frame); differences (by name: first frame, frames): {}".format(mp, mode, counts["frames"], counts["groups"],
                                                                                    counts["attributes"], first or "none"))
            print("{} {}: attributes one tree alone has: {}".format(mp, mode, only))
            if mode == "on":
                C.check(unowned > 0, "{} on: frames where a row of a weapon he does not own (or waim's) differs from the reference: {} of "
                        "{}; frames where an owned rocket launcher not in hand gained its floor point (made off hand, as asked): {}".format(
                            mp, unowned, counts["frames"], counts.get("floor_off_hand", 0)))
                kn = [f["tables"] for f in X["frames"] if f["tables"]]
                C.check(len(kn) == counts["frames"], "{} on: the side tables made on {} of {} frames; mean known share sit {:.3f}, erows "
                        "{:.3f}".format(mp, len(kn), counts["frames"], sum(k["sit_known"] for k in kn) / max(1, len(kn)),
                                        sum(k["erows_known"] for k in kn) / max(1, len(kn))))
            else:
                C.check(all(f["tables"] is None for f in X["frames"]), "{} off: no side table made on any frame".format(mp))
    C.finish()


if __name__ == "__main__":
    main()
