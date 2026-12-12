"""(3.0e; CLAUDE.md rule 20) "Off = identical": 3.0d's end converted to list 30e (data/runs/start_30e_from_30d/control_30d_end.pt, its own
saved block: lightning and plasma in the game, the weapon keys unmasked, the rocket inputs in hand only, the senses' box), playing
itself with the chance of a round without lightning and plasma at 0 and lightning's damage pay at 1 (the settings file's), gives the same
game as 3.0d's end (list 30d, data/runs/duel_gru_3_0d/keep/policy_end_30d.pt) playing itself in the tree at step 0's commit (4f91e25d,
W-105's game; checked out apart). Feeds the decision: does every 3.0e change but card 8's leave 3.0d's end's game as it was (may 3.0e start
from it, its control play as it played)?

    python -m tests.e30.test_identical_30e <tree at 4f91e25d> [--maps bloodrun,toxicity] [--frames 2400] [--work <folder>]

Each tree plays one seeded game of the save against itself through the checks' arena (checks/arena.py play(), each tree its own game,
its checks and its settings file, the job built by that tree's own checks/run.py from its own save), each map in a process of its own,
below normal, no window. Every frame compared: every input group the reference makes, hashed (the new group "weapon choice" is this
tree's alone: it is the new list's columns 903 to 912; the network reads the others by name), the actions drawn (the draw is the
network's: equal actions are equal draws), the pay, the done flags, the info, and the hash of every attribute of the game both have
(tests/replay/common.py state_digest; the attributes only one tree has are listed; the per-seat names and the delay lines compared
without 3.0e's own). The pay may differ only where card 8 changes it: on a frame with his own splash on a seat (the game's own count,
stats["self_dmg"], rose), by (1 - the game's weight on damage taken) x its damage pay a point of it (the check's game has the game's
own build values, not the trainer's: weight 2 and 0.004 a point, game_setup_arena; the checks pay nothing); every such frame is checked
and counted, and from it on the pay's own sums (pt, pt_last, wb_cb, stats' pay_terms and win_blend) are listed; any other difference
fails."""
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
SAVE_30E = os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt")
NEW_GROUPS = ("weapon choice",)
NEW_NAMES = ("LG_PG_IN_GAME", "WEAPON_KEY_MASK", "ROCKET_INPUTS_OWNED", "ABSENT_TARGET_MASK")    # (3.0e's per-player names, game/game_seats.py SEAT_OWN)
NEW_LINES = ("es_stack",)                                    # (3.0e's delay line: the believed stack of "weapon choice")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)


def child(tree, save, map_name, seed, frames, out_path):
    """one game in <tree>: its own checks build the job from the save; every frame's inputs by group, actions, pay, done, info and
    every attribute hashed; the game's own count of his own splash after each frame"""
    sys.path.insert(0, os.path.join(tree, "game"))
    sys.path.insert(0, tree)
    sys.dont_write_bytecode = True
    import importlib.util
    spec = importlib.util.spec_from_file_location("_digest", os.path.join(ROOT, "tests", "replay", "common.py"))
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    from checks.run import lower_priority, build_jobs
    lower_priority()
    import settings
    gs = os.path.join(tree, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=map_name, games=1, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="ident30e_job_"))
    job = {k: v for k, v in jobs[0].items() if k != "_out"}
    contact = float(settings.read(gs).CONTACT_FREE)          # (the game's CONTACT_FREE, game_base1_weap; WEAPON_OWN is the constant True,
    for side in ("he", "opp"):                               # game_base1_aim: the trainer's games' values, as tests/tables/test_events plays)
        job["seat_settings"][side] = dict(job["seat_settings"][side], contact=contact, wown=1.0)
    import checks.d30_readouts as R
    out = dict(tree=tree, save=save, frames=[])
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
                o, r, d, info = orig(a)
                k = len(out["frames"])
                st = D.state_digest(env, slow=self.slow, full=(k % 500 == 0))
                for x in LEAVE:
                    st.pop(x, None)
                for x, f_ in BY_ID.items():
                    if x in st and st[x] != D.SKIPPED and getattr(env, x, None) is not None:
                        st[x] = D.digest(f_(getattr(env, x)))
                if isinstance(getattr(env, "seat_settings", None), dict):   # (the per-seat names: 3.0e's three are this tree's alone)
                    st["seat_settings"] = D.digest({k_: v_ for k_, v_ in env.seat_settings.items() if k_ not in NEW_NAMES})
                if isinstance(getattr(env, "evd_hist", None), dict):        # (the delay lines by name: 3.0e's "es_stack" is this tree's)
                    st["evd_hist"] = D.digest({k_: v_ for k_, v_ in env.evd_hist.items() if k_ not in NEW_LINES})
                st.pop("stats", None)                         # (the counters by name: 3.0e's own, wsplit, are this tree's alone)
                for sk, sv in env.stats.items():
                    st["stats: " + sk] = D.digest(sv)
                out["pay_values"] = [float(env.dmg_taken_w), float(env.dmg_reward)]
                out["frames"].append(dict(act=D.digest(a), obs={g: D.digest(v) for g, v in o.items()}, pay=D.digest(r), done=D.digest(d),
                                          info=D.digest(info), state=st, self_dmg=float(env.stats.get("self_dmg", 0.0)),
                                          reward=[float(x) for x in r]))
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


def compare(A, B, frames):
    """(differences [(frame, what)], counts, attributes only in one tree, card 8's frames)"""
    n = min(len(A["frames"]), len(B["frames"]))
    diffs, counts, card8 = [], dict(frames=n, groups=0, attributes=0, pays=0), []
    only = set()
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        splash = b["self_dmg"] > (B["frames"][t - 1]["self_dmg"] if t else 0.0)
        for key in ("act", "done", "info"):
            if a[key] != b[key] and not (key == "info" and splash):   # (the info holds the frame's pay by term: card 8's frames)
                diffs.append((t, key))
        counts["pays"] += 1
        if a["pay"] != b["pay"]:
            if splash:
                card8.append(dict(frame=t, seats=[k for k, (x, y) in enumerate(zip(a["reward"], b["reward"])) if x != y],
                                  diff=[round(y - x, 9) for x, y in zip(a["reward"], b["reward"]) if x != y],
                                  own_splash=round(b["self_dmg"] - (B["frames"][t - 1]["self_dmg"] if t else 0.0), 3)))
            else:
                diffs.append((t, "pay"))
        for g in set(a["obs"]) | set(b["obs"]):
            if g in NEW_GROUPS:
                continue
            counts["groups"] += 1
            if a["obs"].get(g) != b["obs"].get(g):
                diffs.append((t, "inputs " + g))
        for k in set(a["state"]) | set(b["state"]):
            if (k in a["state"]) != (k in b["state"]):
                only.add(("reference" if k in a["state"] else "3.0e") + ": " + k)
                continue
            if a["state"][k] == "<skipped>" or b["state"][k] == "<skipped>":
                continue
            counts["attributes"] += 1
            if a["state"][k] != b["state"][k]:
                diffs.append((t, "attribute " + k))
    return diffs, counts, sorted(only), card8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", nargs="?")
    ap.add_argument("--maps", default="bloodrun,toxicity")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--work", default=None)
    ap.add_argument("--child", nargs=6, default=None)
    o = ap.parse_args()
    if o.child:
        tree, save, mp, seed, frames, out = o.child
        return child(tree, save, mp, int(seed), int(frames), out)
    main_root = C.setup()
    work = o.work or tempfile.mkdtemp(prefix="ident30e_")
    os.makedirs(work, exist_ok=True)
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    runs = []
    t0 = time.time()
    for mp in o.maps.split(","):
        for k, (tree, save) in enumerate(((os.path.abspath(o.tree), os.path.join(main_root, SAVE_30D)), (ROOT, os.path.join(main_root, SAVE_30E)))):
            out = os.path.join(work, "ident_{}_{}.json".format(mp, k))
            runs.append((mp, k, out, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", tree, save, mp, str(o.seed),
                                                       str(o.frames), out], cwd=tree, creationflags=NO_WINDOW | BELOW_NORMAL,
                                                      stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, env=env_)))
    for r in runs:
        r[3].wait()
    print("games played ({:.0f} s): exits {}".format(time.time() - t0, [r[3].returncode for r in runs]), flush=True)
    for mp in o.maps.split(","):
        paths = [r[2] for r in runs if r[0] == mp]
        if not all(os.path.exists(p) for p in paths):
            C.check(False, "{}: a game did not finish (logs: {})".format(mp, [p + ".log" for p in paths]))
            continue
        A, B = (json.load(open(p)) for p in paths)
        diffs, counts, only, card8 = compare(A, B, o.frames)
        C.check(counts["frames"] >= o.frames, "{}: frames compared {}".format(mp, counts["frames"]))
        first = {}
        for t_, what in diffs:
            first.setdefault(what, [t_, 0])[1] += 1
        c8 = card8[0]["frame"] if card8 else None
        after8 = {w: v for w, v in first.items() if c8 is not None and v[0] >= c8 and (w.startswith("attribute ") or w == "info")}
        real = {w: v for w, v in first.items() if w not in after8}
        C.check(not real, "{}: off = identical: {} frames, {} input-group hashes, {} actions / pays / done / info, {} attribute hashes "
                "compared; differences (by name: first frame, frames): {}".format(mp, counts["frames"], counts["groups"], counts["pays"],
                                                                                  counts["attributes"], real or "none"))
        print("{}: what differs from card 8's first frame on (the pay's own sums and the state it feeds): {}".format(mp, after8 or "nothing"))
        w_, rw_ = B.get("pay_values", [None, None])
        ok8 = all(len(c["diff"]) == 1 and abs(c["diff"][0] - rw_ * (1.0 - w_) * c["own_splash"]) < 1e-6 for c in card8)
        C.check(ok8, "{}: frames whose pay differs, each with his own splash on a seat (card 8): {}, each by (1 - {}) x {} x his own "
                "splash's points: {}".format(mp, len(card8), w_, rw_, card8[:6]))
        print("{}: attributes one tree alone has (3.0e's new state; the reference's none): {}".format(mp, only))
    C.finish()


if __name__ == "__main__":
    main()
