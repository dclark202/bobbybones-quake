"""(3.0f S0; CLAUDE.md rules 7 and 20) The deletions change nothing of 3.0d's game. Feeds the decision: may 3.0e's games without
lightning and plasma (LG_PG_IN_GAME, NO_LG_PG_P), lightning's damage pay cut (LG_DMG_PAY), the fixed opponents without them, the rocket
inputs for an owned launcher (ROCKET_INPUTS_OWNED), the weapon-change and fire-button charges multiplied by 0 (SWITCH_COST,
FIRE_TOGGLE_COST, COST_FIRE_W) and the old target lock (INTENT_HOLD, the once-a-second lock reading, the lock rule, TARGETS_FREE) be
deleted as dead code: does 3.0d's end play to the bit as before, in this tree against the tree at the commit before the deletions?

    python -m tests.f30.test_identical_s0 <reference tree at the commit before> [--maps bloodrun,lostworld] [--frames 2000]

Each game: 3.0d's end (data/runs/duel_gru_3_0d/keep/policy_end_30d.pt, its own saved block) playing itself through the checks' arena
(checks/arena.py play(): each tree's own checks, settings file and game), one seeded game a map in a process of its own, below normal, no
window. Every frame: the actions drawn, the pay, the done flags, the info, every input group, every attribute of the game hashed
(tests/replay/common.py state_digest), the counters (stats) by name.

  Compared as absent (deleted, named): the attributes DELETED; the per-player names LG_PG_IN_GAME and ROCKET_INPUTS_OWNED (by name);
      the counters stats["keep"] (the lock rule's ledger); the pay's split terms "weapon_switch" and "fire_toggle" (compared by name: the
      other terms equal).
  Compared changed in shape only: the weapon readouts (wsplit, _wsplit_his, stats["wsplit"], _ws_pend) lose their "kind of round"
      dimension: the reference's real-game half against this tree's whole; the pay's split a seat (pt) by term name.
  The lock's leftover (the keep choice owns his readings from the first frame instead of from his first once-a-second lock reading):
      the attributes KEEP_BOOKS (which frames are readings, and their counters: the weapon readouts' reading columns WS_LIVE,
      WS_LIVE_LG, WS_LIVE_RG, WS_LIVE_T among them) are compared and their differing frames counted apart; everything else, his targets
      included, must be equal.

  The engine's world (owner's question, 12-13): a game's `w` (qsim.World) and the movement part's (`teacher.w`) hold the library they
      loaded (`lib`) and its function objects (`fast`): handles into a file, not state. This tree loads data/game/qsim5.dll (the dodge's
      library, 5e8fe9f1, W-176), the reference qsim.dll. So the world is compared by its own attributes without those two, and by its
      players' whole movement state read from the library (qsim_save_one: "w: players", "teacher: players") where the library has the call.
      Each map is played three times: the reference with its own library, the reference with this tree's library (QLBOT2_QSIM), and this
      tree: the first two must be equal on everything (the two libraries play alike: tests/f30/test_qsim_rebuild.py's proof, again here),
      the last two on everything and the players' bytes, frame by frame.
  Attributes a later stage added or deleted, named with the commit: LATER."""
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
DELETED = ("lgpg_item", "lgpg_round", "lgpg_rng", "no_lgpg_p", "lg_dmg_pay", "fire_prev", "hold_seat", "int_tick")
GONE_NAMES = ("LG_PG_IN_GAME", "ROCKET_INPUTS_OWNED")
GONE_STATS = ("keep",)
GONE_TERMS = ("weapon_switch", "fire_toggle")
KEEP_BOOKS = ("kown", "intent_live", "keep_live", "stats: keep2", "stats: weapon_own", "stats: contact", "_ws_int0", "wsplit: readings",
              "_wsplit_his: readings", "stats: wsplit: readings")
LATER = {"kqown": "deleted by 092cac90 (W-179, S6: the old lock's quiet readings, dead)",
         "wsplit_f": "added by 092cac90 (W-179, S6: the weapon readouts' second set, never paid)",
         "_wsplit_f_his": "added by 092cac90 (W-179, S6: the same)",
         "stats: wsplit_f": "added by 092cac90 (W-179, S6: the same)"}
LIB_ATTRS = ("lib", "fast")                                   # (a World's handles into the library file it loaded: not state)
PER_FRAME = ("kown", "intent_live", "keep_live", "_ws_int0")    # (the frame's own; the others are counters, summed from the first frame on)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)


def world_view(w):
    """a qsim.World's own attributes without the library's handles (LIB_ATTRS)"""
    return dict(cls=type(w).__name__, **{k: v for k, v in vars(w).items() if k not in LIB_ATTRS})


def player_bytes(w):
    """every player's whole movement state as the library keeps it (qsim_save_one), or None where the library has no such call"""
    import ctypes
    import numpy as np
    lib = w.lib
    if not hasattr(lib, "qsim_save_one"):
        return None
    f = lib["qsim_save_one"]
    f.argtypes, f.restype = [ctypes.c_int, ctypes.c_void_p], ctypes.c_int
    size = int(f(0, None))
    out = np.zeros((int(w.n), size), np.uint8)
    for i in range(int(w.n)):
        f(i, out[i].ctypes.data)
    return out


def child(tree, save, map_name, seed, frames, out_path):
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
    gs = os.path.join(tree, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=map_name, games=1, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="ident_s0_job_"))
    job = {k: v for k, v in jobs[0].items() if k != "_out"}
    import checks.d30_readouts as R
    out = dict(tree=tree, save=save, seat_settings=job["seat_settings"], frames=[])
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
            terms = list(E_.PAY_TERMS)

            def real(x, ndim):                               # (the weapon readouts: the reference's real-game half)
                x = np.asarray(x)
                return x[:, 0] if x.ndim == ndim + 1 and ndim == 2 else (x[0] if x.ndim == ndim + 1 else x)
            try:
                import weapon_readouts as WRD
            except ImportError:
                import lgpg as WRD
            reads = np.zeros(WRD.WS_N, bool)                 # (the readouts' reading columns: which frames are readings)
            reads[[WRD.WS_LIVE, WRD.WS_LIVE_LG, WRD.WS_LIVE_RG]] = True
            reads[WRD.WS_LIVE_T:WRD.WS_LIVE_T + len(E_.INTENTS)] = True

            def split(name, x):                              # (the readouts: the reading columns apart from the rest)
                x = np.ascontiguousarray(x)
                return {name: D.digest(np.ascontiguousarray(x[..., ~reads])), name + ": readings": D.digest(np.ascontiguousarray(x[..., reads]))}

            def step(a):
                o, r, d, info = orig(a)
                k = len(out["frames"])
                st = D.state_digest(env, slow=self.slow, full=(k % 500 == 0))
                for x in LEAVE:
                    st.pop(x, None)
                for x, f_ in BY_ID.items():
                    if x in st and st[x] != D.SKIPPED and getattr(env, x, None) is not None:
                        st[x] = D.digest(f_(getattr(env, x)))
                for nm_, obj_ in (("w", getattr(env, "w", None)), ("teacher", getattr(env, "teacher", None))):
                    if obj_ is None:                         # (the engine's world without the library's handles; its players' bytes)
                        continue
                    wo_ = obj_ if nm_ == "w" else getattr(obj_, "w", None)
                    if nm_ == "w":
                        st["w"] = D.digest(world_view(obj_))
                    elif wo_ is not None and st.get("teacher") != D.SKIPPED:
                        st["teacher"] = D.digest(dict(cls=type(obj_).__name__, **{k_: (world_view(v_) if v_ is wo_ else v_)
                                                                                    for k_, v_ in vars(obj_).items()}))
                    if wo_ is not None:
                        pb_ = player_bytes(wo_)
                        if pb_ is not None:
                            st[nm_ + ": players"] = D.digest(pb_)
                st.pop("seat_settings", None)                # (by name)
                for k_, v_ in env.seat_settings.items():
                    st["seat_settings: " + k_] = D.digest(v_)
                if isinstance(getattr(env, "evd_hist", None), dict):
                    st.pop("evd_hist", None)
                    for k_, v_ in env.evd_hist.items():
                        st["evd_hist: " + k_] = D.digest(v_)
                st.update(split("wsplit", real(env.wsplit, 2)))
                st.update(split("_wsplit_his", real(env._wsplit_his, 1)))
                if getattr(env, "pt", None) is not None:     # (the pay's split a seat, by term)
                    st.pop("pt", None)
                    for j, t_ in enumerate(terms):
                        st["pt: " + t_] = D.digest(np.ascontiguousarray(np.asarray(env.pt)[:, j]))
                if getattr(env, "_ws_pend", None) is not None:
                    st["_ws_pend"] = D.digest([np.asarray(x) for x in env._ws_pend[:2]])
                st.pop("stats", None)
                for sk, sv in env.stats.items():
                    if sk == "wsplit":
                        st.update(split("stats: wsplit", real(sv, 1)))
                    else:
                        st["stats: " + sk] = D.digest(sv)
                if "pay_terms" in env.stats:
                    st.pop("stats: pay_terms")
                    P_ = np.asarray(env.stats["pay_terms"])
                    for j, t_ in enumerate(terms):
                        st["stats: pay_terms: " + t_] = D.digest(np.ascontiguousarray(P_[:, j]))
                inf = dict(info)
                pt = {}
                if "pay_terms" in inf:
                    P_ = np.asarray(inf.pop("pay_terms"))
                    pt = {t_: D.digest(np.ascontiguousarray(P_[:, j])) for j, t_ in enumerate(terms)}
                out["frames"].append(dict(act=D.digest(a), obs={g: D.digest(v) for g, v in o.items()}, pay=D.digest(r), done=D.digest(d),
                                          info=D.digest(inf), terms=pt, state=st))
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


def gone(k):
    """this attribute of the reference's is deleted (named)"""
    if k in DELETED:
        return True
    if k.startswith("seat_settings: ") and k[len("seat_settings: "):] in GONE_NAMES:
        return True
    if k.startswith("stats: ") and k[len("stats: "):] in GONE_STATS:
        return True
    return any(k in ("stats: pay_terms: " + t_, "pt: " + t_) for t_ in GONE_TERMS)


def compare(A, B, same_code=False):
    """(differences [(frame, what)], the keep books' differing frames {name: [first, count]}, counts, attributes only in one tree)"""
    n = min(len(A["frames"]), len(B["frames"]))
    diffs, books, counts, only = [], {}, dict(frames=n, groups=0, attributes=0, terms=0), set()
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        for key in ("act", "pay", "done", "info"):
            if a[key] != b[key]:
                diffs.append((t, key))
        for g in set(a["obs"]) | set(b["obs"]):
            counts["groups"] += 1
            if a["obs"].get(g) != b["obs"].get(g):
                diffs.append((t, "inputs " + g))
        for tm in set(a["terms"]) | set(b["terms"]):
            if tm in GONE_TERMS and tm not in b["terms"]:
                continue
            counts["terms"] += 1
            if a["terms"].get(tm) != b["terms"].get(tm):
                diffs.append((t, "pay term " + tm))
        for k in set(a["state"]) | set(b["state"]):
            if (k in a["state"]) != (k in b["state"]):
                if same_code and k.endswith(": players"):     # (the reference's own library cannot give the players' bytes)
                    continue
                if not (k in a["state"] and gone(k)) and k not in LATER:
                    only.add(("reference" if k in a["state"] else "this tree") + ": " + k)
                continue
            if a["state"][k] == "<skipped>" or b["state"][k] == "<skipped>":
                continue
            counts["attributes"] += 1
            if a["state"][k] != b["state"][k]:
                if k in KEEP_BOOKS:
                    b_ = books.setdefault(k, [t, 0, t])
                    b_[1] += 1
                    b_[2] = t
                else:
                    diffs.append((t, "attribute " + k))
    return diffs, books, counts, sorted(only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", nargs="?")
    ap.add_argument("--maps", default="bloodrun,lostworld")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--work", default=None)
    ap.add_argument("--child", nargs=6, default=None)
    o = ap.parse_args()
    if o.child:
        tree, save, mp, seed, frames, out = o.child
        return child(tree, save, mp, int(seed), int(frames), out)
    main_root = C.setup()
    work = o.work or tempfile.mkdtemp(prefix="ident_s0_")
    os.makedirs(work, exist_ok=True)
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    save = os.path.join(main_root, SAVE_30D)
    runs = []
    t0 = time.time()
    new_lib = os.path.join(main_root, "data", "game", "qsim5.dll")
    for mp in o.maps.split(","):
        for tag, tree, lib in (("ref", os.path.abspath(o.tree), None), ("ref_newlib", os.path.abspath(o.tree), new_lib), ("this", ROOT, None)):
            out = os.path.join(work, "ident_s0_{}_{}.json".format(mp, tag))
            e_ = dict(env_, QLBOT2_QSIM=lib) if lib else env_
            runs.append((mp, tag, out, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", tree, save, mp, str(o.seed),
                                                         str(o.frames), out], cwd=tree, creationflags=NO_WINDOW | BELOW_NORMAL,
                                                        stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, env=e_)))
    for r in runs:
        r[3].wait()
    print("games played ({:.0f} s): exits {}".format(time.time() - t0, [(r[0], r[1], r[3].returncode) for r in runs]), flush=True)
    for mp in o.maps.split(","):
        paths = {r[1]: r[2] for r in runs if r[0] == mp}
        if not all(os.path.exists(p) for p in paths.values()):
            C.check(False, "{}: a game did not finish (logs: {})".format(mp, [p + ".log" for p in paths.values()]))
            continue
        A, A2, B = (json.load(open(paths[k])) for k in ("ref", "ref_newlib", "this"))
        d2, b2, c2, o2 = compare(A, A2, same_code=True)
        f2 = {}
        for t_, what in d2:
            f2.setdefault(what, [t_, 0])[1] += 1
        C.check(c2["frames"] >= o.frames and not f2 and not o2 and not b2,
                "{}: the reference with its own library (qsim.dll) against the reference with this tree's (qsim5.dll): {} frames, {} attribute "
                "hashes, every input, action, pay, done and info: differences {}; attributes one alone has {}".format(
                    mp, c2["frames"], c2["attributes"], f2 or "none", o2 or "none"))
        npl = sum(1 for fa_, fb_ in zip(A2["frames"], B["frames"]) if "w: players" in fa_["state"] and "w: players" in fb_["state"])
        C.check(npl >= o.frames, "{}: the players' whole movement state (the library's bytes) compared on {} frames".format(mp, npl))
        diffs, books, counts, only = compare(A2, B)
        first = {}
        for t_, what in diffs:
            first.setdefault(what, [t_, 0])[1] += 1
        C.check(counts["frames"] >= o.frames and not first,
                "{}: {} frames, {} input-group hashes, {} pay-term hashes, {} attribute hashes compared (actions, pay, done, info every "
                "frame); differences (by name: first frame, frames): {}".format(mp, counts["frames"], counts["groups"], counts["terms"],
                                                                                counts["attributes"], first or "none"))
        C.check(not only, "{}: attributes one tree alone has, beyond the deleted ones {} (and the per-player names {}, the counters {}, "
                "the pay terms {}) and the later stages' {}: {}".format(mp, list(DELETED), list(GONE_NAMES), list(GONE_STATS), list(GONE_TERMS),
                                                                       sorted(LATER), only or "none"))
        late = {k: v for k, v in books.items() if v[0] >= 40 or (k in PER_FRAME and v[2] >= 40)}
        C.check(not late, "{}: the keep books differ only from the first second (before his first once-a-second lock reading in the "
                "reference): the frame's own ({}) on frames under 40 only, the counters from then on: {} (by name: first frame, frames, "
                "last frame)".format(mp, list(PER_FRAME), books or "none"))
        print("{}: seat settings, reference {} | this tree {}".format(mp, A["seat_settings"], B["seat_settings"]), flush=True)
    C.finish()


if __name__ == "__main__":
    main()
