"""(3.0f S2; CLAUDE.md rule 20) "Off = identical" and "on changes nothing in the game" for the counterfactual labels (AIM_LABEL).
Feeds the decision: may the labels go into 3.0f's game: with the name false (every save made before 3.0f) is the game the commit before's
to the bit, and with it true are the game's states, actions, pay, inputs and random streams the same to the bit as with it false?

    python -m tests.f30.test_cf_identical <reference tree at the commit before> [--maps bloodrun,toxicity] [--frames 2000]

Each game: 3.0d's end playing itself through the checks' set-up (tests/f30/cf_drive.py, copied into the reference tree for the run), one
seeded game a map in a process of its own, below normal, no window. Three games a map: the reference tree (the name unknown there); this
tree with the name false; this tree with it true. Every frame: every input group, the actions drawn, the pay, the done flags, the info,
each hashed; every attribute of the game hashed every tenth frame and on the last (tests/replay/common.py state_digest; its random
streams with it).
  off: everything equal; the attributes, per-seat names and stats only this tree has listed, not compared (3.0d-rr's stage C adds NO_LG,
       wsplit_rr, wsplit_side and the fight readouts' attributes after 58aae55; tests/rr/test_identical_rr.py proves those; ex_3.0_2 adds
       DMG_W, UNOWNED_IN_PAY, the brain's next-appearance answer (bn_*), the fight readouts' blind rockets and sightings (_fr_*), the
       stats ex302_cols, and widens the weapon rows' added columns (wrows_add, wrows_known) and the fight readouts (wsplit_rr, _fr_his):
       those are compared on the reference's own columns, the new ones tested by tests/ex302; ex_3.0_3 adds RAIL_FAR_PAY, the rockets'
       clocks (rk_*), their bursts in the frame's damage book and the stats ex303_cols, and 13 more added columns: tests/ex303).
  on:  every lesson judging every weapon it can, the rockets with them (LESSONS): everything equal but the labels' own attributes (LABEL_ATTRS), which must be there (else nothing was worked out)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

LABEL_ATTRS = ("cf", "_cf_on_now", "_cf_kept", "_cf_s0", "_cf_enemy", "_cf_clear_now", "_ck_pre",   # (3.0g-nc: the click label's two)
               "cf_lesson_w", "_rw_now", "stats: ex303_rl")   # (ex_3.0_3: which weapons each lesson judges; the rockets' rows; their readouts)
LESSONS = (("rl", "rg", "mg", "sg", "hmg", "g"), ("rl", "rg", "sg"), ("rl", "rg"))   # (aim, fire now or wait, out of sight)
LEAVE = ("events_kept", "item_rows", "_pvs_key", "_sm_facts_held")              # (held by identity, not by value: their hash differs between any two games, as
#                                                             tests/e30/test_identical_30e.py leaves them)
UNASKED = ("fg_F", "cmb_cok", "cmb_crt", "cmb_clk", "cmb_citem", "legs_x", "stats: brain_read", "_en_row_cache")   # (W-230: the checks' player
#                                                             no longer asks the game's fight options or his legs' inputs where nothing reads them: a
#                                                             tree before that merge (12-22) holds them, the ways it looked up for them and a counter of
#                                                             who read the brain; no input or action does)
BY_ID = {                                                    # (caches keyed by an object's identity: hashed by their values, as 3.0e's test)
    "_en_ways_tables": lambda d: list(d.values()),
    "_en_row_cache": lambda d: [(k[1], v) for k, v in d.items()],
    "_en_way": lambda d: dict(slot=d["slot"], place=d["place"], seat=d["seat"], ext=list(d["ext"].values())),
}


def ref_added(ref):
    """(ex_3.0_3) how many added weapon-row columns the reference tree's tables have: 3 before ex_3.0_2, 20 (its 17 with them) before
    ex_3.0_3, None (all of this tree's) from ex_3.0_3 on; read from its game/weapon_rows.py"""
    with open(os.path.join(ref, "game", "weapon_rows.py"), encoding="utf-8") as fh:
        s = fh.read()
    return None if "EX303_COLS" in s else (20 if "EX302_COLS" in s else 3)


def old_cols(name, v, where, n_add):
    """(ex_3.0_2, ex_3.0_3) a table widened since the reference tree, cut to that tree's columns (the new ones come after them): the weapon
    rows' n_add added columns (ref_added) and their known flags (WIDTH + n_add), before ex_3.0_2 the fight readouts' columns up to
    FR_RL_BLIND; any other as it is. The new columns themselves are tests/ex302's and tests/ex303's (their scenes), not here"""
    if n_add is None:
        return v
    import numpy as np
    try:
        import weapon_rows as WR
        import fight_readouts as FR
    except ImportError:
        return v
    if not hasattr(WR, "EX302_COLS"):
        return v
    cut = {("attr", "wrows_add"): n_add, ("attr", "wrows_known"): WR.WIDTH + n_add}
    if n_add == 3:
        cut.update({("attr", "wsplit_rr"): FR.FR_RL_BLIND, ("attr", "_fr_his"): FR.FR_RL_BLIND, ("stats", "wsplit_rr"): FR.FR_RL_BLIND})
    cut = cut.get((where, name))
    if cut is None or not isinstance(v, np.ndarray):
        return v
    return np.ascontiguousarray(v[..., :cut])


def child(tree, map_name, seed, frames, out_path, mode, n_add):
    sys.path.insert(0, os.path.join(tree, "game"))
    sys.path.insert(0, os.path.join(tree, "tests", "f30"))
    sys.path.insert(0, tree)
    sys.dont_write_bytecode = True
    import importlib.util
    spec = importlib.util.spec_from_file_location("_digest", os.path.join(ROOT, "tests", "replay", "common.py"))
    Dg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Dg)
    import cf_drive
    G = cf_drive.CFGame(cf_drive.main_data(), map_name, seed, labels={"ref": None, "off": False, "on": True}[mode])
    env = G.env
    if mode == "on":                                         # (ex_3.0_3: every weapon each lesson can judge, the rockets' with them)
        env.set_lessons(*LESSONS)
    slow = set()
    rows = []
    for t in range(frames):
        r, info, a = G.step()
        groups = {k: Dg.digest(v) for k, v in sorted(G.groups.items())}
        st = Dg.state_digest(env, slow=slow, full=(t % 100 == 0)) if (t % 10 == 0 or t == frames - 1) else {}   # (every 10th frame and the last)
        for x in LEAVE:
            st.pop(x, None)
        for x, f_ in BY_ID.items():
            if x in st and st[x] != Dg.SKIPPED and getattr(env, x, None) is not None:
                st[x] = Dg.digest(f_(getattr(env, x)))
        if st and isinstance(getattr(env, "seat_settings", None), dict):   # (by name, without this tree's AIM_LABEL: a name one tree alone
            st.pop("seat_settings", None)                                 # has, as 3.0d-rr's NO_LG, is listed, not compared; as
            for k_, v_ in env.seat_settings.items():                      # tests/rr/test_identical_rr.py)
                if k_ != "AIM_LABEL":
                    st["seat_settings: " + k_] = Dg.digest(v_)
        if st and isinstance(getattr(env, "stats", None), dict):          # (the stats by name: a later stage's own, as the fight readouts'
            st.pop("stats", None)                                         # wsplit_rr and wsplit_side, listed, not compared)
            for sk, sv in env.stats.items():
                st["stats: " + sk] = Dg.digest(old_cols(sk, sv, "stats", n_add))
        if st:                                                            # (ex_3.0_2: the widened tables by the reference's own columns)
            for x in ("wrows_add", "wrows_known", "wsplit_rr", "_fr_his"):
                if x in st and st[x] != Dg.SKIPPED and getattr(env, x, None) is not None:
                    st[x] = Dg.digest(old_cols(x, getattr(env, x), "attr", n_add))
        rows.append(dict(groups=groups, act=Dg.digest(a), pay=Dg.digest(r), done=Dg.digest(G.prev_done), info=Dg.digest(info), state=st))
    with open(out_path, "w") as fh:
        json.dump(rows, fh)


def compare(a, b, skip=()):
    """[(frame, what)] the first differences; the attributes only one side has"""
    bad, only = [], set()
    for t, (x, y) in enumerate(zip(a, b)):
        for k in ("groups", "act", "pay", "done", "info"):
            if x[k] != y[k]:
                bad.append((t, k))
        for k in set(x["state"]) | set(y["state"]):
            if k in skip:
                continue
            if k not in x["state"] or k not in y["state"]:
                only.add(k)
                continue
            if "<skipped>" in (x["state"][k], y["state"][k]):    # (a slow attribute, hashed on the full digests only: which are slow
                continue                                         # is by the clock, so two processes may differ on one near 5 ms)
            if x["state"][k] != y["state"][k]:
                bad.append((t, "state." + k))
        if len(bad) > 20:
            break
    return bad, sorted(only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--maps", default="bloodrun,toxicity")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--child", nargs=4)
    a = ap.parse_args()
    C.setup()
    if a.child:
        tree, mp, mode, out = a.child
        child(tree, mp, a.seed, a.frames, out, mode, ref_added(a.ref))
        return
    os.makedirs(os.path.join(a.ref, "tests", "f30"), exist_ok=True)
    shutil.copy(os.path.join(HERE, "cf_drive.py"), os.path.join(a.ref, "tests", "f30", "cf_drive.py"))
    work = tempfile.mkdtemp(prefix="cf_ident_")
    for mp in a.maps.split(","):
        out = {}
        for mode, tree in (("ref", a.ref), ("off", ROOT), ("on", ROOT)):
            out[mode] = os.path.join(work, "{}_{}.json".format(mp, mode))
            p = subprocess.run([sys.executable, "-m", "tests.f30.test_cf_identical", a.ref, "--frames", str(a.frames), "--seed",
                                str(a.seed), "--child", tree, mp, mode, out[mode]], cwd=ROOT, creationflags=C.child_flags(),
                               capture_output=True, text=True)
            if p.returncode != 0:
                print(p.stdout[-2000:], p.stderr[-4000:])
                C.check(False, "{} {}: the game ran".format(mp, mode))
        R = {m: json.load(open(out[m])) for m in out}
        bad, only = compare(R["ref"], R["off"], skip=LEAVE + UNASKED)
        C.check(not bad, "off = identical, {}, {} frames: every input group, action, pay, done flag, info and attribute equal to the commit "
                "before's{}".format(mp, len(R["off"]), "" if not bad else ": " + str(bad[:8])))
        print("      attributes only one tree has (off):", only)
        bad, only = compare(R["off"], R["on"], skip=LABEL_ATTRS + LEAVE)
        C.check(not bad, "on changes nothing, {}, {} frames: every input group, action, pay, done flag, info and attribute but the labels' "
                "own equal to the name off, the random streams with them{}".format(mp, len(R["on"]), "" if not bad else ": " + str(bad[:8])))
        print("      attributes only one game has (on against off):", only)
        C.check("cf" in R["on"][-1]["state"] and R["on"][-1]["state"]["cf"] != R["off"][-1]["state"].get("cf"),
                "on, {}: the labels were worked out (their state differs from the name off's)".format(mp))
    C.finish()


if __name__ == "__main__":
    main()
