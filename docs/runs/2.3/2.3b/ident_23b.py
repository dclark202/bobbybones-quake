"""2.3b: the simulator's new switch (RACE_B, the races of 2.3b: the clock pay, the reference times, the held take-off value, the new courses and
loadouts) off = the tree before it, to the bit; RACE_B=1 at share 0 (RACE_P 0, with RACE_A and AUTO_HOP=1, KEY_RATE 8: 2.2e's physics) = the tree before
it with RACE unset; 2.3a's races (RACE=1, RACE_B unset) at share 0 and RUNNING at share 0.3 on 2.3a's own course list (RACE_LEGS = the old tree's file)
= the tree before it with the same settings (2.3a's code path unchanged); and the races' log on = off with 2.3b's races running (RACE_LOG reads only).
Fixed-seed replays (2.2c's ident_sim.py's cmp; 2.3a's ident_23a.py's play): every round ends at the first step, as the trainer's workers start them, so
the round draws run on every match; every input by name, pay, round ends, targets, stacks, places. 2.2e's command's settings (its rail drill on at 0.10 in
both trees: the drill's code path beside the race's). Each replay in its own process (hidden).
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3b/ident_23b.py <old tree> <out folder>
<old tree>: the tree before the build (git archive of 74991d0 with sim/qsim.dll copied in)."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
CMD = os.path.join(ROOT, "docs", "runs", "2.2", "2.2e", "train.cmd")          # (2.2e's command: the run before)
IS = os.path.join(ROOT, "docs", "runs", "2.2", "2.2c", "ident_sim.py")
DATA = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ON0 = ["RACE=1", "RACE_P=0", "RACE_OWN=0", "AUTO_HOP=1"]


def cmd_env(path, root):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", root).replace("%~dp0..\\..\\..\\..", root)
    return out


def play(a):
    """one replay: the tree's simulator under the command's settings (+ --set), random actions from a fixed seed"""
    ev = cmd_env(CMD, os.environ.get("QLBOT_ROOT") or ROOT)
    ev.update(cmd_env(os.path.join(os.path.dirname(CMD), "aim2_env.cmd"), os.environ.get("QLBOT_ROOT") or ROOT))
    for kv in a.set or ():
        k, v = kv.split("=", 1)
        ev[k] = v
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(a.tree, "sim"))
    import importlib
    E = importlib.import_module("duel_env_ffa")
    assert os.path.normcase(os.path.dirname(os.path.abspath(E.__file__))) == os.path.normcase(os.path.join(os.path.abspath(a.tree), "sim")), E.__file__
    names = [(r["group"], r["input"]) for r in csv.DictReader(open(os.path.join(a.tree, "docs", "INPUTS.csv"), encoding="utf-8"))]
    nav_ = os.path.join(DATA, "maps", "nav_{}_sim.json".format(a.map))
    env = E.DuelEnv(os.path.join(DATA, "maps", a.map + ".bsp"), n_matches=8, seed=a.seed, loadout="all", nav=nav_ if os.path.exists(nav_) else None)
    env.kind_p = (1.0, 0.0, 0.0, 0.0)
    env.round_t[:] = 1e9                                     # (as the trainer's workers: every round starts anew at the first step)
    rng = np.random.default_rng(a.seed + 1)
    o = env.observe()
    assert o.shape[1] == len(names), (o.shape, len(names))
    rec = {k: [] for k in ("obs", "rew", "don", "intent", "hp", "armor", "pos", "frags")}
    for t in range(a.frames):
        act = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
        act[:, 5] = rng.random(env.n) < 0.5
        col = 3 + 4 * int(t % 8 == 0) + np.zeros(env.n, np.int64)
        act = np.concatenate([act, col[:, None]], 1)
        o, r, d, info = env.step(act)
        rec["obs"].append(np.asarray(o, np.float32).copy())
        rec["rew"].append(np.asarray(r, np.float32).copy())
        rec["don"].append(np.asarray(d, bool).copy())
        rec["intent"].append(np.asarray(env.intent[:env.n]).copy())
        rec["hp"].append(np.asarray(env.hp[:env.n], np.float32).copy())
        rec["armor"].append(np.asarray(env.armor[:env.n], np.float32).copy())
        rec["pos"].append(np.asarray(env.state[:env.n, :3], np.float32).copy())
        rec["frags"].append(np.asarray(env.frags_r[:env.n], np.float32).copy())
    np.savez_compressed(a.out, names=np.array(["{}|{}".format(g, n) for g, n in names]), **{k: np.stack(v) for k, v in rec.items()})
    dr_ = env.stats.get("rdrill")
    print("wrote {}: {} frames, {} seats, {} inputs; round ends {}; drills begun {}; races begun {}".format(
        a.out, a.frames, env.n, len(names), int(np.stack(rec["don"]).sum()), int(dr_[0]) if dr_ is not None else None,
        int(env.stats["race"][0]) if "race" in env.stats else None))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "play":
        ap = argparse.ArgumentParser()
        ap.add_argument("tree")
        ap.add_argument("out")
        ap.add_argument("--map", default="bloodrun")
        ap.add_argument("--seed", type=int, default=11)
        ap.add_argument("--frames", type=int, default=800)
        ap.add_argument("--set", action="append")
        play(ap.parse_args(sys.argv[2:]))
        return
    old, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    old_legs = os.path.join(old, "sim", "race_legs.json")
    B0 = ["RACE=1", "RACE_B=1", "RACE_A=1", "RACE_P=0", "RACE_OWN=0", "AUTO_HOP=1", "KEY_RATE=8"]
    A3 = ["RACE=1", "RACE_P=0.3", "RACE_OWN=0", "AUTO_HOP=0", "RACE_LEGS=" + old_legs]
    BL = ["RACE=1", "RACE_B=1", "RACE_A=0.9", "RACE_P=0.3", "RACE_OWN=0", "AUTO_HOP=0", "KEY_RATE=12", "RACE_LOG_DIR=" + os.path.join(out, "races_log")]
    cases = (("off: RACE_B unset (RACE unset), 2.2e's settings", "bloodrun", 800, old, [], ROOT, []),
             ("off: RACE_B unset (RACE unset), 2.2e's settings", "campgrounds", 1200, old, [], ROOT, []),
             ("on, share 0: RACE=1 RACE_B=1 RACE_A=1 RACE_P=0 AUTO_HOP=1 KEY_RATE=8 against the old tree with RACE unset", "campgrounds", 1200, old, [], ROOT, B0),
             ("on, share 0: RACE=1 RACE_B=1 RACE_A=1 RACE_P=0 AUTO_HOP=1 KEY_RATE=8 against the old tree with RACE unset", "aerowalk", 1200, old, [], ROOT, B0),
             ("2.3a's races RUNNING (RACE=1 RACE_P=0.3, RACE_B unset, 2.3a's course list) in both trees", "hektik", 1200, old, A3, ROOT, A3),
             ("2.3b's races RUNNING (RACE_B=1 RACE_P=0.3 KEY_RATE=12): the log off against on (this tree)", "campgrounds", 1600, ROOT, BL + ["RACE_LOG=0"], ROOT,
              BL + ["RACE_LOG=1"]))
    bad = 0
    for k_, (nm_, mp_, fr_, to_, so_, tn_, sn_) in enumerate(cases):
        files = []
        for j_, (tr_, set_) in enumerate(((to_, so_), (tn_, sn_))):
            f_ = os.path.join(out, "case{}_{}.npz".format(k_, ("a", "b")[j_]))
            env_ = dict(os.environ)
            r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "play", tr_, f_, "--map", mp_, "--frames", str(fr_), "--seed", str(41 + k_)]
                                + [x_ for s_ in set_ for x_ in ("--set", s_)], capture_output=True, text=True, creationflags=NOWIN, env=env_)
            if r_.returncode != 0:
                print("play FAILED ({}): {}".format(tr_, (r_.stdout + r_.stderr)[-1500:]))
                bad += 1
            else:
                print("   " + r_.stdout.strip().splitlines()[-1])
            files.append(f_)
        r_ = subprocess.run([sys.executable, IS, "cmp"] + files, capture_output=True, text=True, creationflags=NOWIN)
        print("case {}: {} | {} {} frames x 16 seats".format(k_, nm_, mp_, fr_))
        print("   " + (r_.stdout + r_.stderr).strip().replace("\n", "\n   "), flush=True)
        bad += r_.returncode != 0
    print("ALL IDENTICAL" if not bad else "FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
