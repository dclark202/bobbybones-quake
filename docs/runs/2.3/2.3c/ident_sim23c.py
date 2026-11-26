"""2.3c build: the simulator's new switches off = the tree before them; NEAR23 on with no row chosen = off. Fixed-seed replays (2.3b's ident_23b.py play
pattern, 2.2c's ident_sim.py cmp): every input by name, the pay, round ends, targets, stacks, places, frame by frame.
  off   this tree with both switches unset = the tree before them (a git archive of 1be56f1 with sim/qsim.dll copied in)
  on    this tree with EASY_LOG=1 STUCK_LOG=1 = this tree with both unset (and the counters did count)
2.2e's command's settings (train.cmd + aim2_env.cmd), as 2.3b's proof; random actions; each replay in its own hidden process.
    CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3c/measure/ident_23c.py <old tree> <out folder>"""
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
CMD = os.path.join(ROOT, "docs", "runs", "2.2", "2.2e", "train.cmd")
IS = os.path.join(ROOT, "docs", "runs", "2.2", "2.2c", "ident_sim.py")
DATA = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ON = ["NEAR23=1"]


def cmd_env(path, root):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", root).replace("%~dp0..\\..\\..\\..", root)
    return out


def play(a):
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
    env.round_t[:] = 1e9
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
    cnt = {k: float(np.asarray(env.stats[k]).sum()) for k in ("ez_pass", "ez_pick", "ez_big", "ez_dmg", "st_stuck", "st_tele") if k in env.stats}
    if "ez_pass" in env.stats:
        cnt["passes (variant 0.5 s, known)"] = float(env.stats["ez_pass"][2, :, :, 0].sum())
        cnt["stuck frames"] = float(env.stats["st_stuck"][2:4].sum())
    print("wrote {}: {} frames, {} seats, {} inputs; round ends {}; counters {}".format(
        a.out, a.frames, env.n, len(names), int(np.stack(rec["don"]).sum()), json.dumps(cnt)))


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
    cases = (("off: every 2.3c switch unset (NEAR23, PICK23, WAY23), 2.2e's settings, against the tree before (1be56f1)", "bloodrun", 1200, old, [], ROOT, []),
             ("off: every 2.3c switch unset, against the tree before", "aerowalk", 1200, old, [], ROOT, []),
             ("off: every 2.3c switch unset, AUTO_HOP=0, against the tree before", "toxicity", 1200, old, ["AUTO_HOP=0"], ROOT, ["AUTO_HOP=0"]),
             ("NEAR23=1 with no row ever chosen (the actions' targets 0 .. 16) = unset (this tree): the rows change nothing until chosen",
              "campgrounds", 1600, ROOT, [], ROOT, ON),
             ("NEAR23=1 with no row chosen = unset, Furious Heights (JUMP_OPEN's field)", "furiousheights", 1600, ROOT, [], ROOT, ON))
    bad = 0
    for k_, (nm_, mp_, fr_, to_, so_, tn_, sn_) in enumerate(cases):
        files = []
        for j_, (tr_, set_) in enumerate(((to_, so_), (tn_, sn_))):
            f_ = os.path.join(out, "case{}_{}.npz".format(k_, ("a", "b")[j_]))
            r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "play", tr_, f_, "--map", mp_, "--frames", str(fr_), "--seed", str(61 + k_)]
                                + [x_ for s_ in set_ for x_ in ("--set", s_)], capture_output=True, text=True, creationflags=NOWIN)
            if r_.returncode != 0:
                print("play FAILED ({}): {}".format(tr_, (r_.stdout + r_.stderr)[-2500:]))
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
