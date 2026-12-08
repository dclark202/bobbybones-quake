"""P1's first side (W-045): the first repository's trainer, as 3.0c ran it, from 3.0c's end, for a given number of updates.

    python run_ref.py --tree <a copy of the first repository at 47f2017> --from <3.0c's run folder> --cmd <3.0c's train.cmd>
                      --out <the proof's folder> [--workers 2 --matches 8 --minibatches 4 --updates 2] [--cpu]

Everything it writes is under --tree (the run folder: <tree>/data/sim_runs/<run>, the league table) and --out (the probe's files,
the coverage, the log). The run folder is made new from 3.0c's end (policy.pt, opt.pt, live.json, live_settings.env, metrics.jsonl,
snapshots/: copies); it refuses a run folder that exists. The trainer's copy in the tree gets the probe's lines (patch.py). It starts
the trainer (hidden, below-normal priority) and returns; the trainer's own log is <out>/trainer.log, its pid in <out>/pid.txt."""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmd30c  # noqa: E402
import patch  # noqa: E402


def live_trainer_names(trainer_py):
    """the trainer's own live names (its module-level LIVE_TRAINER tuples, read from its source; the rest of live.json is the simulator's)"""
    import ast
    names = set()
    for node in ast.parse(open(trainer_py, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LIVE_TRAINER" for t in node.targets):
            names |= {c.value for c in ast.walk(node.value) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    return names


ARG_OF = {"TURN_MID_G": "--turn-mid-g", "DEAD_TOK_FADE": "--dead-tok-fade", "DMG_TAKEN_W": "--dmg-taken-w", "DMG_REWARD": "--dmg-reward"}


def played_end(env, argv, src, trainer_py, out):
    """(P1d) the environment and arguments at 3.0c's end values from frame 0; the record of what was set: <out>/played_end.json"""
    live = json.load(open(os.path.join(src, "live.json"), encoding="utf-8"))
    lt = live_trainer_names(trainer_py)
    env, argv, rec = dict(env), list(argv), dict(env={}, args={}, trainer_cells={}, live_settings={})
    for k, v in live.items():
        if k in ARG_OF:
            argv = cmd30c.set_arg(argv, ARG_OF[k], v)
            rec["args"][ARG_OF[k]] = v
        elif k in lt:
            rec["trainer_cells"][k] = v                       # (no argument: the live file sets the cell before the first rollout)
        else:
            rec["env"][k] = [env.get(k), str(v)]
            env[k] = str(v)
    for ln in open(os.path.join(src, "live_settings.env"), encoding="utf-8").read().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#") and "=" in ln:
            k, v = (x.strip() for x in ln.split("=", 1))
            rec["live_settings"][k] = [env.get(k), v]
            env[k] = v
    os.makedirs(out, exist_ok=True)
    json.dump(rec, open(os.path.join(out, "played_end.json"), "w"), indent=1)
    return env, argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="duel_gru_3_0c")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--updates", type=int, default=2)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="the trainer's --seed (its torch and numpy streams; the simulators are seeded as always)")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--played-end", action="store_true",
                    help="3.0c's END values from the first frame (P1d): every simulator name of the run's final live.json and "
                         "live_settings.env set in the environment (as the trainer's live read writes them, str(value)), and the "
                         "trainer's own live names that are arguments (--turn-mid-g, --dead-tok-fade) given at their end values; the live "
                         "file then changes no simulator value, and its trainer cells are set before the first rollout's first action")
    a = ap.parse_args()
    tree = os.path.abspath(a.tree)
    run = os.path.join(tree, "data", "sim_runs", a.run)
    names = ["policy.pt", "opt.pt", "live.json", "live_settings.env", "metrics.jsonl"]
    snaps = sorted(os.listdir(os.path.join(a.src, "snapshots")))
    if os.path.exists(run):                                  # (a run folder is used again only if it still is 3.0c's end, untouched)
        same = sorted(os.listdir(run)) == sorted(names + ["snapshots"]) and sorted(os.listdir(os.path.join(run, "snapshots"))) == snaps
        for f in names + [os.path.join("snapshots", s_) for s_ in snaps] if same else ():
            s1, s2 = os.stat(os.path.join(a.src, f)), os.stat(os.path.join(run, f))
            same = same and s1.st_size == s2.st_size and int(s1.st_mtime) == int(s2.st_mtime)
        if not same:
            raise SystemExit("{} exists and is not 3.0c's end untouched: not started (nothing overwritten)".format(run))
        print("the run folder {} is 3.0c's end, untouched: used".format(run))
    else:
        os.makedirs(os.path.join(run, "snapshots"))
        for f in names:
            shutil.copy2(os.path.join(a.src, f), os.path.join(run, f))
        for f in snaps:
            shutil.copy2(os.path.join(a.src, "snapshots", f), os.path.join(run, "snapshots", f))
    tp = os.path.join(tree, "sim", "train_duel_rnn.py")
    patch.patch(tp)
    env, argv = cmd30c.read(a.cmd, tree, base_env={k: v for k, v in os.environ.items()})
    for k, v in (("--workers", a.workers), ("--matches", a.matches), ("--minibatches", a.minibatches), ("--max-updates", a.updates),
                 ("--minutes", 100000), ("--seed", a.seed), ("--run", a.run), ("--league-table", os.path.join(tree, "data", "sim_runs", "league_table_w045.json"))):
        argv = cmd30c.set_arg(argv, k, v)
    if a.played_end:
        env, argv = played_end(env, argv, a.src, tp, out=os.path.abspath(a.out))
    env.update(QLBOT_ROOT=tree, PYTHONDONTWRITEBYTECODE="1")
    if a.cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    job = dict(trainer_dir=os.path.join(tree, "sim"), module="train_duel_rnn", argv=argv, out=out,
               coverage=[os.path.join(tree, "sim"), os.path.join(tree, "tools")] if a.coverage else [], paths=[])
    json.dump(job, open(os.path.join(out, "job.json"), "w"), indent=1)
    json.dump({k: env[k] for k in sorted(env) if k not in os.environ or os.environ[k] != env[k]}, open(os.path.join(out, "env_set.json"), "w"), indent=1)
    log = open(os.path.join(out, "trainer.log"), "ab")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    p = subprocess.Popen([a.python, os.path.join(HERE, "driver.py"), os.path.join(out, "job.json")], cwd=tree, env=env,
                         stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    open(os.path.join(out, "pid.txt"), "w").write(str(p.pid))
    print("started pid {}: {} {}".format(p.pid, a.python, " ".join(argv)))


if __name__ == "__main__":
    main()
