"""P1's second side and P3 (W-045): the carried trainer, from 3.0c's end, for a given number of updates, in a copy of this repository.

    python run_here.py --from <3.0c's run folder> --out <the proof's folder> --modules <a copy of the first repository's sim/>
                       [--workers 2 --matches 8 --minibatches 4 --updates 2 --seed 7] [--cpu] [--normal]

Everything it writes is under --out: a copy of this repository's game/, settings/ and teacher/ (tree/; its trainer gets the probe's
lines, patch.py), the run folder (runs/<run>: policy.pt, opt.pt, metrics.jsonl and snapshots/ copied from 3.0c's end), the proof's
settings file (settings/train30.toml with the sizes above and runs_dir there), the run's own file, the probe's files, the log.
--modules: the network's modules the trainer imports (head2, belief, attn, ...) are still the first repository's (W-039 builds them
in teacher/); that folder goes last on the path, after this repository's game, so a name both have is this repository's.
The data folder of the game: QLBOT2_DATA, QLBOT2_QSIM in this process's environment (passed on). Starts the trainer hidden (below-normal
priority unless --normal) and returns; its pid in <out>/pid.txt."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import patch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modules", default=None, help="(before the swap only) a folder put last on the path; none: teacher/'s modules")
    ap.add_argument("--coverage", action="append", default=[], help="a folder whose .py files' executed lines are recorded")
    ap.add_argument("--run", default="duel_gru_3_0c")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--updates", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--normal", action="store_true", help="normal priority (P3)")
    ap.add_argument("--probe", action="store_true", help="the probe's lines patched in (P1)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--control", default=os.path.join(REPO, "data", "runs", "start_30d_from_30c", "control_30c_end.pt"),
                    help="the checks' control (the one control: 3.0c's end, converted to list 30d)")
    ap.add_argument("--check-games", type=int, default=1, help="the proof's checks: games a map (a run's: 20)")
    ap.add_argument("--check-minutes", type=float, default=1.0)
    ap.add_argument("--check-maps", default="bloodrun")
    ap.add_argument("--check-every", type=int, default=None, help="the settings' check_every for the proof (none: the file's)")
    ap.add_argument("--feed", default=None, help="(3.0d) a reference probe folder: its recorded turn and pitch steps replace the dice's")
    ap.add_argument("--part-random", type=float, default=0.0, help="(3.0d) the copied save's movement-and-aim part with its last layers drawn "
                    "at this spread (0: the save as it is)")
    ap.add_argument("--run-settings", default=None, help="(3.0d) a TOML fragment: the run file's [settings] and [[schedule]] entries")
    ap.add_argument("--off-30c", action="store_true", help="(d30i, off = equal) every per-player name 3.0d added at its 3.0c value "
                    "(game/settings_30c.py): in the copy's settings/game.toml (every seat) and in the copied start's player block")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        raise SystemExit("{} exists: not started (nothing overwritten)".format(out))
    tree = os.path.join(out, "tree")
    for d in ("game", "settings", "teacher", "checks"):
        shutil.copytree(os.path.join(REPO, d), os.path.join(tree, d), ignore=shutil.ignore_patterns("__pycache__", "proof"))
    shutil.copy2(os.path.join(HERE, "probe.py"), os.path.join(tree, "teacher", "train", "probe.py"))
    if a.probe:
        patch.patch(os.path.join(tree, "teacher", "train", "trainer30.py"))
    if a.off_30c:                                             # (d30i) the copy's game file: every 3.0d name at its 3.0c value
        sys.path.insert(0, os.path.join(REPO, "game"))
        from settings_30c import BEFORE_30D
        gp = os.path.join(tree, "settings", "game.toml")
        gt = open(gp, encoding="utf-8").read()
        for k, v in BEFORE_30D.items():
            gt, n = re.subn(r"(?m)^{}(\s*)= [^#\n]*".format(k), lambda m, k_=k, v_=v: "{}{}= {} ".format(
                k_, m.group(1), ("true" if v_ else "false") if isinstance(v_, bool) else repr(float(v_))), gt)
            assert n == 1, (k, n)
        open(gp, "w", encoding="utf-8", newline="\n").write(gt)
    runs = os.path.join(out, "runs")
    run = os.path.join(runs, a.run)
    os.makedirs(os.path.join(run, "snapshots"))
    for f in ("policy.pt", "opt.pt", "metrics.jsonl"):
        shutil.copy2(os.path.join(a.src, f), os.path.join(run, f))
    for f in sorted(os.listdir(os.path.join(a.src, "snapshots"))):
        shutil.copy2(os.path.join(a.src, "snapshots", f), os.path.join(run, "snapshots", f))
    if a.part_random:                                         # (3.0d) the copied save given the movement-and-aim part with non-zero weights
        sys.path.insert(0, REPO)
        import torch
        from teacher.train import move_aim as MA
        ck = torch.load(os.path.join(run, "policy.pt"), weights_only=False, map_location="cpu")
        part = MA.MoveAim()
        g = torch.Generator().manual_seed(59)
        with torch.no_grad():
            for hd in (part.keys, part.aim, part.fire):
                hd[2].weight.copy_(torch.randn(hd[2].weight.shape, generator=g) * a.part_random)
                hd[2].bias.copy_(torch.randn(hd[2].bias.shape, generator=g) * a.part_random)
        ck["model"].update({"move_aim." + k: v for k, v in part.state_dict().items()})
        ck["move_aim"] = part.config()
        torch.save(ck, os.path.join(run, "policy.pt"))
    if a.off_30c:                                             # (d30i) the copied start's player block: its 3.0d names at their 3.0c values
        sys.path.insert(0, REPO)
        import torch
        sys.path.insert(0, os.path.join(REPO, "game"))
        from settings_30c import BEFORE_30D
        ck = torch.load(os.path.join(run, "policy.pt"), weights_only=False, map_location="cpu")
        if ck.get("player") is not None:
            ck["player"] = dict(ck["player"], **BEFORE_30D)
            torch.save(ck, os.path.join(run, "policy.pt"))
    with open(os.path.join(run, "start.json"), "w", encoding="utf-8") as fh_:   # (what start30.py writes at a start: the records the
        json.dump(dict(start=os.path.abspath(a.src), records=sum(1 for x_ in open(os.path.join(run, "metrics.jsonl"), encoding="utf-8")
                                                                 if x_.strip())), fh_, indent=1)   # start brought, the run's clock's zero)
    st = open(os.path.join(tree, "settings", "train30.toml"), encoding="utf-8").read()
    for k, v in (("workers", a.workers), ("matches", a.matches), ("minibatches", a.minibatches), ("seed", a.seed),
                 ("runs_dir", json.dumps(runs.replace("\\", "/")))) + ((("check_every", a.check_every),) if a.check_every else ()):
        st, n = re.subn(r"(?m)^{}(\s*)= [^#\n]*".format(k), lambda m: "{}{}= {} ".format(k, m.group(1), v), st)
        assert n == 1, (k, n)
    open(os.path.join(tree, "settings", "train30.toml"), "w", encoding="utf-8", newline="\n").write(st)
    rf = os.path.join(out, "run.toml")
    open(rf, "w", encoding="utf-8", newline="\n").write(
        '[run]\nname = "{}"\nstart = "3.0c\'s end (policy.pt at update 146)"\nupdates = {}\nuntil = "2099-01-01 00:00"\n'.format(a.run, a.updates)
        + '\n[checks]\ncontrol = {}\nlabel = "{}"\ngames = {}\nminutes = {}\nprocs = 1\nmaps = ["{}"]\n'.format(
            json.dumps(os.path.abspath(a.control).replace("\\", "/")), os.path.splitext(os.path.basename(a.control))[0], a.check_games,
            a.check_minutes, a.check_maps))
    if a.run_settings:
        with open(rf, "a", encoding="utf-8", newline="\n") as fh_:
            fh_.write("\n" + open(a.run_settings, encoding="utf-8").read())
    sys.path.insert(0, os.path.join(REPO, "teacher", "train"))
    sys.path.insert(0, REPO)
    import settings30
    cj = settings30.checks_json(settings30.run_file(rf, settings30.load(os.path.join(tree, "settings", "train30.toml"))), REPO)
    json.dump(cj, open(os.path.join(run, "checks.json"), "w", encoding="utf-8"), indent=1)     # (what start30.py writes at a start)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if a.cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    if a.feed:
        env["QLBOT2_FEED"] = os.path.abspath(a.feed)
    job = dict(trainer_dir=os.path.join(tree, "teacher", "train"), module="trainer30", call_main=[rf, os.path.join(tree, "settings", "train30.toml")],
               argv=[], out=out, coverage=[os.path.abspath(c) for c in a.coverage], paths=[], paths_last=[os.path.abspath(a.modules)] if a.modules else [])
    json.dump(job, open(os.path.join(out, "job.json"), "w"), indent=1)
    log = open(os.path.join(out, "trainer.log"), "ab")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | (0 if a.normal else getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    p = subprocess.Popen([a.python, os.path.join(HERE, "driver.py"), os.path.join(out, "job.json")], cwd=tree, env=env,
                         stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    open(os.path.join(out, "pid.txt"), "w").write(str(p.pid))
    print("started pid {}".format(p.pid))


if __name__ == "__main__":
    main()
