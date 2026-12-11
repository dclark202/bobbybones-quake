"""A run of 3.0c's trainer, made ready (W-045): every check a start needs, then the run folder, then the command to launch.

    python teacher/train/start30.py docs/runs/<run>/run.toml [--dry-run] [--resume]

Called by tools/train30_start.ps1, which launches the command it prints (hidden, on the settings' cores). Refuses (exit 1) when:
the interpreter is not the pinned one; settings/game.toml, settings/train30.toml or the run's file do not load; the run folder
(<runs_dir>/<name>) already holds a policy.pt (nothing is overwritten); the start (the run file's `start`: a folder under the
repository's root holding policy.pt, opt.pt and snapshots/) is not there; a module the trainer imports is missing (the network's
modules are W-039's, in teacher/); the checks' entry point (checks/trainer_entry.py, W-039) is missing; SPEC.md is stale
(tools/spec_writer.py --check). Then, unless --dry-run: the
start's policy.pt, opt.pt, metrics.jsonl and snapshots/ copied into the new run folder. Prints every step, and on its last line
`COMMAND <python> <trainer> <run file>` and `MASK <hex>`. --dry-run prints the same and copies and starts nothing.
--resume: the run folder already holds the run (a run stopped by tools/train30_stop.ps1): nothing is copied and nothing in it is
written; refused when it lacks policy.pt, opt.pt, start.json or checks.json, or when its save and its records do not go together
(settings30.run_clock). The trainer then continues from the run folder's save at the save's run-update."""
import argparse
import importlib.util
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_file")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    o = ap.parse_args()
    bad = []
    import settings
    try:
        settings.check_interpreter()
        S = settings.game()
        print("the game's settings: {} ({} names)".format(S.path, len(list(S.items()))))
    except Exception as e:                                   # noqa: BLE001
        bad.append("the game's settings: {}".format(e))
    import settings30
    a = R = None                                           # (the trainer's settings: read as a.<name>, as the trainer reads them)
    try:
        a = settings30.load()
        print("the trainer's settings: {} ({} names)".format(a.path, len(list(a.items()))))
        R = settings30.run_file(o.run_file, a)
        print("the run's file: {}: run {}, start {}, at most {} updates, until {}; {} schedules".format(
            o.run_file, R["run"]["name"], R["run"]["start"], R["run"]["updates"], R["run"]["until"], len(R["schedules"])))
        for k, v in R.get("settings", {}).items():
            print("  the run's own setting: {} = {!r}".format(k, v))
        for s in R["schedules"]:
            print("  schedule: {name} {from_value} -> {to_value} over updates {from_update} to {to_update}".format(**s))
        if settings30.minutes_to(R["run"]["until"]) < 60:
            bad.append("under 60 minutes to the run's stop time {}".format(R["run"]["until"]))
    except Exception as e:                                   # noqa: BLE001
        bad.append("the trainer's settings or the run's file: {}".format(e))
    mods = set()
    for fn in sorted(os.listdir(HERE)):
        if fn.endswith(".py"):
            src = open(os.path.join(HERE, fn), encoding="utf-8").read()
            mods |= set(re.findall(r"(?m)^\s*import ([a-z_0-9]+)(?: as |$)", src))
            mods |= {m.split(".")[0] for m in re.findall(r"(?m)^\s*from ([a-z_0-9.]+) import", src)}
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    missing = [m for m in sorted(mods) if importlib.util.find_spec(m) is None]
    if missing:
        bad.append("the trainer imports modules this repository does not have: {} (the network's modules: W-039's, in teacher/)".format(
            ", ".join(missing)))
    import subprocess                                        # SPEC.md is what the code and the settings give (tools/spec_writer.py --check)
    sp_ = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "spec_writer.py"), "--check"], cwd=ROOT, capture_output=True,
                         text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print("SPEC.md: {}".format("what the code and the settings give" if sp_.returncode == 0 else "STALE"))
    if sp_.returncode != 0:
        bad.append("SPEC.md is not what the code and the settings give (tools/spec_writer.py --check): {}".format(
            " ".join((sp_.stdout + sp_.stderr).split())[:600]))
    if not os.path.exists(os.path.join(ROOT, "checks", "trainer_entry.py")):
        bad.append("the checks are missing: checks/trainer_entry.py; a run is checked every {} updates".format(
            a.check_every if a is not None else "?"))
    if R is not None:
        run_dir = os.path.normpath(os.path.join(ROOT, a.runs_dir, R["run"]["name"]))
        start = os.path.normpath(R["run"]["start"] if os.path.isabs(R["run"]["start"]) else os.path.join(ROOT, *R["run"]["start"].split("/")))
        print("the run folder: {}".format(run_dir))
        if o.resume:                                         # (a stopped run continued: its own folder is its start)
            need = [os.path.join(run_dir, f) for f in ("policy.pt", "opt.pt", settings30.START_FILE, "checks.json")]
            bad += ["--resume: the run folder has no {}".format(p) for p in need if not os.path.exists(p)]
        elif os.path.exists(os.path.join(run_dir, "policy.pt")):
            bad.append("{} already holds a policy.pt (nothing is overwritten; a stopped run continues with -Resume)".format(run_dir))
        if not o.resume:
            need = [os.path.join(start, f) for f in ("policy.pt", "opt.pt")] + [os.path.join(start, "snapshots")]
            for p in need:
                if not os.path.exists(p):
                    bad.append("the start is missing {}".format(p))
        cj = None
        try:                                                 # (CLAUDE.md rule 21) the control the run is checked against: named and there
            cj = settings30.checks_json(R, ROOT)
            print("the checks: every {} updates and at the end, {} games a map against {} ({})".format(
                a.check_every, cj.get("games", 20), cj["label"], cj["control"]))
        except Exception as e:                               # noqa: BLE001
            bad.append("the checks: {}".format(e))
        if os.path.exists(need[0]):                          # the start's save is 3.0c's network (teacher.torch_policy: the trainer refuses
            try:                                             # any other at its start too)
                import torch
                from teacher import torch_policy as TP
                from teacher.train.save30 import check_config
                ck_ = torch.load(need[0], weights_only=False, map_location="cpu")
                nb_ = [w_ for w_, ok_ in list(check_config(ck_)) + list(TP.check_torch(ck_)) if not ok_]
                print("{}: {} ({})".format("the run folder's save" if o.resume else "the start's save", need[0],
                                           "3.0c's network" if not nb_ else "NOT 3.0c's network"))
                bad += ["the start's save is outside 3.0c's configuration: {}".format(w_) for w_ in nb_]
                m_ = float(ck_.get("minutes", 0.0))          # (the lr warm-up as ppo_prep30 computes it, at the save's minute: the clock goes on from it)
                print("the learning rate at the save's minute {:.2f}: {:.3f} x lr (warm-up from minute {} over {} minutes; full lr from minute "
                      "{:.2f})".format(m_, min(1.0, 0.1 + 0.9 * max(0.0, m_ - a.lr_warm_start) / a.lr_warm), a.lr_warm_start, a.lr_warm,
                                       a.lr_warm_start + a.lr_warm))
                if o.resume:                                 # (its clock: the save's run-updates against the run's records)
                    try:
                        ru_, note_ = settings30.run_clock(settings30.run_updates_done(run_dir), ck_.get("run_updates"))
                        print("resume: the run folder's save has learnt {} run-updates; the trainer continues at run-update {}{}".format(
                            ck_.get("run_updates"), ru_, "; " + note_ if note_ else ""))
                        for s in R["schedules"]:
                            print("  at run-update {} (the next rollout): {} = {!r}".format(ru_, s["name"], settings30.value_at(s, ru_)))
                    except ValueError as e:
                        bad.append("--resume: {}".format(e))
            except Exception as e:                           # noqa: BLE001
                bad.append("the start's save does not load: {}".format(e))
        if os.path.exists(need[0]):                          # (W-045) the turn's opening the start's save holds: its value plays, so the
            bad += save_dials(need[0], a)                    # settings file must name the same (the trainer refuses too, later)
        if not bad and not o.resume:
            files = ["policy.pt", "opt.pt"] + (["metrics.jsonl"] if os.path.exists(os.path.join(start, "metrics.jsonl")) else [])
            snaps = sorted(os.listdir(os.path.join(start, "snapshots")))
            n_rec = settings30.count_records(os.path.join(start, "metrics.jsonl"))
            print("{}copy into the run folder: {} and snapshots/ ({} files: the league) from {}; write checks.json there, and start.json "
                  "(the start brings {} update records: the run's own clock is at run-update 0 before its first rollout)".format(
                      "(dry run, not done) " if o.dry_run else "", ", ".join(files), len(snaps), start, n_rec))
            for s in R["schedules"]:
                print("  at run-update 0 (the first rollout): {} = {!r}".format(s["name"], settings30.value_at(s, 0)))
            if not o.dry_run:
                os.makedirs(os.path.join(run_dir, "snapshots"))
                import json
                json.dump(cj, open(os.path.join(run_dir, "checks.json"), "w", encoding="utf-8"), indent=1)
                for f in files:
                    shutil.copy2(os.path.join(start, f), os.path.join(run_dir, f))
                for f in snaps:
                    shutil.copy2(os.path.join(start, "snapshots", f), os.path.join(run_dir, "snapshots", f))
                settings30.write_start(run_dir, R["run"]["start"], settings30.count_records(os.path.join(run_dir, "metrics.jsonl")))
    for b in bad:
        print("REFUSED: " + b)
    if bad:
        sys.exit(1)
    print("LOG {}".format(os.path.join(run_dir, "trainer.log")))
    print("MASK {}".format(a.trainer_cpu_mask))
    print("COMMAND {} {} {}".format(sys.executable, os.path.join(HERE, "trainer30.py"), os.path.abspath(o.run_file)))


SAVE_DIALS = (("turn_mid_g", "turn_mid30.g"), ("turn_mid_g", "turn_mid_g"))   # (the trainer's resume checks the same; the legs' other
#                                                                                settings are neutral in every save it plays: save30.check_config)


def save_dials(path, a):
    """each blend dial the save holds, printed beside the settings file's value -> the refusals (a value that differs)"""
    import torch
    ck = torch.load(path, weights_only=False, map_location="cpu")
    out = []
    for n, k in SAVE_DIALS:
        v = dict(ck["turn_mid30"]).get("g") if k == "turn_mid30.g" and "turn_mid30" in ck else ck.get(k)
        if v is None:
            continue
        v, s = min(1.0, max(0.0, float(v))), getattr(a, n)
        print("dial {}: the save {} ({}), the settings file {}".format(n, v, k, s))
        if min(1.0, max(0.0, float(s))) != v:
            out.append("the save {} holds {} {} and the settings file names {}: set the settings file to the save's value".format(path, k, v, s))
    return out


if __name__ == "__main__":
    main()
