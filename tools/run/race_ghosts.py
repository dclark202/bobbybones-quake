"""2.3a: the races' ghost table and the fixed-legs readout (docs/runs/2.3/2.3a/CARD.md changes 4 and 8, "Checks and readouts").

    measure <policy.pt> --tag u10 --dir <out dir> [--maps ...] [--games 32] [--minutes 2.5] [--batch 5] [--set NAME=V ...]
        the save races every leg of every map's fixed list and the readout legs, RACE_REPS (2) times each, alone (both seats the save, every match a
        race: tools/duel_eval.py with BRANCH_HOOK=race_hook, RACE=1 RACE_FIX=1), one hidden process a map, at the lowest priority, <batch> maps at once;
        each run's start (speed, view, stack, weapons) drawn from the leg's own seed, so saves compare. Writes <dir>/race_<tag>.json (per map: every
        leg's times, null where he did not finish; the readout) and prints the readout line
    walker --out <table.json>
        the first table: one "save", the walker (his time from the walking map at 320 units a second; null where the walker has no way)
    merge --table <table.json> --add <race_tag.json> --name <tag>
        the save's times appended to the table (written to a new file, then moved over the old: the simulators read it whole or not at all)
    readout <race_tag.json>
        the readout line again
The readout (with every check): by map, the median time of his finished legs against the walker's on the same legs, and the share finished; Aerowalk's
lightning gun to red armor made (of its runs; the walker has no way there); Campgrounds' bridge to the railgun made (in under half the walker's
time: the jump, not the walk round); the high legs made, by rocket (his own rocket's splash on the way), by plasma, by neither; health and armor
spent a finished leg."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MAPS = ["bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure"]
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IDLE = 0x40                                                   # IDLE_PRIORITY_CLASS: never ahead of the trainer or the checks
PY = os.environ.get("BB_PY") or sys.executable


def legs():
    return json.load(open(os.environ.get("RACE_LEGS") or os.path.join(ROOT, "sim", "race_legs.json"), encoding="utf-8"))["maps"]


def measure(a):
    os.makedirs(a.dir, exist_ok=True)
    logd = os.path.join(a.dir, "race_{}_logs".format(a.tag))
    os.makedirs(logd, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="-1", BRANCH_HOOK="race_hook", RACE_LOG_DIR=logd)
    sets = list(a.set or []) + ["RACE=1", "RACE_FIX=1", "RACE_REPS={}".format(a.reps), "RACE_P=0", "RACE_ALL=0", "RACE_GHOSTS=", "RACE_OWN=0",
                                "RDRILL=1", "RDRILL_P=0", "PAY_SPLIT=1", "GAME_P=0.65"]       # (the switches RACE needs; GAME_P: the round draw's whole games, never drawn here)
    maps = a.maps.split(",")
    t0 = time.time()
    for w in range(0, len(maps), a.batch):
        jobs = []
        for mp in maps[w:w + a.batch]:
            js = os.path.join(logd, "eval_{}.json".format(mp))
            cmd = [PY, os.path.join(ROOT, "tools", "duel_eval.py"), "--policy", a.policy, "--opp", "policy:" + a.policy, "--opp-inputs",
                   os.path.join(ROOT, "docs", "INPUTS.csv"), "--map", mp, "--games", str(a.games), "--minutes", str(a.minutes), "--procs", "1",
                   "--json", js, "--react-ms", a.delays[0], "--acquire-ms", a.delays[1], "--opp-react-ms", a.delays[0], "--opp-acquire-ms", a.delays[1],
                   "--round", "600", "--opp-round", "600", "--seed", "500"]
            cmd += [x for s_ in sets for x in ("--set", s_)]
            jobs.append((mp, subprocess.Popen(cmd, cwd=ROOT, env=env, creationflags=IDLE | NOWIN, stdout=open(js + ".log", "w"), stderr=subprocess.STDOUT)))
        for mp, p in jobs:
            p.wait()
    L_ = legs()
    out = dict(tag=a.tag, policy=a.policy, reps=a.reps, games=a.games, minutes=a.minutes, seconds=round(time.time() - t0), maps={})
    for mp in maps:
        f_ = [os.path.join(logd, x_) for x_ in os.listdir(logd) if x_.startswith("race_{}_".format(mp)) and x_.endswith(".json")]
        if not f_:
            out["maps"][mp] = dict(error="no log (see {})".format(os.path.join(logd, "eval_{}.json.log".format(mp))))
            continue
        d_ = json.load(open(f_[0], encoding="utf-8"))
        nl_ = len(L_[mp]["legs"])
        times = [[] for _ in range(nl_)]
        ro_ = {}
        for r_ in d_["runs"]:
            if r_["readout"]:
                ro_.setdefault(r_["name"], []).append(r_)
            else:
                times[r_["leg"]].append(r_["t"])
        out["maps"][mp] = dict(times=times, runs=d_["runs"], given=d_["given"], in_progress=d_["in_progress"],
                               measured_legs=sum(1 for x_ in times if x_), readout={k_: v_ for k_, v_ in ro_.items()})
    out["readout"] = readout_of(out, L_)
    if a.races_dir:                                          # (2.3a, the owner's addition for 2.3b) every run with its path and his place every 5th frame
        os.makedirs(a.races_dir, exist_ok=True)
        up_ = int(a.tag[1:]) if a.tag[1:].isdigit() else None
        for mp, d_ in out["maps"].items():
            with open(os.path.join(a.races_dir, "ghost_{}_{}.jsonl".format(a.tag, mp)), "a", encoding="utf-8") as fh_:
                for r_ in d_.get("runs") or ():
                    fh_.write(json.dumps(dict(r_, map=mp, update=up_, tag=a.tag), separators=(",", ":")) + "\n")
    p_ = os.path.join(a.dir, "race_{}.json".format(a.tag))
    json.dump(out, open(p_ + ".tmp", "w", encoding="utf-8"))
    os.replace(p_ + ".tmp", p_)
    print(readout_line(out["readout"], a.tag), flush=True)
    print("written: " + p_, flush=True)


def readout_of(out, L_):
    R = dict(by_map={}, high=dict(made=0, rocket=0, plasma=0, neither=0, runs=0), spent=[], lg_ra=None, bridge=None)
    for mp, d_ in out["maps"].items():
        if "times" not in d_:
            R["by_map"][mp] = dict(error=d_.get("error"))
            continue
        legs_ = L_[mp]["legs"]
        his, wk, fin, runs = [], [], 0, 0
        for l_, ts_ in enumerate(d_["times"]):
            for t_ in ts_:
                runs += 1
                if t_ is not None:
                    fin += 1
                    if legs_[l_]["W"] is not None:
                        his.append(t_)
                        wk.append(legs_[l_]["W"])
        R["by_map"][mp] = dict(runs=runs, finished=round(fin / max(1, runs), 3), median_s=round(float(np.median(his)), 2) if his else None,
                               walker_median_s=round(float(np.median(wk)), 2) if wk else None,
                               median_over_walker=round(float(np.median(np.array(his) / np.array(wk))), 3) if his else None)
        for r_ in d_["runs"]:
            if r_["readout"]:
                continue
            if r_["kind"] == 2:
                R["high"]["runs"] += 1
                if r_["how"] == "made":
                    R["high"]["made"] += 1
                    R["high"][r_.get("by") or "neither"] += 1
            if r_["how"] == "made" and r_.get("spent") is not None:
                R["spent"].append(r_["spent"])
        for nm_, rs_ in (d_.get("readout") or {}).items():
            made_ = [r_ for r_ in rs_ if r_["how"] == "made" and (r_["W"] is None or r_["t"] < 0.5 * r_["W"])]
            v_ = dict(runs=len(rs_), made=len(made_), times=[round(r_["t"], 2) for r_ in made_], by=[r_.get("by") for r_ in made_],
                      walker_s=rs_[0]["W"] if rs_ else None)
            if nm_ == "aerowalk_lg_to_ra":
                R["lg_ra"] = v_
            if nm_ == "campgrounds_bridge_to_rail":
                R["bridge"] = v_
    R["spent_per_leg"] = round(float(np.mean(R["spent"])), 1) if R["spent"] else None
    R.pop("spent")
    return R


def readout_line(R, tag):
    bm_ = R["by_map"]
    return ("race readout {}: median time / the walker's by map {} | finished {} | Aerowalk lightning gun to red armor made {} | bridge to rail made {} | "
            "high legs made {} of {} (rocket {}, plasma {}, neither {}) | health and armor spent a finished leg {}").format(
        tag, {k_: v_.get("median_over_walker") for k_, v_ in bm_.items()}, {k_: v_.get("finished") for k_, v_ in bm_.items()},
        "{}/{}".format(R["lg_ra"]["made"], R["lg_ra"]["runs"]) if R.get("lg_ra") else "not measured",
        "{}/{}".format(R["bridge"]["made"], R["bridge"]["runs"]) if R.get("bridge") else "not measured",
        R["high"]["made"], R["high"]["runs"], R["high"]["rocket"], R["high"]["plasma"], R["high"]["neither"], R.get("spent_per_leg"))


def walker(a):
    L_ = legs()
    out = dict(version=1, maps={mp_: dict(saves=["walker"], times=[[[x_["W"]] if x_["W"] is not None else [None] for x_ in d_["legs"]]]) for mp_, d_ in L_.items()})
    json.dump(out, open(a.out, "w", encoding="utf-8"))
    print("the first ghost table (the walker's times) written: {}".format(a.out))


def merge(a):
    T_ = json.load(open(a.table, encoding="utf-8"))
    S_ = json.load(open(a.add, encoding="utf-8"))
    L_ = legs()
    added = []
    for mp_, d_ in S_["maps"].items():
        if "times" not in d_ or mp_ not in T_["maps"]:
            continue
        if len(d_["times"]) != len(L_[mp_]["legs"]) or not d_.get("measured_legs"):
            continue
        g_ = T_["maps"][mp_]
        g_["saves"].append(a.name)
        g_["times"].append([[None if t_ is None else round(float(t_), 3) for t_ in ts_] for ts_ in d_["times"]])
        # (format 2: beside each run's time its line, tools/run/race_paths.py line_key; 2.3a reads "times" only; 2.3b may read a time per leg and line)
        import race_paths as RP_
        N_ = RP_.nodes_of(mp_)
        ln_ = [[] for _ in d_["times"]]
        for r_ in d_.get("runs") or ():
            if not r_.get("readout"):
                ln_[r_["leg"]].append(RP_.line_key(r_.get("path"), N_))
        g_.setdefault("lines", [[] for _ in g_["saves"][:-1]])
        while len(g_["lines"]) < len(g_["saves"]) - 1:
            g_["lines"].append([])
        g_["lines"].append(ln_)
        T_["version"] = 2
        added.append(mp_)
    tmp_ = a.table + ".tmp"
    json.dump(T_, open(tmp_, "w", encoding="utf-8"))
    os.replace(tmp_, a.table)
    print("ghost table {}: save {} added on {} maps ({} saves now on {})".format(a.table, a.name, len(added), len(T_["maps"][added[0]]["saves"]) if added else "?",
                                                                               added[0] if added else "-"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("policy", nargs="?")
    ap.add_argument("--tag", default="x")
    ap.add_argument("--dir", default=".")
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=2.5)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--delays", default="100,175")
    ap.add_argument("--set", action="append")
    ap.add_argument("--out", default="")
    ap.add_argument("--table", default="")
    ap.add_argument("--add", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--races-dir", default="", help="(measure) the run's races folder: every run's row and path appended there (ghost_<tag>_<map>.jsonl)")
    a = ap.parse_args()
    a.delays = a.delays.split(",")
    if a.what == "measure":
        measure(a)
    elif a.what == "walker":
        walker(a)
    elif a.what == "merge":
        merge(a)
    elif a.what == "readout":
        d_ = json.load(open(a.policy, encoding="utf-8"))
        print(readout_line(d_["readout"], d_["tag"]))


if __name__ == "__main__":
    main()
