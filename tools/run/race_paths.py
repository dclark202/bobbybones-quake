"""2.3a (the owner's addition for 2.3b): the lines he took on a race leg, from the races' logs (data/sim_runs/<run>/races/: the training rows,
train_<map>_<pid>.jsonl, with the path of one leg in ten; the ghost measurement's ghost_<tag>_<map>.jsonl, every leg's path and his place every 5th
frame). A path is the walking map's points under him, each with the frame of the leg he entered it at; a LINE is the path brought to coarse cells
(--cell units across, 192 by default, half that in height), repeats taken out: two runs with the same sequence of cells took the same line.

    python tools/run/race_paths.py <run folder or races folder> --map aerowalk --leg 17 [--cell 192] [--from-update U] [--source train|ghost|all]
        the distinct lines on that leg: how often, how many finished, their median time, and the cells (their middles) in order
    python tools/run/race_paths.py <folder> --map aerowalk --trips
        (games) the walking map's points his trips to each big item passed, summed over the updates read: the 30 most used a item

line_key() is what the ghost table's "lines" field holds (tools/run/race_ghosts.py merge): a line's id per run, beside its time."""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def nodes_of(mp):
    g_ = json.load(open(os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "maps", "nav_{}_sim.json".format(mp)), encoding="utf-8"))
    return np.asarray(g_["nodes"], np.float32)


def line_key(path, nodes, cell=192.0):
    """a path [[point, frame], ...] -> its line: the coarse cells in order, repeats out, as a string id"""
    if not path:
        return None
    P = nodes[np.asarray([int(p_[0]) for p_ in path], np.int64)]
    c_ = np.floor(P / np.array([cell, cell, cell / 2.0], np.float32)).astype(np.int64)
    out = []
    for x_ in map(tuple, c_):
        if not out or out[-1] != x_:
            out.append(x_)
    return ";".join("{},{},{}".format(*x_) for x_ in out)


def rows(folder, mp, source="all", from_update=None):
    d_ = folder if os.path.basename(os.path.normpath(folder)) == "races" else os.path.join(folder, "races")
    pats = ([] if source == "ghost" else ["train_{}_*.jsonl".format(mp)]) + ([] if source == "train" else ["ghost_*_{}.jsonl".format(mp)])
    for pat_ in pats:
        for f_ in sorted(glob.glob(os.path.join(d_, pat_))):
            src_ = "ghost" if os.path.basename(f_).startswith("ghost") else "train"
            for ln_ in open(f_, encoding="utf-8"):
                if not ln_.strip():
                    continue
                r_ = json.loads(ln_)
                if from_update is not None and (r_.get("update") is None or r_["update"] < from_update):
                    continue
                r_["source"] = src_
                yield r_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--map", required=True)
    ap.add_argument("--leg", type=int, default=None)
    ap.add_argument("--cell", type=float, default=192.0)
    ap.add_argument("--from-update", type=int, default=None)
    ap.add_argument("--source", default="all")
    ap.add_argument("--trips", action="store_true")
    a = ap.parse_args()
    N = nodes_of(a.map)
    if a.trips:
        tot = {}
        for r_ in rows(a.folder, a.map, "train", a.from_update):
            if "trips" not in r_:
                continue
            t_ = tot.setdefault(r_["trips"], np.zeros(len(N), np.int64))
            np.add.at(t_, np.asarray(r_["nodes"], np.int64), np.asarray(r_["counts"], np.int64))
        for lab_, t_ in sorted(tot.items()):
            top_ = np.argsort(-t_)[:30]
            print("{} {}: {} point entries; most used: {}".format(a.map, lab_, int(t_.sum()), ", ".join(
                "{} ({:.0f},{:.0f},{:.0f}) x{}".format(int(k_), *N[k_], int(t_[k_])) for k_ in top_ if t_[k_] > 0)))
        return
    lines = {}
    n_rows = 0
    for r_ in rows(a.folder, a.map, a.source, a.from_update):
        if "trips" in r_ or (a.leg is not None and r_.get("leg") != a.leg) or r_.get("readout"):
            continue
        n_rows += 1
        k_ = line_key(r_.get("path"), N, a.cell)
        if k_ is None:
            continue
        L_ = lines.setdefault(k_, dict(n=0, made=0, times=[], sources=set()))
        L_["n"] += 1
        L_["sources"].add(r_["source"])
        if r_.get("how") in ("won", "lost", "made"):
            L_["made"] += 1
            L_["times"].append(float(r_["t"]))
    print("{} leg {}: {} rows read, {} with a path, {} distinct lines (cells of {} units)".format(a.map, a.leg, n_rows, sum(v_["n"] for v_ in lines.values()),
                                                                                              len(lines), a.cell))
    for k_, v_ in sorted(lines.items(), key=lambda kv: -kv[1]["n"]):
        cells = [tuple(int(x_) for x_ in c_.split(",")) for c_ in k_.split(";")]
        mid_ = ["({:.0f},{:.0f},{:.0f})".format((c_[0] + 0.5) * a.cell, (c_[1] + 0.5) * a.cell, (c_[2] + 0.5) * a.cell / 2.0) for c_ in cells]
        print("  x{} (finished {}{}) from {}: {}".format(v_["n"], v_["made"], ", median {:.2f} s".format(float(np.median(v_["times"]))) if v_["times"] else "",
                                                        "/".join(sorted(v_["sources"])), " -> ".join(mid_)))


if __name__ == "__main__":
    main()
