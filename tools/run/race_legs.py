"""2.3a: the races' fixed list of legs (sim/race_legs.json), made once from each map's walking map (docs/runs/2.3/2.3a/CARD.md, change 2:
"a fixed list a map (about 200) so times compare: half to items, a quarter to any floor spot, a quarter to spots at least 64 units above
the start within 400 units across"; "no leg from the pros' data").

    python tools/run/race_legs.py --cmd docs/runs/2.3/2.3a/train.cmd [--n 200] [--seed 23] [--out sim/race_legs.json]

Per map, from a simulator of the run's command (RACE unset: the walking map as the run reads it, lava and the points no spawn reaches out):
  item legs   (half)    an item the item picker can choose (a route row: MH, RA, RL, RG, LG, YA, YA2, each instance alike) from a live
                         point of the walking map at least 256 units from it
  floor legs  (quarter) a live point to a live point at least 256 units apart
  high legs   (quarter) a live point to a live point at least 64 units higher and at most 400 units across (at least 32)
Every draw from the tool's own seeded stream; a start is a point of the walking map (an origin standing there). The walker's time from the
start (the walking map alone, 320 units a second) is written beside each leg (null: the walker has no way).
Two READOUT legs (measured with every check, never raced in training): Aerowalk from the lightning gun's spot to the red armor (the item
positions), Campgrounds from the bridge to the railgun (the point of the walking map nearest the gap's take-off in sim/pro_gaps/campgrounds.json
id 9: the bridge's place on the map, the readout's start; the railgun nearest the gap's landing)."""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MAPS = ["bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure"]


def cmd_env(path, root):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", root).replace("%~dp0..\\..\\..\\..", root)
    return out


def make_env(cmd, mp):
    root = os.environ.get("QLBOT_ROOT") or ROOT
    ev = cmd_env(cmd, root)
    aim_ = os.path.join(os.path.dirname(cmd), "aim2_env.cmd")
    if os.path.exists(aim_):
        ev.update(cmd_env(aim_, root))
    for k_ in ("RACE", "RACE_P", "RACE_OWN", "RACE_GHOSTS", "RACE_LEGS"):
        ev.pop(k_, None)
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import duel_env_ffa as E
    data = os.path.join(root, "data", "maps")
    env = E.DuelEnv(os.path.join(data, mp + ".bsp"), n_matches=1, seed=1, loadout="all", nav=os.path.join(data, "nav_{}_sim.json".format(mp)))
    return E, env


def walker_s(R, a, b_pos):
    """the walker's seconds from point a (a position) to b_pos, or None"""
    na = int(R.locate(np.asarray(a, np.float32)[None])[0])
    nb = int(R.locate(np.asarray(b_pos, np.float32)[None])[0])
    t = float(R.from_node(na)[nb])
    if t >= 1e8:
        return None
    return round(t + float(np.linalg.norm(R.nodes[na] - np.asarray(a, np.float32))) / 320.0 + float(np.linalg.norm(R.nodes[nb] - np.asarray(b_pos, np.float32))) / 320.0, 3)


def legs_of(E, env, mp, n, rng):
    R = env.route
    live = np.nonzero(~R.dead)[0]
    P = R.nodes
    out = []
    n_item, n_floor = n // 2, n // 4
    n_high = n - n_item - n_floor
    rows = list(range(len(env.route_goal)))
    for _ in range(n_item):
        for _try in range(200):
            r_ = int(rows[int(rng.integers(len(rows)))])
            d_ = np.asarray(env.item_pos[env.route_item[r_]], np.float32)
            a_ = int(live[int(rng.integers(len(live)))])
            if np.linalg.norm(P[a_] - d_) >= 256.0:
                break
        out.append(dict(kind=0, item=env.route_goal[r_], s=[round(float(x_), 1) for x_ in P[a_]], d=[float(x_) for x_ in d_]))
    for _ in range(n_floor):
        for _try in range(200):
            a_, b_ = (int(live[int(rng.integers(len(live)))]) for _ in range(2))
            if np.linalg.norm(P[a_] - P[b_]) >= 256.0:
                break
        out.append(dict(kind=1, item="", s=[round(float(x_), 1) for x_ in P[a_]], d=[round(float(x_), 1) for x_ in P[b_]]))
    hi_ok = 0
    for _ in range(n_high):
        for _try in range(400):
            a_ = int(live[int(rng.integers(len(live)))])
            dx_ = np.hypot(P[live, 0] - P[a_, 0], P[live, 1] - P[a_, 1])
            c_ = live[(P[live, 2] >= P[a_, 2] + 64.0) & (dx_ <= 400.0) & (dx_ >= 32.0)]
            if len(c_):
                b_ = int(c_[int(rng.integers(len(c_)))])
                hi_ok += 1
                break
        else:
            raise SystemExit("{}: no high leg found in 400 tries".format(mp))
        out.append(dict(kind=2, item="", s=[round(float(x_), 1) for x_ in P[a_]], d=[round(float(x_), 1) for x_ in P[b_]]))
    for L_ in out:
        L_["W"] = walker_s(R, L_["s"], L_["d"])
    return out


def readout_of(E, env, mp):
    R = env.route
    live = np.nonzero(~R.dead)[0]
    P = R.nodes

    def near_live(p_):
        return [round(float(x_), 1) for x_ in P[live[int(np.linalg.norm(P[live] - np.asarray(p_, np.float32), axis=1).argmin())]]]

    def item_row(lab, near=None):
        rs_ = [r_ for r_, l_ in enumerate(env.route_goal) if l_ == lab]
        if near is not None:
            rs_ = sorted(rs_, key=lambda r_: float(np.linalg.norm(env.item_pos[env.route_item[r_]] - np.asarray(near, np.float32))))
        return rs_[0]
    out = []
    if mp == "aerowalk":
        lg_, ra_ = item_row("LG"), item_row("RA")
        out.append(dict(name="aerowalk_lg_to_ra", kind=0, item="RA", s=near_live(env.item_pos[env.route_item[lg_]]),
                        d=[float(x_) for x_ in env.item_pos[env.route_item[ra_]]]))
    if mp == "campgrounds":
        g_ = [j_ for j_ in json.load(open(os.path.join(ROOT, "sim", "pro_gaps", "campgrounds.json")))["jumps"] if j_["id"] == 9][0]
        rg_ = item_row("RG", near=g_["landing"])
        out.append(dict(name="campgrounds_bridge_to_rail", kind=0, item="RG", s=near_live(g_["take_off"]),
                        d=[float(x_) for x_ in env.item_pos[env.route_item[rg_]]]))
    for L_ in out:
        L_["W"] = walker_s(R, L_["s"], L_["d"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", default=os.path.join(ROOT, "docs", "runs", "2.3", "2.3a", "train.cmd"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--out", default=os.path.join(ROOT, "sim", "race_legs.json"))
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--one", default="", help="(inside) one map in this process, its legs to this file")
    ap.add_argument("--k", type=int, default=0)
    a = ap.parse_args()
    if a.one:                                                # (one map a process: the simulator's library holds one map's world)
        E, env = make_env(a.cmd, a.one)
        rng = np.random.default_rng([a.seed, a.k])
        json.dump(dict(legs=legs_of(E, env, a.one, a.n, rng), readout=readout_of(E, env, a.one)), open(a.out, "w", encoding="utf-8"))
        return
    res = dict(version=1, made_by="tools/run/race_legs.py --n {} --seed {}".format(a.n, a.seed), maps={})
    for k_, mp in enumerate(a.maps.split(",")):
        tmp_ = a.out + ".{}.part".format(mp)
        r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "--cmd", a.cmd, "--n", str(a.n), "--seed", str(a.seed), "--out", tmp_, "--one", mp,
                             "--k", str(k_)], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert r_.returncode == 0, mp
        d_ = json.load(open(tmp_, encoding="utf-8"))
        os.replace(tmp_, tmp_ + ".done")
        L_, ro_ = d_["legs"], d_["readout"]
        res["maps"][mp] = dict(legs=L_, readout=ro_)
        W_ = [x_["W"] for x_ in L_]
        print("{}: {} legs (item {}, floor {}, high {}); the walker has no way on {} ({} of them high); walker's time median {:.2f} s; readout {}".format(
            mp, len(L_), sum(x_["kind"] == 0 for x_ in L_), sum(x_["kind"] == 1 for x_ in L_), sum(x_["kind"] == 2 for x_ in L_),
            sum(w_ is None for w_ in W_), sum(w_ is None and x_["kind"] == 2 for w_, x_ in zip(W_, L_)),
            float(np.median([w_ for w_ in W_ if w_ is not None])), [(r_["name"], r_["W"]) for r_ in ro_]), flush=True)
    with open(a.out, "w", encoding="utf-8") as fh_:
        json.dump(res, fh_)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
