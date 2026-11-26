"""THE RACES' COURSES (sim/race_legs.json; 2.3a called a course a "leg": the file's and the code's names are kept).

2.3b (docs/runs/2.3/2.3b/CARD.md change 6; --b 1): about 200 courses a map (legs_of_b): 80 to items and 30 to floor spots as 2.3a (the walker must
have a way: a place he has none to is a rocket course's), 40 LONG OPEN courses (800 to 1,500 units of the walker's way, every link plain walking,
the 40 with the longest CLEAR RUN among up to 160 candidates found in 8,000 draws: a straight stretch of the way, within 5% of the straight line,
at most 18 units up or down a link, free of walls at standing height and 40 units over it, with 64 units of floor to each side at its quarter,
half and three-quarter points; at least 320 units), 50 ROCKET courses (2.3a's high legs: a spot at least 64 units above the start within 400
units across; and up to 10 places at least 32 units above the start within 600 units across the walker has no way to), and the two NAMED JUMPS as
trained courses of kind 4 with the weight --named-w (5: drawn 5 x as often as a course): Aerowalk lightning gun to red armor, Campgrounds bridge
to rail (readout_of below; their start a fact of the map). Kinds: 0 item, 1 floor, 2 rocket, 3 long, 4 named.
    python tools/run/race_legs.py --cmd docs/runs/2.3/2.3a/train.cmd --b 1 --out sim/race_legs.json

2.3a: the races' fixed list of legs (sim/race_legs.json), made once from each map's walking map (docs/runs/2.3/2.3a/CARD.md, change 2:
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


def walk_path(R, a, b):
    """(2.3b) the walker's way from point a to point b of the walking map: [(point, the link into it was plain walking), ...], or None"""
    import heapq
    if getattr(R, "_fwd", None) is None:
        R.from_node(int(a))                                  # (builds R._fwd)
    dist, pred, pq = {a: 0.0}, {}, [(0.0, a)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == b:
            break
        if d > dist.get(u, 1e18):
            continue
        for v, c in R._fwd[u]:
            if d + c < dist.get(v, 1e18):
                dist[v] = d + c
                pred[v] = u
                heapq.heappush(pq, (d + c, v))
    if b not in dist:
        return None
    out, v = [], b
    while v != a:
        u = pred[v]
        out.append((v, (u, v) not in R._special))
        v = u
    out.append((a, True))
    return out[::-1]


def clear_run(env, R, path):
    """(2.3b) the longest CLEAR RUN of a walker's way: a stretch of it whose links are all plain walking with at most 18 units up or down a link,
    whose length along the way is within 5% of the straight line between its ends (it runs straight), and which is open: the straight line
    between its ends at standing height (24 units over the points: the origins) and 40 units higher is free of walls, and at its quarter, half
    and three-quarter points the floor reaches at least 64 units to each side (rays at right angles to it, 24 units over the floor) -> units"""
    P = R.nodes[[p_ for p_, _ in path]].astype(np.float64)
    ok_ = [w_ for _, w_ in path]
    n_ = len(P)
    seg_ = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum_ = np.concatenate([[0.0], np.cumsum(seg_)])
    best_ = 0.0
    for i_ in range(n_):
        for j_ in range(n_ - 1, i_, -1):
            along_ = cum_[j_] - cum_[i_]
            if along_ <= best_:
                break
            if not all(ok_[k_] for k_ in range(i_ + 1, j_ + 1)) or np.any(np.abs(np.diff(P[i_:j_ + 1, 2])) > 18.0):
                continue
            st_ = float(np.linalg.norm(P[j_] - P[i_]))
            if st_ < 0.95 * along_:
                continue
            d_ = (P[j_] - P[i_]) / max(st_, 1e-6)
            fr_ = env.w.rays(np.array([P[i_], P[i_] + [0, 0, 40.0]], np.float32), d_[None].astype(np.float32), st_)[:, 0]
            if np.any(fr_ < 0.999):
                continue
            side_ = np.array([-d_[1], d_[0], 0.0])
            nrm_ = np.linalg.norm(side_)
            if nrm_ < 1e-6:
                continue
            side_ /= nrm_
            q_ = np.array([P[i_] + f_ * (P[j_] - P[i_]) for f_ in (0.25, 0.5, 0.75)], np.float32)
            sd_ = env.w.rays(q_, np.array([side_, -side_], np.float32), 64.0)
            if np.any(sd_ < 0.999):
                continue
            best_ = along_
    return float(best_)


def legs_of_b(E, env, mp, rng, n_item=80, n_floor=30, n_long=40, n_rocket=50, n_unreach=10, clear_min=320.0):
    """(2.3b, docs/runs/2.3/2.3b/CARD.md change 6) about 200 courses a map: items and floor spots as 2.3a (the walker must have a way: an item or
    a spot he has none to is a rocket course's), LONG OPEN courses (800 to 1,500 units of the walker's way, every link plain walking, with a
    clear run (clear_run) of at least clear_min units), ROCKET courses (2.3a's high legs: a spot at least 64 units above the start within 400
    units across, at least 32; and up to n_unreach places at least 32 units above the start within 600 units the walker has no way to)"""
    R = env.route
    live = np.nonzero(~R.dead)[0]
    P = R.nodes
    out = []
    rows = list(range(len(env.route_goal)))
    pt_ = lambda k_: [round(float(x_), 1) for x_ in P[k_]]   # noqa: E731
    k_i = 0
    while k_i < n_item:
        r_ = int(rows[int(rng.integers(len(rows)))])
        d_ = np.asarray(env.item_pos[env.route_item[r_]], np.float32)
        a_ = int(live[int(rng.integers(len(live)))])
        if np.linalg.norm(P[a_] - d_) < 256.0:
            continue
        L_ = dict(kind=0, item=env.route_goal[r_], s=pt_(a_), d=[float(x_) for x_ in d_])
        L_["W"] = walker_s(R, L_["s"], L_["d"])
        if L_["W"] is None:
            continue
        out.append(L_)
        k_i += 1
    k_f = 0
    while k_f < n_floor:
        a_, b_ = (int(live[int(rng.integers(len(live)))]) for _ in range(2))
        if np.linalg.norm(P[a_] - P[b_]) < 256.0:
            continue
        L_ = dict(kind=1, item="", s=pt_(a_), d=pt_(b_))
        L_["W"] = walker_s(R, L_["s"], L_["d"])
        if L_["W"] is None:
            continue
        out.append(L_)
        k_f += 1
    k_l, tries_l, seen_l, cand_ = 0, 0, [], []
    while len(cand_) < 4 * n_long and tries_l < 8000:
        tries_l += 1
        a_, b_ = (int(live[int(rng.integers(len(live)))]) for _ in range(2))
        e_ = float(np.linalg.norm(P[a_] - P[b_]))
        if e_ < 500.0 or e_ > 1500.0:
            continue
        pa_ = walk_path(R, a_, b_)
        if pa_ is None or not all(w_ for _, w_ in pa_):
            continue
        ln_ = float(np.linalg.norm(np.diff(P[[p_ for p_, _ in pa_]], axis=0), axis=1).sum())
        if ln_ < 800.0 or ln_ > 1500.0:
            continue
        cr_ = clear_run(env, R, pa_)
        seen_l.append(cr_)
        if cr_ < clear_min:
            continue
        cand_.append((cr_, a_, b_, ln_))
    cand_.sort(key=lambda c_: -c_[0])                        # (the longest clear runs first: 4 x n_long candidates drawn, or all found in 8,000 tries)
    for cr_, a_, b_, ln_ in cand_[:n_long]:
        L_ = dict(kind=3, item="", s=pt_(a_), d=pt_(b_), way_units=round(ln_, 1), clear_run=round(cr_, 1))
        L_["W"] = walker_s(R, L_["s"], L_["d"])
        out.append(L_)
        k_l += 1
    if k_l < n_long:
        raise SystemExit("{}: only {} long open courses in {} tries (clear runs seen: median {:.0f})".format(mp, k_l, tries_l, float(np.median(seen_l or [0]))))
    k_u, tries_u = 0, 0
    while k_u < n_unreach and tries_u < 3000:
        tries_u += 1
        a_ = int(live[int(rng.integers(len(live)))])
        dx_ = np.hypot(P[live, 0] - P[a_, 0], P[live, 1] - P[a_, 1])
        c_ = live[(P[live, 2] >= P[a_, 2] + 32.0) & (dx_ <= 600.0) & (dx_ >= 32.0)]
        if not len(c_):
            continue
        b_ = int(c_[int(rng.integers(len(c_)))])
        if walker_s(R, P[a_], P[b_]) is not None:
            continue
        L_ = dict(kind=2, item="", s=pt_(a_), d=pt_(b_), unreachable=True, W=None)
        out.append(L_)
        k_u += 1
    for _ in range(n_rocket - k_u):
        for _try in range(400):
            a_ = int(live[int(rng.integers(len(live)))])
            dx_ = np.hypot(P[live, 0] - P[a_, 0], P[live, 1] - P[a_, 1])
            c_ = live[(P[live, 2] >= P[a_, 2] + 64.0) & (dx_ <= 400.0) & (dx_ >= 32.0)]
            if len(c_):
                b_ = int(c_[int(rng.integers(len(c_)))])
                break
        else:
            raise SystemExit("{}: no rocket course found in 400 tries".format(mp))
        L_ = dict(kind=2, item="", s=pt_(a_), d=pt_(b_))
        L_["W"] = walker_s(R, L_["s"], L_["d"])
        out.append(L_)
    return out, dict(long_tries=tries_l, clear_runs_seen=len(seen_l), clear_run_median=round(float(np.median(seen_l or [0])), 1),
                     unreachable=k_u, unreachable_tries=tries_u)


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
    ap.add_argument("--b", type=int, default=0, help="(2.3b) the courses of 2.3b (legs_of_b; the two named jumps as trained courses of kind 4)")
    ap.add_argument("--named-w", type=float, default=5.0, help="(2.3b) a named jump's weight in its map's draw (every other course 1)")
    a = ap.parse_args()
    if a.one:                                                # (one map a process: the simulator's library holds one map's world)
        E, env = make_env(a.cmd, a.one)
        rng = np.random.default_rng([a.seed, a.k])
        if a.b:
            L_, info_ = legs_of_b(E, env, a.one, rng)
            for r_ in readout_of(E, env, a.one):             # (the named jumps: trained courses, weighted)
                r_.update(kind=4, w=float(a.named_w))
                L_.append(r_)
            json.dump(dict(legs=L_, readout=[], info=info_), open(a.out, "w", encoding="utf-8"))
            return
        json.dump(dict(legs=legs_of(E, env, a.one, a.n, rng), readout=readout_of(E, env, a.one)), open(a.out, "w", encoding="utf-8"))
        return
    res = dict(version=2 if a.b else 1, made_by="tools/run/race_legs.py --n {} --seed {}{}".format(a.n, a.seed, " --b 1 --named-w {:g}".format(a.named_w) if a.b else ""),
               maps={})
    for k_, mp in enumerate(a.maps.split(",")):
        tmp_ = a.out + ".{}.part".format(mp)
        r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "--cmd", a.cmd, "--n", str(a.n), "--seed", str(a.seed), "--out", tmp_, "--one", mp,
                             "--k", str(k_), "--b", str(a.b), "--named-w", str(a.named_w)], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert r_.returncode == 0, mp
        d_ = json.load(open(tmp_, encoding="utf-8"))
        os.replace(tmp_, tmp_ + ".done")
        L_, ro_ = d_["legs"], d_["readout"]
        res["maps"][mp] = dict(legs=L_, readout=ro_)
        W_ = [x_["W"] for x_ in L_]
        if a.b:
            res["maps"][mp]["info"] = d_.get("info")
            print("{}: {} courses (item {}, floor {}, rocket {} of them {} the walker cannot reach, long {}, named {}); walker's time median {:.2f} s; "
                  "long courses' way {:.0f}..{:.0f} units, clear run {:.0f}..{:.0f}; {}".format(
                      mp, len(L_), *(sum(x_["kind"] == k_ for x_ in L_) for k_ in (0, 1, 2)), sum(x_.get("unreachable", False) for x_ in L_),
                      *(sum(x_["kind"] == k_ for x_ in L_) for k_ in (3, 4)), float(np.median([w_ for w_ in W_ if w_ is not None])),
                      min(x_["way_units"] for x_ in L_ if x_["kind"] == 3), max(x_["way_units"] for x_ in L_ if x_["kind"] == 3),
                      min(x_["clear_run"] for x_ in L_ if x_["kind"] == 3), max(x_["clear_run"] for x_ in L_ if x_["kind"] == 3), d_.get("info")), flush=True)
            continue
        print("{}: {} legs (item {}, floor {}, high {}); the walker has no way on {} ({} of them high); walker's time median {:.2f} s; readout {}".format(
            mp, len(L_), sum(x_["kind"] == 0 for x_ in L_), sum(x_["kind"] == 1 for x_ in L_), sum(x_["kind"] == 2 for x_ in L_),
            sum(w_ is None for w_ in W_), sum(w_ is None and x_["kind"] == 2 for w_, x_ in zip(W_, L_)),
            float(np.median([w_ for w_ in W_ if w_ is not None])), [(r_["name"], r_["W"]) for r_ in ro_]), flush=True)
    with open(a.out, "w", encoding="utf-8") as fh_:
        json.dump(res, fh_)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
