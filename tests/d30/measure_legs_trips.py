"""(W-234, BUG-1) How his trips go with the movement network's jump pads in its graph and without: 3.0d's end (or another save) plays
itself in two trees, whole games on every map with pads, and the trips to each item he targets are counted. Feeds the decision: may the
pads go into the movement network's graph although the network never learnt with a plate as its next step? A measurement, not a pass mark.

    python -m tests.d30.measure_legs_trips <tree before> [--save <policy.pt>] [--maps a,b] [--minutes 12] [--matches 2] [--jobs 14] [--out folder]

Each game a process of its own (below normal, no window), the tree's own game, checks and driver (tests/f30/cf_drive.py's set-up), one
torch thread, the graphics card hidden. Every frame of every seat is kept (--out: place, speed, target, the movement network's first waypoint)
and read here by one rule for both trees, against the seconds and the ways of this tree's main route (truth(): the maps are measured in the
engine here, tests/d30/test_ways_walked.py):
  trips   a stretch of one life on one item target, begun 2 s of way or more from it; `there`: he came within 48 units (64 in height) of
          it before he changed his mind or died; `ratio`: the seconds it took over the main route's seconds, the median of those that came
  gain    seconds of way gained on the target a second, out of combat (the enemy not in view for a second); 1: runs the shortest way at 320
  speed   his mean speed over the ground out of combat; `still`: the share of that time under 100 units a second
  rides   pads that threw him, a seat's ten minutes; `up`: of those, the ones after which he stood at the pad's upper floor within 3 s;
          `wanted`: rides begun with a target whose way goes through that pad from there; `kept`: of them those he did not change his
          target on before he stood again; of these `nearer`: where he next
          stood, his target was nearer in seconds than at the throw; `ahead`: by how much more than the flight took (0: as the graph's)"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ALL_MAPS = "aerowalk,battleforged,bloodrun,campgrounds,cure,furiousheights,hektik,lostworld,sinister,toxicity"
DT = 0.025


def child(tree, save, mp, seed, matches, frames, out):
    sys.dont_write_bytecode = True
    sys.path[:0] = [tree, os.path.join(tree, "game")]
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from tests.f30 import cf_drive
    assert os.path.abspath(cf_drive.__file__).startswith(os.path.abspath(tree) + os.sep)
    G = cf_drive.CFGame(save, mp, seed, labels=False, games=matches)
    from teacher.seat30f import died_of                      # (after the game's settings are loaded)
    import movement_env as M
    env, drv = G.env, G.drv
    R = env.route_o if env.route_o is not None else env.route
    seen = {}
    obs0 = M.MoveEnv.observe

    def observe(T):                                          # (the raw first waypoint, turned back into the map's directions)
        x = obs0(T)
        yaw = np.radians(T.yaw)
        f, l_ = x[:, 4] * 512.0, x[:, 5] * 512.0
        seen["wp"] = T.state[:, :3] + np.stack([np.cos(yaw) * f - np.sin(yaw) * l_, np.sin(yaw) * f + np.cos(yaw) * l_, x[:, 6] * 512.0], 1)
        seen["kind"] = x[:, 16] * 2.0
        return x
    M.MoveEnv.observe = observe
    who0 = env._legs_who
    env._legs_who = lambda on: seen.update(ri=who0(on)[1]) or who0(on)
    n = env.n
    rec = {k: [] for k in ("state", "goal", "T", "alive", "vis", "wp", "kind", "xok", "died")}
    died = np.zeros(n, bool)
    for t in range(frames):
        node = R.locate(env.state[:n, :3])
        goal = env._trip_goal(env.intent, node, R, who=np.arange(n))
        goal = np.where(goal < len(env.route_goal), goal, -1)
        rec["state"].append(env.state[:n, :7].astype(np.float32).copy())
        rec["goal"].append(goal.astype(np.int16))
        rec["T"].append(np.where(goal >= 0, R.T[np.maximum(goal, 0), node], 1e9).astype(np.float32))
        rec["alive"].append((env.hp > 0).copy())
        rec["vis"].append(np.asarray(env.visible, bool).copy())
        G.t += 1
        seen.clear()
        a = drv.frame(env, G.groups, clock=G.sc.before, done=G.prev_done, died=died)
        wp, kind = np.full((n, 3), np.nan, np.float32), np.full(n, -1, np.int8)
        if "wp" in seen and len(seen["ri"]) == len(seen["wp"]):
            wp[seen["ri"]], kind[seen["ri"]] = seen["wp"], seen["kind"]
        rec["wp"].append(wp)
        rec["kind"].append(kind)
        rec["xok"].append(env.legs_xok.copy())
        G.groups, r, G.prev_done, info = env.step(a)
        died = np.asarray(died_of(info), bool).copy()
        rec["died"].append(died | np.asarray(G.prev_done, bool))
        G.sc.after(G.t, info["events"])
    np.savez_compressed(out, **{k: np.stack(v) for k, v in rec.items()}, labels=np.array(env.route_goal), goals=R.goals[:len(env.route_goal)],
                        pads=env.pads, pad_dest=env.pad_dest)


_TRUTH = {}


def truth(mp):
    """this tree's main route of a map, the ways a game plays: seconds, next, via and nodes, and its nearest-point lookup"""
    if mp not in _TRUTH:
        import duel_env_ffa as E
        env = E.new_game(mp, 1, 1)
        _TRUTH[mp] = env.route_o if env.route_o is not None else env.route
    return _TRUTH[mp]


def read(path, mp):
    """one game's numbers -> dict(all=..., items={label: ...}), counts and sums, so that games add up"""
    import numpy as np
    z, R = dict(np.load(path)), truth(mp)
    z["next"], z["via"], z["nodes"] = R.next, R.via, R.nodes
    z["node"] = R.locate(z["state"][:, :, :3].reshape(-1, 3)).reshape(z["goal"].shape)
    z["T"] = np.where(z["goal"] >= 0, R.T[np.maximum(z["goal"], 0), z["node"]], 1e9)
    s, goal, T, alive, vis, ended, node = z["state"], z["goal"], z["T"], z["alive"], z["vis"], z["died"], z["node"]
    F, n = goal.shape
    spd = np.hypot(s[:, :, 3], s[:, :, 4])
    quiet = np.zeros((F, n), bool)
    since = np.full(n, 99)
    for t in range(F):
        since = np.where(vis[t], 0, since + 1)
        quiet[t] = (since > 40) & alive[t]
    items = {}
    acc = lambda lab: items.setdefault(lab, dict(trips=0, there=0, ratio=[], secs=[], gain=0.0, gain_t=0.0, speed=0.0, still=0, quiet=0, on=0, noway=0))   # noqa: E731
    lab = [str(x) for x in z["labels"]]
    for i in range(n):
        t = 0
        while t < F:
            g = goal[t, i]
            if g < 0 or not alive[t, i]:
                t += 1
                continue
            e = t
            while e + 1 < F and goal[e + 1, i] == g and alive[e + 1, i] and not ended[e, i]:
                e += 1
            A = acc(lab[g])
            d = s[t:e + 1, i, :3] - z["goals"][g]
            at = np.nonzero((np.hypot(d[:, 0], d[:, 1]) < 48) & (np.abs(d[:, 2]) < 64))[0]
            if T[t, i] < 1e8 and T[t, i] >= 2.0:
                A["trips"] += 1
                if len(at):
                    A["there"] += 1
                    A["secs"].append(float(at[0] * DT))
                    A["ratio"].append(float(at[0] * DT / T[t, i]))
            q = quiet[t:e + 1, i].copy()
            if len(at):
                q[at[0]:] = False                            # (there: no trip any more, he waits or turns away)
            A["on"] += e + 1 - t
            A["noway"] += int((~z["xok"][t:e + 1, i]).sum())
            A["quiet"] += int(q.sum())
            A["speed"] += float(spd[t:e + 1, i][q].sum())
            A["still"] += int((q & (spd[t:e + 1, i] < 100)).sum())
            Tt = T[t:e + 1, i]
            ok = q[:-1] & q[1:] & (Tt[:-1] < 1e8) & (Tt[1:] < 1e8)
            A["gain"] += float(np.clip(Tt[:-1] - Tt[1:], -3, 3)[ok].sum())
            A["gain_t"] += float(ok.sum() * DT)
            t = e + 1
    # rides: thrown upward faster than any jump near a plate
    rides = []
    vz = s[:, :, 5]
    for i in range(n):
        t = 1
        while t < F:
            if vz[t, i] > 420 and vz[t - 1, i] <= 420 and alive[t, i] and alive[t - 1, i] and not ended[t - 1, i]:
                if not len(z["pads"]):
                    break
                d = np.hypot(z["pads"][:, 0] - s[t, i, 0], z["pads"][:, 1] - s[t, i, 1])
                k = int(d.argmin())
                if d[k] < 130 and abs(s[t, i, 2] - z["pads"][k, 2]) < 120:
                    nd, g = node[t - 1, i], goal[t - 1, i]
                    via = z["via"][g, nd] if g >= 0 else np.full(3, np.nan)
                    nx = z["next"][g, nd] if g >= 0 else -1
                    if np.isnan(via[0]) and nx >= 0:
                        via, nx = z["via"][g, nx], z["next"][g, nx]
                    want = bool(np.abs(via - z["pads"][k]).max() < 1) if not np.isnan(via[0]) else False
                    e = min(F, t + 120)
                    stop = np.nonzero(ended[t:e, i] | ~alive[t:e, i])[0]
                    e = t + int(stop[0]) if len(stop) else e
                    up = bool(((s[t:e, i, 6] > 0.5) & (s[t:e, i, 2] > z["pad_dest"][k, 2] - 170)).any())
                    g0 = np.nonzero(s[t + 2:e, i, 6] > 0.5)[0]
                    won = float(R.T[g, nd] - R.T[g, node[t + 2 + g0[0], i]]) if want and len(g0) else -9.0   # (no ground in 3 s: lost)
                    ahead = won - (2 + (int(g0[0]) if len(g0) else 0)) * DT
                    fl = slice(t, t + 2 + int(g0[0]) if len(g0) else e)
                    wp = z["wp"][fl, i]
                    back = (np.hypot(wp[:, 0] - z["pads"][k, 0], wp[:, 1] - z["pads"][k, 1]) < 1) & (np.abs(wp[:, 2] - z["pads"][k, 2]) < 1)
                    has = ~np.isnan(wp[:, 0]) & z["xok"][fl, i]
                    same = goal[fl, i] == g
                    kept = bool((goal[t:t + 3 + (int(g0[0]) if len(g0) else 0), i] == g).all())
                    rides.append(dict(pad=k, want=want, kept=want and kept, up=up, nearer=won > 0.0, ahead=ahead, frames=int((has & same).sum()) if want else 0,
                                      back=int((back & has & same).sum()) if want else 0))
                t += 40
            else:
                t += 1
    # the hops before a throw: the first waypoint a pad's plate on one frame, its landing on the next, with no throw between
    flips, shown = 0, 0
    for k in range(len(z["pads"])):
        on = np.abs(z["wp"] - z["pads"][k]).max(2) < 1
        shown += int(on.sum())
        away = on[:-1] & ~on[1:] & (goal[:-1] == goal[1:]) & alive[1:] & z["xok"][1:] & ~ended[:-1] & (z["wp"][1:, :, 2] > z["pads"][k, 2] + 60)
        flips += int((away & (vz[1:] <= 420)).sum())
    return dict(items=items, rides=rides, seats_min=float(F * n * DT / 60.0), flips=flips, shown=shown)


def add(reps):
    items, rides = {}, []
    for r in reps:
        rides += r["rides"]
        for k, a in r["items"].items():
            b = items.setdefault(k, {})
            for x, v in a.items():
                b[x] = b.get(x, [] if isinstance(v, list) else 0) + v
    return dict(items=items, rides=rides, seats_min=sum(r["seats_min"] for r in reps), flips=sum(r["flips"] for r in reps),
                shown=sum(r["shown"] for r in reps))


def line(a):
    import numpy as np
    q = max(1, a["quiet"])
    return "{:5d} {:6.1%} {:6.2f} {:6.2f} {:6.2f} {:6.0f} {:6.1%} {:6.1%}".format(
        a["trips"], a["there"] / max(1, a["trips"]), float(np.median(a["secs"])) if a["secs"] else float("nan"),
        float(np.median(a["ratio"])) if a["ratio"] else float("nan"), a["gain"] / max(1e-6, a["gain_t"]), a["speed"] / q, a["still"] / q,
        a["noway"] / max(1, a["on"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", nargs="?")
    ap.add_argument("--save", default=None)
    ap.add_argument("--maps", default=ALL_MAPS)
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--matches", type=int, default=2)
    ap.add_argument("--seeds", default="11")
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--out", required=False)
    ap.add_argument("--child", nargs=7)
    a = ap.parse_args()
    if a.child:
        t, s, m, seed, k, f, o = a.child
        child(t, s, m, int(seed), int(k), int(f), o)
        return
    sys.path.insert(0, ROOT)
    import numpy as np
    from tests.d30 import common as C
    from tests.f30.cf_drive import SAVE
    main_ = C.setup()
    save = os.path.abspath(a.save or os.path.join(main_, SAVE))
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    os.makedirs(a.out, exist_ok=True)
    todo = [(w, t, m, int(s)) for m in a.maps.split(",") for s in a.seeds.split(",")
            for w, t in (("before", os.path.abspath(a.ref)), ("after", ROOT))]
    run, t0 = [], time.time()
    files = {}
    while todo or run:
        while todo and len(run) < a.jobs:
            w, t, m, s = todo.pop(0)
            o = os.path.join(a.out, "{}_{}_{}.npz".format(w, m, s))
            files.setdefault((w, m), []).append(o)
            if os.path.exists(o):
                continue
            run.append((o, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", t, save, m, str(s), str(a.matches),
                                             str(int(a.minutes * 60 / DT)), o], cwd=t, env=env_, creationflags=C.child_flags(),
                                            stdout=open(o + ".log", "w"), stderr=subprocess.STDOUT)))
        time.sleep(1)
        run = [r for r in run if r[1].poll() is None]
    print("games played in {:.0f} s; {} in both seats; {} seat-minutes a map and tree".format(
        time.time() - t0, os.path.basename(save), a.minutes * 2 * a.matches * len(a.seeds.split(","))), flush=True)
    R = {}
    for k, fs in files.items():
        miss = [f for f in fs if not os.path.exists(f)]
        if miss:
            print("FAILED", miss, open(miss[0] + ".log").read()[-1500:])
            continue
        R[k] = add([read(f, k[1]) for f in fs])
    print("map             item  tree    trips there%   secs  ratio   gain  speed  still  noway")
    for m in a.maps.split(","):
        labs = sorted(set().union(*[set(R[(w, m)]["items"]) for w in ("before", "after") if (w, m) in R]))
        for x in labs + ["ALL"]:
            for w in ("before", "after"):
                r = R.get((w, m))
                if r is None:
                    continue
                it = r["items"]
                if x == "ALL":
                    b = add([dict(items={"ALL": v}, rides=[], seats_min=0, flips=0, shown=0) for v in it.values()])["items"].get("ALL")
                else:
                    b = it.get(x)
                if b:
                    print("{:15s} {:5s} {:7s}{}".format(m, x, w, line(b)))
    print("\nmap             tree    rides/10min  up%   wanted/10min  kept% nearer% ahead | wanted rides' flight frames with a way, of them shown the plate | "
          "plate shown frames, shown then the landing without a throw")
    for m in a.maps.split(","):
        for w in ("before", "after"):
            r = R.get((w, m))
            if r is None:
                continue
            rd, wr = r["rides"], [x for x in r["rides"] if x["want"]]
            f, kp = max(1, sum(x["frames"] for x in wr)), [x for x in wr if x["kept"]]
            print("{:15s} {:7s} {:6.2f} {:7.0%} {:9.2f} {:7.0%} {:6.0%} {:6.2f} | {:5d} {:6.1%} | {:6d} {:4d}".format(
                m, w, 10 * len(rd) / r["seats_min"], sum(x["up"] for x in rd) / max(1, len(rd)), 10 * len(wr) / r["seats_min"],
                len(kp) / max(1, len(wr)), sum(x["nearer"] for x in kp) / max(1, len(kp)), float(np.median([x["ahead"] for x in kp] or [0.0])), f, sum(x["back"] for x in wr) / f,
                r["shown"], r["flips"]))
    json.dump({"{} {}".format(*k): dict(v, rides=len(v["rides"])) for k, v in R.items()}, open(os.path.join(a.out, "read.json"), "w"))


if __name__ == "__main__":
    main()
