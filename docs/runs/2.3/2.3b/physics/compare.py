"""2.3b's physics check: the real game's scripted cases (plugins/physlab.py with PHYSLAB_CASES, records physlab_<map>.jsonl) against the simulator
replaying the same commands from the same start (tools/phys_sim.py, the run's movement switches: train.cmd's QL_*, RL_QL, DUEL_QL, DQ_*, KNOCK_*,
AUTO_HOP=0). Per case and take: the largest distance between the game's and the simulator's place over the case (the trace), at the end, the
largest height difference, the take-offs in each (from the floor, rising over 100 u/s), and the one-frame step's largest error (the simulator put
on the game's state each frame). Within: the end within 16 units and the take-offs equal.
    QLBOT_ROOT=<checkout> python docs/runs/2.3/2.3b/physics/compare.py <out.json> <physlab_<map>.jsonl> ..."""
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))
SW = ["QL_FLOAT=1", "QL_FWD=0", "QL_LAND=1", "QL_JUMP=1", "RL_QL=1", "QL_MOVE=1", "GL_QL=1", "AUTO_HOP=0", "DUEL_QL=1", "DQ_JUMP_MS=50", "DQ_WADE=0.75",
      "DQ_PICK_Z=51", "KNOCK_QL=1", "KNOCK_NOW=1"]


def takeoffs(zs, vz):
    n = 0
    for k in range(1, len(vz)):
        if vz[k] > 100.0 and abs(vz[k - 1]) < 1e-3:
            n += 1
    return n


def main():
    out, srcs = sys.argv[1], sys.argv[2:]
    rows = []
    for src in srcs:
        sim_ = src + ".sim.json"
        sw_ = SW + [x_ for x_ in (os.environ.get("PHYS_SET") or "").split(",") if x_]   # (PHYS_SET=NAME=v,...: a replay under other switches, for a reading only)
        sim_ = src + ".sim{}.json".format(os.environ.get("PHYS_TAG", ""))
        r_ = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "phys_sim.py"), src, sim_] + sw_, capture_output=True, text=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r_.returncode != 0:
            raise SystemExit((r_.stdout + r_.stderr)[-2000:])
        S = {(c["name"], c["rep"]): c for c in json.load(open(sim_))["cases"]}
        for ln in open(src):
            g = json.loads(ln)
            if g["name"] == "warmup":
                continue
            s = S[(g["name"], g["rep"])]
            G, T, O = g["rows"], s["sim"], s["one"]
            n = min(len(G), len(T))
            d = [math.dist(G[k][1:4], T[k][1:4]) for k in range(n)]
            dz = [abs(G[k][3] - T[k][3]) for k in range(n)]
            one = [math.dist(G[k + 1][1:4], O[k][1:4]) for k in range(min(len(G) - 1, len(O)))]
            tg, ts = takeoffs(None, [x[6] for x in G]), takeoffs(None, [x[6] for x in T])
            rows.append(dict(map=g["map"], name=g["name"], rep=g["rep"], frames=n, max_dist=round(max(d), 2), end_dist=round(d[n - 1], 2),
                             max_dz=round(max(dz), 2), one_frame_max=round(max(one), 3) if one else None, takeoffs_game=tg, takeoffs_sim=ts,
                             moved_game=round(math.dist(G[0][1:4], G[n - 1][1:4]), 1), within=bool(d[n - 1] <= 16.0 and tg == ts)))
    for r in rows:
        print("{map} {name} take {rep}: {frames} frames, moved {moved_game} u in the game; place apart at most {max_dist} u (at the end {end_dist}, "
              "height {max_dz}); one-frame step at most {one_frame_max} u; take-offs game {takeoffs_game} sim {takeoffs_sim}: {w}".format(
                  w="within" if r["within"] else "APART", **r))
    json.dump(dict(switches=SW + [x_ for x_ in (os.environ.get("PHYS_SET") or "").split(",") if x_], rows=rows, all_within=all(r["within"] for r in rows)), open(out, "w"), indent=1)
    print("ALL WITHIN" if all(r["within"] for r in rows) else "A MISMATCH")


if __name__ == "__main__":
    main()
