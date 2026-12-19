"""(BUG-1 to BUG-5, W-234; CLAUDE.md rule 8) Every way the maps' graph gives can be gone by a player, end to end in the engine. Feeds the
decision: are the ten maps' walking graphs (game/map_graph.py) right, or does a way lead to a wall, a ledge or a pad nobody gets up by?

    python -m tests.d30.test_ways_walked [--maps a,b] [--jobs 10] [--out file.pkl]

On each map a plain runner goes every way from every spawn point to every item, by the main route's field and by the movement network's,
first their ways on the walking graph alone, then the ways a game plays, with the map's open jumps (JUMP_OPEN). He holds forward at 320
units a second, steers in the air as far as the game lets him, and never strafe jumps. He goes link by link from where the last one left
him:
  walk              at the next point; where that fails, with the jumps below
  air               the first of these that brings him there in 1.5 times the link's seconds, or else the quickest: no jump, one at the edge or the wall before him, one at once, two
                    in a row; then the same from a stand at the link's first point, from a run-up of 120 units behind it, and from a running start at
                    the point (320 or 200 units a second, 24 sides); last SEARCH - 192 tries with keys by the dice
  pad, teleporter   at the plate or the entrance until it takes him, then at the link's end
  an open jump      as an air link; where a plain runner does not make it, it is noted and he goes on by the walking graph alone (the pros'
                    jumps need a strafe jump's speed, which is the movement network's: tests/d30/measure_legs_trips.py)
He is AT a point within 36 units of it, at its height. A link nobody can make ends the trip, and is named.
Passes when every way on the walking graph alone arrives, and none takes over SLOW times the graph's seconds and SLOW_S longer. The table gives the ways, the seconds against the graph's, the links that failed and the links that needed more than running."""
import argparse
import os
import pickle
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

AT, AT_Z, SLOW, SLOW_S = 36.0, 26.0, 1.5, 1.0
KEYS = ("none", "edge", "once", "twice")
SEARCH = 2 * 24 * len(KEYS) + 300                           # the tries of a link with a running start


class Runner:
    """player 0 of the world, run by keys a frame at a time"""

    def __init__(self, world):
        import numpy as np
        import map_graph as MG
        self.np, self.MG, self.w, self.frames = np, MG, world, 0
        self.s = world.state()[0]

    def put(self, place):
        at = self.MG.free_at(self.w, place)
        self.w.reset(0, at if at is not None else place, (0, 0, 0), 0.0)
        self.s = self.w.state()[0]

    def frame(self, way, forward, jump):
        np = self.np
        move = np.array([127 if forward else 0, 0, 127 if jump else 0], np.int8)
        view = np.array([0.0, np.degrees(np.arctan2(way[1], way[0]))], np.float32)
        for ms in self.MG.STEPS:
            self.w.step_one(0, move, view, ms)
        self.s = self.w.state()[0]
        self.frames += 1

    def at(self, place, near=AT):
        return float(self.np.hypot(*(place[:2] - self.s[:2]))) < near and abs(float(self.s[2] - place[2])) < AT_Z

    def steer(self, to):
        """in the air: the way he would miss the place by"""
        np, s = self.np, self.s
        left = (s[5] + np.sqrt(max(s[5] * s[5] + 1600.0 * (s[2] - to[2]), 0.0))) / 800.0
        return to[:2] - (s[:2] + s[3:5] * left)

    def edge(self, way):
        """no floor, or a wall or a step, 28 units before him"""
        np, s = self.np, self.s
        u = way / max(float(np.hypot(*way)), 1.0) * 28.0
        box = self.MG.BOX
        feet = np.array([s[0], s[1], s[2] + 1.0], np.float32)
        on = np.array([s[0] + u[0], s[1] + u[1], s[2] + 1.0], np.float32)
        if self.w.trace(feet, on, *box)["fraction"] < 1.0:
            return True
        return self.w.trace(on, on - np.array([0, 0, 25.0], np.float32), *box)["fraction"] >= 1.0

    def go(self, to, keys, seconds, near=AT):
        """to a place -> he is there within the seconds"""
        np, jumps, up = self.np, 0, False
        for _ in range(int(seconds * 40)):
            if self.at(to, near):
                return True
            s = self.s
            ground = s[6] > 0.5
            way = to[:2] - s[:2] if ground else self.steer(to)
            jump = ground and not up and (keys == "once" and jumps < 1 or keys == "twice" and jumps < 2
                                          or keys == "edge" and jumps < 1 and self.edge(way))
            self.frame(way, float(np.hypot(*way)) > 8.0, jump)
            jumps, up = jumps + bool(jump), bool(jump)
        return self.at(to, near)

    def link(self, a, b, kind, via, seconds, near=AT):
        """one link from where he is -> how he made it, or None"""
        limit = 2.0 * seconds + 1.0
        if kind in ("pad", "tele"):
            for how in ("run", "stand"):
                if how == "stand":
                    self.put(a)
                for _ in range(60):
                    before = self.s
                    self.frame(via[:2] - before[:2], True, False)
                    if (self.np.linalg.norm(self.s[:3] - before[:3]) > 100.0) if kind == "tele" else (self.s[5] - before[5] > 300.0):
                        if self.go(b, "none", limit, near):
                            return how
                        break
            return None
        kept, frames = self.w.player_copy(0), self.frames
        for start in ("run", "stand", "run-up") if a is not None else ("run",):
            best = None
            for keys in KEYS:
                self.w.player_put(0, kept)
                self.s, self.frames = self.w.state()[0], frames
                if start != "run":
                    self.put(a)
                if start == "run-up":
                    u = (a - b)[:2]
                    self.go(a + self.np.append(u / max(float(self.np.hypot(*u)), 1.0) * 120.0, 0.0), "none", 0.6)
                    if not self.s[6] > 0.5:
                        continue
                if self.go(b, keys, limit, near):
                    if best is None or self.frames < best[0]:
                        best = (self.frames, self.w.player_copy(0), start + ", " + keys)
                    if (self.frames - frames) * 0.025 < 1.5 * seconds:
                        break
            if best is not None:
                self.w.player_put(0, best[1])
                self.s, self.frames = self.w.state()[0], best[0]
                return best[2]
        if a is None:
            return None
        np, rng, room = self.np, self.np.random.default_rng(0), self.MG.free_at(self.w, a)
        straight = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        for k in range(0 if room is None else SEARCH):       # a running start from every side, then keys by the dice
            far = k // (24 * len(KEYS))
            speed, side = ((320.0, 200.0)[far], k // len(KEYS) % 24 * np.pi / 12.0) if far < 2 else (rng.uniform(0, 320), rng.uniform(0, 2 * np.pi))
            self.w.reset(0, room, (speed * np.cos(side), speed * np.sin(side), 0.0), 0.0)
            self.s, self.frames = self.w.state()[0], frames
            if far < 2:
                if self.go(b, KEYS[k % len(KEYS)], limit, near):
                    return "running start, " + KEYS[k % len(KEYS)]
                continue
            while self.frames < frames + limit * 40:
                turn, jump = rng.normal() * 1.2 if rng.random() < 0.5 else None, rng.random() < 0.5
                for t in range(rng.integers(2, 9)):
                    way = np.array([np.cos(straight + turn), np.sin(straight + turn)]) if turn is not None else b[:2] - self.s[:2] if self.s[6] > 0.5 else self.steer(b)
                    self.frame(way, True, jump and t % 2 == 0)
                    if self.at(b, near):
                        return "running start, dice"
        self.put(a)
        return None


def trip(run, start, F, g, goal, nodes, kinds, plain):
    """one way: from a spawn point to an item (its place: goal) by the field F -> a record. plain: (field, goal) to go on by where an open jump fails"""
    np = run.np
    run.put(start)
    run.frames = 0
    node = int(np.asarray(F["locate"](run.s[None, :3])).reshape(-1)[0])
    out = dict(graph=float(F["T"][g, node] + np.linalg.norm(nodes[node] - run.s[:3]) / 320.0), how=[], jumps=[], lost=(0.0, None, 0.0, 0.0))
    if F["T"][g, node] > 1e8:
        return dict(out, none=True)
    a, b, kind, via, secs = None, nodes[node], "walk", None, float(np.linalg.norm(nodes[node] - run.s[:3])) / 320.0
    while True:
        began = run.frames
        got = run.link(a, b, kind, via, secs)
        took = (run.frames - began) * 0.025
        if took - secs > out["lost"][0]:                     # (the link the most time is lost on)
            out["lost"] = (took - secs, (None if a is None else node_a, node, kind), took, secs)
        if got is None and kind == "jump" and plain:
            out["jumps"].append((F["ids"][jump], False))
            F, g, plain = plain[0], plain[1], None
            run.put(a)
            b, got = a, "run, none"
        elif kind == "jump" and got:
            out["jumps"].append((F["ids"][jump], True))
        if got is None:
            return dict(out, failed=(node_a, node, kind), at=run.s[:3].copy())
        if got not in ("run", "run, none"):
            out["how"].append((None if a is None else node_a, node, kind, got))
        if b is a:
            node = node_a
        nx = int(F["next"][g, node])
        if nx < 0:
            break
        node_a, node, a, b = node, nx, nodes[node], nodes[nx]
        v = F["via"][g, node_a]
        jump = int(F["jlink"][g, node_a]) if F["jlink"] is not None else -1
        secs = float(F["T"][g, node_a] - F["T"][g, nx])
        via = None if np.isnan(v[0]) else v
        kind = "jump" if jump >= 0 else kinds[node_a, node][0] if via is None else kinds[node_a, node][1]
    d = float(np.linalg.norm(goal - run.s[:3]))
    if run.link(None, goal, "walk", None, d / 320.0, near=40.0) is None:
        return dict(out, failed=(node, -1, "item"), at=run.s[:3].copy())
    out["graph"] += float(np.linalg.norm(goal - nodes[node])) / 320.0
    return dict(out, seconds=run.frames * 0.025)


def child(name, out):
    import numpy as np
    import duel_env_ffa as E
    import map_graph as MG
    env = E.new_game(name, 1, 1)
    G = MG.graph(env.w, env.route.nav_path, env.spawns)
    nodes = G.nodes
    teles = [t[0] for t in G.teles]
    kinds = {}
    for a, b, s, kind in G.links:
        e = G.enter.get((a, b))
        kinds[a, b] = (kind, None if e is None else "tele" if any(np.abs(e - t).max() < 1e-3 for t in teles) else "pad")
    n_goals = len(env.t_nav[1])
    item = env.item_pos[np.array(env.route_item)]
    d = env.teacher.goal_pos[None, :n_goals, :] - item[:, None, :]
    row = (np.hypot(d[:, :, 0], d[:, :, 1]) + 1e6 * (np.abs(d[:, :, 2]) > 128.0)).argmin(1)
    main = lambda F: dict(T=F.T, next=F.next, via=F.via, jlink=getattr(F, "jlink", None), locate=F.locate,   # noqa: E731
                          ids=[j["id"] for j in getattr(F, "jumps", [])])
    legs = lambda F: dict(T=F.T, next=F.next, via=F.via, jlink=F.jlink, locate=lambda p: F.locate(p)[0],   # noqa: E731
                          ids=[j["id"] for j in F.jumps])
    fields = {"main": (main(env.route), None), "legs": (legs(env.teacher.field), None)}
    if env.route_o is not None:
        fields["main, jumps"] = (main(env.route_o), "main")
        fields["legs, jumps"] = (legs(env._legs_field_o()), "legs")
    run, rep = Runner(env.w), dict(trips=[], items=list(env.route_goal), nodes=nodes)
    rep["open"] = [(int(k), env.jumps[k]["id"], env.jumps[k]["need"]) for k in range(len(env.jumps)) if env.jumps[k]["id"] in env.jump_open]
    done = {}
    for which, (F, plain) in fields.items():
        for sp, spawn in enumerate(np.asarray(env.spawns, np.float32)):
            for g in range(len(env.route_item)):
                gi = int(row[g]) if which.startswith("legs") else g
                path = [int(np.asarray(F["locate"](spawn[None])).reshape(-1)[0])]
                while F["next"][gi, path[-1]] >= 0:
                    path.append(int(F["next"][gi, path[-1]]))
                key = (sp, g) + tuple(path) + tuple(int(F["jlink"][gi, p]) if F["jlink"] is not None else -1 for p in path)
                if key not in done:
                    done[key] = trip(run, spawn, F, gi, env.item_pos[env.route_item[g]], nodes, kinds, plain and (fields[plain][0], gi))
                rep["trips"].append((which, sp, g, done[key]))
    with open(out, "wb") as fh:
        pickle.dump(rep, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default=None, help="keep every trip's record in this file")
    ap.add_argument("--child", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    C.setup()
    if a.child:
        child(*a.child)
        return
    import numpy as np
    from collections import Counter
    tmp, todo, run, D = tempfile.mkdtemp(prefix="ways_walked_"), a.maps.split(","), [], {}
    while todo or run:
        while todo and len(run) < a.jobs:
            m = todo.pop(0)
            out = os.path.join(tmp, m + ".pkl")
            run.append((m, out, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", m, out], cwd=ROOT, stdout=subprocess.DEVNULL,
                                                 stderr=open(out + ".err", "w"), creationflags=C.child_flags())))
        time.sleep(0.5)
        for r in [r for r in run if r[2].poll() is not None]:
            run.remove(r)
            if os.path.exists(r[1]):
                D[r[0]] = pickle.load(open(r[1], "rb"))
            else:
                C.check(False, "{}: the map's process failed: {}".format(r[0], open(r[1] + ".err").read()[-1500:]))
    if a.out:
        pickle.dump(D, open(a.out, "wb"))
    for m in a.maps.split(","):
        if m not in D:
            continue
        rep = D[m]
        print("{}: {} items, {} open jumps (number, speed needed): {}".format(m, len(rep["items"]), len(rep["open"]), [(i, round(n)) for _, i, n in rep["open"]]))
        place = lambda k: "spawn" if k is None else "the item" if k < 0 else "{} {}".format(k, rep["nodes"][k].round().astype(int).tolist())   # noqa: E731
        for which in ("main", "legs", "main, jumps", "legs, jumps"):
            t = [x for x in rep["trips"] if x[0] == which]
            if not t:
                continue
            ways = [x for x in t if not x[3].get("none")]
            got = [x for x in ways if "seconds" in x[3]]
            ratio = np.array([x[3]["seconds"] / x[3]["graph"] for x in got] or [0.0])
            slow = [x for x in got if x[3]["seconds"] > SLOW * x[3]["graph"] and x[3]["seconds"] > x[3]["graph"] + SLOW_S]
            print("  {:12s} {} of {} ways arrive ({} spawns and items without a way); seconds over the graph's: median {:.2f}, worst {:.2f}; {} slow".format(
                which, len(got), len(ways), len(t) - len(ways), float(np.median(ratio)), float(ratio.max()), len(slow)))
            for x in slow[:6]:
                print("      slow: spawn {} to {}: {:.1f} s, the graph's {:.1f}; most lost on {} {} to {}: {:.1f} s, the graph's {:.1f}".format(
                    x[1], rep["items"][x[2]], x[3]["seconds"], x[3]["graph"], x[3]["lost"][1][2], place(x[3]["lost"][1][0]), place(x[3]["lost"][1][1]), *x[3]["lost"][2:]))
            failed = Counter(x[3]["failed"] for x in ways if "failed" in x[3])
            for (p, q, kind), n in failed.most_common(12):
                at = [x[3]["at"].round().astype(int).tolist() for x in ways if x[3].get("failed") == (p, q, kind)][0]
                print("      not made: {} {} to {} ({} ways); he is at {}".format(kind, place(p), place(q), n, at))
            jumps = Counter(j for x in ways for j in x[3]["jumps"])
            if jumps:
                print("      open jumps on these ways, by a plain runner: {}".format(
                    "; ".join("{} {} of {}".format(k, jumps[k, True], jumps[k, True] + jumps[k, False]) for k in sorted({k for k, _ in jumps}))))
            how = Counter((h[2], h[3].split(", ")[0] if h[2] in ("pad", "tele") else h[3]) for x in ways for h in set(x[3]["how"]))
            print("      links on the ways made with more than running: {}".format("; ".join("{} ({}) {}".format(k, h, n) for (k, h), n in how.most_common())))
            if "jumps" not in which:
                C.check(len(got) == len(ways), "{}, {}: every way arrives".format(m, which))
                C.check(not slow, "{}, {}: no way over {} times the graph's seconds and {:.0f} s longer".format(m, which, SLOW, SLOW_S))
    C.finish()


if __name__ == "__main__":
    main()
