"""(BUG-1 to BUG-5, W-234; CLAUDE.md rules 8 and 9) The main route and the movement network find their ways on one walking graph, and its jump
pads and teleporters do in the engine what their links say. Feeds the decision: may his legs' inputs be read on the movement network's field
(game/movement_nav.py NavField) while the goal's inputs and pay are read on the main route's (game_base3_route.RouteField)? Whether the
ways can be gone end to end: tests/d30/test_ways_walked.py.

    python -m tests.d30.test_legs_graph [--ref <tree>] [--maps a,b] [--jobs 10]

Each map in a process of its own (below normal, no window), its game built from the settings file:
  one graph   without the open jumps both fields hold the same links, at the same seconds, entered at the same places, and the same dead
              points (a key over all of them: ways_between.graph_key); the nearest point of the movement network's field is never a dead one
  hazards     no link passes over lava or slime, and no recorded flight is a jump pad's ride
  the pads    in the map's own engine, a player is run at every plate from every standing point in use round it and from up to twelve sides
              250 units out, running and hopping (Quake Live's chained jumps with it), and steered for the one place the movement network is
              shown: the plate until movement_nav.pad_thrown says the pad has him, then the link's landing. Every linked point's run is
              thrown, and no unlinked one's; he stands within AT_IT units of the landing, on its floor, on at least STOOD of the flights
              (STOOD_FAR for a pad's further landings); the flights' median is within SECONDS of the link's seconds less the walk; he is shown
              the plate on every frame before the throw and the landing on every frame after it until he is under it or stands
              (of the flights that brought him there); from the
              landing every item the main route reaches from the plate is reached without the pad
  teleporters the same runs at every entrance: every linked point's run goes in, and no unlinked one's; he stands within AT_IT units of
              the link's end; every item is reached from there
  reach       for every item, every standing point the main route reaches it from, the movement network's field reaches it from too
  seconds     the share of those points whose way is over 1 s, and over 3 s, longer than the main route's: at most LONGER_1 and none
  directions  the first steps (the plate or the entrance where the step goes through one) point the same way: over 90 degrees apart on at
              most OPPOSED of the points (the two fields still take their nearest point to an item and their jumps' ends their own way)
--ref: another tree's numbers beside this one's in the table."""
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

LONGER_1, OPPOSED = 0.01, 0.01
AT_IT, STOOD, STOOD_FAR, SECONDS = 64.0, 0.95, 0.85, 0.1
KEEP = ("nodes", "valid", "T", "next", "next_kind", "via", "goals", "jlink", "jd", "ji")


def child(tree, name, out):
    """one map's two graphs in the tree given, read by name (an older tree's field has no pads)"""
    sys.path[:0] = [tree, os.path.join(tree, "game")]
    sys.dont_write_bytecode = True
    import numpy as np
    import duel_env_ffa as E
    env = E.new_game(name, 1, 1)
    R = env.route_o if env.route_o is not None else env.route
    L = env._legs_field_o() if env.route_o is not None else env.t_field
    n_goals = len(env.t_nav[1])
    item = env.item_pos[np.array(env.route_item)]            # (which of the network's goals is each item: as _move_teach's t_route)
    d = env.teacher.goal_pos[None, :n_goals, :] - item[:, None, :]
    d = np.hypot(d[:, :, 0], d[:, :, 1]) + 1e6 * (np.abs(d[:, :, 2]) > 128.0)
    rep = dict(R={k: getattr(R, k) for k in ("nodes", "dead", "T", "next", "via", "goals")}, L={k: getattr(L, k) for k in KEEP},
               labels=list(env.route_goal), row=np.where(d.min(1) < 48.0, d.argmin(1), -1))
    if os.path.exists(os.path.join(tree, "game", "map_graph.py")):
        import map_graph as MG
        import movement_nav as MN
        import ways_between as WB
        G, A, B = MG.graph(env.w, env.route.nav_path, env.spawns), env.route, env.teacher.field
        rep["key"] = (WB.graph_key(A), WB.graph_key(B), A._enter is B._enter)
        rep["n_links"] = len(G.links)
        rep["dead_near"] = int(G.dead[L.locate(G.nodes)[0]].sum())
        air = [(a, b) for a, b, _, kind in G.links if kind == "air" and (a, b) not in G.enter]
        over = MG.over_hazard(env.w, G.nodes, air)
        rep["over"] = (int(over.sum()), G.over_hazard)
        up = [(a, b) for a, b in air if G.nodes[b][2] - G.nodes[a][2] > 104.0 and any(np.hypot(*(G.nodes[a][:2] - p[:2])) < 300.0 for p, _ in G.pads)]
        rep["ride_links"] = (len(up), G.rides)
        rep["rides"] = [rides(env.w, R, G, m, k, MN, np) for m in G.measured if m["kind"] == "pad" for k in range(len(m["landings"]))]
        rep["teles"] = [teles(env.w, R, G, m, np) for m in G.measured if m["kind"] == "tele"]
    with open(out, "wb") as fh:
        pickle.dump(rep, fh)


def starts_of(w, R, G, M, near, near_z, np):
    """where the runs at a plate or an entrance start: [(linked or not, point)] for the standing points in use round it, then (None, point) for
    up to twelve sides 250 units out with a clear way on the floor"""
    import map_graph as MG
    nodes, place = G.nodes, M["place"]
    out = [(a in M["starts"], nodes[a]) for a in M["near"] if not G.dead[a]]
    for az in range(0, 360, 30):
        want = place + np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0]) * 250.0
        d = np.linalg.norm((nodes - want) * (1.0, 1.0, 2.0), axis=1) + 1e6 * G.dead
        k = int(d.argmin())
        to = np.array([place[0], place[1], nodes[k][2] + 1.0], np.float32)
        if d[k] < 100.0 and w.trace(nodes[k] + (0, 0, 1), to, *MG.BOX)["fraction"] > 0.7:
            out.append((None, nodes[k]))
    return out


def leads(R, place, land, np):
    """seconds from a landing to every item of the main route, with no step through this pad or teleporter"""
    import ways_between as WB
    off = [[e for e in links if not (int(e[0]), b) in R._enter or np.abs(np.asarray(R._enter[int(e[0]), b]) - place).max() > 1e-3]
           for b, links in enumerate(R.radj)]
    reached = np.nonzero(~R.dead)[0]
    return [float(WB.search(off, int(R.locate(R.goals[g][None])[0]), len(R.nodes))[0][land]) for g in range(len(R.goals)) if (R.T[g, reached] < 1e8).mean() > 0.5]


def teles(w, R, G, M, np):
    """one teleporter: the runs at its entrance in the engine -> counts and places"""
    import map_graph as MG
    to, after = M["landings"][0] if M["landings"] else (-1, 0.0)
    starts = starts_of(w, R, G, M, MG.TELE_NEAR, 1e9, np)
    rep = dict(place=M["place"], to=M["to"], node=to, end=G.nodes[to], points=sum(a is not None for a, _ in starts), linked=sum(a is True for a, _ in starts),
               after=after, wrong=[], out=[], sides=[0, 0])
    for linked, start in starts:
        ride = MG.tele_ride(w, MG.free_at(w, start), M["place"])
        if linked is None:
            rep["sides"][0] += ride is not None
            rep["sides"][1] += 1
        elif (ride is not None) != linked:
            rep["wrong"].append(start.round().tolist())
        if ride is not None:
            rep["out"].append(ride[:2])
    rep["leads"] = leads(R, M["place"], to, np) if to >= 0 else [1e9]
    return rep


def rides(w, R, G, M, which, MN, np):
    """one pad and one of its landings: the runs at its plate in the engine (the module's text) -> counts, places and seconds"""
    import map_graph as MG
    plate, (land, link_s) = M["place"], M["landings"][which]
    landing = G.nodes[land]
    starts = starts_of(w, R, G, M, MG.PAD_NEAR, MG.PAD_NEAR_Z, np)
    ring = sum(a is not None for a, _ in starts)
    rep = dict(plate=plate, landing=landing, node=int(land), which=which, points=ring, linked=sum(a is True for a, _ in starts), link_s=link_s, sides=len(starts) - ring,
               wrong=[], flights=[], free=[], before=0, before_landing=0, after=0, after_plate=0, vz=0.0)
    for is_linked, start in starts:
        at = MG.free_at(w, start)
        for hop in (False, True):
            for steer in (True, False):
                w.reset(0, at, (0, 0, 0), 0.0)
                thrown, out, shown = -1, None, [0, 0]
                for t in range(240):
                    s = w.state()[0]
                    says = bool(MN.pad_thrown(s[None, :3], s[None, 5], s[None, 6], plate[None], landing[None])[0])
                    if steer and thrown < 0:
                        rep["before"] += 1
                        rep["before_landing"] += says
                    elif steer and s[6] < 0.5 and (s[5] > 0 or s[2] >= landing[2] - 22.0):
                        shown[0] += 1
                        shown[1] += not says
                    show = landing if says else plate
                    if thrown < 0:
                        d = show[:2] - s[:2]
                    else:                                    # (he presses the way he would miss the place he is shown by)
                        left = (s[5] + np.sqrt(max(s[5] ** 2 + 1600.0 * (s[2] - show[2]), 0.0))) / 800.0
                        d = show[:2] - (s[:2] + s[3:5] * left)
                    mv = np.array([127 if thrown < 0 or (steer and np.hypot(*d) > 8.0) else 0, 0, 127 if hop and thrown < 0 and t % 2 else 0], np.int8)
                    view = np.array([0.0, np.degrees(np.arctan2(d[1], d[0]))], np.float32)
                    for ms in (8, 8, 9):
                        w.step_one(0, mv, view, ms)
                    z0, s = s[5], w.state()[0]
                    if thrown < 0 and s[5] - z0 > 300.0 and s[5] > 420.0:
                        thrown = t
                    elif thrown < 0:
                        rep["vz"] = max(rep["vz"], float(s[5]))
                        if t > 60:
                            break
                    elif s[6] > 0.5:
                        out = (s[:3].copy(), (t - thrown) * 0.025)
                        break
                if is_linked is not None and not hop and steer and (thrown >= 0) != is_linked:
                    rep["wrong"].append(start.round().tolist())
                if out is not None and MG._at(out[0], landing) and out[1] < link_s + 0.4:   # (a flight that bumped its head and came down
                    rep["after"] += shown[0]                                                  # is shown the plate again, and is right to be)
                    rep["after_plate"] += shown[1]
                if thrown >= 0:
                    rep["flights" if steer else "free"].append(out)
    rep["leads"] = leads(R, plate, land, np)
    return rep


def numbers(D):
    """a map's numbers, all items together and by item: points the main route reaches the item from, of them without a way on the movement
    graph, over 1 s and over 3 s longer, first steps over 90 degrees apart (of the points where both have one)"""
    import numpy as np
    R, L = D["R"], D["L"]
    nodes = R["nodes"]
    live = np.nonzero(~R["dead"])[0]

    def step(F, g):
        nx = F["next"][g, live]
        to = np.where((nx >= 0)[:, None], nodes[np.maximum(nx, 0)], F["goals"][g])
        if F["via"] is not None:
            to = np.where(np.isnan(F["via"][g, live][:, :1]), to, F["via"][g, live])
        d = (to - nodes[live])[:, :2]
        return d, np.hypot(d[:, 0], d[:, 1]), nx >= 0
    items = []
    for g, lab in enumerate(D["labels"]):
        row = int(D["row"][g])
        if row < 0:
            items.append((lab, None))
            continue
        a, b = R["T"][g, live], L["T"][row, live]
        has, both = a < 1e8, (a < 1e8) & (b < 1e8)
        (u, nu, su), (v, nv, sv) = step(R, g), step(L, row)
        m = both & su & sv & (nu > 1.0) & (nv > 1.0)
        items.append((lab, np.array([has.sum(), (has & ~both).sum(), (both & (b > a + 1.0)).sum(), (both & (b > a + 3.0)).sum(),
                                     (m & ((u * v).sum(1) < 0)).sum(), m.sum()], np.int64)))
    return items, sum(x for _, x in items if x is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--child", nargs=3, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    C.setup()
    if a.child:
        child(*a.child)
        return
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="legs_graph_")
    todo = [(w, t, m) for m in a.maps.split(",") for w, t in (("before", a.ref and os.path.abspath(a.ref)), ("now", ROOT)) if t]
    run, D = [], {}
    while todo or run:
        while todo and len(run) < a.jobs:
            w, t, m = todo.pop(0)
            out = os.path.join(tmp, "{}_{}.pkl".format(w, m))
            run.append((w, m, out, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", t, m, out], cwd=t,
                                                    stdout=subprocess.DEVNULL, stderr=open(out + ".err", "w"), creationflags=C.child_flags())))
        time.sleep(0.5)
        for r in [r for r in run if r[3].poll() is not None]:
            run.remove(r)
            if os.path.exists(r[2]):
                D[r[0], r[1]] = pickle.load(open(r[2], "rb"))
            else:
                C.check(False, "{} {}: the map's process failed: {}".format(r[0], r[1], open(r[2] + ".err").read()[-1200:]))
    print("share of the points the main route reaches the item from: no way | over 1 s longer | over 3 s longer | first step over 90 degrees apart")
    for m in a.maps.split(","):
        for w in ("before", "now"):
            if (w, m) in D:
                items, x = numbers(D[w, m])
                row = lambda x: "{:6.2%} {:6.2%} {:6.2%} {:6.2%}".format(x[1] / x[0], x[2] / x[0], x[3] / x[0], x[4] / max(1, x[5])) if x[0] else "none"   # noqa: E731
                print("{:15s} {:7s} all  {}".format(m, w, row(x)))
                print("                " + "; ".join("{} {}".format(lab, "no goal" if x_ is None else row(x_)) for lab, x_ in items))
    for m in a.maps.split(","):
        if ("now", m) not in D:
            continue
        d = D["now", m]
        items, x = numbers(d)
        C.check(d["key"][0] == d["key"][1] and d["key"][2], "{}: both fields hold the same {} links, places and dead points".format(m, d["n_links"]))
        C.check(d["dead_near"] == 0, "{}: the movement network's nearest point is never a dead one".format(m))
        C.check(d["over"][0] == 0 and d["ride_links"][0] == 0, "{}: no link over lava or slime ({} recorded ones left out), none that is a pad's ride "
                "({} left out)".format(m, d["over"][1], d["ride_links"][1]))
        C.check(all(x_ is not None for _, x_ in items) and x[1] == 0, "{}: every item is one of the movement network's goals, and its field reaches it from "
                "every one of the main route's {} points".format(m, x[0]))
        C.check(x[2] <= LONGER_1 * x[0] and x[3] == 0, "{}: ways over 1 s longer {:.2%} (at most {:.0%}), over 3 s {}".format(
            m, x[2] / x[0], LONGER_1, x[3]))
        C.check(x[4] <= OPPOSED * x[5], "{}: first steps over 90 degrees apart {:.2%} (at most {:.0%})".format(m, x[4] / x[5], OPPOSED))
        for k, r in enumerate(d["teles"]):
            at = np.array([p[0] for p in r["out"]]).reshape(-1, 3)
            off = np.hypot(*(at[:, :2] - r["end"][:2]).T)
            print("  {} teleporter {}: entrance {}, out at {}, link's end {} {}; {} of {} points round it linked, {} of {} sides run in; stands {:.0f} units from the "
                  "link's end at most, {:.2f} s after; from there to the items {:.1f} to {:.1f} s".format(
                      m, k, r["place"].round().tolist(), r["to"].round().tolist(), r["node"], r["end"].round().tolist(), r["linked"], r["points"], *r["sides"],
                      float(off.max()), r["after"], min(r["leads"]), max(r["leads"])))
            C.check(not r["wrong"] and r["linked"] > 0, "{} teleporter {}: a run from every linked point goes in, from no other (not so: {})".format(m, k, r["wrong"]))
            C.check(off.max() < AT_IT and np.abs(at[:, 2] - r["end"][2]).max() < 24.0 and max(r["leads"]) < 1e8,
                    "{} teleporter {}: he stands at the link's end, and it leads on to the items".format(m, k))
        for r in d["rides"]:
            k = "{}{}".format([tuple(p["plate"]) for p in d["rides"] if p["which"] == 0].index(tuple(r["plate"])), "" if r["which"] == 0 else " landing {}".format(r["which"] + 1))
            near = [p is not None and np.hypot(*(p[0][:2] - r["landing"][:2])) < AT_IT and abs(p[0][2] - r["landing"][2]) < 24.0 for p in r["flights"]]
            secs = float(np.median([p[1] for p in r["flights"] if p is not None]))
            free = [p for p in r["free"] if p is not None]
            up = [p for p in free if abs(p[0][2] - r["landing"][2]) < 24.0]
            print("  {} pad {}: plate {}, landing point {} {}; {} of {} points round it linked; link {:.2f} s + the walk; {} steered flights: {} stand at it "
                  "(median {:.2f} s); {} with no key in the air: {} come down on its floor, median {:.0f} units from it, {:.2f} s; from the landing to the "
                  "items {:.1f} to {:.1f} s".format(m, k, r["plate"].round().tolist(), r["node"], r["landing"].round().tolist(), r["linked"], r["points"],
                                                    r["link_s"], len(near), sum(near), secs, len(r["free"]), len(up),
                                                    float(np.median([np.hypot(*(p[0][:2] - r["landing"][:2])) for p in up])) if up else -1,
                                                    float(np.median([p[1] for p in up])) if up else -1, min(r["leads"]), max(r["leads"])))
            C.check(not r["wrong"], "{} pad {}: a run from every linked point is thrown, from no other ({} and {} sides; not so: {})".format(
                m, k, r["points"], r["sides"], r["wrong"]))
            C.check(np.mean(near) >= (STOOD if r["which"] == 0 else STOOD_FAR), "{} pad {}: he stands within {:.0f} units of the link's landing on {} of {} flights".format(
                m, k, AT_IT, sum(near), len(near)))
            C.check(abs(secs - r["link_s"]) <= SECONDS, "{} pad {}: the flight's median {:.2f} s, the link's {:.2f}".format(m, k, secs, r["link_s"]))
            C.check(r["before_landing"] == 0 and r["after_plate"] == 0, "{} pad {}: the plate on all {} frames before the throw (fastest rise {:.0f}; {} not), "
                    "the landing on all {} of the flight up to it ({} not)".format(m, k, r["before"], r["vz"], r["before_landing"], r["after"], r["after_plate"]))
            C.check(max(r["leads"]) < 1e8, "{} pad {}: the landing leads on to every item without the pad".format(m, k))
    C.finish()


if __name__ == "__main__":
    main()
