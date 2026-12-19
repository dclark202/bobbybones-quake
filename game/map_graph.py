"""(BUG-1 to BUG-5, W-234) A map's walking graph, made once and used by every field that finds a way on it: the main route's
(game_base3_route.RouteField) and the movement network's (movement_nav.NavField). What a standing point leads to is said here and nowhere
else, so the two can not lead two ways.

The map's file (data/maps/nav_<map>_sim.json) holds what walkers recorded: the points where they stood (the middles of cells 48 units
wide) and the walks and flights between them. From it and from the map's own engine:
  points      a point outside the map, or with its feet in lava or slime, is out; so is one no spawn leads to
  walks       at 320 units a second; a flat one goes both ways
  flights     a jump or a drop as recorded, at the seconds it took; none that passes over lava or slime (the jumps over them a good
              player makes are the pros' jumps: jump_links.py, opened by JUMP_OPEN), and none that a jump pad made
  pads, teleporters   measured: the walkers recorded hardly any ride, and teleporter links from far too far away. A player runs in the
              engine from every point near the plate or the entrance; a point he does not get in from has no link. Where he first
              stands is the link's end; its seconds are the run at 320 and the time from the throw to there
  a pad's landings   in the air he steers, as a person does. The first landing is the standing point nearest the floor under the pad's
              target. A pad reaches more: a point high enough above the plate (LAND_UP) that he can be steered to from every linked point,
              and that is over LAND_GAIN seconds nearer so than by walking on from the landings there are, is a landing too (the nearest
              to the first one first)

graph(world, nav_path, spawns) gives it, kept on the world it was measured in. The player used is put back as he was."""
import heapq
import json

import numpy as np

RUN, GRAVITY = 320.0, 800.0
BOX = (np.array([-15, -15, -24], np.float32), np.array([15, 15, 32], np.float32))   # the player's
CELL = sorted((float(np.hypot(dx, dy)), dx, dy) for dx in range(-24, 25, 8) for dy in range(-24, 25, 8))
HAZARD = 8 | 16                                             # lava, slime (the map's contents flags)
STEPS = (8, 8, 9)                                           # the game's frame, milliseconds
PAD_NEAR, PAD_NEAR_Z = 130.0, 48.0                          # a pad's links start from the floor this near its plate (units, height)
PAD_UNDER = 100.0                                           # its first landing: the standing point nearest this far under its target
PAD_FAR = 500.0                                             # its further landings lie within this of the plate
LAND_UP = 126.0                                             # ... at least this far above it: over the highest jump by two steps, so that
#                                                             his height alone says the pad has him (movement_nav.pad_thrown)
LAND_GAIN = 0.5                                             # ... and are this many seconds nearer by the pad than on foot from the others
LAND_AT, LAND_Z = 48.0, 24.0                                # he stood at a point: within this of it, on its floor
TELE_NEAR = 160.0                                           # a teleporter's links start this near its entrance
GET_IN_FRAMES, FLY_FRAMES = 36, 160                         # the run in (0.9 s), the flight (4 s)
RIDE_UP, RIDE_NEAR = 104.0, 300.0                           # a recorded flight that climbs more than the highest jump (82 units) and a step
#                                                             (22), begun this near a plate, was the pad's


class Graph:
    """nodes [n, 3] float32; dead [n] bool (no way leads into or out of it); links [(from, to, seconds, kind)], kind walk, air (a flight or
    a pad) or tele; enter {(from, to): the pad's plate or the teleporter's entrance, the place to head for}; pads, teles: what was measured
    of each; over_hazard, rides: the recorded flights left out"""


def free_at(world, point):
    """where in a standing point's cell a player fits: some cells' middles lie too near a wall he stands beside. The nearest place to the
    middle he fits in with nothing between the two, or None"""
    middle = np.array([point[0], point[1], point[2] + 1.0], np.float32)
    for _, dx, dy in CELL:
        for up in (1.0, 9.0, 17.0):
            at = np.array([point[0] + dx, point[1] + dy, point[2] + up], np.float32)
            if not world.trace(at, at, *BOX)["startsolid"]:
                line = world.trace(middle, at)
                if line["fraction"] >= 1.0 and not line["startsolid"]:
                    return at
    return None


class _Runner:
    """one player of the world run by plain keys, and put back as he was"""

    def __init__(self, world, start):
        self.w, self.kept = world, world.player_copy(0)
        world.reset(0, start, (0, 0, 0), 0.0)
        self.s = world.state()[0]

    def frame(self, to, forward, jump=False):
        move = np.array([127 if forward else 0, 0, 127 if jump else 0], np.int8)
        view = np.array([0.0, np.degrees(np.arctan2(to[1], to[0]))], np.float32)
        for ms in STEPS:
            self.w.step_one(0, move, view, ms)
        self.s = self.w.state()[0]
        return self.s

    def done(self):
        self.w.player_put(0, self.kept)


def get_in(run, place, tele):
    """the runner run straight at a plate or an entrance -> frames until it threw or took him, or None"""
    for t in range(1, GET_IN_FRAMES + 1):
        before = run.s
        s = run.frame(place[:2] - before[:2], True)
        if (np.linalg.norm(s[:3] - before[:3]) > 100.0) if tele else (s[5] - before[5] > 300.0):
            return t
    return None


def pad_ride(world, start, plate, aim):
    """a player run from start at the plate and steered for aim -> (where he first stands, seconds from the throw, seconds of the run), or None
    where the plate does not throw him or he stands nowhere above it"""
    run = _Runner(world, start)
    try:
        got = get_in(run, plate, False)
        if got is None:
            return None
        for t in range(1, FLY_FRAMES):
            # he presses forward while he would come down short of the place he steers for (or past it: the other way)
            s = run.s
            left = (s[5] + np.sqrt(max(s[5] * s[5] + 2.0 * GRAVITY * (s[2] - aim[2]), 0.0))) / GRAVITY
            miss = aim[:2] - (s[:2] + s[3:5] * left)
            s = run.frame(miss, float(np.hypot(*miss)) > 8.0)
            if s[6] > 0.5:
                return (s[:3].copy(), t * sum(STEPS) / 1000.0, got * sum(STEPS) / 1000.0) if s[2] > plate[2] + PAD_NEAR_Z else None
        return None
    finally:
        run.done()


def tele_ride(world, start, entrance):
    """a player run from start at a teleporter's entrance -> (where he first stands, seconds from there on, seconds of the run), or None"""
    run = _Runner(world, start)
    try:
        got = get_in(run, entrance, True)
        if got is None:
            return None
        for t in range(1, FLY_FRAMES):
            if run.s[6] > 0.5:
                break
            run.frame(np.array([1.0, 0.0]), False)
        return run.s[:3].copy(), t * sum(STEPS) / 1000.0, got * sum(STEPS) / 1000.0
    finally:
        run.done()


def over_hazard(world, nodes, flights):
    """which recorded flights [(from, to)] pass over lava or slime: each is probed straight down at five points along it"""
    if not flights:
        return np.zeros(0, bool)
    a, b = (nodes[[f[k] for f in flights]] for k in (0, 1))
    over = np.zeros(len(flights), bool)
    for share in (0.2, 0.35, 0.5, 0.65, 0.8):
        probe = (a + (b - a) * share).astype(np.float32)
        probe[:, 2] = np.maximum(a[:, 2], b[:, 2]) + 8.0
        down = world.rays(probe, np.array([[0, 0, -1.0]], np.float32), 600.0)[:, 0]
        floor = probe.copy()
        floor[:, 2] -= down * 600.0 - 4.0
        over |= (down < 1.0) & ((world.contents_n(floor) & HAZARD) != 0)
    return over


def _nearest(nodes, use, place, height=1.0):
    return int(use[(((nodes[use] - np.asarray(place)) * (1.0, 1.0, height)) ** 2).sum(1).argmin()])


def _reached(n, links, starts):
    """the points the links lead to from the starts"""
    out, todo, on = np.zeros(n, bool), list(starts), [[] for _ in range(n)]
    for a, b, _, _ in links:
        on[a].append(b)
    out[todo] = True
    while todo:
        for b in on[todo.pop()]:
            if not out[b]:
                out[b] = True
                todo.append(b)
    return out


def _seconds_from(n, links, start):
    """seconds from points [(seconds so far, point)] to every point over the links"""
    T, on = np.full(n, 1e9), [[] for _ in range(n)]
    for a, b, s, _ in links:
        on[a].append((b, s))
    queue = list(start)
    heapq.heapify(queue)
    while queue:
        s, a = heapq.heappop(queue)
        if s >= T[a]:
            continue
        T[a] = s
        for b, c in on[a]:
            if s + c < T[b]:
                heapq.heappush(queue, (s + c, b))
    return T


def _teleporters(G, world, usable, use):
    """every teleporter's links, measured"""
    for entrance, way_out in G.teles:
        near = np.nonzero(usable & (np.linalg.norm(G.nodes - entrance, axis=1) <= TELE_NEAR))[0]
        rides = {}
        for a in near:
            at = free_at(world, G.nodes[a])
            got = None if at is None else tele_ride(world, at, entrance)
            if got is not None:
                rides[int(a)] = got
        if not rides:
            G.measured.append(dict(kind="tele", place=entrance, to=way_out, near=near.tolist(), starts=[], landings=[]))
            continue
        to = _nearest(G.nodes, use, np.median([r[0] for r in rides.values()], axis=0), 2.0)
        after = float(np.median([r[1] for r in rides.values()]))
        for a in rides:
            _link(G, a, to, entrance, after, "tele")
        G.measured.append(dict(kind="tele", place=entrance, to=way_out, near=near.tolist(), starts=list(rides), landings=[(to, after)],
                               run=[r[2] for r in rides.values()]))


def _link(G, a, to, place, after, kind):
    if a != to:
        G.links.append((a, to, after + float(np.hypot(*(G.nodes[a, :2] - place[:2]))) / RUN, kind))
        G.enter[a, to] = np.asarray(place, np.float32)


def _pads(G, world, usable, use, starts):
    """every jump pad's links, measured: its first landing, then the further ones"""
    n, done, foot = len(G.nodes), [], list(G.links)         # (foot: the map without its pads)
    for plate, target in G.pads:
        flat = np.hypot(G.nodes[:, 0] - plate[0], G.nodes[:, 1] - plate[1])
        near = np.nonzero(usable & (flat < PAD_NEAR) & (np.abs(G.nodes[:, 2] - plate[2]) < PAD_NEAR_Z))[0]
        aim = _nearest(G.nodes, use, target - np.array([0.0, 0.0, PAD_UNDER], np.float32))
        rides = {}
        for a in near:
            at = free_at(world, G.nodes[a])
            got = None if at is None else pad_ride(world, at, plate, G.nodes[aim])
            if got is not None:
                rides[int(a)] = (at,) + got
        M = dict(kind="pad", place=plate, to=target, near=near.tolist(), starts=list(rides), landings=[])
        G.measured.append(M)
        if not rides:
            continue
        M["run"] = [r[3] for r in rides.values()]
        stood = np.median([r[1] for r in rides.values()], axis=0)
        there = np.hypot(*(stood[:2] - G.nodes[aim, :2])) < LAND_AT and abs(stood[2] - G.nodes[aim, 2]) < LAND_Z
        to = aim if there else _nearest(G.nodes, use, stood, 2.0)
        M["landings"].append((to, float(np.median([r[2] for r in rides.values()]))))
        done.append((M, [r[0] for r in rides.values()], flat))
        for a in rides:
            _link(G, a, to, plate, M["landings"][0][1], "air")
    live = _reached(n, G.links, starts)
    for M, froms, flat in done:
        plate, first = M["place"], M["landings"][0][0]
        cand = np.nonzero(live & (flat < PAD_FAR) & (G.nodes[:, 2] > plate[2] + LAND_UP) & (G.nodes[:, 2] < M["to"][2] + 40.0))[0]
        cand = cand[np.argsort(np.linalg.norm(G.nodes[cand] - G.nodes[first], axis=1), kind="stable")]
        left = set(cand.tolist())
        while left:
            T = _seconds_from(n, foot, [(s, b) for b, s in M["landings"]])
            new = None
            for c in [int(c) for c in cand if int(c) in left]:
                if T[c] < LAND_GAIN + 0.5:                   # (no pad's flight is shorter than half a second)
                    left.discard(c)
                    continue
                got = pad_ride(world, froms[0], plate, G.nodes[c])
                if got is None or not _at(got[0], G.nodes[c]):
                    left.discard(c)
                    continue
                if T[c] - got[1] <= LAND_GAIN:
                    left.discard(c)
                    continue
                every = [got] + [pad_ride(world, f, plate, G.nodes[c]) for f in froms[1:]]
                left.discard(c)
                if all(r is not None and _at(r[0], G.nodes[c]) for r in every):
                    new = (c, float(np.median([r[1] for r in every])))
                    break
            if new is None:
                break
            M["landings"].append(new)
            for a in M["starts"]:
                _link(G, a, new[0], plate, new[1], "air")


def _at(stood, point):
    return np.hypot(*(stood[:2] - point[:2])) < LAND_AT and abs(stood[2] - point[2]) < LAND_Z


def graph(world, nav_path, spawns):
    """the walking graph of the world's map (the module's text), spawns [k, 3] its spawn points"""
    kept = world.__dict__.setdefault("_map_graph", {})
    spawns = np.asarray(spawns, np.float32).reshape(-1, 3)
    key = (str(nav_path), spawns.tobytes())
    if key not in kept:
        kept[key] = _make(world, nav_path, spawns)
    return kept[key]


def nodes_of(nav_path):
    """the points of a map's file [n, 3]"""
    with open(nav_path, encoding="utf-8") as fh:
        return np.array(json.load(fh)["nodes"], np.float32)


def _make(world, nav_path, spawns):
    with open(nav_path, encoding="utf-8") as fh:
        nav = json.load(fh)
    G = Graph()
    G.nodes = nodes = np.array(nav["nodes"], np.float32)
    G.links, G.enter, G.measured = [], {}, []
    spots = world.trigger_spots()
    G.pads = [(np.asarray(c, np.float32), np.asarray(d, np.float32)) for k, c, d in spots if k == 0]
    G.teles = [(np.asarray(c, np.float32), np.asarray(d, np.float32)) for k, c, d in spots if k == 1]
    n = len(nodes)
    inside = np.array([world.cluster(p) >= 0 for p in nodes], bool)
    usable = inside & ((world.contents_n(nodes + np.array([0, 0, BOX[0][2] + 1.0], np.float32)) & HAZARD) == 0)
    use = np.nonzero(usable)[0]
    size = lambda a, b: float(np.linalg.norm(nodes[a] - nodes[b]))   # noqa: E731
    recorded = [(int(a), int(b), float(s), kind) for a, b, s, kind in nav["edges"] if kind != "tele" and usable[a] and usable[b]]
    flights = [k for k in recorded if k[3] == "air"]
    over = {(k[0], k[1]) for k, o in zip(flights, over_hazard(world, nodes, flights)) if o}
    ride = {(a, b) for a, b, _, _ in flights if nodes[b, 2] - nodes[a, 2] > RIDE_UP
            and any(np.hypot(*(nodes[a, :2] - plate[:2])) < RIDE_NEAR for plate, _ in G.pads)}
    G.over_hazard, G.rides = len(over), len(ride)
    walked = {(a, b) for a, b, _, kind in recorded if kind == "walk"}
    for a, b, s, kind in recorded:
        if kind == "walk":
            G.links.append((a, b, size(a, b) / RUN, "walk"))
            if (b, a) not in walked and abs(nodes[a, 2] - nodes[b, 2]) < 18:
                G.links.append((b, a, size(a, b) / RUN, "walk"))
        elif (a, b) not in over and (a, b) not in ride:
            G.links.append((a, b, max(s, size(a, b) / 900.0), "air"))
    starts = [_nearest(nodes, use, p) for p in spawns] if len(spawns) else use.tolist()
    _teleporters(G, world, usable, use)
    _pads(G, world, usable, use, starts)
    G.dead = ~_reached(n, G.links, starts)
    G.links = [k for k in G.links if not (G.dead[k[0]] or G.dead[k[1]])]
    return G
