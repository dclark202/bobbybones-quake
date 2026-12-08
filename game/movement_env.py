"""Item-to-item movement task in the simulator, many players at once (one process).

Each player spawns on the map's nav graph and must reach a goal item as fast as possible. Nothing about
strafe jumping is coded: the reward is just "time saved toward the goal", so going faster than running
(320 units/s) only pays off if the policy discovers how.

Reward per 25 ms step = drop in estimated time-to-goal (nav-graph shortest time at run speed) - 0.025 s,
so plain running scores ~0, anything faster scores > 0. +1 on arrival, -1 for falling out of the map.

Observation (egocentric, rotated into the view's yaw):
  velocity (3), on ground (1), next 4 route waypoints (4 x 3) + "air/teleport" flags (4), goal (3),
  time-to-goal (1), 16 wall rays at waist height, 8 floor-ahead rays (pits/ledges)  -> 48 floats
Action (MultiDiscrete): forward {-,0,+}, strafe {-,0,+}, jump {0,1}, turn {9 bins, -30..+30 deg/frame}
"""
import heapq
import json
import math
import os
import paths as _paths  # (carry, stage 1) where the data files are
import settings as _settings  # (carry, stage 2) the settings file
S = _settings.game()
import sys
import zlib

import numpy as np
try:
    from scipy.spatial import cKDTree
except Exception:                                           # scipy missing or broken: plain numpy nearest-point search
    class cKDTree:
        def __init__(self, pts):
            self.pts = np.asarray(pts, np.float32)
            self.sq = (self.pts ** 2).sum(1)

        def query(self, x):
            x = np.asarray(x, np.float32)
            d2 = (x ** 2).sum(1)[:, None] - 2.0 * x @ self.pts.T + self.sq[None, :]
            k = d2.argmin(1)
            return np.sqrt(np.maximum(d2[np.arange(len(x)), k], 0.0)), k

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastnp import norm as _norm, stack as _stack  # noqa: E402  (the frame budget, 2026-10-30)
from qsim import World  # noqa: E402
import jump_links as JL  # noqa: E402

RUN = 320.0
DT = 0.025
TURN_BINS = np.array([-30, -15, -6, -2, 0, 2, 6, 15, 30], np.float32)
ACTION_DIMS = (3, 3, 2, len(TURN_BINS))
GOAL_CLASSES = ("weapon_", "item_armor_body", "item_armor_combat", "item_armor_jacket", "item_health_mega",
                "item_health_large", "item_quad")
FALL_COST = 0.05                                            # v14: seconds a point of fall damage costs (a far fall, 10 points: half a second)
LAVA_COST = S.MOVE_LAVA_COST  # v15: what a try that ends in lava or slime costs (an arrival pays 1)
HAZARD = 8 | 16                                             # lava, slime (the map's contents flags)
TELE_FAR = 160.0                                            # v14: a teleporter link starts within this of its entrance
N_WALL, N_FLOOR = 16, 8
# v15 (hand): the left hand he plays with (duel_env.limit_keys; the same numbers): ring finger = strafe left, middle =
# forward and back (no direct reversal), index = strafe right, thumb = jump
RING, MIDDLE, INDEX, THUMB = range(4)
FINGER_HOLD = np.array([6, 6, 6, 4], np.int64)              # frames a finger waits after it has acted
KEY_EVERY, KEY_BURST = 4, 10.0                              # the keys are read every 4 frames; a burst of ten key actions
KEY_RATE = S.KEY_RATE         # ... refilled at this many a second (v14: 8)
MOUSE_SMOOTH, MOUSE_SMOOTH_FINE, TURN_CAP = 0.75, 0.2, 30.0   # his mouse (duel_env): inertia a frame, for commands up to a degree, the fastest flick
MOUSE_REV = 8                                               # frames after a change of the turn's direction before the hand changes it again (0.2 s)
# Stage C part 2 (docs/design/V02_STAGE_C.md): his legs learn to run while they look somewhere, and to arrive at a place
# and stand. Three more inputs at the very end (N_C2; there when look, arrive or c2 is set, zero where nothing is given):
#   the sideways angle from his view to the look point / 90 degrees (left is plus; 1 is straight to his side, 2 behind
#   him), that a look direction is given, that he is to stand at the goal.
# A LOOK try (the share `look` of the tries, whatever their kind): a point of the walking map LOOK_NEAR to LOOK_FAR units
# from him, up to LOOK_OFF degrees to either side of his way, fixed in the world for LOOK_T seconds and then drawn anew
# from where he is (a stretch with none at the chance LOOK_NONE): the angle changes as he moves, as to the place he
# believes an enemy at. Progress counts only as far as his view is on it: in full within LOOK_IN degrees sideways, not
# at all beyond LOOK_OUT, a straight line between (MOVE_LOOK_OUT=<degrees> sets a wider edge for the start of a
# training, should the narrow one give it too little to go by; 45 is the rule). In such a try progress is paid on new
# ground only (the try's running best: a stretch of way given back while he looked away and made again while he looked
# is paid once, and a step back costs the time alone). Everything else is as in any try: the frame's time, an arrival,
# a jump made, lava and falls.
# An ARRIVE try (the share `arrive`): the goal is a place to stand at (the map's holding places of sim/pro_holds/<map>.json
# where stage B part 2 has written them, and ARRIVE_MORE points of the walking map with floor all round and as many at
# a ledge), "stand at the goal" is set from its start and the try does not end at the goal. Until he is first within
# STAND_R units of it (STAND_Z in height) everything is as in any try. From the next frame on: he stands while he is
# within that distance at under STAND_SPEED units a second over the ground; a frame standing pays STAND_PAY (with a look
# direction given: as far as his view is on it), the first one 1 as well (what an arrival pays); every other frame
# costs its time as before; outside the distance the progress he has lost by leaving is charged (against the try's
# running best, 0.5 s a frame at most) and what was charged is returned as he comes back, never more: leaving and
# coming back cannot earn. It ends STAND_T seconds after he was first within the distance.
N_C2 = 3
LOOK_IN, LOOK_OUT, LOOK_OFF = 30.0, max(31.0, S.MOVE_LOOK_OUT), 120.0
LOOK_NEAR, LOOK_FAR, LOOK_T, LOOK_NONE = 200.0, 1500.0, (2.0, 5.0), 0.2
STAND_R, STAND_Z, STAND_SPEED = 96.0, 64.0, 100.0           # (duel_env's HOLD_R and HOLD_Z of stage B part 2)
STAND_PAY, STAND_T, ARRIVE_MORE = 0.0125, (3.0, 6.0), 12
OBS_DIM = 3 + 1 + 12 + 4 + 3 + 1 + N_WALL + N_FLOOR


def shut_teleports(world, nav_path):
    """the walking map's teleporter links that cannot be taken: the straight line from the link's start to the teleporter's
    entrance is shut by one of the map's solid pieces (the map was walked without them; Battleforged, 2026-10-09: the
    movement network stood before three such faces in 30% of its tries). The same rule as duel_env's WALK_FIX."""
    if not getattr(world, "solids", None):
        return None
    g = json.load(open(nav_path))
    nd = np.array(g["nodes"], np.float32)
    sp = world.trigger_spots()
    tin = np.array([c for k, c, d in sp if k == 1], np.float32).reshape(-1, 3)
    tout = np.array([d for k, c, d in sp if k == 1], np.float32).reshape(-1, 3)
    drop = set()
    for a, b, t, kind in g["edges"]:
        if kind == "tele" and len(tin):
            j = int(_norm(tout - nd[b], axis=1).argmin())
            if _norm(tout[j] - nd[b]) < 150.0 and world.trace(nd[a], tin[j])["fraction"] < 0.97:
                drop.add((int(a), int(b)))
    return drop


def teleports(world):
    """the map's teleporters: (entrances, exits)"""
    sp = world.trigger_spots()
    return (np.array([c for k, c, d in sp if k == 1], np.float32).reshape(-1, 3),
            np.array([d for k, c, d in sp if k == 1], np.float32).reshape(-1, 3))


def arrive_points(world, nav_path, mapname, hazard):
    """the goals of the arrive tries (stage C part 2): the map's holding places (sim/pro_holds/<map>.json of stage B part
    2: the real ones, where the file is there), then ARRIVE_MORE points of the walking map with floor all round and as
    many at a ledge (a drop of 100 units or more, or lava, on two or more of the eight sides 96 units away, floor on
    three or more), drawn from a random stream of the map's own (the same in every worker and every run)."""
    pts = []
    hf = os.path.join(_paths.SIM, "pro_holds", mapname.lower() + ".json")
    if os.path.exists(hf):
        with open(hf, encoding="utf-8") as fh:
            pts += [[float(x) for x in p_["pos"]] for p_ in (json.load(fh).get("places") or [])]
    nodes = np.array(json.load(open(nav_path))["nodes"], np.float32)
    down = np.array([[0, 0, -1.0]], np.float32)
    ok = np.array([world.cluster(p) >= 0 for p in nodes]) & (world.rays(nodes, down, 64.0)[:, 0] < 1)
    ang = np.linspace(0, 2 * np.pi, N_FLOOR, endpoint=False)
    st = np.concatenate([nodes[:, None, :2] + (_stack([np.cos(ang), np.sin(ang)], 1) * 96.0)[None, :, :],
                         np.repeat(nodes[:, None, 2:3], N_FLOOR, 1)], 2).reshape(-1, 3).astype(np.float32)
    fr = world.rays(st, down, 256.0).reshape(-1)
    drop = fr * 256.0 > 124.0
    if hazard:
        end = st + np.array([0, 0, -1.0], np.float32)[None, :] * (fr * 256.0 - 4.0)[:, None]
        drop |= (world.contents_n(end) & HAZARD) != 0
        ok &= (world.contents_n(nodes + np.array([0, 0, -23.0], np.float32)) & HAZARD) == 0
    drop = drop.reshape(len(nodes), N_FLOOR)
    flat = (fr * 256.0 < 64.0).reshape(len(nodes), N_FLOOR) & ~drop
    rng = np.random.default_rng(zlib.crc32(mapname.lower().encode()))
    for sel in (ok & flat.all(1), ok & (drop.sum(1) >= 2) & (flat.sum(1) >= 3)):
        idx = np.nonzero(sel)[0]
        if len(idx):
            pts += [[float(x) for x in nodes[k]] for k in rng.choice(idx, min(ARRIVE_MORE, len(idx)), replace=False)]
    return pts


class NavField:
    """nav graph -> time-to-goal for every node and goal, next hops, fast position lookup"""

    def __init__(self, nav_path, goals, world=None, hazard=False, starts=None, drop=None, tele=None, jumps=None):
        graph = json.load(open(nav_path))
        self.nodes = np.array(graph["nodes"], np.float32)
        n_nodes = len(self.nodes)
        # recorded graphs contain junk (other map versions, glitches): with the real map, drop points outside
        # the playable space and only spawn players on points that have floor under them
        self.valid = np.ones(n_nodes, bool)
        self.spawnable = np.ones(n_nodes, bool)
        if world is not None:
            self.valid = np.array([world.cluster(p) >= 0 for p in self.nodes])
            has_floor = world.rays(self.nodes, np.array([[0, 0, -1.0]], np.float32), 64.0)[:, 0] < 1
            self.spawnable = self.valid & has_floor
            if hazard:                                        # no point with its feet in lava or slime
                in_liquid = (world.contents_n(self.nodes + np.array([0, 0, -23.0], np.float32)) & HAZARD) != 0
                self.valid &= ~in_liquid
                self.spawnable &= ~in_liquid
        links_into = [[] for _ in range(n_nodes)]
        linked = set()
        tele_entrance = {}                                    # a teleporter link -> its entrance
        edges = [e for e in graph["edges"] if self.valid[e[0]] and self.valid[e[1]] and not (drop and (e[0], e[1]) in drop)]
        for src, dst, time_s, kind in edges:
            dist_units = float(_norm(self.nodes[src] - self.nodes[dst]))
            cost = 0.1 if kind == "tele" else (dist_units / RUN if kind == "walk" else max(time_s, dist_units / 900.0))
            if kind == "tele" and tele is not None and len(tele[0]):
                # a teleporter link costs the walk to its entrance, and one that starts far from the entrance is left
                # out (the walking map has links from 360 to 410 units away at 0.1 s: the way then "teleported" from
                # there, and the network, shown the far exit as its next point, ran at a wall)
                tele_idx = int(_norm(tele[1] - self.nodes[dst], axis=1).argmin())
                if _norm(tele[1][tele_idx] - self.nodes[dst]) < 150.0:
                    dist_in_units = float(_norm(tele[0][tele_idx] - self.nodes[src]))
                    if dist_in_units > TELE_FAR:
                        continue
                    cost = 0.1 + dist_in_units / RUN
                    tele_entrance[(src, dst)] = tele[0][tele_idx]
            links_into[dst].append((src, cost, kind))
            linked.add((src, dst))
        for src, dst, time_s, kind in edges:                           # flat walking works both ways
            if kind == "walk" and (dst, src) not in linked and abs(self.nodes[src][2] - self.nodes[dst][2]) < 18:
                links_into[src].append((dst, float(_norm(self.nodes[src] - self.nodes[dst])) / RUN, "walk"))
        self.kd_idx = np.nonzero(self.valid)[0]
        self._kd = cKDTree(self.nodes[self.kd_idx] * np.array([1, 1, 2.0], np.float32))   # vertical counts double
        self.jumps = list(jumps or [])                        # the pros' jumps as links (jump_links.py)
        jump_of_link = {}                                               # (from, to) -> the jump's index
        for src, dst, time_s, jump_idx in (
            JL.links(self.jumps, self.nodes, lambda p: self.locate(p)[0], ok=self.valid) if self.jumps else ()
        ):
            links_into[dst].append((src, time_s, "jump"))
            jump_of_link[(src, dst)] = jump_idx
        self.radj, self._enter, self._jl = (
            links_into,
            tele_entrance,
            jump_of_link,
        )  # (kept for sim/ways.py: the second and third sets of ways)
        self.goals = np.array(goals, np.float32)
        n_goals = len(goals)
        self.T = np.full((n_goals, n_nodes), 1e9, np.float32)
        self.next = np.full((n_goals, n_nodes), -1, np.int32)
        self.next_kind = np.zeros((n_goals, n_nodes), np.int8)            # 0 walk, 1 air, 2 teleport, 3 one of the pros' jumps
        self.jlink = np.full((n_goals, n_nodes), -1, np.int32)            # the jump the step from a point is (-1: a plain step)
        # where to step in, for a teleporter step
        self.via = np.full((n_goals, n_nodes, 3), np.nan, np.float32) if tele_entrance else None
        for goal_idx, goal_pos in enumerate(self.goals):
            goal_node, _ = self.locate(goal_pos[None])
            goal_node = int(goal_node[0])
            time_to_goal = {goal_node: 0.0}
            queue = [(0.0, goal_node)]
            while queue:
                cost_s, node = heapq.heappop(queue)
                if cost_s > time_to_goal.get(node, 1e18):
                    continue
                for other, step_cost, kind in links_into[node]:                      # v -> u costs c
                    new_cost = cost_s + step_cost
                    if new_cost < time_to_goal.get(other, 1e18):
                        time_to_goal[other] = new_cost
                        self.next[goal_idx, other] = node
                        self.next_kind[goal_idx, other] = {"walk": 0, "air": 1, "tele": 2, "jump": 3}[kind]
                        self.jlink[goal_idx, other] = jump_of_link.get((other, node), -1) if kind == "jump" else -1
                        if self.via is not None:
                            self.via[goal_idx, other] = tele_entrance.get((other, node), np.nan)
                        heapq.heappush(queue, (new_cost, other))
            for other, cost_s in time_to_goal.items():
                self.T[goal_idx, other] = cost_s
        self.reach = self.T < 1e8
        self.jd = self.ji = None                              # per goal and point: the way to the first jump ahead, and which
        if self.jumps:
            look_ahead = [JL.look_ahead(self.next[gi], self.jlink[gi], self.nodes) for gi in range(n_goals)]
            self.jd, self.ji = _stack([x[0] for x in look_ahead]), _stack([x[1] for x in look_ahead])
        if starts is not None and len(starts):                # a try starts only where the spawn points lead
            links_from = [[] for _ in range(n_nodes)]
            for dst_node in range(n_nodes):
                for src_node, link_cost, link_kind in links_into[dst_node]:
                    links_from[src_node].append(dst_node)
            reachable = np.zeros(n_nodes, bool)
            todo = [int(x) for x in np.unique(self.locate(np.asarray(starts, np.float32))[0])]
            reachable[todo] = True
            while todo:
                node = todo.pop()
                for other in links_from[node]:
                    if not reachable[other]:
                        reachable[other] = True
                        todo.append(other)
            self.live = reachable
            self.spawnable &= reachable

    def locate(self, pos):
        d, k = self._kd.query(pos * np.array([1, 1, 2.0], np.float32))
        return self.kd_idx[k], d

    def potential(self, goal_idx, pos):
        """estimated seconds to the goal from pos (graph time from the nearest node + straight bit)"""
        idx, d = self.locate(pos)
        return self.T[goal_idx, idx] + d / RUN, idx


class MoveEnv:
    def __init__(self, bsp, nav_path, n=512, seed=0, max_goal_time=8.0, min_goal_time=0.8, substeps=(8, 8, 9),
                 stall_limit=5.0, obs_noise=0.0, delay_p=0.0, v14=False, jumps=False, jump_p=0.5, hand=False, mouse=False, mouse_rev=MOUSE_REV,
                 look=0.0, arrive=0.0, c2=False):
        """substeps: physics steps (ms) per 25 ms decision. (8, 8, 9) = a 125 fps human: the frame-rate
        dependent ground-strafe boost that 40 Hz bots get (25,) is not available, as for real players."""
        self.w = World(bsp, n=n)
        self.v14 = bool(v14)
        if self.v14:                                           # the game's own step height and wading, its solid pieces
            from qsim import QL_STEP, QL_WADE
            self.w.set_params2(QL_WADE, QL_STEP)
            self.w.add_solids()
        # Quake Live's physics from the settings, as in the game (all off: Quake 3's)
        ql_float, ql_fwd, ql_land = S.QL_FLOAT, S.QL_FWD, S.QL_LAND
        if ql_float or hasattr(self.w.lib, "qsim_snap"):
            self.w.set_snap(not ql_float)
        if ql_fwd or ql_land or hasattr(self.w.lib, "qsim_params3"):
            self.w.set_params3(ql_fwd, ql_land)
        ql_jump = S.QL_JUMP
        if ql_jump or hasattr(self.w.lib, "qsim_params4"):
            self.w.set_params4(ql_jump)
        self.substeps = tuple(substeps)
        self.stall_limit = stall_limit
        # robustness for transfer to the real game: noisy senses and the odd one-frame-late command
        self.obs_noise, self.delay_p = obs_noise, delay_p
        self.prev_actions = None
        self.n = n
        self.rng = np.random.default_rng(seed)
        goals = [e["origin"] for e in self.w.entities
                 if e.get("classname", "").startswith(GOAL_CLASSES) and "origin" in e
                 and not (self.v14 and e["classname"] == "item_quad")]
        spawn_pts = [e["origin"] for e in self.w.spawns()]
        # the pros' jumps of this map are links of the walking map, five more inputs tell of a jump ahead
        # (zeros on a map without a list), and a share of the tries (jump_p) begins a second or two before a take-off
        self.jump_obs = bool(jumps)
        self.jumps = JL.load(os.path.splitext(os.path.basename(bsp))[0]) if jumps else []
        self.n_items = len(goals)                              # (a plain try's goal is an item; a jump's landing is a goal too, so
        goals = goals + [j_["b"] for j_ in self.jumps]         # that every jump has tries: many lie on no item's shortest way)
        self.look_p, self.arrive_p = float(look), float(arrive)        # (see N_C2) the shares of look tries, of arrive tries
        self.c2 = N_C2 if (self.look_p > 0 or self.arrive_p > 0 or c2) else 0     # ... and how many inputs there are for them
        self.n_plain = len(goals)                              # (the goals of the plain tries and of the jumps' tries end here)
        if self.arrive_p > 0:                                  # the places to stand at, as goals after them
            goals = goals + arrive_points(self.w, nav_path, os.path.splitext(os.path.basename(bsp))[0], self.v14)
        self.field = NavField(
            nav_path,
            goals,
            world=self.w,
            hazard=self.v14,
            starts=spawn_pts if self.v14 else None,
            drop=shut_teleports(self.w, nav_path) if self.v14 else None,
            tele=teleports(self.w) if self.v14 else None,
            jumps=self.jumps,
        )
        self.jump_p = float(jump_p) if self.jumps else 0.0
        self.try_by_k = {}                                     # jump -> [(goal, the points a try can begin at)]
        for goal in range(self.n_plain if self.jumps else 0):    # (not the arrive tries' goals: a jump's try is to an item or its landing)
            for jump in range(len(self.jumps)):
                start_nodes = np.nonzero(
                    (self.field.ji[goal] == jump)
                    & (self.field.jd[goal] > JL.run_up(self.jumps[jump]["need"]))
                    & (self.field.jd[goal] < 1300.0)
                    & self.field.spawnable
                )[0]
                if len(start_nodes):
                    self.try_by_k.setdefault(jump, []).append((goal, start_nodes))
        self.jump_a = np.array([j["a"] for j in self.jumps], np.float32).reshape(-1, 3)
        self.jump_b = np.array([j["b"] for j in self.jumps], np.float32).reshape(-1, 3)
        self.hand = bool(hand)                                 # his finger limits on the keys, and five inputs of what the hand holds
        self.mouse = bool(mouse)                               # his mouse (see mouse_turn), and three inputs of what it does
        self.mouse_rev = float(mouse_rev)                      # ... the frames between two changes of the turn's direction
        self.mv = np.zeros(n, np.float32)                      # the view's turning speed, degrees a frame
        self.turn_dir = np.zeros(n, np.float32)                # the direction the hand turns (-1, 0 at the start, 1)
        self.rev_wait = np.zeros(n, np.float32)                # frames until it may change direction again
        self.key_last = np.tile(np.array([1, 1, 0], np.int64), (n, 1))     # the keys as they are held: forward, strafe, jump
        self.key_req = self.key_last.copy()                    # ... as last asked for
        self.key_hold = np.full((n, 4), 99, np.int64)          # frames since each finger acted
        self.key_tok = np.full(n, KEY_BURST, np.float32)
        self.key_tick = 0
        self.key_dec = np.ones(n, bool)                        # the keys were read this frame
        self.key_wait = ((-(1 + np.arange(n))) % KEY_EVERY).astype(np.float32)   # frames until they are read next (0: at the next step)
        self.try_k = np.full(n, -1, np.int32)                  # the jump this try is for (-1: a plain try)
        self.crossed = np.zeros(n, bool)
        self.at_edge = np.zeros(n, bool)
        self.fall_dmg = np.zeros(n, np.float32)
        self.spawn_nodes = np.nonzero(self.field.spawnable)[0]
        # (see N_C2) the arrive tries' goals that tries can start for, and each player's books
        spawn_times_s = self.field.T[self.n_plain:][:, self.spawn_nodes]
        self.arr_goals = self.n_plain + np.nonzero(((spawn_times_s >= min_goal_time) & (spawn_times_s <= 15.0)).sum(1) >= 20)[0]
        self.look_nodes = self.field.nodes[self.field.kd_idx]  # the points a look point is taken from
        self.look_try = np.zeros(n, bool)                      # a look try,
        self.look_on = np.zeros(n, bool)                       # ... a look direction is given now,
        self.look_pt = np.zeros((n, 3), np.float32)            # ... the point,
        self.look_t = np.zeros(n, np.float32)                  # ... seconds until it is drawn anew
        self.stand = np.zeros(n, bool)                         # an arrive try ("stand at the goal"),
        self.arr_len = np.zeros(n, np.float32)                 # ... the seconds it lasts after he was first within the distance,
        self.arr_t = np.full(n, -1.0, np.float32)              # ... the second of the try that was (-1: not yet),
        self.arr_sp = np.zeros(n, np.float32)                  # ... his speed over the ground as he crossed it,
        self.arr_stood = np.zeros(n, bool)                     # ... he has stood there (the first frame pays 1),
        self.arr_owed = np.zeros(n, np.float32)                # ... the lost progress charged and not yet returned, seconds,
        self.arr_n = np.zeros((n, 3), np.int64)                # ... frames since: all, within the distance, standing,
        self.arr_fell = np.zeros(n, bool)                      # ... he dropped below the place since
        self.c2_now = np.zeros(8, np.float64)                  # the frame's counters (_c2_pay)
        self.goal_pos = self.field.goals
        self.max_goal_time, self.min_goal_time = max_goal_time, min_goal_time
        nodes = self.field.nodes
        self.zmin = float(nodes[:, 2].min()) - 300
        wall_angles = np.linspace(0, 2 * np.pi, N_WALL, endpoint=False)
        self.wall_dirs = _stack([np.cos(wall_angles), np.sin(wall_angles), np.zeros_like(wall_angles)], 1).astype(np.float32)
        floor_angles = np.linspace(0, 2 * np.pi, N_FLOOR, endpoint=False)
        self.floor_off = _stack([np.cos(floor_angles), np.sin(floor_angles)], 1).astype(np.float32) * 96.0
        self.goal = np.zeros(n, np.int32)
        self.yaw = np.zeros(n, np.float32)
        self.t = np.zeros(n, np.float32)
        self.limit = np.zeros(n, np.float32)
        self.phi = np.zeros(n, np.float32)
        self.best_phi = np.zeros(n, np.float32)
        self.stall = np.zeros(n, np.float32)
        self.start_phi = np.zeros(n, np.float32)
        for i in range(n):
            self._reset(i)
        self.state = self.w.state()

    def _reset(self, i):
        field = self.field
        self.try_k[i], self.crossed[i], self.at_edge[i] = -1, False, False
        self.key_last[i], self.key_req[i], self.key_hold[i], self.key_tok[i] = (1, 1, 0), (1, 1, 0), 99, KEY_BURST
        self.mv[i], self.turn_dir[i], self.rev_wait[i] = 0.0, 0.0, 0.0
        if self.c2:
            self._c2_clear(i)
        if self.arrive_p and len(self.arr_goals) and self.rng.random() < self.arrive_p:     # an arrive try: to a place, and stand there
            for _ in range(50):
                goal = int(self.arr_goals[self.rng.integers(len(self.arr_goals))])
                node = int(self.spawn_nodes[self.rng.integers(len(self.spawn_nodes))])
                est_s = field.T[goal, node]
                if self.min_goal_time <= est_s <= self.max_goal_time and field.next[goal, node] >= 0:
                    break
            self.stand[i], self.arr_len[i] = True, self.rng.uniform(*STAND_T)
        elif self.jump_p and self.try_by_k and self.rng.random() < self.jump_p:
            jumps = list(self.try_by_k)                           # (every jump as often as any other)
            jump = int(jumps[self.rng.integers(len(jumps))])
            goal, start_nodes = self.try_by_k[jump][int(self.rng.integers(len(self.try_by_k[jump])))]
            node = int(start_nodes[self.rng.integers(len(start_nodes))])
            est_s = field.T[goal, node]
            self.try_k[i] = jump
        else:
            for _ in range(50):
                goal = int(self.rng.integers(getattr(self, "n_items", len(self.goal_pos))))
                node = int(self.spawn_nodes[self.rng.integers(len(self.spawn_nodes))])
                est_s = field.T[goal, node]
                if self.min_goal_time <= est_s <= self.max_goal_time and field.next[goal, node] >= 0:
                    break
        next_pt = field.nodes[field.next[goal, node]]
        start_pt = field.nodes[node]
        face_deg = math.degrees(math.atan2(next_pt[1] - start_pt[1], next_pt[0] - start_pt[0])) + float(
            self.rng.uniform(-90, 90) if self.try_k[i] < 0 else self.rng.uniform(-40, 40)
        )
        self.w.reset(i, (start_pt[0], start_pt[1], start_pt[2] + 2.0), (0, 0, 0), face_deg)
        self.goal[i], self.yaw[i], self.t[i] = goal, face_deg, 0.0
        self.phi[i] = est_s
        self.best_phi[i] = est_s
        self.start_phi[i] = est_s
        self.stall[i] = 0.0
        self.limit[i] = 2.0 * est_s + 5.0
        if self.look_p and self.rng.random() < self.look_p:    # a look try: somewhere to look while he runs (any kind of try)
            self.look_try[i] = True
            self._look_draw(i, start_pt, math.degrees(math.atan2(next_pt[1] - start_pt[1], next_pt[0] - start_pt[0])))

    def place(self, i, pos, yaw, goal_idx):
        """start player i at pos facing yaw, heading for goal goal_idx (evaluation)"""
        self.w.reset(i, (pos[0], pos[1], pos[2] + 2.0), (0, 0, 0), yaw)
        T, _ = self.field.potential(np.array([goal_idx]), np.array([pos], np.float32))
        self.goal[i], self.yaw[i], self.t[i] = goal_idx, yaw, 0.0
        if hasattr(self, "try_k"):
            self.try_k[i], self.crossed[i], self.at_edge[i] = -1, False, False
        self.phi[i] = self.best_phi[i] = self.start_phi[i] = T[0]
        self.stall[i] = 0.0
        self.limit[i] = 30.0
        if getattr(self, "c2", 0):                             # (stage C part 2: nothing given; a check sets it by hand)
            self._c2_clear(i)
        self.state = self.w.state()

    def observe(self):
        state = self.state
        pos, vel, ground = state[:, :3], state[:, 3:6], state[:, 6]
        yaw_rad = np.radians(self.yaw)
        yaw_cos, yaw_sin = np.cos(yaw_rad), np.sin(yaw_rad)

        def rot(v):                                          # world xy -> view frame (forward, left)
            return _stack([yaw_cos * v[:, 0] + yaw_sin * v[:, 1], -yaw_sin * v[:, 0] + yaw_cos * v[:, 1], v[:, 2]], 1)
        field = self.field
        pre = getattr(self, "pre", None)                     # (duel_env's legs: the nearest nodes and the wall and floor rays its
        self.pre = None                                       # caller worked out already for exactly these players; used once)
        if pre is not None and pre[0] is not None:
            node = pre[0]
        else:
            node, _ = field.locate(pos)
        waypoints, step_kinds = [], []
        cur_node = node
        for _ in range(4):
            next_node = field.next[self.goal, cur_node]
            has_next = next_node >= 0
            step_kinds.append(np.where(has_next, field.next_kind[self.goal, cur_node], 0).astype(np.float32))
            via = field.via[self.goal, cur_node] if getattr(field, "via", None) is not None else None
            cur_node = np.where(has_next, next_node, cur_node)
            waypoint = field.nodes[cur_node]
            if via is not None:                               # a step through a teleporter is shown as its entrance, not
                waypoint = np.where((has_next & ~np.isnan(via[:, 0]))[:, None], via, waypoint)       # as the far place it takes him to
            waypoints.append(rot(waypoint - pos) / 512.0)
        goal_rel = rot(self.goal_pos[self.goal] - pos) / 2000.0
        # wall rays turn with the view so the first one always points forward
        if pre is not None and pre[1] is not None:
            walls = pre[1]
            floors = self._floor_rays(pos, yaw_cos, yaw_sin, fr=pre[2], st_pre=(pre[3] if len(pre) > 3 else None))
        else:
            wall_dirs = self.wall_dirs
            wall_ray_dirs = np.stack(
                [
                    yaw_cos[:, None] * wall_dirs[None, :, 0] - yaw_sin[:, None] * wall_dirs[None, :, 1],
                    yaw_sin[:, None] * wall_dirs[None, :, 0] + yaw_cos[:, None] * wall_dirs[None, :, 1],
                    np.zeros((self.n, N_WALL), np.float32),
                ],
                2,
            )
            walls = self.w.rays_each(pos, wall_ray_dirs, 512.0)
            floors = self._floor_rays(pos, yaw_cos, yaw_sin)
        parts = [
            rot(vel) / 400.0,
            ground[:, None],
            *waypoints,
            _stack(step_kinds, 1) / 2.0,
            goal_rel,
            (self.phi / 10.0)[:, None],
            walls,
            floors,
        ]
        if getattr(self, "jump_obs", False):                   # the jump ahead on his way (jump_links.py)
            if getattr(field, "ji", None) is not None:
                jump_in = JL.inputs(
                    field.jumps, field.jd[self.goal, node], field.ji[self.goal, node], _norm(field.nodes[node] - pos, axis=1)
                )
            else:
                jump_in = np.zeros((len(pos), JL.N_JUMP), np.float32)
            parts.append(jump_in)
        if getattr(self, "hand", False):                       # what his hand holds and can do
            hand_in = np.concatenate(
                [
                    (self.key_last[:, :2] - 1).astype(np.float32),
                    self.key_last[:, 2:3].astype(np.float32),
                    (self.key_tok / KEY_BURST)[:, None],
                    (self.key_wait / KEY_EVERY)[:, None].astype(np.float32),
                ],
                1,
            )
            parts.append(hand_in)
        if getattr(self, "mouse", False):                      # what his mouse is doing
            mouse_in = _stack([self.mv / TURN_CAP, self.turn_dir, self.rev_wait / getattr(self, "mouse_rev", MOUSE_REV)], 1).astype(
                np.float32
            )
            parts.append(mouse_in)
        if getattr(self, "c2", 0):                             # (see N_C2) where to look, and that he is to stand at the goal
            c2_in = np.zeros((len(pos), N_C2), np.float32)        # (zeros where nothing is given, or nobody has set it: a teacher's asker)
            look_on = getattr(self, "look_on", None)
            if look_on is not None and len(look_on) == len(pos) and look_on.any():
                c2_in[:, 0] = np.where(look_on, self.look_angle(pos) / 90.0, 0.0)
                c2_in[:, 1] = look_on
            stand = getattr(self, "stand", None)
            if stand is not None and len(stand) == len(pos):
                c2_in[:, 2] = stand
            parts.append(c2_in)
        if S.FAST_LEGS_OBS:
            width = sum(p.shape[1] for p in parts)
            buf = getattr(self, "_obs_buf", None)
            if buf is None or buf.shape != (len(pos), width):
                buf = self._obs_buf = np.empty((len(pos), width), np.float32)
            col = 0
            for part in parts:
                part_width = part.shape[1]
                buf[:, col:col + part_width] = part
                col += part_width
            obs = buf
        else:
            obs = np.concatenate(parts, 1)
        if self.obs_noise:
            obs = obs + self.rng.normal(0, self.obs_noise, obs.shape)
        return obs if obs.dtype == np.float32 else obs.astype(np.float32)

    def _floor_rays(self, pos, c, si, fr=None, st_pre=None):
        """fr: the rays' fractions [players, N_FLOOR] when the caller traced these very rays already"""
        if fr is not None and getattr(self.w, "has_hazard", None) is False:
            return np.asarray(fr, np.float32).reshape(self.n, N_FLOOR)
        if st_pre is not None:
            st = np.asarray(st_pre, np.float32).reshape(-1, 3)
        else:
            off = _stack([c[:, None] * self.floor_off[None, :, 0] - si[:, None] * self.floor_off[None, :, 1],
                            si[:, None] * self.floor_off[None, :, 0] + c[:, None] * self.floor_off[None, :, 1]], 2)
            starts = np.concatenate([pos[:, None, :2] + off, np.repeat(pos[:, None, 2:3], N_FLOOR, 1)], 2)
            st = starts.reshape(-1, 3).astype(np.float32)
        down = np.array([[0, 0, -1.0]], np.float32)
        fr = self.w.rays(st, down, 256.0).reshape(-1) if fr is None else np.asarray(fr, np.float32).reshape(-1)
        if getattr(self, "v14", False):                        # lava or slime where the ray ends: no floor there
            end = st + np.array([0, 0, -1.0], np.float32)[None, :] * (fr * 256.0 - 4.0)[:, None]
            fr = np.where((self.w.contents_n(end) & HAZARD) != 0, 1.0, fr)
        return fr.reshape(self.n, N_FLOOR)

    def _c2_clear(self, i):
        """stage C part 2: player i's try gives no look direction and is no arrive try (until drawn or set)"""
        self.look_try[i], self.look_on[i], self.stand[i], self.arr_t[i], self.arr_stood[i] = False, False, False, -1.0, False
        self.arr_owed[i], self.arr_sp[i], self.arr_n[i], self.arr_fell[i] = 0.0, 0.0, 0, False

    def look_angle(self, pos):
        """the sideways angle (degrees; left is plus) from each player's view to his look point"""
        d = self.look_pt - pos
        return ((np.degrees(np.arctan2(d[:, 1], d[:, 0])) - self.yaw + 180.0) % 360.0 - 180.0).astype(np.float32)

    def _way(self, i):
        """the direction (degrees) player i's way leads from where he is: to the third point ahead on it (his view's,
        where his way ends)"""
        f, p = self.field, self.state[i, :3]
        cur = int(f.locate(p[None])[0][0])
        for _ in range(3):
            nx = int(f.next[self.goal[i], cur])
            if nx < 0:
                break
            cur = nx
        d = f.nodes[cur] - p
        return float(self.yaw[i]) if float(np.hypot(d[0], d[1])) < 24.0 else math.degrees(math.atan2(d[1], d[0]))

    def _look_draw(self, i, pos, way):
        """a look try's next stretch for player i, who is at pos and whose way leads toward `way` (degrees): with the
        chance LOOK_NONE no look direction; else a point up to LOOK_OFF degrees to either side of his way (the angle
        drawn evenly) and LOOK_NEAR to LOOK_FAR units away, moved to the point of the walking map nearest to it inside
        the same angle (a map with none there: left in the air)."""
        self.look_t[i] = self.rng.uniform(*LOOK_T)
        if self.rng.random() < LOOK_NONE:
            self.look_on[i] = False
            return
        ang = math.radians(way + self.rng.uniform(-LOOK_OFF, LOOK_OFF))
        r = self.rng.uniform(LOOK_NEAR, LOOK_FAR)
        pt = np.array([pos[0] + r * math.cos(ang), pos[1] + r * math.sin(ang), pos[2]], np.float32)
        nd = self.look_nodes
        d = nd[:, :2] - np.asarray(pos[:2], np.float32)[None, :]
        off = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - way + 180.0) % 360.0 - 180.0
        ok = np.nonzero((np.hypot(d[:, 0], d[:, 1]) >= LOOK_NEAR) & (np.abs(off) <= LOOK_OFF))[0]
        if len(ok):
            pt = nd[ok[_norm(nd[ok] - pt[None, :], axis=1).argmin()]]
        self.look_pt[i], self.look_on[i] = pt, True

    def _c2_pay(self, s, pos, phi, reward, arrived):
        """stage C part 2 (see N_C2): the frame's pay in a look try and in an arrive try, in place of the plain one (the
        try's end is booked after it as for any try). Returns the pay; who arrived as a plain try does (an arrive try does
        not end at its goal); and for the arrive tries who has been within the distance, and whose time there is up."""
        speed = np.hypot(s[:, 3], s[:, 4])
        lk = self.look_on
        ang = np.abs(self.look_angle(pos)) if lk.any() else np.zeros(self.n, np.float32)
        gate = np.where(lk, np.clip((LOOK_OUT - ang) / (LOOK_OUT - LOOK_IN), 0.0, 1.0), 1.0).astype(np.float32)
        # a look try: progress on new ground only (the try's running best), and only as far as he looks
        reward = np.where(self.look_try, np.clip(self.best_phi - phi, 0.0, 0.5) * gate - DT, reward)
        # an arrive try
        gp = self.goal_pos[self.goal]
        inside = self.stand & (np.hypot(gp[:, 0] - pos[:, 0], gp[:, 1] - pos[:, 1]) < STAND_R) & (np.abs(gp[:, 2] - pos[:, 2]) < STAND_Z)
        second = self.stand & (self.arr_t >= 0.0)              # he was within the distance before this frame
        first = inside & ~second
        self.arr_t = np.where(first, self.t, self.arr_t).astype(np.float32)
        self.arr_sp = np.where(first, speed, self.arr_sp).astype(np.float32)
        standing = second & inside & (speed < STAND_SPEED)
        owed = np.minimum(np.maximum(phi - self.best_phi, 0.0), self.arr_owed + 0.5)     # the progress lost by leaving: charged 0.5 s a frame
        owed = np.where(second & ~inside, owed, 0.0).astype(np.float32)                  # at most; returned as he comes back, the rest inside
        new = standing & ~self.arr_stood
        self.arr_stood |= standing
        pay2 = (self.arr_owed - owed) + np.where(standing, STAND_PAY * gate, -DT) + new * 1.0
        reward = np.where(second, pay2, reward).astype(np.float32)
        self.arr_owed = owed
        self.arr_n += _stack([second, second & inside, standing], 1)
        self.arr_fell |= second & (pos[:, 2] < gp[:, 2] - STAND_Z)
        # the counters, over the frames he travels (not an arrive try's part at the place): with a look direction given the
        # frames, of them his view within LOOK_IN degrees, the sum of his speed, frames at 400 or more; the same three
        # without one; the sum of the share of progress that counted
        here = second | first
        a_, b_ = lk & ~here, ~lk & ~here
        self.c2_now = np.array([a_.sum(), (a_ & (ang <= LOOK_IN)).sum(), speed[a_].sum(), (a_ & (speed >= 400.0)).sum(),
                                b_.sum(), speed[b_].sum(), (b_ & (speed >= 400.0)).sum(), gate[a_].sum()], np.float64)
        return reward, arrived & ~self.stand, (here, here & (self.t - self.arr_t >= self.arr_len))

    def _c2_ep(self, i, fell):
        """what a finished try's record says of stage C part 2: a look try, an arrive try; for an arrive try `arrived` is
        that he came within the distance and `t` the second he did, then the frames after it (all, within the distance,
        standing), his speed as he crossed it, and that he fell after arriving (into lava, out of the map, or below
        the place)"""
        d = dict(look=bool(self.look_try[i]), stand=bool(self.stand[i]))
        if self.stand[i]:
            got = bool(self.arr_t[i] >= 0.0)
            d.update(arrived=got, after=int(self.arr_n[i, 0]), within=int(self.arr_n[i, 1]), stood=int(self.arr_n[i, 2]),
                     cross=float(self.arr_sp[i]), fell_after=bool(got and (fell or self.arr_fell[i])))
            if got:
                d["t"] = float(self.arr_t[i])
        return d

    def limit_keys(self, a):
        """his left hand (see duel_env.limit_keys): the keys asked for become the keys one hand can hold"""
        n = self.n
        self.key_tick += 1
        dec = ((self.key_tick + np.arange(n)) % KEY_EVERY) == 0
        self.key_dec = dec
        self.key_req = np.where(dec[:, None], a[:, :3], self.key_req)
        want = self.key_req
        self.key_tok = np.minimum(KEY_BURST, self.key_tok + KEY_RATE * DT).astype(np.float32)
        self.key_hold += 1
        ready = self.key_hold >= FINGER_HOLD[None, :]
        last = self.key_last

        def act(finger, wants):
            ok = wants & ready[:, finger] & (self.key_tok >= 1.0)
            self.key_tok[ok] -= 1.0
            self.key_hold[ok, finger] = 0
            ready[ok, finger] = False
            return ok
        j_now, j_want = last[:, 2] == 1, want[:, 2] == 1
        j_new = np.where(act(THUMB, j_now != j_want), j_want, j_now)
        d_now, d_want = last[:, 1] == 2, want[:, 1] == 2
        d_new = np.where(act(INDEX, d_now != d_want), d_want, d_now)
        l_now, l_want = last[:, 1] == 0, want[:, 1] == 0
        l_new = np.where(act(RING, l_now != l_want), l_want, l_now)
        f_now, f_want = last[:, 0], want[:, 0].copy()
        f_want = np.where((f_now != 1) & (f_want != 1) & (f_now != f_want), 1, f_want)     # a reversal first lets go
        f_new = np.where(act(MIDDLE, f_now != f_want), f_want, f_now)
        strafe = np.where(l_new & ~d_new, 0, np.where(d_new & ~l_new, 2, 1))               # both down cancel out
        self.key_last = _stack([f_new, strafe, j_new.astype(np.int64)], 1)
        self.key_wait = ((-(self.key_tick + 1 + np.arange(n))) % KEY_EVERY).astype(np.float32)
        return self.key_last

    def mouse_turn(self, cmd):
        """his mouse: the turn asked for (degrees a frame) -> the turn the view makes. A change of direction within
        MOUSE_REV frames of the last one is not made (the view rests); the rest is followed with inertia."""
        sg = np.sign(cmd)
        rev = (sg != 0) & (self.turn_dir != 0) & (sg != self.turn_dir)
        blocked = rev & (self.rev_wait > 0)
        cmd = np.where(blocked, 0.0, cmd).astype(np.float32)
        self.rev_wait = np.where(rev & ~blocked, self.mouse_rev, np.maximum(0.0, self.rev_wait - 1.0)).astype(np.float32)
        self.turn_dir = np.where((sg != 0) & ~blocked, sg, self.turn_dir).astype(np.float32)
        sm = np.where(np.abs(cmd) <= 1.0, MOUSE_SMOOTH_FINE, MOUSE_SMOOTH)
        self.mv = np.clip(sm * self.mv + (1.0 - sm) * cmd, -TURN_CAP, TURN_CAP).astype(np.float32)
        return self.mv

    def step(self, actions):
        act = np.asarray(actions)
        if self.delay_p and self.prev_actions is not None:
            late = self.rng.random(self.n) < self.delay_p
            act = np.where(late[:, None], self.prev_actions, act)
        self.prev_actions = act.copy()
        if self.hand:
            act = act.copy()
            act[:, :3] = self.limit_keys(act)
        fwd = (act[:, 0].astype(np.int32) - 1) * 127
        side = (act[:, 1].astype(np.int32) - 1) * 127
        jump = act[:, 2].astype(np.int32) * 127
        turn_deg = TURN_BINS[act[:, 3]]
        if self.mouse:
            turn_deg = self.mouse_turn(turn_deg)
        moves = _stack([fwd, side, jump], 1).astype(np.int8)
        yaw_start = self.yaw
        elapsed_ms = 0
        for substep_ms in self.substeps:                               # the turn is spread over the physics steps
            elapsed_ms += substep_ms
            sub_yaw = yaw_start + turn_deg * (elapsed_ms / 25.0)
            self.w.step(moves, _stack([np.zeros(self.n, np.float32), sub_yaw.astype(np.float32)], 1), substep_ms)
        self.yaw = (yaw_start + turn_deg + 180.0) % 360.0 - 180.0
        prev_state = self.state
        self.state = state = self.w.state()
        self.yaw = state[:, 7].copy()                              # teleporters snap the view
        pos = state[:, :3]
        est_s, _ = self.field.potential(self.goal, pos)
        self.t += DT
        gained_s = np.clip(self.phi - est_s, -0.5, 0.5)
        reward = gained_s - DT
        self.phi = est_s
        goal_pos = self.goal_pos[self.goal]
        arrived = (np.hypot(goal_pos[:, 0] - pos[:, 0], goal_pos[:, 1] - pos[:, 1]) < 40) & (np.abs(goal_pos[:, 2] - pos[:, 2]) < 64)
        arrive_hold = None
        if self.c2:                                            # (see N_C2) a look try's pay, an arrive try's (see N_C2)
            reward, arrived, arrive_hold = self._c2_pay(state, pos, est_s, reward, arrived)
        fell = pos[:, 2] < self.zmin
        fall_dmg_now = np.zeros(self.n, np.float32)
        in_liquid = np.zeros(self.n, bool)
        if self.v14:
            in_liquid = (self.w.contents_n(pos + np.array([0, 0, -23.0], np.float32)) & HAZARD) != 0
            fell = fell | in_liquid
            fall_delta = prev_state[:, 5] ** 2 * 0.0001                   # Quake 3's fall damage, from the speed of the landing
            fall_dmg_now = np.where(
                (prev_state[:, 6] < 0.5) & (state[:, 6] > 0.5) & (prev_state[:, 5] < 0),
                np.where(fall_delta > 60.0, 10.0, np.where(fall_delta > 40.0, 5.0, 0.0)),
                0.0,
            ).astype(np.float32)
            self.fall_dmg += fall_dmg_now
        crossed_now = np.zeros(self.n, bool)
        if self.jump_p:                                        # a try for a jump: over it (+1, once), or fallen short (the try ends)
            jump_tries = np.nonzero((self.try_k >= 0) & ~self.crossed)[0]
            if len(jump_tries):
                take_off, landing, try_pos = self.jump_a[self.try_k[jump_tries]], self.jump_b[self.try_k[jump_tries]], pos[jump_tries]
                self.at_edge[jump_tries] |= (np.hypot(try_pos[:, 0] - take_off[:, 0], try_pos[:, 1] - take_off[:, 1]) < 120.0) & (
                    np.abs(try_pos[:, 2] - take_off[:, 2]) < 64.0
                )
                landed = (state[jump_tries, 6] > 0.5) | (
                    (prev_state[jump_tries, 5] < 0.0) & (state[jump_tries, 5] > 0.0)
                )  # on the floor, or touched it and jumped again inside the frame
                over_now = self.at_edge[jump_tries] & (_norm(try_pos - landing, axis=1) < 110.0) & (landed | arrived[jump_tries])
                crossed_now[jump_tries[over_now]] = True
                self.crossed[jump_tries[over_now]] = True
                fell = fell.copy()
                at_gap = (
                    np.hypot(try_pos[:, 0] - landing[:, 0], try_pos[:, 1] - landing[:, 1])
                    < np.hypot(take_off[:, 0] - landing[:, 0], take_off[:, 1] - landing[:, 1]) + 150.0
                )
                fell[
                    jump_tries[
                        self.at_edge[jump_tries] & ~over_now & at_gap & (try_pos[:, 2] < np.minimum(take_off[:, 2], landing[:, 2]) - 90.0)
                    ]
                ] = True
        improved = est_s < self.best_phi - 0.05
        self.best_phi = np.minimum(self.best_phi, est_s)
        self.stall = np.where(improved, 0.0, self.stall + DT)
        timeout = (self.t > self.limit) | (self.stall > self.stall_limit)
        if arrive_hold is not None:  # (an arrive try, once he was within the distance, ends by its own clock)
            timeout = np.where(arrive_hold[0], arrive_hold[1], timeout)
        reward = reward + arrived * 1.0 - fell * 1.0 - (LAVA_COST - 1.0) * in_liquid - FALL_COST * fall_dmg_now + crossed_now * 1.0
        done = arrived | fell | timeout
        speed = np.hypot(state[:, 3], state[:, 4])
        info = dict(speed=speed, ground=state[:, 6].copy(), key_dec=self.key_dec.copy() if self.hand else None)
        if self.c2:
            info["c2"] = self.c2_now
        episodes = []
        for i in np.nonzero(done)[0]:
            episodes.append(
                dict(
                    arrived=bool(arrived[i]),
                    fell=bool(fell[i]),
                    lava=bool(in_liquid[i]),
                    t=float(self.t[i]),
                    est=float(self.start_phi[i]),
                    goal=int(self.goal[i]),
                    fall_dmg=float(self.fall_dmg[i]),
                    jump=int(self.try_k[i]),
                    crossed=bool(self.crossed[i]),
                )
            )
            if self.c2:
                episodes[-1].update(self._c2_ep(int(i), bool(fell[i])))
            self.fall_dmg[i] = 0.0
            self._reset(int(i))
        if len(episodes):
            self.state = self.w.state()
        if self.look_p:                                        # a look try's point is drawn anew every few seconds, from where he is
            self.look_t = (self.look_t - DT).astype(np.float32)
            for i in np.nonzero(self.look_try & (self.look_t <= 0.0))[0]:
                self._look_draw(int(i), self.state[i, :3], self._way(int(i)))
        info["episodes"] = episodes
        return self.observe(), reward.astype(np.float32), done, info
