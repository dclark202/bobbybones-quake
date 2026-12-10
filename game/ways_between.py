"""(3.0d, CARD A1) The ways between any two standing points of a map: the seconds and the first step from every standing point to
every other, made once per map from the same route graph the item ways use, and kept on disk. The same tables can be made for the
movement network's own field (movement_env.NavField, the graph its way inputs are read on): its search is the same.

The graph is the route field's own links (`RouteField.radj`): walking (flat walking both ways), teleporters, jump pads and, where
the map opens the pros' jumps in games (JUMP_OPEN), those jumps (`RouteField.linked`, the field `route_o`). It is the field a
network's seat takes its ways from outside jump runs (`game_targets._alt`: `route_o` where the map has open jumps, else `route`).
Not the walking-only table of the map files (`order_maps/<map>.npz` `walk_t`).

The search is the route field's own (Dijkstra over `radj` from the goal, the same heap and the same order of links), run from every
standing point instead of from the items alone, so a row for an item's standing point is that item's row of the field to the bit.

Layout (as the route field's): row = where the way goes, column = where it starts.
    T[b, a]     seconds of way from point a to point b (float32; 1e9: no way)
    step[b, a]  the point after a on the shortest way from a to b (int16; -1: no way, or a is b)

The tables are kept in the data folder (settings.DATA, `ways_between/<map>_<n>_<check sum of the links>.npz`, outside git), made
again when the graph's links change. A map's standing points are its route field's points (`nodes`), the dead ones (lava, slime,
unreachable from every spawn) included: no way leads into or out of a dead point."""
import heapq
import os
import sys
import zlib

import numpy as np

FOLDER = "ways_between"
NO_WAY = 1e9


def game_field(game):
    """the route field a network's seat takes its ways from outside jump runs: the one with the map's open jumps (route_o), else
    the walking map's (route); None when the map has no walking map"""
    return game.route_o if getattr(game, "route_o", None) is not None else game.route


def graph_key(field):
    """a check sum of the field's links (point counts, every link's ends and its seconds to the microsecond) and of its dead points:
    another graph, another file"""
    flat = np.array([(u, e[0], int(round(e[1] * 1e6))) for u, l_ in enumerate(field.radj) for e in l_], np.int64).reshape(-1, 3)
    crc = zlib.crc32(flat.tobytes())
    crc = zlib.crc32(dead_points(field).tobytes(), crc)
    return "{}_{:08x}".format(len(field.nodes), crc & 0xffffffff)


def dead_points(field):
    """the points no way leads into or out of: the route field's dead ones, the movement network's field's invalid ones"""
    return np.asarray(field.dead, bool) if hasattr(field, "dead") else ~np.asarray(field.valid, bool)


def search(radj, b, n):
    """seconds and next point toward point b from every point: the route field's own search (game_base3.RouteField.__init__, the
    goals' rows; the movement network's field, movement_env.NavField, searches the same way over links that also carry their kind),
    verbatim in its order of operations, so its ties break the same way -> (T [n] float32, next [n] int32)"""
    T = np.full(n, NO_WAY, np.float32)
    nxt = np.full(n, -1, np.int32)
    dist, pq = {b: 0.0}, [(0.0, b)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e18):
            continue
        for e in radj[u]:
            v, c = e[0], e[1]
            if d + c < dist.get(v, 1e18):
                dist[v] = d + c
                nxt[v] = u
                heapq.heappush(pq, (d + c, v))
    for v, d in dist.items():
        T[v] = d
    return T, nxt


def build(field):
    """the two tables over every standing point of the field -> (T [n, n] float32, step [n, n] int16). A dead point's row is no
    way from anywhere but itself (it has no links: the field leaves them out)"""
    n = len(field.nodes)
    assert n < 32767, "more standing points than int16 holds"
    T = np.full((n, n), NO_WAY, np.float32)
    step = np.full((n, n), -1, np.int16)
    for b in range(n):
        T[b], step[b] = search(field.radj, b, n)
    return T, step


class Ways:
    """the ways between any two standing points of one map, from its route field (made, or read from the data folder)"""

    def __init__(self, field, map_name, folder=None, make=True):
        import settings
        self.field = field
        self.map_name = map_name
        self.key = graph_key(field)
        self.folder = folder or os.path.join(settings.DATA, FOLDER)
        self.path = os.path.join(self.folder, "{}_{}.npz".format(map_name, self.key))
        self.made = False
        self.unsaved = None                                  # (made here and not kept on disk: why)
        if os.path.exists(self.path):
            with np.load(self.path) as z:
                assert str(z["key"]) == self.key
                self.T, self.step = z["T"], z["step"]
        elif make:
            self.T, self.step = build(field)
            self.made = True
            tmp = "{}.{}.tmp.npz".format(self.path[:-4], os.getpid())
            try:
                os.makedirs(self.folder, exist_ok=True)
                np.savez_compressed(tmp, T=self.T, step=self.step, key=self.key)
                os.replace(tmp, self.path)
            except OSError as e:                             # (a data folder that cannot be written, as a server's read-only one:
                self.unsaved = "{}: {}".format(type(e).__name__, e)     # the tables are kept in memory, said loudly)
                sys.stderr.write("WAYS TABLE MISSING: {} is not in the data folder; made in memory ({:.0f} MB), not saved ({}). A table "
                                 "the data lacks means the data sent lacks it or this field is not the one the data was made "
                                 "from\n".format(self.path, (self.T.nbytes + self.step.nbytes) / 1e6, self.unsaved))
                sys.stderr.flush()
        else:
            raise FileNotFoundError(self.path)
        self.n = len(field.nodes)

    def seconds(self, a, b):
        """seconds of way from standing point a to standing point b (arrays broadcast; 1e9: no way)"""
        return self.T[np.asarray(b), np.asarray(a)]

    def first_step(self, a, b):
        """the standing point after a on the shortest way from a to b (-1: no way, or a is b)"""
        return self.step[np.asarray(b), np.asarray(a)].astype(np.int64)

    def nearest_point(self, pos):
        """the standing point nearest each place [k, 3]: the route field's own answer (its grid; height counts double, dead points
        never), as the game finds the point a believed place stands for (game_targets._trip_goal)"""
        out = self.field.locate(np.asarray(pos, np.float32).reshape(-1, 3))
        return out[0] if isinstance(out, tuple) else out          # (the movement network's field answers (point, distance))

    def step_kind(self, a, b):
        """what the first step from a toward b is, for one pair: (where to head for: the pad's plate or the teleporter's entrance, or
        None for a plain step; the step is not plain walking; the pros' jump it takes, or -1) as the route field marks its goals'
        steps (RouteField.linked: via, move, jlink)"""
        s = int(self.step[b, a])
        if s < 0:
            return None, False, -1
        k_ = (int(a), s)
        jl_ = getattr(self.field, "_jl", None) or {}
        if k_ in jl_:
            return None, True, int(jl_[k_])
        e_ = self.field._enter.get(k_)
        if hasattr(self.field, "_special"):
            special = k_ in self.field._special
        else:                                                # (the movement network's field: the link's own kind)
            special = any(e[0] == k_[0] and e[2] != "walk" for e in self.field.radj[s])
        return (None if e_ is None else np.asarray(e_, np.float32)), special, -1
