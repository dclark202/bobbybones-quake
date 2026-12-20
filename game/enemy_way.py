"""(3.0d, CARD A1; W-059 stage 2b edit 1) "The enemy" leads to the enemy: for a seat whose per-player setting ENEMY_WAY is on and
whose target is "the enemy", the way leads to the standing point nearest the place he believes the enemy at (the nearest his ways
reach from where he stands: a ledge they cannot reach gives the nearest point they can) (his seen place while
seen: the hunt reader's believed place, _bel_src("hunt")), over the ways between any two standing points (game/ways_between.py), on
the field his ways come from and, for his legs, on the movement network's own field. Methods of the game (DuelEnv).

How a goal that is no item's row is read. A route field's tables have a row per goal (the items, the holding places): T, next (walk),
via, move, jlink, jd, ji, next_kind, reach, goals. Such a seat's goal is a row added to the field for this frame: `_trip_goal` gives
him the row len(field.goals) + k, k his slot among this frame's hunting seats, and every reader of a goal row reads it through
`_ways_rows(field)`, the field with those rows added (the field itself when no seat hunts this way: the old path untouched). Each
added row is the ways' table's own row for that standing point (its seconds and first steps, equal to the field's own search to the
bit where both have the row: tests/d30/test_ways_between.py), with what the field marks on a step worked out from the field's own link
tables the way its search marks them (the pad's plate or teleporter's entrance, a step that is not plain walking, the pros' jump it
takes, the movement network's kind of link), and its goal place is the believed place itself (as an item's row's goal place is the
item, not its standing point). The slots and rows live for one frame: they are made anew at every step() and observe()."""
import copy
import os

from game_base3 import *  # noqa: F401,F403  (the game's shared names: np, EN_INTENT, JL)

NO_WAY = 1e9


class _LinkTable:
    """a field's own marks on a step from point a to point s, looked up for many pairs at once: (a, s) -> the place to head for (the
    pad's plate, the teleporter's entrance; nan none), the step is not plain walking, the pros' jump it is (-1 none), the movement
    network's kind of link (0 walk, 1 air, 2 teleport, 3 a jump)"""

    def __init__(self, field):
        n = len(field.nodes)
        self.n = n
        enter = getattr(field, "_enter", None) or {}
        jl = getattr(field, "_jl", None) or {}
        kinds = {}
        if hasattr(field, "_special"):                       # (a RouteField: its special links)
            special = set(field._special) | set(jl)
        else:                                                # (the movement network's NavField: the kind of the link its search took:
            special = set()                                  #  for a pair, the cheapest link into s from a, the first of equals)
            best = {}
            for s, links in enumerate(field.radj):
                for e in links:
                    a, cost, kind = e[0], e[1], e[2]
                    if (a, s) not in best or cost < best[(a, s)]:
                        best[(a, s)] = cost
                        kinds[(a, s)] = {"walk": 0, "air": 1, "tele": 2, "jump": 3}[kind]
            special = {k for k, v in kinds.items() if v != 0}
        keys = sorted(set(enter) | special | set(jl) | set(kinds))
        self.keys = np.array([a * n + s for a, s in keys], np.int64)
        self.via = np.array([enter.get(k, (np.nan, np.nan, np.nan)) for k in keys], np.float32).reshape(-1, 3)
        self.move = np.array([k in special for k in keys], bool)
        self.jlink = np.array([jl.get(k, -1) if (not kinds or kinds.get(k) == 3) else -1 for k in keys], np.int32)
        self.kind = np.array([kinds.get(k, 0) for k in keys], np.int8)

    def look(self, a, s):
        """for pairs (a [m], s [m]; s -1: no step): via [m, 3], move [m], jlink [m], kind [m]"""
        a, s = np.asarray(a, np.int64), np.asarray(s, np.int64)
        m = len(a)
        via = np.full((m, 3), np.nan, np.float32)
        move = np.zeros(m, bool)
        jlink = np.full(m, -1, np.int32)
        kind = np.zeros(m, np.int8)
        if not len(self.keys):
            return via, move, jlink, kind
        q = a * self.n + np.maximum(s, 0)
        i = np.minimum(np.searchsorted(self.keys, q), len(self.keys) - 1)
        hit = (s >= 0) & (self.keys[i] == q)
        h = np.nonzero(hit)[0]
        move[h], jlink[h], kind[h] = self.move[i[h]], self.jlink[i[h]], self.kind[i[h]]
        via[h] = np.where((jlink[h] >= 0)[:, None], np.nan, self.via[i[h]])     # (a jump's step: no place to head for, as the field)
        return via, move, jlink, kind


class GameEnemyWayPart:
    """the way of "the enemy" to the believed place (ENEMY_WAY)"""

    def _en_reset(self):
        """a new frame's slots and rows (step() and observe() begin with it)"""
        if getattr(self, "_en_way", None) is not None:
            self._en_way = None

    def _en_slot(self, seat, place):
        """this frame's slot of a hunting seat (ENEMY_WAY, his target the enemy) with the place he believes the enemy at -> k"""
        ew = getattr(self, "_en_way", None)
        if ew is None:
            ew = self._en_way = dict(slot={}, place=[], seat=[], ext={})
        seat = int(seat)
        place = np.asarray(place, np.float32).reshape(3)
        if seat in ew["slot"]:
            k = ew["slot"][seat]
            if not np.array_equal(ew["place"][k], place):
                ew["place"][k] = place
                ew["ext"] = {}
            return k
        k = ew["slot"][seat] = len(ew["place"])
        ew["place"].append(place)
        ew["seat"].append(seat)
        ew["ext"] = {}
        return k

    def ways_ready(self, make=True):
        """(a server's load, before the game plays) the fields a seat whose ENEMY_WAY is on takes the way of "the enemy" from outside
        jump runs, and their ways' tables, made or read now so that no frame makes one: the field his ways come from (game_field:
        route_o, else route); the walking map's (route, where it is not that field: a trip's goal is read on it, _trip_goal); his
        legs' way (_move_teach): the route field it is read on and the movement network's own field (route_o and t_field_o, the
        network's field with the open jumps, where the map opens jumps and the network was trained on them; else route and t_field). Nothing when no seat has ENEMY_WAY on. make False: a table the data folder lacks is not made
        (FileNotFoundError names it: server/check_ways.py).
        -> [(the field's name, the table's file, made here, why it was not saved or None)]"""
        import ways_between as WB
        if not np.asarray(self.seat("ENEMY_WAY"), bool).any():
            return []
        F = WB.game_field(self)
        fields = [("route_o" if F is getattr(self, "route_o", None) else "route", F)]
        if F is not self.route:                              # (the walking map's own ways: a trip's goal with no jump run's ways given,
            fields += [("route", self.route)]                # game_targets_route._trip_goal; read at its first use in a frame before
                                                             # 2026-12-19: 60 to 100 ms, once a brain, W-243)
        teacher = getattr(self, "teacher", None)
        if teacher is not None:
            if self.route_o is not None and getattr(teacher, "jump_obs", False):
                fields += [("route_o", self.route_o), ("t_field_o", self._legs_field_o())]
            else:
                fields += [("route", self.route), ("t_field", self.t_field)]
        out, seen = [], set()
        for name, field in fields:
            if field is None or id(field) in seen:
                continue
            seen.add(id(field))
            W, _ = self._en_tables(field, make=make)
            out.append((name, W.path, W.made, W.unsaved))
        return out

    def _en_tables(self, field, make=True):
        """the ways between any two standing points of a field (game/ways_between.Ways, read from the data folder or made once) and its
        link table, kept on the game for its life"""
        tab = getattr(self, "_en_ways_tables", None)
        if tab is None:
            tab = self._en_ways_tables = {}
        got = tab.get(id(field))
        if got is None or got[0] is not field:
            import ways_between as WB
            name = os.path.splitext(os.path.basename(self.bsp_path))[0].lower() + ("" if hasattr(field, "_special") else "_legs")
            got = tab[id(field)] = (field, WB.Ways(field, name, make=make), _LinkTable(field))
        return got[1], got[2]

    def _en_rows(self, field, places, seats):
        """the rows of field for goals at places [k, 3] of the seats `seats` [k]: dict of T, next, via, move, jlink, kind [k, n] (kind:
        the movement network's next_kind), jd, ji (the first jump ahead, where the field has jumps), goals [k, 3], and the standing
        points b [k]: for each, the standing point nearest the place (as the field locates a place: height counting double) among
        those his way on this field reaches from the point he stands at (the nearest of all where he can reach it; a ledge his ways
        cannot reach gives the nearest one they can)"""
        W, L = self._en_tables(field)
        places = np.asarray(places, np.float32).reshape(-1, 3)
        nodes = np.asarray(field.nodes, np.float64)
        here = np.asarray(W.nearest_point(np.asarray(self.state[np.asarray(seats, np.int64), :3], np.float32)), np.int64).reshape(-1)
        b = np.asarray(W.nearest_point(places), np.int64).reshape(-1)
        for r in range(len(b)):
            if W.T[b[r], here[r]] >= 1e8:
                reach = W.T[:, here[r]] < 1e8
                if reach.any():
                    dd = (((nodes - places[r]) * np.array([1.0, 1.0, 2.0])) ** 2).sum(1)
                    b[r] = int(np.argmin(np.where(reach, dd, np.inf)))
        rows = [self._en_row(field, W, L, int(x)) for x in b]
        out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        out.update(b=b, goals=places)
        return out

    ROW_CACHE = 512                                          # (rows kept a game: the rows of the points believed lately, about 60 kB each)

    def _en_row(self, field, W, L, b):
        """one goal row of field for the standing point b (its seconds, steps and the field's marks on each step; the first jump ahead
        where the field has jumps), made once and kept (the ways do not change during a game; the latest ROW_CACHE rows are kept)"""
        cache = getattr(self, "_en_row_cache", None)
        if cache is None:
            cache = self._en_row_cache = {}
        key = (id(field), b)
        got = cache.get(key)
        if got is not None and got[0] is field:
            return got[1]
        n = len(field.nodes)
        nxt = W.step[b].astype(np.int32)
        via, move, jlink, kind = L.look(np.arange(n, dtype=np.int64), nxt)
        row = dict(T=W.T[b].astype(np.float32), next=nxt, via=via, move=move, jlink=jlink, kind=kind)
        if getattr(field, "jd", None) is not None:
            jd, ji = JL.look_ahead(nxt, jlink, field.nodes)
            row["jd"], row["ji"] = jd.astype(field.jd.dtype), ji.astype(field.ji.dtype)
        if len(cache) >= self.ROW_CACHE:
            cache.pop(next(iter(cache)))
        cache[key] = (field, row)
        return row

    def _ways_rows(self, field):
        """the field with this frame's hunting seats' rows added after its own (row len(field.goals) + k for slot k); the field itself
        when no seat hunts this way this frame"""
        ew = getattr(self, "_en_way", None)
        if field is None or ew is None or not ew["place"]:
            return field
        got = ew["ext"].get(id(field))
        if got is not None and got[0] is field:
            return got[1]
        R = self._en_rows(field, np.stack(ew["place"]), ew["seat"])
        X = copy.copy(field)
        X.T = np.concatenate([field.T, R["T"]])
        X.next = np.concatenate([field.next, R["next"]])
        if getattr(field, "walk", None) is not None:
            X.walk = X.next if field.walk is field.next else np.concatenate([field.walk, R["next"]])
        if getattr(field, "via", None) is not None:
            X.via = np.concatenate([field.via, R["via"]])
        if getattr(field, "move", None) is not None:
            X.move = np.concatenate([field.move, R["move"]])
        if getattr(field, "jlink", None) is not None:
            X.jlink = np.concatenate([field.jlink, R["jlink"]])
        if getattr(field, "next_kind", None) is not None:
            X.next_kind = np.concatenate([field.next_kind, R["kind"]])
        if getattr(field, "jd", None) is not None:
            X.jd = np.concatenate([field.jd, R["jd"]])
            X.ji = np.concatenate([field.ji, R["ji"]])
        if getattr(field, "pro_step", None) is not None:
            X.pro_step = np.concatenate([field.pro_step, np.zeros(R["T"].shape, bool)])
        if getattr(field, "reach", None) is not None:
            X.reach = np.concatenate([field.reach, R["T"] < 1e8])
        X.goals = np.concatenate([np.asarray(field.goals, np.float32).reshape(-1, 3), R["goals"]])
        X.en_rows = len(field.goals)                         # (the first added row; the believed places' standing points: en_b)
        X.en_b = R["b"]
        ew["ext"][id(field)] = (field, X)
        return X

    def _en_goal(self, field, seats, places, node):
        """(_trip_goal) the goal rows of hunting seats on field: len(field.goals) + their slots, -1 where no way leads from where they
        stand (node) to the believed place's standing point"""
        ks = np.array([self._en_slot(s, p) for s, p in zip(np.asarray(seats).tolist(), np.asarray(places))], np.int64)
        X = self._ways_rows(field)
        rows = len(field.goals) + ks
        return np.where(X.T[rows, np.asarray(node)] < 1e8, rows, -1)
