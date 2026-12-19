"""RouteField, the main route's ways over the map's walking graph (from game_base3)."""
from game_base3_instr import *  # noqa: F401,F403

def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class RouteField:
    """a map's walking graph (sim/build_nav.py) -> seconds to each goal and the next step of the way, from anywhere.
    Plain numpy (the Anaconda Python's scipy is broken): the nearest graph point comes from a table over a grid."""
    CELL = 32.0

    def __init__(self, nav_path, goals, graph):
        """graph: the map's walking graph (map_graph.graph), whose links and dead points this field finds its ways on"""
        import heapq
        self.nav_path = nav_path
        self.nodes, self.dead = graph.nodes, graph.dead
        n_nodes = len(self.nodes)
        links_in = [[] for _ in range(n_nodes)]
        enter = graph.enter                                   # a link that is entered somewhere: (from, to) -> that place
        special = set()                                       # the links that are not plain walking (a jump, a drop, a teleporter, a pad)
        for from_node, to_node, link_s, link_kind in graph.links:
            links_in[to_node].append((from_node, link_s))
            if link_kind != "walk":
                special.add((from_node, to_node))
        self.radj = links_in
        axis_weight = np.array([1, 1, 2.0], np.float32)                 # vertical distance counts double
        self.lo = self.nodes.min(0) - 64.0
        dims = np.ceil((self.nodes.max(0) + 64.0 - self.lo) / self.CELL).astype(int)
        self.dims = dims
        self.table = self._grid(nav_path, dims, axis_weight)
        self._lo32 = np.ascontiguousarray(self.lo, np.float32)
        self._dims32 = np.ascontiguousarray(self.dims, np.int32)
        self._dims_m1 = (self.dims - 1).astype(np.int64)
        self._table_c = np.ascontiguousarray(self.table, np.int32)
        self._table_flat = self._table_c.ravel()
        self.goals = np.array(goals, np.float32).reshape(-1, 3)
        n_goals = len(self.goals)
        self.T = np.full((n_goals, n_nodes), 1e9, np.float32)
        self.next = np.full((n_goals, n_nodes), -1, np.int32)
        for goal, goal_pos in enumerate(self.goals):
            goal_node = int(self.locate(goal_pos[None])[0])
            best_s, queue = {goal_node: 0.0}, [(0.0, goal_node)]
            while queue:
                secs, here = heapq.heappop(queue)
                if secs > best_s.get(here, 1e18):
                    continue
                for neighbor, cost in links_in[here]:
                    if secs + cost < best_s.get(neighbor, 1e18):
                        best_s[neighbor] = secs + cost
                        self.next[goal, neighbor] = here
                        heapq.heappush(queue, (secs + cost, neighbor))
            for neighbor, secs in best_s.items():
                self.T[goal, neighbor] = secs
        # Where the step toward a goal goes through a jump pad or a teleporter, the place to head for is the plate or the
        # entrance, not the point it takes him to (aimed at the far point, the walker, the scripted item runner and the "next
        # step" inputs would lead through the wall or up the tower).
        self.via = np.full((n_goals, n_nodes, 3), np.nan, np.float32)
        self.move = np.zeros((n_goals, n_nodes), bool)                    # the step toward the goal from here is not plain walking
        self._enter, self._special = enter, special           # (kept for linked())
        for goal in range(n_goals):
            for node in np.nonzero(self.next[goal] >= 0)[0]:
                step_link = (int(node), int(self.next[goal, node]))
                entrance = enter.get(step_link)
                if entrance is not None:
                    self.via[goal, node] = entrance
                self.move[goal, node] = step_link in special

    def add_goals(self, points):
        """more goals (a map's holding places): their rows of T, next, via, move, of the step to take (walk) and
        of pro_step, worked out from the walking map as the first ones' were. T_walk, a scripted walker's ways to the
        items, keeps its rows. Returns the first new row. A field made by linked() after this has the rows too."""
        import heapq
        new_goals = np.array(points, np.float32).reshape(-1, 3)
        first_row, n_nodes = len(self.goals), len(self.nodes)
        way_s = np.full((len(new_goals), n_nodes), 1e9, np.float32)
        next_step = np.full((len(new_goals), n_nodes), -1, np.int32)
        new_via = np.full((len(new_goals), n_nodes, 3), np.nan, np.float32)
        new_move = np.zeros((len(new_goals), n_nodes), bool)
        jump_links = (
            getattr(self, "_jl", None) if (getattr(self, "jlink", None) is not None and getattr(self, "jd", None) is not None) else None
        )
        jump_link_rows = np.full((len(new_goals), n_nodes), -1, np.int32) if jump_links is not None else None
        for goal, goal_pos in enumerate(new_goals):
            goal_node = int(self.locate(goal_pos[None])[0])
            best_s, queue = {goal_node: 0.0}, [(0.0, goal_node)]
            while queue:
                secs, here = heapq.heappop(queue)
                if secs > best_s.get(here, 1e18):
                    continue
                for neighbor, cost in self.radj[here]:
                    if secs + cost < best_s.get(neighbor, 1e18):
                        best_s[neighbor] = secs + cost
                        next_step[goal, neighbor] = here
                        heapq.heappush(queue, (secs + cost, neighbor))
            for neighbor, secs in best_s.items():
                way_s[goal, neighbor] = secs
            for node in np.nonzero(next_step[goal] >= 0)[0]:
                step_link = (int(node), int(next_step[goal, node]))
                if jump_links is not None and step_link in jump_links:  # (a field made by linked(): its jump links, as linked() marks them)
                    jump_link_rows[goal, node], new_move[goal, node] = jump_links[step_link], True
                    continue
                entrance = self._enter.get(step_link)
                if entrance is not None:
                    new_via[goal, node] = entrance
                new_move[goal, node] = step_link in self._special
        if jump_links is not None:                  # a field made by linked() gets its jump look-ahead rows too
            self.jlink = np.concatenate([self.jlink, jump_link_rows])
            look_ahead = [JL.look_ahead(next_step[row], jump_link_rows[row], self.nodes) for row in range(len(new_goals))]
            self.jd = np.concatenate([self.jd, np.stack([ahead[0] for ahead in look_ahead]).astype(self.jd.dtype)])
            self.ji = np.concatenate([self.ji, np.stack([ahead[1] for ahead in look_ahead]).astype(self.ji.dtype)])
        own_walk = getattr(self, "walk", None) is not None and self.walk is not self.next
        self.goals = np.concatenate([self.goals, new_goals])
        self.T = np.concatenate([self.T, way_s])                 # (a new array: T_walk, where it was this one, keeps the items' rows)
        self.next = np.concatenate([self.next, next_step])
        self.via = np.concatenate([self.via, new_via])
        self.move = np.concatenate([self.move, new_move])
        if getattr(self, "walk", None) is not None:
            self.walk = np.concatenate([self.walk, next_step]) if own_walk else self.next
        if getattr(self, "pro_step", None) is not None:
            self.pro_step = np.concatenate([self.pro_step, np.zeros(way_s.shape, bool)])
        return first_row

    def linked(self, links, jumps):
        """a copy of this field whose ways also take the pros' jumps (sim/jump_links.py; links: from, to, seconds, jump).
        Its T, next, via and move are worked out again from the walking map and the links; jlink is the jump a point's
        next step is (-1: a plain step), jd and ji the first jump ahead on the way from every point (the units of way to
        its take-off, which jump)."""
        import copy
        import heapq
        field = copy.copy(self)
        n_nodes, n_goals = len(self.nodes), len(self.goals)
        links_in, jump_of_link = [list(node_links) for node_links in self.radj], {}
        for from_node, to_node, link_s, jump in links:
            links_in[to_node].append((int(from_node), float(link_s)))
            jump_of_link[(int(from_node), int(to_node))] = int(jump)
        field.radj, field.jumps, field._fwd, field._from = links_in, list(jumps), None, {}
        field._jl = jump_of_link                    # (add_goals reads it)
        field.T = np.full((n_goals, n_nodes), 1e9, np.float32)
        field.next = np.full((n_goals, n_nodes), -1, np.int32)
        for goal, goal_pos in enumerate(self.goals):
            goal_node = int(self.locate(goal_pos[None])[0])
            best_s, queue = {goal_node: 0.0}, [(0.0, goal_node)]
            while queue:
                secs, here = heapq.heappop(queue)
                if secs > best_s.get(here, 1e18):
                    continue
                for neighbor, cost in links_in[here]:
                    if secs + cost < best_s.get(neighbor, 1e18):
                        best_s[neighbor] = secs + cost
                        field.next[goal, neighbor] = here
                        heapq.heappush(queue, (secs + cost, neighbor))
            for neighbor, secs in best_s.items():
                field.T[goal, neighbor] = secs
        field.via = np.full((n_goals, n_nodes, 3), np.nan, np.float32)
        field.move = np.zeros((n_goals, n_nodes), bool)
        field.jlink = np.full((n_goals, n_nodes), -1, np.int32)
        for goal in range(n_goals):
            for node in np.nonzero(field.next[goal] >= 0)[0]:
                step_link = (int(node), int(field.next[goal, node]))
                if step_link in jump_of_link:
                    field.jlink[goal, node], field.move[goal, node] = jump_of_link[step_link], True
                    continue
                entrance = self._enter.get(step_link)
                if entrance is not None:
                    field.via[goal, node] = entrance
                field.move[goal, node] = step_link in self._special
        look_ahead = [JL.look_ahead(field.next[row], field.jlink[row], self.nodes) for row in range(n_goals)]
        field.jd, field.ji = _stack([ahead[0] for ahead in look_ahead]), _stack([ahead[1] for ahead in look_ahead])
        field.pro_step = np.zeros((n_goals, n_nodes), bool)
        return field

    def _grid(self, nav_path, dims, w):
        """nearest node for every grid cell. Cached beside the walking map, or in $ROUTE_CACHE (the game server's map
        folder is read-only): building it takes minutes on a big map (long enough to freeze the game server). Built in two
        passes: every node claims the cells within 256 units of it, the cells left (outside
        the walkable space) by brute force in chunks."""
        # the dead points are never "the nearest"
        live_idx = np.nonzero(~self.dead)[0] if self.dead.any() else np.arange(len(self.nodes))
        live_nodes = self.nodes[live_idx]
        n_live = len(live_nodes)
        cache_key = "{}x{}x{}_{}_{}".format(dims[0], dims[1], dims[2], n_live, int(self.CELL))
        cache_ext = ".grid.npz"
        legacy_ext = None
        if self.dead.any():                                  # its own file: the plain table is another run's
            import zlib
            dead_crc = zlib.crc32(self.dead.tobytes()) & 0xffffffff
            cache_key += "_live{}".format(dead_crc)
            cache_ext = ".grid_{:08x}.npz".format(dead_crc)
            legacy_ext = ".grid_live.npz"
        write_paths = [nav_path + cache_ext]
        read_paths = list(write_paths)
        if legacy_ext is not None:
            read_paths.append(nav_path + legacy_ext)
        for path in read_paths:
            try:
                with np.load(path) as cached:
                    if str(cached["key"]) == cache_key:
                        return cached["table"]
            except (OSError, KeyError, ValueError):
                pass
        dims = np.asarray(dims, np.int64)
        cell_centers = [self.lo[k] + (np.arange(dims[k]) + 0.5) * self.CELL for k in range(3)]
        nearest_flat = np.full(int(np.prod(dims)), -1, np.int64)
        best_d2 = np.full(int(np.prod(dims)), np.inf, np.float32)
        reach_cells = int(256 // self.CELL)
        cell_offsets = _stack(np.meshgrid(*[np.arange(-reach_cells, reach_cells + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        node_cells = ((live_nodes - self.lo) / self.CELL).astype(np.int64)
        for chunk_start in range(0, n_live, 1024):
            chunk_nodes = np.arange(chunk_start, min(n_live, chunk_start + 1024))
            chunk_cells = node_cells[chunk_nodes][:, None, :] + cell_offsets[None, :, :]
            inside = ((chunk_cells >= 0) & (chunk_cells < dims)).all(2)
            cells_clipped = _clip(chunk_cells, 0, dims - 1)
            centers = _stack(
                [cell_centers[0][cells_clipped[..., 0]], cell_centers[1][cells_clipped[..., 1]], cell_centers[2][cells_clipped[..., 2]]], -1
            )
            dist2 = np.where(inside, (((centers - live_nodes[chunk_nodes][:, None, :]) * w) ** 2).sum(2), np.inf).astype(np.float32).ravel()
            flat_idx = ((cells_clipped[..., 0] * dims[1] + cells_clipped[..., 1]) * dims[2] + cells_clipped[..., 2]).ravel()
            np.minimum.at(best_d2, flat_idx, dist2)
            nearest_here = np.isfinite(dist2) & (dist2 == best_d2[flat_idx])
            nearest_flat[flat_idx[nearest_here]] = np.repeat(chunk_nodes, cell_offsets.shape[0])[nearest_here]
        unclaimed = np.nonzero(nearest_flat < 0)[0]
        if len(unclaimed):
            cell_idx = _stack(np.unravel_index(unclaimed, tuple(dims)), 1)
            cell_pos = _stack([cell_centers[0][cell_idx[:, 0]], cell_centers[1][cell_idx[:, 1]], cell_centers[2][cell_idx[:, 2]]], 1) * w
            nodes_weighted = live_nodes * w
            for rest_start in range(0, len(unclaimed), 512):
                dist2 = ((cell_pos[rest_start:rest_start + 512, None, :] - nodes_weighted[None, :, :]) ** 2).sum(2)
                nearest_flat[unclaimed[rest_start:rest_start + 512]] = dist2.argmin(1)
        table = live_idx[nearest_flat].reshape(tuple(dims)).astype(np.int32)
        for path in write_paths:
            try:
                np.savez(path, table=table, key=cache_key)
                break
            except OSError:
                continue
        return table

    def locate(self, pos):
        out = qsim.locate_grid(pos, self._lo32, self._dims32, self._table_c)
        if out is not None:
            return out
        c = _clip(((pos - self.lo) * 0.03125).astype(np.int64), 0, self._dims_m1)
        return self._table_flat[(c[:, 0] * int(self._dims32[1]) + c[:, 1]) * int(self._dims32[2]) + c[:, 2]]

    def from_node(self, a):
        """seconds from point a to every point of the walking map (worked out once per point and kept)"""
        if getattr(self, "_fwd", None) is None:
            self._fwd, self._from = [[] for _ in range(len(self.nodes))], {}
            for b_, lst in enumerate(self.radj):
                for a_, c_ in lst:
                    self._fwd[a_].append((b_, c_))
        t = self._from.get(a)
        if t is None:
            import heapq
            dist, pq = {a: 0.0}, [(0.0, a)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, 1e18):
                    continue
                for v, c in self._fwd[u]:
                    if d + c < dist.get(v, 1e18):
                        dist[v] = d + c
                        heapq.heappush(pq, (d + c, v))
            t = np.full(len(self.nodes), 1e9, np.float32)
            t[list(dist)] = list(dist.values())
            self._from[a] = t
        return t

    def ways(self, far=15.9):
        """the seconds of way between any two points of the walking map (his belief of the enemy: the way to where he believes the enemy
        is): ways[b, a] is the way from a to b in sixteenths of a second, 255 = none or more than far seconds. Worked out
        once (a search from every point: half a minute on a big map) and kept in a file beside the walking map, or in
        $ROUTE_CACHE, named by a check sum of the links: another set of switches has another file."""
        import heapq
        import zlib
        n_nodes = len(self.nodes)
        links_flat = np.array(
            [(node, other, int(round(cost * 1000.0))) for node, node_links in enumerate(self.radj) for other, cost in node_links], np.int64
        ).reshape(-1, 3)
        cache_key = "{}_{:08x}_{}".format(n_nodes, zlib.crc32(links_flat.tobytes()) & 0xffffffff, int(round(far * 16)))
        file_name = os.path.basename(self.nav_path) + ".ways_" + cache_key + ".npz"
        folders = [os.path.dirname(os.path.abspath(self.nav_path))]
        for folder in folders:
            try:
                cached = np.load(os.path.join(folder, file_name))
                if str(cached["key"]) == cache_key and cached["ways"].shape == (n_nodes, n_nodes):
                    return cached["ways"]
            except (OSError, KeyError, ValueError):
                pass
        ways = np.full((n_nodes, n_nodes), 255, np.uint8)
        links_in, push, pop = self.radj, heapq.heappush, heapq.heappop
        for start in range(n_nodes):
            if self.dead[start]:
                continue
            best_s, queue = {start: 0.0}, [(0.0, start)]
            while queue:
                secs, here = pop(queue)
                if secs > best_s[here]:
                    continue
                for neighbor, cost in links_in[here]:
                    next_s = secs + cost
                    if next_s <= far and next_s < best_s.get(neighbor, 1e18):
                        best_s[neighbor] = next_s
                        push(queue, (next_s, neighbor))
            ways[start, np.fromiter(best_s.keys(), np.int64, len(best_s))] = np.minimum(
                np.rint(np.fromiter(best_s.values(), np.float64, len(best_s)) * 16.0), 254.0
            ).astype(np.uint8)
        for folder in folders:
            try:
                tmp_path = os.path.join(folder, "{}.{}.tmp.npz".format(file_name, os.getpid()))
                np.savez_compressed(tmp_path, ways=ways, key=cache_key)
                os.replace(tmp_path, os.path.join(folder, file_name))
                break
            except OSError:
                continue
        return ways



__all__ = [_k for _k in dir() if not _k.startswith("__")]
