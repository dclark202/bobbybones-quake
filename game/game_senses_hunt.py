"""Small-item/enemy beliefs, v02 hunt visibility, and enemy stack tracking."""
from game_base3 import *  # noqa: F401,F403
import events as _events  # noqa: E402  (W-101: the list of what he perceived)


class GameSensesHuntPart:
    """Enemy/item belief updates, hunt visibility grid, and enemy stack tracker."""

    def _sm_update(self):
        """what each player knows about the small items (sm_bel): as _belief_update's rule for the bigger ones"""
        item_ids = self.sm_ids
        if not item_ids:
            return
        n_seats = self.n
        if self.sm_bel is None or len(self.sm_bel) != n_seats:
            self.sm_bel = np.full((n_seats, len(item_ids)), 99.0, np.float32)
        self.sm_bel = np.minimum(self.sm_bel + DT, 99.0).astype(np.float32)
        group_size = self._others_arr().shape[1] + 1
        group = np.arange(n_seats) // group_size
        items_up = self.item_up[:, item_ids]
        pos = self.state[:, :3]
        if self.sm_prev is not None and self.sm_prev.shape == items_up.shape:
            for match_idx, slot in zip(*np.nonzero(self.sm_prev & ~items_up)):   # taken since the last look: who is in earshot knows
                members = np.arange(match_idx * group_size, (match_idx + 1) * group_size)
                in_earshot = np.linalg.norm(pos[members] - self.item_pos[item_ids[slot]], axis=1) < self._evt_reach(members)
                in_earshot &= self._hear_ok(members, pos=self.item_pos[item_ids[slot]])
                self.sm_bel[members[in_earshot], slot] = 0.0
        self.sm_prev = items_up.copy()
        if self.bel_tick % 16:                               # the look at their places: every 0.4 s
            return
        eye = self._eye(self.state)
        yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
        view_dir = np.stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
        cone_cos = self.fov()[2][:n_seats]
        # every item at once (W-230: the item-by-item loop's numbers; the sight of every (item, facing seat) in one call, each trace its
        # own row: game/game_sense_trace.py)
        ids = np.asarray(item_ids, np.int64)
        to_item = self.item_pos[ids][:, None, :] - eye[None]                     # items x players x 3
        dist = np.linalg.norm(to_item, axis=2) + 1e-6
        item_dir = (to_item / dist[..., None]).astype(np.float32)
        slot_of, facing = np.nonzero(((item_dir * view_dir[None]).sum(2) > cone_cos[None, :]) & (dist < BELIEF_SEE) & (self.hp > 0)[None, :])
        if not len(facing):
            return
        target = self.item_pos[ids[slot_of]]                 # (each seat's own trace: SENSE_POINT)
        sees = self._sense_sees(facing, eye[facing], target, item_dir[slot_of, facing], dist[slot_of, facing], BELIEF_SEE)
        slot_of, seers = slot_of[sees], facing[sees]
        if not len(seers):
            return
        is_up = items_up[group[seers], slot_of]
        respawn_s = np.array([float(self.item_def[item][2]) for item in item_ids], np.float64).astype(self.sm_bel.dtype)[slot_of]
        since_s = self.sm_bel[seers, slot_of]
        self.sm_bel[seers, slot_of] = np.where(is_up, 99.0, np.where(since_s >= respawn_s, respawn_s / 2.0, since_s))

    def _sm_facts(self):
        """the small items' places' fixed facts on this map, worked out once a map (from item_pos, item_def, sm_ids and sm_places as
        _setup_items made them; made again when any of the four is another object): (each place's point: its member nearest its
        middle [places, 3], read-only; each place's kind [places]; per place: its first member's item_def entry, each member's respawn
        seconds, each member's item number; (W-230) the same as flat arrays for _in_small_items' numbers worked out for every place at
        once: dict(hp [places] the place gives health, cap, amount [places] its first member's, start [places] its first member's index
        in the members laid end to end, col [members] each member's column of sm_bel, item [members] its item number, respawn [members]
        its respawn seconds; all read-only))"""
        key = (self.item_pos, self.item_def, self.sm_ids, self.sm_places)
        held = getattr(self, "_sm_facts_held", None)
        if held is not None and all(a is b for a, b in zip(held[0], key)):
            return held[1]
        item_ids, places = self.sm_ids, self.sm_places
        place_points = []
        for members in places:
            member_pos = self.item_pos[[item_ids[member] for member in members]]
            place_points.append(member_pos[np.linalg.norm(member_pos - member_pos.mean(0), axis=1).argmin()])
        place_points = np.array(place_points, np.float32)
        place_points.flags.writeable = False
        kinds = np.array([SM_KINDS[self.item_def[item_ids[place_members[0]]][:2]] for place_members in places])
        kinds.flags.writeable = False
        per_place = tuple((self.item_def[item_ids[members[0]]], tuple(float(self.item_def[item_ids[member]][2]) for member in members),
                           [item_ids[member] for member in members]) for members in places)
        flat = dict(hp=np.array([pp[0][0] == "hp" for pp in per_place], bool),
                    cap=np.array([float(pp[0][3]) for pp in per_place], np.float64),
                    amount=np.array([float(pp[0][1]) for pp in per_place], np.float64),
                    start=np.cumsum([0] + [len(members) for members in places[:-1]]).astype(np.int64),
                    col=np.array([member for members in places for member in members], np.int64),
                    item=np.array([item_ids[member] for members in places for member in members], np.int64),
                    respawn=np.array([float(self.item_def[item_ids[member]][2]) for members in places for member in members], np.float64))
        for v in flat.values():
            v.flags.writeable = False
        facts = (place_points, kinds, per_place, flat)
        self._sm_facts_held = (key, facts)                   # (the four objects held with the facts: an object's id is never reused)
        return facts

    def _in_small_items(self, F):
        """the inputs of the small items (N_ITEMS), place by place, nearest first; zeros on a map without them"""
        n_seats = self.n
        out = np.zeros((n_seats, N_ITEMS), np.float32)
        item_ids, places = self.sm_ids, self.sm_places
        if not item_ids or self.sm_bel is None or len(self.sm_bel) != n_seats:
            return out
        route = self.route
        seats = np.arange(n_seats)
        place_points, kinds, per_place, flat = self._sm_facts()   # (a place's point: its member nearest its middle; see _sm_facts)
        if route is not None and self.sm_g0 is None:
            self.sm_g0 = route.add_goals(place_points)
        if route is not None:
            node = route.locate(F.pos)
            node_off_s = np.linalg.norm(route.nodes[node] - F.pos, axis=1) / 320.0
            way_s = route.T[self.sm_g0:self.sm_g0 + len(places), node] + node_off_s[None, :]   # places x players
        else:
            way_s = np.linalg.norm(place_points[:, None, :] - F.pos[None, :, :], axis=2) / 320.0
        order = np.argsort(way_s, axis=0)[:SM_SLOTS]         # slots x players: nearest first
        # every place at once (W-230: the place-by-place loop's numbers, each element by the same float32 / float64 operations): a place
        # is up where any member is believed up; it gives min(cap - his own, amount x the members up) / 50
        is_hp = flat["hp"][:, None]
        member_up = self.sm_bel[:, flat["col"]] >= flat["respawn"].astype(self.sm_bel.dtype)[None, :]   # players x members
        n_up = np.add.reduceat(member_up.astype(np.int64), flat["start"], axis=1).T                   # places x players
        is_up = n_up > 0
        own = np.where(is_hp, self.hp[None, :], self.armor[None, :])
        gives = (np.minimum(np.maximum(flat["cap"].astype(own.dtype)[:, None] - own, 0.0), flat["amount"][:, None] * n_up) / 50.0
                 ).astype(np.float32)
        if SM_PASS and self.training_books:                  # (SM_PASS, a counter) by the truth, not by what he knows (W-243: a training
            #                                                  book: sm_open and sm_took feed the counter alone)
            if self.sm_open is None or self.sm_open.shape != (len(places), n_seats):
                self.sm_open, self.sm_took = np.zeros((len(places), n_seats), bool), np.zeros((n_seats, len(places)), bool)
            group_size = self._others_arr().shape[1] + 1
            items_up_truth = self.item_up[seats // group_size]
            n_up_truth = np.add.reduceat(items_up_truth[:, flat["item"]].astype(np.int64), flat["start"], axis=1).T   # places x players
            own_truth = np.where(is_hp, self.hp[None, :n_seats], self.armor[None, :n_seats])
            gives_truth = np.minimum(np.maximum(flat["cap"].astype(own_truth.dtype)[:, None] - own_truth, 0.0),
                                     flat["amount"][:, None] * n_up_truth).astype(np.float32)
            alive = (self.hp[:n_seats] > 0)[None, :]
            new_open = ~self.sm_open & (way_s < 1.0) & (gives_truth > 0) & alive
            took_open = (self.sm_open | new_open) & self.sm_took.T
            pass_counts = self.stats["sm_pass"]
            np.add.at(pass_counts, kinds, new_open.sum(1))
            np.add.at(pass_counts, 5 + kinds, took_open.sum(1))
            self.sm_open = (self.sm_open | new_open) & ~self.sm_took.T & (way_s < 2.0) & alive
            self.sm_took[:] = False
        # every slot at once (W-230: the slot-by-slot loop's numbers; F.rot's operations on slots x players)
        n_slots = order.shape[0]
        slot_ids = np.arange(n_slots)
        col = slot_ids * SM_F + (slot_ids == SM_SLOTS - 1)   # each slot's first column (the last slot's first holds a place)
        if n_slots == SM_SLOTS:                              # the last slot holds a place (fewer places on a map: zero)
            out[:, (SM_SLOTS - 1) * SM_F] = 1.0
        out[np.broadcast_to(seats, order.shape), col[:, None] + kinds[order]] = 1.0
        place_point = place_points[order]                    # slots x players x 3

        def rot(v):                                          # (F.rot on slots x players x 3)
            fwd, left, up = F.yaw_cos * v[..., 0] + F.yaw_sin * v[..., 1], -F.yaw_sin * v[..., 0] + F.yaw_cos * v[..., 1], v[..., 2]
            r = np.empty(fwd.shape + (3,), np.result_type(fwd, left, up))
            r[..., 0], r[..., 1], r[..., 2] = fwd, left, up
            return r

        def put(first, vals):                                # vals slots x players x k into columns col + first ... col + first + k - 1
            k = vals.shape[2]
            out[:, ((col + first)[:, None] + np.arange(k)[None, :]).reshape(-1)] = vals.transpose(1, 0, 2).reshape(n_seats, -1)
        put(5, np.clip(rot(place_point - F.pos[None]) / 1000.0, -3, 3))
        slot_way_s = way_s[order, seats[None, :]]
        out[:, col + 8] = np.where(slot_way_s < 1e8, np.minimum(slot_way_s / 10.0, 3.0), 3.0).T
        if route is not None:
            next_node = route.next[self.sm_g0 + order, node[None, :]]
            step_dir = rot(np.where((next_node >= 0)[..., None], route.nodes[np.maximum(next_node, 0)], place_point) - F.pos[None])[..., :2]
            put(9, step_dir / (np.linalg.norm(step_dir, axis=-1, keepdims=True) + 1e-6))
        out[:, col + 11] = is_up[order, seats[None, :]].T
        out[:, col + 12] = gives[order, seats[None, :]].T
        return out

    PAD_W = ("RL", "RG", "LG")                               # (3.0g H3) the big three in this order (the item picker's pad inputs, the readouts)
    PAD_BACK_U = 10.0                                        # (3.0g H3) "seconds until it is back" as read: seconds / 10 (a weapon's 5 s: 0.5)

    def pad_belief(self):
        """(3.0g H3; BUILD.md "The second build", H3: the item picker's facts) [n, 6] float32: for the rocket launcher, the railgun and
        the lightning gun (PAD_W's order), "the pad is believed up" (1 / 0) and "seconds until it is back" (/ PAD_BACK_U, at most 3; 0
        when believed up), from his own item belief (bel_t: the seconds since he knew it taken, by sight and hearing, ITEM_BELIEF; the
        same belief the yellow armors' timers and his chosen item's "is up" read): believed up where those seconds reach its respawn
        time (99: seen up, or nothing known); a weapon with several pads: believed up when any is, back in the least. 0 and 0 where
        the map has none. Never the truth. Read only"""
        n = self.n
        out = np.zeros((n, 6), np.float32)
        for j_, lab_ in enumerate(self.PAD_W):
            up_ = np.zeros(n, bool)
            back_ = np.full(n, np.inf)
            has_ = False
            for g_, (l_, it_) in enumerate(zip(self.route_goal, self.route_item)):
                if l_ != lab_ or g_ >= self.bel_t.shape[1]:
                    continue
                has_ = True
                since_ = np.asarray(self.bel_t[:n, g_], np.float64)
                resp_ = float(self.item_def[it_][2])
                up_ |= since_ >= resp_
                back_ = np.minimum(back_, np.maximum(0.0, resp_ - since_))
            if not has_:
                continue
            out[:, 2 * j_] = up_
            out[:, 2 * j_ + 1] = np.where(up_, 0.0, np.minimum(back_ / self.PAD_BACK_U, 3.0))
        return out

    def pad_truth(self):
        """(3.0g H3, the readouts only) [n, 3] bool: the big three's pads up now, the truth (PAD_W's order; any of a weapon's pads), and
        [3] bool: the map has one"""
        n = self.n
        m = np.arange(n) // (self._others_arr().shape[1] + 1)
        up = np.zeros((n, 3), bool)
        has = np.zeros(3, bool)
        for j_, lab_ in enumerate(self.PAD_W):
            for l_, it_ in zip(self.route_goal, self.route_item):
                if l_ == lab_:
                    up[:, j_] |= self.item_up[m, it_]
                    has[j_] = True
        return up, has

    def _pad_bel_count(self):
        """(3.0g H3) stats["pad_bel"] [3, 4] for his seats (script 0, counted) alive in a normal round, each of the big three the map has:
        frames, frames his belief "believed up" equals the truth, frames believed up, frames truly up"""
        st = self.stats.get("pad_bel")
        if st is None:
            return
        n = self.n
        m = np.arange(n) // (self._others_arr().shape[1] + 1)
        on = (self.script[:n] == 0) & self._counted(np.arange(n)) & (self.hp[:n] > 0) & (self.rsp_wait[:n] <= 0) & (self.kind[m] == NORMAL)
        if not on.any():
            return
        bel = self.pad_belief()[:, 0::2] > 0.5
        up, has = self.pad_truth()
        for j_ in range(3):
            if not has[j_]:
                continue
            st[j_] += (float(on.sum()), float((on & (bel[:, j_] == up[:, j_])).sum()), float((on & bel[:, j_]).sum()),
                       float((on & up[:, j_]).sum()))

    def _belief_update(self):
        """ITEM_BELIEF: what each player knows about the things he can go for (see ITEM_BELIEF)"""
        self._sm_update()
        if not self.route_item:
            return
        self._belief_items()
        if self.training_books:                              # (W-243: a counter of the trainer's readouts)
            self._pad_bel_count()                            # (3.0g H3: his belief of the big three's pads against the truth, counted)

    def _belief_items(self):
        """ITEM_BELIEF: the route items' belief (bel_t) this frame: an item taken heard within earshot, the items' places looked at"""
        n_seats = self.n
        eye = self._eye(self.state)
        yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
        view_dir = _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
        group_size = self._others_arr().shape[1] + 1
        group = np.arange(n_seats) // group_size
        route_items = np.array(self.route_item)
        items_up = self.item_up[:, route_items]              # (matches, goals): the truth
        self.bel_t = np.minimum(self.bel_t + DT, 99.0).astype(np.float32)
        pos = self.state[:, :3]
        if self.bel_prev is not None and self.bel_prev.shape == items_up.shape:
            for match_idx, goal in zip(*np.nonzero(self.bel_prev & ~items_up)):   # taken since the last look: who is in earshot knows
                members = np.arange(match_idx * group_size, (match_idx + 1) * group_size)
                in_earshot = _norm(pos[members] - self.item_pos[route_items[goal]], axis=1) < self._evt_reach(members)
                in_earshot &= self._hear_ok(members, pos=self.item_pos[route_items[goal]])
                self.bel_t[members[in_earshot], goal] = 0.0
                taken_at = self.item_pos[route_items[goal]]
                took_it = _norm(pos[members] - taken_at, axis=1) < 120.0     # (the one who took it)
                known_pos = np.asarray(self.known, np.float32)[members]
                saw_it = np.asarray(self.acquired, bool)[members] & (_norm(known_pos - taken_at, axis=1) < 150.0)
                heard_only = members[in_earshot & ~took_it & ~saw_it]
                if len(heard_only):
                    self.bel_t[heard_only, goal] = (SM_ITEM_SD * self.dice_n("item taken heard time", heard_only)).astype(np.float32)
        self.bel_prev = items_up.copy()
        self.bel_tick += 1
        if self.bel_tick % 4:                                # the look at the items' places: ten times a second
            return
        # every item at once (W-230: the item-by-item loop's numbers; the sight of every (item, facing seat) in one call, each trace
        # its own row: game/game_sense_trace.py)
        to_item = self.item_pos[route_items][:, None, :] - eye[None]             # items x players x 3
        dist = _norm(to_item, axis=2) + 1e-6
        item_dir = (to_item / dist[..., None]).astype(np.float32)
        goal_of, facing = np.nonzero(((item_dir * view_dir[None]).sum(2) > self.fov()[2][:n_seats][None, :]) & (dist < BELIEF_SEE)
                                     & (self.hp > 0)[None, :])
        if not len(facing):
            return
        target = self.item_pos[route_items[goal_of]]         # (each seat's own trace: SENSE_POINT)
        sees = self._sense_sees(facing, eye[facing], target, item_dir[goal_of, facing], dist[goal_of, facing], BELIEF_SEE)
        goal_of, seers = goal_of[sees], facing[sees]
        if not len(seers):
            return
        is_up = items_up[group[seers], goal_of]
        respawn_s = np.array([float(self.item_def[item][2]) for item in route_items], np.float64).astype(self.bel_t.dtype)[goal_of]
        since_s = self.bel_t[seers, goal_of]
        self.bel_t[seers, goal_of] = np.where(is_up, 99.0, np.where(since_s >= respawn_s, respawn_s / 2.0, since_s))

    def _v02_init(self, bsp):
        """the memory and the map tables of the inputs of his belief of the enemy"""
        n_seats = self.n
        group_size = self._others_arr().shape[1] + 1
        self.v02_left = None                                # a game server sets it: the share of the game's time left
        self.v02_loud = np.zeros(n_seats, np.float32)       # how loud he has been (0 to 1; see V02_LOUD_T)
        self.v02_by = np.full(n_seats, 99.0, np.float32)    # seconds since he made a noise with an enemy believed in earshot
        # per other player (by his place in the group, as e_got): seconds since he last saw or heard him in this round and that
        # player's life as he knows it (99: nothing believed)
        self.v02_bt = np.full((n_seats, group_size), 99.0, np.float32)
        self.v02_ht = np.full((n_seats, group_size), 99.0, np.float32)   # ... seconds since he last heard him,
        self.v02_hp = np.zeros((n_seats, group_size, 3), np.float32)     # ... and about where
        self.v02_pk = np.zeros((n_seats, group_size, 3), np.float32)     # ... his pickups heard or seen this life: mega, red, yellow or green armor
        self.v02_took = np.full((n_seats, self.nI), 99.0, np.float32)    # per item: seconds since this player took it (99: not in this round)
        self.v02_tick = 0
        self.v02_q = []                                     # the last frames' sightings: they reach these inputs a reaction time late
        self.v02_slots = [(np.asarray(slot_ids, np.int64), 0) for slot_ids in self.slot_items] + \
            [(np.asarray(slot_ids, np.int64), reach) for slot_ids, reach in self.xslots]
        route = self.route
        stand_heights = (
            route.nodes[~route.dead][:, 2] if route is not None else self.spots[:, 2] if self.spots is not None else np.zeros(0, np.float32)
        )
        self.v02_zs = np.sort(np.asarray(stand_heights, np.float32))   # the heights of the map's standing places
        self.v02_ways = route.ways() if route is not None else None     # seconds of way between any two points (RouteField.ways)
        places_dir = os.path.join(_paths.SIM, "pro_places")
        map_name = os.path.splitext(os.path.basename(bsp))[0].lower()
        self.v02_cell = None                                # the pros' numbers by cell: size, lowest cell, cells a side, cell -> row, rows
        path = os.path.join(places_dir, map_name + "_cells.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                cells_doc = json.load(handle)
            cells = [each_cell for each_cell in (cells_doc.get("cells") or []) if each_cell.get("outcome_over_expected") is not None]
            if cells:
                cell_idx = np.array([each_cell["cell"] for each_cell in cells], np.int64).reshape(-1, 3)
                cell_lo = cell_idx.min(0)
                cell_dims = cell_idx.max(0) - cell_lo + 1
                cell_row = np.zeros(tuple(int(coord) for coord in cell_dims), np.int32)
                rows = np.zeros((len(cells) + 1, 7), np.float32)
                top_log = math.log1p(max(float(each_cell.get("sightings", 0.0)) for each_cell in cells)) or 1.0
                for row, cell in enumerate(cells):
                    weapon_shares = cell.get("weapon_shares") or {}
                    rows[row + 1] = (
                        min(1.0, max(-1.0, float(cell["outcome_over_expected"]) / 0.3)),
                        math.log1p(float(cell.get("sightings", 0.0))) / top_log,
                        float(weapon_shares.get("rockets", 0.0)) / 100.0,
                        float(weapon_shares.get("rail", 0.0)) / 100.0,
                        float(weapon_shares.get("lightning", 0.0)) / 100.0,
                        min(1.0, float(cell.get("push_share", 0.0) or 0.0) / 50.0),
                        1.0,
                    )
                    cell_row[tuple(int(coord) for coord in cell_idx[row] - cell_lo)] = row + 1
                self.v02_cell = (np.array(cells_doc["cell"], np.float32), cell_lo, cell_dims, cell_row, rows)
        self.pf_map = map_name                              # (the lists of places a weapon are read at their first use)
        self.v02_pp = np.zeros((0, 3), np.float32)          # the pros' places: where,
        self.v02_pf = np.zeros((0, 4), np.float32)          # ... the share of their blind shots, met, hit, how standing there fares
        path = os.path.join(places_dir, map_name + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                places = json.load(handle).get("places") or []
            if places:
                self.v02_pp = np.array([place["pos"] for place in places], np.float32).reshape(-1, 3)
                self.v02_pf = np.array(
                    [
                        [
                            min(1.0, float(place.get("share", 0.0) or 0.0) / 15.0),
                            min(1.0, float(place.get("met_share", 0.0) or 0.0) / 100.0),
                            min(1.0, float(place.get("hit_share", 0.0) or 0.0) / 100.0),
                            min(1.0, max(-1.0, float((place.get("standing_there") or {}).get("outcome_over_expected", 0.0) or 0.0) / 0.3)),
                        ]
                        for place in places
                    ],
                    np.float32,
                )
        self.v02_see = np.zeros((n_seats, len(self.v02_pp)), bool)   # per player and place: the line from his eyes was clear at the last look

    def _v02_others(self):
        """per other player of his group (the columns of _others_arr): seconds since seen or heard, noticed in view, his
        last known place"""
        s2_ = getattr(self, "seen2", None)
        if s2_ is None:
            return self.seen_t[:, None], self.acquired[:, None], self.known[:, None, :]
        return s2_, self.acq2, self.known2

    def _v02_round(self, done):
        """a new round for these players: nothing is believed, nothing was taken (his belief of the enemy)"""
        self.v02_bt[done], self.v02_ht[done], self.v02_pk[done], self.v02_took[done] = 99.0, 99.0, 0.0, 99.0
        self.v02_loud[done], self.v02_by[done], self.v02_see[done] = 0.0, 99.0, False
        self.trend_mem.since[done] = 1e9                     # (HEAR_TREND: a new round: no earlier sound of anyone; the round is a match's)
        for q_ in self.v02_q:                                # (the sightings of the round before, still on their way)
            q_[0][done] = False
        self._es_set(done, slice(None), spawn=True)
        _events.keeper(self).clear(done)                     # (W-101) a new round: the lists of what they perceived start empty
        self._rocket_round(np.asarray(done, bool))           # (ex_3.0_3) the rockets' clocks start again (game/rocket_row.py)
        self._fr_round(done)                                 # (3.0f S1) the fair records of the enemy's weapons start empty (game/fair_records.py)

    # ---- B-257: the enemy's stack, believed (see EN_STACK)
    def _es_init(self):
        """the belief's state: per player and other player of his group (by his place in the group, as v02_bt): expected
        health and armor, their variances, seconds since pinned; and the damage he has dealt each, not yet taken off"""
        n = self.n
        ng_ = self._others_arr().shape[1] + 1
        self.es_h = np.full((n, ng_), SPAWN_HP, np.float32)
        self.es_a = np.zeros((n, ng_), np.float32)
        self.es_vh = np.zeros((n, ng_), np.float32)
        self.es_va = np.zeros((n, ng_), np.float32)
        self.es_pin = np.zeros((n, ng_), np.float32)
        self.es_dmg = np.zeros((n, ng_), np.float32)        # the damage he dealt each since the last frame of the belief

    def _es_set(self, rows, cols, spawn=True):
        """rows' belief of cols: a known spawn (spawn=True) or nothing known (the unseen enemy's average and spread)"""
        if spawn:
            self.es_h[rows, cols], self.es_a[rows, cols], self.es_vh[rows, cols], self.es_va[rows, cols] = SPAWN_HP, 0.0, 0.0, 0.0
            self.es_pin[rows, cols] = 0.0
        else:
            self.es_h[rows, cols], self.es_a[rows, cols] = ES_MU_H, ES_MU_A
            self.es_vh[rows, cols], self.es_va[rows, cols] = ES_SD_H ** 2, ES_SD_A ** 2
            self.es_pin[rows, cols] = 99.0

    def note_dealt(self, i, v, dmg):
        """(EN_STACK) player i hit player v (another of his group, alive after the hit) for dmg points (health and armor
        together, before the armor's share): his belief of v's stack loses it at the next frame of the belief. step()
        does it for the hits of each frame; a game server's plugin calls it with the game's count of what he dealt."""
        if True and dmg > 0:
            self.es_dmg[i, self._slot(v)] += float(dmg)

    def _es_take(self, j, k, kind, val, cap):
        """player j saw or heard player k (by place in the group) take a health or armor item of value val to cap"""
        if kind == "hp":
            h, v = float(self.es_h[j, k]), float(self.es_vh[j, k])
            if cap <= 100:                                   # (+25 and +50: taken only under 100, so he was under 100)
                h = min(h, 99.0)
            sd = math.sqrt(max(v, 1.0))
            f = min(1.0, max(0.0, (cap - (h + val)) / (2.0 * sd) + 0.5))      # (the share of the belief the cap does not cut)
            self.es_h[j, k], self.es_vh[j, k] = min(float(cap), h + val), v * f
        else:
            a, v = float(self.es_a[j, k]), float(self.es_va[j, k])
            sd = math.sqrt(max(v, 1.0))
            f = min(1.0, max(0.0, (cap - (a + val)) / (2.0 * sd) + 0.5))
            self.es_a[j, k], self.es_va[j, k] = min(float(cap), a + val), v * f

    def _es_update(self):
        """a frame of the belief (observe() calls it; a game server's plugin on a frame without observe()): the damage he
        dealt, a pain sound heard, the tick above 100, the drift while unseen, the clocks"""
        n_seats = self.n
        seats = np.arange(n_seats)
        others = self._others_arr()
        other_slot = self._slot(others)                      # (players, others): their places in the group
        seat_col = seats[:, None]
        # the damage he dealt: off the armor's share while it lasts (as _damage), the rest off the health (never below 1:
        # the blow that kills is not counted, note_dealt)
        dealt = self.es_dmg
        if (dealt > 0).any():
            armor_took = np.minimum(self.es_a, np.ceil(ARMOR_ABSORB * dealt))
            self.es_a = (self.es_a - armor_took).astype(np.float32)
            self.es_h = np.maximum(self.es_h - (dealt - armor_took), 1.0).astype(np.float32)
        self.es_dmg = np.zeros_like(self.es_h)
        # a pain sound heard on this frame pins the health into its band
        pain_t = getattr(self, "pain_t", None)
        if pain_t is not None:
            heard_pain = np.nonzero(pain_t[:n_seats] < 0.5 * DT)[0]
            if len(heard_pain):
                pain_src = getattr(self, "pain_src", None)
                pained = (
                    others[heard_pain, 0]
                    if pain_src is None
                    else np.where(pain_src[heard_pain] >= 0, pain_src[heard_pain], others[heard_pain, 0])
                )
                slot = self._slot(pained)
                pain_band = self.pain_b[heard_pain]
                health, health_var = self.es_h[heard_pain, slot], self.es_vh[heard_pain, slot]
                band_lo = np.where(pain_band == 0, 1.0, 25.0 * pain_band).astype(np.float32)
                band_hi = np.where(pain_band >= 3, 1e9, 25.0 * pain_band + 24.0).astype(np.float32)
                in_band = (health >= band_lo) & (health <= band_hi)
                low_band = pain_band < 3
                self.es_h[heard_pain, slot] = np.where(
                    low_band & ~in_band, 0.5 * (band_lo + np.minimum(band_hi, 99.0)), np.where(~low_band & ~in_band, 87.5, health)
                )
                self.es_vh[heard_pain, slot] = np.where(
                    low_band,
                    np.where(in_band, np.minimum(health_var, ES_BAND_VAR), ES_BAND_VAR),
                    np.where(in_band, health_var, np.maximum(health_var, ES_BAND_VAR)),
                )
                self.es_pin[heard_pain, slot] = np.where(low_band, 0.0, self.es_pin[heard_pain, slot])
        # health and armor over 100 tick down a point a second
        self.es_h = np.where(self.es_h > 100.0, np.maximum(100.0, self.es_h - DT), self.es_h).astype(np.float32)
        self.es_a = np.where(self.es_a > 100.0, np.maximum(100.0, self.es_a - DT), self.es_a).astype(np.float32)
        # unseen: toward the unseen enemy's average, the spread toward its spread
        noticed = np.zeros(self.es_h.shape, bool)
        noticed[seat_col, other_slot] = np.asarray(self._v02_others()[1], bool)
        drift = (DT / ES_TAU) * ~noticed
        self.es_h = (self.es_h + drift * (ES_MU_H - self.es_h)).astype(np.float32)
        self.es_a = (self.es_a + drift * (ES_MU_A - self.es_a)).astype(np.float32)
        self.es_vh = (self.es_vh + 2.0 * drift * (ES_SD_H ** 2 - self.es_vh)).astype(np.float32)
        self.es_va = (self.es_va + 2.0 * drift * (ES_SD_A ** 2 - self.es_va)).astype(np.float32)
        self.es_pin = np.minimum(self.es_pin + DT, 99.0).astype(np.float32)

    def _in_enemy_stack(self, F):
        """the inputs of N_ES (see EN_STACK), about the enemy of each player (F.enemy; in a group: the one he attends to)"""
        n_seats = self.n
        out = np.zeros((n_seats, N_ES), np.float32)
        self._es_update()
        seats = np.arange(n_seats)
        enemy_slot = self._slot(F.enemy)
        out[:, 0] = np.minimum(self.es_pin[seats, enemy_slot], 30.0) / 30.0
        group = seats // (self._others_arr().shape[1] + 1)
        out[self.kind[group] == MOVE] = 0.0                    # (no enemy about)
        out = self._evd("es", out)
        return out

    def note_hunt(self, valid):
        """HUNT (and FIGHT_TARGET): the enemy as his target is reached when he is in view, given up where nothing is
        believed of him any more (valid: his intention has a route goal). Sight marks the hunt done (his choice freed) for a seat
        whose ENEMY_WAY is off (3.0c's game); for a seat whose ENEMY_WAY is on it marks the arrival only. step() calls it; a game
        server's plugin from intent_release()"""
        en_ = self.intent == EN_INTENT
        vis_ = np.asarray(self.visible, bool)[:len(en_)]
        vis_ = vis_ & (np.asarray(self.cmb_k)[:len(en_)] != 3)
        # (3.0d, ENEMY_WAY) for such a seat sight marks the arrival only: the hunt goes on until the enemy dies or nothing is believed
        # of him (valid false: intent_gone below)
        ends_on_sight = ~np.asarray(self.seat("ENEMY_WAY"), bool)[:len(en_)]
        self.intent_done = self.intent_done | (en_ & vis_ & ends_on_sight)
        self.intent_arr = self.intent_arr | (en_ & vis_)      # (1.7a) arrived, not ended: the keep choice may keep the hunt
        self.intent_gone = self.intent_gone | (en_ & ~np.asarray(valid, bool))
        return en_, vis_

    def _v02_void(self, j, v):
        """player j knows that player v died: where he believed him, and where he heard him, is void (his belief of the enemy)"""
        self.v02_bt[j, self._slot(v)] = self.v02_ht[j, self._slot(v)] = 99.0
        for q_ in self.v02_q:
            q_[0][j, (self._slot(v) - self._slot(j)) % (q_[0].shape[1] + 1) - 1] = False

    def note_noise(self, shot, hop, steps):
        """the noise each player made this frame, by the events hear() is called with: a shot with anything but the
        gauntlet, a jump or a landing, a frame of running steps (his belief of the enemy: how loud he has been; that he made a noise with
        an enemy believed in earshot). A game server's plugin calls it beside hear()."""
        up_ = self.hp > 0
        add_ = (np.asarray(steps, np.float32) + V02_LOUD_EVT * (np.asarray(shot, np.float32) + np.asarray(hop, np.float32))) * up_
        self.v02_loud = np.minimum(1.0, self.v02_loud + (DT / V02_LOUD_T) * add_).astype(np.float32)
        oth_ = self._others_arr()
        kn_ = self._v02_others()[2]
        delayed_ = np.asarray(self.seat("NOISE_DELAYED"), bool)
        if delayed_.any() and getattr(self, "_known2_hist", None):    # (3.0d, NOISE_DELAYED) the enemy's place as old as his reaction time:
            H_ = self._known2_hist                           # the last known places as observe() kept them, his reaction delay ago
            rf_ = np.broadcast_to(np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.int64), (self.n,))
            pick_ = np.maximum(0, len(H_) - rf_)
            old_ = np.stack([H_[int(k_)][i_] for i_, k_ in enumerate(pick_)], 0).reshape(kn_.shape)
            kn_ = np.where(delayed_[:, None, None], old_, kn_)
        near_ = ((self.v02_bt[np.arange(self.n)[:, None], self._slot(oth_)] < V02_BY_KNOWN)
                 & (_norm(kn_ - self.state[:, None, :3], axis=2) < EAR_RANGE)).any(1)
        self.v02_by = np.where((np.asarray(shot, bool) | np.asarray(hop, bool) | np.asarray(steps, bool)) & near_ & up_, 0.0, self.v02_by).astype(np.float32)

    def note_take(self, i, it):
        """player i took item it: he knows when (his belief of the enemy: since he last took it); a mega, a red, a yellow or a green armor is
        counted by every other player who hears it (as the pickup sound: HEAR_EVT) or has him in view. A game server's
        plugin calls it at every pickup."""
        _events.keeper(self).took(i, it)                     # (W-101) his pickup and the enemy's, as perceived, into the lists
        self.v02_took[i, it] = 0.0
        self.item_rows.took(i, it)                           # (3.1, W-102: his own pickup, for the item rows' belief)
        self._fr_took(i, it)                                 # (3.0f S1) a weapon taken, seen or heard: the fair records (game/fair_records.py)
        lab = self.item_def[it][4]
        if True and self.item_def[it][0] in ("hp", "ar") and int(self.kind[self._match_of(i)]) != MOVE:
            kd_, val_, _, cap_, _ = self.item_def[it]        # (B-257) every health and armor pickup heard or seen: the belief of his stack
            a2_ = getattr(self, "acq2", None)
            for j in self._mates(i):
                sees = bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(i) - self._slot(j)) % (a2_.shape[1] + 1) - 1])
                if sees or (_norm(self.state[j, :3] - self.state[i, :3]) < self._evt_reach(j) and self._hear1(j, i)):
                    self._es_take(j, self._slot(i), kd_, float(val_), float(cap_))
        k = 0 if lab == "MH" else 1 if lab == "RA" else 2 if lab in ("YA", "GA") else -1
        if k < 0 or int(self.kind[self._match_of(i)]) == MOVE:     # (alone on the map: nobody else is about)
            return
        s = self.state
        a2_ = getattr(self, "acq2", None)
        for j in self._mates(i):
            sees = bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(i) - self._slot(j)) % (a2_.shape[1] + 1) - 1])
            if sees or (_norm(s[j, :3] - s[i, :3]) < self._evt_reach(j) and self._hear1(j, i)):
                self.v02_pk[j, self._slot(i), k] += 1.0

    def _v02_clear(self, a, b):
        """is the line a -> b clear, for many pairs, as the eye sees (the sight mask); b may lie V02_SEE_TOL deep in a wall"""
        dd = _norm(b - a, axis=1)
        fr = self.w.lines(a, b, mask=self.sight)
        return fr * dd >= dd - V02_SEE_TOL

    def note_holds(self):
        """TARGETS: who stands at the holding place that is his intention: it is reached (he may choose anew at every
        reading; it stays his target while he chooses it). step() calls it; a game server's plugin must, every frame.
        Returns who stands at his place, and who reached it on this frame."""
        at = self._hold_at(np.arange(self.n), self.intent)
        new = at & ~self.intent_done
        self.intent_done = self.intent_done | at
        self.intent_arr = self.intent_arr | at                # (1.7a) arrived, not ended: the keep choice may hold the place
        return at, new
