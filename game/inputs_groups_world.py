"""World, clock, items, map, sight, hazards, belief, and intention input groups (from inputs_groups)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from enemy_ahead import Path  # noqa: E402


class GameInputGroupsWorldPart:
    """the world, item, map, belief, and intention input groups"""

    def _in_clock_and_score(self, F):
        n_seats = self.n
        rows = np.arange(n_seats)
        round_s = np.repeat(self.round_t, self.G)  # (item timers are 25 s and 35 s; the score against the best of the others)
        best_frags = self.frags_r[self.others].max(1)
        clock = _stack(
            [
                np.minimum(round_s / 120.0, 2.0),
                np.sin(2 * np.pi * round_s / 25.0),
                np.cos(2 * np.pi * round_s / 25.0),
                np.sin(2 * np.pi * round_s / 35.0),
                np.cos(2 * np.pi * round_s / 35.0),
                np.minimum(self.frags_r / 10.0, 2.0),
                np.minimum(best_frags / 10.0, 2.0),
                _clip((self.frags_r - best_frags) / 5.0, -2, 2),
            ],
            1,
        )
        if GAME_ON and self.game.any():                      # a whole game or a late round: the clock is the share of the game played
            in_game = self.game[rows // (self._others_arr().shape[1] + 1)] > 0  # (seconds / 120 held at 2 would stand still from 4:00 on)
            clock[:, 0] = np.where(in_game, round_s / GAME_LEN, clock[:, 0])
        seat_clock = self._clock_seats()
        if seat_clock is not None:                                  # a check: each seat on the clock and the score of its own training
            seat_clock_s, seat_whole_game = seat_clock
            clock[:, 0] = np.where(seat_whole_game, seat_clock_s / GAME_LEN, np.minimum(seat_clock_s / 120.0, 2.0))
            clock[:, 1], clock[:, 2] = np.sin(2 * np.pi * seat_clock_s / 25.0), np.cos(2 * np.pi * seat_clock_s / 25.0)
            clock[:, 3], clock[:, 4] = np.sin(2 * np.pi * seat_clock_s / 35.0), np.cos(2 * np.pi * seat_clock_s / 35.0)
            if self.clock_score is not None:
                others = self._others_arr()
                score_adj = np.asarray(self.clock_score, np.float32)
                assert score_adj.shape == (n_seats, others.shape[1] + 1), "clock_score: his own score and each other player's, a seat"
                own_score = self.frags_r + score_adj[:, 0]
                best_score = (self.frags_r[others] + score_adj[:, 1:]).max(1)
                clock[:, 5], clock[:, 6] = np.minimum(own_score / 10.0, 2.0), np.minimum(best_score / 10.0, 2.0)
                clock[:, 7] = _clip((own_score - best_score) / 5.0, -2, 2)
        return clock

    def _in_items(self, F):
        return self._item_blocks(F, [(ids, 0) for ids in self.slot_items], SLOT_EXISTS)

    def _in_more_items(self, F):
        return self._item_blocks(F, self.xslots, (False,) * N_XITEMS)

    def _in_place(self, F):
        where = (F.pos - self.lo) / np.maximum(self.hi - self.lo, 1.0) * 2.0 - 1.0     # where on the map
        teleports_pads = np.zeros((F.seats, 11), np.float32)                   # nearest teleporter (entrance and exit) and jump pad
        if len(self.tele_in):
            nearest = _norm(self.tele_in[None] - F.pos[:, None], axis=2).argmin(1)
            teleports_pads[:, 0:3] = F.rot(self.tele_in[nearest] - F.pos) / 1000.0
            teleports_pads[:, 3:6] = F.rot(self.tele_out[nearest] - F.pos) / 1000.0
            teleports_pads[:, 6] = 1.0
        if len(self.pads):
            nearest = _norm(self.pads[None] - F.pos[:, None], axis=2).argmin(1)
            teleports_pads[:, 7:10] = F.rot(self.pads[nearest] - F.pos) / 1000.0
            teleports_pads[:, 10] = 1.0
        pad_dest = np.zeros((F.seats, 3), np.float32)                    # where the nearest jump pad sends him
        if len(self.pads):
            nearest = _norm(self.pads[None] - F.pos[:, None], axis=2).argmin(1)
            pad_dest = _clip(F.rot(self.pad_dest[nearest] - F.pos) / 1000.0, -3, 3)
        spawn_pts = np.zeros((F.seats, 12), np.float32)                   # the four nearest spawn points
        if len(self.spawns):
            spawn_dist = _norm(self.spawns[None, :, :] - F.pos[:, None, :], axis=2)
            order = np.argsort(spawn_dist, axis=1)[:, :4]
            for j in range(min(4, len(self.spawns))):
                spawn_pts[:, 3 * j:3 * j + 3] = _clip(F.rot(self.spawns[order[:, j]] - F.pos) / 1000.0, -3, 3)
        return np.concatenate([where, teleports_pads, pad_dest, spawn_pts], 1).astype(np.float32)

    def _in_sight(self, F):
        zoom_scale = np.where(self.zoom, ZOOM, 1.0)[:, None]         # a coarse picture along the view (zoomed: a smaller angle)
        grid_yaw, grid_pitch = (
            F.yaw[:, None] + self.view_grid[None, :, 0] * zoom_scale,
            F.pitch[:, None] + self.view_grid[None, :, 1] * zoom_scale,
        )
        view_dirs = _stack([np.cos(grid_pitch) * np.cos(grid_yaw), np.cos(grid_pitch) * np.sin(grid_yaw), -np.sin(grid_pitch)], 2).astype(
            np.float32
        )
        view = self._sense_rays_each(np.arange(len(F.eye)), F.eye, view_dirs, 2000.0, mask=self.sight)   # what he sees where he looks (a
        #                                                          clip brush is not drawn; each seat's own trace: SENSE_POINT)
        up_dirs = self.up_dirs                                    # what is above
        up_dirs_world = _stack(
            [
                F.yaw_cos[:, None] * up_dirs[None, :, 0] - F.yaw_sin[:, None] * up_dirs[None, :, 1],
                F.yaw_sin[:, None] * up_dirs[None, :, 0] + F.yaw_cos[:, None] * up_dirs[None, :, 1],
                np.repeat(up_dirs[None, :, 2], F.seats, 0),
            ],
            2,
        ).astype(np.float32)
        above = self.w.rays_each(F.eye, up_dirs_world, 512.0)
        if self.fov_sight:
            up_angles = getattr(self, "_ud_ang", None)             # (the fixed rays' angles, made once and kept)
            if up_angles is None or up_angles[0] is not up_dirs:
                up_angles = self._ud_ang = (
                    up_dirs,
                    np.where(np.hypot(up_dirs[:, 0], up_dirs[:, 1]) > 1e-3, np.arctan2(up_dirs[:, 1], up_dirs[:, 0]), 0.0),
                    np.arcsin(_clip(up_dirs[:, 2], -1, 1)),
                )
            up_azimuth, up_elev = up_angles[1], up_angles[2]
            half_width_rad, half_height_rad, _ = self.fov()
            in_fov = (np.abs(up_azimuth)[None, :] <= half_width_rad[:, None]) & (
                np.abs(up_elev[None, :] + F.pitch[:, None]) <= half_height_rad[:, None]
            )
            above = np.where(in_fov, above, UNSEEN).astype(np.float32)
        long_dirs = self.long_dirs                                  # long level distances
        long_dirs_world = _stack(
            [
                F.yaw_cos[:, None] * long_dirs[None, :, 0] - F.yaw_sin[:, None] * long_dirs[None, :, 1],
                F.yaw_sin[:, None] * long_dirs[None, :, 0] + F.yaw_cos[:, None] * long_dirs[None, :, 1],
                np.zeros((F.seats, len(long_dirs)), np.float32),
            ],
            2,
        ).astype(np.float32)
        far = self.w.rays_each(F.pos, long_dirs_world, 2000.0)
        if self.fov_sight:
            long_angles = getattr(self, "_ld_ang", None)
            if long_angles is None or long_angles[0] is not long_dirs:
                long_angles = self._ld_ang = (long_dirs, np.arctan2(long_dirs[:, 1], long_dirs[:, 0]))
            long_azimuth = long_angles[1]
            in_fov = (np.abs(long_azimuth)[None, :] <= half_width_rad[:, None]) & (np.abs(F.pitch)[:, None] <= half_height_rad[:, None])
            far = np.where(in_fov, far, UNSEEN).astype(np.float32)
        return np.concatenate([view, above, far], 1).astype(np.float32)

    def _in_hazards(self, F):
        """lava or slime at 8 bearings, 96 and then 224 units out"""
        haz = np.zeros((F.seats, 16), np.float32)
        cos_y_cos_a, sin_y_sin_a = F.yaw_cos[:, None] * _HAZ_COS[None], F.yaw_sin[:, None] * _HAZ_SIN[None]   # (both radii: one call)
        sin_y_cos_a, cos_y_sin_a = F.yaw_sin[:, None] * _HAZ_COS[None], F.yaw_cos[:, None] * _HAZ_SIN[None]
        n_radii = len(HAZ_DIST)
        spot_x = _stack([F.pos[:, 0:1] + (cos_y_cos_a - sin_y_sin_a) * dist for dist in HAZ_DIST])     # (radii, players, 8)
        spot_y = _stack([F.pos[:, 1:2] + (sin_y_cos_a + cos_y_sin_a) * dist for dist in HAZ_DIST])
        starts = (
            _stack([spot_x, spot_y, np.broadcast_to(np.repeat(F.pos[:, 2:3], 8, 1), spot_x.shape)], 3).reshape(-1, 3).astype(np.float32)
        )
        floor_frac = self.w.rays(starts, np.array([[0, 0, -1.0]], np.float32), 1200.0).reshape(n_radii, F.seats, 8)
        floor_z = F.pos[None, :, 2:3] - floor_frac * 1200.0  # the floor under that spot (a liquid's bottom: the ray goes through it)
        contents = self.w.contents_n(_stack([spot_x, spot_y, floor_z + 4.0], 3).reshape(-1, 3)).reshape(n_radii, F.seats, 8)
        for radius in range(n_radii):
            haz[:, 8 * radius:8 * radius + 8] = ((contents[radius] & (C_LAVA | C_SLIME)) != 0) & (floor_frac[radius] < 0.999)
        return haz

    def _in_map_reader(self, F):
        """what the map reader says about his cell and the enemy's (the enemy's: while seen or heard within 5 s)"""
        n_seats = self.n
        out = np.zeros((n_seats, 32), np.float32)
        if self.cell_table is not None:
            out[:, 0:16] = self.cell_table[self._cell(F.pos, np.ones(n_seats, bool)).astype(np.int64)]
            out[:, 16:32] = self.cell_table[self._cell(F.known, F.since_seen < 5.0).astype(np.int64)] * (F.since_seen < 5.0)[:, None]
        return out

    # ---------------------------------------------------------------- his belief of the enemy (_v02_update keeps it; these read it)
    def _in_game_left_and_his_noise(self, F):
        n_seats = self.n
        if self.v02_left is not None:
            left = np.broadcast_to(np.asarray(self.v02_left, np.float32), (n_seats,))
        else:
            group = F.belief["grp"]
            round_len_s = np.where(self.kind == NORMAL, self.round_len, np.where(self.kind == MOVE, self.move_len, 15.0))
            round_len_s = round_len_s * self.round_fac
            if GAME_ON:                                      # (a whole game or a late round: the share of the game left)
                round_len_s = np.where(self.game > 0, GAME_LEN, round_len_s)
            left = _clip(1.0 - self.round_t / np.maximum(round_len_s, 1e-3), 0.0, 1.0)[group]
            seat_clock = self._clock_seats()
            if seat_clock is not None:  # (a check: his own clock; a whole-games network: the share of the game left)
                seat_len_s = round_len_s[group] if isinstance(round_len_s, np.ndarray) else round_len_s
                seat_len_s = np.where(seat_clock[1], GAME_LEN, seat_len_s)
                if self.clock_len is not None:
                    clock_len_s = np.asarray(self.clock_len, np.float64)
                    seat_len_s = np.where(clock_len_s > 0, clock_len_s, seat_len_s)
                left = _clip(1.0 - seat_clock[0] / np.maximum(seat_len_s, 1e-3), 0.0, 1.0)
        out = np.zeros((n_seats, 3), np.float32)
        out[:, 0] = left
        out[:, 1] = F.belief["loud"]
        out[:, 2] = F.belief["by"] < 1.0
        return out

    def _in_his_place_on_the_map(self, F):
        n_seats = self.n
        out = np.zeros((n_seats, 9), np.float32)
        if len(self.v02_zs):                                 # his height among the map's standing places
            out[:, 0] = np.searchsorted(self.v02_zs, F.pos[:, 2] + 1.0) / float(len(self.v02_zs))
        else:
            out[:, 0] = _clip((F.pos[:, 2] - self.lo[2]) / max(1.0, float(self.hi[2] - self.lo[2])), 0.0, 1.0)
        if self.v02_cell is not None:                        # the pros' numbers for his cell
            cell_size, cell_lo, cell_dims, cell_index, cell_rows = self.v02_cell
            cell = np.floor(F.pos / cell_size).astype(np.int64) - cell_lo
            inside = ((cell >= 0) & (cell < cell_dims)).all(1)
            cell = _clip(cell, 0, cell_dims - 1)
            out[:, 1:8] = cell_rows[np.where(inside, cell_index[cell[:, 0], cell[:, 1], cell[:, 2]], 0)]
        if F.belief["see"] is not None:                         # the share of the pros' blind-shot places nearest him in clear line
            out[:, 8] = F.belief["see"].sum(1) / float(V02_SLOTS)
        return out

    def _in_what_he_knows_of_the_enemy(self, F):
        n_seats = self.n
        rows, enemy_slot, bel_ok, belief_age_s = np.arange(n_seats), F.belief["so"], F.belief["bel_ok"], F.belief["bt"]
        out = np.zeros((n_seats, 18), np.float32)
        # the pickups and weapons he heard him take: how long ago, and where
        heard_delayed = self._evd(
            "v02_h", np.concatenate([F.belief["ht"][:, None], self.v02_hp[rows, enemy_slot]], 1).astype(np.float32)
        )
        out[:, 0] = np.minimum(heard_delayed[:, 0], 20.0) / 20.0
        out[:, 1:4] = _clip(F.rot(heard_delayed[:, 1:4] - F.pos) / 1500.0, -2.0, 2.0) * (heard_delayed[:, 0] < 90.0)[:, None]
        out[:, 4] = np.where(bel_ok, np.minimum(belief_age_s * 400.0, 3000.0) / 3000.0, 1.0)
        enemy_cols = np.zeros((n_seats, 9), np.float32)
        dmg_on = getattr(self, "dmg_on", None)                  # (a group of more than two: the damage dealt to that player)
        enemy_cols[:, 0] = np.minimum((self.dmg_life if dmg_on is None or dmg_on.shape[1] == 2 else dmg_on[rows, enemy_slot]) / 200.0, 2.0)
        enemy_life_s = self.e_life[rows, enemy_slot]
        seat_clock = self._clock_seats()                            # (a check: his own clock)
        enemy_cols[:, 1] = (
            np.minimum(np.minimum(enemy_life_s, self.round_t[F.belief["grp"]] if seat_clock is None else seat_clock[0]), 60.0) / 60.0
        )
        enemy_cols[:, 2] = enemy_life_s < 90.0
        enemy_cols[:, 3:6] = np.minimum(self.v02_pk[rows, enemy_slot], 2.0) / 2.0
        enemy_cols[:, 6:9] = self.e_got[rows, enemy_slot][:, [2 + RL, 2 + RG, 2 + LG]]
        out[:, 5:14] = self._evd("v02_e", enemy_cols)
        out[:, 14] = bel_ok                                  # (the last four: the believed place; read by no first layer of 3.0c's)
        out[:, 15:18] = _clip(F.rot(F.belief["bel"] - F.pos) / 1500.0, -2.0, 2.0) * bel_ok[:, None]
        return out

    def _in_since_he_took_each_item(self, F):
        n_seats = self.n
        rows = np.arange(n_seats)
        out = np.ones((n_seats, V02_ITEMS), np.float32)
        took = F.belief["took"]
        if self.nI:
            item_dist = _norm(self.item_pos[None, :, :] - F.pos[:, None, :], axis=2)
            for slot, (item_ids, rank) in enumerate(self.v02_slots):
                if len(item_ids) > rank:
                    slot_dist = item_dist[:, item_ids]
                    nearest = slot_dist.argmin(1) if rank == 0 else np.argsort(slot_dist, axis=1)[:, rank]
                    out[:, slot] = np.minimum(took[rows, item_ids[nearest]], 40.0) / 40.0
        return out

    def _v02_update(self, F):
        """his belief of the enemy brought up to this frame (the seen or heard of this frame reaches it as late as his reaction
        time), the look at the pros' blind-shot places nearest him, then its clocks run on. F.belief holds what the belief's groups read,
        as it stood before the clocks ran on. Kept here, so a game server's plugin, which does not call step(), has them too."""
        n_seats = self.n
        rows = np.arange(n_seats)
        rows_col = rows[:, None]
        others = self._others_arr()
        other_slot = self._slot(others)
        group = rows // (others.shape[1] + 1)
        others_since_seen, others_acquired, others_place = self._v02_others()
        self.v02_q.append(
            (
                others_since_seen <= 0.0,
                np.array(others_acquired, bool),
                np.array(others_place, np.float32),
                np.array(self._slot(F.enemy), np.int64),
            )
        )
        while len(self.v02_q) > self.react_frames + FOCUS_LOSS + 1:
            self.v02_q.pop(0)
        fresh, others_acquired, others_place, enemy_slot = self.v02_q[0]
        if self.react_seat is not None:                      # each seat as late as its own delay
            pick = np.maximum(0, len(self.v02_q) - 1 - (self.react_seat + FOCUS_LOSS))
            fresh, others_acquired, others_place, enemy_slot = (_hist_pick(self.v02_q, j_, pick) for j_ in range(4))
        if fresh.any():
            self.v02_bt[rows_col, other_slot] = np.where(fresh, 0.0, self.v02_bt[rows_col, other_slot])
            heard_seat, heard_other = np.nonzero(fresh & ~others_acquired)  # ... heard only (running within HEAR): the rough place
            if len(heard_seat):
                self.v02_ht[heard_seat, other_slot[heard_seat, heard_other]] = 0.0
                self.v02_hp[heard_seat, other_slot[heard_seat, heard_other]] = others_place[heard_seat, heard_other]
        belief_age_s = self.v02_bt[rows, enemy_slot]
        bel_ok = belief_age_s < V02_KNOWN
        # where he believes the enemy is: the last known place moved on by the enemy's last seen velocity (at most 1 s)
        believed = (F.known + self.last_vel * np.minimum(belief_age_s, 1.0)[:, None]).astype(np.float32)
        self._believed_on_path(F, believed, belief_age_s, self.v02_ht[rows, enemy_slot])
        self.v02_bel, self.v02_bel_ok = believed, bel_ok          # (the rules, the truth labels and his legs read these)
        self.v02_bt_now = belief_age_s                                 # (how old his belief is, seconds: the rules read it)
        belief = dict(
            so=enemy_slot,
            grp=group,
            bt=belief_age_s,
            bel=believed,
            bel_ok=bel_ok,
            ht=self.v02_ht[rows, enemy_slot],
            loud=self.v02_loud,
            by=self.v02_by,
            took=self.v02_took,
            see=None,
            order=None,
            dist=None,
        )
        n_places = len(self.v02_pp)
        if n_places:  # the look at the pros' blind-shot places: every V02_SEE_EVERY frames a player
            n_near = min(V02_SLOTS, n_places)
            place_dist = _norm(self.v02_pp[None, :, :] - F.pos[:, None, :], axis=2)
            order = np.argsort(place_dist, axis=1)[:, :n_near]
            self.v02_tick += 1
            looking = np.nonzero((self.v02_tick + self.seat_phase[rows]) % V02_SEE_EVERY == 0)[0]   # (the seat's phase, 3.0g G1b)
            if len(looking):
                places = order[looking]
                ends = (self.v02_pp[places].reshape(-1, 3) + np.array([0, 0, V02_SEE_LIFT], np.float32)).astype(np.float32)
                self.v02_see[looking[:, None], places] = self._v02_clear(
                    np.repeat(F.eye[looking], n_near, axis=0).astype(np.float32), ends
                ).reshape(len(looking), n_near)
            belief.update(see=self.v02_see[rows_col, order], order=order, dist=place_dist[rows_col, order])
        F.belief = belief
        self.v02_bt = np.minimum(self.v02_bt + DT, 99.0).astype(np.float32)     # its clocks
        self.v02_ht = np.minimum(self.v02_ht + DT, 99.0).astype(np.float32)
        self.v02_took = np.minimum(self.v02_took + DT, 99.0).astype(np.float32)
        self.v02_by = np.minimum(self.v02_by + DT, 99.0).astype(np.float32)
        self.v02_loud = (self.v02_loud * (1.0 - DT / V02_LOUD_T)).astype(np.float32)

    def _believed_on_path(self, F, believed, belief_age_s, heard_age_s):
        """(ex_3.0_3, DEVIATIONS.md 36) a seat whose PREDICTS_ENEMY_RIGHT is on believes an enemy lost from sight on his path (game/enemy_ahead.py
        Path: gravity, floors, walls, from where he was last seen, at the speed he read and the age of both), for the second the belief is moved
        on; after it where the path then was. Heard later than seen: the rough place, as every seat. Fills believed [n, 3] in place"""
        n = len(believed)
        S = self.__dict__.get("_bel_path")
        if S is None or len(S["since"]) != n:
            S = self._bel_path = dict(since=np.full(n, 99.0), seen=[None] * n)
        visible, right = np.asarray(F.visible, bool)[:n], self.predicts(np.arange(n))
        S["since"] = np.where(visible, 0.0, S["since"] + DT)
        for i in np.nonzero(visible & right)[0]:             # (the last sight of him: the path is made only once he is out of view)
            S["seen"][i] = self.seen_start(F, int(i))
        for i in np.nonzero(right & ~visible & (S["since"] < 5.0) & (np.asarray(F.since_seen)[:n] < 5.0) & (heard_age_s > belief_age_s))[0]:
            if S["seen"][i] is None:
                continue
            if not isinstance(S["seen"][i][0], Path):
                S["seen"][i] = (Path(self.w, *S["seen"][i][0]), S["seen"][i][1])
            path, age_s = S["seen"][i]
            believed[i] = path.at(age_s + min(float(S["since"][i]), 1.0))

    # ---------------------------------------------------------------- his goal
    def _in_intention(self, F):
        """the goal he chose: the way to it, its item's state, which goal, how long he has been on it"""
        n_seats = self.n
        out = np.zeros((n_seats, 16), np.float32)
        route = self.route
        intent = self.intent
        if route is not None:
            node = route.locate(F.pos)
            goal_row = self._trip_goal(intent, node)
            alt_ways = self._alt()
            for seats_on, ways in alt_ways:                               # (a jump run, or jumps open in games: the ways with those jumps)
                goal_row[seats_on] = self._trip_goal(intent[seats_on], node[seats_on], ways, who=np.nonzero(seats_on)[0])
            route = self._ways_rows(route)                             # (ENEMY_WAY: the hunting seats' rows; else the field itself)
            alt_ways = [(seats_on, self._ways_rows(ways)) for seats_on, ways in alt_ways]
            valid = goal_row >= 0
            goal = np.maximum(goal_row, 0)
            node_off_s = _norm(route.nodes[node] - F.pos, axis=1) / 320.0
            time_s = route.T[goal, node]
            next_node = route.walk[goal, node]
            via = route.via[goal, node]
            goal_pos = route.goals[goal]
            for seats_on, ways in alt_ways:
                time_s, next_node, via = (
                    np.where(seats_on, ways.T[goal, node], time_s),
                    np.where(seats_on, ways.next[goal, node], next_node),
                    np.where(seats_on[:, None], ways.via[goal, node], via),
                )
                goal_pos = np.where(seats_on[:, None], ways.goals[goal], goal_pos)    # (RJ_RUN_P: a try's goal row is the landing)
            ok = valid & (time_s < 1e8)
            waypoint = np.where((next_node >= 0)[:, None], route.nodes[np.maximum(next_node, 0)], goal_pos)
            # on the ground: a jump pad's plate, a teleporter's entrance
            waypoint = np.where(((self.state[: len(node), 6] > 0.5) & ~np.isnan(via[:, 0]))[:, None], via, waypoint)
            out[:, 0] = np.minimum((time_s + node_off_s) / 10.0, 2.0) * ok
            out[:, 1:4] = _clip(F.rot(waypoint - F.pos) / 200.0, -1.0, 1.0) * ok[:, None]
            item_row = np.minimum(goal, len(self.route_item) - 1)    # (a holding place's row is no item's: see below)
            route_items = getattr(self, "_route_items_table", None)             # (made once per map and kept)
            if route_items is None or route_items[0] is not self.route_item:
                route_items = self._route_items_table = (
                    self.route_item,
                    np.array(self.route_item),
                    np.array([self.item_def[i_][2] for i_ in self.route_item], np.float32),
                )
            respawn_s = route_items[2][item_row]
            since_taken_s = self.bel_t[np.arange(n_seats), item_row]
            since_taken_s = np.where(self.sees_right(np.arange(n_seats)), np.maximum(since_taken_s, 0.0), since_taken_s)   # (before he can know it: 0)
            out[:, 4] = (since_taken_s >= respawn_s) * valid
            out[:, 5] = np.minimum(np.maximum(0.0, respawn_s - since_taken_s) / 30.0, 2.0) * valid
        out[intent >= EN_INTENT, 4:6] = 0.0                      # (the enemy, a holding place: no item, nothing to be "up")
        intent_onehot = _EYE_INT[intent]
        out[:, 6:12] = intent_onehot[:, :6]
        out[:, 12] = np.minimum(self.intent_t / 10.0, 2.0)
        out[:, 13:15] = intent_onehot[:, 6:8]                          # (the yellow armors)
        out[:, 15] = self.intent == EN_INTENT
        return out

    # ---------------------------------------------------------------- sight rays, close walls and cover; splash places
    def _in_sight_rays_close_walls_and_cover(self, F):
        """30 foveal and mid-field sight rays, 16 close wall rays all round (<= 256 units), 4 cover flags (would a step put him
        out of the enemy's line)"""
        n_seats = self.n
        out = np.zeros((n_seats, 50), np.float32)
        gain = float(SIGHT24_G)
        zoom_scale = np.where(self.zoom[:n_seats], ZOOM, 1.0)[:, None]
        grid = self.view_grid_24h
        grid_yaw = F.yaw[:n_seats, None] + grid[None, :, 0] * zoom_scale
        grid_pitch = F.pitch[:n_seats, None] + grid[None, :, 1] * zoom_scale
        view_dirs = _stack([np.cos(grid_pitch) * np.cos(grid_yaw), np.cos(grid_pitch) * np.sin(grid_yaw), -np.sin(grid_pitch)], 2).astype(
            np.float32
        )
        out[:, :30] = self._sense_rays_each(np.arange(n_seats), F.eye[:n_seats].astype(np.float32), view_dirs, 3000.0, mask=self.sight) * gain
        out[:, 30:46] = np.minimum(self.walls[:n_seats] * 2.0, 1.0).astype(np.float32) * gain
        round_kind = self.kind[np.arange(n_seats) // (self._others_arr().shape[1] + 1)]
        alone = round_kind == MOVE
        sees_enemy = np.asarray(F.visible, bool)[:n_seats]
        bel_src, bel_src_ok = self._bel_src("cover24", np.nonzero((~alone) & (self.hp[:n_seats] > 0) & ~sees_enemy)[0])
        bel_ok = np.asarray(bel_src_ok if bel_src_ok is not None else np.zeros(n_seats, bool), bool)[:n_seats]
        belief_age_s = np.asarray(getattr(self, "v02_bt_now", np.full(n_seats, 99.0, np.float32)), np.float32)[:n_seats]
        has_ref = (~alone) & (self.hp[:n_seats] > 0) & (sees_enemy | (bel_ok & (belief_age_s < 5.0)))
        who = np.nonzero(has_ref)[0]
        if len(who):
            believed = np.asarray(self.v02_bel if bel_src is None else bel_src, np.float32)
            ref_pos = np.where(sees_enemy[who, None], F.known[who], believed[who]).astype(np.float32)
            ref_eye = ref_pos + np.array([0.0, 0.0, VIEW_H], np.float32)
            own_eye = F.eye[who].astype(np.float32)
            out[who, 46] = (1.0 - self._v02_clear(own_eye, ref_eye).astype(np.float32)) * gain
            cos_who, sin_who = F.yaw_cos[who], F.yaw_sin[who]
            for col, ray in ((47, 4), (48, 12), (49, 8)):
                wall_dir = self.wall_dirs[ray]
                step_dir = _stack(
                    [
                        cos_who * wall_dir[0] - sin_who * wall_dir[1],
                        sin_who * wall_dir[0] + cos_who * wall_dir[1],
                        np.zeros(len(who), np.float32),
                    ],
                    1,
                ).astype(np.float32)
                step_units = np.minimum(72.0, np.maximum(0.0, self.walls[who, ray] * 512.0 - 18.0))
                step_eye = (own_eye + step_dir * step_units[:, None]).astype(np.float32)
                out[who, col] = (1.0 - self._v02_clear(step_eye, ref_eye).astype(np.float32)) * gain
        return out

    def _in_splash_places(self, F):
        """where a rocket could splash an unseen believed enemy by a corner or a lip: made with the rocket aim (_in_rocket_aim)"""
        return self._splash_places[:self.n]
