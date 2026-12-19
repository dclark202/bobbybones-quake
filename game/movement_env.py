"""Item-to-item movement task in the simulator, many players at once (one process)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from movement_nav import *  # noqa: F401,F403
from movement_nav import _MoveHelperMixin, _norm, _stack  # noqa: F401


class MoveEnv(_MoveHelperMixin):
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
        self.field = NavField(goals, MG.graph(self.w, nav_path, spawn_pts), world=self.w, jumps=self.jumps)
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
            if via is not None:                               # a step through a teleporter is shown as its entrance, not as the far
                use_via = has_next & ~np.isnan(via[:, 0])     # place it takes him to; one through a jump pad as its plate, until the
                pad = np.nonzero(use_via & (step_kinds[-1] == 1))[0]    # pad has thrown him: then as where it takes him
                if len(pad):
                    use_via[pad] = ~pad_thrown(pos[pad], vel[pad, 2], ground[pad], via[pad], waypoint[pad])
                waypoint = np.where(use_via[:, None], via, waypoint)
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
