"""(carry stage 4) jump and rocket-jump practice: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_jumps_plan import GameJumpsPlanPart  # noqa: E402


class GameJumpsPart(GameJumpsPlanPart):
    """jump and rocket-jump practice"""

    def _jump_place(self, i):
        """a jump run: player i begins a try a second or two of way before the take-off of one of the pros' jumps (which one:
        _jump_draw), with the item behind it as his target; the item is put back if it was taken"""
        jumps_with_tries = list(self.jump_tries)
        if JUMP_WEIGHT and self.jrun_open[i]:                # (JUMP_WEIGHT) the try before, not over: into his success
            self._jump_learn(int(self.jrun_k[i]), False)
        self.jrun_open[i] = JUMP_WEIGHT and bool(self._counted(i))
        jump = self._jump_draw(jumps_with_tries)
        entry = int(self.rng.integers(len(self.jump_tries[jump])))
        goal, starts, ways_idx = self.jump_tries[jump][entry]
        ways = self.jfields[ways_idx]
        self.jrun_f[i] = ways_idx
        far_start = JUMP_FAR_P > 0 and self.rng.random() < JUMP_FAR_P and len(self.jump_far.get((jump, entry), ())) > 0
        if far_start:                                        # (JUMP_FAR_P) further back, moving along the way
            starts = self.jump_far[(jump, entry)]
        runup_start = JUMP_RUNUP > 0 and not far_start and (jump, entry) in self.jrunup
        if runup_start:                                      # (JUMP_RUNUP) a near try of a fast jump: room for a hop or two
            starts = self.jrunup[(jump, entry)]
        node = int(starts[int(self.rng.integers(len(starts)))])
        next_node = int(ways.next[goal, node])
        spot, toward = ways.nodes[node], (ways.nodes[next_node] if next_node >= 0 else ways.goals[goal])
        if runup_start and (jump, entry) in self.jrunup_line:  # (JUMP_RUNUP) a straight run-up: from a route node, at the take-off
            spot, toward = self.route.nodes[node], self.jump_a[jump]
        face_deg = math.degrees(math.atan2(toward[1] - spot[1], toward[0] - spot[0])) + float(self.rng.uniform(-40, 40))
        vel = (0, 0, 0)
        if far_start or runup_start:
            along = np.array([toward[0] - spot[0], toward[1] - spot[1]], np.float64)
            along = along / max(1e-6, float(np.hypot(*along)))
            speed_ups = JUMP_FAR_SPEED
            if JUMP_VARY:                                    # (JUMP_VARY) his speed and line along the way vary
                speed_ups = float(self.rng.uniform(220.0, 420.0))
                turn_rad = math.radians(float(self.rng.uniform(-12, 12)))
                along = np.array(
                    [
                        along[0] * math.cos(turn_rad) - along[1] * math.sin(turn_rad),
                        along[0] * math.sin(turn_rad) + along[1] * math.cos(turn_rad),
                    ]
                )
            vel = (float(along[0] * speed_ups), float(along[1] * speed_ups), 0.0)
        elif JUMP_VARY and self.rng.random() < 0.5:          # (JUMP_VARY) a near start half the time already moving
            along = np.array([toward[0] - spot[0], toward[1] - spot[1]], np.float64)
            along = along / max(1e-6, float(np.hypot(*along)))
            turn_rad = math.radians(float(self.rng.uniform(-15, 15)))
            speed_ups = float(self.rng.uniform(0.0, 350.0))
            vel = (
                float((along[0] * math.cos(turn_rad) - along[1] * math.sin(turn_rad)) * speed_ups),
                float((along[0] * math.sin(turn_rad) + along[1] * math.cos(turn_rad)) * speed_ups),
                0.0,
            )
        pro_start = jump in self.jstart and (
            jump >= getattr(self, "n_real_jumps", 10**9) or (PRO_JSTART_P > 0 and self.rng.random() < PRO_JSTART_P)
        )
        if pro_start:                                        # (PRO_JSTART_P) a pro's own state before the take-off
            far_start = False
            pro_pos, pro_vel, pro_yaw = self.jstart[jump]
            sample = int(self.rng.integers(len(pro_pos)))
            pro_spot = [float(coord) for coord in pro_pos[sample]]
            face_deg, vel = float(pro_yaw[sample]), tuple(float(coord) for coord in pro_vel[sample])
            if JUMP_VARY and jump < getattr(self, "n_real_jumps", 10 ** 9):   # (JUMP_VARY) around the pro's state, not on it
                turn_rad = math.radians(float(self.rng.uniform(-8, 8)))
                speed_factor = float(self.rng.uniform(0.9, 1.1))
                vel = (
                    speed_factor * (vel[0] * math.cos(turn_rad) - vel[1] * math.sin(turn_rad)),
                    speed_factor * (vel[0] * math.sin(turn_rad) + vel[1] * math.cos(turn_rad)),
                    vel[2],
                )
                face_deg += float(self.rng.uniform(-20, 20))
                pro_spot[0] += float(self.rng.uniform(-8, 8))
                pro_spot[1] += float(self.rng.uniform(-8, 8))
            self.w.reset(i, tuple(pro_spot), vel, face_deg)
        else:
            if JUMP_SOLID_FIX and (ways_idx, node) in self.jnode_fix:    # (JUMP_SOLID_FIX) the free spot next to a solid one
                spot = self.jnode_fix[(ways_idx, node)]
            self.w.reset(i, (spot[0], spot[1], spot[2] + 9.0), vel, face_deg)
        self._fresh(i, face_deg)
        self.jrun_far[i] = far_start
        if JUMP_OVER_ANY:                                    # (JUMP_OVER_ANY) he stands where he begins
            self.jrun_lift[i] = pro_spot if pro_start else (spot[0], spot[1], spot[2] + 9.0)
        if far_start and not JUMP_VARY:
            self.sp_hist[i] = JUMP_FAR_SPEED                 # (his speed of the last frames: what he moves at, not a gain)
        elif pro_start or runup_start or (JUMP_VARY and (vel[0] or vel[1])):
            self.sp_hist[i] = float(math.hypot(vel[0], vel[1]))
        match_idx = self._match_of(i)
        self.item_up[match_idx, self.route_item[goal]], self.item_t[match_idx, self.route_item[goal]] = True, 0.0
        if goal < self.bel_t.shape[1]:
            self.bel_t[i, goal] = 99.0                       # ... and he knows it is there
        self.item_rows.told_up(i, self.route_item[goal])      # (3.1, W-102: the same, in the item rows' belief)
        if self.route_goal[goal] in ("MH", "RA"):
            self.it_t[i, 0 if self.route_goal[goal] == "MH" else 1] = 99.0
        self.jrun_it[i], self.jrun_paid[i], self._replaced = self.route_item[goal], 0.0, True
        if getattr(self, "jrun_spd", None) is not None and len(self.jrun_spd) == self.n:
            self.jrun_spd[i] = 0.0                           # (JRUN_SPEED_BACK) a new try's speed pay counts from nothing
        self.run_k[i] = INTENTS.index(self.route_goal[goal])
        self.intent_new[i], self.intent_done[i] = True, True     # the target is read at once
        self.jrun_k[i], self.jrun_t[i] = jump, 2.0 * float(ways.T[goal, node]) + JUMP_TRY_SLACK
        self.jrun_edge[i], self.jrun_over[i], self.jrun_new[i] = False, False, True
        self.jrun_past[i] = False
        if self._counted(i):
            self.stats["jump_tries"][min(jump, 63)] += 1
            self.stats["jump_far"][2 if far_start else 0] += 1

    def _jump_draw(self, jumps_with_tries):
        """which of the jumps with tries a new try is for, one draw from the game's random stream. With JUMP_WEIGHT the jumps he
        fails more often are drawn more: the weight is 1 less his success (at least JUMP_W_FLOOR); the jumps he makes at
        JUMP_W_DROP or more get none (with JUMP_KEEP_CLOSED: only those open in games, and the stuck spots); JUMP_FOCUS's jumps
        weigh JUMP_FOCUS_W times more; no jump gets more than JUMP_W_CAP of the draws (with few left: 1.5 times an even share).
        Without JUMP_WEIGHT every jump as often as any other. Called by _jump_place."""
        if JUMP_WEIGHT:                                      # (JUMP_WEIGHT) the jumps he fails more often
            last_jump_idx = 63
            weights = np.maximum(JUMP_W_FLOOR, 1.0 - self.jw_s[np.minimum(np.array(jumps_with_tries, np.int64), last_jump_idx)])
            if JUMP_W_DROP > 0:                              # (JUMP_W_DROP) the jumps he makes at this rate or more: no tries
                dropped = self.jw_s[np.minimum(np.array(jumps_with_tries, np.int64), last_jump_idx)] >= JUMP_W_DROP
                if JUMP_KEEP_CLOSED:                         # (JUMP_KEEP_CLOSED) ... only those open in games (and the stuck spots)
                    dropped = dropped & self.jdrop_ok[np.array(jumps_with_tries, np.int64)]
                weights = np.where(dropped, 0.0, weights)
                if weights.sum() <= 0:
                    weights = np.ones(len(jumps_with_tries))
            if JUMP_FOCUS:                                   # (JUMP_FOCUS) the jumps the owner named: more tries
                weights = weights * self.jfocus[np.array(jumps_with_tries, np.int64)]
            if JUMP_W_CAP > 0 and (weights > 0).sum() > 1:       # (JUMP_W_CAP) no one jump above this share of the draws
                cap_share = max(JUMP_W_CAP, 1.5 / float((weights > 0).sum()))      # (with few jumps left: 1.5x an even share)
                for _ in range(6):
                    shares = weights / weights.sum()
                    if (shares <= cap_share + 1e-9).all():
                        break
                    over_cap = shares > cap_share
                    weights = np.where(
                        over_cap, cap_share * weights[~over_cap].sum() / max(1e-9, 1.0 - cap_share * over_cap.sum()), weights
                    )
            return int(jumps_with_tries[int(self.rng.choice(len(jumps_with_tries), p=weights / weights.sum()))])
        return int(jumps_with_tries[int(self.rng.integers(len(jumps_with_tries)))])

    def _jump_learn(self, k, over):
        """(JUMP_WEIGHT) one try at jump k into his success there (see JUMP_WEIGHT)"""
        k = min(int(k), 63)
        rate = max(1.0 / (self.jw_n[k] + 2.0), 1.0 - 0.5 ** (1.0 / JUMP_W_HALF))
        self.jw_s[k] += rate * (float(over) - self.jw_s[k])
        self.jw_n[k] += 1.0

    def _rj_step(self, rr, s, prev, reward, r_long):
        """(RJ_RUN_P) the players rr of rocket jump runs this frame: he arrives when he comes down within RJ_LAND of the
        landing from a flight of 8 frames or more that passed the take-off (RJ_EDGE about it: on the floor or in the air,
        as the pros come in from a jump); paid RJ_ARRIVE and the next try. A try ends without pay when he touches the floor
        elsewhere after having been at the take-off, or when its seconds are over."""
        self.stats["rj_frames"] += int(self._counted(rr).sum())
        self.rjrun_new[rr] = False
        self.rjrun_t[rr] -= DT
        rocket_jump = self.rjrun_k[rr]
        takeoff, landing, pos = self.rj_a[rocket_jump], self.rj_b[rocket_jump], s[rr, :3]
        at_takeoff = (np.hypot(pos[:, 0] - takeoff[:, 0], pos[:, 1] - takeoff[:, 1]) < RJ_EDGE) & (np.abs(pos[:, 2] - takeoff[:, 2]) < 64.0)
        near_landing = _norm(pos - landing, axis=1) < RJ_LAND
        landed = (s[rr, 6] > 0.5) | ((prev[rr, 5] < 0.0) & (s[rr, 5] > 0.0))   # on the floor, or touched it and jumped again inside the frame
        from_takeoff, air_frames = self.rjrun_from[rr] | at_takeoff, self.rjrun_air[rr]
        over = near_landing & landed & from_takeoff & (air_frames >= 8)
        failed = landed & from_takeoff & ~at_takeoff & ~near_landing
        self.rjrun_edge[rr] |= at_takeoff
        self.rjrun_air[rr] = np.where(landed, 0, air_frames + 1)
        self.rjrun_from[rr] = np.where(landed, at_takeoff, from_takeoff)
        np.add.at(self.stats["rj_over"], np.minimum(rocket_jump[over & self._counted(rr)], 63), 1)
        for row in np.nonzero(over | failed | (self.rjrun_t[rr] <= 0))[0]:
            seat = int(rr[row])
            if over[row]:
                reward[seat] += RJ_ARRIVE
                r_long[seat] += RJ_ARRIVE
            self._rj_place(seat)

    def rj_teach_label(self):
        """(RJ_TEACH) per player 1 where the label says "jump and fire now" for the next frame (see RJ_TEACH), from the
        state as the frame ends; sets rj_lab and counts stats["rj_near"], changes nothing else"""
        label = np.zeros(self.n, np.int8)
        if not (self.rj_live and self.rjrun.any()):
            self.rj_lab = label
            return label
        state = self.state
        rocket_jump = self.rjrun_k
        takeoff = self.rj_a[np.minimum(rocket_jump, len(self.rj_a) - 1)]
        dist_xy = np.hypot(state[:, 0] - takeoff[:, 0], state[:, 1] - takeoff[:, 1])
        level = np.abs(state[:, 2] - takeoff[:, 2]) < 30.0
        seats = np.arange(self.n)
        in_try = self.rjrun & (self.script == 0) & (self.hp > 0)
        on_floor = in_try & (state[:, 6] > 0.5) & level
        near = on_floor & (dist_xy < RJ_TEACH_R)
        ready = near & (self.weapon == RL) & (self.ammo[seats, RL] >= 1) & self.has[seats, RL] & (self.cool <= DT + 1e-4)
        labelled = ready & (self.pitch >= RJ_TEACH_PITCH)
        label[labelled] = 1
        self.rj_lab = label
        # (counted seats) his frames in the tries, on the floor within RJ_EDGE of the take-off, within RJ_TEACH_R, with the
        # launcher ready, labelled; the sums of his view's pitch on the floor within RJ_TEACH_R and within RJ_EDGE
        if "rj_near" not in self.stats:
            self.stats["rj_near"] = np.zeros(7)
        counted = self._counted(seats)
        at_edge = on_floor & (dist_xy < RJ_EDGE)
        self.stats["rj_near"] += np.array(
            [
                (in_try & counted).sum(),
                (at_edge & counted).sum(),
                (near & counted).sum(),
                (ready & counted).sum(),
                (labelled & counted).sum(),
                self.pitch[near & counted].sum(),
                self.pitch[at_edge & counted].sum(),
            ],
            np.float64,
        )
        return label

    def _rj_place(self, i):
        """a rocket jump run (RJ_RUN_P): player i begins a try 30 to 90 units of floor before the take-off of one of the pros'
        rocket jumps (every one as often as any other), facing its landing, the rocket launcher in his hand, the pros'
        health and armor at that take-off; his target is the landing (the item row of the try's ways that leads there)"""
        rocket_jump = int(self.rng.integers(len(self.rjs)))
        rj_def, ways, goal, starts = self.rjs[rocket_jump], self.rj_fields[rocket_jump], self.rj_g[rocket_jump], self.rj_start[rocket_jump]
        node = int(starts[int(self.rng.integers(len(starts)))])
        spot = ways.nodes[node]
        next_node = int(ways.next[goal, node])
        # he faces along his way; over a link, or within 120 u of the take-off: toward the landing
        toward = (
            ways.nodes[next_node]
            if (next_node >= 0 and ways.jlink[goal, node] < 0 and np.hypot(*(rj_def["a"][:2] - spot[:2])) > 120.0)
            else rj_def["b"]
        )
        face_deg = math.degrees(math.atan2(toward[1] - spot[1], toward[0] - spot[0])) + float(self.rng.uniform(-15, 15))
        self.w.reset(i, (spot[0], spot[1], spot[2] + 9.0), (0, 0, 0), face_deg)
        self._fresh(i, face_deg)
        self.ra[i] = False                                  # (his rockets of the last try are gone with it)
        if self.rng.random() < RJ_LOOK_P:                   # (RJ_LOOK_P) his view already down at the pros' look-down
            # (with RJ_LOOK_CLEAR: "look", the pitch of the execution that cleared it)
            self.pitch[i] = float(_clip(rj_def.get("look", rj_def["pitch"]) + self.rng.uniform(-5, 5), 0.0, 89.0))
        self.hp[i], self.armor[i] = RJM.stack(rj_def["stack"])
        self.has[i] = False
        self.ammo[i] = 0.0
        self.has[i, ALWAYS] = True
        self.has[i, MG], self.has[i, RL] = True, True
        self.ammo[i, MG], self.ammo[i, RL] = LOADOUTS["all"][1][MG], RJ_AMMO
        self.weapon[i] = RL
        match_idx = self._match_of(i)
        self.item_up[match_idx, self.route_item[goal]], self.item_t[match_idx, self.route_item[goal]] = True, 0.0
        self.run_k[i] = INTENTS.index(self.route_goal[goal])
        self.intent_new[i], self.intent_done[i] = True, True     # the target is read at once
        self.rjrun_k[i] = rocket_jump
        self.rjrun_t[i] = float(ways.T[goal, int(ways.locate(spot[None])[0])]) + RJ_TRY
        self.rjrun_edge[i], self.rjrun_new[i] = False, True
        self.rjrun_air[i], self.rjrun_from[i] = 0, False
        if goal < self.bel_t.shape[1]:
            self.bel_t[i, goal] = 99.0                         # ... and he knows the row's item is there (its inputs say "up")
        self.item_rows.told_up(i, self.route_item[goal])        # (3.1, W-102: the same, in the item rows' belief)
        self._replaced = True
        if self._counted(i):
            self.stats["rj_tries"][min(rocket_jump, 63)] += 1

    def _setup_rocket_jumps(self, su):
        """The rocket jump runs' state and the map's rocket jumps (a try's ways, its goal row and start spots); with RJ_OPEN, his
        ways in games with the open rocket jumps.
        Reads from the set-up's record: bsp
        Sets on the game: rj_a, rj_b, rj_fields, rj_g, rj_open_field, rj_run_p, rj_start, rjrun, rjrun_air, rjrun_edge, rjrun_from,
            rjrun_k, rjrun_new, rjrun_t, rjs"""
        self.rjs, self.rj_fields, self.rj_g, self.rj_start = [], [], [], []     # RJ_RUN_P: the map's rocket jumps, a try's ways,
        self.rj_open_field = None                           # ... the goal row that is the landing, the starting spots; RJ_OPEN
        self.rj_run_p = RJ_RUN_P
        self.rjrun = np.zeros(self.n, bool)                 # in a rocket jump run
        self.rjrun_k = np.zeros(self.n, np.int64)           # ... the rocket jump his try is for (into rjs)
        self.rjrun_t = np.zeros(self.n, np.float32)         # ... the seconds the try has left
        self.rjrun_edge = np.zeros(self.n, bool)            # ... he has been at its take-off
        self.rjrun_new = np.zeros(self.n, bool)             # ... the try began this frame
        self.rjrun_air = np.zeros(self.n, np.int64)         # ... frames in the air since he last touched the floor
        self.rjrun_from = np.zeros(self.n, bool)            # ... he has been at the take-off since he last touched the floor
        map_name = os.path.splitext(os.path.basename(su.bsp))[0]
        open_rocket_jumps = {}
        for part in RJ_OPEN.split(";"):
            if ":" in part:
                open_rocket_jumps[part.split(":")[0].strip()] = part.split(":")[1].strip()
        rocket_runs = (RJ_RUN_P > 0 or RJ_ONLY_MAP) and (not RJ_ONLY_MAP or map_name in RJ_ONLY_MAP)  # (RJ_ONLY: the runs on its maps only)
        if (rocket_runs or map_name in open_rocket_jumps) and self.route is not None:
            route = self.route
            map_rocket_jumps = RJM.load(map_name, only=RJM.cleared(map_name))
            links = RJM.links(map_rocket_jumps, route.nodes, route.locate, ok=~route.dead)
            # the rows of the items the map has once (its intention names it alone)
            single_items = [
                row
                for row, row_label in enumerate(self.route_goal)
                if INTENTS.index(row_label) not in self.intent_more and 0 < INTENTS.index(row_label) < HOLD_INTENT
            ]
            kept = sorted({link[3] for link in links})
            if RJ_ONLY_MAP:                                  # (RJ_ONLY) the runs' rocket jumps: its numbers only
                kept = [rj_index for rj_index in kept if map_rocket_jumps[rj_index]["id"] in RJ_ONLY_MAP.get(map_name, ())]
            if rocket_runs and single_items and kept:
                self.rjs = [map_rocket_jumps[rj_index] for rj_index in kept]
                if RJ_LOOK_CLEAR:                            # (RJ_LOOK_CLEAR) the look-down of the execution that cleared it
                    cleared_first = json.load(open(os.path.join(_paths.SIM, "rj_clear.json"))).get("first", {}).get(map_name, {})
                    for rj_def in self.rjs:
                        if str(rj_def["id"]) in cleared_first and cleared_first[str(rj_def["id"])].get("pitch") is not None:
                            rj_def["look"] = float(cleared_first[str(rj_def["id"])]["pitch"])
                new_index = {rj_index: kept_idx for kept_idx, rj_index in enumerate(kept)}
                kept_links = [(from_node, to_node, secs, new_index[rj_index])          # (RJ_ONLY: its links only)
                              for from_node, to_node, secs, rj_index in links if rj_index in new_index]
                for rj_idx, rj_def in enumerate(self.rjs):
                    # (the item nearest the landing: its row)
                    goal = min(single_items, key=lambda row_idx: float(_norm(np.asarray(route.goals[row_idx]) - rj_def["b"])))
                    ways = RJM.field(route, goal, [link for link in kept_links if link[3] == rj_idx], self.rjs, goal=rj_def["b"])
                    dist_to_takeoff = np.hypot(route.nodes[:, 0] - rj_def["a"][0], route.nodes[:, 1] - rj_def["a"][1])
                    # (RJ_BACK units of way before it)
                    starts = np.nonzero(
                        (ways.ji[goal] == rj_idx) & (ways.jd[goal] >= RJ_BACK[0]) & (ways.jd[goal] <= RJ_BACK[1]) & ~route.dead
                    )[0]
                    if not len(starts):
                        behind_takeoff = ((route.nodes[:, :2] - rj_def["a"][:2]) * (rj_def["b"][:2] - rj_def["a"][:2])).sum(1) <= 0.0
                        starts = (
                            (dist_to_takeoff > 30.0)
                            & (dist_to_takeoff < 90.0)
                            & (np.abs(route.nodes[:, 2] - rj_def["a"][2]) < 30.0)
                            & ~route.dead
                            & (ways.T[goal] < 1e8)
                        )
                        starts = np.nonzero(starts & behind_takeoff)[0] if (starts & behind_takeoff).any() else np.nonzero(starts)[0]
                    if not len(starts):
                        starts = np.nonzero((dist_to_takeoff < 44.0) & (np.abs(route.nodes[:, 2] - rj_def["a"][2]) < 30.0) & ~route.dead)[0]
                    self.rj_fields.append(ways)
                    self.rj_g.append(int(goal))
                    self.rj_start.append(starts)
                self.rj_a = np.array([rj["a"] for rj in self.rjs], np.float32).reshape(-1, 3)
                self.rj_b = np.array([rj["b"] for rj in self.rjs], np.float32).reshape(-1, 3)
            if map_name in open_rocket_jumps:                # (RJ_OPEN) his ways in games with the open rocket jumps
                open_ids = (
                    None
                    if open_rocket_jumps[map_name] == "all"
                    else {int(id_text) for id_text in open_rocket_jumps[map_name].split(",") if id_text.strip()}
                )
                open_links = [link for link in links if open_ids is None or map_rocket_jumps[link[3]]["id"] in open_ids]
                if open_links:
                    plain_jumps, plain_links = [], []
                    if self.route_o is not None:             # (JUMP_OPEN too: its open jumps first, then the rocket jumps)
                        plain_jumps = list(self.jumps)
                        plain_links = [
                            link
                            for link in JL.links(self.jumps, route.nodes, route.locate, ok=~route.dead)
                            if self.jumps[link[3]]["id"] in self.jump_open
                        ]
                    self.rj_open_field = RJM.linked_all(
                        route,
                        plain_links
                        + [(from_node, to_node, secs, rj_index + len(plain_jumps)) for from_node, to_node, secs, rj_index in open_links],
                        plain_jumps + map_rocket_jumps,
                        RJ_OPEN_COST,
                        n_plain=len(plain_jumps),
                    )

    def _step_run_pay(self, rec):
        """Item runs and jump runs: the way gained against the clock, a bonus on taking the item, a jump's try counted; the
        way's seconds kept for the next frame. (Its condition repeats _step_way_pay's: the two were one block, split here.)
        Reads from the step's record: has_target, in_run, item_soon, n_seats, pay_game, reward, state, state_before, way_gained,
            way_left, way_pay_now, way_pays
        Hands on: pay_game, reward
        Changes on the game: intent_phi, jrun_edge, jrun_f, jrun_lift, jrun_new, jrun_open, jrun_over, jrun_paid, jrun_past, jrun_spd,
            jrun_t, stats"""
        if self.route is not None:
            network_in_run = rec.in_run & (self.script == 0)
            if network_in_run.any():                         # item runs: the way gained against the clock, a bonus on taking it
                alive_in_run = network_in_run & (self.hp > 0)
                paid_by_way = alive_in_run & ~self.rjrun     # (RJ_RUN_P: a rocket jump run pays its arrival only, below)
                rec.reward += RUN_SCALE * (np.where(rec.way_pays, rec.way_gained, 0.0) - DT) * paid_by_way
                rec.pay_game += RUN_SCALE * (np.where(rec.way_pays, rec.way_gained, 0.0) - DT) * paid_by_way
                speed_ups = np.hypot(rec.state[:, 3], rec.state[:, 4])
                self.stats["move_frames"] += int(paid_by_way.sum())
                self.stats["move_speed"] += float(speed_ups[paid_by_way].sum())
                self.stats["move_fast"] += int(((speed_ups > 330) & (rec.state[:, 6] < 0.5) & paid_by_way).sum())
                # (the pickup may be booked after this block: no "since last frame" test)
                arrived = network_in_run & self.intent_done & (self.run_k > 0) & (self.intent == self.run_k) & ~self.rjrun
                gave_up = (
                    network_in_run
                    & ~arrived
                    & (self.run_k > 0)
                    & (self.intent == self.run_k)
                    & rec.has_target
                    & ~rec.item_soon
                    & ~self.intent_done
                    & ~self.rjrun
                )
                rocket_seats = np.nonzero(alive_in_run & self.rjrun)[0] if self.rj_live else ()   # (RJ_RUN_P) rocket jump runs
                if len(rocket_seats):
                    self._rj_step(rocket_seats, rec.state, rec.state_before, rec.reward, rec.pay_game)
                self.jrun_new[:] = False
                jump_seats = np.nonzero(alive_in_run & self.jrun)[0]   # jump runs: over the gap, fallen short of it, or out of time
                if len(jump_seats):
                    self._jump_run_step(rec, jump_seats, arrived)
                for seat in np.nonzero(arrived | gave_up | (network_in_run & (self.run_k == 0)))[0]:
                    if self.jrun_new[seat]:
                        continue
                    if arrived[seat]:
                        rec.reward[seat] += RUN_ARRIVE
                        rec.pay_game[seat] += RUN_ARRIVE
                        self.stats["move_arrive"] += 1
                    if self.jrun[seat]:
                        self._jump_place(int(seat))            # the next try
                    else:
                        self._run_pick(int(seat))
            self.intent_phi = rec.way_left.astype(np.float32)

        self._ps("runs", rec.reward)

    def _jump_run_step(self, rec, jump_seats, arrived):
        """The jump runs of this frame, for the seats jump_seats (alive, in a jump run): the clock, the way's pay kept for giving
        back, at the take-off, over the gap (JUMP_OVER_ANY), its pay and his success at the jump (JUMP_WEIGHT), past the landing,
        fallen short; a try that ends without the item (fallen short, or out of time, and not arrived) gives back what it paid
        and the next try begins. Called by _step_run_pay where its lines stood.
        Reads from the step's record: n_seats, state, state_before, way_gained, way_pay_now, way_pays
        Changes in the step's record (in place): pay_game, reward
        Changes on the game: jrun_edge, jrun_f, jrun_lift, jrun_open, jrun_over, jrun_paid, jrun_past, jrun_spd, jrun_t, stats
            (and, through _jump_place, a new try's state)"""
        self.stats["jump_frames"] += len(jump_seats)
        self.jrun_t[jump_seats] -= DT
        seat_jump = self.jrun_k[jump_seats]
        takeoff, landing, pos = self.jump_a[seat_jump], self.jump_b[seat_jump], rec.state[jump_seats, :3]
        self.jrun_paid[jump_seats] += (
            rec.way_pay_now[jump_seats] + RUN_SCALE * np.where(rec.way_pays[jump_seats], rec.way_gained[jump_seats], 0.0)
        ).astype(np.float32)
        if JRUN_SPEED_BACK and getattr(self, "_speed_run_pay_now", None) is not None and len(self._speed_run_pay_now) == rec.n_seats:
            if getattr(self, "jrun_spd", None) is None or len(self.jrun_spd) != rec.n_seats:
                self.jrun_spd = np.zeros(rec.n_seats, np.float32)
            self.jrun_spd[jump_seats] += self._speed_run_pay_now[jump_seats]   # (its own counter: the speed pay is in reward only, not pay_game)
        self.jrun_edge[jump_seats] |= (np.hypot(pos[:, 0] - takeoff[:, 0], pos[:, 1] - takeoff[:, 1]) < 120.0) & (
            np.abs(pos[:, 2] - takeoff[:, 2]) < 64.0
        )
        # on the floor, or touched it and jumped again inside the frame
        landed = (rec.state[jump_seats, 6] > 0.5) | ((rec.state_before[jump_seats, 5] < 0.0) & (rec.state[jump_seats, 5] > 0.0))
        over = (
            ~self.jrun_over[jump_seats]
            & self.jrun_edge[jump_seats]
            & (_norm(pos - landing, axis=1) < 110.0)
            & (landed | arrived[jump_seats])
        )
        if JUMP_OVER_ANY:                                    # (JUMP_OVER_ANY) over it from his own take-off
            lift_spot = self.jrun_lift[jump_seats]
            gap_units = np.hypot(takeoff[:, 0] - landing[:, 0], takeoff[:, 1] - landing[:, 1])
            if JUMP_OVER_ANY >= 2:                           # (=2) from the take-off's side, at its height
                back_dir = (takeoff[:, :2] - landing[:, :2]) / np.maximum(gap_units, 1e-6)[:, None]
                from_far_side = ((lift_spot[:, :2] - landing[:, :2]) * back_dir).sum(1) >= 0.5 * gap_units
                at_takeoff_height = np.abs(lift_spot[:, 2] - takeoff[:, 2]) <= 48.0
                ring_units = 128.0
            else:
                from_far_side = np.hypot(lift_spot[:, 0] - landing[:, 0], lift_spot[:, 1] - landing[:, 1]) >= 0.6 * gap_units
                at_takeoff_height = lift_spot[:, 2] >= np.minimum(takeoff[:, 2], landing[:, 2]) - 48.0
                ring_units = 110.0
            at_landing = (_norm(pos - landing, axis=1) < ring_units) & (pos[:, 2] >= landing[:, 2] - 40.0)
            if JUMP_OVER_ANY >= 2:                           # (=2) this rule alone: "been at the take-off, then at the landing
                over = ~self.jrun_over[jump_seats] & at_landing & from_far_side & at_takeoff_height & landed   # some way" counted
                if JUMP_OVER_ANY >= 3:                       # (=3) ... and down no shorter than the gap less 64 u from the take-off
                    over &= ((pos[:, :2] - takeoff[:, :2]) * -back_dir).sum(1) >= gap_units - 64.0
            else:
                over |= ~self.jrun_over[jump_seats] & at_landing & from_far_side & at_takeoff_height & landed
            self.jrun_lift[jump_seats[landed]] = pos[landed]
        self.jrun_over[jump_seats[over]] = True
        over_pay = JUMP_OVER_PAY
        if over_pay > 0:                                     # (JUMP_OVER_PAY) over the gap: paid once a try, kept
            rec.reward[jump_seats[over]] += over_pay
            rec.pay_game[jump_seats[over]] += over_pay
        for over_seat in (jump_seats[over & self.jrun_open[jump_seats]] if JUMP_WEIGHT else ()):   # (JUMP_WEIGHT) over: into his success
            self._jump_learn(int(self.jrun_k[over_seat]), True)
            self.jrun_open[over_seat] = False
        over_counted = over & self._counted(jump_seats)
        self.stats["jump_far"][1] += int((over_counted & ~self.jrun_far[jump_seats]).sum())
        self.stats["jump_far"][3] += int((over_counted & self.jrun_far[jump_seats]).sum())
        # landed at the jump's landing, over it or round it: from here the plain ways with the pros' jumps, to the item
        past_landing = over | ((_norm(pos - landing, axis=1) < 110.0) & landed)
        self.jrun_past[jump_seats[past_landing]] = True
        self.jrun_f[jump_seats[past_landing]] = 0
        last_jump_idx = 63
        np.add.at(self.stats["jump_over"], np.minimum(seat_jump[over & self._counted(jump_seats)], last_jump_idx), 1)
        near_gap = (
            np.hypot(pos[:, 0] - landing[:, 0], pos[:, 1] - landing[:, 1])
            < np.hypot(takeoff[:, 0] - landing[:, 0], takeoff[:, 1] - landing[:, 1]) + 150.0
        )
        fell_short = (
            self.jrun_edge[jump_seats]
            & ~self.jrun_over[jump_seats]
            & near_gap
            & (pos[:, 2] < np.minimum(takeoff[:, 2], landing[:, 2]) - 90.0)
        )
        np.add.at(self.stats["jump_short"], np.minimum(seat_jump[fell_short & self._counted(jump_seats)], last_jump_idx), 1)
        for seat in jump_seats[(fell_short | (self.jrun_t[jump_seats] <= 0)) & ~arrived[jump_seats]]:
            rec.reward[seat] -= float(self.jrun_paid[seat])    # a try that ends without the item gives back what its way paid
            rec.pay_game[seat] -= float(self.jrun_paid[seat])
            if JRUN_SPEED_BACK and getattr(self, "jrun_spd", None) is not None:
                rec.reward[seat] -= float(self.jrun_spd[seat])  # ... and its speed pay (JRUN_SPEED_BACK; reward only)
            self._jump_place(int(seat))
