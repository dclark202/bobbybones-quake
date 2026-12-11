"""(carry stage 4) the other rounds: rail drills, races, item runs, contests, courses: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameDrillsPart:
    """the other rounds: rail drills, races, item runs, contests, courses"""

    def _run_teach(self):
        """item runs: the keys the scripted runner would press from where he stands, toward the target he was given
        (forward, strafe, jump, turn), as labels for the trainer's teacher loss (--teach, fading): he is shown the walk to
        the items and the help is then taken away. With STACK_TEACH also in normal games while he is bare or low and nobody
        is in view: the keys toward his intention's item. Writes teach's columns 0 to 3; the view's (3) is cleared in games, and
        in item runs too with TEACH_KEYS_ONLY."""
        route = self.route
        if route is None:
            return
        # the seats in item runs (a jump is not a walker's: no keys in a jump run, nor in a rocket jump run)
        taught = np.nonzero((self.run_k > 0) & (self.script == 0) & (self.hp > 0) & ~self.jrun & ~self.rjrun)[0]
        target_intent = self.run_k[taught]
        if STACK_TEACH:                                     # ... and in normal games, bare or low, with nobody in view
            seat_kind = np.repeat(self.kind, len(self.hp) // len(self.kind))
            needs_stack = (self.has[:, [RL, LG, RG]].sum(1) == 0) | ((self.hp + self.armor) < STACK_LOW_AT)
            # Keys only, no label for the view, and only when no enemy was seen or heard for STACK_TEACH_QUIET seconds:
            # taught where to look whenever nobody was in view, he all but stopped shooting.
            quiet = ~self.visible & (self.seen_t > STACK_TEACH_QUIET)
            if SPAWN_TEACH:                                  # the spawn routine: to the first weapon whoever is in view
                quiet = quiet | (self.has[:, [RL, LG, RG]].sum(1) == 0)
            stack_seats = np.nonzero(
                (seat_kind == NORMAL)
                & (self.run_k < 0)
                & (self.script == 0)
                & (self.hp > 0)
                & needs_stack
                & quiet
                & (self.intent_teach > 0)
            )[0]
            if not STACK_KEYS:
                stack_seats = stack_seats[:0]
            self.stats["stack_teach_frames"] += len(stack_seats)
            n_run_seats = len(taught)
            taught, target_intent = np.concatenate([taught, stack_seats]), np.concatenate([target_intent, self.intent_teach[stack_seats]])
        if not len(taught):
            return
        state = self.state
        pos = state[taught, :3]
        node = route.locate(pos)
        goal = self._trip_goal(target_intent, node)
        keyed = (goal >= 0) & ~route.pro_step[np.maximum(goal, 0), node]   # (no keys for a step that is the pros': not a walk)
        if self.route_o is not None:                         # (JUMP_OPEN: nor where his own way takes a jump within 400 units)
            open_route = self.route_o
            open_goal = self._trip_goal(target_intent, node, open_route)
            keyed &= ~(
                (open_goal >= 0)
                & (open_route.ji[np.maximum(open_goal, 0), node] >= 0)
                & (open_route.jd[np.maximum(open_goal, 0), node] < 400.0)
            )
        goal_row = np.maximum(goal, 0)
        next_node = route.walk[goal_row, node]
        target_pos = np.where((next_node >= 0)[:, None], route.nodes[np.maximum(next_node, 0)], route.goals[goal_row])
        near_next = np.hypot(target_pos[:, 0] - pos[:, 0], target_pos[:, 1] - pos[:, 1]) < 48.0
        # ... and at its height (a landing under the edge is not reached)
        near_next = near_next & (np.abs(target_pos[:, 2] - pos[:, 2]) < 56.0)
        after_next = np.where(next_node >= 0, route.walk[goal_row, np.maximum(next_node, 0)], -1)
        target_pos = np.where((near_next & (after_next >= 0))[:, None], route.nodes[np.maximum(after_next, 0)], target_pos)
        target_pos = np.where((near_next & (next_node >= 0) & (after_next < 0))[:, None], route.goals[goal_row], target_pos)
        target_pos = self._enter(
            route, goal_row, node, next_node, near_next, target_pos, state[taught, 6] > 0.5, pos, state[taught, 5], (self.wet[taught] >= 2)
        )
        via_link = ~np.isnan(route.via[goal_row, node][:, 0])      # the link from his point goes through a pad or a teleporter
        to_drop = np.zeros(len(taught), bool)
        if STACK_TEACH:
            target_pos, to_drop = self._teach_drop(taught, pos, target_pos.copy())
            to_drop[:n_run_seats] = False                          # (in an item run he is alone: nothing is dropped)
            self.stats["drop_teach_frames"] += int(to_drop.sum())
        to_target = target_pos - pos
        flat_dist = np.hypot(to_target[:, 0], to_target[:, 1])
        rel_deg = (np.degrees(np.arctan2(to_target[:, 1], to_target[:, 0])) - self.yaw[taught] + 180.0) % 360.0 - 180.0
        rel_rad = np.radians(rel_deg)
        fwd = np.where(np.cos(rel_rad) > 0.38, 1, np.where(np.cos(rel_rad) < -0.38, -1, 0))
        side = np.where(np.sin(rel_rad) > 0.38, -1, np.where(np.sin(rel_rad) < -0.38, 1, 0))
        slow = np.hypot(state[taught, 3], state[taught, 4]) < 80.0
        self.run_stuck[taught] = np.where(slow, self.run_stuck[taught] + 1, 0)
        step_up = (to_target[:, 2] > 18.0) & (flat_dist < 260.0) & ~to_drop & ~via_link
        gap = (flat_dist > 150.0) & (to_target[:, 2] > -40.0) & (next_node >= 0) & ~near_next & ~to_drop
        jump = (state[taught, 6] > 0.5) & (step_up | gap | (self.run_stuck[taught] > 10))
        jump = jump | ((self.wet[taught] >= 2) & (to_target[:, 2] > -24.0))    # (in water he swims up, as the scripted walker)
        vertical_key = jump.astype(np.int64)
        vertical_key = np.where((self.wet[taught] >= 2) & (to_target[:, 2] < -24.0), 2, vertical_key)
        if self.pro_air is not None:                         # the jump key as the pros use it there (see PRO_JUMP)
            feet_down = (
                route.move[goal_row, node]
                | ((next_node >= 0) & route.move[goal_row, np.maximum(next_node, 0)])
                | ((after_next >= 0) & route.move[goal_row, np.maximum(after_next, 0)])
            )
            hop = (
                self._pro_hop(pos)
                & (np.hypot(state[taught, 3], state[taught, 4]) > 200.0)
                & (np.abs(to_target[:, 2]) < 40.0)
                & ~feet_down
                & (route.T[goal_row, node] > 1.0)
            )
            # before a jump, a drop, a pad or a teleporter: feet down; else his own (-1: no label)
            vertical_key = np.where(jump | hop, 1, np.where(feet_down, 0, -1))
        turn_deg = _clip(rel_deg * 0.5, -20.0, 20.0)
        labels = _stack([fwd + 1, side + 1, vertical_key, np.abs(TURN[None, :] - turn_deg[:, None]).argmin(1)], 1)
        self.teach[taught[keyed | to_drop], :4] = labels[keyed | to_drop]
        if STACK_TEACH:
            self.teach[taught[n_run_seats:], 3] = -1                   # (in a game the view is his own)
        if TEACH_KEYS_ONLY:
            self.teach[taught, 3] = -1                           # ... and in an item run too: the keys for the view he has

    def _contest_start(self, m):
        """a normal round of match m starts as a race for a big item (see CONTEST_P)"""
        R = self.route
        gis = [g_ for g_, lab_ in enumerate(self.route_goal) if lab_ in ("MH", "RA", "YA", "YA2")]
        if R is None or not gis:
            return
        g_ = int(self.rng.choice(gis))
        it = self.route_item[g_]
        t0 = float(self.rng.uniform(*CONTEST_T))
        t_sp = R.T[g_, R.locate(self.spawns)]                # the way from every spawn point, in seconds
        q = self._seats(m)
        near = np.argsort(np.abs(t_sp - (t0 + 0.5)) + self.rng.uniform(0.0, 0.75, len(t_sp)))    # about as far as it is away in time
        near = [int(k) for k in near if t_sp[k] < 1e8][:max(len(q), 3)]
        if len(near) < len(q):
            return
        for i, k in zip(q, self.rng.permutation(near)[:len(q)]):
            self.state = self.w.state()
            self._spawn_at(int(i), int(k))
        resp = float(self.item_def[it][2])
        self.item_up[m, it], self.item_t[m, it] = False, t0
        self.bel_t[q, g_] = resp - t0                        # everybody knows when it is back, as if he had heard it taken
        self.item_rows.told_taken(q, it, resp - t0)          # (3.1, W-102: the same, in the item rows' belief)
        if self.route_goal[g_] in ("MH", "RA"):
            self.it_t[q, 0 if self.route_goal[g_] == "MH" else 1] = resp - t0
        self.contest_it[m], self.contest_t[m] = it, t0 + 10.0
        self.stats["contest_rounds"] += 1

    def _item_run_start(self, m):
        """start an item run for match m in a share of the rounds (see RUN_LEN); returns its seats, or None"""
        jump_share = self.jump_run_p if self.jump_tries else 0.0     # (jump runs: a share of the playing time beside the item runs')
        rj_share = self.rj_run_p if self.rj_live else 0.0            # (RJ_RUN_P: rocket jump runs, the same)
        if RJ_FROM_JUMP and rj_share > 0:                            # (RJ_FROM_JUMP) out of the jump runs' share, not on top of it
            jump_share = max(0.0, jump_share - rj_share) if self.jump_tries else 0.0
        if self.item_run_p + jump_share + rj_share <= 0 or self.route is None:
            return None
        # the seconds of playing time per round start of the other kinds (one over their starts a second)
        other_len_s = 1.0 / max(1e-9, float((np.asarray(self.kind_p[:3], np.float64) / np.array([self.round_len, 15.0, 15.0])).sum()))
        if GAME_ON and self._game_ok():                  # (whole games are longer than a round)
            round_rate, game_rate, _ = self._game_rates()
            other_rate = round_rate + game_rate
            if PRO_START_P > 0 and self._pro_ok():       # (PRO_START_P: pro starts)
                other_rate += float(self.kind_p[0]) * PRO_START_P / self._pro_mean_now()
            other_len_s = 1.0 / max(1e-9, other_rate + float(self.kind_p[1]) / 15.0 + float(self.kind_p[2]) / 15.0)
        run_share = self.item_run_p + jump_share + rj_share
        if self.rng.random() >= (run_share / RUN_LEN) / (run_share / RUN_LEN + (1.0 - run_share) / other_len_s):
            return None
        jump_run = jump_share > 0 and self.rng.random() < jump_share / run_share
        rj_run = (not jump_run) and rj_share > 0 and self.rng.random() < rj_share / (run_share - jump_share)
        seats = self._seats(m)
        self.kind[m], self.mode[m] = MOVE, -1
        self.move_len = RUN_LEN
        self.script[seats], self.goal[seats], self.frags_r[seats], self.snd_t[seats] = 0, -1, 0, 99.0
        self.item_up[m], self.item_t[m] = True, 0.0
        self.run_k[seats] = 0
        if not jump_run and not rj_run:
            self.rng.random()               # the draw stays: the random stream must stay as 3.0c's (it once made some runs a fight)
        self.jrun[seats] = jump_run
        self.rjrun[seats] = rj_run
        for seat in seats:
            self.load_sets[int(seat)] = ()                     # the game's spawn: machine gun and gauntlet
            self.state = self.w.state()
            if jump_run:
                self._jump_place(int(seat))
            elif rj_run:
                self._rj_place(int(seat))
            else:
                self._spawn(int(seat), avoid=None)
        self.state = self.w.state()
        for seat in (() if (jump_run or rj_run) else seats):
            self._run_pick(int(seat))
        return seats

    def _run_pick(self, i):
        """item run: the next target of player i, one of the big items lying there that he can walk to"""
        R = self.route
        node = int(R.locate(self.w.state()[i:i + 1, :3])[0])
        m = i // (self._others_arr().shape[1] + 1)
        gk = {k: int(self._trip_goal(np.array([k]), np.array([node]))[0]) for k in range(1, HOLD_INTENT)}     # (an item: not a holding place)
        Tr = R.T    # (RULE_WALK: a target he can walk to, not one behind a pros' step)
        if self.route_o is not None:
            Tr = self.route_o.T                              # (JUMP_OPEN: ... or reach by a jump that is open)
        ks = [k for k, gi in gk.items() if gi >= 0 and k != self.run_k[i] and Tr[gi, node] < 1e8]
        ok = [k for k in ks if self.item_up[m, self.route_item[gk[k]]] and Tr[gk[k], node] > 1.0]
        ok = ok or ks
        self.run_k[i] = int(self.rng.choice(ok)) if ok else 0
        self.intent_new[i], self.intent_done[i] = True, True     # the new target is read at once
