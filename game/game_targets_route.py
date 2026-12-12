"""Movement/route teachers, trip goals, route inputs, and intent rules."""
from game_base3 import *  # noqa: F401,F403
from lgpg import LG_INTENT  # noqa: E402  (3.0e: "the lightning gun" leads nowhere where it does not exist for him)


class GameTargetsRoutePart:
    """Route selection, movement teaching, and rule-based intent labeling."""

    def _teach_update(self):
        """labels from the movement teacher for players on a movement goal (sampled from its policy)"""
        self.teach[:] = -1
        self._run_teach()
        if self.teach_runs != "all":                         # (no walking keys either where the movement teacher is kept out)
            self.teach[(self.run_k > 0) & (self.script == 0), :4] = -1
        self._weapon_teach()
        if self.teacher is None:
            return
        mi = np.nonzero((self.goal >= 0) & (self.script == 0))[0]
        if not len(mi):
            return
        T, s = self.teacher, self.state
        T.n, T.state, T.yaw = len(mi), s[mi], self.yaw[mi]
        self._teacher_hand(T, mi)
        T.goal = self.t_goal[self.goal[mi]]
        T.phi = T.field.potential(T.goal, s[mi, :3])[0]
        w0, b0, w1, b1, wp, bp, mean, var = self.teacher_w
        x = _clip((T.observe() - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
        h = np.tanh(np.tanh(x @ w0.T + b0) @ w1.T + b1)
        lg = h @ wp.T + bp
        out, j = [], 0
        for d in (3, 3, 2, 9):
            l = lg[:, j:j + d]
            pr = np.exp(l - l.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            out.append((pr.cumsum(1) > self.rng.random((len(mi), 1))).argmax(1))
            j += d
        if getattr(T, "mouse", False):                       # (a change of direction his hand cannot make yet: the view rests)
            sg_ = np.sign(self.t_bins[out[3]])
            w_ = mi
            out[3] = np.where((sg_ != 0) & (self.turn_dir[w_] != 0) & (sg_ != self.turn_dir[w_]) & (self.rev_wait[w_] > 0), self.t_mid, out[3])
        out[3] = self.t_turn[out[3]]
        self.teach[mi, :4] = _stack(out, 1)

    def _teacher_hand(self, T, ii):
        """a movement network trained under the finger limits (train_move.py --hand) is shown the hand of the players
        it labels: the keys they hold, their budget of key actions, the frames until their keys are read next"""
        if getattr(T, "mouse", False):                       # ... and one trained with his mouse (--mouse) his view's turning speed,
            T.mv, T.turn_dir, T.rev_wait = (self.mv[ii, 0]).copy(), self.turn_dir[ii], self.rev_wait[ii]    # its direction, the frames to a change
        if not getattr(T, "hand", False):
            return
        kl = self.key_last[ii]
        T.key_last = _stack([kl[:, 0], kl[:, 1], (kl[:, 2] == 1).astype(np.int64)], 1)
        T.key_tok = self.key_tok[ii]
        import movement_env as M_
        T.key_tok = (self.key_tok[ii] / self.seat("KEY_BURST").astype(np.float32)[ii] * M_.KEY_BURST).astype(np.float32)   # (each seat's)
        T.key_wait = ((-(self.key_tick + 1 + np.asarray(ii))) % self.seat("KEY_EVERY")[ii]).astype(np.float32)

    def _move_teach(self, ri=None, k=None, into=None):
        """item runs: what the strafe-jumping movement network would do toward his target (keys, jump and view), sampled
        from its policy, in place of the walking teacher's keys.
        For his legs: the same for the players ri it moves, toward the targets k (per player), written into the array given"""
        if ri is None:
            ri = np.nonzero((self.run_k > 0) & (self.script == 0) & (self.hp > 0) & ~self.rjrun)[0]   # (RJ_RUN_P: silent in a rocket jump run)
            if self.teach_runs == "jump":
                ri = ri[self.jrun[ri]]
        if not len(ri):
            return
        teacher = self.teacher
        if getattr(self, "t_route", None) is None:           # our route goal -> the network's goal (the same item)
            item_pos = self.item_pos[np.array(self.route_item)]
            to_goals = teacher.goal_pos[None, :len(self.t_nav[1]), :] - item_pos[:, None, :]
            dist_xy = np.hypot(to_goals[:, :, 0], to_goals[:, :, 1]) + 1e6 * (np.abs(to_goals[:, :, 2]) > 128.0)
            self.t_route = np.where(dist_xy.min(1) < 48.0, dist_xy.argmin(1), -1).astype(np.int32)
            if self.hold_tg:                                 # (a holding place's row -> its goal, after the network's own)
                self.t_route = np.concatenate([self.t_route, len(self.t_nav[1]) + np.arange(len(self.hold_tg), dtype=np.int32)])
        if self.jrun[ri].any():                              # the players of a jump run: the network's ways with the pros' jumps
            if not getattr(teacher, "jump_obs", False):
                ri = ri[~self.jrun[ri]]                      # (a network that was not trained on them has nothing to say there)
            else:
                import movement_env as M
                if self.t_field_j is None:
                    self.t_field_j = M.NavField(self.t_nav[0], list(self.t_nav[1]) + [j_["b"] for j_ in self.jumps],
                                                world=self.w, hazard=True, starts=self.spawns,       # (the landings are goals too, as in its task)
                                                drop=M.shut_teleports(self.w, self.t_nav[0]), tele=M.teleports(self.w), jumps=self.jumps)
                jump_seats = ri[self.jrun[ri]]
                # (not before the landing of a jump its pupil fails at)
                jump_seats = jump_seats[self.jrun_past[jump_seats] | ~self.jump_lab_off[self.jrun_k[jump_seats]]]
                ri = ri[~self.jrun[ri]]
                goal_pos_before = teacher.goal_pos
                teacher.field, teacher.goal_pos = self.t_field_j, self.t_field_j.goals
                try:
                    for field in (np.unique(self.jrun_f[jump_seats]) if len(self.jfields) > 1 else (0,)):
                        self._move_labels(
                            jump_seats[self.jrun_f[jump_seats] == field] if len(self.jfields) > 1 else jump_seats,
                            self.jfields[int(field)],
                            land=True,
                            k=k,
                            into=into,
                        )
                finally:
                    teacher.field, teacher.goal_pos = self.t_field, goal_pos_before
        if len(ri) and self.route_o is not None and getattr(teacher, "jump_obs", False):   # (JUMP_OPEN: its ways with the open jumps)
            teacher.field = self._legs_field_o()
            try:
                self._move_ways(ri, self.route_o, k, into)
            finally:
                teacher.field = self.t_field
        elif len(ri):
            self._move_ways(ri, self.route, k, into)

    def _legs_field_o(self):
        """(JUMP_OPEN) the movement network's own field with the map's open jumps: its ways outside jump runs where the map opens
        jumps (made once a game: here at its first use in a frame, or by ways_ready at a server's load)"""
        if getattr(self, "t_field_o", None) is None:
            import movement_env as M
            self.t_field_o = M.NavField(self.t_nav[0], list(self.t_nav[1]) + self.hold_tg + self.nr_tg, world=self.w, hazard=True, starts=self.spawns,
                                        drop=M.shut_teleports(self.w, self.t_nav[0]), tele=M.teleports(self.w),
                                        jumps=[j_ for j_ in self.jumps if j_["id"] in self.jump_open])
        return self.t_field_o

    def _move_ways(self, ri, R, k, into):
        """_move_labels() for players ri whose ways are R's, every one on the shortest way (the second and third ways' fields
        were never built in a run: their branch, after an early return and importing a module the game does not have, was cut
        2026-12-08)"""
        self._move_labels(ri, R, k=k, into=into)

    def _teach_drop(self, ri, pos, tp):
        """the walking teacher: a big weapon he lacks that a dead player left in plain sight within DROP_TEACH units is
        gone for first (straight at it); returns the target points and who is on such a way"""
        on = np.zeros(len(ri), bool)
        if not len(ri) or not (self.drop_w >= 0).any():
            return tp, on
        grp = ri // (self._others_arr().shape[1] + 1)
        up = np.array([0, 0, 8.0], np.float32)
        for a_ in np.nonzero((self.drop_w[grp] >= 0).any(1))[0]:
            i = int(ri[a_])
            best, bd = -1, DROP_TEACH
            for j in np.nonzero(self.drop_w[grp[a_]] >= 0)[0]:
                w = int(self.drop_w[grp[a_], j])
                d = self.drop_pos[grp[a_], j] - pos[a_]
                hd = float(np.hypot(d[0], d[1]))
                if w in (RL, LG, RG) and not self.has[i, w] and hd < bd and abs(float(d[2])) < 64.0 \
                        and self.w.trace(pos[a_] + up, self.drop_pos[grp[a_], j] + up, mask=self.sight)["fraction"] >= 0.999:
                    best, bd = int(j), hd
            if best >= 0:
                tp[a_] = self.drop_pos[grp[a_], best]
                on[a_] = True
        return tp, on

    def _trip_goal(self, intent, node, R=None, who=None):
        """the route goal each player's intention means from the point he stands at: where a kind has several items
        (NEAREST) the one the shortest way leads to; -1 for no intention or a thing the map has not. R: the ways that
        count (a jump run's; the walking map's if not given).
        "The enemy" (EN, HUNT or FIGHT_TARGET), for a seat whose ENEMY_WAY is off (3.0c's game): the way does NOT lead to where he
        believes the enemy is. It leads to the route goal nearest in seconds to that believed place: an item's place or (HUNT with
        TARGETS) a holding place: the rows of the route field. The hunt is marked arrived when the enemy is in view (note_hunt), not
        when that goal is reached. (Stated 2026-12-05.)
        For a seat whose ENEMY_WAY is on (3.0d): the way leads to the standing point nearest the place he believes the enemy at (his
        seen place while seen), a row added to the field for this frame (game/enemy_way.py: read it through _ways_rows(R)); no fight
        option may be his (asserted: its points would stand in for the believed place)."""
        gi = np.array(self.intent_gi)[intent]
        T_ = (self.route if R is None else R).T
        if self.hold_n:                                      # (ways without the holding places' rows: no target there)
            gi = np.where(gi >= len(T_), -1, gi)
        for k_, gs_ in self.intent_more.items():
            w_ = np.nonzero(np.asarray(intent) == k_)[0]
            if len(w_):
                gi[w_] = gs_[T_[gs_][:, np.asarray(node)[w_]].argmin(0)]
        w_ = np.nonzero(np.asarray(intent) == EN_INTENT)[0]
        if len(w_) and who is None and len(gi) == self.n:
            who = np.arange(self.n)
        bel_, bok_ = (self._bel_src("hunt", np.asarray(who)[w_]) if (len(w_) and who is not None)    # (kept by _v02 at the last
                      else (getattr(self, "v02_bel", None), getattr(self, "v02_bel_ok", None)))     # observe(): what his inputs show; BRAIN_READ)
        if len(w_) and who is not None and bel_ is None:
            gi[w_] = -1
        elif len(w_) and who is not None:
            p_ = np.asarray(who)[w_]
            way_ = np.asarray(self.seat("ENEMY_WAY"))[p_]           # (3.0d, ENEMY_WAY: the way leads to the believed place itself)
            old_, new_ = w_[~way_], w_[way_]
            if len(old_):
                q_ = np.asarray(who)[old_]
                nr_ = len(self.route_goal) + (self.hold_n if len(T_) >= len(self.route_goal) + self.hold_n else 0)    # (items' rows and, with TARGETS, the places')
                t_ = T_[:nr_, (self.route if R is None else R).locate(bel_[q_])]
                gi[old_] = np.where(np.asarray(bok_, bool)[q_] & (t_.min(0) < 1e8), t_.argmin(0), -1)
            if len(new_):
                q_ = np.asarray(who)[new_]
                assert not (np.asarray(self.cmb_k)[q_] > 0).any(), \
                    "a fight option chosen by a seat whose 'enemy' leads to the believed place (ENEMY_WAY): its points would replace it"
                ok_ = np.asarray(bok_, bool)[q_]
                gi[new_] = -1
                if ok_.any():
                    gi[new_[ok_]] = self._en_goal(self.route if R is None else R, q_[ok_], np.asarray(bel_)[q_[ok_]],
                                                  np.asarray(node)[new_[ok_]])
        if who is not None or len(gi) == self.n:             # (3.0e) "the lightning gun" leads nowhere for a seat for whom it does not
            seats_ = np.arange(self.n) if who is None else np.asarray(who)   # exist, as on a map without it (game/lgpg.py): the targets
            it_ = np.clip(np.asarray(intent, np.int64), 0, len(INTENTS) - 1)  # that lead nowhere for the whole round (target_absent, the
            gi = np.where(self.target_absent()[seats_, it_], -1, gi)         # one answer the network's mask reads)
        return gi

    def target_absent(self):
        """(3.0e, change 19) [seats, len(INTENTS)] bool: the targets that lead nowhere for each seat for the whole round, the one answer
        _trip_goal and the network's target mask read (teacher/torch_policy.py target_mask, where the network's ABSENT_TARGET_MASK is on):
        - an item's kind (the mega, the red armor, the rocket launcher, the railgun, the lightning gun, the yellow armors) the map has
          not: no route goal of it (intent_gi -1, no several items of it; e.g. the railgun on Lost World, the second yellow armor on
          five maps); every item kind where the map has no walking map;
        - the lightning gun for a seat for whom it does not exist (his LG_PG_IN_GAME off, or his round drawn without it: lgpg_off);
        - a holding place the map has not (its row past the map's places: intent_gi -1).
        Never "none" (0) and never "the enemy" (EN_INTENT): where they lead depends on the moment. A target whose item is taken and comes
        back, or that leads nowhere for a moment only (a jump run's ways without the holding places' rows), is not absent. The map's part
        is read from intent_gi and intent_more (the map's, set at the set-up), the round's part from lgpg_off, both at every call"""
        gi = np.asarray(self.intent_gi, np.int64)
        on_map = np.array([k not in (0, EN_INTENT) and gi[k] < 0 and k not in self.intent_more for k in range(len(INTENTS))], bool)
        out = np.repeat(on_map[None, :], self.n, 0)
        out[:, LG_INTENT] |= self.lgpg_off()
        return out

    def _alt(self):
        """the players whose ways are not the walking map's, with their ways: those of a jump run (every jump in use), and
        the other learners where jumps are open in games (JUMP_OPEN). [(a flag per player, the route field)]"""
        out = []
        if self.route_j is not None and self.jrun.any():
            if len(self.jfields) > 1:                        # (JUMP_ALL: a try at a jump on no item's way has its own ways)
                for f_ in np.unique(self.jrun_f[self.jrun]):
                    out.append((self.jrun & (self.jrun_f == f_), self.jfields[int(f_)]))
            else:
                out.append((self.jrun, self.route_j))
        rjo_ = None
        if self.rj_open_field is not None:                   # (RJ_OPEN) the launcher in hand with a rocket, and the stack for it
            rjo_ = ((self.script == 0) & ~self.jrun & ~self.rjrun & (self.weapon == RL) & (self.ammo[:, RL] >= 1)
                    & (self.hp + self.armor >= RJ_OPEN_HP) & (self.hp > 0))
            if rjo_.any():
                out.append((rjo_, self.rj_open_field))
        if self.route_o is not None:
            m_ = (self.script == 0) & ~self.jrun & ~self.rjrun
            if rjo_ is not None:
                m_ = m_ & ~rjo_
            if m_.any():
                out.append((m_, self.route_o))
        if self.rj_live and self.rjrun.any():                # (RJ_RUN_P) a rocket jump run: the try's ways, to its landing
            for k_ in np.unique(self.rjrun_k[self.rjrun]):
                out.append((self.rjrun & (self.rjrun_k == k_), self.rj_fields[int(k_)]))
        return out

    def _goal_state(self, gi, grp):
        """for route goal gi and every player: is it there, and the seconds until it is back (by what he knows with
        ITEM_BELIEF, else the truth)"""
        it = self.route_item[gi]
        resp = float(self.item_def[it][2])
        bt = self.bel_t[:, gi]
        return bt >= resp, np.maximum(0.0, resp - bt)

    def _in_routes(self, F):
        """the inputs of N_ROUTE"""
        pos = F.pos
        out = np.zeros((self.n, N_ROUTE), np.float32)
        route = self.route
        if route is None:
            return out
        node = route.locate(pos)
        off_node_s = _norm(route.nodes[node] - pos, axis=1) / 320.0
        other_ways = self._alt()
        for goal, label in enumerate(self.route_goal):
            secs = route.T[goal, node]
            for seats_on, ways in other_ways:
                secs = np.where(seats_on, ways.T[goal, node], secs)
            value, col = np.minimum((secs + off_node_s) / 10.0, 2.0) * (secs < 1e8), ROUTE_ITEMS.index(label)
            if label == "LG":                                # (3.0e) no way to it where it does not exist for him: 0, as on a map without it
                value = np.where(self.lgpg_off(), 0.0, value)
            if self.route_goal.index(label) == goal:
                out[:, col] = value
            else:                                            # another item of the same kind: the nearer one's seconds
                out[:, col] = np.where((secs < 1e8) & ((out[:, col] == 0) | (value < out[:, col])), value, out[:, col])
        return out

    def _cell(self, p, ok):
        """the map cell a point lies in, as a number for the learned table (the group "map reader"); 0 = unknown"""
        c = _clip(((p[:, :2] - self.lo[:2]) / CELL_SIZE).astype(np.int64), 0, self.cell_n - 1)
        layer = (p[:, 2] > self.cell_zmid).astype(np.int64)
        idx = 1 + layer * int(self.cell_n[0] * self.cell_n[1]) + c[:, 1] * int(self.cell_n[0]) + c[:, 0]
        return np.where(ok, np.minimum(idx, MAX_CELLS - 1), 0).astype(np.float32)

    def _rule_contested(self, lab):
        """(RULE_CONTEST) the players for whom the item the rule names (lab) is nearer, by RULE_CONTEST seconds of way or more,
        to the place they believe the enemy at (his own inputs' belief: v02_bel, the frame before) than to themselves"""
        out = np.zeros(self.n, bool)
        R = self.route
        bel, ok = self._bel_src("contest", np.nonzero(np.asarray(lab) > 0)[0])    # (BRAIN_READ: the brain's place for a life on it)
        if R is None or bel is None or ok is None or len(bel) != self.n:
            return out
        ok = np.asarray(ok, bool) & (lab > 0)
        if not ok.any():
            return out
        na, nb = R.locate(self.state[:, :3]), R.locate(np.asarray(bel, np.float32))
        for gi, lb in enumerate(self.route_goal):
            m = ok & (lab == INTENTS.index(lb)) if lb in INTENTS else None
            if m is not None and m.any():
                out |= m & (R.T[gi, nb] + RULE_CONTEST < R.T[gi, na])
        return out

    def intent_rule(self):
        """a hand-written rule for his target, like the game bot's item table: the mega when below 100 health and it is up or
        about to be, the red armor when below 50 armor, else the nearest big weapon he lacks that is up, else nothing (with
        PRO_ITEMS the pros' order instead); a preferred weapon he lacks first; the holder's own rule. Nothing imitates it (the
        trainer's lesson from it has weight 0, and is refused above 0 with --pull); it names the scripted item runners' targets
        (_runner_keys) and the walking teacher's labels (STACK_TEACH with STACK_KEYS)."""
        n_seats = self.n
        choice = np.zeros(n_seats, np.int64)
        route = self.route
        if route is None:
            return choice
        node = route.locate(self.state[:, :3])
        secs_to_goal = route.T[:len(self.route_goal), node]                # seconds to every item's goal from where each player stands
        if self.route_o is not None:                         # (JUMP_OPEN: the jumps that are open count for him)
            secs_to_goal = np.where(((self.script == 0) & ~self.jrun)[None, :], self.route_o.T[:len(self.route_goal), node], secs_to_goal)
        if OPENINGS:                                         # (the opening names by the same ways)
            self.rule_tn = secs_to_goal
        if RULE_HUNT > 0:                                    # (RULE_HUNT: is a mega or red armor up or due, by the same ways)
            big_due = np.zeros(n_seats, bool)
            seat_group = np.arange(n_seats) // (self._others_arr().shape[1] + 1)
            for goal, label in enumerate(self.route_goal):
                if label in ("MH", "RA"):
                    is_up, back_in_s = self._goal_state(goal, seat_group)
                    big_due |= (is_up | (back_in_s < secs_to_goal[goal] + 3.0)) & (secs_to_goal[goal] < 1e8)
            self.rule_big = big_due
        group = np.arange(n_seats) // (self._others_arr().shape[1] + 1)
        best_s = np.full(n_seats, 1e9, np.float32)
        for goal, label in enumerate(self.route_goal):
            secs = secs_to_goal[goal]
            is_up, back_in_s = self._goal_state(goal, group)
            soon = is_up | (back_in_s < secs + 3.0)
            soon = soon & (secs < 1e8)                      # nothing he has no way to
            intent_k = INTENTS.index(label)
            if label == "MH":
                want = (self.hp < 100.0) & soon
                choice = np.where(want & (choice == 0), intent_k, choice)
            elif label == "RA":
                want = (self.armor < 50.0) & soon
                choice = np.where(want & (choice == 0), intent_k, choice)
        for goal, label in enumerate(self.route_goal):           # then the nearest big weapon he does not own
            if label in ("RL", "RG", "LG"):
                secs = secs_to_goal[goal]
                want = (choice == 0) & ~self.has[:, WEAPONS.index(label.lower())] & self._goal_state(goal, group)[0] & (secs < best_s)
                best_s = np.where(want, secs, best_s)
                choice = np.where(want, INTENTS.index(label), choice)
        if PRO_ITEMS:                                        # the pros' order (see PRO_ITEMS)
            choice = np.zeros(n_seats, np.int64)
            bare = self.has[:, [RL, RG, LG]].sum(1) == 0
            best_s = np.full(n_seats, 1e9, np.float32)
            for goal, label in enumerate(self.route_goal):       # armed: armor and health he can still use
                secs = secs_to_goal[goal]
                is_up, back_in_s = self._goal_state(goal, group)
                soon = (is_up | (back_in_s < secs + 3.0)) & (secs < 1e8)
                can_use = (
                    (self.armor < 150.0)
                    if label in ("YA", "YA2")
                    else (self.armor < 175.0) if label == "RA" else (self.hp < 175.0) if label == "MH" else np.zeros(n_seats, bool)
                )
                want = ~bare & can_use & soon & (secs < best_s)
                best_s = np.where(want, secs, best_s)
                choice = np.where(want, INTENTS.index(label), choice)
            best_s = np.full(n_seats, 1e9, np.float32)
            for goal, label in enumerate(self.route_goal):       # a big weapon: first of all when bare, else when nothing above
                if label in ("RL", "RG", "LG"):
                    secs = secs_to_goal[goal]
                    secs_edged = secs - (PRO_RL_EDGE if label == "RL" else 0.0)
                    want = (
                        (bare | (choice == 0))
                        & ~self.has[:, WEAPONS.index(label.lower())]
                        & self._goal_state(goal, group)[0]
                        & (secs < 1e8)
                        & (secs_edged < best_s)
                    )
                    best_s = np.where(want, secs_edged, best_s)
                    choice = np.where(want, INTENTS.index(label), choice)
        style_weapon = STYLE_W[self.style]                             # a preferred weapon he lacks comes first
        for goal, label in enumerate(self.route_goal):
            if label in ("RL", "RG", "LG"):
                weapon = WEAPONS.index(label.lower())
                is_up, back_in_s = self._goal_state(goal, group)
                want = (
                    (style_weapon == weapon)
                    & ~self.has[:, weapon]
                    & (secs_to_goal[goal] < 1e8)
                    & (is_up | (back_in_s < secs_to_goal[goal] + 3.0))
                )
                choice = np.where(want, INTENTS.index(label), choice)
        holder = (self.script == 3) & (self.sc_persona == HOLDER)
        if holder.any():                                       # the holder: the mega and the red armor on their clocks, whatever he has
            best_eta = np.full(n_seats, 1e9, np.float32)
            pick = np.zeros(n_seats, np.int64)
            for goal, label in enumerate(self.route_goal):
                if label in ("MH", "RA"):
                    secs = secs_to_goal[goal]
                    is_up, back_in_s = self._goal_state(goal, group)
                    eta_s = np.where(is_up, 0.0, back_in_s)            # seconds until it is there, as far as he knows
                    go = holder & (secs < 1e8) & (eta_s < secs + HOLD_EARLY) & (eta_s < best_eta)
                    best_eta = np.where(go, eta_s, best_eta)
                    pick = np.where(go, INTENTS.index(label), pick)
            choice = np.where(pick > 0, pick, choice)
        return choice
