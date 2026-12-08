"""His target (the item picker's reading), the rules and teachers that label it, the fight options: methods of the game (DuelEnv)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class OrderTable:
    """The table _order_feat fills, and what every block of it reads: numbers [n, CMB_ROWS, CMB_F], places [n, CMB_ROWS, 3];
    col: the column of each feature (CMB_FEAT); pos, eye: where each seat stands, his eyes; my_node: his walking point;
    belief_node, belief_ok: the walking point of where he believes the enemy, and whether he has a belief; expected_nodes [n, 3],
    expected_ok: the walking points of the enemy's places 1, 2, 4 s ahead (else the belief), and whether he has either; sees,
    walk_s: the order maps' sight and walking seconds between walking points; yaw_cos, yaw_sin: his view's direction."""

    def __init__(self, numbers, places, col, pos, eye, my_node, belief_node, belief_ok, expected_nodes, expected_ok, sees, walk_s, yaw_cos, yaw_sin):
        self.numbers, self.places, self.col, self.pos, self.eye = numbers, places, col, pos, eye
        self.my_node, self.belief_node, self.belief_ok = my_node, belief_node, belief_ok
        self.expected_nodes, self.expected_ok = expected_nodes, expected_ok
        self.sees, self.walk_s, self.yaw_cos, self.yaw_sin = sees, walk_s, yaw_cos, yaw_sin

    def fill(self, first_row, place_pts, nodes, valid, kind, t_me=None):
        """rows first_row.. of every seat: the places place_pts [n, m, 3], their walking points nodes [n, m], valid [n, m], of the
        kind named kind (a column of CMB_FEAT); his seconds to them t_me (None: by the walking map)"""
        numbers, places, col, walk_s, sees = self.numbers, self.places, self.col, self.walk_s, self.sees
        my_node, belief_node, belief_ok, expected_nodes, expected_ok = self.my_node, self.belief_node, self.belief_ok, self.expected_nodes, self.expected_ok
        eye, pos, yaw_cos, yaw_sin = self.eye, self.pos, self.yaw_cos, self.yaw_sin
        n_rows = place_pts.shape[1]
        rows = slice(first_row, first_row + n_rows)
        places[:, rows] = place_pts
        numbers[:, rows, col[kind]] = 1.0
        numbers[:, rows, col["valid"]] = valid
        my_s = walk_s[nodes, my_node[:, None]] if t_me is None else t_me
        enemy_s = np.where(belief_ok[:, None], walk_s[nodes, belief_node[:, None]], 60.0)
        numbers[:, rows, col["t_me"]] = np.clip(my_s / 10.0, 0.0, 2.0) * valid
        numbers[:, rows, col["t_en"]] = np.clip(enemy_s / 10.0, 0.0, 2.0) * valid
        to_place = place_pts - eye[:, None, :]
        numbers[:, rows, col["height"]] = np.clip((place_pts[..., 2] - pos[:, None, 2]) / 200.0, -3.0, 3.0) * valid
        numbers[:, rows, col["range"]] = np.clip(np.linalg.norm(to_place, axis=2) / 1000.0, 0.0, 4.0) * valid
        numbers[:, rows, col["fwd"]] = (
            np.clip((yaw_cos[:, None] * to_place[..., 0] + yaw_sin[:, None] * to_place[..., 1]) / 1000.0, -4.0, 4.0) * valid
        )
        numbers[:, rows, col["left"]] = (
            np.clip((-yaw_sin[:, None] * to_place[..., 0] + yaw_cos[:, None] * to_place[..., 1]) / 1000.0, -4.0, 4.0) * valid
        )
        numbers[:, rows, col["up"]] = np.clip(to_place[..., 2] / 1000.0, -4.0, 4.0) * valid
        for ahead, feature in enumerate(("sees_1", "sees_2", "sees_4")):
            numbers[:, rows, col[feature]] = sees[nodes, expected_nodes[:, ahead, None]] * expected_ok[:, None] * valid
        numbers[:, rows, col["seen_me"]] = sees[nodes, my_node[:, None]] * valid


class GameTargetsPart:
    """his target (the item picker's reading), the rules and teachers that label it, the fight options"""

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
            import movement_env as M
            if getattr(self, "t_field_o", None) is None:
                self.t_field_o = M.NavField(self.t_nav[0], list(self.t_nav[1]) + self.hold_tg + self.nr_tg, world=self.w, hazard=True, starts=self.spawns,
                                            drop=M.shut_teleports(self.w, self.t_nav[0]), tele=M.teleports(self.w),
                                            jumps=[j_ for j_ in self.jumps if j_["id"] in self.jump_open])
            teacher.field = self.t_field_o
            try:
                self._move_ways(ri, self.route_o, k, into)
            finally:
                teacher.field = self.t_field
        elif len(ri):
            self._move_ways(ri, self.route, k, into)

    def _move_ways(self, ri, R, k, into):
        """_move_labels() for players ri whose ways are R's, each by the way he is on (WAYS): the movement network's own
        field for the shortest, its second and third fields (sim/ways.py's nav_alts: the same plan of the pros' ways,
        searched on its own walking map) for the others. Its field is put back as it was."""
        w = None     # (in a run: the shortest)
        if w is None or not (w > 0).any():
            self._move_labels(ri, R, k=k, into=into)
            return
        T = self.teacher
        F = T.field
        alts = self.t_ways.get(id(F))
        if alts is None:
            import ways as WY_
            alts = self.t_ways[id(F)] = WY_.nav_alts(F, {int(self.t_route[g_]): self.way_plan[g_] for g_ in range(len(self.way_plan))
                                                         if g_ < len(self.t_route) and self.t_route[g_] >= 0})
        try:
            for j in range(N_WAYS):
                rj = ri[w == j]
                if len(rj):
                    T.field = F if j == 0 else alts[j - 1]
                    self._move_labels(rj, R, k=k, into=into)
        finally:
            T.field = F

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
        return gi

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

    def _cmb_ahead(self):
        """(1.7) the brain's places for the enemy 1, 2, 4 s ahead [n, 3, 3] and which seats have them; the places he believes him at
        now [n, 3] and which; the places ahead or, without them, the belief, and which seats have either"""
        n = self.n
        bel, bok = self._bel_base("hunt", np.zeros(0, np.int64))
        bel = np.zeros((n, 3), np.float32) if bel is None else np.asarray(bel, np.float32)[:n]
        bok = np.zeros(n, bool) if bok is None else np.asarray(bok, bool)[:n]
        fut = getattr(self, "brain_fut", None)
        fok = np.zeros(n, bool)
        if fut is not None and len(fut) == n and getattr(self, "brain_life", None) is not None:
            fok = np.asarray(self.brain_life, bool)[:n] & np.asarray(self.brain_ok, bool)[:n]
        else:
            fut = np.zeros((n, 3, 3), np.float32)
        pred = np.where(fok[:, None, None], fut, bel[:, None, :]).astype(np.float32)
        return fut, fok, bel, bok, pred, fok | bok

    def _cmb_points(self):
        """(1.7, COMBAT) the order's points for this frame, for the seats under one: cut off, the brain's place for him at its
        horizon as it moves (none without it); spam, its kept place to fire from and its point; break off, its kept way out, his
        legs looking at the brain's place 1 s ahead (else where he believes him)"""
        n = self.n
        k = self.cmb_k[:n]
        self.cmb_ok = np.zeros(n, bool)
        self.cmb_lok = np.zeros(n, bool)
        if not (k > 0).any():
            return
        fut, fok, bel, bok, pred, pok = self._cmb_ahead()
        h_ = np.clip(self.cmb_c[:n], 0, 2)
        c_ = (k == 1) & fok
        self.cmb_rt[c_] = fut[c_, h_[c_]]
        self.cmb_lk[c_] = fut[c_, h_[c_]]
        self.cmb_ok[c_] = self.cmb_lok[c_] = True
        c_ = k == 2
        self.cmb_rt[c_], self.cmb_lk[c_] = self.cmb_frt[c_], self.cmb_flk[c_]
        self.cmb_ok[c_] = self.cmb_lok[c_] = True
        c_ = k == 3
        self.cmb_rt[c_] = self.cmb_frt[c_]
        self.cmb_lk[c_] = pred[c_, 0]
        self.cmb_ok[c_] = True
        self.cmb_lok[c_] = pok[c_]
        c_ = (k == 4) | (k == 5)                             # (2.2b, FIGHT) an angle (4), cut off at a kept place (5): the kept points
        self.cmb_rt[c_], self.cmb_lk[c_] = self.cmb_frt[c_], self.cmb_flk[c_]
        self.cmb_ok[c_] = self.cmb_lok[c_] = True

    def _cmb_arrive(self):
        """(1.7, COMBAT) after the hunt's own notes: cut off arrived (keepable) at its point; spam at its place to fire from or with
        its point in sight within CMB_SPAM_RANGE; break off at a way out that the brain's places do not see (an item: ended); an
        order without its point given up"""
        n = self.n
        k = self.cmb_k[:n]
        m = (k > 0) & (self.intent[:n] == EN_INTENT)
        if not m.any():
            return
        d_ = np.linalg.norm(self.state[:n, :3] - self.cmb_rt[:n], axis=1)
        cut_ = m & (k == 1) & self.cmb_ok & (d_ < CMB_ARRIVE_R)
        sp_ = m & (k == 2) & self.cmb_ok
        spa_ = sp_ & (d_ < CMB_SPAM_R)
        w_ = np.nonzero(sp_ & ~spa_)[0]
        if len(w_):
            eye_ = self._eye(self.state[w_])
            near_ = np.linalg.norm(self.cmb_lk[w_] - eye_, axis=1) < CMB_SPAM_RANGE
            if near_.any():
                los_ = self._los(eye_[near_], self.cmb_lk[w_][near_])
                spa_[w_[near_][los_]] = True
        at_ = m & (k == 3) & self.cmb_ok & (d_ < CMB_OUT_R)
        end_ = at_ & self.cmb_fitem[:n]
        oa_ = at_ & ~self.cmb_fitem[:n]
        oa_ = m & (k == 3) & self.cmb_ok & (self.out_qt[:n] >= OUT_LIVE) & ~end_
        oa_ = oa_ & (self.intent_t[:n] >= OUT_LIVE)
        arr_ = cut_ | spa_ | oa_
        dz_ = np.abs(self.state[:n, 2] - self.cmb_rt[:n, 2])
        dxy_ = np.linalg.norm(self.state[:n, :2] - self.cmb_rt[:n, :2], axis=1)
        arr_ = arr_ | (m & (k == 5) & self.cmb_ok & (d_ < CMB_ARRIVE_R)) | (m & (k == 4) & self.cmb_ok & (dxy_ < HOLD_R) & (dz_ < HOLD_Z))
        new_ = (arr_ & ~self.intent_arr[:n]) | (end_ & ~self.intent_done[:n])          # (counted once)
        self.intent_done = self.intent_done | arr_ | end_
        self.intent_arr = (self.intent_arr | arr_) & ~end_
        self.intent_gone = self.intent_gone | (m & ~self.cmb_ok)
        c_ = self.stats.get("cmb")
        if c_ is not None:
            cnt_ = self._counted(np.arange(n))
            np.add.at(c_, 1 + 2 * len(CMB_KINDS) + k[new_ & cnt_], 1.0)

    def _fg_valid(self, fk, fc):
        """(2.2b, FIGHT) a fight option of kind fk [n] and candidate fc [n] is valid now (the last fight_feat()'s numbers; none yet: only
        "at him")"""
        n = len(fk)
        F = self.fg_F
        if F is None or len(F["vh"]) != n:
            return fk == 0
        ar = np.arange(n)
        return np.select([fk == 0, fk == 1, fk == 2, fk == 3], [F["vh"], F["vc"][ar, fc], F["vs"][ar, fc], F["va"]], False)

    def _fg_apply(self, live, changed, fq, fk, fc):
        """(2.2b, FIGHT) the reading's fight options applied: at a reading that counts (live) the option asked (fq) or none; a new option
        (changed) takes its points from the last fight_feat() and starts its trip's "the enemy passed the place" anew"""
        n = self.n
        F = self.fg_F
        self.fgt_k = np.where(live, np.where(fq, fk + 1, 0), self.fgt_k[:n]).astype(np.int64)
        self.fgt_c = np.where(live, np.where(fq, fc, 0), self.fgt_c[:n]).astype(np.int64)
        cm_ = np.select([fk == 1, fk == 2, fk == 3], [5, 4, 3], 0)
        self.cmb_k = np.where(live, np.where(fq, cm_, 0), self.cmb_k[:n]).astype(np.int64)
        on_ = live & changed & fq & (fk > 0)
        if on_.any() and F is not None:
            w_ = np.nonzero(on_)[0]
            c_ = fc[w_]
            k_ = fk[w_]
            self.cmb_frt[w_] = np.where((k_ == 1)[:, None], F["Pc"][w_, c_], np.where((k_ == 2)[:, None], F["Ps"][w_, c_], F["Pa"][w_]))
            self.cmb_flk[w_] = np.where((k_ == 3)[:, None], F["Pa"][w_], F["Pc"][w_, c_])
            self.cmb_fitem[w_] = (k_ == 3) & F["ia"][w_]
        self.fgt_pass = np.where(live & changed, False, self.fgt_pass[:n])
        en_ = self.intent[:n] == EN_INTENT
        self.cmb_k = np.where(en_, self.cmb_k, 0)
        self.fgt_k = np.where(en_, self.fgt_k, 0)
        self.fgt_live = live & fq

    def _fg_note(self):
        """(2.2b, FIGHT; step() after the arrivals) the enemy (the truth) passed the place of a cut off or an angle he is on"""
        n = self.n
        k = self.fgt_k[:n]
        m = (k == 2) | (k == 3)
        if not m.any():
            return
        e_ = self._others_arr()[:n, 0]
        pe_ = self.state[e_, :3]
        sp_ = self.cmb_flk[:n]
        ps_ = m & (np.linalg.norm(pe_[:, :2] - sp_[:, :2], axis=1) < FG_PASS_XY) & (np.abs(pe_[:, 2] - sp_[:, 2]) < FG_PASS_Z) & (self.hp[e_] > 0)
        self.fgt_pass = self.fgt_pass[:n] | ps_

    def fg_state(self):
        """(2.2b, FIGHT) per seat after the step [n, 7] float32: the fight option he is on (0 none, 1 at him, 2 cut off, 3 an angle, 4 back off),
        arrived (intent_arr), the enemy in view, the enemy passed its place, his seconds on the target, alive, the weapon in his hand"""
        n = self.n
        return np.stack([self.fgt_k[:n], self.intent_arr[:n], np.asarray(self.visible, bool)[:n], self.fgt_pass[:n],
                         self.intent_t[:n], self.hp[:n] > 0, self.weapon[:n]], 1).astype(np.float32)

    def fight_feat(self):
        """(2.2b, FIGHT) at a tick's frame, every seat's fight options' candidates and their numbers (order_feat()'s columns, CMB_FEAT) ->
        dict(Xh [n, F] at him (the enemy's row), Xc [n, FG_NC, F] cut off's candidates (the holding places, then the chokepoints: their kind
        read as a holding place; his and the enemy's seconds to the place itself), Xs [n, FG_NC, F] each candidate's standing point for an
        angle, Xa [n, F] back off's best way out, C [n, CMB_CTX] the situation, vh [n], vc, vs [n, FG_NC], va [n] valid; Pc, Ps [n, FG_NC, 3],
        Pa [n, 3] the places, ia [n] back off's place is an item). Kept (fg_F) for the readings' points. Reads only (the readers' counters
        put back)"""
        br_ = self.stats.get("brain_read")
        br_ = None if br_ is None else np.copy(br_)
        try:
            F = self._fight_feat()
        finally:
            if br_ is not None:
                self.stats["brain_read"] = br_
            else:
                self.stats.pop("brain_read", None)
        self.fg_F = F
        return F

    def _fg_rows(self, pts, nodes, valid, pos, eye, nh, nb, bok, npd, pok):
        """(2.2b) order_feat()'s numbers of places pts [n, m, 3] (their walking points nodes [n, m], valid [n, m]) read as holding places"""
        n, m_ = pts.shape[:2]
        X = np.zeros((n, m_, CMB_F), np.float32)
        Fi = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}
        V, WT = self.om["vis"], self.om["walk"]
        yaw = np.radians(self.yaw[:n])
        cy, sy = np.cos(yaw), np.sin(yaw)
        tm = WT[nodes, nh[:, None]]
        te = np.where(bok[:, None], WT[nodes, nb[:, None]], 60.0)
        d = pts - eye[:, None, :]
        X[..., Fi["k_hold"]] = 1.0
        X[..., Fi["valid"]] = valid
        X[..., Fi["t_me"]] = np.clip(tm / 10.0, 0.0, 2.0) * valid
        X[..., Fi["t_en"]] = np.clip(te / 10.0, 0.0, 2.0) * valid
        X[..., Fi["height"]] = np.clip((pts[..., 2] - pos[:, None, 2]) / 200.0, -3.0, 3.0) * valid
        X[..., Fi["range"]] = np.clip(np.linalg.norm(d, axis=2) / 1000.0, 0.0, 4.0) * valid
        X[..., Fi["fwd"]] = np.clip((cy[:, None] * d[..., 0] + sy[:, None] * d[..., 1]) / 1000.0, -4.0, 4.0) * valid
        X[..., Fi["left"]] = np.clip((-sy[:, None] * d[..., 0] + cy[:, None] * d[..., 1]) / 1000.0, -4.0, 4.0) * valid
        X[..., Fi["up"]] = np.clip(d[..., 2] / 1000.0, -4.0, 4.0) * valid
        for h_, f_ in enumerate(("sees_1", "sees_2", "sees_4")):
            X[..., Fi[f_]] = V[nodes, npd[:, h_, None]] * pok[:, None] * valid
        X[..., Fi["seen_me"]] = V[nodes, nh[:, None]] * valid
        return X, tm, te

    def _fight_feat(self):
        """(fight_feat) the fight options' candidates and their numbers, from _order_feat's table: at him (the enemy's row), back off
        (break off's best way out), cut off (the holding places, then the chokepoints) and an angle on each cut off's candidate."""
        n_seats = self.n
        numbers, situation, places = self._order_feat()
        route, order_map = self.route, self.om
        col = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}
        fight = dict(Xh=numbers[:, EN_INTENT].copy(), C=situation, vh=numbers[:, EN_INTENT, col["valid"]] > 0.5)
        out_row = CMB_T + CMB_C0[3]
        fight.update(
            Xa=numbers[:, out_row].copy(),
            Pa=places[:, out_row].astype(np.float32).copy(),
            va=numbers[:, out_row, col["valid"]] > 0.5,
            ia=self.cmb_citem[:n_seats, CMB_C0[3]].copy(),
        )
        cut_numbers = np.zeros((n_seats, FG_NC, CMB_F), np.float32)
        angle_numbers = np.zeros((n_seats, FG_NC, CMB_F), np.float32)
        cut_places = np.zeros((n_seats, FG_NC, 3), np.float32)
        angle_places = np.zeros((n_seats, FG_NC, 3), np.float32)
        cut_valid = np.zeros((n_seats, FG_NC), bool)
        angle_valid = np.zeros((n_seats, FG_NC), bool)
        fight.update(Xc=cut_numbers, Xs=angle_numbers, Pc=cut_places, Ps=angle_places, vc=cut_valid, vs=angle_valid)
        if route is None or order_map is None:
            return fight
        body = self.state[:n_seats]
        pos = body[:, :3].astype(np.float32)
        eye = self._eye(body)
        my_node = route.locate(pos)
        ahead, ahead_ok, belief, belief_ok, expected, expected_ok = self._cmb_ahead()
        belief_node = route.locate(belief)
        expected_nodes = route.locate(expected.reshape(-1, 3)).reshape(n_seats, 3)
        sees, walk_s = order_map["vis"], order_map["walk"]
        spam_row = CMB_T + CMB_C0[2]
        cut_places[:, :8] = places[:, HOLD_INTENT:CMB_T]
        cut_places[:, 8:8 + FG_CHOKE] = places[:, spam_row:spam_row + FG_CHOKE]
        cand_valid = np.concatenate([numbers[:, HOLD_INTENT:CMB_T, col["valid"]], numbers[:, spam_row:spam_row + FG_CHOKE, col["valid"]]], 1) > 0.5
        cand_nodes = route.locate(cut_places.reshape(-1, 3)).reshape(n_seats, FG_NC)
        cut_numbers[:], my_s, enemy_s = self._fg_rows(cut_places, cand_nodes, cand_valid.astype(np.float32), pos, eye, my_node, belief_node,
                                                      belief_ok, expected_nodes, expected_ok)
        cut_numbers[:, :8, col["pro_hold"]] = numbers[:, HOLD_INTENT:CMB_T, col["pro_hold"]]
        for f_ in ("door", "corridor", "width", "tele_out"):
            cut_numbers[:, 8:, col[f_]] = numbers[:, spam_row:spam_row + FG_CHOKE, col[f_]]
        cut_valid[:] = cand_valid & (my_s < enemy_s) & (my_s < 1e4) & expected_ok[:, None]
        cut_numbers[..., col["valid"]] = cut_valid
        # an angle: for each candidate, the walking point that sees it, that he reaches first, FG_ANG_LO .. FG_ANG_HI units from it, his quickest
        my_s_to = walk_s[:, my_node].T                                          # [n, nodes] his seconds to every point
        enemy_s_to = np.where(belief_ok[:, None], walk_s[:, belief_node].T, 60.0)   # ... the enemy's from where he believes him
        reach_first = (my_s_to < enemy_s_to) & (my_s_to < 1e4)
        angle_nodes = np.zeros((n_seats, FG_NC), np.int64)
        for cand in range(FG_NC):
            if not cut_valid[:, cand].any():
                continue
            dist = np.linalg.norm(route.nodes[None, :, :] - cut_places[:, cand, None, :], axis=2)
            can_stand = sees[:, cand_nodes[:, cand]].T & reach_first & (dist > FG_ANG_LO) & (dist < FG_ANG_HI) & cut_valid[:, cand, None]
            my_s_where = np.where(can_stand, my_s_to, np.inf)
            angle_nodes[:, cand] = my_s_where.argmin(1)
            angle_valid[:, cand] = np.isfinite(my_s_where.min(1))
        angle_places[:] = np.where(angle_valid[..., None], route.nodes[angle_nodes], 0.0)
        angle_numbers[:], _, _ = self._fg_rows(angle_places, angle_nodes, angle_valid.astype(np.float32), pos, eye, my_node, belief_node,
                                               belief_ok, expected_nodes, expected_ok)
        return fight

    def _order_feat(self):
        """Every seat's order candidates of every kind with their numbers (the columns of CMB_FEAT), block by block: the 17 targets,
        cut off, spam, break off, his target's ways; and the situation. -> X [n, CMB_ROWS, CMB_F] the numbers, C [n, CMB_CTX] the
        situation, P [n, CMB_ROWS, 3] the places. Keeps the new kinds' points (cmb_crt, cmb_clk, cmb_cok, cmb_citem)."""
        n_seats = self.n
        numbers = np.zeros((n_seats, CMB_ROWS, CMB_F), np.float32)
        places = np.zeros((n_seats, CMB_ROWS, 3), np.float32)
        situation = np.zeros((n_seats, len(CMB_CTX)), np.float32)
        self.cmb_cok = np.zeros((n_seats, CMB_NEW), bool)
        route, order_map = self.route, self.om
        if route is None or order_map is None:
            return numbers, situation, places
        body = self.state[:n_seats]
        pos = body[:, :3].astype(np.float32)
        eye = self._eye(body)
        my_node = route.locate(pos)
        ahead, ahead_ok, belief, belief_ok, expected, expected_ok = self._cmb_ahead()
        belief_node = route.locate(belief)
        expected_nodes = route.locate(expected.reshape(-1, 3)).reshape(n_seats, 3)
        sees, walk_s = order_map["vis"], order_map["walk"]
        yaw_rad = np.radians(self.yaw[:n_seats])
        yaw_cos, yaw_sin = np.cos(yaw_rad), np.sin(yaw_rad)
        col = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}
        table = OrderTable(numbers, places, col, pos, eye, my_node, belief_node, belief_ok, expected_nodes, expected_ok, sees, walk_s,
                           yaw_cos, yaw_sin)
        group = np.arange(n_seats) // (self._others_arr().shape[1] + 1)
        self._order_targets(table, route, belief, belief_ok, group)
        self._order_cut_off(table, route, ahead, ahead_ok)
        self._order_spam(table, route, order_map, expected)
        self._order_break_off(table, route, order_map, expected, group)
        self._order_ways(table, route, expected)
        self._order_situation(situation, pos, ahead_ok, belief_ok, expected, expected_ok)
        return numbers, situation, places

    def _order_targets(self, table, route, belief, belief_ok, group):
        """(_order_feat) the 17 targets' rows: nothing (where he stands), the items (the instance his way finds first), the enemy (his
        belief), the holding places; each item's "is up" and "back in"."""
        n_seats = self.n
        numbers, col, pos, my_node = table.numbers, table.col, table.pos, table.my_node
        target_pos = np.repeat(pos[:, None, :], CMB_T, 1).copy()
        target_valid = np.zeros((n_seats, CMB_T), np.float32)
        target_valid[:, 0] = 1.0
        for target in range(1, CMB_T):
            if target == EN_INTENT:
                target_pos[:, target] = belief
                target_valid[:, target] = belief_ok
            elif target >= HOLD_INTENT:
                hold = target - HOLD_INTENT
                if hold < self.hold_n:
                    target_pos[:, target] = self.hold_pos[hold]
                    target_valid[:, target] = 1.0
                    numbers[:, target, col["pro_hold"]] = self.hold_feat[hold, 0]
            else:
                goal = self._trip_goal(np.full(n_seats, target), my_node, who=np.arange(n_seats))
                has_goal = goal >= 0
                if has_goal.any():
                    goal_row = np.maximum(goal, 0)
                    target_pos[:, target] = np.where(has_goal[:, None], route.goals[goal_row], pos)
                    target_valid[:, target] = has_goal
                    item_row = np.minimum(goal_row, len(self.route_item) - 1)
                    for item_goal in np.unique(item_row[has_goal]):
                        seats_on = has_goal & (item_row == item_goal)
                        is_up, back_in_s = (np.asarray(x_) for x_ in self._goal_state(int(item_goal), group))
                        is_up, back_in_s = (x_[seats_on] if len(x_) == n_seats else x_[seats_on] for x_ in (is_up, back_in_s))
                        numbers[seats_on, target, col["item_up"]] = is_up.astype(np.float32)
                        numbers[seats_on, target, col["item_back"]] = np.minimum(back_in_s / 30.0, 2.0)
        target_nodes = route.locate(target_pos.reshape(-1, 3)).reshape(n_seats, CMB_T)
        table.fill(0, target_pos, target_nodes, target_valid, "k_item")
        numbers[:, :CMB_T, col["k_item"]] = 0.0
        numbers[:, 0, col["k_none"]] = 1.0
        numbers[:, 1:EN_INTENT, col["k_item"]] = 1.0
        numbers[:, EN_INTENT, col["k_enemy"]] = 1.0
        numbers[:, HOLD_INTENT:CMB_T, col["k_hold"]] = 1.0

    def _order_cut_off(self, table, route, ahead, ahead_ok):
        """(_order_feat) cut off's rows: the brain's places for the enemy 1, 2, 4 s ahead; their points kept (cmb_crt, cmb_clk, cmb_cok,
        cmb_citem)."""
        n_seats = self.n
        first_row = CMB_T + CMB_C0[1]
        cut_nodes = route.locate(ahead.reshape(-1, 3)).reshape(n_seats, 3)
        cut_valid = np.repeat(ahead_ok[:, None], 3, 1).astype(np.float32)
        table.fill(first_row, ahead, cut_nodes, cut_valid, "k_cut")
        self.cmb_crt[:, CMB_C0[1]:CMB_C0[1] + 3] = ahead
        self.cmb_clk[:, CMB_C0[1]:CMB_C0[1] + 3] = ahead
        self.cmb_cok[:, CMB_C0[1]:CMB_C0[1] + 3] = cut_valid > 0
        self.cmb_citem[:, CMB_C0[1]:CMB_C0[1] + 3] = False

    def _order_spam(self, table, route, order_map, expected):
        """(_order_feat) spam's rows: the CMB_SLOT spam points nearest the enemy's places ahead (else the belief), each with the place
        to fire from nearest him by his way; their points kept (cmb_crt, cmb_clk, cmb_cok, cmb_citem)."""
        numbers, col, my_node, expected_ok, walk_s = table.numbers, table.col, table.my_node, table.expected_ok, table.walk_s
        n_spam = len(order_map["spam_pos"])
        if n_spam:
            dist_min = np.linalg.norm(order_map["spam_pos"][None, :, None, :] - expected[:, None, :, :], axis=3).min(2)   # [n, S]
            n_slots = min(CMB_SLOT, n_spam)
            pick = np.argsort(dist_min, axis=1)[:, :n_slots]
            fire_from = order_map["spam_fire"][pick]                                   # [n, k, nodes]
            my_s = np.where(fire_from, walk_s[:, my_node].T[:, None, :], np.inf)           # (his seconds to each place to fire from)
            fire_node = my_s.argmin(2)
            fire_s = my_s.min(2)
            spam_valid = (np.isfinite(fire_s) & (fire_s < 1e4) & expected_ok[:, None]).astype(np.float32)
            spam_pos = order_map["spam_pos"][pick]
            first_row = CMB_T + CMB_C0[2]
            table.fill(first_row, spam_pos, order_map["spam_node"][pick], spam_valid, "k_spam", t_me=np.where(np.isfinite(fire_s), fire_s, 60.0))
            rows = slice(first_row, first_row + n_slots)
            spam_kind = order_map["spam_kind"][pick]
            numbers[:, rows, col["door"]] = (spam_kind == 0) * spam_valid
            numbers[:, rows, col["corridor"]] = order_map["spam_corr"][pick] * spam_valid
            numbers[:, rows, col["width"]] = np.minimum(order_map["spam_width"][pick] / 1000.0, 1.0) * spam_valid
            numbers[:, rows, col["tele_out"]] = (spam_kind == 1) * spam_valid
            numbers[:, rows, col["pro_rl"]], numbers[:, rows, col["pro_gl"]], numbers[:, rows, col["pro_pg"]] = (
                order_map["spam_pro"][pick][..., j_] / 100.0 * spam_valid for j_ in range(3)
            )
            first_cand = CMB_C0[2]
            self.cmb_crt[:, first_cand:first_cand + n_slots] = route.nodes[fire_node]
            self.cmb_clk[:, first_cand:first_cand + n_slots] = spam_pos
            self.cmb_cok[:, first_cand:first_cand + n_slots] = spam_valid > 0
            self.cmb_citem[:, first_cand:first_cand + n_slots] = False

    def _order_break_off(self, table, route, order_map, expected, group):
        """(_order_feat) break off's rows: the ways out and the health and armor items (up, or due within his way) that the
        brain's places for the enemy ahead do not see, the CMB_SLOT whose way favours him most (the enemy's seconds from his
        belief minus his); their points kept (cmb_crt, cmb_clk, cmb_cok, cmb_citem)."""
        n_seats = self.n
        numbers, col, sees, walk_s = table.numbers, table.col, table.sees, table.walk_s
        my_node, belief_node, belief_ok, expected_nodes, expected_ok = table.my_node, table.belief_node, table.belief_ok, table.expected_nodes, table.expected_ok
        out_pos = [order_map["out_pos"]]
        out_nodes = [order_map["out_node"]]
        out_kind = [order_map["out_kind"]]
        item_goals = []
        for goal, label in enumerate(self.route_goal):
            if label in ("MH", "RA", "YA", "YA2"):
                item_goals.append(goal)
        if item_goals:
            out_pos.append(route.goals[item_goals])
            out_nodes.append(route.locate(route.goals[item_goals]))
            out_kind.append(np.full(len(item_goals), 4))
        out_pos, out_nodes, out_kind = np.concatenate(out_pos).astype(np.float32), np.concatenate(out_nodes), np.concatenate(out_kind)
        if len(out_pos):
            my_s = walk_s[out_nodes][:, my_node].T                                        # [n, k]
            enemy_s = np.where(belief_ok[:, None], walk_s[out_nodes][:, belief_node].T, 60.0)
            seen_ahead = sees[out_nodes][:, expected_nodes.reshape(-1)].reshape(len(out_nodes), n_seats, 3).any(2).T & expected_ok[:, None]
            item_ok = np.ones((n_seats, len(out_nodes)), bool)
            for item_k, goal in enumerate(item_goals):                              # (an item only up or back within his way)
                is_up, back_in_s = (np.asarray(x_) for x_ in self._goal_state(goal, group))
                is_up = is_up[:n_seats] if len(is_up) >= n_seats else is_up
                back_in_s = back_in_s[:n_seats] if len(back_in_s) >= n_seats else back_in_s
                item_ok[:, len(order_map["out_pos"]) + item_k] = is_up.astype(bool) | (back_in_s <= my_s[:, len(order_map["out_pos"]) + item_k])
            score = np.where(~seen_ahead & item_ok & (my_s < 1e4), enemy_s - my_s, -1e9)
            n_slots = min(CMB_SLOT, len(out_pos))
            pick = np.argsort(-score, axis=1)[:, :n_slots]
            out_valid = (np.take_along_axis(score, pick, 1) > -1e8).astype(np.float32)
            first_row = CMB_T + CMB_C0[3]
            table.fill(first_row, out_pos[pick], out_nodes[pick], out_valid, "k_out")
            rows = slice(first_row, first_row + n_slots)
            numbers[:, rows, col["door"]] = (out_kind[pick] == 1) * out_valid
            numbers[:, rows, col["tele_in"]] = (out_kind[pick] == 3) * out_valid
            numbers[:, rows, col["pro_hold"]] = (out_kind[pick] == 2) * out_valid * 0.0
            first_cand = CMB_C0[3]
            self.cmb_crt[:, first_cand:first_cand + n_slots] = out_pos[pick]
            self.cmb_clk[:, first_cand:first_cand + n_slots] = expected[:, :1, :]
            self.cmb_cok[:, first_cand:first_cand + n_slots] = out_valid > 0
            self.cmb_citem[:, first_cand:first_cand + n_slots] = out_kind[pick] == 4
            for item_k, goal in enumerate(item_goals):                              # (an item's numbers as a target's)
                picked = pick == len(order_map["out_pos"]) + item_k
                if picked.any():
                    is_up, back_in_s = (np.asarray(x_) for x_ in self._goal_state(goal, group))
                    is_up = (is_up[:n_seats] if len(is_up) >= n_seats else is_up).astype(np.float32)
                    back_in_s = back_in_s[:n_seats] if len(back_in_s) >= n_seats else back_in_s
                    seat_idx, slot = np.nonzero(picked)
                    numbers[seat_idx, first_row + slot, col["item_up"]] = is_up[seat_idx]
                    numbers[seat_idx, first_row + slot, col["item_back"]] = np.minimum(back_in_s[seat_idx] / 30.0, 2.0)

    def _order_ways(self, table, route, expected):
        """(_order_feat) the row of his target's way (the shortest): its seconds, the least distance of the way's next CMB_PATH
        points to the brain's places for the enemy ahead, the share of those points the places see. The rows of the second and
        third ways (CMB_W rows in all) stay zeros: nothing fills them."""
        n_seats = self.n
        numbers, places, col, sees = table.numbers, table.places, table.col, table.sees
        my_node, expected_nodes, expected_ok = table.my_node, table.expected_nodes, table.expected_ok
        first_row = CMB_T + CMB_NEW
        goal = self._trip_goal(self.intent[:n_seats], my_node, who=np.arange(n_seats))
        route = self._ways_rows(route)                                  # (ENEMY_WAY: the hunting seats' rows; else the field itself)
        has_way = goal >= 0
        goal_row = np.maximum(goal, 0)
        has_way &= goal_row < len(route.T)
        goal_q = np.minimum(goal_row, len(route.T) - 1)
        way_s = np.where(has_way, route.T[goal_q, my_node], 1e9)
        next_node = route.walk if getattr(route, "walk", None) is not None else route.next
        step_on = lambda a_, gq=goal_q, nx=next_node: np.where(a_ >= 0, nx[gq, np.maximum(a_, 0)], -1)
        has_way &= way_s < 1e8
        node = my_node.copy()
        path = [node]
        for _ in range(CMB_PATH):
            node = step_on(node)
            path.append(node)
        path = np.stack(path, 1)                                        # [n, CMB_PATH + 1] (-1 past the goal)
        on_path = path >= 0
        path_pos = route.nodes[np.maximum(path, 0)]
        dist_min = np.where(on_path[..., None], np.linalg.norm(path_pos[:, :, None, :] - expected[:, None, :, :], axis=3), 1e9).min(1)    # [n, 3]
        way_valid = has_way.astype(np.float32)
        row = first_row
        numbers[:, row, col["k_way"]] = 1.0
        numbers[:, row, col["valid"]] = way_valid
        numbers[:, row, col["t_me"]] = np.clip(way_s / 10.0, 0.0, 2.0) * way_valid
        numbers[:, row, col["range"]] = np.clip(dist_min.min(1) / 1000.0, 0.0, 4.0) * way_valid * expected_ok
        for ahead, feature in enumerate(("sees_1", "sees_2", "sees_4")):
            seen_share = (sees[np.maximum(path, 0), expected_nodes[:, ahead, None]] & on_path).sum(1) / np.maximum(on_path.sum(1), 1)
            numbers[:, row, col[feature]] = seen_share * way_valid * expected_ok
        places[:, row] = path_pos[:, min(CMB_PATH, 8)]

    def _order_situation(self, situation, pos, ahead_ok, belief_ok, expected, expected_ok):
        """(_order_feat) the situation C [n, CMB_CTX]: contact, seconds since he saw the enemy, his stack and the enemy's as he
        knows it, whether he has the enemy's places ahead and a belief, the range and height to the expected place, his weapon."""
        n_seats = self.n
        since_seen = self.seen_t[:n_seats]
        situation[:, 0] = since_seen < CONTACT_S
        situation[:, 1] = np.minimum(since_seen / 10.0, 2.0)
        situation[:, 2] = self.hp[:n_seats] / 100.0
        situation[:, 3] = self.armor[:n_seats] / 100.0
        if getattr(self, "es_h", None) is not None:
            situation[:, 4] = self.es_h[:n_seats, 0] / 100.0
            situation[:, 5] = self.es_a[:n_seats, 0] / 100.0
        situation[:, 6], situation[:, 7] = ahead_ok, belief_ok
        situation[:, 8] = np.clip(np.linalg.norm(expected[:, 0] - pos, axis=1) / 1000.0, 0.0, 4.0) * expected_ok
        situation[:, 9] = np.clip((expected[:, 0, 2] - pos[:, 2]) / 200.0, -3.0, 3.0) * expected_ok
        weapon = self.weapon[:n_seats]
        situation[:, 10], situation[:, 11], situation[:, 12] = weapon == RL, weapon == LG, weapon == RG
        situation[:, 13] = ~np.isin(weapon, (RL, LG, RG))

    def keep_feat(self):
        """(1.4c; 1.7a) what the keep choice reads, per seat, after this frame (KEEP_FEAT columns): [his target's age (s),
        contact (the enemy seen or heard in the last CONTACT_S), his target, arrived (intent_arr), seconds since the arrival,
        seconds since he heard the enemy (a sound, a pickup, a pain sound), seconds since he was hit with the enemy out of view]"""
        n = self.n
        snd_ = np.minimum(np.minimum(self.ear_t[:n], self.snd_t[:n].min(1)), self.pain_t[:n])
        kf_ = np.stack([self.intent_t[:n], (self.seen_t[:n] < CONTACT_S), self.intent[:n], self.intent_arr[:n], self.arr_t[:n],
                        snd_, self.khit_t[:n]], 1).astype(np.float32)
        return kf_

    def intend(self, choice, who, way=None):
        """the intention head: read once a second per player (staggered), at once after a spawn; held in between.
        who = the players it applies to (the game-server plugin passes one). Returns who was read this frame.
        With a keep column (env.step; see KEEP_FEAT): in a second the coin gave to the keep choice, read at its keep readings
        (five a second) instead. way is not read."""
        n_seats = self.n
        self.int_tick += 1
        lock_reading = ((self.int_tick + np.arange(n_seats)) % INTENT_EVERY == 0)
        keep_col = getattr(self, "keep_in", None)            # the keep column: d + 2 c + 4 r, or -1 (the lock rule)
        if keep_col is not None and len(keep_col) >= n_seats:
            keep_bits = np.asarray(keep_col[:n_seats], np.int64)
            has_keep = keep_bits >= 0
            keep_decides, keep_coin, keep_reads = (
                has_keep & ((keep_bits & 1) > 0),
                has_keep & ((keep_bits & 2) > 0),
                has_keep & ((keep_bits & 4) > 0),
            )
            self.kown = np.where(lock_reading, keep_coin, self.kown[:n_seats]) & has_keep    # (the coin at his lock reading: the next second)
            fight_asked = has_keep & ((keep_bits & FG_ASK) > 0)
            fight_kind = np.where(fight_asked, (keep_bits // FG_KIND) % 4, 0)
            fight_cand = np.where(fight_asked, np.clip((keep_bits // FG_CAND) % 16, 0, FG_NC - 1), 0)
            fight_asked = fight_asked & self._fg_valid(fight_kind, fight_cand)
            self.kqown = np.zeros(n_seats, bool)
        else:
            keep_decides = keep_reads = np.zeros(n_seats, bool)
            self.kown = np.zeros(n_seats, bool)
            self.kqown = np.zeros(n_seats, bool)
        if keep_col is None or len(keep_col) < n_seats:
            fight_asked, fight_kind, fight_cand = np.zeros(n_seats, bool), np.zeros(n_seats, np.int64), np.zeros(n_seats, np.int64)
        # (a reading at once ends an arrival)
        self.intent_arr = self.intent_arr[:n_seats] & ~self.intent_new[:n_seats] & ~self.intent_gone[:n_seats] & (self.intent[:n_seats] > 0)
        keep_owns = self.kown
        keep_reading = who & keep_owns & (keep_reads | self.intent_new)     # the keep choice's readings: five a second in its seconds
        live = (who & ~keep_owns & (lock_reading | self.intent_new)) | keep_reading
        contact_on = CONTACT_FREE > 0 or self.contact_seat is not None
        if contact_on:                                       # (CONTACT_FREE) a contact begins: drawn once, a reading at once if it is free
            if self.ct_in is None or len(self.ct_in) != n_seats:
                self.ct_in, self.ct_free = np.zeros(n_seats, bool), np.zeros(n_seats, bool)
            in_contact = self.seen_t[:n_seats] < CONTACT_S
            contact_new = in_contact & ~self.ct_in
            free_share = CONTACT_FREE if self.contact_seat is None else self.contact_seat[:n_seats]
            self.ct_free = np.where(contact_new, self.ct_rng.random(n_seats) < free_share, self.ct_free & in_contact)
            self.ct_in = in_contact
            live = live | (who & contact_new & self.ct_free & ~keep_owns)   # (in the keep choice's seconds its own readings)
        choice = np.asarray(choice, np.int64)
        choice = np.where(choice >= HOLD_INTENT + self.hold_n, 0, choice)     # (a holding place: only one the map has)
        # the seats that may choose a big weapon they hold with its ammo (the others' such choice reads as "nothing")
        may_take_held = np.full(n_seats, True) if self.wown_seat is None else (self.wown_seat[:n_seats] > 0)
        weapon_own_counts = np.zeros(2)                      # (stats["weapon_own"]) his readings, those of a held weapon turned into "nothing"
        for weapon, label in ((RL, "RL"), (RG, "RG"), (LG, "LG")):
            has_full = self.has[:n_seats, weapon] & (self.ammo[:n_seats, weapon] >= WEAPON_PICK_AMMO[weapon]) & ~may_take_held
            turned_nothing = (choice == INTENTS.index(label)) & has_full
            weapon_own_counts[1] += float((turned_nothing & live).sum())
            choice = np.where(turned_nothing, 0, choice)
        weapon_own_counts[0] = float(live.sum())
        self.stats["weapon_own"] = self.stats.get("weapon_own", np.zeros(2)) + weapon_own_counts
        choice = np.where(fight_asked, EN_INTENT, choice)
        no_target = (self.intent == 0)
        # a choice holds (INTENT_HOLD)
        may = no_target | self.intent_done | (self.intent_t >= (INTENT_HOLD if self.hold_seat is None else self.hold_seat[:n_seats])) | self.intent_gone
        may = may | ((self.intent >= HOLD_INTENT) & (choice >= 1) & (choice < HOLD_INTENT))
        if contact_on:
            may = may | self.ct_free
        forced = no_target | self.intent_done | self.intent_gone | self.intent_new
        ended = no_target | (self.intent_done & ~self.intent_arr) | self.intent_gone | self.intent_new   # (an arrival is not an end)
        keep_own_choice = keep_reading & ~ended              # the keep choice: a seat's own decision at a reading not forced
        rule_may = may
        may = np.where(keep_own_choice, keep_decides, np.where(keep_reading, True, may))    # (its forced readings count, as the lock rule's)
        self.keep_live = keep_own_choice
        unforced = live & ~forced                                # (stats["keep"]) the readings not forced: who decided, what came of it
        held = unforced & ~may                                   # ... held (the rule's lock or his keep)
        differs = choice != self.intent
        contact_now = self.seen_t[:n_seats] < CONTACT_S
        heard = (self.snd_t[:n_seats].min(1) < 1.0) | (self.pain_t[:n_seats] < 1.0)
        keep_counts = self.stats.get("keep")
        if keep_counts is None or len(keep_counts) != 16:
            keep_counts = np.zeros(16)
        keep_counts += np.array([(unforced & ~keep_own_choice).sum(), (unforced & ~keep_own_choice & ~rule_may).sum(),
                                 (unforced & ~keep_own_choice & ~rule_may & differs).sum(), keep_own_choice.sum(), (keep_own_choice & may).sum(),
                                 (keep_own_choice & may & differs).sum(), (keep_own_choice & ~may & differs).sum(),
                                 (keep_own_choice & contact_now).sum(), (keep_own_choice & contact_now & may).sum(), (live & forced).sum(),
                                 (held & ~contact_now & heard).sum(), (held & ~contact_now & heard & differs).sum(),
                                 (held & ~contact_now & ~heard).sum(), (held & ~contact_now & ~heard & differs).sum(),
                                 (unforced & may & ~contact_now & heard & differs).sum(), (unforced & ~contact_now & heard).sum()], np.float64)
        self.stats["keep"] = keep_counts
        if keep_reading.any() or "keep2" in self.stats:      # (stats["keep2"]) the keep choice's seconds and readings
            keep2_counts = self.stats.get("keep2")
            if keep2_counts is None or len(keep2_counts) != 14:
                keep2_counts = np.zeros(14)
            keep_may = keep_own_choice & keep_decides
            keep2_counts += np.array([(who & self.kown).sum(), keep_reading.sum(), (keep_reading & ended).sum(), keep_own_choice.sum(),
                                      keep_may.sum(), (keep_may & differs).sum(), (keep_own_choice & self.intent_arr).sum(),
                                      (keep_may & self.intent_arr).sum(), (keep_own_choice & contact_now).sum(), (keep_may & contact_now).sum(),
                                      (keep_own_choice & ~contact_now & heard).sum(), (keep_may & ~contact_now & heard).sum(),
                                      (keep_own_choice & ~contact_now & ~heard).sum(), (keep_may & ~contact_now & ~heard).sum()], np.float64)
            self.stats["keep2"] = keep2_counts
        # (tools/run/branch_hook.py: a measurement) a seat's target forced while its entry is 0 or more: read at once and held;
        # not there: nothing changes
        forced_intent = getattr(self, "force_intent", None)
        if forced_intent is not None:
            forced_seats = who & (np.asarray(forced_intent[:n_seats]) >= 0)
            choice = np.where(forced_seats, np.asarray(forced_intent[:n_seats], np.int64), choice)
            live, may = live | forced_seats, may | forced_seats
        live = live & may
        changed = live & (choice != self.intent)
        fight_kind_next = np.where(fight_asked, fight_kind + 1, 0)
        changed = changed | (live & ((fight_kind_next != self.fgt_k[:n_seats]) | (fight_asked & (fight_cand != self.fgt_c[:n_seats]))))
        # a forced reading of the keep choice that drew the same target: a new choice of it (the lock rule keeps "reached")
        same_again = keep_reading & ended & live & ~changed & (self.intent > 0)
        if contact_on and "contact" in self.stats:
            self.stats["contact"] += (float(contact_new.sum()), float((contact_new & self.ct_free).sum()), float((live & self.ct_free).sum()),
                                      float((changed & self.ct_free).sum()), float((changed & self.ct_free & (choice == EN_INTENT)).sum()))
        self.intent = np.where(live, choice, self.intent)
        self.intent_t = np.where(changed, 0.0, self.intent_t + DT * who).astype(np.float32)
        self.intent_new = np.where(live, False, self.intent_new)
        self.intent_done = np.where(changed | (same_again & ~self.intent_gone), False, self.intent_done)
        self.intent_arr = self.intent_arr & ~changed & ~same_again
        self.arr_t = np.where(self.intent_arr, self.arr_t[:n_seats] + DT, 0.0).astype(np.float32)
        self.intent_live, self.intent_changed = live, changed
        self._fg_apply(live, changed, fight_asked, fight_kind, fight_cand)
        return live

    def head_events(self):
        """(HEAD_EVENTS, off: the events were never counted) [players, N_HEAD_EVENTS] float32 zeros: what the checks' player
        asks for at a head's tick"""
        return np.zeros((self.n, N_HEAD_EVENTS), np.float32)

    def _hold_at(self, ii, k):
        """for players ii with the intentions k: his intention is a holding place and he stands at it (TARGETS)"""
        j = np.asarray(k) - HOLD_INTENT
        if not self.hold_n:
            return np.zeros(len(j), bool)
        d = self.state[ii, :3] - self.hold_pos[_clip(j, 0, self.hold_n - 1)]
        at_ = (j >= 0) & (j < self.hold_n) & (np.hypot(d[:, 0], d[:, 1]) < HOLD_R) & (np.abs(d[:, 2]) < HOLD_Z)
        return at_

    def _weapon_teach(self):
        """the fifth teacher label: the weapon key a plain player would press (see W_RULE_RL)"""
        who = (self.script == 0) & (self.hp > 0) & (self.seen_t < 1.5) & (self.run_k < 0)
        k_ = self.kind[np.arange(self.n) // (self._others_arr().shape[1] + 1)]
        who &= (k_ == NORMAL) | ((k_ == DRILL) & self.drill_mix[np.arange(self.n) // (self._others_arr().shape[1] + 1)])
        ii = np.nonzero(who)[0]
        if not len(ii):
            return
        d = _norm(self.known[ii] - self.state[ii, :3], axis=1)
        ok = self.has[ii] & (self.ammo[ii] > 0)
        want = np.full(len(ii), MG, np.int64)
        want = np.where(ok[:, LG] & (d < W_RULE_LG), LG, want)
        want = np.where(ok[:, RG] & (d > W_RULE_RG), RG, want)
        hold = self.weapon[ii]                               # the overlap: either of the two is fine where both reach
        fine = ((want == RG) & (hold == LG) & ok[:, LG] & (d < W_RULE_LG)) | ((want == LG) & (hold == RG) & ok[:, RG] & (d > W_RULE_RG_OK))
        want = np.where(fine, hold, want)
        want = np.where(ok[:, RL] & (d > W_RULE_RL[0]) & (d < W_RULE_RL[1]), RL, want)
        if self.w_table is not None:                         # the pros' table in place of the distances above
            big_ = np.array([RL, RG, LG])
            pr = np.where(ok[:, big_], self.w_table[_clip((d / 100.0).astype(np.int64), 0, len(self.w_table) - 1)], -1.0)
            best = pr.argmax(1)
            want = np.where(pr.max(1) >= 0, big_[best], MG)
            mine = (hold[:, None] == big_[None, :])
            p_mine = np.where(mine.any(1), (pr * mine).sum(1), -1.0)
            want = np.where((p_mine >= 0) & (p_mine >= pr.max(1) - PRO_WEAPON_TIE), hold, want)
        sw = STYLE_W[self.style[ii]]                         # his preferred weapon whenever he has it, at any distance
        want = np.where((sw >= 0) & ok[np.arange(len(ii)), np.maximum(sw, 0)], sw, want)
        want = np.where(ok[np.arange(len(ii)), want], want, self.weapon[ii])      # (no machine-gun ammo: keep what he holds)
        cur = self.weapon[ii]
        lab_ = np.where(want == cur, 0, want + 1)
        self.teach[ii, 4] = lab_
        self.stats["wrule_frames"] += len(ii)
        self.stats["wrule_agree"] += int((want == cur).sum())

    # ---------------------------------------------------------------- the pros' spawn openings (OPENINGS)
    def _open_init(self, bsp):
        """(OPENINGS) per spawn point of the map: the first pickup the opening names and the order of the second ones
        (open_first, open_rank by intention; open_kind 1), or the general rule (open_kind 0); per player the books of his
        life: the spawn point (-1: none), the step he is at (0 the first pickup, 1 the second, 2 over)"""
        n_seats, n_spawns, n_targets = self.n, len(self.spawns), HOLD_INTENT
        self.op_sp = np.full(n_seats, -1, np.int64)
        self.op_st = np.full(n_seats, 2, np.int64)
        self.op_lt = np.full(n_seats, 1e9, np.float32)            # his life's clock at the last look (a new life: it has not gone on)
        self.op_av = np.zeros(n_seats, np.int64)  # the avoid rule in this life: 0 not, 1 changed the second pickup, 2 left none
        self.op_big = np.zeros(n_seats, bool)                     # a big pickup in this life (the counter's)
        self.op_lab = np.zeros(n_seats, np.int64)                 # the opening's label of this frame (0: it names nothing)
        self.stats["open"] = np.zeros(len(OPEN_COLS))
        self.open_first = np.zeros(n_spawns, np.int64)
        self.open_rank = np.full((n_spawns, n_targets), 99, np.int64)
        self.open_kind = np.zeros(n_spawns, np.int64)
        self.open_info = [None] * n_spawns                         # (for the reader: the pros' name of the spawn point, lives, the steps)
        file_path = os.path.join(OPEN_DIR, os.path.splitext(os.path.basename(bsp))[0].lower() + ".json")
        if self.route is None or not os.path.exists(file_path):
            return
        with open(file_path, encoding="utf-8") as file:
            openings = json.load(file)
        intent_of = {}                                          # the file's item -> his intention, by its place (0: none he can name)
        for item_name, item_place in (openings.get("items") or {}).items():
            dists = [float(_norm(self.item_pos[it_] - np.array(item_place, np.float32))) for it_ in self.route_item]
            if dists and min(dists) < OPEN_ITEM_R and self.route_goal[int(np.argmin(dists))] in INTENTS[1:EN_INTENT]:
                intent_of[item_name] = INTENTS.index(self.route_goal[int(np.argmin(dists))])
        best_start = {}
        for start in openings.get("spawns") or []:                   # the pros' start -> the map's spawn point (the nearest start wins it)
            start_bsp = start.get("bsp")
            if not start_bsp or float(start_bsp.get("distance", 1e9)) > OPEN_SPAWN_R:
                continue
            spawn_dist = _norm(self.spawns - np.array(start_bsp["pos"], np.float32)[None, :], axis=1)
            spawn = int(spawn_dist.argmin())
            if spawn_dist[spawn] < OPEN_AT and (spawn not in best_start or float(start_bsp["distance"]) < float(best_start[spawn]["bsp"]["distance"])):
                best_start[spawn] = start
        for spawn, start in best_start.items():
            lives_of = {}                                           # (first,) and (first, second) as he can name them -> lives

            def walk(node, pre):
                intent_k = intent_of.get(node["items"][-1], 0)
                seq = pre
                if intent_k and intent_k not in pre:
                    seq = pre + (intent_k,)
                    lives_of[seq] = lives_of.get(seq, 0) + int(node["lives"])
                if len(seq) < 2:
                    for child in node.get("then") or []:
                        walk(child, seq)

            for opening in start.get("openings") or []:
                walk(opening, ())
            lives = int(start.get("lives", 0))
            firsts = sorted([(v_, q_[0]) for q_, v_ in lives_of.items() if len(q_) == 1], reverse=True)
            self.open_info[spawn] = dict(name=start.get("name"), lives=lives, kind=0, first=None, seconds=[])
            if lives < OPEN_MIN_LIVES or not firsts or firsts[0][0] < OPEN_MIN_SHARE * lives:
                continue
            first = firsts[0][1]
            order = [q_[1] for v_, q_ in sorted([(v_, q_) for q_, v_ in lives_of.items() if len(q_) == 2 and q_[0] == first], reverse=True)]
            order += [c_ for v_, c_ in firsts[1:]]           # then the spawn's other openings: their first pickups,
            # ... and their second ones
            order += [q_[1] for v_, q_ in sorted([(v_, q_) for q_, v_ in lives_of.items() if len(q_) == 2 and q_[0] != first], reverse=True)]
            named = [first]
            for intent_k in order:
                if intent_k not in named:
                    self.open_rank[spawn, intent_k] = len(named) - 1
                    named.append(intent_k)
            self.open_first[spawn], self.open_kind[spawn] = first, 1
            self.open_info[spawn].update(
                kind=1, first=INTENTS[first], seconds=[INTENTS[c_] for c_ in named[1:]], share=round(firsts[0][0] / max(1, lives), 3)
            )

    def _open_step(self, human):
        """(OPENINGS) the opening's label of this frame, in place of the rule's where it names something (see OPENINGS)"""
        n_seats, route = self.n, self.route
        self.op_lab = np.zeros(n_seats, np.int64)
        secs_to_goal = getattr(self, "rule_tn", None)
        if route is None or secs_to_goal is None:
            return
        seats = np.arange(n_seats)
        counts = self.stats["open"]
        counted = self._counted(seats)                               # (the counters: his seats, as the jump counters')
        group = seats // (self._others_arr().shape[1] + 1)
        # (the round clock under 1e8: not a process's frame before its first round)
        in_play = human & (self.kind[group] == NORMAL) & (self.run_k < 0) & (self.hp > 0) & (self.round_t[group] < 1e8)
        new_life = self.life_t <= self.op_lt                     # a new life: his clock has not gone on (a life's clock goes on every
        #                                                      frame; after a respawn it is a frame old again, as it may have been)
        self.op_lt = self.life_t.copy()
        if new_life.any():
            new_seats = np.nonzero(new_life)[0]
            spawn_dist = _norm(self.spawns[None, :, :] - self.state[new_seats, None, :3], axis=2)
            spawn = spawn_dist.argmin(1)
            at_spawn = (spawn_dist[np.arange(len(new_seats)), spawn] < OPEN_AT) & in_play[new_seats]
            self.op_sp[new_seats] = np.where(at_spawn, spawn, -1)
            self.op_st[new_seats] = np.where(at_spawn, 0, 2)
            self.op_av[new_seats], self.op_big[new_seats] = 0, False
            counts[0:3] += (
                float((in_play & counted)[new_seats].sum()),
                float((at_spawn & counted[new_seats] & (self.open_kind[spawn] == 1)).sum()),
                float((at_spawn & counted[new_seats] & (self.open_kind[spawn] == 0)).sum()),
            )
        n_targets = HOLD_INTENT
        # per intention he can name: the rule's seconds of way to the nearest one the rule could name, whether there is one,
        # whether he has taken it in this life (or owns the weapon), whether he believes the enemy near it; taken_here: taken
        # from its place in this life (the counters')
        secs = np.full((n_seats, n_targets), 1e9, np.float32)
        valid = np.zeros((n_seats, n_targets), bool)
        taken = np.zeros((n_seats, n_targets), bool)
        enemy_near = np.zeros((n_seats, n_targets), bool)
        taken_here = np.zeros((n_seats, n_targets), bool)
        belief, belief_ok = self._bel_src("open", np.nonzero(in_play)[0])   # (the brain's place for a life on it)
        for goal, label in enumerate(self.route_goal):
            intent_k = INTENTS.index(label)
            item = self.route_item[goal]
            goal_s = secs_to_goal[goal]
            is_up, back_in_s = self._goal_state(goal, group)
            # (since he took it: less than his life; the clock stops at 99)
            took = (self.v02_took[:, item] < self.life_t) & (self.v02_took[:, item] < 90.0)
            if label in ("RL", "RG", "LG"):
                weapon = WEAPONS.index(label.lower())
                can_name = is_up & ~self.has[:, weapon] & (goal_s < 1e8)
                taken[:, intent_k] |= self.has[:, weapon]
            else:
                can_name = (is_up | (back_in_s < goal_s + 3.0)) & (goal_s < 1e8)
                taken[:, intent_k] |= took
            taken_here[:, intent_k] |= took
            better = can_name & (goal_s < secs[:, intent_k])
            if belief is not None and belief_ok is not None and len(belief) == n_seats:
                enemy_near[:, intent_k] = np.where(
                    better,
                    np.asarray(belief_ok, bool) & (_norm(belief - self.item_pos[item][None, :], axis=1) < OPEN_AVOID),
                    enemy_near[:, intent_k],
                )
            secs[:, intent_k] = np.where(better, goal_s, secs[:, intent_k])
            valid[:, intent_k] |= can_name
        first_big = in_play & ~self.op_big & taken_here.any(1)                   # the first big pickup of a life: its seconds
        counts[9:11] += (float(self.life_t[first_big & counted].sum()), float((first_big & counted).sum()))
        self.op_big |= first_big
        in_opening = in_play & (self.op_sp >= 0) & (self.op_st < 2) & (self.life_t < OPEN_SECS)
        if not in_opening.any():
            return
        spawn_pt = np.maximum(self.op_sp, 0)
        pros_known = self.open_kind[spawn_pt] == 1
        first = self.open_first[spawn_pt]
        weapon_ks = [INTENTS.index(x_) for x_ in ("RL", "RG", "LG")]
        stack_ks = [INTENTS.index(x_) for x_ in ("MH", "RA", "YA", "YA2")]
        weapon_s = np.where(valid[:, weapon_ks], secs[:, weapon_ks], 1e9)
        on_first = in_opening & (self.op_st == 0)
        got_first = np.where(pros_known, taken[seats, first], taken[:, weapon_ks].any(1))
        can_first = np.where(pros_known, valid[seats, first], valid[:, weapon_ks].any(1))
        counts[7] += float((on_first & counted & np.where(pros_known, taken_here[seats, first], taken_here[:, weapon_ks].any(1))).sum())
        first_label = np.where(pros_known, first, np.array(weapon_ks)[weapon_s.argmin(1)])
        self.op_st = np.where(on_first & (got_first | ~can_first), 1, self.op_st)
        on_first = on_first & ~got_first & can_first
        on_second = in_opening & (self.op_st == 1)
        # the second pickups and their order: the pros' list, or (the general rule) the armors and the mega, the nearest first
        second_cands = np.where(pros_known[:, None], self.open_rank[spawn_pt] < 99, np.isin(np.arange(n_targets), stack_ks)[None, :])
        rank = np.where(pros_known[:, None], self.open_rank[spawn_pt].astype(np.float32), secs)
        got_second = on_second & (second_cands & taken).any(1)
        counts[8] += float((got_second & counted & (second_cands & taken_here).any(1)).sum())
        self.op_st = np.where(got_second, 2, self.op_st)
        on_second = on_second & ~got_second
        plain = second_cands & valid & ~taken
        free = plain & ~enemy_near
        nearest_plain, nearest_free = np.where(plain, rank, 2e9).argmin(1), np.where(free, rank, 2e9).argmin(1)
        avoid_changed = on_second & plain.any(1) & (~free.any(1) | (nearest_plain != nearest_free))  # the avoid rule changed what it names
        counts[3] += float((avoid_changed & counted & (self.op_av == 0)).sum())
        counts[4] += float((avoid_changed & counted & ~free.any(1) & (self.op_av < 2)).sum())
        self.op_av = np.where(avoid_changed, np.maximum(self.op_av, np.where(free.any(1), 1, 2)), self.op_av)
        label_now = np.where(on_first, first_label, np.where(on_second & free.any(1), nearest_free, 0))
        self.op_lab = label_now.astype(np.int64)
        self.intent_teach = np.where(self.op_lab > 0, self.op_lab, self.intent_teach)
        if OPEN_SILENT:                                      # (the avoid rule left none: nothing is taught on this frame)
            self.intent_teach = np.where(on_second & plain.any(1) & ~free.any(1), -1, self.intent_teach)

    def _setup_targets_and_instructions(self, su):
        """The head's target (the intention, its trip and its pay), the keep choice and its signals, the order's kinds and
        candidates, the fight options, the near-miss budget, the instructions, their candidates and their drills.
        Reads from the set-up's record: n_matches, seed
        Sets on the game: arr_t, cmb_c, cmb_citem, cmb_clk, cmb_cok, cmb_crt, cmb_fitem, cmb_flk, cmb_frt, cmb_k, cmb_live, cmb_lk,
            cmb_lok, cmb_ok, cmb_over, cmb_rt, contest_it, contest_t, fg_F, fg_score, fgt_c, fgt_k, fgt_live, fgt_pass, force_instr,
            force_quiet, ins_b0, ins_b0k, ins_bind_a, ins_bind_n, ins_chunk_t, ins_co, ins_cog, ins_cok, ins_cp, ins_cpk, ins_cspawn,
            ins_ctg, ins_cur, ins_cwh, ins_dead_t, ins_drill, ins_drill_arm, ins_drill_t, ins_drill_w, ins_dtick, ins_dw, ins_gap,
            ins_heard_t, ins_in, ins_noise, ins_norow, ins_o, ins_ook, ins_p, ins_pain_p, ins_pok, ins_q, ins_rng, ins_rt, ins_rt_ok,
            ins_s0, ins_s00, ins_sok, ins_spfire, ins_spk, ins_spn, ins_st, ins_t, ins_tg, ins_unseen, ins_v, ins_vis_t, ins_w,
            ins_wake_f, ins_when, ins_when0, int_tick, intent, intent_arr, intent_best, intent_changed, intent_done, intent_ins,
            intent_live, intent_new, intent_paid, intent_phi, intent_phi0, intent_seek, intent_t, intent_teach, item_loss, item_seek,
            keep_in, keep_live, khit_t, kown, kqown, ks_b0, ks_b0k, ks_out, ks_s0, ks_s0k, ks_tick, last_spawn, nm_bud, nm_pay, out_qt,
            route_item, seek_phi"""
        self.intent_paid = np.zeros(self.n, np.float32)     # what the current trip has paid (taken back if abandoned)
        self.intent_teach = np.zeros(self.n, np.int64)      # what a simple rule would go for (the intention head's teacher)
        self.item_seek = 0.0                                # reward per second of travel gained toward the nearest big item
        self.seek_phi = np.full(self.n, 15.0, np.float32)   # he could use and that is lying there (see step)
        self.route_item = []
        self.intent = np.zeros(self.n, np.int64)            # the intention (see INTENTS)
        self.intent_t = np.zeros(self.n, np.float32)        # seconds since chosen
        self.intent_phi = np.zeros(self.n, np.float32)      # seconds of the way left, last frame
        self.intent_best = np.zeros(self.n, np.float32)     # ... and the least it has been on this trip (only new ground pays)
        self.contest_it = np.full(su.n_matches, -1, np.int64)  # CONTEST_P: the item this round began as a race for, and the seconds
        self.contest_t = np.full(su.n_matches, -1.0, np.float32)   # left in which taking it is counted (statistics only)
        self.intent_phi0 = np.ones(self.n, np.float32)      # ... and when the choice was made (the whole way)
        self.intent_live = np.zeros(self.n, bool)           # the head was read this frame
        self.intent_changed = np.zeros(self.n, bool)
        self.intent_new = np.ones(self.n, bool)             # just spawned: read the head at once
        self.intent_done = np.zeros(self.n, bool)           # the chosen item was taken since the choice
        self.keep_in = None                                 # the keep column of this frame (None: the lock rule)
        self.keep_live = np.zeros(self.n, bool)             # the readings his keep choice decided
        self.kown = np.zeros(self.n, bool)                  # this second of his readings is the keep choice's (the coin at his last lock reading)
        self.kqown = np.zeros(self.n, bool)                 # ... and its quiet readings the quiet layer's (the quiet coin there)
        self.ks_b0 = np.zeros((self.n, 3), np.float32)      # his belief of the enemy's place when the target was chosen,
        self.ks_b0k = np.zeros(self.n, bool)                # whether he had one, his believed stack of the enemy then and whether he had one,
        self.ks_s0 = np.zeros(self.n, np.float32)           # the signals made at the last head's tick (held between ticks)
        self.ks_s0k = np.zeros(self.n, bool)
        self.ks_out = np.zeros((self.n, KSIG), np.float32)
        self.ks_tick = 0
        self.intent_arr = np.zeros(self.n, bool)            # his target is arrived, not ended: the enemy hunted in view, the holding place stood at
        self.arr_t = np.zeros(self.n, np.float32)           # seconds since the arrival
        self.khit_t = np.full(self.n, 99.0, np.float32)     # seconds since he was hit with the enemy out of his view
        self.out_qt = np.zeros(self.n, np.float32)          # (OUT_LIVE) seconds since he saw the enemy or damage went between them
        self.cmb_k = np.zeros(self.n, np.int64)             # the kind of order he follows (0: the target as chosen)
        self.cmb_c = np.zeros(self.n, np.int64)             # ... its candidate
        self.cmb_live = np.zeros(self.n, bool)              # ... the readings the order was asked at and counted
        self.cmb_over = np.zeros(self.n, bool)              # ... and those where an order of a new kind took the drawn target's place
        self.cmb_crt = np.zeros((self.n, CMB_NEW, 3), np.float32)   # ... the new kinds' candidates of the last order_feat(): where to go,
        self.cmb_clk = np.zeros((self.n, CMB_NEW, 3), np.float32)   # where to look, valid, an item
        self.cmb_cok = np.zeros((self.n, CMB_NEW), bool)
        self.cmb_citem = np.zeros((self.n, CMB_NEW), bool)
        self.cmb_frt = np.zeros((self.n, 3), np.float32)    # ... the order's kept points (spam, break off)
        self.cmb_flk = np.zeros((self.n, 3), np.float32)
        self.cmb_fitem = np.zeros(self.n, bool)
        self.cmb_rt = np.zeros((self.n, 3), np.float32)     # ... its point for his way, and whether there is one
        self.cmb_ok = np.zeros(self.n, bool)
        self.cmb_lk = np.zeros((self.n, 3), np.float32)     # ... its point for his look, and whether it gives one
        self.cmb_lok = np.zeros(self.n, bool)
        self.fgt_k = np.zeros(self.n, np.int64)             # the fight option he is on: 0 none, 1 at him, 2 cut off, 3 an angle, 4 back off
        self.fgt_c = np.zeros(self.n, np.int64)             # ... its candidate
        self.fgt_pass = np.zeros(self.n, bool)              # ... the enemy (the truth) passed its place since the trip began (cut off, an angle)
        self.fgt_live = np.zeros(self.n, bool)              # ... the readings a fight option was asked at and applied
        self.fg_F = None                                    # ... the last fight_feat(): the candidates' places for the readings
        self.fg_score = np.zeros((self.n, 4), np.float32)   # ... the fight network's four scores (the trainer's, a plugin's), for the hands' inputs
        self.nm_pay = np.zeros(self.n, np.float64)          # (NEAR_MISS) this frame's near-miss pay
        self.nm_bud = np.ones(self.n, np.float64)           # ... each shooter's budget (one full near miss a second)
        # ... counters stats["near_miss"] (his counted seats as shooters): bursts near an enemy that dealt him nothing, near misses paid, their f
        #     summed, the pay summed, f lost to the cap, his projectiles burst
        self.ins_v = np.zeros(self.n, np.int64)             # the verb of the instruction he is under (0: none)
        self.ins_tg = np.full(self.n, -1, np.int64)         # ... its place as a target of INTENTS (-1: a point only, or none)
        self.ins_p = np.zeros((self.n, 3), np.float32)      # ... its place as a point of the map, and whether one is given
        self.ins_pok = np.zeros(self.n, bool)
        self.ins_o = np.zeros((self.n, 3), np.float32)      # ... its point to watch or shoot, and whether one is given
        self.ins_ook = np.zeros(self.n, bool)
        self.ins_w = np.full(self.n, -1, np.int64)          # ... the weapon asked for (-1: none)
        self.ins_when = np.full(self.n, -1.0, np.float32)   # ... seconds until the enemy is expected at the point (under 0: not known), counted down
        self.ins_when0 = np.full(self.n, -1.0, np.float32)  # ... the same as it was given first
        self.ins_t = np.zeros(self.n, np.float32)           # ... seconds he has been on it
        self.ins_st = np.zeros(self.n, np.int64)            # ... its state (INS_ON_WAY ...)
        self.ins_in = np.zeros(self.n, bool)                # ... he has been in place since it was given
        self.ins_cur = np.full(self.n, -1, np.int64)        # ... the candidates' row it was chosen as (-1: none, or given without a row)
        self.ins_b0 = np.zeros((self.n, 3), np.float32)     # ... where he believed the enemy when it was given, and whether he believed a place
        self.ins_b0k = np.zeros(self.n, bool)
        self.ins_cok = np.zeros((self.n, INS_C), bool)      # the candidates of the last instr_feat(): valid,
        self.ins_ctg = np.full((self.n, INS_C), -1, np.int64)       # the target of INTENTS (-1: none),
        self.ins_cp = np.zeros((self.n, INS_C, 3), np.float32)      # the place and whether there is one,
        self.ins_cpk = np.zeros((self.n, INS_C), bool)
        self.ins_co = np.zeros((self.n, INS_C, 3), np.float32)      # the point and whether there is one,
        self.ins_cog = np.zeros((self.n, INS_C), bool)
        self.ins_cwh = np.full((self.n, INS_C), -1.0, np.float32)   # the seconds until the enemy is expected at the point (under 0: not known)
        self.force_instr = np.full((self.n, 2), -1, np.int64)       # (row, weapon) a seat is held to (-1: not forced): a frozen moment's branch, a drill
        self.force_quiet = np.full(self.n, -1, np.int64)    # ... and the quiet field it is held to (-1: not forced)
        self.ins_q = np.zeros(self.n, np.int64)             # the instruction asks quiet
        self.ins_cspawn = np.full((self.n, INS_C), -1, np.int64)    # the candidates' spawn point (env.spawns' number; -1: the row is not about one)
        self.ins_spk = np.full(self.n, -1, np.int64)        # the spawn point of the instruction he is under (-1: none)
        self.ins_dead_t = np.full(self.n, 99.0, np.float32) # seconds since his enemy last died (99: not yet, or long ago)
        self.ins_dw = np.zeros(self.n, bool)                # ... the enemy was waiting to respawn at the last frame
        self.ins_heard_t = np.full(self.n, 99.0, np.float32)        # seconds since HE last heard the enemy (not seen: placed by a sound)
        self.ins_noise = np.full(self.n, 99.0, np.float32)  # seconds since he last made a footstep or a jump (the heard events; a readout)
        self.ins_s0 = np.zeros(self.n, np.float32)          # (the wake) the most he has believed the enemy's stack to be since the last wake (or since the instruction was given)
        self.ins_s00 = np.zeros(self.n, np.float32)         # ... his belief of it when the instruction was given
        self.ins_sok = np.zeros(self.n, bool)               # ... he has had a belief of it since then
        self.ins_wake_f = np.full(self.n, 9999, np.int64)   # ... frames since the last wake
        self.ins_norow = np.zeros(3, np.float64)            # the readings counted: living network seats, with no valid real row, on a map without tables
        self.ins_bind_a = np.full(self.n, -1, np.int64)     # the weapon key's action the instruction set this frame (-1: his own)
        self.ins_bind_n = np.zeros(4, np.float64)           # ... this frame's counts (stats["ins_bind"])
        self.intent_ins = np.zeros(self.n, bool)            # his target was set by an instruction at the last intend()
        self.ins_pain_p = np.full(self.n, 99.0, np.float32) # ... the pain sound's clock at the last frame (a clock that went back: a pain sound heard)
        self.ins_chunk_t = np.full(self.n, 99.0, np.float32)        # (the pattern's moments) seconds since his last chunk hit on the living enemy
        self.ins_vis_t = np.zeros(self.n, np.float32)       # ... seconds the enemy has been in his view without a break (0: not in it)
        self.ins_gap = np.zeros(self.n, np.float32)         # ... the seconds he was out of it before that
        self.ins_unseen = np.zeros(self.n, np.float32)      # ... seconds the enemy has been out of his view
        self.last_spawn = np.full(self.n, -1, np.int64)     # the spawn point (env.spawns' number) he last started from
        self.ins_spn = None                                 # the spawn points' walking points, and from which points each is seen within reach
        self.ins_spfire = None
        self.ins_drill = np.zeros(self.n, bool)             # (DRILL_INS_P) the seat is in a drill: its instruction is the script's, not the head's
        self.ins_drill_t = np.zeros(self.n, np.float32)     # ... seconds of it left
        self.ins_drill_arm = np.zeros(self.n, bool)         # ... drawn for one, waiting for a verb it can be given
        self.ins_drill_w = np.zeros(self.n, np.float32)     # ... seconds it still waits
        self.ins_rt = np.zeros(self.M, np.float32)          # ... each match's clock at the last frame (a clock that went back: a start)
        self.ins_rt_ok = False
        self.ins_dtick = 0
        self.ins_rng = np.random.default_rng(int(su.seed) + 772101)    # the drills' own stream
        self.int_tick = 0
        self.intent_seek = 0.0                              # reward per second of the chosen way gained
        self.item_loss = 0.5                                # an enemy's mega or red costs this share of its pickup reward

    def _setup_holding_places(self, su):
        """The map's holding places (the pros' file) as targets and route goals, and the map's numbers for the order (the order
        maps' file).
        Reads from the set-up's record: bsp
        Sets on the game: bsp_path, hold_feat, hold_g0, hold_n, hold_node, hold_pos, hold_tg, intent_gi, nr_tg, om"""
        # the map's holding places (sim/pro_holds/<map>.json, tools/pro_holds.py), in the file's order: the holding places' group
        self.hold_pos = np.zeros((0, 3), np.float32)        # where: a point of the walking map
        self.hold_feat = np.zeros((0, 2), np.float32)       # ... the pros' share of holds there / 10, how a pro standing there fares / 0.3
        self.hold_node = np.zeros(0, np.int64)              # ... its point of the walking map (the way to it, as an input)
        self.hold_n, self.hold_g0, self.hold_tg = 0, -1, [] # how many are targets, their first row among the route goals, and as goals of his legs' network
        holds_path = os.path.join(_paths.SIM, "pro_holds", os.path.splitext(os.path.basename(su.bsp))[0].lower() + ".json")
        if os.path.exists(holds_path):
            with open(holds_path, encoding="utf-8") as holds_file:
                places = (json.load(holds_file).get("places") or [])[:HOLD_SLOTS]
            if places:
                self.hold_pos = np.array([p_["pos"] for p_ in places], np.float32).reshape(-1, 3)
                self.hold_feat = np.array(
                    [
                        [
                            min(1.0, max(0.0, float(p_.get("share") or 0.0) / 10.0)),
                            min(1.0, max(-1.0, float(p_.get("outcome_over_expected") or 0.0) / 0.3)),
                        ]
                        for p_ in places
                    ],
                    np.float32,
                )
                if self.route is not None:
                    self.hold_node = np.asarray(self.route.locate(self.hold_pos), np.int64)
                    self.hold_g0 = self.route.add_goals(self.hold_pos)
                    assert self.hold_g0 == len(self.route_item)
                    self.hold_n = len(self.hold_pos)
                    for hold in range(self.hold_n):
                        self.intent_gi[HOLD_INTENT + hold] = self.hold_g0 + hold
                    self.hold_tg = [[float(x_) for x_ in p_] for p_ in self.hold_pos]
        self.nr_tg = []                                     # the nearby candidates' places as goals of his legs' network
        self.bsp_path = su.bsp                              # (item_race finds the map's walking table by it)
        self.om = None                                      # the map's numbers for the order (tools/order_maps.py)
        if self.route is not None:                          # (the walking seconds between points, the order's and the fight options' places)
            maps_path = os.path.join(_paths.SIM, "order_maps", os.path.splitext(os.path.basename(su.bsp))[0].lower() + ".npz")
            if os.path.exists(maps_path):
                maps = np.load(maps_path)
                n_nodes = len(self.route.nodes)
                if len(maps["nodes"]) == n_nodes and np.allclose(maps["nodes"], self.route.nodes):
                    self.om = dict(
                        vis=np.unpackbits(maps["vis"], axis=1)[:, :n_nodes].astype(bool),
                        walk=maps["walk_t"].astype(np.float32),
                        spam_pos=maps["spam_pos"],
                        spam_node=maps["spam_node"],
                        spam_kind=maps["spam_kind"],
                        spam_corr=maps["spam_corridor"],
                        spam_width=maps["spam_width"],
                        spam_pro=maps["spam_pro_w"],
                        spam_fire=np.unpackbits(maps["spam_fire"], axis=1)[:, :n_nodes].astype(bool),
                        out_pos=maps["out_pos"],
                        out_node=maps["out_node"],
                        out_kind=maps["out_kind"],
                        tele_in=maps["tele_in_node"],
                        tele_out=maps["tele_out_node"],
                    )
                else:
                    print("COMBAT: {} was made for another walking map: no order's candidates on it".format(maps_path), flush=True)

    def _step_target(self, rec):
        """His target: the intention's rule (and where it keeps silent), the openings, the head's reading of the target (intend),
        the order's points, and their counters.
        Reads from the step's record: act, n_seats, seat_ids
        Hands on: in_run, intent_before, intent_done_before, policy, seat_kind
        Changes on the game: aux_take, intent_live, intent_teach, stats, way_trips"""
        rec.policy = self.script == 0                            # policy-controlled players (for the statistics)
        self._brain_err_count()
        rec.intent_before, rec.intent_done_before = self.intent.copy(), self.intent_done.copy()
        self.intent_teach = self.intent_rule()
        self.intent_teach = np.where((np.repeat(self.kind, len(self.hp) // len(self.kind)) != NORMAL) & (self.run_k < 0), 0,
                                     self.intent_teach)     # a drill or an aim round: nothing to fetch
        self.intent_teach = np.where((self.intent_teach == 0) & rec.policy, -1, self.intent_teach)   # (-1: the trainer leaves the frame out)
        if RULE_CONTEST > 0:                                 # ... and where he believes the enemy nearer to the item it names
            contested = self._rule_contested(self.intent_teach) & rec.policy
            self.stats["rule_contest"] += (float(contested.sum()), float(((self.intent_teach > 0) & rec.policy).sum()))
            self.intent_teach = np.where(contested, -1, self.intent_teach)
        if RULE_HUNT > 0 and len(self.hp) == 2 * len(self.kind):   # ... and where hunting is reasonable (RULE_HUNT; duels)
            enemy = self._others_arr()[:, 0]
            enemy_stack = self.es_h[rec.seat_ids, self._slot(enemy)] + self.es_a[rec.seat_ids, self._slot(enemy)]
            enemy_stack = self._stack_src(enemy_stack, np.nonzero(rec.policy & (self.intent_teach > 0))[0])
            in_game = np.repeat(self.kind, len(self.hp) // len(self.kind)) == NORMAL
            sees_enemy = (
                np.asarray(self.visible, bool)[: rec.n_seats] if getattr(self, "visible", None) is not None else np.zeros(rec.n_seats, bool)
            )
            hunt_ok = (
                rec.policy
                & in_game
                & (self.run_k < 0)
                & (self.intent_teach > 0)
                & ~getattr(self, "rule_big", np.ones(rec.n_seats, bool))
                & (self.has[:, [RL, RG, LG]] & (self.ammo[:, [RL, RG, LG]] > 0)).any(1)
                & ~sees_enemy
                & (self.hp > 0)
                & (self.hp + self.armor >= enemy_stack + RULE_HUNT)
            )
            self.stats["rule_hunt"] += (float(hunt_ok.sum()), float(((self.intent_teach > 0) & rec.policy).sum()))
            self.intent_teach = np.where(hunt_ok, -1, self.intent_teach)
        if OPENINGS:                                         # the first seconds of a life at a spawn point: the pros' opening
            self._open_step(rec.policy)
        choice = (rec.act[:, 10] if rec.act.shape[1] > 10 else np.zeros(rec.n_seats, np.int64)).copy()
        rec.in_run = self.run_k >= 0
        choice[rec.in_run] = self.run_k[rec.in_run]                    # an item run: the target is given, not chosen
        self.way_trips = []                                 # (this step's trips)
        self.aux_take = []                                  # (--aux, "who gets there first") this step's takes of the mega and the red armor
        self.intend(choice, rec.policy, None)
        self._cmb_points()
        # (CONTACT_FREE) the rule's lesson, the openings' too, is silent in a free contact, from its first reading
        if self.ct_free is not None and len(self.ct_free) == rec.n_seats:
            self.intent_teach = np.where(self.ct_free & rec.policy, -1, self.intent_teach)
        self.intent_live = self.intent_live & ~rec.in_run       # (and the intention head is not trained on those frames)
        if OPENINGS:                                         # ... how often his reading is the opening's label
            opening_named = (self.op_lab > 0) & self.intent_live & self._counted(rec.seat_ids)
            self.stats["open"][5:7] += (float(opening_named.sum()), float((opening_named & (self.intent == self.op_lab)).sum()))
        self.stats["intent_trips"][0] += int((self.intent_changed & (self.intent > 0)).sum())
        self.stats["intent_trips"][2] += int((self.intent_changed & (rec.intent_before > 0) & ~rec.intent_done_before).sum())
        self.stats["intent_frames"] += np.bincount(self.intent[rec.policy], minlength=len(INTENTS))
        rec.seat_kind = np.repeat(self.kind, self.G)

    def _step_way_pay(self, rec):
        """The way to his target pays as he goes (seconds gained while the item is up or coming up in time), a trip given up
        gives its pay back, a change of target costs; the pace and speed pay.
        Reads from the step's record: has_target, in_run, intent_before, intent_done_before, item_soon, n_seats, pay_game, reward,
            seat_ids, state, way_gained, way_left, way_pay_now, way_pays
        Hands on: has_target, item_soon, pay_game, reward, round_over, way_gained, way_left, way_pay_now, way_pays
        Changes on the game: _speed_run_pay_now, intent_best, intent_fast, intent_gone, intent_paid, intent_phi0, pace_g, stats"""
        rec.round_over = np.zeros(rec.n_seats, bool)
        if self.route is not None:
            # The chosen way pays as he goes (see INTENTS): seconds of it gained, while the item is up or comes up before
            # he can be there. Only steady movement counts; a changed intention starts a new count.
            route = self.route
            node = route.locate(rec.state[:, :3])
            goal = self._trip_goal(self.intent, node)
            other_ways = self._alt()
            for seats_on, ways in other_ways:                              # (a jump run, or jumps open in games: the ways with those jumps)
                goal[seats_on] = self._trip_goal(self.intent[seats_on], node[seats_on], ways, who=np.nonzero(seats_on)[0])
            rec.has_target = goal >= 0
            goal_row = np.maximum(goal, 0)
            way_s = self._ways_rows(route).T[goal_row, node]          # (ENEMY_WAY: the hunting seats' rows; else the field itself)
            for seats_on, ways in other_ways:
                way_s = np.where(seats_on, self._ways_rows(ways).T[goal_row, node], way_s)
            rec.way_left = np.where(rec.has_target, way_s + _norm(route.nodes[node] - rec.state[:, :3], axis=1) / 320.0, 0.0)
            group = np.arange(rec.n_seats) // (self._others_arr().shape[1] + 1)
            item = np.array(self.route_item)[np.minimum(goal_row, len(self.route_item) - 1)]   # (a holding place's row is no item's: "soon" below)
            rec.item_soon = self.item_up[group, item] | (self.item_t[group, item] < rec.way_left + 5.0) | (self.intent >= EN_INTENT)
            gone_before = self.intent_gone.copy()
            goal_col = np.minimum(goal_row, self.bel_t.shape[1] - 1)
            respawn_s = np.array([float(self.item_def[i_][2]) for i_ in item], np.float32)
            since_taken_s = self.bel_t[np.arange(rec.n_seats), goal_col]
            soon_believed = (
                (since_taken_s >= respawn_s)
                | (np.maximum(0.0, respawn_s - since_taken_s) < rec.way_left + 5.0)
                | (self.intent >= EN_INTENT)
            )
            self.intent_gone = rec.has_target & ~soon_believed & (self.intent > 0) & (self.intent < HOLD_INTENT)
            hunting, sees_enemy = self.note_hunt(rec.has_target)           # nothing is known of him any more
            self._cmb_arrive()
            self._fg_note()
            self.stats["en_frames"] += np.array(
                [
                    (hunting & (self.script == 0) & (self.hp > 0)).sum(),
                    (hunting & self.legs_on).sum(),
                    (hunting & sees_enemy & (self.script == 0)).sum(),
                ],
                np.float64,
            )
            if self.hold_n:                                  # a holding place as the target: reached where he stands at it,
                to_hold = self.intent >= HOLD_INTENT             # given up where no way leads to it
                at_hold, arrived = self.note_holds()
                self.intent_gone = self.intent_gone | (to_hold & (~rec.has_target | (way_s >= 1e8)))
                holding_live = to_hold & (self.script == 0) & (self.hp > 0)
                arrived = arrived & holding_live
                self.stats["intent_trips"][1] += int(arrived.sum())
                self.stats["intent_reach"] += float(self.intent_t[arrived].sum())
                self.stats["hold_frames"] += np.array(
                    [
                        holding_live.sum(),
                        (holding_live & self.legs_on).sum(),
                        (holding_live & at_hold).sum(),
                        (holding_live & np.asarray(self.visible, bool)[: len(holding_live)]).sum(),
                        arrived.sum(),
                        np.hypot(rec.state[:, 3], rec.state[:, 4])[holding_live & ~at_hold].sum(),
                    ],
                    np.float64,
                )
            self.intent_phi0 = np.where(self.intent_changed, np.maximum(rec.way_left, 1.0), self.intent_phi0).astype(np.float32)
            # Only ground never reached before on this trip pays (the least seconds-to-go so far): the walk back after a fall is
            # not paid again, and a trip pays at most its item and never less than 0.
            self.intent_best = np.where(self.intent_changed, rec.way_left, self.intent_best).astype(np.float32)
            rec.way_gained = np.maximum(0.0, self.intent_best - rec.way_left)
            self.intent_best = np.minimum(self.intent_best, rec.way_left).astype(np.float32)
            # (RJ_RUN_P: nothing for the way in a rocket jump run)
            rec.way_pays = rec.has_target & rec.item_soon & ~self.intent_changed & ~self.intent_done & (self.script == 0) & (self.hp > 0) & ~self.rjrun
            if self.hold_n:                                  # (nothing is paid for the way to a holding place, nor for speed on it)
                rec.way_pays = rec.way_pays & (self.intent < HOLD_INTENT)
            rec.way_pays = rec.way_pays & (self.intent != EN_INTENT)
            worth = self.item_reward * np.array(INTENT_VALUE, np.float32)[self.intent]      # the whole way is worth the pickup
            # a trip given up pays nothing; one whose item another player took is not given up
            given_up = self.intent_changed & (rec.intent_before > 0) & ~rec.intent_done_before & ~rec.in_run & ~gone_before[:len(rec.intent_before)]
            rec.reward -= self.intent_paid * given_up
            self._pt("way_claw", rec.seat_ids, -(self.intent_paid * given_up))
            speed_part = np.where(self.intent_paid > 0, self.intent_fast, 0.0)      # the part of it that was pay for speed (a new life
            rec.pay_game -= (self.intent_paid - speed_part) * given_up              # put intent_paid to nothing: _fresh)
            self.intent_fast = np.where(given_up | self.intent_done, 0.0, speed_part).astype(np.float32)
            self.intent_paid = np.where(given_up | self.intent_done, 0.0, self.intent_paid).astype(np.float32)
            rec.way_pay_now = self.intent_seek * worth * rec.way_gained / self.intent_phi0 * rec.way_pays
            changed = self.intent_changed                    # a change of target costs INTENT_SWITCH
            rec.reward += rec.way_pay_now - INTENT_SWITCH * (changed & (rec.intent_before > 0) & ~rec.in_run)
            self._pt("way", rec.seat_ids, rec.way_pay_now)
            rec.pay_game += rec.way_pay_now - INTENT_SWITCH * (changed & (rec.intent_before > 0) & ~rec.in_run)
            self.intent_paid = (self.intent_paid + rec.way_pay_now).astype(np.float32)
            if self.hold_n:                                  # (leaving a holding place costs nothing, as leaving "nothing")
                hold_refund = INTENT_SWITCH * (changed & (rec.intent_before >= HOLD_INTENT) & ~rec.in_run)
                rec.reward += hold_refund
                rec.pay_game += hold_refund
            if PACE_PAY or SPEED_PAY or SPEED_PAY_RUN:       # faster than running pace on his way, nobody about
                self._way_speed_pay(rec)
            self._ps("intent_switch", rec.reward)

    def _way_speed_pay(self, rec):
        """(_step_way_pay) faster than running pace on his way to his target with nobody about: the pace pay, and the speed pay of
        each stretch of new ground (also in item runs, SPEED_PAY_RUN); both are part of the trip's pay (given back if the trip is
        given up). Reads from the step's record: in_run, n_seats, reward, seat_ids, state, way_gained, way_pays.
        Changes on the record: reward. Changes on the game: _speed_run_pay_now, intent_fast, intent_paid, pace_g, stats"""
        if getattr(self, "pace_g", None) is None or len(self.pace_g) != rec.n_seats:
            self.pace_g = np.zeros(rec.n_seats, np.float32)     # new ground gained lately (seconds of the way; 0.5 = running pace)
        self.pace_g = (0.95 * self.pace_g + np.where(rec.way_pays, rec.way_gained, 0.0)).astype(np.float32)
        speed_xy_ups = np.hypot(rec.state[:, 3], rec.state[:, 4])
        trip = rec.way_pays & ~rec.in_run & ~self.visible & (self.seen_t > 1.5)
        if SPEED_LOS:                                        # (SPEED_LOS) out of his line of sight, whichever way he faces
            check = np.nonzero(trip & (speed_xy_ups > SPEED_LO))[0]
            if len(check):
                eyes = self._eye(rec.state)[check]
                for other in self._others_arr()[check].T:   # (every other player of his group)
                    in_sight = self._los(eyes, rec.state[other, :3] + np.array([0, 0, 8.0], np.float32))
                    in_sight &= _norm(rec.state[other, :3] - rec.state[check, :3], axis=1) < 4000
                    in_sight &= self.rsp_wait[other] <= 0
                    trip[check[in_sight]] = False
        fast = trip & (self.pace_g > 0.3)
        pace_pay = PACE_PAY * DT * _clip(speed_xy_ups / 320.0 - 1.0, 0.0, 1.0) * fast
        if SPEED_PAY or SPEED_PAY_RUN:                       # per stretch of new ground, by the speed he covers it at (see SPEED_PAY)
            new_ground_s = np.minimum(np.where(rec.way_pays, rec.way_gained, 0.0), 3.0 * DT)     # (a teleporter's leap counts as three frames' running)
            speed_share = (320.0 / SPEED_HI) * new_ground_s * _clip((speed_xy_ups - SPEED_LO) / (SPEED_HI - SPEED_LO), 0.0, 1.0)
            paid_in_run = rec.in_run & (self.script == 0) & (self.hp > 0) & ~self.rjrun & ~False     # (RJ_RUN_P: nor for speed)
            pace_pay = pace_pay + SPEED_PAY * speed_share * trip
            rec.reward += SPEED_PAY_RUN * speed_share * paid_in_run
            self._speed_run_pay_now = (SPEED_PAY_RUN * speed_share * paid_in_run).astype(np.float32)     # (JRUN_SPEED_BACK) given back with a failed try
            self._pt("speed_run", rec.seat_ids, SPEED_PAY_RUN * speed_share * paid_in_run)
            self.stats["speed_pay"] += float((SPEED_PAY * speed_share * trip).sum())
            self.stats["speed_pay_run"] += float((SPEED_PAY_RUN * speed_share * paid_in_run).sum())
            self.stats["speed_frames"] += int(((speed_share > 0) & (trip | paid_in_run)).sum())
        rec.reward += pace_pay
        self._pt("speed", rec.seat_ids, pace_pay)
        self.intent_paid = (self.intent_paid + pace_pay).astype(np.float32)     # a trip given up gives it back
        self.intent_fast = (self.intent_fast + pace_pay).astype(np.float32)     # ... as pay for speed, not the game's
        self.stats["pace_pay"] += float(pace_pay.sum())
        self.stats["pace_frames"] += int((fast & (speed_xy_ups > 320.0)).sum())
        self.stats["trip_frames"] += int(trip.sum())
        self.stats["trip_speed"] += float(speed_xy_ups[trip].sum())
