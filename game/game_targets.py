"""(carry stage 4) his target (the item picker's reading), the rules and teachers that label it, the fight options: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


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
        T.key_tok = (self.key_tok[ii] / KEY_BURST * M_.KEY_BURST).astype(np.float32)
        T.key_wait = ((-(self.key_tick + 1 + np.asarray(ii))) % KEY_EVERY).astype(np.float32)

    def _move_teach(self, ri=None, k=None, into=None):
        """item runs: what the strafe-jumping movement network would do toward his target (keys, jump and view), sampled
        from its policy, in place of the walking teacher's keys (see RUN_TEACHER).
        LEGS: the same for the players ri it moves, toward the targets k (per player), written into the array given"""
        if ri is None:
            ri = np.nonzero((self.run_k > 0) & (self.script == 0) & (self.hp > 0) & ~self.rjrun)[0]   # (RJ_RUN_P: silent in a rocket jump run)
            if self.teach_runs == "jump":
                ri = ri[self.jrun[ri]]
        if not len(ri):
            return
        T, s = self.teacher, self.state
        if getattr(self, "t_route", None) is None:           # our route goal -> the network's goal (the same item)
            ip = self.item_pos[np.array(self.route_item)]
            d = T.goal_pos[None, :len(self.t_nav[1]), :] - ip[:, None, :]
            hd = np.hypot(d[:, :, 0], d[:, :, 1]) + 1e6 * (np.abs(d[:, :, 2]) > 128.0)
            self.t_route = np.where(hd.min(1) < 48.0, hd.argmin(1), -1).astype(np.int32)
            if self.hold_tg:                                 # (TARGETS: a holding place's row -> its goal, after the network's own)
                self.t_route = np.concatenate([self.t_route, len(self.t_nav[1]) + np.arange(len(self.hold_tg), dtype=np.int32)])
        if self.jrun[ri].any():                              # the players of a jump run: the network's ways with the pros' jumps
            if not getattr(T, "jump_obs", False):
                ri = ri[~self.jrun[ri]]                      # (a network that was not trained on them has nothing to say there)
            else:
                import movement_env as M
                if self.t_field_j is None:
                    self.t_field_j = M.NavField(self.t_nav[0], list(self.t_nav[1]) + [j_["b"] for j_ in self.jumps],
                                                world=self.w, hazard=True, starts=self.spawns,       # (the landings are goals too, as in its task)
                                                drop=M.shut_teleports(self.w, self.t_nav[0]), tele=M.teleports(self.w), jumps=self.jumps)
                rj = ri[self.jrun[ri]]
                rj = rj[self.jrun_past[rj] | ~self.jump_lab_off[self.jrun_k[rj]]]      # (not before the landing of a jump its pupil fails at)
                ri = ri[~self.jrun[ri]]
                gp_ = T.goal_pos
                T.field, T.goal_pos = self.t_field_j, self.t_field_j.goals
                try:
                    for f_ in (np.unique(self.jrun_f[rj]) if len(self.jfields) > 1 else (0,)):
                        self._move_labels(rj[self.jrun_f[rj] == f_] if len(self.jfields) > 1 else rj, self.jfields[int(f_)], land=True, k=k, into=into)
                finally:
                    T.field, T.goal_pos = self.t_field, gp_
        if len(ri) and self.route_o is not None and getattr(T, "jump_obs", False):   # (JUMP_OPEN: its ways with the open jumps)
            import movement_env as M
            if getattr(self, "t_field_o", None) is None:
                self.t_field_o = M.NavField(self.t_nav[0], list(self.t_nav[1]) + self.hold_tg + self.nr_tg, world=self.w, hazard=True, starts=self.spawns,
                                            drop=M.shut_teleports(self.w, self.t_nav[0]), tele=M.teleports(self.w),
                                            jumps=[j_ for j_ in self.jumps if j_["id"] in self.jump_open])
            T.field = self.t_field_o
            try:
                self._move_ways(ri, self.route_o, k, into)
            finally:
                T.field = self.t_field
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
        "The enemy" (EN, HUNT or FIGHT_TARGET): the way does NOT lead to where he believes the enemy is. It leads to the
        route goal nearest in seconds to that believed place: an item's place or (HUNT with TARGETS) a holding place:
        the rows of the route field; there is no row for an arbitrary point. The hunt is marked arrived when the enemy is
        in view (note_hunt), not when that goal is reached. (Stated 2026-12-05.)"""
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
            nr_ = len(self.route_goal) + (self.hold_n if len(T_) >= len(self.route_goal) + self.hold_n else 0)    # (items' rows and, with TARGETS, the places')
            t_ = T_[:nr_, (self.route if R is None else R).locate(bel_[p_])]
            gi[w_] = np.where(np.asarray(bok_, bool)[p_] & (t_.min(0) < 1e8), t_.argmin(0), -1)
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
        R = self.route
        if R is None:
            return out
        node = R.locate(pos)
        off = _norm(R.nodes[node] - pos, axis=1) / 320.0
        alt = self._alt()
        reach = None
        for gi, lab in enumerate(self.route_goal):
            t = R.T[gi, node]
            for m_, X_ in alt:
                t = np.where(m_, X_.T[gi, node], t)
            v_, c_ = np.minimum((t + off) / 10.0, 2.0) * (t < 1e8), ROUTE_ITEMS.index(lab)
            if self.route_goal.index(lab) == gi:
                out[:, c_] = v_
            else:                                            # another item of the kind (NEAREST): the nearer one's seconds
                out[:, c_] = np.where((t < 1e8) & ((out[:, c_] == 0) | (v_ < out[:, c_])), v_, out[:, c_])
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
        """a hand-written prior for the intention head, like the game bot's item table (owner, 2026-10-06: "seeding is
        fine here"): the mega when below 100 health and it is up or about to be, the red armor when below 50 armor,
        else the nearest big weapon he lacks that is up, else nothing. Imitated with a fading weight, not a reward.
        (Corrected 2026-12-05: the lesson's weight is the trainer's --intent-teach (floored at --intent-teach-floor) times
        live INTENT_TEACH_W: 0 from 1.6a on (INTENT_TEACH_W 1 -> 0), 0 in 3.0a, and refused above 0 with --pull. Nothing
        imitates it now; it still names the scripted item runners' targets (_runner_keys) and the walking teacher's labels
        (STACK_TEACH with STACK_KEYS; STACK_KEYS=0 in 3.0a).)"""
        n = self.n
        out = np.zeros(n, np.int64)
        R = self.route
        if R is None:
            return out
        node = R.locate(self.state[:, :3])
        Tn = R.T[:len(self.route_goal), node]                # seconds to every item's goal from where each player stands
        if self.route_o is not None:                         # (JUMP_OPEN: the jumps that are open count for him)
            Tn = np.where(((self.script == 0) & ~self.jrun)[None, :], self.route_o.T[:len(self.route_goal), node], Tn)
        if OPENINGS:                                         # (the opening names by the same ways)
            self.rule_tn = Tn
        if RULE_HUNT > 0:                                    # (RULE_HUNT: is a mega or red armor up or due, by the same ways)
            big_ = np.zeros(n, bool)
            grp_ = np.arange(n) // (self._others_arr().shape[1] + 1)
            for gi, lab in enumerate(self.route_goal):
                if lab in ("MH", "RA"):
                    gu_, gb_ = self._goal_state(gi, grp_)
                    big_ |= (gu_ | (gb_ < Tn[gi] + 3.0)) & (Tn[gi] < 1e8)
            self.rule_big = big_
        grp = np.arange(n) // (self._others_arr().shape[1] + 1)
        best_t = np.full(n, 1e9, np.float32)
        for gi, lab in enumerate(self.route_goal):
            t = Tn[gi]
            it = self.route_item[gi]
            gu_, gb_ = self._goal_state(gi, grp)
            soon = gu_ | (gb_ < t + 3.0)
            soon = soon & (t < 1e8)                      # nothing he has no way to
            k = INTENTS.index(lab)
            if lab == "MH":
                want = (self.hp < 100.0) & soon
                out = np.where(want & (out == 0), k, out)
            elif lab == "RA":
                want = (self.armor < 50.0) & soon
                out = np.where(want & (out == 0), k, out)
        for gi, lab in enumerate(self.route_goal):           # then the nearest big weapon he does not own
            if lab in ("RL", "RG", "LG"):
                t = Tn[gi]
                it = self.route_item[gi]
                want = (out == 0) & ~self.has[:, WEAPONS.index(lab.lower())] & self._goal_state(gi, grp)[0] & (t < best_t)
                best_t = np.where(want, t, best_t)
                out = np.where(want, INTENTS.index(lab), out)
        if PRO_ITEMS:                                        # the pros' order (see PRO_ITEMS)
            out = np.zeros(n, np.int64)
            bare = self.has[:, [RL, RG, LG]].sum(1) == 0
            best_t = np.full(n, 1e9, np.float32)
            for gi, lab in enumerate(self.route_goal):       # armed: armor and health he can still use
                t = Tn[gi]
                it = self.route_item[gi]
                gu_, gb_ = self._goal_state(gi, grp)
                soon = (gu_ | (gb_ < t + 3.0)) & (t < 1e8)
                use = (self.armor < 150.0) if lab in ("YA", "YA2") else (self.armor < 175.0) if lab == "RA" else \
                    (self.hp < 175.0) if lab == "MH" else np.zeros(n, bool)
                want = ~bare & use & soon & (t < best_t)
                best_t = np.where(want, t, best_t)
                out = np.where(want, INTENTS.index(lab), out)
            best_t = np.full(n, 1e9, np.float32)
            for gi, lab in enumerate(self.route_goal):       # a big weapon: first of all when bare, else when nothing above
                if lab in ("RL", "RG", "LG"):
                    t = Tn[gi]
                    it = self.route_item[gi]
                    te = t - (PRO_RL_EDGE if lab == "RL" else 0.0)
                    want = (bare | (out == 0)) & ~self.has[:, WEAPONS.index(lab.lower())] & self._goal_state(gi, grp)[0] & (t < 1e8) & (te < best_t)
                    best_t = np.where(want, te, best_t)
                    out = np.where(want, INTENTS.index(lab), out)
        sw = STYLE_W[self.style]                             # a preferred weapon he lacks comes first
        for gi, lab in enumerate(self.route_goal):
            if lab in ("RL", "RG", "LG"):
                w_ = WEAPONS.index(lab.lower())
                it = self.route_item[gi]
                gu_, gb_ = self._goal_state(gi, grp)
                want = (sw == w_) & ~self.has[:, w_] & (Tn[gi] < 1e8) & (gu_ | (gb_ < Tn[gi] + 3.0))
                out = np.where(want, INTENTS.index(lab), out)
        hold = (self.script == 3) & (self.sc_persona == HOLDER)
        if hold.any():                                       # the holder: the mega and the red armor on their clocks, whatever he has
            best = np.full(n, 1e9, np.float32)
            pick = np.zeros(n, np.int64)
            for gi, lab in enumerate(self.route_goal):
                if lab in ("MH", "RA"):
                    t = Tn[gi]
                    gu_, gb_ = self._goal_state(gi, grp)
                    eta = np.where(gu_, 0.0, gb_)            # seconds until it is there, as far as he knows
                    go = hold & (t < 1e8) & (eta < t + HOLD_EARLY) & (eta < best)
                    best = np.where(go, eta, best)
                    pick = np.where(go, INTENTS.index(lab), pick)
            out = np.where(pick > 0, pick, out)
        return out

    def _cmb_ahead(self):
        """(1.7) the brain's places for the enemy 1, 2, 4 s ahead [n, 3, 3] and which seats have them; the places he believes him at
        now [n, 3] and which; the places ahead or, without them, the belief, and which seats have either"""
        n = self.n
        bel, bok = self._bel_base("hunt", np.zeros(0, np.int64))
        bel = np.zeros((n, 3), np.float32) if bel is None else np.asarray(bel, np.float32)[:n]
        bok = np.zeros(n, bool) if bok is None else np.asarray(bok, bool)[:n]
        fut = getattr(self, "brain_fut", None)
        fok = np.zeros(n, bool)
        if fut is not None and len(fut) == n and True and getattr(self, "brain_life", None) is not None:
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
        n = self.n
        X, C, P = self._order_feat()
        R, om = self.route, self.om
        Fi = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}
        F = dict(Xh=X[:, EN_INTENT].copy(), C=C, vh=X[:, EN_INTENT, Fi["valid"]] > 0.5)
        ra_ = CMB_T + CMB_C0[3]
        F.update(Xa=X[:, ra_].copy(), Pa=P[:, ra_].astype(np.float32).copy(), va=X[:, ra_, Fi["valid"]] > 0.5,
                 ia=self.cmb_citem[:n, CMB_C0[3]].copy())
        Xc = np.zeros((n, FG_NC, CMB_F), np.float32)
        Xs = np.zeros((n, FG_NC, CMB_F), np.float32)
        Pc = np.zeros((n, FG_NC, 3), np.float32)
        Ps = np.zeros((n, FG_NC, 3), np.float32)
        vc = np.zeros((n, FG_NC), bool)
        vs = np.zeros((n, FG_NC), bool)
        F.update(Xc=Xc, Xs=Xs, Pc=Pc, Ps=Ps, vc=vc, vs=vs)
        if R is None or om is None:
            return F
        s = self.state[:n]
        pos = s[:, :3].astype(np.float32)
        eye = self._eye(s)
        nh = R.locate(pos)
        fut, fok, bel, bok, pred, pok = self._cmb_ahead()
        nb = R.locate(bel)
        npd = R.locate(pred.reshape(-1, 3)).reshape(n, 3)
        V, WT = om["vis"], om["walk"]
        sr_ = CMB_T + CMB_C0[2]
        Pc[:, :8] = P[:, HOLD_INTENT:CMB_T]
        Pc[:, 8:8 + FG_CHOKE] = P[:, sr_:sr_ + FG_CHOKE]
        v0 = np.concatenate([X[:, HOLD_INTENT:CMB_T, Fi["valid"]], X[:, sr_:sr_ + FG_CHOKE, Fi["valid"]]], 1) > 0.5
        cn = R.locate(Pc.reshape(-1, 3)).reshape(n, FG_NC)
        Xc[:], tm, te = self._fg_rows(Pc, cn, v0.astype(np.float32), pos, eye, nh, nb, bok, npd, pok)
        Xc[:, :8, Fi["pro_hold"]] = X[:, HOLD_INTENT:CMB_T, Fi["pro_hold"]]
        for f_ in ("door", "corridor", "width", "tele_out"):
            Xc[:, 8:, Fi[f_]] = X[:, sr_:sr_ + FG_CHOKE, Fi[f_]]
        vc[:] = v0 & (tm < te) & (tm < 1e4) & pok[:, None]
        Xc[..., Fi["valid"]] = vc
        # an angle: for each candidate, the walking point that sees it, that he reaches first, FG_ANG_LO .. FG_ANG_HI units from it, his quickest
        tmn = WT[:, nh].T                                            # [n, nodes] his seconds to every point
        ten = np.where(bok[:, None], WT[:, nb].T, 60.0)              # ... the enemy's from where he believes him
        reach = (tmn < ten) & (tmn < 1e4)
        sn = np.zeros((n, FG_NC), np.int64)
        for c_ in range(FG_NC):
            if not vc[:, c_].any():
                continue
            dd_ = np.linalg.norm(R.nodes[None, :, :] - Pc[:, c_, None, :], axis=2)
            ok_ = V[:, cn[:, c_]].T & reach & (dd_ > FG_ANG_LO) & (dd_ < FG_ANG_HI) & vc[:, c_, None]
            tq_ = np.where(ok_, tmn, np.inf)
            sn[:, c_] = tq_.argmin(1)
            vs[:, c_] = np.isfinite(tq_.min(1))
        Ps[:] = np.where(vs[..., None], R.nodes[sn], 0.0)
        Xs[:], _, _ = self._fg_rows(Ps, sn, vs.astype(np.float32), pos, eye, nh, nb, bok, npd, pok)
        return F

    def _order_feat(self):
        n = self.n
        X = np.zeros((n, CMB_ROWS, CMB_F), np.float32)
        P = np.zeros((n, CMB_ROWS, 3), np.float32)
        C = np.zeros((n, len(CMB_CTX)), np.float32)
        self.cmb_cok = np.zeros((n, CMB_NEW), bool)
        R, om = self.route, self.om
        if R is None or om is None:
            return X, C, P
        s = self.state[:n]
        pos = s[:, :3].astype(np.float32)
        eye = self._eye(s)
        nh = R.locate(pos)
        fut, fok, bel, bok, pred, pok = self._cmb_ahead()
        nb = R.locate(bel)
        npd = R.locate(pred.reshape(-1, 3)).reshape(n, 3)
        V, WT = om["vis"], om["walk"]
        yaw = np.radians(self.yaw[:n])
        cy, sy = np.cos(yaw), np.sin(yaw)
        F = {f_: j_ for j_, f_ in enumerate(CMB_FEAT)}

        def fill(r0, pts, nodes, valid, kind, t_me=None):
            """rows r0.. of every seat: places pts [n, m, 3], their walking points [n, m], valid [n, m]"""
            m_ = pts.shape[1]
            rr = slice(r0, r0 + m_)
            P[:, rr] = pts
            X[:, rr, F[kind]] = 1.0
            X[:, rr, F["valid"]] = valid
            tm = WT[nodes, nh[:, None]] if t_me is None else t_me
            te = np.where(bok[:, None], WT[nodes, nb[:, None]], 60.0)
            X[:, rr, F["t_me"]] = np.clip(tm / 10.0, 0.0, 2.0) * valid
            X[:, rr, F["t_en"]] = np.clip(te / 10.0, 0.0, 2.0) * valid
            d = pts - eye[:, None, :]
            X[:, rr, F["height"]] = np.clip((pts[..., 2] - pos[:, None, 2]) / 200.0, -3.0, 3.0) * valid
            X[:, rr, F["range"]] = np.clip(np.linalg.norm(d, axis=2) / 1000.0, 0.0, 4.0) * valid
            X[:, rr, F["fwd"]] = np.clip((cy[:, None] * d[..., 0] + sy[:, None] * d[..., 1]) / 1000.0, -4.0, 4.0) * valid
            X[:, rr, F["left"]] = np.clip((-sy[:, None] * d[..., 0] + cy[:, None] * d[..., 1]) / 1000.0, -4.0, 4.0) * valid
            X[:, rr, F["up"]] = np.clip(d[..., 2] / 1000.0, -4.0, 4.0) * valid
            for h_, f_ in enumerate(("sees_1", "sees_2", "sees_4")):
                X[:, rr, F[f_]] = V[nodes, npd[:, h_, None]] * pok[:, None] * valid
            X[:, rr, F["seen_me"]] = V[nodes, nh[:, None]] * valid

        # the 17 targets: nothing (where he stands), the items (the instance his way finds first), the enemy (his belief), the holds
        tp = np.repeat(pos[:, None, :], CMB_T, 1).copy()
        tv = np.zeros((n, CMB_T), np.float32)
        tv[:, 0] = 1.0
        grp = np.arange(n) // (self._others_arr().shape[1] + 1)
        for k_ in range(1, CMB_T):
            if k_ == EN_INTENT:
                tp[:, k_] = bel
                tv[:, k_] = bok
            elif k_ >= HOLD_INTENT:
                j_ = k_ - HOLD_INTENT
                if j_ < self.hold_n:
                    tp[:, k_] = self.hold_pos[j_]
                    tv[:, k_] = 1.0
                    X[:, k_, F["pro_hold"]] = self.hold_feat[j_, 0]
            else:
                gi_ = self._trip_goal(np.full(n, k_), nh, who=np.arange(n))
                ok_ = gi_ >= 0
                if ok_.any():
                    g_ = np.maximum(gi_, 0)
                    tp[:, k_] = np.where(ok_[:, None], R.goals[g_], pos)
                    tv[:, k_] = ok_
                    it_ = np.minimum(g_, len(self.route_item) - 1)
                    for gg_ in np.unique(it_[ok_]):
                        w_ = ok_ & (it_ == gg_)
                        up_, back_ = (np.asarray(x_) for x_ in self._goal_state(int(gg_), grp))
                        up_, back_ = (x_[w_] if len(x_) == n else x_[w_] for x_ in (up_, back_))
                        X[w_, k_, F["item_up"]] = up_.astype(np.float32)
                        X[w_, k_, F["item_back"]] = np.minimum(back_ / 30.0, 2.0)
        tn = R.locate(tp.reshape(-1, 3)).reshape(n, CMB_T)
        fill(0, tp, tn, tv, "k_item")
        X[:, :CMB_T, F["k_item"]] = 0.0
        X[:, 0, F["k_none"]] = 1.0
        X[:, 1:EN_INTENT, F["k_item"]] = 1.0
        X[:, EN_INTENT, F["k_enemy"]] = 1.0
        X[:, HOLD_INTENT:CMB_T, F["k_hold"]] = 1.0
        # cut off: the brain's places 1, 2, 4 s ahead
        r0 = CMB_T + CMB_C0[1]
        cn = R.locate(fut.reshape(-1, 3)).reshape(n, 3)
        cv = np.repeat(fok[:, None], 3, 1).astype(np.float32)
        fill(r0, fut, cn, cv, "k_cut")
        self.cmb_crt[:, CMB_C0[1]:CMB_C0[1] + 3] = fut
        self.cmb_clk[:, CMB_C0[1]:CMB_C0[1] + 3] = fut
        self.cmb_cok[:, CMB_C0[1]:CMB_C0[1] + 3] = cv > 0
        self.cmb_citem[:, CMB_C0[1]:CMB_C0[1] + 3] = False
        # spam: the CMB_SLOT spam points nearest the brain's places ahead (else the belief), each with the place to fire from
        # nearest him by his way
        S = len(om["spam_pos"])
        if S:
            dmin = np.linalg.norm(om["spam_pos"][None, :, None, :] - pred[:, None, :, :], axis=3).min(2)   # [n, S]
            k_ = min(CMB_SLOT, S)
            pick = np.argsort(dmin, axis=1)[:, :k_]
            Fm = om["spam_fire"][pick]                                   # [n, k, nodes]
            tm = np.where(Fm, WT[:, nh].T[:, None, :], np.inf)           # (his seconds to each place to fire from)
            fn = tm.argmin(2)
            ft = tm.min(2)
            sv = (np.isfinite(ft) & (ft < 1e4) & pok[:, None]).astype(np.float32)
            sp = om["spam_pos"][pick]
            r0 = CMB_T + CMB_C0[2]
            fill(r0, sp, om["spam_node"][pick], sv, "k_spam", t_me=np.where(np.isfinite(ft), ft, 60.0))
            rr = slice(r0, r0 + k_)
            kd_ = om["spam_kind"][pick]
            X[:, rr, F["door"]] = (kd_ == 0) * sv
            X[:, rr, F["corridor"]] = om["spam_corr"][pick] * sv
            X[:, rr, F["width"]] = np.minimum(om["spam_width"][pick] / 1000.0, 1.0) * sv
            X[:, rr, F["tele_out"]] = (kd_ == 1) * sv
            X[:, rr, F["pro_rl"]], X[:, rr, F["pro_gl"]], X[:, rr, F["pro_pg"]] = (om["spam_pro"][pick][..., j_] / 100.0 * sv for j_ in range(3))
            c0 = CMB_C0[2]
            self.cmb_crt[:, c0:c0 + k_] = R.nodes[fn]
            self.cmb_clk[:, c0:c0 + k_] = sp
            self.cmb_cok[:, c0:c0 + k_] = sv > 0
            self.cmb_citem[:, c0:c0 + k_] = False
        # break off: the ways out and the health and armor items (up, or due within his way) that the brain's places ahead do not
        # see, the CMB_SLOT whose way favours him most (the enemy's seconds from his belief minus his)
        op = [om["out_pos"]]
        on = [om["out_node"]]
        okd = [om["out_kind"]]
        oit = []
        for gi_, lab_ in enumerate(self.route_goal):
            if lab_ in ("MH", "RA", "YA", "YA2"):
                oit.append(gi_)
        if oit:
            op.append(R.goals[oit])
            on.append(R.locate(R.goals[oit]))
            okd.append(np.full(len(oit), 4))
        op, on, okd = np.concatenate(op).astype(np.float32), np.concatenate(on), np.concatenate(okd)
        if len(op):
            tm = WT[on][:, nh].T                                        # [n, k]
            te = np.where(bok[:, None], WT[on][:, nb].T, 60.0)
            seen = V[on][:, npd.reshape(-1)].reshape(len(on), n, 3).any(2).T & pok[:, None]
            okit = np.ones((n, len(on)), bool)
            for j_, gi_ in enumerate(oit):                              # (an item only up or back within his way)
                up_, back_ = (np.asarray(x_) for x_ in self._goal_state(gi_, grp))
                up_ = up_[:n] if len(up_) >= n else up_
                back_ = back_[:n] if len(back_) >= n else back_
                okit[:, len(om["out_pos"]) + j_] = up_.astype(bool) | (back_ <= tm[:, len(om["out_pos"]) + j_])
            sc = np.where(~seen & okit & (tm < 1e4), te - tm, -1e9)
            k_ = min(CMB_SLOT, len(op))
            pick = np.argsort(-sc, axis=1)[:, :k_]
            ov = (np.take_along_axis(sc, pick, 1) > -1e8).astype(np.float32)
            r0 = CMB_T + CMB_C0[3]
            fill(r0, op[pick], on[pick], ov, "k_out")
            rr = slice(r0, r0 + k_)
            X[:, rr, F["door"]] = (okd[pick] == 1) * ov
            X[:, rr, F["tele_in"]] = (okd[pick] == 3) * ov
            X[:, rr, F["pro_hold"]] = (okd[pick] == 2) * ov * 0.0
            c0 = CMB_C0[3]
            self.cmb_crt[:, c0:c0 + k_] = op[pick]
            self.cmb_clk[:, c0:c0 + k_] = pred[:, :1, :]
            self.cmb_cok[:, c0:c0 + k_] = ov > 0
            self.cmb_citem[:, c0:c0 + k_] = okd[pick] == 4
            for j_, gi_ in enumerate(oit):                              # (an item's numbers as a target's)
                w_ = pick == len(om["out_pos"]) + j_
                if w_.any():
                    up_, back_ = (np.asarray(x_) for x_ in self._goal_state(gi_, grp))
                    up_ = (up_[:n] if len(up_) >= n else up_).astype(np.float32)
                    back_ = back_[:n] if len(back_) >= n else back_
                    ii_, jj_ = np.nonzero(w_)
                    X[ii_, r0 + jj_, F["item_up"]] = up_[ii_]
                    X[ii_, r0 + jj_, F["item_back"]] = np.minimum(back_[ii_] / 30.0, 2.0)
        # his target's three ways: their seconds, the least distance of each way's next CMB_PATH points to the brain's places
        # ahead, the share of those points the places see
        r0 = CMB_T + CMB_NEW
        gi_ = self._trip_goal(self.intent[:n], nh, who=np.arange(n))
        Xw = None
        for w_ in range(CMB_W):
            ok_ = gi_ >= 0
            g_ = np.maximum(gi_, 0)
            if w_ == 0:
                ok_ &= g_ < len(R.T)
                gq_ = np.minimum(g_, len(R.T) - 1)
                t_ = np.where(ok_, R.T[gq_, nh], 1e9)
                nx_ = R.walk if getattr(R, "walk", None) is not None else R.next
                step = lambda a_, gq=gq_, nx=nx_: np.where(a_ >= 0, nx[gq, np.maximum(a_, 0)], -1)
            else:
                if Xw is None:
                    continue
                ok_ &= g_ < Xw.wT.shape[1]
                gq_ = np.minimum(g_, Xw.wT.shape[1] - 1)
                t_ = np.where(ok_, Xw.wT[w_ - 1, gq_, nh], 1e9)
                step = lambda a_, gq=gq_, k=w_ - 1: np.where(a_ >= 0, Xw.wnext[k, gq, np.maximum(a_, 0)], -1)
            ok_ &= t_ < 1e8
            a_ = nh.copy()
            path = [a_]
            for _ in range(CMB_PATH):
                a_ = step(a_)
                path.append(a_)
            path = np.stack(path, 1)                                    # [n, CMB_PATH + 1] (-1 past the goal)
            pv = path >= 0
            pp = R.nodes[np.maximum(path, 0)]
            dmin = np.where(pv[..., None], np.linalg.norm(pp[:, :, None, :] - pred[:, None, :, :], axis=3), 1e9).min(1)    # [n, 3]
            vv = ok_.astype(np.float32)
            rr = r0 + w_
            X[:, rr, F["k_way"]] = 1.0
            X[:, rr, F["valid"]] = vv
            X[:, rr, F["t_me"]] = np.clip(t_ / 10.0, 0.0, 2.0) * vv
            X[:, rr, F["range"]] = np.clip(dmin.min(1) / 1000.0, 0.0, 4.0) * vv * pok
            for h_, f_ in enumerate(("sees_1", "sees_2", "sees_4")):
                sh_ = (V[np.maximum(path, 0), npd[:, h_, None]] & pv).sum(1) / np.maximum(pv.sum(1), 1)
                X[:, rr, F[f_]] = sh_ * vv * pok
            P[:, rr] = pp[:, min(CMB_PATH, 8)]
        # the situation
        st_ = self.seen_t[:n]
        C[:, 0] = st_ < CONTACT_S
        C[:, 1] = np.minimum(st_ / 10.0, 2.0)
        C[:, 2] = self.hp[:n] / 100.0
        C[:, 3] = self.armor[:n] / 100.0
        if True and getattr(self, "es_h", None) is not None:
            C[:, 4] = self.es_h[:n, 0] / 100.0
            C[:, 5] = self.es_a[:n, 0] / 100.0
        C[:, 6], C[:, 7] = fok, bok
        C[:, 8] = np.clip(np.linalg.norm(pred[:, 0] - pos, axis=1) / 1000.0, 0.0, 4.0) * pok
        C[:, 9] = np.clip((pred[:, 0, 2] - pos[:, 2]) / 200.0, -3.0, 3.0) * pok
        wpn_ = self.weapon[:n]
        C[:, 10], C[:, 11], C[:, 12] = wpn_ == RL, wpn_ == LG, wpn_ == RG
        C[:, 13] = ~np.isin(wpn_, (RL, LG, RG))
        return X, C, P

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
        (1.7a) With a keep column (env.step; see KEEP_FEAT): in a second the coin gave to the keep choice, read at its keep
        readings (five a second) instead."""
        n = self.n
        self.int_tick += 1
        lock_ = ((self.int_tick + np.arange(n)) % INTENT_EVERY == 0)
        kin_ = getattr(self, "keep_in", None)                # (1.4c, 1.7a) the keep column: d + 2 c + 4 r, or -1 (the lock rule)
        if kin_ is not None and len(kin_) >= n:
            k_ = np.asarray(kin_[:n], np.int64)
            has_ = k_ >= 0
            kd_, kc_, kr_ = has_ & ((k_ & 1) > 0), has_ & ((k_ & 2) > 0), has_ & ((k_ & 4) > 0)
            self.kown = np.where(lock_, kc_, self.kown[:n]) & has_     # (the coin at his lock reading: the next second)
            cq_ = has_ & ((k_ & 256) > 0) & False                     # (1.7, COMBAT) the order asked, its kind and candidate
            co_ = np.where(cq_, (k_ >> 3) & 3, 0)
            cc_ = np.where(cq_, (k_ >> 5) & 7, 0)
            ci_ = np.array(CMB_C0)[co_] + np.minimum(cc_, np.maximum(np.array(CMB_SLOTS)[co_] - 1, 0))
            okc_ = np.where(co_ > 0, self.cmb_cok[np.arange(n), np.minimum(ci_, CMB_NEW - 1)], True)
            co_ = np.where(okc_, co_, 0)                               # (a candidate that was none: the target as chosen)
            fq_ = has_ & ((k_ & FG_ASK) > 0)
            fk_ = np.where(fq_, (k_ // FG_KIND) % 4, 0)
            fc_ = np.where(fq_, np.clip((k_ // FG_CAND) % 16, 0, FG_NC - 1), 0)
            fq_ = fq_ & self._fg_valid(fk_, fc_)
            kqd_ = np.zeros(n, bool)
            self.kqown = np.zeros(n, bool)
        else:
            kd_ = kr_ = kqd_ = np.zeros(n, bool)
            self.kown = np.zeros(n, bool)
            self.kqown = np.zeros(n, bool)
            cq_, co_, cc_, ci_ = np.zeros(n, bool), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
        if not True or kin_ is None or len(kin_) < n:
            fq_, fk_, fc_ = np.zeros(n, bool), np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.intent_arr = self.intent_arr[:n] & ~self.intent_new[:n] & ~self.intent_gone[:n] & (self.intent[:n] > 0)   # (a reading at once ends an arrival)
        zone_ = None
        own_ = self.kown
        kread_ = who & own_ & (kr_ | self.intent_new)        # (1.7a) the keep choice's readings: five a second in its seconds
        live = (who & ~own_ & (lock_ | self.intent_new)) | kread_
        ct_on = CONTACT_FREE > 0 or self.contact_seat is not None
        if ct_on:                                            # (CONTACT_FREE) a contact begins: drawn once, a reading at once if it is free
            if self.ct_in is None or len(self.ct_in) != n:
                self.ct_in, self.ct_free = np.zeros(n, bool), np.zeros(n, bool)
            in_ = self.seen_t[:n] < CONTACT_S
            new_ = in_ & ~self.ct_in
            p_ = CONTACT_FREE if self.contact_seat is None else self.contact_seat[:n]
            self.ct_free = np.where(new_, self.ct_rng.random(n) < p_, self.ct_free & in_)
            self.ct_in = in_
            live = live | (who & new_ & self.ct_free & ~own_)   # (1.7a: in the keep choice's seconds its own readings)
        choice = np.asarray(choice, np.int64)
        choice = np.where(choice >= HOLD_INTENT + self.hold_n, 0, choice)     # (a holding place: only with TARGETS, and one the map has)
        own_ = np.full(n, True) if self.wown_seat is None else (self.wown_seat[:n] > 0)    # (WEAPON_OWN) seats that may choose it
        wo_ = np.zeros(2)                                # (stats["weapon_own"]) his readings, those of a held weapon turned into "nothing"
        for w_, lab_ in ((RL, "RL"), (RG, "RG"), (LG, "LG")):
            full_ = self.has[:n, w_] & (self.ammo[:n, w_] >= WEAPON_PICK_AMMO[w_]) & ~own_
            hit_ = (choice == INTENTS.index(lab_)) & full_
            wo_[1] += float((hit_ & live).sum())
            choice = np.where(hit_, 0, choice)
        wo_[0] = float(live.sum())
        self.stats["weapon_own"] = self.stats.get("weapon_own", np.zeros(2)) + wo_
        choice = np.where(fq_, EN_INTENT, choice)
        no_tgt_ = (self.intent == 0)
        may = no_tgt_ | self.intent_done | (self.intent_t >= (INTENT_HOLD if self.hold_seat is None else self.hold_seat[:n])) | self.intent_gone     # a choice holds (INTENT_HOLD)
        may = may | ((self.intent >= HOLD_INTENT) & (choice >= 1) & (choice < HOLD_INTENT))
        if ct_on:
            may = may | self.ct_free
        forced_ = no_tgt_ | self.intent_done | self.intent_gone | self.intent_new
        ended_ = no_tgt_ | (self.intent_done & ~self.intent_arr) | self.intent_gone | self.intent_new   # (1.7a) an arrival is not an end
        lrn_ = kread_ & ~ended_                              # (1.4c, 1.7a) the keep choice: a seat's own decision at a reading not forced
        rule_may_ = may
        may = np.where(lrn_, kd_, np.where(kread_, True, may))     # (its forced readings count, as the lock rule's)
        self.keep_live = lrn_
        rd_ = live & ~forced_                                # (stats["keep"]) the readings not forced: who decided, what came of it
        held_ = rd_ & ~may                                   # ... held (the rule's lock or his keep)
        diff_ = choice != self.intent
        ct_now_ = self.seen_t[:n] < CONTACT_S
        heard_ = (self.snd_t[:n].min(1) < 1.0) | (self.pain_t[:n] < 1.0)
        kp_ = self.stats.get("keep")
        if kp_ is None or len(kp_) != 16:
            kp_ = np.zeros(16)
        kp_ += np.array([(rd_ & ~lrn_).sum(), (rd_ & ~lrn_ & ~rule_may_).sum(), (rd_ & ~lrn_ & ~rule_may_ & diff_).sum(),
                         lrn_.sum(), (lrn_ & may).sum(), (lrn_ & may & diff_).sum(), (lrn_ & ~may & diff_).sum(),
                         (lrn_ & ct_now_).sum(), (lrn_ & ct_now_ & may).sum(), (live & forced_).sum(),
                         (held_ & ~ct_now_ & heard_).sum(), (held_ & ~ct_now_ & heard_ & diff_).sum(),
                         (held_ & ~ct_now_ & ~heard_).sum(), (held_ & ~ct_now_ & ~heard_ & diff_).sum(),
                         (rd_ & may & ~ct_now_ & heard_ & diff_).sum(), (rd_ & ~ct_now_ & heard_).sum()], np.float64)
        self.stats["keep"] = kp_
        if kread_.any() or "keep2" in self.stats:           # (1.7a, stats["keep2"]) the keep choice's seconds and readings
            k2_ = self.stats.get("keep2")
            if k2_ is None or len(k2_) != 14:
                k2_ = np.zeros(14)
            rk_ = lrn_ & kd_
            k2_ += np.array([(who & self.kown).sum(), kread_.sum(), (kread_ & ended_).sum(), lrn_.sum(), rk_.sum(), (rk_ & diff_).sum(),
                             (lrn_ & self.intent_arr).sum(), (rk_ & self.intent_arr).sum(), (lrn_ & ct_now_).sum(), (rk_ & ct_now_).sum(),
                             (lrn_ & ~ct_now_ & heard_).sum(), (rk_ & ~ct_now_ & heard_).sum(), (lrn_ & ~ct_now_ & ~heard_).sum(),
                             (rk_ & ~ct_now_ & ~heard_).sum()], np.float64)
            self.stats["keep2"] = k2_
        fi_ = getattr(self, "force_intent", None)       # (2.0c, tools/run/branch_hook.py: a measurement) a seat's target forced while
        if fi_ is not None:                              # its entry is 0 or more: read at once and held; not there: nothing changes
            f_ = who & (np.asarray(fi_[:n]) >= 0)
            choice = np.where(f_, np.asarray(fi_[:n], np.int64), choice)
            live, may = live | f_, may | f_
        live = live & may
        changed = live & ((choice != self.intent) | (False) | ((co_ > 0) & (cc_ != self.cmb_c[:n])))   # (1.7: another order is another target)
        fkn_ = np.where(fq_, fk_ + 1, 0)
        changed = changed | (live & ((fkn_ != self.fgt_k[:n]) | (fq_ & (fc_ != self.fgt_c[:n]))))
        same_ = kread_ & ended_ & live & ~changed & (self.intent > 0)    # (1.7a) a forced reading of the keep choice that drew the
        #                                                                  same target: a new choice of it (the lock rule keeps "reached")
        if ct_on and "contact" in self.stats:
            self.stats["contact"] += (float(new_.sum()), float((new_ & self.ct_free).sum()), float((live & self.ct_free).sum()),
                                      float((changed & self.ct_free).sum()), float((changed & self.ct_free & (choice == EN_INTENT)).sum()))
        self.intent = np.where(live, choice, self.intent)
        self.intent_t = np.where(changed, 0.0, self.intent_t + DT * who).astype(np.float32)
        self.intent_new = np.where(live, False, self.intent_new)
        self.intent_done = np.where(changed | (same_ & ~self.intent_gone), False, self.intent_done)
        self.intent_arr = self.intent_arr & ~changed & ~same_
        self.arr_t = np.where(self.intent_arr, self.arr_t[:n] + DT, 0.0).astype(np.float32)
        self.intent_live, self.intent_changed = live, changed
        self._fg_apply(live, changed, fq_, fk_, fc_)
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
        n, S, K = self.n, len(self.spawns), HOLD_INTENT
        self.op_sp = np.full(n, -1, np.int64)
        self.op_st = np.full(n, 2, np.int64)
        self.op_lt = np.full(n, 1e9, np.float32)            # his life's clock at the last look (a new life: it has not gone on)
        self.op_av = np.zeros(n, np.int64)                  # the avoid rule in this life: 0 not, 1 changed the second pickup, 2 left none
        self.op_big = np.zeros(n, bool)                     # a big pickup in this life (the counter's)
        self.op_lab = np.zeros(n, np.int64)                 # the opening's label of this frame (0: it names nothing)
        self.stats["open"] = np.zeros(len(OPEN_COLS))
        self.open_first = np.zeros(S, np.int64)
        self.open_rank = np.full((S, K), 99, np.int64)
        self.open_kind = np.zeros(S, np.int64)
        self.open_info = [None] * S                         # (for the reader: the pros' name of the spawn point, lives, the steps)
        f_ = os.path.join(OPEN_DIR,
                          os.path.splitext(os.path.basename(bsp))[0].lower() + ".json")
        if self.route is None or not os.path.exists(f_):
            return
        with open(f_, encoding="utf-8") as fh_:
            d_ = json.load(fh_)
        lab_of = {}                                          # the file's item -> his intention, by its place (0: none he can name)
        for nm_, p_ in (d_.get("items") or {}).items():
            dd_ = [float(_norm(self.item_pos[it_] - np.array(p_, np.float32))) for it_ in self.route_item]
            if dd_ and min(dd_) < OPEN_ITEM_R and self.route_goal[int(np.argmin(dd_))] in INTENTS[1:EN_INTENT]:
                lab_of[nm_] = INTENTS.index(self.route_goal[int(np.argmin(dd_))])
        best = {}
        for sp_ in d_.get("spawns") or []:                   # the pros' start -> the map's spawn point (the nearest start wins it)
            b_ = sp_.get("bsp")
            if not b_ or float(b_.get("distance", 1e9)) > OPEN_SPAWN_R:
                continue
            dk_ = _norm(self.spawns - np.array(b_["pos"], np.float32)[None, :], axis=1)
            k_ = int(dk_.argmin())
            if dk_[k_] < OPEN_AT and (k_ not in best or float(b_["distance"]) < float(best[k_]["bsp"]["distance"])):
                best[k_] = sp_
        for k_, sp_ in best.items():
            W = {}                                           # (first,) and (first, second) as he can name them -> lives

            def walk(node, pre):
                c_ = lab_of.get(node["items"][-1], 0)
                seq = pre
                if c_ and c_ not in pre:
                    seq = pre + (c_,)
                    W[seq] = W.get(seq, 0) + int(node["lives"])
                if len(seq) < 2:
                    for ch_ in node.get("then") or []:
                        walk(ch_, seq)

            for top_ in sp_.get("openings") or []:
                walk(top_, ())
            lives = int(sp_.get("lives", 0))
            firsts = sorted([(v_, q_[0]) for q_, v_ in W.items() if len(q_) == 1], reverse=True)
            self.open_info[k_] = dict(name=sp_.get("name"), lives=lives, kind=0, first=None, seconds=[])
            if lives < OPEN_MIN_LIVES or not firsts or firsts[0][0] < OPEN_MIN_SHARE * lives:
                continue
            f1 = firsts[0][1]
            order = [q_[1] for v_, q_ in sorted([(v_, q_) for q_, v_ in W.items() if len(q_) == 2 and q_[0] == f1], reverse=True)]
            order += [c_ for v_, c_ in firsts[1:]]           # then the spawn's other openings: their first pickups,
            order += [q_[1] for v_, q_ in sorted([(v_, q_) for q_, v_ in W.items() if len(q_) == 2 and q_[0] != f1], reverse=True)]   # their second ones
            seen_ = [f1]
            for c_ in order:
                if c_ not in seen_:
                    self.open_rank[k_, c_] = len(seen_) - 1
                    seen_.append(c_)
            self.open_first[k_], self.open_kind[k_] = f1, 1
            self.open_info[k_].update(kind=1, first=INTENTS[f1], seconds=[INTENTS[c_] for c_ in seen_[1:]],
                                      share=round(firsts[0][0] / max(1, lives), 3))

    def _open_step(self, human):
        """(OPENINGS) the opening's label of this frame, in place of the rule's where it names something (see OPENINGS)"""
        n, R = self.n, self.route
        self.op_lab = np.zeros(n, np.int64)
        Tn = getattr(self, "rule_tn", None)
        if R is None or Tn is None:
            return
        ar = np.arange(n)
        st_ = self.stats["open"]
        cn = self._counted(ar)                               # (the counters: his seats, as the jump counters')
        grp = ar // (self._others_arr().shape[1] + 1)
        on = human & (self.kind[grp] == NORMAL) & (self.run_k < 0) & (self.hp > 0) & (self.round_t[grp] < 1e8)    # (not a process's frame before its first round)
        new = self.life_t <= self.op_lt                     # a new life: his clock has not gone on (a life's clock goes on every
        #                                                      frame; after a respawn it is a frame old again, as it may have been)
        self.op_lt = self.life_t.copy()
        if new.any():
            ii = np.nonzero(new)[0]
            dd = _norm(self.spawns[None, :, :] - self.state[ii, None, :3], axis=2)
            k_ = dd.argmin(1)
            at = (dd[np.arange(len(ii)), k_] < OPEN_AT) & on[ii]
            self.op_sp[ii] = np.where(at, k_, -1)
            self.op_st[ii] = np.where(at, 0, 2)
            self.op_av[ii], self.op_big[ii] = 0, False
            st_[0:3] += (float((on & cn)[ii].sum()), float((at & cn[ii] & (self.open_kind[k_] == 1)).sum()), float((at & cn[ii] & (self.open_kind[k_] == 0)).sum()))
        K = HOLD_INTENT
        t = np.full((n, K), 1e9, np.float32)                 # per intention he can name: the rule's seconds of way to the nearest
        valid = np.zeros((n, K), bool)                       # one the rule could name, whether there is one, whether he has
        done = np.zeros((n, K), bool)                        # taken it in this life (or owns the weapon), whether he believes the
        near = np.zeros((n, K), bool)                        # enemy near it; tk: taken from its place in this life (the counters')
        tk = np.zeros((n, K), bool)
        bel, bok = self._bel_src("open", np.nonzero(on)[0])  # (BRAIN_READ: the brain's place for a life on it)
        for gi, lab in enumerate(self.route_goal):
            c_ = INTENTS.index(lab)
            it = self.route_item[gi]
            tg = Tn[gi]
            gu_, gb_ = self._goal_state(gi, grp)
            took = (self.v02_took[:, it] < self.life_t) & (self.v02_took[:, it] < 90.0)     # (since he took it: less than his life; the clock stops at 99)
            if lab in ("RL", "RG", "LG"):
                w_ = WEAPONS.index(lab.lower())
                v_ = gu_ & ~self.has[:, w_] & (tg < 1e8)
                done[:, c_] |= self.has[:, w_]
            else:
                v_ = (gu_ | (gb_ < tg + 3.0)) & (tg < 1e8)
                done[:, c_] |= took
            tk[:, c_] |= took
            bet = v_ & (tg < t[:, c_])
            if bel is not None and bok is not None and len(bel) == n:
                near[:, c_] = np.where(bet, np.asarray(bok, bool) & (_norm(bel - self.item_pos[it][None, :], axis=1) < OPEN_AVOID), near[:, c_])
            t[:, c_] = np.where(bet, tg, t[:, c_])
            valid[:, c_] |= v_
        fb = on & ~self.op_big & tk.any(1)                   # the first big pickup of a life: its seconds
        st_[9:11] += (float(self.life_t[fb & cn].sum()), float((fb & cn).sum()))
        self.op_big |= fb
        act = on & (self.op_sp >= 0) & (self.op_st < 2) & (self.life_t < OPEN_SECS)
        if not act.any():
            return
        sp = np.maximum(self.op_sp, 0)
        pro = self.open_kind[sp] == 1
        f1 = self.open_first[sp]
        wp_ = [INTENTS.index(x_) for x_ in ("RL", "RG", "LG")]
        sk_ = [INTENTS.index(x_) for x_ in ("MH", "RA", "YA", "YA2")]
        tw = np.where(valid[:, wp_], t[:, wp_], 1e9)
        s0 = act & (self.op_st == 0)
        got1 = np.where(pro, done[ar, f1], done[:, wp_].any(1))
        can1 = np.where(pro, valid[ar, f1], valid[:, wp_].any(1))
        st_[7] += float((s0 & cn & np.where(pro, tk[ar, f1], tk[:, wp_].any(1))).sum())
        lab1 = np.where(pro, f1, np.array(wp_)[tw.argmin(1)])
        self.op_st = np.where(s0 & (got1 | ~can1), 1, self.op_st)
        s0 = s0 & ~got1 & can1
        s1 = act & (self.op_st == 1)
        # the second pickups and their order: the pros' list, or (the general rule) the armors and the mega, the nearest first
        cand = np.where(pro[:, None], self.open_rank[sp] < 99, np.isin(np.arange(K), sk_)[None, :])
        rank = np.where(pro[:, None], self.open_rank[sp].astype(np.float32), t)
        got2 = s1 & (cand & done).any(1)
        st_[8] += float((got2 & cn & (cand & tk).any(1)).sum())
        self.op_st = np.where(got2, 2, self.op_st)
        s1 = s1 & ~got2
        plain = cand & valid & ~done
        free = plain & ~near
        p0, p1 = np.where(plain, rank, 2e9).argmin(1), np.where(free, rank, 2e9).argmin(1)
        ch = s1 & plain.any(1) & (~free.any(1) | (p0 != p1))     # the avoid rule changed what it names
        st_[3] += float((ch & cn & (self.op_av == 0)).sum())
        st_[4] += float((ch & cn & ~free.any(1) & (self.op_av < 2)).sum())
        self.op_av = np.where(ch, np.maximum(self.op_av, np.where(free.any(1), 1, 2)), self.op_av)
        out = np.where(s0, lab1, np.where(s1 & free.any(1), p1, 0))
        self.op_lab = out.astype(np.int64)
        self.intent_teach = np.where(self.op_lab > 0, self.op_lab, self.intent_teach)
        if OPEN_SILENT:                                      # (the avoid rule left none: nothing is taught on this frame)
            self.intent_teach = np.where(s1 & plain.any(1) & ~free.any(1), -1, self.intent_teach)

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
        n_matches, seed = su.n_matches, su.seed
        self.intent_paid = np.zeros(self.n, np.float32)     # what the current trip has paid (taken back if abandoned)
        self.intent_teach = np.zeros(self.n, np.int64)      # what a simple rule would go for (the intention head's teacher)
        self.item_seek = 0.0                                # reward per second of travel gained toward the nearest big item
        self.seek_phi = np.full(self.n, 15.0, np.float32)   # he could use and that is lying there (see step)
        self.route_item = []
        self.intent = np.zeros(self.n, np.int64)            # the intention (see INTENTS)
        self.intent_t = np.zeros(self.n, np.float32)        # seconds since chosen
        self.intent_phi = np.zeros(self.n, np.float32)      # seconds of the way left, last frame
        self.intent_best = np.zeros(self.n, np.float32)     # ... and the least it has been on this trip (only new ground pays)
        self.contest_it = np.full(n_matches, -1, np.int64)  # CONTEST_P: the item this round began as a race for, and the seconds
        self.contest_t = np.full(n_matches, -1.0, np.float32)   # left in which taking it is counted (statistics only)
        self.intent_phi0 = np.ones(self.n, np.float32)      # ... and when the choice was made (the whole way)
        self.intent_live = np.zeros(self.n, bool)           # the head was read this frame
        self.intent_changed = np.zeros(self.n, bool)
        self.intent_new = np.ones(self.n, bool)             # just spawned: read the head at once
        self.intent_done = np.zeros(self.n, bool)           # the chosen item was taken since the choice
        self.keep_in = None                                 # (1.4c) the keep column of this frame (None: the lock rule)
        self.keep_live = np.zeros(self.n, bool)             # (1.4c) the readings his keep choice decided
        self.kown = np.zeros(self.n, bool)                  # (1.7a) this second of his readings is the keep choice's (the coin at his last lock reading)
        self.kqown = np.zeros(self.n, bool)                 # (2.1, KEEP_ZONE) ... and its quiet readings the quiet layer's (the quiet coin there)
        self.ks_b0 = np.zeros((self.n, 3), np.float32)      # (2.1, KEEP_SIG) his belief of the enemy's place when the target was chosen,
        self.ks_b0k = np.zeros(self.n, bool)                # whether he had one, his believed stack of the enemy then and whether he had one,
        self.ks_s0 = np.zeros(self.n, np.float32)           # the signals made at the last head's tick (held between ticks)
        self.ks_s0k = np.zeros(self.n, bool)
        self.ks_out = np.zeros((self.n, KSIG), np.float32)
        self.ks_tick = 0
        self.intent_arr = np.zeros(self.n, bool)            # (1.7a) his target is arrived, not ended: the enemy hunted in view, the holding place stood at
        self.arr_t = np.zeros(self.n, np.float32)           # (1.7a) seconds since the arrival
        self.khit_t = np.full(self.n, 99.0, np.float32)     # (1.7a) seconds since he was hit with the enemy out of his view
        self.out_qt = np.zeros(self.n, np.float32)          # (1.7b, OUT_LIVE) seconds since he saw the enemy or damage went between them
        self.cmb_k = np.zeros(self.n, np.int64)             # (1.7, COMBAT) the kind of order he follows (0: the target as chosen)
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
        self.fgt_k = np.zeros(self.n, np.int64)             # (2.2b, FIGHT) the fight option he is on: 0 none, 1 at him, 2 cut off, 3 an angle, 4 back off
        self.fgt_c = np.zeros(self.n, np.int64)             # ... its candidate
        self.fgt_pass = np.zeros(self.n, bool)              # ... the enemy (the truth) passed its place since the trip began (cut off, an angle)
        self.fgt_live = np.zeros(self.n, bool)              # ... the readings a fight option was asked at and applied
        self.fg_F = None                                    # ... the last fight_feat(): the candidates' places for the readings
        self.fg_score = np.zeros((self.n, 4), np.float32)   # ... the fight network's four scores (the trainer's, a plugin's), for the hands' inputs
        self.nm_pay = np.zeros(self.n, np.float64)          # (2.2b, NEAR_MISS) this frame's near-miss pay
        self.nm_bud = np.ones(self.n, np.float64)           # ... each shooter's budget (one full near miss a second)
        # ... counters stats["near_miss"] (his counted seats as shooters): bursts near an enemy that dealt him nothing, near misses paid, their f
        #     summed, the pay summed, f lost to the cap, his projectiles burst
        self.ins_v = np.zeros(self.n, np.int64)             # (2.1, INSTR) the verb of the instruction he is under (0: none)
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
        self.ins_q = np.zeros(self.n, np.int64)             # (2.1) the instruction asks quiet
        self.ins_cspawn = np.full((self.n, INS_C), -1, np.int64)    # the candidates' spawn point (env.spawns' number; -1: the row is not about one)
        self.ins_spk = np.full(self.n, -1, np.int64)        # the spawn point of the instruction he is under (-1: none)
        self.ins_dead_t = np.full(self.n, 99.0, np.float32) # seconds since his enemy last died (99: not yet, or long ago)
        self.ins_dw = np.zeros(self.n, bool)                # ... the enemy was waiting to respawn at the last frame
        self.ins_heard_t = np.full(self.n, 99.0, np.float32)        # seconds since HE last heard the enemy (not seen: placed by a sound)
        self.ins_noise = np.full(self.n, 99.0, np.float32)  # seconds since he last made a footstep or a jump (HEAR_FIX's events; a readout)
        self.ins_s0 = np.zeros(self.n, np.float32)          # (third pass, the wake) the most he has believed the enemy's stack to be since the last wake (or since the instruction was given)
        self.ins_s00 = np.zeros(self.n, np.float32)         # ... his belief of it when the instruction was given
        self.ins_sok = np.zeros(self.n, bool)               # ... he has had a belief of it since then
        self.ins_wake_f = np.full(self.n, 9999, np.int64)   # ... frames since the last wake
        self.ins_norow = np.zeros(3, np.float64)            # (INS_NO_NONE) the readings counted: living network seats, with no valid real row, on a map without tables
        self.ins_bind_a = np.full(self.n, -1, np.int64)     # (INS_BIND) the weapon key's action the instruction set this frame (-1: his own)
        self.ins_bind_n = np.zeros(4, np.float64)           # ... this frame's counts (stats["ins_bind"])
        self.intent_ins = np.zeros(self.n, bool)            # (INSTR) his target was set by an instruction at the last intend()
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
        self.ins_rng = np.random.default_rng(int(seed) + 772101)    # the drills' own stream
        self.int_tick = 0
        self.intent_seek = 0.0                              # reward per second of the chosen way gained
        self.item_loss = 0.5                                # an enemy's mega or red costs this share of its pickup reward

    def _setup_holding_places(self, su):
        """The map's holding places (the pros' file) as targets and route goals, and the map's numbers for the order (the order
        maps' file).
        Reads from the set-up's record: bsp
        Sets on the game: bsp_path, hold_feat, hold_g0, hold_n, hold_node, hold_pos, hold_tg, intent_gi, nr_tg, om"""
        bsp = su.bsp
        # the map's holding places (sim/pro_holds/<map>.json, tools/pro_holds.py), in the file's order: the holding places' group, TARGETS
        self.hold_pos = np.zeros((0, 3), np.float32)        # where: a point of the walking map
        self.hold_feat = np.zeros((0, 2), np.float32)       # ... the pros' share of holds there / 10, how a pro standing there fares / 0.3
        self.hold_node = np.zeros(0, np.int64)              # ... its point of the walking map (the way to it, as an input)
        self.hold_n, self.hold_g0, self.hold_tg = 0, -1, [] # TARGETS: how many are targets, their first row among the route goals, and as goals of his legs' network
        hf_ = os.path.join(_paths.SIM, "pro_holds", os.path.splitext(os.path.basename(bsp))[0].lower() + ".json")
        if os.path.exists(hf_):
            with open(hf_, encoding="utf-8") as fh_:
                hl_ = (json.load(fh_).get("places") or [])[:HOLD_SLOTS]
            if hl_:
                self.hold_pos = np.array([p_["pos"] for p_ in hl_], np.float32).reshape(-1, 3)
                self.hold_feat = np.array([[min(1.0, max(0.0, float(p_.get("share") or 0.0) / 10.0)),
                                            min(1.0, max(-1.0, float(p_.get("outcome_over_expected") or 0.0) / 0.3))] for p_ in hl_], np.float32)
                if self.route is not None:
                    self.hold_node = np.asarray(self.route.locate(self.hold_pos), np.int64)
                    self.hold_g0 = self.route.add_goals(self.hold_pos)
                    assert self.hold_g0 == len(self.route_item)
                    self.hold_n = len(self.hold_pos)
                    for j_ in range(self.hold_n):
                        self.intent_gi[HOLD_INTENT + j_] = self.hold_g0 + j_
                    self.hold_tg = [[float(x_) for x_ in p_] for p_ in self.hold_pos]
        self.nr_tg = []                                     # (2.4a/2.4b, NEAR_FIX24/VIA24) the nearby candidates' places as goals of his legs' network
        self.bsp_path = bsp                                 # (1.9a: item_race finds the map's walking table by it)
        self.om = None                                      # (1.7, COMBAT) the map's numbers for the order (tools/order_maps.py)
        if (False or False or False or True) and self.route is not None:     # (2.1, INSTR: the seconds of walking to the instruction's place; 2.2a: DESC_OX; 2.2b: FIGHT)
            of_ = os.path.join(_paths.SIM, "order_maps", os.path.splitext(os.path.basename(bsp))[0].lower() + ".npz")
            if os.path.exists(of_):
                z_ = np.load(of_)
                nn_ = len(self.route.nodes)
                if len(z_["nodes"]) == nn_ and np.allclose(z_["nodes"], self.route.nodes):
                    self.om = dict(vis=np.unpackbits(z_["vis"], axis=1)[:, :nn_].astype(bool), walk=z_["walk_t"].astype(np.float32),
                                   spam_pos=z_["spam_pos"], spam_node=z_["spam_node"], spam_kind=z_["spam_kind"], spam_corr=z_["spam_corridor"],
                                   spam_width=z_["spam_width"], spam_pro=z_["spam_pro_w"],
                                   spam_fire=np.unpackbits(z_["spam_fire"], axis=1)[:, :nn_].astype(bool),
                                   out_pos=z_["out_pos"], out_node=z_["out_node"], out_kind=z_["out_kind"],
                                   tele_in=z_["tele_in_node"], tele_out=z_["tele_out_node"])
                else:
                    print("COMBAT: {} was made for another walking map: no order's candidates on it".format(of_), flush=True)

    def _step_target(self, rec):
        """His target: the intention's rule (and where it keeps silent), the openings, the head's reading of the target (intend),
        the order's points, and their counters.
        Reads from the step's record: act, n_seats, seat_ids
        Hands on: in_run, intent_before, intent_done_before, policy, seat_kind
        Changes on the game: aux_take, intent_live, intent_teach, stats, way_trips"""
        a, ar, n = rec.act, rec.seat_ids, rec.n_seats
        human = self.script == 0                            # policy-controlled players (for the statistics)
        self._brain_err_count()
        prev_int, prev_done = self.intent.copy(), self.intent_done.copy()
        prev_nc = None   # (NEAR23) the bound place before this frame
        self.intent_teach = self.intent_rule()
        self.intent_teach = np.where((np.repeat(self.kind, len(self.hp) // len(self.kind)) != NORMAL) & (self.run_k < 0), 0,
                                     self.intent_teach)     # a drill or an aim round: nothing to fetch
        self.intent_teach = np.where((self.intent_teach == 0) & human, -1, self.intent_teach)   # trainer leaves the frame out)
        if RULE_CONTEST > 0:                                 # ... and where he believes the enemy nearer to the item it names
            rc_ = self._rule_contested(self.intent_teach) & human
            self.stats["rule_contest"] += (float(rc_.sum()), float(((self.intent_teach > 0) & human).sum()))
            self.intent_teach = np.where(rc_, -1, self.intent_teach)
        if RULE_HUNT > 0 and True and len(self.hp) == 2 * len(self.kind):   # ... and where hunting is reasonable (RULE_HUNT; duels)
            en_ = self._others_arr()[:, 0]
            bel_ = self.es_h[ar, self._slot(en_)] + self.es_a[ar, self._slot(en_)]
            bel_ = self._stack_src(bel_, np.nonzero(human & (self.intent_teach > 0))[0])
            game_ = np.repeat(self.kind, len(self.hp) // len(self.kind)) == NORMAL
            vis_ = np.asarray(self.visible, bool)[:n] if getattr(self, "visible", None) is not None else np.zeros(n, bool)
            rh_ = human & game_ & (self.run_k < 0) & (self.intent_teach > 0) & ~getattr(self, "rule_big", np.ones(n, bool)) \
                & (self.has[:, [RL, RG, LG]] & (self.ammo[:, [RL, RG, LG]] > 0)).any(1) & ~vis_ & (self.hp > 0) & (self.hp + self.armor >= bel_ + RULE_HUNT)
            self.stats["rule_hunt"] += (float(rh_.sum()), float(((self.intent_teach > 0) & human).sum()))
            self.intent_teach = np.where(rh_, -1, self.intent_teach)
        if OPENINGS:                                         # the first seconds of a life at a spawn point: the pros' opening
            self._open_step(human)
        ch_ = (a[:, 10] if a.shape[1] > 10 else np.zeros(n, np.int64)).copy()
        in_run = self.run_k >= 0
        ch_[in_run] = self.run_k[in_run]                    # an item run: the target is given, not chosen
        self.way_trips = []                                 # (WAY_MEASURE: this step's trips)
        self.aux_take = []                                  # (--aux, "who gets there first") this step's takes of the mega and the red armor
        wy_ = None
        self.intend(ch_, human, wy_)
        self._cmb_points()
        if self.ct_free is not None and len(self.ct_free) == n:   # (CONTACT_FREE) the rule's lesson, the openings' too, is silent in a free contact, from its first reading
            self.intent_teach = np.where(self.ct_free & human, -1, self.intent_teach)
        self.intent_live = self.intent_live & ~in_run       # (and the intention head is not trained on those frames)
        if OPENINGS:                                         # ... how often his reading is the opening's label
            ol_ = (self.op_lab > 0) & self.intent_live & self._counted(ar)
            self.stats["open"][5:7] += (float(ol_.sum()), float((ol_ & (self.intent == self.op_lab)).sum()))
        self.stats["intent_trips"][0] += int((self.intent_changed & (self.intent > 0)).sum())
        self.stats["intent_trips"][2] += int((self.intent_changed & (prev_int > 0) & ~prev_done).sum())
        self.stats["intent_frames"] += np.bincount(self.intent[human], minlength=len(INTENTS))
        pkind = np.repeat(self.kind, self.G)
        rec.policy, rec.in_run, rec.seat_kind, rec.intent_done_before = human, in_run, pkind, prev_done
        rec.intent_before = prev_int

    def _step_way_pay(self, rec):
        """The way to his target pays as he goes (seconds gained while the item is up or coming up in time), a trip given up
        gives its pay back, a change of target costs; the pace and speed pay.
        Reads from the step's record: has_target, in_run, intent_before, intent_done_before, item_soon, n_seats, pay_game, reward,
            seat_ids, state, way_gained, way_left, way_pay_now, way_pays
        Hands on: has_target, item_soon, pay_game, reward, round_over, way_gained, way_left, way_pay_now, way_pays
        Changes on the game: _spr_now, intent_best, intent_fast, intent_gone, intent_paid, intent_phi0, pace_g, stats"""
        ar, gain, in_run, n, pay, pay_now = rec.seat_ids, rec.way_gained, rec.in_run, rec.n_seats, rec.way_pays, rec.way_pay_now
        phi, prev_done, prev_int, r_long = rec.way_left, rec.intent_done_before, rec.intent_before, rec.pay_game
        reward, s, soon, valid = rec.reward, rec.state, rec.item_soon, rec.has_target
        m25_done = np.zeros(n, bool)
        if self.route is not None:
            # The chosen way pays as he goes (see INTENTS): seconds of it gained, while the item is up or comes up before
            # he can be there. Only steady movement counts; a changed intention starts a new count.
            R_ = self.route
            node = R_.locate(s[:, :3])
            gi_ = self._trip_goal(self.intent, node)
            alt_ = self._alt()
            for m_, X_ in alt_:                              # (a jump run, or jumps open in games: the ways with those jumps)
                gi_[m_] = self._trip_goal(self.intent[m_], node[m_], X_, who=np.nonzero(m_)[0])
            valid = gi_ >= 0
            g_ = np.maximum(gi_, 0)
            t_ = R_.T[g_, node]
            for m_, X_ in alt_:
                t_ = np.where(m_, X_.T[g_, node], t_)
            tb_ = t_                                         # (the shortest set's seconds)
            phi = np.where(valid, t_ + _norm(R_.nodes[node] - s[:, :3], axis=1) / 320.0, 0.0)
            grp = np.arange(n) // (self._others_arr().shape[1] + 1)
            it_ = np.array(self.route_item)[np.minimum(g_, len(self.route_item) - 1)]     # (a holding place's row is no item's: "soon" below)
            soon = self.item_up[grp, it_] | (self.item_t[grp, it_] < phi + 5.0) | (self.intent >= EN_INTENT)
            gone_before = self.intent_gone.copy()
            gb_ = np.minimum(g_, self.bel_t.shape[1] - 1)
            rs_ = np.array([float(self.item_def[i_][2]) for i_ in it_], np.float32)
            bt_ = self.bel_t[np.arange(n), gb_]
            soon_b = (bt_ >= rs_) | (np.maximum(0.0, rs_ - bt_) < phi + 5.0) | (self.intent >= EN_INTENT)
            self.intent_gone = valid & ~soon_b & (self.intent > 0) & (self.intent < HOLD_INTENT)
            en_, vis_ = self.note_hunt(valid)            # nothing is known of him any more (FIGHT_TARGET, HUNT)
            self._cmb_arrive()
            self._fg_note()
            self.stats["en_frames"] += np.array([(en_ & (self.script == 0) & (self.hp > 0)).sum(), (en_ & self.legs_on).sum(),
                                                 (en_ & vis_ & (self.script == 0)).sum()], np.float64)
            if self.hold_n:                                  # a holding place as the target (TARGETS): reached where he stands at it,
                hd_ = self.intent >= HOLD_INTENT             # given up where no way leads to it
                at_, new_ = self.note_holds()
                self.intent_gone = self.intent_gone | (hd_ & (~valid | (t_ >= 1e8)))
                up_ = hd_ & (self.script == 0) & (self.hp > 0)
                new_ = new_ & up_
                self.stats["intent_trips"][1] += int(new_.sum())
                self.stats["intent_reach"] += float(self.intent_t[new_].sum())
                self.stats["hold_frames"] += np.array([up_.sum(), (up_ & self.legs_on).sum(), (up_ & at_).sum(),
                                                       (up_ & np.asarray(self.visible, bool)[:len(up_)]).sum(), new_.sum(),
                                                       np.hypot(s[:, 3], s[:, 4])[up_ & ~at_].sum()], np.float64)
            self.intent_phi0 = np.where(self.intent_changed, np.maximum(phi, 1.0), self.intent_phi0).astype(np.float32)
            # Only ground never reached before on this trip pays (the least seconds-to-go so far). Until 2026-10-08 every
            # frame's change paid unless it was a jump of 0.4 s or more: a fall cost nothing and the walk back was paid
            # again (at Blood Run's red armor four falls in a minute paid 2.9 times the armor), and backing off from a goal
            # chosen close by ran the trip's balance far below zero. Now a trip pays at most its item and never less than 0.
            self.intent_best = np.where(self.intent_changed, phi, self.intent_best).astype(np.float32)
            gain = np.maximum(0.0, self.intent_best - phi)
            self.intent_best = np.minimum(self.intent_best, phi).astype(np.float32)
            pay = valid & soon & ~self.intent_changed & ~self.intent_done & (self.script == 0) & (self.hp > 0) & ~self.rjrun   # (RJ_RUN_P: nothing for the way)
            if self.hold_n:                                  # (nothing is paid for the way to a holding place, nor for speed on it)
                pay = pay & (self.intent < HOLD_INTENT)
            pay = pay & (self.intent != EN_INTENT)
            worth =self.item_reward * np.array(INTENT_VALUE, np.float32)[self.intent]      # the whole way is worth the pickup
            # a trip given up pays nothing (v9); one whose item another player took is not given up
            claw = self.intent_changed & (prev_int > 0) & ~prev_done & ~in_run & ~gone_before[:len(prev_int)]
            reward -= self.intent_paid * claw
            self._pt("way_claw", ar, -(self.intent_paid * claw))
            fast_ = np.where(self.intent_paid > 0, self.intent_fast, 0.0)      # the part of it that was pay for speed (a new life
            r_long -= (self.intent_paid - fast_) * claw                        # put intent_paid to nothing: _fresh)
            self.intent_fast = np.where(claw | self.intent_done, 0.0, fast_).astype(np.float32)
            self.intent_paid = np.where(claw | self.intent_done, 0.0, self.intent_paid).astype(np.float32)
            pay_now = self.intent_seek * worth * gain / self.intent_phi0 * pay
            sw_chg = self.intent_changed                     # (2.1a, INSTR) a change of target the instruction made is the head's decision:
            reward += pay_now - INTENT_SWITCH * (sw_chg & (prev_int > 0) & ~in_run)
            self._pt("way", ar, pay_now)
            r_long += pay_now - INTENT_SWITCH * (sw_chg & (prev_int > 0) & ~in_run)
            self.intent_paid = (self.intent_paid + pay_now).astype(np.float32)
            if self.hold_n:                                  # (leaving a holding place costs nothing, as leaving "nothing")
                free_ = INTENT_SWITCH * (sw_chg & (prev_int >= HOLD_INTENT) & ~in_run)
                reward += free_
                r_long += free_
            if PACE_PAY or SPEED_PAY or SPEED_PAY_RUN:       # faster than running pace on his way, nobody about (see PACE_PAY, SPEED_PAY)
                if getattr(self, "pace_g", None) is None or len(self.pace_g) != n:
                    self.pace_g = np.zeros(n, np.float32)    # new ground gained lately (seconds of the way; 0.5 = running pace)
                self.pace_g = (0.95 * self.pace_g + np.where(pay, gain, 0.0)).astype(np.float32)
                sp_h = np.hypot(s[:, 3], s[:, 4])
                trip = pay & ~in_run & ~self.visible & (self.seen_t > 1.5)
                if SPEED_LOS:                                # (SPEED_LOS) out of his line of sight, whichever way he faces
                    c_ = np.nonzero(trip & (sp_h > SPEED_LO))[0]
                    if len(c_):
                        eye_ = self._eye(s)[c_]
                        for o_ in self._others_arr()[c_].T:     # (every other player of his group)
                            los_ = self._los(eye_, s[o_, :3] + np.array([0, 0, 8.0], np.float32))
                            los_ &= _norm(s[o_, :3] - s[c_, :3], axis=1) < 4000
                            los_ &= self.rsp_wait[o_] <= 0
                            trip[c_[los_]] = False
                fast = trip & (self.pace_g > 0.3)
                pace_now = PACE_PAY * DT * _clip(sp_h / 320.0 - 1.0, 0.0, 1.0) * fast
                if SPEED_PAY or SPEED_PAY_RUN:               # per stretch of new ground, by the speed he covers it at (see SPEED_PAY)
                    new_ = np.minimum(np.where(pay, gain, 0.0), 3.0 * DT)      # (a teleporter's leap counts as three frames' running)
                    sp_f = (320.0 / SPEED_HI) * new_ * _clip((sp_h - SPEED_LO) / (SPEED_HI - SPEED_LO), 0.0, 1.0)
                    run_ok = in_run & (self.script == 0) & (self.hp > 0) & ~self.rjrun & ~False     # (RJ_RUN_P: nor for speed)
                    pace_now = pace_now + SPEED_PAY * sp_f * trip
                    reward += SPEED_PAY_RUN * sp_f * run_ok
                    self._spr_now = (SPEED_PAY_RUN * sp_f * run_ok).astype(np.float32)   # (JRUN_SPEED_BACK) given back with a failed try
                    self._pt("speed_run", ar, SPEED_PAY_RUN * sp_f * run_ok)
                    self.stats["speed_pay"] += float((SPEED_PAY * sp_f * trip).sum())
                    self.stats["speed_pay_run"] += float((SPEED_PAY_RUN * sp_f * run_ok).sum())
                    self.stats["speed_frames"] += int(((sp_f > 0) & (trip | run_ok)).sum())
                reward += pace_now
                self._pt("speed", ar, pace_now)
                self.intent_paid = (self.intent_paid + pace_now).astype(np.float32)     # a trip given up gives it back
                self.intent_fast = (self.intent_fast + pace_now).astype(np.float32)     # ... as pay for speed, not the game's
                self.stats["pace_pay"] += float(pace_now.sum())
                self.stats["pace_frames"] += int((fast & (sp_h > 320.0)).sum())
                self.stats["trip_frames"] += int(trip.sum())
                self.stats["trip_speed"] += float(sp_h[trip].sum())
            self._ps("intent_switch", reward)
        rec.way_gained, rec.round_over, rec.way_pays, rec.way_pay_now, rec.way_left = gain, m25_done, pay, pay_now, phi
        rec.pay_game, rec.reward, rec.item_soon, rec.has_target = r_long, reward, soon, valid

