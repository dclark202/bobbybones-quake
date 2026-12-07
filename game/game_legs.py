"""(carry stage 4) the old movement network ('his legs'): its inputs and labels: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameLegsPart:
    """the old movement network ('his legs'): its inputs and labels"""

    def _legs_c2(self, ri, k, legs):
        """stage C part 2: what a movement network with the inputs for it is told about the players ri it is asked for:
        the look point, that one is given, that he is to stand at the goal. legs: its choices will move them (as the
        teacher of item runs it is told nothing). LEGS_LOOK: the place he believes the enemy at, as his own inputs have it
        (kept by _v02 at the last observe()). LEGS_STAND: his target is one of the map's holding places."""
        m = len(ri)
        pt, on, st = np.zeros((m, 3), np.float32), np.zeros(m, bool), np.zeros(m, bool)
        if legs and True and getattr(self, "v02_bel", None) is not None:
            bel_, bok_ = self._bel_src("legs_look", ri)      # (BRAIN_READ: the brain's place for a life on it)
            on = np.asarray(bok_, bool)[ri]
            pt = np.where(on[:, None], bel_[ri], 0.0).astype(np.float32)
        if on.any() or st.any():
            d_ = pt - self.state[ri, :3]
            off = (np.degrees(np.arctan2(d_[:, 1], d_[:, 0])) - self.yaw[ri] + 180.0) % 360.0 - 180.0
            self.stats["legs_c2"] += (int(on.sum()), int((on & (np.abs(off) <= 30.0)).sum()), int(st.sum()))
        return pt, on, st

    def _legs_vis_delayed(self, ri):
        """causal reaction-delayed visibility of the enemy for seats ri, zeroed in solo/move/course rounds"""
        ri = np.asarray(ri, np.int64)
        if len(self.opp_hist):
            if self.react_seat is None:
                vis = self.opp_hist[max(0, len(self.opp_hist) - 1 - self.react_frames)][1][ri]
            else:
                pk_ = np.maximum(0, len(self.opp_hist) - 1 - np.asarray(self.react_seat)[ri])
                vis = _hist_pick(self.opp_hist, 1, pk_, ri)
        else:
            vis = self.acquired[ri]
        k_ = self.kind[ri // (self._others_arr().shape[1] + 1)]
        alone = k_ == MOVE
        return np.where(alone, 0.0, np.asarray(vis, np.float32)).astype(np.float32)

    def _move_labels(self, ri, R, land=False, k=None, into=None):
        """the movement network's labels for players ri, whose ways are R's (the walking map's, or with the pros' jumps).
        land (a jump run): its goal is the landing of his try's jump until he is over it, as in its own tries, then the item
        (asked for the item from the start, its own ways went round some jumps: Blood Run 7, over 0 of 89 with its labels)"""
        T, s = self.teacher, self.state
        if not len(ri):
            return
        kk_ = (self.run_k if k is None else k)[ri]
        gi = self._trip_goal(kk_, R.locate(s[ri, :3]), R, who=ri)
        tg = np.where((gi >= 0) & (gi < len(self.t_route)), self.t_route[np.minimum(np.maximum(gi, 0), max(0, len(self.t_route) - 1))], -1)
        if land:
            tg = np.where(self.jrun_over[ri] | self.jrun_past[ri], tg, len(self.t_nav[1]) + self.jrun_k[ri])
        T.n, T.state, T.yaw = len(ri), s[ri], self.yaw[ri]
        self._teacher_hand(T, ri)
        T.goal = np.maximum(tg, 0).astype(np.int32)
        T.phi, idx_ = T.field.potential(T.goal, s[ri, :3])
        ok = (tg >= 0) & (T.phi < 1e8)                       # (no way in its own walking map: the walking teacher's keys stay)
        if not ok.any():
            return
        w0, b0, w1, b1, wp, bp, mean, var = self.teacher_w
        c2_ = getattr(T, "c2", 0)                            # (stage C part 2) a network with the inputs for it is told where to
        md_ = getattr(self, "_legs_mode", None) if into is not None else None     # (LEGS_IN, B-253: legs_prep() collects, _legs_step() uses)
        lg_in = getattr(self, "legs_lg", None) if md_ == "use" else None
        if c2_:                                              # look and that he is to stand at the goal; any other is asked as before
            T.look_pt, T.look_on, T.stand = self._legs_c2(ri, k, into is not None)
        if lg_in is not None and not False:          # (LEGS_IN) the branch of his own network has worked them out
            if c2_:
                T.look_on = T.stand = None
            lg = np.asarray(lg_in, np.float32)[ri]
        else:
            T.pre = self._legs_pre(ri, T, idx_)
            obs_t = T.observe()
            if w0.shape[1] >= 66:
                g_rld = float(LEGS_RLD_G)
                c64 = (g_rld * np.clip(self.cool[ri] / 1.5, 0.0, 1.0)).astype(np.float32)[:, None]
                c65 = (g_rld * self._legs_vis_delayed(ri)).astype(np.float32)[:, None]
                obs_t = np.concatenate([obs_t, c64, c65], 1)
            x = _clip((obs_t - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
            if md_ == "collect":                             # (LEGS_IN) legs_prep(): the inputs, no sums, no draws
                if c2_:
                    T.look_on = T.stand = None
                self.legs_x[ri] = x
                self.legs_xok[ri] = ok
                return
            if c2_:                                          # (the new inputs' part apart: with them at zero, or at zero weight, the
                T.look_on = T.stand = None                   # sum is bit for bit the old network's; and its other askers tell it nothing)
                tail_ = c2_ + (2 if w0.shape[1] >= 66 else 0)
                lg = np.tanh(np.tanh(np.ascontiguousarray(x[:, :-tail_]) @ self.t_w0[0].T + x[:, -tail_:] @ self.t_w0[1].T + b0) @ w1.T + b1) @ wp.T + bp
            else:
                lg = np.tanh(np.tanh(x @ w0.T + b0) @ w1.T + b1) @ wp.T + bp
            if lg_in is not None:                            # (LEGS_IN_CHECK) the given logits against its own; the given ones are used
                g_ = np.asarray(lg_in, np.float32)[ri]
                e_ = getattr(self, "legs_in_err", None)
                if e_ is None:
                    e_ = self.legs_in_err = np.zeros(3)
                o_ = ok & (np.abs(self.legs_x[ri] - x).max(1) == 0) if getattr(self, "legs_x", None) is not None and len(self.legs_x) == self.n else ok
                e_[0] = max(e_[0], float(np.abs(g_ - lg)[ok].max()))
                e_[1] += int(ok.sum())
                e_[2] += int((ok & ~o_).sum())               # (rows whose inputs at the step differ from legs_prep()'s: none if the order is kept)
                lg = g_
        out, j = [], 0
        for d_ in (3, 3, 2, 9):
            l_ = lg[:, j:j + d_]
            pr = np.exp(l_ - l_.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            out.append((pr.cumsum(1) > self.rng.random((len(ri), 1))).argmax(1))
            j += d_
        if md_ == "use":                                     # (LEGS_IN) the branch's own draw, before the hand rule and the turn bins
            if getattr(self, "legs_raw", None) is None or len(self.legs_raw) != self.n:
                self.legs_raw = np.full((self.n, 4), -1, np.int64)
            self.legs_raw[ri[ok]] = _stack(out, 1)[ok]
        if getattr(T, "mouse", False):                       # (a change of direction his hand cannot make yet: the view rests)
            sg_ = np.sign(self.t_bins[out[3]])
            w_ = ri
            out[3] = np.where((sg_ != 0) & (self.turn_dir[w_] != 0) & (sg_ != self.turn_dir[w_]) & (self.rev_wait[w_] > 0), self.t_mid, out[3])
        out[3] = self.t_turn[out[3]]
        if into is not None:                                 # (LEGS: its choices move him)
            into[ri[ok]] = _stack(out, 1)[ok]
            return
        self.teach[ri[ok], :4] = _stack(out, 1)[ok]
        self.stats["move_teach_frames"] += int(ok.sum())

    def _legs_pre(self, ri, T, idx):
        """what the movement network's observe() of the players ri would work out again (sim speed, 2026-10-19): the
        nearest nodes of its field (idx, from potential() of this very state) and the wall and floor rays, when observe()
        traced the same rays (the same position and view of every one of them, and the same ray layout). The rays are a
        function of the position and the view alone: the inputs are bit for bit those it would trace itself."""
        r_ = getattr(self, "_obs_rays", None)
        if (r_ is None or len(r_[0]) != self.n or N_WALL != len(T.wall_dirs) or N_FLOOR != len(T.floor_off)
                or not np.array_equal(r_[0][ri], self.state[ri, :3]) or not np.array_equal(r_[1][ri], self.yaw[ri])
                or not (np.array_equal(T.wall_dirs[:, :2], self.wall_dirs) and np.array_equal(T.floor_off, self.floor_off))):
            return (idx, None, None)
        return (idx, r_[2][ri], r_[3][ri], r_[4][ri] if len(r_) > 4 else None)

    def _legs_count(self, sp):
        """(LEGS_LABEL, LEGS_KEEP) stats["legs_keep"], columns 1 to 6: the frames with a label, apart for the stretches his
        legs carried him (row 0) and the withheld ones (row 1), of the seats in legs_keep_who. sp: his speed over the ground
        as the frame began (the state the label was made in). A run: his frames with a label without a break, in one
        stay on the map (a new life, a new round, a new try of a jump, the plain spawn an item run's fight begins with:
        wherever _fresh() put him anew, a new run begins); the speed gained in its first two seconds is his speed
        LEGS_GAIN_FRAMES frames after its first frame less his speed on that one, counted for the runs that last that long."""
        self.legs_run = np.where(self.legs_run * DT > self.life_t - 0.5 * DT, 0, self.legs_run)   # (the run is older than his stay: it ended there)
        lab = (self.legs_lab[:, 0] >= 0) & self.legs_keep_who
        first = lab & (self.legs_run == 0)
        self.legs_sp0 = np.where(first, sp, self.legs_sp0).astype(np.float32)
        self.legs_run = np.where(lab, self.legs_run + 1, 0)
        two = lab & (self.legs_run == LEGS_GAIN_FRAMES + 1)
        for r_, m_ in ((0, lab & ~self.legs_wh), (1, lab & self.legs_wh)):
            t_ = m_ & two
            self.stats["legs_keep"][r_, 1:] += (m_.sum(), (m_ & (sp >= LEGS_FAST)).sum(), sp[m_].sum(), (m_ & first).sum(),
                                                t_.sum(), (sp - self.legs_sp0)[t_].sum())

    def _legs_step(self, a):
        """LEGS: his switch is read (every LEGS_EVERY frames, staggered by player; held between), and for the players
        whose switch is on the movement network's choices of this frame take the place of their own movement keys and
        view turn in a (walk and zoom let go). Called before the finger limits: its keys pass through his hand as his do."""
        n = self.n
        who = self.script == 0
        if NO_SWITCH:                                        # (NO_SWITCH) the switch is off for every seat
            a[:, LEGS_HEAD] = 0
        if SOLO_SELF:                                        # (SOLO_SELF) his runs this frame (an item run, a jump run: no enemy)
            self.solo_now = who & (self.run_k[:n] >= 0)
            c_ = self.solo_now & self._counted(np.arange(n)) & (self.hp > 0)
            self.stats["solo"] += (float(c_.sum()), float(np.hypot(self.state[c_, 3], self.state[c_, 4]).sum()))
        self.legs_tick += 1
        live = who & ((self.legs_tick + np.arange(n)) % LEGS_EVERY == 0)
        ask = a[:, LEGS_HEAD] == 1
        self.legs_no = np.where(live, np.where(ask, 0, self.legs_no + 1), self.legs_no)
        ask = ask | (self.legs & (self.legs_no < LEGS_OFF))
        self.legs = np.where(live, ask, self.legs) & who & (self.hp > 0)
        self.legs_live = live
        self.stats["legs_reads"] += (int(live.sum()), int((live & (a[:, LEGS_HEAD] == 1)).sum()))
        self.legs_on = np.zeros(n, bool)
        if LEGS_LAB:                                         # (LEGS_LABEL, LEGS_KEEP) this frame's label, and the stretches withheld
            self.legs_lab = np.full((n, 4), -1, np.int8)
            self.legs_wh = np.zeros(n, bool)
            new_ = np.nonzero(self.legs & ~self.legs_was & self.legs_keep_who)[0]    # a stretch on his legs begins: his switch turns on
            self.legs_was = self.legs.copy()
            if LEGS_KEEP < 1.0 and len(new_):                # ... the draw: withheld with the chance 1 - LEGS_KEEP
                self.legs_held[new_] = self.rng_keep.random(len(new_)) >= LEGS_KEEP
            self.legs_held &= self.legs                      # (it ends with the stretch)
            self.stats["legs_keep"][:, 0] += (int((~self.legs_held[new_]).sum()), int(self.legs_held[new_].sum()))
        self.legs_raw = np.full((n, 4), -1, np.int64)
        ri = np.nonzero(self.legs)[0]
        if not len(ri) or self.teacher is None or self.route is None:
            self.legs_lg = None
            return
        k, ri = self._legs_who(self.legs)
        if not len(ri):
            self.legs_lg = None
            return
        ch = np.full((n, 4), -1, np.int64)
        self._legs_mode = "use"
        try:
            self._move_teach(ri, k, ch)
        finally:
            self._legs_mode, self.legs_lg = None, None   # (used once: a stale set is never taken for a later frame's)
        ok = ch[:, 0] >= 0
        if LEGS_LAB:
            self.legs_lab = ch.astype(np.int8)               # the four choices where the movement network has a way, -1 elsewhere
            self.legs_wh = ok & self.legs_held               # a withheld stretch: the label is there, his own outputs stay
            ok = ok & ~self.legs_held
        own_ = None
        if SOLO_SELF:                                        # (SOLO_SELF) in his runs his legs' choices are not taken: he drives himself
            ok = ok & ~self.solo_now
        a[ok, :4] = ch[ok]
        a[ok, 7:9] = 0
        self.legs_on = ok
        if own_ is not None:                                 # (LEGS_KEYS_ADD) where he chose "mine", his own output in place of the legs'
            mine_ = ok[:, None] & (a[:, KA_HEAD:KA_HEAD + len(KA_COLS)] == 1)
            for j_, c_ in enumerate(KA_COLS):
                a[mine_[:, j_], c_] = own_[mine_[:, j_], j_]
            k_ = ok & self._counted(np.arange(n))
            self.stats["keys_add"] += np.concatenate([[k_.sum()], (mine_ & k_[:, None]).sum(0)]).astype(np.float64)

    def _legs_who(self, on):
        """the seats his legs carry when the switch is on for the players on (bool [players]): those with a target (the
        item of his run, or of his intention) and not standing at his holding place. Returns (the targets, the seats)."""
        ri = np.nonzero(on)[0]
        k = np.where(self.run_k > 0, self.run_k, self.intent)       # his target: the item of his run, or of his intention
        has_t_ = (k[ri] > 0) | (False)
        ri = ri[has_t_ & ~self.rjrun[ri]]                           # (RJ_RUN_P: in a rocket jump run his own keys move him)
        if self.hold_n:                                      # at his holding place there is no further way: he holds it on his own feet
            ri = ri[~self._hold_at(ri, k[ri])]
        return k, ri

    def legs_prep(self):
        """(LEGS_IN, B-253) the movement network's inputs [players, its inputs] float32 for every seat his legs could carry
        on the next step (a network's seat, alive, with a target and a way): what _legs_step() would give the movement
        network if his switch were on, worked out now from the same state (normalised and cut at +-10; zeros elsewhere).
        Also legs_xok (bool [players]): the rows with a way. Draws no random number and changes nothing the simulator
        does. Call it after observe() and before step(), with nothing between that moves a player or changes his
        target (a plugin that reads the intention in between calls it after that)."""
        T = self.teacher
        d_in = 0 if T is None else self.teacher_w[0].shape[1]
        self.legs_x = np.zeros((self.n, d_in), np.float32)
        self.legs_xok = np.zeros(self.n, bool)
        if T is None or self.route is None:
            return self.legs_x
        k, ri = self._legs_who((self.script == 0) & (self.hp > 0))
        if not len(ri):
            return self.legs_x
        c2s_ = self.stats["legs_c2"].copy() if "legs_c2" in self.stats else None
        self._legs_mode = "collect"
        try:
            self._move_teach(ri, k, np.full((self.n, 4), -1, np.int64))
        finally:
            self._legs_mode = None
            if c2s_ is not None:                             # (a look point counted once: on the frame it is used)
                self.stats["legs_c2"] = c2s_
        return self.legs_x

    def _setup_movement_network(self, su):
        """The movement goals' field and his legs' network (the movement teacher): its weights, its inputs' code on this world,
        its field, and its goals and turn bins mapped to the game's.
        Reads from the set-up's record: nav, teacher
        Sets on the game: field, t_bins, t_field, t_field_j, t_goal, t_mid, t_nav, t_rev, t_turn, t_w0, teacher, teacher_w"""
        nav, teacher = su.nav, su.teacher
        if nav and os.path.exists(nav):                 # movement goals: mega, red and yellow armor
            goals = [self.item_pos[k] for k, d in enumerate(self.item_def) if d[4] in ("MH", "RA", "YA")]
            if goals:
                from movement_env import NavField
                self.field = NavField(nav, goals, world=self.w)
            if True and not teacher:                         # (his legs' network where no teacher is passed: checks, servers)
                teacher = _paths.repo(S.LEGS_NET)
            if goals and teacher and os.path.exists(teacher):
                import movement_env as M
                ck = np.load(teacher)                           # sim/export_policy.py output (no torch in workers)
                self.teacher_w = tuple(ck[k] for k in ("w0", "b0", "w1", "b1", "wp", "bp", "obs_mean", "obs_var"))
                # the teacher's observation code, on this world (a second World would resize shared buffers)
                T = self.teacher = M.MoveEnv.__new__(M.MoveEnv)
                T.w, T.obs_noise, T.rng = self.w, 0.0, self.rng
                T.v14 = bool(ck["v14"]) if "v14" in ck.files else False      # trained with lava and the game's step height (movement_env)
                tg = [e["origin"] for e in self.w.entities
                      if e.get("classname", "").startswith(M.GOAL_CLASSES) and "origin" in e
                      and not (T.v14 and e["classname"] == "item_quad")]
                T.field = (M.NavField(nav, tg + self.hold_tg + self.nr_tg, world=self.w, hazard=True, starts=self.spawns, drop=M.shut_teleports(self.w, nav), tele=M.teleports(self.w))
                           if T.v14 else M.NavField(nav, tg + self.hold_tg + self.nr_tg, world=self.w))     # (TARGETS: the holding places after its own goals; 2.4a: nr_tg)
                T.goal_pos = T.field.goals
                T.jump_obs = bool(ck["jumps"]) if "jumps" in ck.files else False   # trained with the five inputs of a jump ahead
                T.hand = bool(ck["hand"]) if "hand" in ck.files else False         # ... under his finger limits, with the five inputs of the hand
                T.mouse = bool(ck["mouse"]) if "mouse" in ck.files else False      # ... with his mouse, and its three inputs
                T.mouse_rev = self.t_rev = float(ck["mouse_rev"]) if "mouse_rev" in ck.files else 8.0
                T.c2 = int(ck["c2"]) if "c2" in ck.files else 0     # ... with the inputs of a look direction and "stand at the goal" (stage C part 2)
                t_tail_ = T.c2 + (2 if self.teacher_w[0].shape[1] >= 66 else 0)
                self.t_w0 = ((np.ascontiguousarray(self.teacher_w[0][:, :-t_tail_]), np.ascontiguousarray(self.teacher_w[0][:, -t_tail_:]))
                             if T.c2 else None)                 # (its first layer for the old inputs, and for those: _move_labels)
                self.t_bins = M.TURN_BINS
                self.t_mid = int(np.argmin(np.abs(M.TURN_BINS)))   # its choice "no turn"
                self.t_field, self.t_field_j, self.t_nav = T.field, None, (nav, tg)   # (its field with the pros' jumps: _move_teach)
                ta = np.linspace(0, 2 * np.pi, M.N_WALL, endpoint=False)
                T.wall_dirs = _stack([np.cos(ta), np.sin(ta), np.zeros_like(ta)], 1).astype(np.float32)
                tf = np.linspace(0, 2 * np.pi, M.N_FLOOR, endpoint=False)
                T.floor_off = _stack([np.cos(tf), np.sin(tf)], 1).astype(np.float32) * 96.0
                d = _norm(self.teacher.goal_pos[None, :, :] - self.field.goals[:, None, :], axis=2)
                self.t_goal = d.argmin(1).astype(np.int32)        # our goal index -> the teacher's goal index
                self.t_turn = np.abs(TURN[None, :] - M.TURN_BINS[:, None]).argmin(1)   # teacher turn bin -> ours

