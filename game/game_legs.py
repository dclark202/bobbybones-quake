"""(carry stage 4) the old movement network ('his legs'): its inputs and labels: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameLegsPart:
    """the old movement network ('his legs'): its inputs and labels"""

    def _legs_c2(self, ri, k, legs):
        """the look inputs: what a movement network with the inputs for it is told about the players ri it is asked for:
        the look point, that one is given, that he is to stand at the goal. legs: its choices will move them (as the
        teacher of item runs it is told nothing). The look point: the place he believes the enemy at, as his own inputs have it
        (kept by _v02 at the last observe()). Stand at the goal: never set here (all False)."""
        n_asked = len(ri)
        look_point, look_on, stand = np.zeros((n_asked, 3), np.float32), np.zeros(n_asked, bool), np.zeros(n_asked, bool)
        if legs and getattr(self, "v02_bel", None) is not None:
            believed_pos, believed_ok = self._bel_src("legs_look", ri)    # (BRAIN_READ: the brain's place for a life on it)
            look_on = np.asarray(believed_ok, bool)[ri]
            look_point = np.where(look_on[:, None], believed_pos[ri], 0.0).astype(np.float32)
        if look_on.any() or stand.any():
            to_look = look_point - self.state[ri, :3]
            look_off_deg = (np.degrees(np.arctan2(to_look[:, 1], to_look[:, 0])) - self.yaw[ri] + 180.0) % 360.0 - 180.0
            self.stats["legs_c2"] += (int(look_on.sum()), int((look_on & (np.abs(look_off_deg) <= 30.0)).sum()), int(stand.sum()))
        return look_point, look_on, stand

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
        teacher, state = self.teacher, self.state
        if not len(ri):
            return
        targets = (self.run_k if k is None else k)[ri]
        goal = self._trip_goal(targets, R.locate(state[ri, :3]), R, who=ri)
        # the goal in the movement network's own list (-1: none)
        teacher_goal = np.where(
            (goal >= 0) & (goal < len(self.t_route)), self.t_route[np.minimum(np.maximum(goal, 0), max(0, len(self.t_route) - 1))], -1
        )
        if land:
            teacher_goal = np.where(self.jrun_over[ri] | self.jrun_past[ri], teacher_goal, len(self.t_nav[1]) + self.jrun_k[ri])
        # (3.0d, ENEMY_WAY) a seat hunting the enemy's believed place: the movement network's own field's row for the same believed
        # place (game/enemy_way.py: its slot k, row len(its goals) + k on that field with this frame's rows added)
        hunting = goal >= len(R.goals)
        before = None
        if hunting.any():
            before = (teacher.field, teacher.goal_pos)
            with_rows = self._ways_rows(teacher.field)
            teacher_goal = np.where(hunting, len(teacher.field.goals) + goal - len(R.goals), teacher_goal)
            teacher.field, teacher.goal_pos = with_rows, with_rows.goals
        try:
            self._move_labels_ask(ri, teacher, teacher_goal, k, into)
        finally:
            if before is not None:
                teacher.field, teacher.goal_pos = before

    def _move_labels_ask(self, ri, teacher, teacher_goal, k, into):
        """(_move_labels) the movement network asked for players ri toward its own goals teacher_goal (-1 none): its labels, or its
        choices into `into` (his legs)"""
        state = self.state
        teacher.n, teacher.state, teacher.yaw = len(ri), state[ri], self.yaw[ri]
        self._teacher_hand(teacher, ri)
        teacher.goal = np.maximum(teacher_goal, 0).astype(np.int32)
        teacher.phi, nearest_nodes = teacher.field.potential(teacher.goal, state[ri, :3])
        has_way = (teacher_goal >= 0) & (teacher.phi < 1e8)      # (no way in its own walking map: the walking teacher's keys stay)
        if not has_way.any():
            return
        w_in, b_in, w_hidden, b_hidden, w_out, b_out, in_mean, in_var = self.teacher_w
        # a network with the look inputs (the count of them) is told where to look and that he is to stand at the goal; any other
        # is asked as before
        n_look_inputs = getattr(teacher, "c2", 0)
        # (LEGS_IN: legs_prep() collects the inputs, _legs_step() uses the logits worked out from them)
        legs_mode = getattr(self, "_legs_mode", None) if into is not None else None
        given_logits = getattr(self, "legs_lg", None) if legs_mode == "use" else None
        if n_look_inputs:
            teacher.look_pt, teacher.look_on, teacher.stand = self._legs_c2(ri, k, into is not None)
        if given_logits is not None:                             # (LEGS_IN) the branch of his own network has worked them out
            if n_look_inputs:
                teacher.look_on = teacher.stand = None
            logits = np.asarray(given_logits, np.float32)[ri]
        else:
            teacher.pre = self._legs_pre(ri, teacher, nearest_nodes)
            teacher_inputs = teacher.observe()
            if w_in.shape[1] >= 66:
                reload_gate = float(LEGS_RLD_G)
                reload_input = (reload_gate * np.clip(self.cool[ri] / 1.5, 0.0, 1.0)).astype(np.float32)[:, None]
                enemy_seen_input = (reload_gate * self._legs_vis_delayed(ri)).astype(np.float32)[:, None]
                teacher_inputs = np.concatenate([teacher_inputs, reload_input, enemy_seen_input], 1)
            inputs = _clip((teacher_inputs - in_mean) / np.sqrt(in_var + 1e-8), -10, 10).astype(np.float32)
            if legs_mode == "collect":                           # (LEGS_IN) legs_prep(): the inputs, no sums, no draws
                if n_look_inputs:
                    teacher.look_on = teacher.stand = None
                self.legs_x[ri] = inputs
                self.legs_xok[ri] = has_way
                return
            # the look inputs' part of the first layer apart: with them at zero, or at zero weight, the sum is bit for bit the
            # network's without them; and its other askers tell it nothing
            if n_look_inputs:
                teacher.look_on = teacher.stand = None
                n_tail = n_look_inputs + (2 if w_in.shape[1] >= 66 else 0)
                logits = (                                       # (rowdot: each seat's numbers whatever the other seats asked)
                    _rowdot(
                        np.tanh(
                            _rowdot(np.tanh(_rowdot(np.ascontiguousarray(inputs[:, :-n_tail]), self.t_w0[0].T)
                                            + _rowdot(inputs[:, -n_tail:], self.t_w0[1].T) + b_in), w_hidden.T)
                            + b_hidden
                        ),
                        w_out.T,
                    )
                    + b_out
                )
            else:
                logits = _rowdot(np.tanh(_rowdot(np.tanh(_rowdot(inputs, w_in.T) + b_in), w_hidden.T) + b_hidden), w_out.T) + b_out
            if given_logits is not None:                         # (a check) the given logits against its own; the given ones are used
                given = np.asarray(given_logits, np.float32)[ri]
                check = getattr(self, "legs_in_err", None)
                if check is None:
                    check = self.legs_in_err = np.zeros(3)
                same_inputs = (
                    has_way & (np.abs(self.legs_x[ri] - inputs).max(1) == 0)
                    if getattr(self, "legs_x", None) is not None and len(self.legs_x) == self.n
                    else has_way
                )
                check[0] = max(check[0], float(np.abs(given - logits)[has_way].max()))
                check[1] += int(has_way.sum())
                # (rows whose inputs at the step differ from legs_prep()'s: none if the order is kept)
                check[2] += int((has_way & ~same_inputs).sum())
                logits = given
        choices, col = [], 0
        for width in (3, 3, 2, 9):
            head_logits = logits[:, col:col + width]
            probs = np.exp(head_logits - head_logits.max(1, keepdims=True))
            probs /= probs.sum(1, keepdims=True)
            choices.append((probs.cumsum(1) > self.dice_u("legs choice", ri)[:, None]).argmax(1))
            col += width
        if legs_mode == "use":                                   # (LEGS_IN) the branch's own draw, before the hand rule and the turn bins
            if getattr(self, "legs_raw", None) is None or len(self.legs_raw) != self.n:
                self.legs_raw = np.full((self.n, 4), -1, np.int64)
            self.legs_raw[ri[has_way]] = _stack(choices, 1)[has_way]
        if getattr(teacher, "mouse", False):                     # (a change of direction his hand cannot make yet: the view rests)
            turn_sign = np.sign(self.t_bins[choices[3]])
            seats = ri
            choices[3] = np.where(
                (turn_sign != 0) & (self.turn_dir[seats] != 0) & (turn_sign != self.turn_dir[seats]) & (self.rev_wait[seats] > 0),
                self.t_mid,
                choices[3],
            )
        choices[3] = self.t_turn[choices[3]]
        if into is not None:                                 # (LEGS: its choices move him)
            into[ri[has_way]] = _stack(choices, 1)[has_way]
            return
        self.teach[ri[has_way], :4] = _stack(choices, 1)[has_way]
        self.stats["move_teach_frames"] += int(has_way.sum())

    def _legs_pre(self, ri, T, idx):
        """what the movement network's observe() of the players ri would work out again (sim speed, 2026-10-19): the
        nearest nodes of its field (idx, from potential() of this very state) and the wall and floor rays, when observe()
        traced the same rays (the same position and view of every one of them, and the same ray layout). The rays are a
        function of the position and the view alone: the inputs are bit for bit those it would trace itself."""
        r_ = getattr(self, "_input_rays", None)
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
        n_seats = self.n
        network_seats = self.script == 0
        if NO_SWITCH:                                        # (NO_SWITCH) the switch is off for every seat
            a[:, LEGS_HEAD] = 0
        if SOLO_SELF:                                        # (SOLO_SELF) his runs this frame (an item run, a jump run: no enemy)
            self.solo_now = network_seats & (self.run_k[:n_seats] >= 0)
            counted_in_run = self.solo_now & self._counted(np.arange(n_seats)) & (self.hp > 0)
            self.stats["solo"] += (
                float(counted_in_run.sum()),
                float(np.hypot(self.state[counted_in_run, 3], self.state[counted_in_run, 4]).sum()),
            )
        self.legs_tick += 1
        read_now = network_seats & ((self.legs_tick + self.seat_phase) % LEGS_EVERY == 0)   # (the seat's phase: seat_phase, 3.0g G1b)
        asks_legs = a[:, LEGS_HEAD] == 1
        self.legs_no = np.where(read_now, np.where(asks_legs, 0, self.legs_no + 1), self.legs_no)
        asks_legs = asks_legs | (self.legs & (self.legs_no < LEGS_OFF))
        self.legs = np.where(read_now, asks_legs, self.legs) & network_seats & (self.hp > 0)
        self.legs_live = read_now
        self.stats["legs_reads"] += (int(read_now.sum()), int((read_now & (a[:, LEGS_HEAD] == 1)).sum()))
        self.legs_on = np.zeros(n_seats, bool)
        if LEGS_LAB:                                         # (LEGS_LABEL, LEGS_KEEP) this frame's label, and the stretches withheld
            self.legs_lab = np.full((n_seats, 4), -1, np.int8)
            self.legs_wh = np.zeros(n_seats, bool)
            # a stretch on his legs begins: his switch turns on
            stretch_starts = np.nonzero(self.legs & ~self.legs_was & self.legs_keep_who)[0]
            self.legs_was = self.legs.copy()
            if LEGS_KEEP < 1.0 and len(stretch_starts):          # ... the draw: withheld with the chance 1 - LEGS_KEEP
                self.legs_held[stretch_starts] = self.dice_u("legs stretch withheld", stretch_starts) >= LEGS_KEEP
            self.legs_held &= self.legs                      # (it ends with the stretch)
            self.stats["legs_keep"][:, 0] += (int((~self.legs_held[stretch_starts]).sum()), int(self.legs_held[stretch_starts].sum()))
        self.legs_raw = np.full((n_seats, 4), -1, np.int64)
        seats = np.nonzero(self.legs)[0]
        if not len(seats) or self.teacher is None or self.route is None:
            self.legs_lg = None
            return
        targets, seats = self._legs_who(self.legs)
        if not len(seats):
            self.legs_lg = None
            return
        legs_choice = np.full((n_seats, 4), -1, np.int64)
        self._legs_mode = "use"
        try:
            self._move_teach(seats, targets, legs_choice)
        finally:
            self._legs_mode, self.legs_lg = None, None   # (used once: a stale set is never taken for a later frame's)
        legs_move = legs_choice[:, 0] >= 0
        if LEGS_LAB:
            self.legs_lab = legs_choice.astype(np.int8)          # the four choices where the movement network has a way, -1 elsewhere
            self.legs_wh = legs_move & self.legs_held            # a withheld stretch: the label is there, his own outputs stay
            legs_move = legs_move & ~self.legs_held
        if SOLO_SELF:                                        # (SOLO_SELF) in his runs his legs' choices are not taken: he drives himself
            legs_move = legs_move & ~self.solo_now
        a[legs_move, :4] = legs_choice[legs_move]
        a[legs_move, 7:9] = 0
        self.legs_on = legs_move

    def _legs_who(self, on):
        """the seats his legs carry when the switch is on for the players on (bool [players]): those with a target (the
        item of his run, or of his intention) and not standing at his holding place. Returns (the targets, the seats)."""
        seats = np.nonzero(on)[0]
        targets = np.where(self.run_k > 0, self.run_k, self.intent)    # his target: the item of his run, or of his intention
        has_target = targets[seats] > 0
        seats = seats[has_target & ~self.rjrun[seats]]                 # (RJ_RUN_P: in a rocket jump run his own keys move him)
        if self.hold_n:                                      # at his holding place there is no further way: he holds it on his own feet
            seats = seats[~self._hold_at(seats, targets[seats])]
        return targets, seats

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
        teacher_file = su.teacher
        if su.nav and os.path.exists(su.nav):           # movement goals: mega, red and yellow armor
            goal_places = [self.item_pos[item] for item, item_def in enumerate(self.item_def) if item_def[4] in ("MH", "RA", "YA")]
            if goal_places:
                from movement_env import NavField
                self.field = NavField(su.nav, goal_places, world=self.w)
            if not teacher_file:                             # (his legs' network where no teacher is passed: checks, servers)
                teacher_file = _paths.repo(S.LEGS_NET)
            if goal_places and teacher_file and os.path.exists(teacher_file):
                import movement_env as movement
                saved = np.load(teacher_file)                # sim/export_policy.py output (no torch in workers)
                self.teacher_w = tuple(saved[key] for key in ("w0", "b0", "w1", "b1", "wp", "bp", "obs_mean", "obs_var"))
                # the teacher's observation code, on this world (a second World would resize shared buffers)
                teacher = self.teacher = movement.MoveEnv.__new__(movement.MoveEnv)
                teacher.w, teacher.obs_noise, teacher.rng = self.w, 0.0, None   # (its observe() draws nothing: no noise)
                # trained with lava and the game's step height (movement_env)
                teacher.v14 = bool(saved["v14"]) if "v14" in saved.files else False
                teacher_goals = [
                    entity["origin"]
                    for entity in self.w.entities
                    if entity.get("classname", "").startswith(movement.GOAL_CLASSES)
                    and "origin" in entity
                    and not (teacher.v14 and entity["classname"] == "item_quad")
                ]
                # its goals, then the holding places (TARGETS), then the nearby candidates' places (nr_tg, empty)
                teacher.field = (
                    movement.NavField(
                        su.nav,
                        teacher_goals + self.hold_tg + self.nr_tg,
                        world=self.w,
                        hazard=True,
                        starts=self.spawns,
                        drop=movement.shut_teleports(self.w, su.nav),
                        tele=movement.teleports(self.w),
                    )
                    if teacher.v14
                    else movement.NavField(su.nav, teacher_goals + self.hold_tg + self.nr_tg, world=self.w)
                )
                teacher.goal_pos = teacher.field.goals
                # trained with the five inputs of a jump ahead; under his finger limits, with the five inputs of the hand; with his
                # mouse, and its three inputs; with the inputs of a look direction and "stand at the goal" (their count)
                teacher.jump_obs = bool(saved["jumps"]) if "jumps" in saved.files else False
                teacher.hand = bool(saved["hand"]) if "hand" in saved.files else False
                teacher.mouse = bool(saved["mouse"]) if "mouse" in saved.files else False
                teacher.mouse_rev = self.t_rev = float(saved["mouse_rev"]) if "mouse_rev" in saved.files else 8.0
                teacher.c2 = int(saved["c2"]) if "c2" in saved.files else 0
                n_tail = teacher.c2 + (2 if self.teacher_w[0].shape[1] >= 66 else 0)
                # its first layer apart for the inputs before the look inputs, and for those (_move_labels)
                self.t_w0 = (
                    (np.ascontiguousarray(self.teacher_w[0][:, :-n_tail]), np.ascontiguousarray(self.teacher_w[0][:, -n_tail:]))
                    if teacher.c2
                    else None
                )
                self.t_bins = movement.TURN_BINS
                self.t_mid = int(np.argmin(np.abs(movement.TURN_BINS)))   # its choice "no turn"
                # (t_field_j, its field with the pros' jumps, is made by _move_teach)
                self.t_field, self.t_field_j, self.t_nav = teacher.field, None, (su.nav, teacher_goals)
                wall_angles = np.linspace(0, 2 * np.pi, movement.N_WALL, endpoint=False)
                teacher.wall_dirs = _stack([np.cos(wall_angles), np.sin(wall_angles), np.zeros_like(wall_angles)], 1).astype(np.float32)
                floor_angles = np.linspace(0, 2 * np.pi, movement.N_FLOOR, endpoint=False)
                teacher.floor_off = _stack([np.cos(floor_angles), np.sin(floor_angles)], 1).astype(np.float32) * 96.0
                goal_dist = _norm(self.teacher.goal_pos[None, :, :] - self.field.goals[:, None, :], axis=2)
                self.t_goal = goal_dist.argmin(1).astype(np.int32)        # our goal index -> the teacher's goal index
                self.t_turn = np.abs(TURN[None, :] - movement.TURN_BINS[:, None]).argmin(1)   # teacher turn bin -> ours
