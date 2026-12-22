"""His keys: the fingers' limits, what a locked finger allows: methods of the game (DuelEnv)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_seats import refill_keys  # noqa: E402


class GameKeysPart:
    """his keys: the fingers' limits, what a locked finger allows"""

    def limit_keys(self, a, who=None):
        """finger limits (see FINGER_HOLD): turns the requested keys and weapon choice into what one hand can do.
        Changes a[:, :3] and a[:, 6] in place."""
        if who is None:
            who = self.script == 0
        self.key_tick += 1                                  # the left hand decides every KEY_EVERY frames (staggered by player): ten times a second at the default 4; every frame (40 a second) with KEY_EVERY=1
        if a.shape[1] > 8:                                  # his zoom choice is always "off"
            a[:, 8] = np.where(who, 0, a[:, 8])
        reads_keys = ((self.key_tick + self.seat_phase) % self.seat("KEY_EVERY") == 0) | ~who     # (each seat's KEY_EVERY; its phase
        #                                                     the seat's own, seat_phase: a copy of a match keeps its source's, 3.0g G1b)
        self.key_dec = reads_keys.copy()                           # (the trainer credits the keys and the weapon key on these frames only)
        key_cols = [0, 1, 2, 6]
        self.stats["key_asked"] += int(((a[:, :3] != self.key_last) & who[:, None] & reads_keys[:, None]).sum())
        self.key_req = np.where(reads_keys[:, None], a[:, key_cols], self.key_req)
        # (JUMP_EVERY) the jump read between the hand's readings: down where he asks for it now, his hand's crouch (its last
        # reading) kept where he does not
        read_between = who & ~reads_keys & (self.dice_u("jump between readings", np.arange(len(a))) < JUMP_EVERY)
        self.key_jump = read_between.copy()
        vertical_key = np.where(read_between, np.where(a[:, 2] == 1, 1, np.where(self.key_req[:, 2] == 2, 2, 0)), self.key_req[:, 2])
        self.stats["key_asked"] += int((((vertical_key == 1) != (self.key_last[:, 2] == 1)) & read_between).sum())
        a[:, key_cols] = np.where(who[:, None], self.key_req, a[:, key_cols])
        a[:, 2] = np.where(who, vertical_key, a[:, 2])
        self.key_tok = refill_keys(self.key_burst, self.key_rate, self.key_tok)    # (each seat's KEY_BURST and KEY_RATE)
        self.key_hold += 1
        if getattr(self, "wkey_hold", None) is None or len(self.wkey_hold) != len(a):
            self.wkey_hold = np.full(len(a), 4, np.int64)
        fingers_before = None
        key_sets_on = self.seat("KEY_SETS")
        if key_sets_on.any() and self.training_books and getattr(self, "_ks_drawn", None) is not None and len(self._ks_drawn) == len(a):   # (KEY_SETS) the fingers' state
            fingers_before = _KeyState(self, len(KEY_SET_OUTS), who)    # before they act, for the counterfactual draws (_key_sets; W-243: only
            #                                                    where the training's books are kept: the trainer alone reads key_set)
        self._fingers(self, a, who, reads_keys, True)
        if fingers_before is not None:
            self.key_set = self._key_sets(fingers_before, a, who)
        self._ks_drawn = None

    def _fingers(self, S, a, who, dec, book):
        """(limit_keys) the fingers act on the request a (in place: a[:, :3], a[:, 5:9] and a[:, 6] become what is played), from the
        state in S: the simulator itself (book True: the state moves and every action is booked), or (KEY_SETS, book False) a copy of
        its state before the fingers act (_KeyState), for the draws he did not make. One code path for both."""
        ready = S.key_hold >= FINGER_HOLD[None, :]
        last_keys = S.key_last
        seat_counts = getattr(self, "seat_keys", None) if book else None

        def act(finger, wants):
            """the fingers that act now among those that want to; books the action"""
            ok = who & wants & ready[:, finger] & (S.key_tok >= 1.0)
            S.key_tok[ok] -= 1.0
            S.key_hold[ok, finger] = 0
            ready[ok, finger] = False
            if book:
                self.stats["key_changes"] += int(ok.sum())
                self.stats["key_blocked"] += int((who & wants & ~ok).sum())
            if seat_counts is not None:                     # (a check's readouts) by seat: made, refused
                seat_counts[:len(ok), 0] += ok
                seat_counts[:len(ok), 1] += who & wants & ~ok
            return ok

        # thumb: jump key down or up
        jump_down, jump_wanted = last_keys[:, 2] == 1, a[:, 2] == 1
        jump_played = np.where(act(THUMB, jump_down != jump_wanted), jump_wanted, jump_down)
        if book and "jump_every" in self.stats:            # (JUMP_EVERY) the thumb's presses and releases, between the hand's readings and on them
            read_between = who & ~dec & self.key_jump
            self.stats["jump_every"] += np.array(
                [
                    read_between.sum(),
                    (read_between & jump_played & ~jump_down).sum(),
                    (who & dec & jump_played & ~jump_down).sum(),
                    (read_between & ~jump_played & jump_down).sum(),
                    (who & dec & ~jump_played & jump_down).sum(),
                ],
                np.float64,
            )
        # index finger: a weapon key first, then strafe right (the weapon keys on their own 100 ms hold, off the D strafe finger)
        weapon_wanted = (a[:, 6] > 0) & (a[:, 6] - 1 != S.weapon)
        S.wkey_hold += 1
        weapon_pressed = who & weapon_wanted & (S.wkey_hold >= 4)
        S.wkey_hold[weapon_pressed] = 0
        if book:
            self.stats["key_changes"] += int(weapon_pressed.sum())
            self.stats["key_blocked"] += int((who & weapon_wanted & ~weapon_pressed).sum())
        if seat_counts is not None:                         # (a check's readouts) by seat: made, refused
            seat_counts[:len(weapon_pressed), 0] += weapon_pressed
            seat_counts[:len(weapon_pressed), 1] += who & weapon_wanted & ~weapon_pressed
        a[:, 6] = np.where(who & weapon_wanted & ~weapon_pressed, 0, a[:, 6])
        right_down, right_wanted = last_keys[:, 1] == 2, a[:, 1] == 2
        right_played = np.where(act(INDEX, right_down != right_wanted), right_wanted, right_down)
        # ring finger: strafe left
        left_down, left_wanted = last_keys[:, 1] == 0, a[:, 1] == 0
        left_played = np.where(act(RING, left_down != left_wanted), left_wanted, left_down)
        # middle finger: forward and back; a reversal first lets go
        forward_now, forward_wanted = last_keys[:, 0], a[:, 0].copy()
        forward_wanted = np.where((forward_now != 1) & (forward_wanted != 1) & (forward_now != forward_wanted), 1, forward_wanted)
        forward_played = np.where(act(MIDDLE, forward_now != forward_wanted), forward_wanted, forward_now)
        # little finger: crouch
        crouch_down, crouch_wanted = last_keys[:, 2] == 2, a[:, 2] == 2
        crouch_played = np.where(act(LITTLE, crouch_down != crouch_wanted), crouch_wanted, crouch_down)
        if a.shape[1] > 7:                                   # the walk key: the same finger, so not while it has just acted
            walk_wanted = a[:, 7] == 1
            walk_played = np.where(act(LITTLE, S.walk_last != walk_wanted), walk_wanted, S.walk_last)
            S.walk_last = np.where(who, walk_played, walk_wanted)
            a[:, 7] = S.walk_last
        # the right hand: fire (index finger) and zoom (middle finger); no shared budget, only the hold per finger
        S.mouse_hold += 1
        fire_wanted = a[:, 5] == 1
        fire_changed = who & (fire_wanted != S.fire_last) & (S.mouse_hold[:, 0] >= S.fire_hold)    # (each seat's FIRE_HOLD)
        S.mouse_hold[fire_changed, 0] = 0
        S.fire_last = np.where(who, np.where(fire_changed, fire_wanted, S.fire_last), fire_wanted)
        a[:, 5] = S.fire_last
        if a.shape[1] > 8:
            zoom_wanted = a[:, 8] == 1
            zoom_changed = who & (zoom_wanted != S.zoom) & (S.mouse_hold[:, 1] >= ZOOM_HOLD)
            S.mouse_hold[zoom_changed, 1] = 0
            S.zoom = np.where(who, np.where(zoom_changed, zoom_wanted, S.zoom), False)
            a[:, 8] = S.zoom
        strafe = np.where(left_played & ~right_played, 0, np.where(right_played & ~left_played, 2, 1))       # both down cancel out
        vertical = np.where(jump_played, 1, np.where(crouch_played, 2, 0))
        keys_played = _stack([forward_played, strafe, vertical], 1)
        keys_played = np.where(who[:, None], keys_played, a[:, :3])
        S.key_last[:] = keys_played
        a[:, :3] = keys_played

    def _key_sets(self, st, played, who):
        """(KEY_SETS) for each key output of KEY_SET_OUTS and each player: the bit mask of the values his draw could have taken
        and played the same as it did (bit v: drawing v would have played what was played), the other outputs' draws as they
        were. Every value of an output is tried from the drawn actions (step's _ks_drawn) through what turns a draw into a key
        before the fingers (walk_no_jump, the zoom kept off) and through the fingers' own code (_fingers) on the state they acted from
        (st). A finger that cannot act gives the whole mask (no choice); a free one his drawn value alone. A seat that is not
        his (who False) gets the whole mask. -> [players, len(KEY_SET_OUTS)] int64"""
        n = len(played)
        base = np.asarray(self._ks_drawn, np.int64)
        tags = [(j_, v_) for j_ in KEY_SET_OUTS for v_ in range(ACTION_DIMS[j_])]
        A = np.repeat(base[None], len(tags), 0)
        for t_, (j_, v_) in enumerate(tags):
            A[t_, :, j_] = v_
        A = A.reshape(len(tags) * n, -1)
        walk_no_jump(A)
        if A.shape[1] > 8:
            A[:, 8] = 0
        whoT = np.tile(np.asarray(who, bool), len(tags))
        st.tile(len(tags))
        self._fingers(st, A, whoT, None, False)
        A = A.reshape(len(tags), n, -1)
        wpn_ = np.asarray(st.weapon, np.int64).reshape(len(tags), n)[0]

        def key_(x_, j_):                                    # (the weapon key: the key pressed, or none: drawing his weapon in hand is no
            if j_ != 6:                                      # press, as drawing none; every other output: the key as played)
                return x_[:, j_]
            return np.where((x_[:, 6] > 0) & (x_[:, 6] - 1 != wpn_), x_[:, 6], 0)
        out = np.zeros((n, len(KEY_SET_OUTS)), np.int64)
        for t_, (j_, v_) in enumerate(tags):
            out[:, KEY_SET_OUTS.index(j_)] |= (key_(A[t_], j_) == key_(played, j_)).astype(np.int64) << v_
        full_ = np.array([(1 << ACTION_DIMS[j_]) - 1 for j_ in KEY_SET_OUTS], np.int64)
        drawn_ = np.stack([np.left_shift(np.int64(1), base[:, j_]) for j_ in KEY_SET_OUTS], 1)
        out = np.where(self.seat("KEY_SETS")[:n, None], out, drawn_)    # (a seat with KEY_SETS off: his drawn value alone, every draw a choice)
        mine_ = np.asarray(who, bool)
        lo_ = getattr(self, "legs_on", None)                 # (a seat his legs moved this frame: the keys were theirs, not his draws)
        if lo_ is not None and len(lo_) == n:
            mine_ = mine_ & ~np.asarray(lo_, bool)
        return np.where(mine_[:, None], out, full_[None, :])

    def _step_take_actions(self, rec):
        """Takes the actions: the near-miss budget refilled and the contest books begun, the keep column cut off, the scripted
        seats' actions and the legs' network's, walk-and-jump counted, the fingers' limits.
        Reads from the step's record: actions
        Hands on: act, n_seats, seat_ids
        Changes on the game: _ks_drawn, keep_in, nm_bud, nm_pay, stats"""
        rec.act = np.array(rec.actions, copy=True)
        rec.n_seats = self.n
        self.keep_in = None                                  # the keep column, if the caller sent one
        if NEAR_MISS:                                        # this frame's near misses; each shooter's budget refilled (at most one a second)
            if len(self.nm_pay) != rec.n_seats:
                self.nm_pay, self.nm_bud = np.zeros(rec.n_seats, np.float64), np.ones(rec.n_seats, np.float64)
            self.nm_pay[:] = 0.0
            self.nm_bud = np.minimum(1.0, self.nm_bud + DT)
        if CONTEST:                                          # the contest pay's books: this frame
            self._cb_begin()
        if rec.act.ndim == 2 and rec.act.shape[1] == len(ACTION_DIMS) + 1:
            self.keep_in = rec.act[:, -1].astype(np.int64)
            rec.act = rec.act[:, :-1]
        if self.seat("KEY_SETS").any():                      # (KEY_SETS) his draws as they came, for the fingers' counterfactual (_key_sets)
            self._ks_drawn = rec.act.copy()
        rec.seat_ids = np.arange(rec.n_seats)
        scripted = np.nonzero(self.script > 0)[0]
        if len(scripted):
            rec.act[scripted] = self._script_actions(scripted)
        if rec.act.shape[1] > LEGS_HEAD:
            self._legs_step(rec.act)
        if rec.act.shape[1] > 7:                             # (walk and jump both asked by a policy seat: counted; walk_no_jump lets the jump go)
            walk_and_jump = (rec.act[:, 7] == 1) & (rec.act[:, 2] == 1) & (self.script == 0)
            self.stats["walk_jump"] += int(walk_and_jump.sum())
            walk_no_jump(rec.act)
        if self.key_limits:
            self.limit_keys(rec.act)
