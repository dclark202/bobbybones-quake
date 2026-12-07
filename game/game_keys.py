"""(carry stage 4) his keys: the fingers' limits, what a locked finger allows: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameKeysPart:
    """his keys: the fingers' limits, what a locked finger allows"""

    def limit_keys(self, a, who=None):
        """finger limits (see FINGER_HOLD): turns the requested keys and weapon choice into what one hand can do.
        Changes a[:, :3] and a[:, 6] in place."""
        if who is None:
            who = self.script == 0
        self.key_tick += 1                                  # the left hand decides every KEY_EVERY frames (staggered by player): ten times a second at the default 4; every frame (40 a second) with KEY_EVERY=1 (3.0a)
        if True and a.shape[1] > 8:                      # (ZOOM_OFF) his zoom choice is always "off"
            a[:, 8] = np.where(who, 0, a[:, 8])
        dec = ((self.key_tick + np.arange(len(a))) % KEY_EVERY == 0) | ~who
        self.key_dec = dec.copy()                           # (the trainer credits the keys and the weapon key on these frames only)
        cols = [0, 1, 2, 6]
        self.stats["key_asked"] += int(((a[:, :3] != self.key_last) & who[:, None] & dec[:, None]).sum())
        self.key_req = np.where(dec[:, None], a[:, cols], self.key_req)
        if True and getattr(self, "je_rng", None) is not None:      # (JUMP_EVERY) the jump read between the hand's readings: down where he
            btw_ = who & ~dec & (self.je_rng.random(len(a)) < JUMP_EVERY)   # asks for it now, his hand's crouch (its last reading) kept
            self.key_jump = btw_.copy()                      # where he does not
            v_ = np.where(btw_, np.where(a[:, 2] == 1, 1, np.where(self.key_req[:, 2] == 2, 2, 0)), self.key_req[:, 2])
            self.stats["key_asked"] += int((((v_ == 1) != (self.key_last[:, 2] == 1)) & btw_).sum())
            a[:, cols] = np.where(who[:, None], self.key_req, a[:, cols])
            a[:, 2] = np.where(who, v_, a[:, 2])
        else:
            a[:, cols] = np.where(who[:, None], self.key_req, a[:, cols])
        self.key_tok = np.minimum(KEY_BURST, self.key_tok + KEY_RATE * DT).astype(np.float32)
        self.key_hold += 1
        if True and (getattr(self, "wkey_hold", None) is None or len(self.wkey_hold) != len(a)):
            self.wkey_hold = np.full(len(a), 4, np.int64)
        ks_ = None
        if KEY_SETS and getattr(self, "_ks_drawn", None) is not None and len(self._ks_drawn) == len(a):   # (KEY_SETS) the fingers' state
            ks_ = _KeyState(self, len(KEY_SET_OUTS), who)    # before they act, for the counterfactual draws (_key_sets)
        self._fingers(self, a, who, dec, True)
        if ks_ is not None:
            self.key_set = self._key_sets(ks_, a, who)
        self._ks_drawn = None

    def _fingers(self, S, a, who, dec, book):
        """(limit_keys) the fingers act on the request a (in place: a[:, :3], a[:, 5:9] and a[:, 6] become what is played), from the
        state in S: the simulator itself (book True: the state moves and every action is booked), or (KEY_SETS, book False) a copy of
        its state before the fingers act (_KeyState), for the draws he did not make. One code path for both."""
        ready = S.key_hold >= FINGER_HOLD[None, :]
        last = S.key_last
        sk_ = getattr(self, "seat_keys", None) if book else None

        def act(finger, wants):
            """the fingers that act now among those that want to; books the action"""
            ok = who & wants & ready[:, finger] & (S.key_tok >= 1.0)
            S.key_tok[ok] -= 1.0
            S.key_hold[ok, finger] = 0
            ready[ok, finger] = False
            if book:
                self.stats["key_changes"] += int(ok.sum())
                self.stats["key_blocked"] += int((who & wants & ~ok).sum())
            if sk_ is not None:                              # (3.0b, a check's readouts) by seat: made, refused
                sk_[:len(ok), 0] += ok
                sk_[:len(ok), 1] += who & wants & ~ok
            return ok

        # thumb: jump key down or up
        j_now, j_want = last[:, 2] == 1, a[:, 2] == 1
        j_new = np.where(act(THUMB, j_now != j_want), j_want, j_now)
        if book and True and "jump_every" in self.stats:   # (JUMP_EVERY) the thumb's presses and releases, between the hand's readings and on them
            btw_ = who & ~dec & self.key_jump
            self.stats["jump_every"] += np.array([btw_.sum(), (btw_ & j_new & ~j_now).sum(), (who & dec & j_new & ~j_now).sum(),
                                                  (btw_ & ~j_new & j_now).sum(), (who & dec & ~j_new & j_now).sum()], np.float64)
        # index finger: a weapon key first, then strafe right (WKEY_FREE: weapon keys on own 100 ms hold, off the D strafe finger)
        w_want = (a[:, 6] > 0) & (a[:, 6] - 1 != S.weapon)
        S.wkey_hold += 1
        w_ok = who & w_want & (S.wkey_hold >= 4)
        S.wkey_hold[w_ok] = 0
        if book:
            self.stats["key_changes"] += int(w_ok.sum())
            self.stats["key_blocked"] += int((who & w_want & ~w_ok).sum())
        if sk_ is not None:                              # (3.0b, a check's readouts) by seat: made, refused
            sk_[:len(w_ok), 0] += w_ok
            sk_[:len(w_ok), 1] += who & w_want & ~w_ok
        a[:, 6] = np.where(who & w_want & ~w_ok, 0, a[:, 6])
        d_now, d_want = last[:, 1] == 2, a[:, 1] == 2
        d_new = np.where(act(INDEX, d_now != d_want), d_want, d_now)
        # ring finger: strafe left
        l_now, l_want = last[:, 1] == 0, a[:, 1] == 0
        l_new = np.where(act(RING, l_now != l_want), l_want, l_now)
        # middle finger: forward and back; a reversal first lets go
        f_now, f_want = last[:, 0], a[:, 0].copy()
        f_want = np.where((f_now != 1) & (f_want != 1) & (f_now != f_want), 1, f_want)
        f_new = np.where(act(MIDDLE, f_now != f_want), f_want, f_now)
        # little finger: crouch
        c_now, c_want = last[:, 2] == 2, a[:, 2] == 2
        c_new = np.where(act(LITTLE, c_now != c_want), c_want, c_now)
        if a.shape[1] > 7:                                   # the walk key: the same finger, so not while it has just acted
            w_want = a[:, 7] == 1
            w_new = np.where(act(LITTLE, S.walk_last != w_want), w_want, S.walk_last)
            S.walk_last = np.where(who, w_new, w_want)
            a[:, 7] = S.walk_last
        # the right hand: fire (index finger) and zoom (middle finger); no shared budget, only the hold per finger
        S.mouse_hold += 1
        f_want = a[:, 5] == 1
        f_ok = who & (f_want != S.fire_last) & (S.mouse_hold[:, 0] >= MOUSE_HOLD[0])
        S.mouse_hold[f_ok, 0] = 0
        S.fire_last = np.where(who, np.where(f_ok, f_want, S.fire_last), f_want)
        a[:, 5] = S.fire_last
        if a.shape[1] > 8:
            z_want = a[:, 8] == 1
            z_ok = who & (z_want != S.zoom) & (S.mouse_hold[:, 1] >= MOUSE_HOLD[1])
            S.mouse_hold[z_ok, 1] = 0
            S.zoom = np.where(who, np.where(z_ok, z_want, S.zoom), False)
            a[:, 8] = S.zoom
        strafe = np.where(l_new & ~d_new, 0, np.where(d_new & ~l_new, 2, 1))       # both down cancel out
        vert = np.where(j_new, 1, np.where(c_new, 2, 0))
        new = _stack([f_new, strafe, vert], 1)
        new = np.where(who[:, None], new, a[:, :3])
        S.key_last[:] = new
        a[:, :3] = new

    def _key_sets(self, st, played, who):
        """(KEY_SETS) for each key output of KEY_SET_OUTS and each player: the bit mask of the values his draw could have taken
        and played the same as it did (bit v: drawing v would have played what was played), the other outputs' draws as they
        were. Every value of an output is tried from the drawn actions (step's _ks_drawn) through what turns a draw into a key
        before the fingers (WALK_NO_JUMP, ZOOM_OFF) and through the fingers' own code (_fingers) on the state they acted from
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
        if True and A.shape[1] > 8:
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
        actions = rec.actions
        a = np.array(actions, copy=True)
        n = self.n
        self.keep_in = None                                  # (1.4c) the keep column, if the caller sent one
        if NEAR_MISS:                                        # (2.2b) this frame's near misses; each shooter's budget refilled (at most one a second)
            if len(self.nm_pay) != n:
                self.nm_pay, self.nm_bud = np.zeros(n, np.float64), np.ones(n, np.float64)
            self.nm_pay[:] = 0.0
            self.nm_bud = np.minimum(1.0, self.nm_bud + DT)
        if CONTEST:                                          # (2.2c) the contest pay's books: this frame
            self._cb_begin()
        if a.ndim == 2 and a.shape[1] == len(ACTION_DIMS) + 1:
            self.keep_in = a[:, -1].astype(np.int64)
            a = a[:, :-1]
        if KEY_SETS:                                         # (KEY_SETS) his draws as they came, for the fingers' counterfactual (_key_sets)
            self._ks_drawn = a.copy()
        ar = np.arange(n)
        sc = np.nonzero(self.script > 0)[0]
        if len(sc):
            a[sc] = self._script_actions(sc)
        if True and a.shape[1] > LEGS_HEAD:
            self._legs_step(a)
        if a.shape[1] > 7:                                   # (walk and jump both asked by a policy seat: counted; WALK_NO_JUMP lets the jump go)
            wj_ = (a[:, 7] == 1) & (a[:, 2] == 1) & (self.script == 0)
            self.stats["walk_jump"] += int(wj_.sum())
            walk_no_jump(a)
        if self.key_limits:
            self.limit_keys(a)
        rec.act, rec.seat_ids, rec.n_seats = a, ar, n

