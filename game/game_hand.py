"""(carry stage 4) his hand and eyes: the mouse, the pad, the sight error, the flinch, the perceived speed and range: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameHandPart:
    """his hand and eyes: the mouse, the pad, the sight error, the flinch, the perceived speed and range"""

    def _hand_band(self, who):
        """(HAND_BAND) players who: their view's velocity (hb) one frame on toward the hand's (mv) through a first-order
        low-pass whose cutoff is HB_FC + HB_BETA x |hb| Hz (|hb| in degrees a frame), per axis. -> hb (all players).
        step() and the plugins' drive() call it after the flick cap, before the hand noise"""
        same_ = (self.hb * self.mv) >= 0.0
        eff_ = np.where(same_, np.abs(self.hb), (1.0 - HB_CODIR) * np.abs(self.hb))
        fc = HB_FC + HB_BETA * eff_
        k = (1.0 - np.exp(-2.0 * np.pi * fc * DT)).astype(np.float32)
        new = self.hb + k * (self.mv - self.hb)
        self.hb = np.where(np.asarray(who, bool)[:, None], new, self.hb).astype(np.float32)
        return self.hb

    def _evd(self, key, x):
        """(EVT_DELAY) x (one row a player) as it was his reaction delay ago (the pick observe() set: _evd_pick into a
        history of _evd_keep frames, the oldest standing for the frames before it). Called once a frame per key, by observe()"""
        H_ = self.evd_hist.setdefault(key, [])
        H_.append(np.array(x, copy=True))
        K_ = self._evd_keep
        while len(H_) > K_:
            H_.pop(0)
        while len(H_) < K_:
            H_.insert(0, H_[0])
        x_ = np.asarray(x)
        return np.stack(H_, 0)[self._evd_pick, np.arange(len(x_))].astype(x_.dtype)

    def pad_turn(self, turn, dpit, lift, zs, who):
        """the mouse pad (see PAD_DEG): what is left of this frame's view movement. turn, dpit in degrees, lift =
        he asks to lift the mouse, zs = zoom scale (zoomed, the same hand movement turns the view less), who = the
        players it applies to"""
        if not self.pad_on:
            return turn, dpit
        half = PAD_DEG / 2.0
        air = (self.pad_lift > 0) & who
        self.pad_lift = np.where(air, self.pad_lift - 1, self.pad_lift)
        self.pad = np.where(air & (self.pad_lift == 0), 0.0, self.pad).astype(np.float32)    # set down in the middle
        hand = turn / zs                                     # how far the hand would move
        new = self.pad + np.where(air, 0.0, hand)
        over = (np.abs(new) > half) & who & ~air
        new = _clip(new, -half, half)
        moved = np.where(who & ~air, (new - self.pad) * zs, np.where(who, 0.0, turn))
        self.pad = np.where(who, new, self.pad).astype(np.float32)
        start = who & ~air & (over | (lift & (np.abs(self.pad) > 0.15 * half)))
        self.pad_lift = np.where(start, PAD_LIFT, self.pad_lift)
        return moved.astype(np.float32), np.where(air, 0.0, dpit).astype(np.float32)

    def _eye(self, s):
        e = s[:, :3].copy()
        e[:, 2] += np.where(self.duck[:len(e)], VIEW_H_DUCK, VIEW_H)
        return e

    def fov(self):
        """half-width and half-height of each player's view (radians) and the cosine of his sight cone"""
        z = np.where(self.zoom, ZOOM, 1.0)
        return FOV_H * z, FOV_V * z, np.cos(np.radians(55.0) * z)


    def _vel_percept(self, v):
        """(VEL_FIX) the enemy's velocity as he reads it: times a drifting scale error (VEL_WEBER, VEL_TAU), a speed below
        VEL_MIN read as none. Keeps the error (vf_w); called once a frame by observe()"""
        n = len(v)
        if getattr(self, "vf_w", None) is None or len(self.vf_w) != n:
            self.vf_w = np.zeros(n, np.float32)
        rho = math.exp(-DT / max(VEL_TAU, 1e-3))
        self.vf_w = (rho * self.vf_w + math.sqrt(1.0 - rho * rho) * VEL_WEBER * self.rng.normal(0, 1, n)).astype(np.float32)
        v = np.asarray(v, np.float32) * (1.0 + self.vf_w)[:, None]
        return v.astype(np.float32)

    def _sa(self, name):
        """(SEAT_AIM, branch aim2) a check that seats two aim models: env.seat_aim = {name: one value a seat} for the names of
        SEAT_AIM; a name it does not hold, or seat_aim None (the default): the module's value (PERCEPT_SIGMA: the
        simulator's own percept_sigma), so nothing changes. To seat the old model beside AIM2 the module runs with AIM2,
        AIM2_SPLIT and AIM2_FOCUS on and the old seats get AIM2_W 0, AIM2_SPLIT_W 0, AIM2_FOCUS_GAIN 2, AIM2_FOCUS_SIG 1,
        AIM2_FLINCH 0 (the blend's start: the old model exactly, section 7 of docs/v0.5.2/AIM_MODEL.md)"""
        sa = getattr(self, "seat_aim", None)
        if sa is not None and name in sa:
            return np.asarray(sa[name], np.float64)[:self.n]
        return self.percept_sigma if name == "PERCEPT_SIGMA" else globals()[name]

    def _aim2_note(self, eye, n):
        """(AIM2) keeps a frame of his view (yaw, elevation) and of the true bearing to the enemy's acquired place (self.known,
        as opp_hist keeps it), with the acquired flag: the slip and the eccentricity are read from it at his read delay.
        observe() calls it every frame (the plugins too, through observe()); aim2_clear() empties it"""
        if getattr(self, "a2_hist", None) is None:
            self.a2_hist = []
        tb_ = self.known[:n] + np.array([0, 0, 4.0], np.float32) - eye
        by_ = np.degrees(np.arctan2(tb_[:, 1], tb_[:, 0]))
        bp_ = np.degrees(np.arctan2(tb_[:, 2], np.hypot(tb_[:, 0], tb_[:, 1]) + 1e-6))
        row_ = [np.asarray(self.yaw[:n], np.float64), -np.asarray(self.pitch[:n], np.float64), by_, bp_,
                np.asarray(self.acquired[:n], np.float64)]
        acq_ = np.asarray(self.acquired[:n], bool)
        if getattr(self, "a3_e", None) is None or len(self.a3_e) != n:
            self.a3_e = np.zeros((n, 2), np.float64)     # the eye's rate after the target's bearing, degrees a frame (yaw on the screen, up)
            self.a3_b = np.zeros((n, 2), np.float64)     # the bearing a frame ago
            self.a3_ok = np.zeros(n, bool)               # ... of an acquired enemy
            self.a3_run = np.zeros(n, np.float64)        # frames he has been acquired
        br_ = np.stack([((by_ - self.a3_b[:, 0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(bp_)), bp_ - self.a3_b[:, 1]], 1)
        two_ = acq_ & self.a3_ok
        br_ = np.where(two_[:, None], br_, 0.0)
        k_ = 1.0 - np.exp(-DT / np.asarray(self._sa("AIM3_PURSUIT_TAU"), np.float64))
        e_ = np.where(two_[:, None], self.a3_e + (k_[:, None] if np.ndim(k_) else k_) * (br_ - self.a3_e), 0.0)
        g_ = np.asarray(self._sa("AIM3_PURSUIT_GAIN"), np.float64)
        sl_ = br_ - (g_[:, None] if np.ndim(g_) else g_) * e_
        self.a3_run = np.where(acq_, self.a3_run + 1.0, 0.0)
        self.a3_e, self.a3_b, self.a3_ok = e_, np.stack([by_, bp_], 1), acq_
        row_ += [np.where(two_, np.hypot(sl_[:, 0], sl_[:, 1]) / DT, 0.0),
                 np.exp(-np.maximum(self.a3_run - 1.0, 0.0) * DT / np.asarray(self._sa("AIM3_FIX_TAU"), np.float64))]
        self.a2_hist.append(_stack(row_, 1))
        keep = max(self.react_frames + FOCUS_LOSS, self.vel_frames) + 3
        while len(self.a2_hist) > keep:
            self.a2_hist.pop(0)

    def aim2_clear(self):
        """(AIM2) no slip until two new frames: where a plugin clears opp_hist"""
        self.a2_hist = []
        self.a2_last = None
        if getattr(self, "a3_ok", None) is not None:         # (AIM3) the eye starts again
            self.a3_ok[:] = False
            self.a3_run[:] = 0.0
            self.a3_e[:] = 0.0

    def _aim2_err(self, n, pick, rf_):
        """(AIM2) the slip and eccentricity terms of the sight error (degrees, a player), as of his read delay: pick (the
        index into opp_hist each player reads, with focus) or rf_ (his delay in frames: one number or one a seat). Keeps
        a2_last = (slip deg/s, ecc deg, error) for the measurements"""
        H = self.a2_hist
        L = len(H)
        Lo = len(self.opp_hist)
        if pick is not None:
            back = (Lo - 1) - np.asarray(pick, np.int64)
        else:
            back = np.broadcast_to(np.asarray(rf_, np.int64), (n,)).copy()
        back = np.minimum(back, Lo - 1)
        i1 = (L - 1) - back
        i0 = i1 - 1
        ok = i0 >= 0
        h1 = _hist_pick(H, None, np.maximum(i1, 0))         # (_stack(H): L, n, 5, read at these rows)
        h0 = _hist_pick(H, None, np.maximum(i0, 0))
        w = lambda x: (x + 180.0) % 360.0 - 180.0
        sy = w(h1[:, 2] - h0[:, 2]) - w(h1[:, 0] - h0[:, 0])     # the target's turn across his view, a frame
        sp = (h1[:, 3] - h0[:, 3]) - (h1[:, 1] - h0[:, 1])
        both = ok & (h1[:, 4] > 0) & (h0[:, 4] > 0)
        slip = np.where(both, np.hypot(sy * np.cos(np.radians(h1[:, 3])), sp) / DT, 0.0)
        y1, e1, by, bp = (np.radians(h1[:, j]) for j in range(4))
        cosang = np.cos(e1) * np.cos(bp) * np.cos(by - y1) + np.sin(e1) * np.sin(bp)
        ecc = np.where((i1 >= 0) & (h1[:, 4] > 0), np.degrees(np.arccos(_clip(cosang, -1.0, 1.0))), 0.0)
        g_ = self._sa
        err = (np.minimum(g_("AIM2_C_SLIP") * np.maximum(0.0, slip - g_("AIM2_S0")), g_("AIM2_CAP_SLIP"))
               + np.minimum(g_("AIM2_C_ECC") * np.maximum(0.0, ecc - g_("AIM2_E0")), g_("AIM2_CAP_ECC")))
        if True and np.shape(H[-1])[-1] >= 7:                # (AIM3) the same two terms against the eye, blended by AIM3_W (_stack(H).shape[2])
            slip3 = np.where((i1 >= 0) & (h1[:, 4] > 0), h1[:, 5], 0.0)
            ecc3 = ecc * h1[:, 6]
            err3 = (np.minimum(g_("AIM2_C_SLIP") * np.maximum(0.0, slip3 - g_("AIM2_S0")), g_("AIM2_CAP_SLIP"))
                    + np.minimum(g_("AIM2_C_ECC") * np.maximum(0.0, ecc3 - g_("AIM2_E0")), g_("AIM2_CAP_ECC")))
            w3_ = g_("AIM3_W")
            err = (1.0 - w3_) * err + w3_ * err3
            self.a3_last = (slip3.astype(np.float32), ecc3.astype(np.float32), (err * (self.script[:n] == 0)).astype(np.float32))
        err = err * (self.script[:n] == 0)
        self.a2_last = (slip.astype(np.float32), ecc.astype(np.float32), err.astype(np.float32))
        return err.astype(np.float32)

    def _range_percept(self, known, eye, visible):
        """(RANGE_FIX) the place of an enemy in view moved along the line from his eyes by a drifting share of the distance
        (RANGE_WEBER, RANGE_TAU; at most half). Keeps the error (rf_e); called once a frame by observe()"""
        n = len(known)
        if getattr(self, "rf_e", None) is None or len(self.rf_e) != n:
            self.rf_e = np.zeros(n, np.float32)
        rho = math.exp(-DT / max(RANGE_TAU, 1e-3))
        self.rf_e = (rho * self.rf_e + math.sqrt(1.0 - rho * rho) * RANGE_WEBER * self.rng.normal(0, 1, n)).astype(np.float32)
        g_ = (np.asarray(visible, bool)[:n] & (self.script[:n] == 0)).astype(np.float32) * _clip(self.rf_e, -0.5, 0.5)
        self._rf_g = g_                                      # (AIM2_SPLIT: the same share for the world's place)
        return (known + (known - eye) * g_[:, None]).astype(np.float32)

    @staticmethod
    def _aim_at(e, p, yaw, pit):
        """degrees from his crosshair (yaw, pit in radians) to the points p seen from the eyes e: (yaw, pitch; + = left, down)"""
        to = p - e
        hd = np.hypot(to[..., 0], to[..., 1]) + 1e-6
        ey = np.degrees((np.arctan2(to[..., 1], to[..., 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
        ep = np.degrees(-np.arctan2(to[..., 2], hd) - pit)
        return ey, ep

    def _hand_step(self, done, died):
        """the weapon in his hand with nobody in view (see HAND_TEACH): what is kept for it and its counters, every frame
        and whatever the switch; with the switch the target of his next reading of the weapon key (self.hand_lab). Called at
        the end of step(), after the senses. Draws no random number and changes nothing the game reads."""
        n = self.n
        ar = np.arange(n)
        s, w = self.state, self.weapon
        new, died = np.asarray(done, bool), np.asarray(died, bool)
        v2_ = getattr(self, "vis2", None)                    # in view: any other member of his group
        inview = np.asarray(self.visible, bool) if v2_ is None else v2_.any(1)
        fr0 = np.where(new, 0, self.hand_fr)
        came = inview & (fr0 >= HAND_OUT_F)                  # an enemy comes into view after 1 s or more out of it
        fr = np.where(inview, 0, np.minimum(fr0 + 1, 1 << 30))
        ever = (self.hand_ever & ~new) | inview
        # a hold, as tools/pro_yardsticks.py's: within HAND_HOLD_R of where the stretch began, nobody in view, a big weapon in hand
        okh = (self.hp > 0) & ~inview & ((w == RL) | (w == RG) | (w == LG))
        anew = ~okh | new | died | (_norm(s[:, :3] - self.hand_p0, axis=1) > HAND_HOLD_R)
        self.hand_p0 = np.where(anew[:, None], s[:, :3], self.hand_p0).astype(np.float32)
        self.hand_a0 = np.where(anew, okh, self.hand_a0)
        hf = np.where(anew, 0, self.hand_hf + 1)
        holding = okh & (hf >= HAND_HOLD_F)
        state = np.where(holding, 1, np.where(np.hypot(s[:, 3], s[:, 4]) >= HAND_TRAVEL, 0, 2))
        band = np.where(~ever, 3, np.where(fr < HAND_BAND_F[0], 0, np.where(fr < HAND_BAND_F[1], 1, 2)))
        grp = ar // (self._others_arr().shape[1] + 1)
        game = ((self.script == 0) & (self.hp > 0) & (self.kind[grp] == NORMAL) & (self.mode[grp] < 0) & (self.run_k < 0)
                & ~self.jrun)                                # a network's seat, alive, in a game
        quiet = game & ~inview & (fr >= HAND_OUT_F)
        cnt = self._counted(ar)
        st_ = self.stats
        q = quiet & cnt
        # qhand: a frame waits HAND_HOLD_F frames before it is counted; a stretch that becomes a hold meanwhile was one from its first frame
        bp = self.hand_bp
        old = self.hand_buf[bp]
        st_["qhand"] += np.bincount(old[old >= 0], minlength=3 * 4 * NW).reshape(3, 4, NW)
        self.hand_buf[bp] = np.where(q, (state * 4 + band) * NW + w, -1)
        self.hand_bp = bp = (bp + 1) % (HAND_HOLD_F + 1)     # (now the oldest frame kept: HAND_HOLD_F frames ago)
        c = np.nonzero(okh & (hf == HAND_HOLD_F))[0]         # a hold is known now
        if len(c):
            B = self.hand_buf[:, c]
            H = np.where(B >= 0, B % (4 * NW) + 4 * NW, B)   # the same band and weapon, the state "holding"
            H[bp] = np.where(self.hand_a0[c], H[bp], B[bp])  # (the stretch's first frame only if he could hold on it)
            self.hand_buf[:, c] = H
        st_["qhand_meet"] += np.bincount(w[came & game & cnt], minlength=NW)
        st_["qhand_sw"] += np.array([int((q & (w != self.hand_wp) & (self.hand_wp >= 0) & ~died & ~new).sum()), int(q.sum())], np.float64)
        lab = np.zeros((n, 1 + NW), np.float32)
        if self.hand_tab is not None:
            row = holding.astype(np.int64)                   # the lesson's row: a hold's, else the travelling row
            pi = np.where(self.has & (self.ammo > 0), self.hand_tab[row, band], 0.0).astype(np.float64)   # the pros' shares of what he owns
            elig = quiet & ever & ((pi > 0).sum(1) >= 2)
            pi = pi / np.maximum(pi.sum(1), 1e-12)[:, None]
            e = np.nonzero(elig & cnt)[0]
            if len(e):
                st_["qhand_on"] += np.bincount((row[e] * 4 + band[e]) * NW + w[e], minlength=2 * 4 * NW).reshape(2, 4, NW)
                np.add.at(st_["qhand_pro"], (row[e], band[e]), pi[e])
        self.hand_lab = lab
        self.hand_fr, self.hand_ever, self.hand_hf, self.hand_wp = fr, ever, hf, w.copy()
        self.hand_state, self.hand_band, self.hand_quiet = state, band, quiet

    def _setup_hand_and_hops(self, su):
        """The weapon in his hand with nobody in view (the pros' table and its state), the hop pay's state, the jump-every
        counters and their random stream.
        Reads from the set-up's record: bsp, seats, seed
        Sets on the game: hand_a0, hand_band, hand_bp, hand_buf, hand_ever, hand_fr, hand_hf, hand_lab, hand_p0, hand_quiet, hand_state,
            hand_tab, hand_wp, hc_best, hc_gnd, hc_len, hc_sp, hop_best, hop_gnd, hop_k, hop_sp, hop_sum, je_rng, key_jump, stats"""
        bsp, n, seed = su.bsp, su.seats, su.seed
        # (HAND_TEACH) the weapon in his hand with nobody in view: the pros' table for this map, what is kept a player, the counters
        self.hand_tab = None                                # [state, band, weapon] the pros' shares (None: no sim/pro_hand.json)
        hnd_f = os.path.join(_paths.SIM, "pro_hand.json")
        if os.path.exists(hnd_f):
            with open(hnd_f, encoding="utf-8") as hnd_h:
                hnd_t = json.load(hnd_h)
            hnd_m = hnd_t["maps"].get(os.path.splitext(os.path.basename(bsp))[0].lower()) or hnd_t["maps"]["all"]
            self.hand_tab = np.zeros((2, 4, NW), np.float32)
            self.hand_tab[:, :, [WEAPONS.index(w_) for w_ in hnd_t["weapons"]]] = np.array(hnd_m["share"], np.float32)
        assert not False or self.hand_tab is not None, "HAND_TEACH=1 needs sim/pro_hand.json (tools/pro_hand.py)"
        self.hand_fr = np.zeros(n, np.int64)                # frames since an enemy was last in his view (in a new round: since it began)
        self.hand_ever = np.zeros(n, bool)                  # an enemy has been in his view in this round
        self.hand_p0 = np.zeros((n, 3), np.float32)         # where his standing stretch began, and its frames (a hold from HAND_HOLD_F on)
        self.hand_hf = np.zeros(n, np.int64)
        self.hand_a0 = np.zeros(n, bool)                    # ... he could hold on the stretch's first frame (it is the hold's first then)
        self.hand_buf = np.full((HAND_HOLD_F + 1, n), -1, np.int64)   # the last frames' places in qhand, until it is known whether they
        self.hand_bp = 0                                    # were in a hold (-1: a frame that is not counted); where the oldest is
        self.hand_wp = np.full(n, -1, np.int64)             # the weapon in his hand a frame ago
        self.hand_state = np.full(n, 2, np.int64)           # this frame: 0 travelling, 1 holding, 2 neither; the band; nobody in view
        self.hand_band = np.full(n, 3, np.int64)            # for 1 s or more in a game on a network's seat (for the checks)
        self.hand_quiet = np.zeros(n, bool)
        self.hand_lab = np.zeros((n, 1 + NW), np.float32)   # the target of his next reading of the weapon key (zeros: no label)
        self.stats["qhand"], self.stats["qhand_meet"], self.stats["qhand_sw"] = np.zeros((3, 4, NW)), np.zeros(NW), np.zeros(2)
        self.stats["qhand_on"], self.stats["qhand_pro"] = np.zeros((2, 4, NW)), np.zeros((2, 4, NW))
        # HOP_PAY: what it paid, take-offs that paid, his take-offs with nobody in view, chains begun
        self.stats["hop_pay"], self.stats["hop_n"], self.stats["hop_takeoffs"], self.stats["hop_chains"] = 0.0, 0, 0, 0
        self.hop_best = np.zeros(n, np.float32)             # ... the best take-off speed of his chain of hops (0: no take-off yet)
        self.hop_sum = np.zeros(n, np.float32)              # ... what the chain has paid him
        self.hop_gnd = np.zeros(n, np.int64)                # ... his frames on the ground since he landed
        self.hop_k = np.zeros(n, np.int64)                  # ... the chain's take-offs so far that could be paid
        self.hop_sp = np.zeros(n, np.float32)               # ... his speed over the ground a frame ago
        self.hc_len = np.zeros(n, np.int64)                 # (HOP_CHAIN) the hops of his chain so far (0: none)
        self.hc_best = np.zeros(n, np.float32)              # ... its best take-off speed over the ground
        self.hc_gnd = np.zeros(n, np.int64)                 # ... his frames on the ground since he landed
        self.hc_sp = np.zeros(n, np.float32)                # ... his speed over the ground a frame ago
        self.key_jump = np.zeros(n, bool)                   # (JUMP_EVERY) this frame his jump was read between the hand's readings
        self.je_rng = None
        self.stats["jump_every"] = np.zeros(len(JE_COLS))
        self.je_rng = np.random.default_rng(seed + 7771)  # (its own stream: the simulator's own draws are as without it)

    def _step_keys_mouse_and_weapon(self, rec):
        """The hand: the movement keys (walk, crouch) and fire, nothing pressed for a body waiting to respawn; the mouse's turn
        with its smoothing, the hand's limits and noise; the weapon key (a change waits for the reload).
        Reads from the step's record: act, n_seats, seat_ids
        Hands on: duck_at_start, duck_before, fire, jerk, moves, pitch_turn, state_before, switched, waiting, walk, yaw_turn
        Changes on the game: cmd, cool, duck, mv, rev_wait, script, stats, turn_dir, weapon"""
        a, ar, n = rec.act, rec.seat_ids, rec.n_seats
        walk = (a[:, 7] == 1) & (not self.no_walk)
        key = np.where(walk, WALK, 127).astype(np.int32)   # walking: slower and silent
        fwd = (a[:, 0].astype(np.int32) - 1) * key
        side = (a[:, 1].astype(np.int32) - 1) * key
        jump = np.where(a[:, 2] == 1, 127, np.where(a[:, 2] == 2, -127, 0)).astype(np.int32)   # jump / crouch
        hs_duck0 = self.duck.copy()     # (FIRE_QL) the crouch each had at the frame's start
        was_duck = self.duck.copy()
        self.duck = (a[:, 2] == 2) & (self.hp > 0)
        fire = a[:, 5] == 1
        out_ = (self.rsp_wait > 0)   # (RESPAWN_QL) waiting to respawn: nothing he presses has an effect
        if out_ is not None and out_.any():
            fwd, side, jump, fire = np.where(out_, 0, fwd), np.where(out_, 0, side), np.where(out_, 0, jump), fire & ~out_
            self.stats["rsp_wait_frames"] += int(out_.sum())
        prev = self.state.copy()
        # mouse: the chosen turn speed is followed with a little inertia; jerky commands cost a little
        cmd = _stack([TURN[a[:, 3]], PITCH[a[:, 4]]], 1)
        cmd = cmd * np.where(self.zoom, ZOOM, 1.0).astype(np.float32)[:, None]      # zoomed: the same hand movement turns less
        if out_ is not None and out_.any():                  # (RESPAWN_QL) ... nor his mouse
            cmd = np.where(out_[:, None], 0.0, cmd).astype(cmd.dtype)
        jerk = np.abs(cmd - self.cmd).sum(1)
        if out_ is not None:                                 # (RESPAWN_QL: and costs nothing)
            jerk = np.where(out_, 0.0, jerk).astype(jerk.dtype)
        self.cmd = cmd
        sg_ = np.sign(cmd[:, 0])
        ch_ = (sg_ != 0) & (self.turn_dir != 0) & (sg_ != self.turn_dir)
        self.rev_wait = np.where(ch_, self.t_rev, np.maximum(0.0, self.rev_wait - 1.0)).astype(np.float32)
        self.turn_dir = np.where(sg_ != 0, sg_, self.turn_dir).astype(np.float32)
        sm = np.where(np.abs(cmd) <= 1.0, MOUSE_SMOOTH_FINE, MOUSE_SMOOTH)   # small corrections follow faster
        sm = np.where(np.abs(cmd) <= np.where(self.zoom, ZOOM, 1.0)[:, None] + 1e-6, MOUSE_SMOOTH_FINE, MOUSE_SMOOTH)
        self.mv = sm * self.mv + (1.0 - sm) * cmd
        if self.human_aim:
            zs = np.where(self.zoom, ZOOM, 1.0).astype(np.float32)
            self.mv[:, 0] = _clip(self.mv[:, 0], -TURN_CAP * zs, TURN_CAP * zs)
            v_ = np.where((self.script > 0)[:, None], self.mv, self._hand_band(self.script == 0))
            mn_, mb_ = self._sa("MOTOR_NOISE"), self._sa("MOTOR_BASE")
            mn_, mb_ = (mn_[:, None] if np.ndim(mn_) else mn_), (mb_[:, None] if np.ndim(mb_) else mb_)
            jit = self.rng.normal(0, 1, self.mv.shape).astype(np.float32) * (mn_ * np.abs(v_) + mb_ * zs[:, None])
            jit[self.script > 0] = 0.0
            turn, dpit = v_[:, 0] + jit[:, 0], v_[:, 1] + jit[:, 1]
            turn, dpit = self.pad_turn(turn, dpit, (a[:, 9] == 1) if a.shape[1] > 9 else np.zeros(n, bool), zs, self.script == 0)
        else:
            turn, dpit = self.mv[:, 0], self.mv[:, 1]
        if out_ is not None and out_.any():                  # (RESPAWN_QL) his view stays where it was
            turn, dpit = np.where(out_, 0.0, turn).astype(np.float32), np.where(out_, 0.0, dpit).astype(np.float32)
        # weapon switch (only to weapons owned)
        want = np.where(a[:, 6] == 0, self.weapon, a[:, 6].astype(np.int64) - 1)
        want = np.where(self.has[ar, want], want, self.weapon)
        if out_ is not None:                                 # (RESPAWN_QL) ... and his weapon key does nothing
            want = np.where(out_, self.weapon, want)
        sw = want != self.weapon
        self.weapon = want
        # as in the game: a weapon change only starts once the reload from the last shot is over
        self.cool = np.where(sw, np.maximum(self.cool, self.fire_cd + SWITCH), self.cool)
        moves = _stack([fwd, side, jump], 1).astype(np.int8)
        rec.pitch_turn, rec.fire, rec.duck_at_start, rec.jerk, rec.moves, rec.waiting = dpit, fire, hs_duck0, jerk, moves, out_
        rec.state_before, rec.switched, rec.yaw_turn, rec.walk, rec.duck_before = prev, sw, turn, walk, was_duck

