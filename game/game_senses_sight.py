"""Sight line checks, brain belief reads, and projectile perception."""
from game_base3 import *  # noqa: F401,F403


class GameSensesSightPart:
    """Brain belief helpers, LOS/segment geometry, and projectile perception."""

    def _brain_init(self):
        """(BRAIN_READ) the brain's answer and the draws, made at their first use"""
        if getattr(self, "brain_life", None) is None or len(self.brain_life) != self.n:
            n = self.n
            self.brain_g = np.zeros(n, np.float32)
            self.brain_life = np.zeros(n, bool)
            self.brain_bel = np.zeros((n, 3), np.float32)
            self.brain_ok = np.zeros(n, bool)
            self.brain_band = np.zeros((n, 4), np.float32)
            self.brain_ztop = np.full(n, -1, np.int16)
            self.brain_tick = 0
            self.ahead_life = np.zeros(n, bool)          # (BLIND_AHEAD_P) the life's draw for the waiver on "will be"

    def set_brain_g(self, g):
        """(BRAIN_READ) each seat's chance that a life begun from now on reads the brain's answer: a number or [n]"""
        self._brain_init()
        self.brain_g[:] = _clip(np.broadcast_to(np.asarray(g, np.float32), (self.n,)), 0.0, 1.0)

    def brain_draw(self, i, on=None):
        """(BRAIN_READ) a life of seat(s) i begins: drawn on the brain with chance brain_g (on: given, a plugin's own draw).
        One number of the match's dice a seat whatever g is (g = 0: never on)."""
        self._brain_init()
        ii = np.atleast_1d(np.asarray(i, np.int64))
        u = self.dice_u("brain life", ii)
        v = (u < self.brain_g[ii]) if on is None else np.broadcast_to(np.asarray(on, bool), (len(ii),))
        self.brain_life[ii] = v
        st = getattr(self, "stats", None)
        if st is not None and getattr(self, "script", None) is not None and hasattr(self, "count_even"):
            c = (self.script[ii] == 0) & self._counted(ii)
            st.setdefault("brain_lives", np.zeros(2))
            st["brain_lives"] += (float(c.sum()), float((c & v).sum()))

    def brain_in(self, ans):
        """(BRAIN_READ) the brain's answer of this frame for every seat (btoken.answer_of: bel [n, 3] map coordinates, ok [n],
        band [n, 4] odds, ztop [n]); None leaves the last one"""
        if ans is None:
            return
        self._brain_init()
        self.brain_bel[:] = np.asarray(ans["bel"], np.float32)
        self.brain_ok[:] = np.asarray(ans["ok"], bool)
        self.brain_band[:] = np.asarray(ans["band"], np.float32)
        self.brain_ztop[:] = np.asarray(ans.get("ztop", np.full(self.n, -1)), np.int16)
        if "fut" in ans:                                     # (BLIND_AHEAD) the brain's places ahead (1, 2, 4 s; map) [n, 3, 3]
            self.brain_fut = np.asarray(ans["fut"], np.float32).reshape(self.n, -1, 3).copy()

    def _brain_count(self, key, rows):
        """(BRAIN_READ) a reader read these seats: his seats counted, those on the brain"""
        if not self.training_books:                          # (W-243: a counter of the trainer's readouts)
            return
        r = np.asarray(rows, np.int64)
        if not len(r) or key not in BRAIN_READERS:
            return
        c = (self.script[r] == 0) & self._counted(r)
        st = self.stats.setdefault("brain_read", np.zeros(2 * len(BRAIN_READERS)))
        j = BRAIN_READERS.index(key)
        st[2 * j] += float(c.sum())
        st[2 * j + 1] += float((c & self.brain_life[r]).sum())

    def _bel_src(self, key, rows=None):
        """the believed place of the unseen enemy [n, 3] and that he believes one [n] as the reader `key` reads them: the
        rule's (v02_bel, v02_bel_ok, kept by _v02 at the last observe(): the very objects, so a simulator without BRAIN_READ
        or with no life on the brain is unchanged) or, for a life on the brain (BRAIN_READ), the brain's answer. rows: the
        seats the reader reads (for the counters only). (1.7, COMBAT) The hunt's way and the legs' look of a seat under an
        order read the order's points (_cmb_points; new arrays, the readers' own untouched)"""
        bel, ok = self._bel_base(key, rows)
        if True and key in ("hunt", "legs_look") and bel is not None and ok is not None and len(bel) == self.n:
            on_ = self.cmb_k[:self.n] > 0
            if key == "legs_look":
                on_ = on_ & self.cmb_lok[:self.n]
            if on_.any():
                pt_, pk_ = (self.cmb_rt, self.cmb_ok) if key == "hunt" else (self.cmb_lk, self.cmb_lok)
                bel = np.where(on_[:, None], pt_[:self.n], np.asarray(bel, np.float32)).astype(np.float32)
                ok = np.where(on_, pk_[:self.n], np.asarray(ok, bool))
        return bel, ok

    def _bel_base(self, key, rows=None):
        """_bel_src without the combat order's points"""
        bel, ok = getattr(self, "v02_bel", None), getattr(self, "v02_bel_ok", None)
        if not True or bel is None or ok is None or len(bel) != self.n:
            return bel, ok
        self._brain_init()
        self._brain_count(key, np.arange(self.n) if rows is None else rows)
        on = self.brain_life
        if not on.any():
            return bel, ok
        bt = getattr(self, "v02_bt_now", None)
        win = (np.asarray(bt, np.float32) < BRAIN_KNOWN) if (BRAIN_KNOWN > 0 and bt is not None and len(bt) == self.n) else np.ones(self.n, bool)
        return (np.where(on[:, None], self.brain_bel, np.asarray(bel, np.float32)).astype(np.float32),
                np.where(on, self.brain_ok & win, np.asarray(ok, bool)))

    def _stack_src(self, est, rows=None):
        """(RULE_HUNT) the enemy's expected stack [n] as the silence reads it: the filter's (est) or, for a life on the brain,
        the brain's stack band odds times BRAIN_BAND_MID (no answer: nothing to beat, never silent)"""
        self._brain_init()
        self._brain_count("rule_hunt", np.arange(self.n) if rows is None else rows)
        on = self.brain_life
        if not on.any():
            return est
        bs = np.where(self.brain_ok, _rowdot(self.brain_band, BRAIN_BAND_MID), np.inf)
        return np.where(on, bs, est).astype(np.float32)

    def _blind_src(self, rows):
        """(BLIND_BRAIN) for the seats rows: (on the brain [m], the brain's place [m, 3], an answer there [m]); None: all on the rule"""
        if not (True and BLIND_BRAIN):
            return None
        self._brain_init()
        r = np.asarray(rows, np.int64)
        self._brain_count("blind", r)
        on = self.brain_life[r]
        if not on.any():
            return None
        return on, self.brain_bel[r], self.brain_ok[r]

    def _brain_err_count(self):
        """(BRAIN_READ) every eighth frame: the place error of the rule's belief and of the brain's answer, his seats in a
        duel's game, the enemy alive and out of view, both believing; by the seconds since he saw him"""
        self._brain_init()
        self.brain_tick += 1
        bel, ok = getattr(self, "v02_bel", None), getattr(self, "v02_bel_ok", None)
        if self.brain_tick % 8 or bel is None or ok is None or len(bel) != self.n or len(self.hp) != 2 * len(self.kind):
            return
        n = self.n
        ar = np.arange(n)
        en = self._others_arr()[:, 0]
        vis = np.asarray(self.visible, bool)[:n] if getattr(self, "visible", None) is not None else np.zeros(n, bool)
        m = ((self.script == 0) & self._counted(ar) & (self.kind[ar // (self._others_arr().shape[1] + 1)] == NORMAL) & (self.run_k < 0) & (self.hp > 0) & (self.hp[en] > 0)
             & ~vis & np.asarray(ok, bool) & self.brain_ok)
        if not m.any():
            return
        tr = self.state[en, :3]
        er = _norm(np.asarray(bel, np.float64) - tr, axis=1)
        eb = _norm(self.brain_bel.astype(np.float64) - tr, axis=1)
        b = np.digitize(np.asarray(self.seen_t, np.float64), (2.0, 5.0, 10.0))
        st = self.stats.setdefault("brain_err", np.zeros(3 * len(BRAIN_ERR_BINS)))
        for k in range(len(BRAIN_ERR_BINS)):
            mk = m & (b == k)
            st[3 * k] += float(mk.sum())
            st[3 * k + 1] += float(er[mk].sum())
            st[3 * k + 2] += float(eb[mk].sum())

    def _los(self, a, b):
        """line of sight a -> b for many pairs (point traces)"""
        out = np.zeros(len(a), bool)
        if self.sight is None or not len(a):                 # (the one call below needs a mask)
            for k in range(len(a)):
                out[k] = _norm(b[k] - a[k]) < 1 or self.w.trace(a[k], b[k], mask=self.sight)["fraction"] >= 0.999
            return out
        a32, b32 = np.asarray(a, np.float32).reshape(-1, 3), np.asarray(b, np.float32).reshape(-1, 3)
        fr = self.w.lines(a32, b32, mask=self.sight)         # (the same point traces, one call: qsim_lines_m)
        dv = _norm(np.asarray(b) - np.asarray(a), axis=1)
        close = dv < 1
        for k in np.nonzero(np.abs(dv - 1.0) < 1e-3)[0]:     # (at the edge: the pair's own norm, as before)
            close[k] = _norm(b[k] - a[k]) < 1
        return close | (fr >= 0.999)

    @staticmethod
    def _seg_box(p0, p1, c, top=None):
        """does segment p0->p1 cross the player box around center c? (slab test, vectorized).
        top = height of the box above the origin (lower when crouched)"""
        lo, hi = c + MINS, c + MAXS
        if top is not None:
            hi = hi.copy()
            hi[..., 2] = c[..., 2] + top
        d = p1 - p0
        par = np.abs(d) < 1e-9                              # no movement along this axis (or none at all)
        inslab = (p0 >= lo) & (p0 <= hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (lo - p0) / d
            t1 = (hi - p0) / d
        tn = np.where(par, np.where(inslab, -np.inf, np.inf), np.minimum(t0, t1))
        tf = np.where(par, np.where(inslab, np.inf, -np.inf), np.maximum(t0, t1))
        tmin, tmax = tn.max(-1), tf.min(-1)
        return (tmax >= np.maximum(tmin, 0)) & (tmin <= 1)

    def _sm_note(self, opp, rf_, pick):
        """(SENSE_MINOR) keeps every player's facing, crouch, air and weapon a frame (sm_hist, beside opp_hist and as long)
        and reads the enemy's at the sighting his place is read from (opp_hist's pick: pick, else rf_ frames back), and his
        place then (for the facing input); his facing with a drifting error (sm_face). -> self._enemy_as_seen, per player. Called once a frame by observe()"""
        n = self.n
        if getattr(self, "sm_hist", None) is None or getattr(self, "sm_face", None) is None or len(self.sm_face) != n:
            self.sm_hist, self.sm_face = [], np.zeros(n, np.float32)
        self.sm_hist.append((self.yaw[:n].astype(np.float32).copy(), np.asarray(self.duck[:n], bool).copy(),
                             (self.state[:n, 6] < 0.5).copy(), np.asarray(self.weapon[:n], np.int64).copy(),
                             self.state[:n, :3].astype(np.float32).copy()))
        L_ = len(self.opp_hist)
        while len(self.sm_hist) > L_:
            self.sm_hist.pop(0)
        while len(self.sm_hist) < L_:                       # (newer than opp_hist: the oldest stands for the frames before)
            self.sm_hist.insert(0, self.sm_hist[0])
        ar = np.arange(n)
        pk = np.asarray(pick, np.int64) if pick is not None else np.broadcast_to(np.maximum(0, L_ - 1 - np.asarray(rf_, np.int64)), (n,))
        rho = math.exp(-DT / max(SM_FACE_TAU, 1e-3))
        self.sm_face = (rho * self.sm_face + math.sqrt(1.0 - rho * rho) * SM_FACE_DEG * self.dice_n("enemy facing error", np.arange(n))).astype(np.float32)
        o_ = np.asarray(opp, np.int64)
        H = [_hist_pick(self.sm_hist, k_, pk, o_) for k_ in range(5)]     # (each entry read where it is: _hist_pick)
        self._enemy_as_seen = dict(yaw=H[0] + self.sm_face, duck=H[1], air=H[2], weapon=H[3], pos=H[4])

    def _proj(self, F):
        """the enemy projectiles he sees: inside his view cone, within PROJ_FAR, the line from his eyes clear.
        -> the old inputs for the nearest two (place, speed, kind), and the projectiles group's part: the same for the next four, then
        for all six a grenade's fuse left, the seconds to its closest pass, that distance in splash radii"""
        n_seats, n_slots = len(F.pos), N_PROJ + N_PROJ_MORE
        others = self._others_arr()
        proj_pos, proj_vel = self.rp[others].reshape(n_seats, -1, 3), self.rv[others].reshape(n_seats, -1, 3)
        alive, weapon, age = (
            self.ra[others].reshape(n_seats, -1),
            self.rw[others].reshape(n_seats, -1),
            self.rage[others].reshape(n_seats, -1),
        )
        to_proj = proj_pos - F.eye[:, None, :]
        dist = _norm(to_proj, axis=2) + 1e-6
        sees = alive & (dist < PROJ_FAR) & ((to_proj * F.view_dir[:, None, :]).sum(2) / dist > self.fov()[2][:, None])
        seat_idx, slot_idx = np.nonzero(sees)
        if len(seat_idx):
            clear = (
                self.w.lines(F.eye[seat_idx], proj_pos[seat_idx, slot_idx])
                if self.sight is None
                else self.w.lines(F.eye[seat_idx], proj_pos[seat_idx, slot_idx], mask=self.sight)
            ) >= 0.999
            sees[seat_idx[~clear], slot_idx[~clear]] = False
        proj_pos, proj_vel, age, sees = self._proj_fix(proj_pos, proj_vel, alive, age, sees)
        to_proj = proj_pos - F.eye[:, None, :]
        dist = _norm(to_proj, axis=2) + 1e-6
        seen_dist = np.where(sees, dist, 1e9)
        base, more = np.zeros((n_seats, n_slots, 9), np.float32), np.zeros((n_seats, n_slots, 3), np.float32)
        if not (seen_dist < 1e8).any():                      # none in sight: every row below would be zero (times has = 0, + 0:
            #                                                  never -0, 3.0g G1a: a match's rows whatever the other matches see)
            return base[:, :N_PROJ].reshape(n_seats, -1), np.concatenate(
                [base[:, N_PROJ:].reshape(n_seats, -1), more.reshape(n_seats, -1)], 1
            )
        order = np.argsort(seen_dist, axis=1)[:, :n_slots]
        seats = np.arange(n_seats)
        global _PROJ_RAD
        if _PROJ_RAD is None:
            _PROJ_RAD = np.ones(NW, np.float32)
            _PROJ_RAD[RL], _PROJ_RAD[GL], _PROJ_RAD[PG] = P_RADIUS[RL], P_RADIUS[GL], P_RADIUS[PG]
            _PROJ_RAD.flags.writeable = False
        splash_radius = _PROJ_RAD
        for slot in range(order.shape[1]):
            proj = order[:, slot]
            has = seen_dist[seats, proj] < 1e8
            proj_at, proj_speed, proj_weapon = proj_pos[seats, proj], proj_vel[seats, proj], weapon[seats, proj]
            base[:, slot, 0:3] = F.rot(proj_at - F.pos) / 1000.0 * has[:, None] + 0.0
            base[:, slot, 3:6] = F.rot(proj_speed) / 1000.0 * has[:, None] + 0.0
            base[:, slot, 6], base[:, slot, 7], base[:, slot, 8] = (
                has & (proj_weapon == RL),
                has & (proj_weapon == GL),
                has & (proj_weapon == PG),
            )
            rel_pos, rel_vel = proj_at - F.pos, proj_speed - F.vel   # (as if both kept their speed: a grenade's bounce is not foreseen)
            closest_s = _clip(-(rel_pos * rel_vel).sum(1) / np.maximum((rel_vel * rel_vel).sum(1), 1.0), 0.0, 2.0)
            closest_units = _norm(rel_pos + rel_vel * closest_s[:, None], axis=1)
            more[:, slot, 0] = np.where(proj_weapon == GL, _clip((P_FUSE[GL] - age[seats, proj]) / P_FUSE[GL], 0.0, 1.0), 0.0) * has + 0.0
            more[:, slot, 1] = closest_s / 2.0 * has + 0.0
            more[:, slot, 2] = _clip(closest_units / splash_radius[proj_weapon], 0.0, 3.0) / 3.0 * has + 0.0
        return base[:, :N_PROJ].reshape(n_seats, -1), np.concatenate([base[:, N_PROJ:].reshape(n_seats, -1), more.reshape(n_seats, -1)], 1)

    def _proj_fix(self, P, V, A, G, see):
        """(PROJ_FIX) per player and enemy projectile slot: frames it has flown (pf_life) and been in his sight on end
        (pf_run), the slots' ages (pf_age: a new projectile when it goes back), the last frames' readings (pf_hist).
        -> the place, speed and age PROJ_READ_MS old, the age 99 where he has not followed it since it left (its fuse
        unknown), and seen only after PROJ_NOTICE_MS in sight on end. Called once a frame by observe()"""
        if getattr(self, "pf_run", None) is None or self.pf_run.shape != see.shape:
            self.pf_run, self.pf_life = np.zeros(see.shape, np.int64), np.zeros(see.shape, np.int64)
            self.pf_age, self.pf_hist = np.zeros(see.shape, np.float32), []
        new_ = A & (G < self.pf_age - 1e-4)
        self.pf_life = np.where(A, np.where(new_, 1, self.pf_life + 1), 0)
        self.pf_run = np.where(see, np.where(new_, 1, self.pf_run + 1), 0)
        self.pf_age = np.where(A, G, 0.0).astype(np.float32)
        self.pf_hist.append((P.copy(), V.copy(), A.copy(), G.copy(), self.pf_run >= self.pf_life))
        dq = max(0, int(round(PROJ_READ_MS / 1000.0 / DT)))
        while len(self.pf_hist) > dq + 1:
            self.pf_hist.pop(0)
        P0, V0, A0, G0, Y0 = self.pf_hist[0]
        need = max(int(round(PROJ_NOTICE_MS / 1000.0 / DT)), dq + 1)
        see = see & A0 & (self.pf_run >= need)
        self._sees_last_frame = see
        return P0, V0, np.where(Y0, G0, 99.0).astype(np.float32), see

    def proj_clear(self, seats=None):
        """(PROJ_FIX) nothing followed: a plugin calls it where it clears opp_hist (a new life)"""
        if getattr(self, "pf_run", None) is None:
            return
        s_ = slice(None) if seats is None else seats
        self.pf_run[s_] = 0
        for h_ in self.pf_hist:
            h_[4][s_] = False
