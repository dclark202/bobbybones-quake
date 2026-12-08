"""Pay helpers for height bonus, pre-aim, rail chain, and free-see/reward frame."""
from game_base3 import *  # noqa: F401,F403


class GamePayCombatPart:
    """Combat pay terms: height, pre-aim, rail chain, and range/sight rewards."""

    def _high(self, by, s, n):
        """who stood higher at each hit (B-160): counted always. With HIGH_PAY a hit from above is worth more and one from
        below less, to the one who dealt it and to the one who took it: returns the damage points that adds for each
        player as the one who dealt and as the one who took (None when the switch is off). The damage he is shown is
        not changed."""
        plus = None
        minus = None
        for (i_, v_), d_ in by.items():
            if i_ == v_:
                continue                                    # his own splash
            up_ = float(s[i_, 2] - s[v_, 2])                 # the one who dealt it stood this much higher
            if self.script[i_] == 0:
                self.stats["high_dmg"][0 if up_ < -48.0 else 2 if up_ > 48.0 else 1] += d_
            if plus is not None:
                f_ = HIGH_PAY * min(1.0, max(-1.0, up_ / HIGH_Z)) * d_
                plus[i_] += f_
                minus[v_] += f_
                if self.script[i_] == 0:
                    self.stats["high_pay"] += f_ * self.dmg_reward
        return None if plus is None else (plus, minus)

    def _preaim(self, s, reward):
        """(PREAIM_PAY) the fresh sightings of this frame (see PREAIM_PAY): with the switch on, the zero-sum pay into
        reward; the counters always (state read only, no random draw). Duels only (a group of two)"""
        group_size = self._others_arr().shape[1] + 1
        if group_size != 2:
            return
        n_seats, n_matches = self.n, self.M
        pos = np.asarray(s[:n_seats, :3], np.float64)
        if self.pa_closed is None:
            self.pa_closed = np.zeros(n_matches)             # seconds the line between a match's two players has been shut
            self.pa_since = np.zeros(n_seats)                # seconds since he was placed
            self.pa_pos = pos.copy()
            self.pa_life = np.asarray(self.life_t[:n_seats], np.float64).copy()
        moved = _norm(pos - self.pa_pos, axis=1) >= 100.0
        born = np.asarray(self.life_t[:n_seats], np.float64) < self.pa_life
        self.pa_since = np.where(moved | born, 0.0, self.pa_since + DT)
        self.pa_pos = pos.copy()
        self.pa_life = np.asarray(self.life_t[:n_seats], np.float64).copy()
        seat_a = np.arange(0, n_seats, group_size)
        seat_b = seat_a + 1
        normal_match = (self.kind[:n_matches] == NORMAL) & (self.mode[:n_matches] < 0) & (self.run_k[seat_a] < 0) & (self.run_k[seat_b] < 0)
        alive = (self.hp[:n_seats] > 0) & (self.rsp_wait[:n_seats] <= 0)
        both_alive = normal_match & alive[seat_a] & alive[seat_b]
        line_open = np.zeros(n_matches, bool)
        live_matches = np.nonzero(both_alive)[0]
        if len(live_matches):
            visible_now = np.asarray(self.visible, bool)[:n_seats]
            in_view = visible_now[seat_a[live_matches]] | visible_now[seat_b[live_matches]]    # in view: the line is clear
            line_open[live_matches[in_view]] = True
            unseen_matches = live_matches[~in_view]
            if len(unseen_matches):
                eye = self._eye(s)
                aim_lift = np.array([0, 0, 8.0], np.float32)
                seats_a, seats_b = seat_a[unseen_matches], seat_b[unseen_matches]
                within_reach = _norm(s[seats_b, :3] - eye[seats_a], axis=1) < 4000
                unseen_matches, seats_a, seats_b = unseen_matches[within_reach], seats_a[within_reach], seats_b[within_reach]
                if len(unseen_matches):
                    line_a_to_b = self._los(eye[seats_a], s[seats_b, :3] + aim_lift)
                    line_open[unseen_matches[line_a_to_b]] = True
                    no_line_a = ~line_a_to_b
                    if no_line_a.any():
                        line_b_to_a = self._los(eye[seats_b[no_line_a]], s[seats_a[no_line_a], :3] + aim_lift)
                        line_open[unseen_matches[no_line_a][line_b_to_a]] = True
        shut_min_s = PREAIM_SHUT - 1e-6
        fresh = line_open & (self.pa_closed >= shut_min_s) & (self.pa_since[seat_a] >= shut_min_s) & (self.pa_since[seat_b] >= shut_min_s)
        self.pa_closed = np.where(~normal_match, 0.0, np.where(line_open, 0.0, self.pa_closed + DT))
        counters_x = self.stats["preaim_x"]
        counted = (self.script[:n_seats] == 0) & self._counted(np.arange(n_seats))
        counters_x[0] += float(counted[seat_a[both_alive]].sum() + counted[seat_b[both_alive]].sum())
        fresh_matches = np.nonzero(fresh)[0]
        self.wr_ = None                                  # (cleared every frame; nothing in the game reads it)
        if not len(fresh_matches):
            return
        viewers = np.concatenate([seat_a[fresh_matches], seat_b[fresh_matches]])
        targets = np.concatenate([seat_b[fresh_matches], seat_a[fresh_matches]])
        eye = self._eye(s)
        yaw_rad, pitch_rad = np.radians(self.yaw[viewers]), np.radians(self.pitch[viewers])
        view_dir = _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
        to_target = s[targets, :3] + np.array([0, 0, 8.0], np.float32) - eye[viewers]
        cos_off = (to_target * view_dir).sum(1) / (_norm(to_target, axis=1) * _norm(view_dir, axis=1) + 1e-9)
        err_deg = np.degrees(np.arccos(_clip(cos_off, -1.0, 1.0)))
        grade = _clip(1.0 - err_deg / 60.0, 0.0, 1.0)
        if RAIL_CHAIN and RAIL_LINE_PAY > 0:                 # the long line: beyond RAIL_LINE_D, the pre-aim grade with the rail in hand
            self._rc_line(seat_a[fresh_matches], seat_b[fresh_matches], grade, pos, counted, reward)
        counters = self.stats["preaim"]
        viewer_counted = counted[viewers]
        weapon_held = self.weapon[viewers][viewer_counted]
        np.add.at(counters[0], weapon_held, 1.0)
        np.add.at(counters[1], weapon_held, err_deg[viewer_counted])
        np.add.at(counters[2], weapon_held, (err_deg[viewer_counted] <= 15.0).astype(np.float64))
        np.add.at(counters[3], weapon_held, grade[viewer_counted])

    # ---------------------------------------------------------------- (2.2c) the contest pay (CONTEST) and the rail chain (RAIL_CHAIN)
    def _rc_line(self, ia, ib, q, pos, cnt, reward):
        """(RAIL_CHAIN, from _preaim) the fresh sightings of matches (ia [k], ib [k] their two seats), q [2k] each one's pre-aim grade (ia's then
        ib's), pos his places: beyond RAIL_LINE_D, RAIL_LINE_PAY x (ia's grade with the rail in his hand, else 0, less ib's the same) to ia,
        charged to ib (zero-sum); the term "rail_line"; the counters stats["rail_chain"] (cnt: his counted seats)"""
        ia, ib = np.asarray(ia, np.int64), np.asarray(ib, np.int64)
        k_ = len(ia)
        if not k_:
            return np.zeros(0)
        ii_ = np.concatenate([ia, ib])
        far_ = np.linalg.norm(np.asarray(pos, np.float64)[ia] - np.asarray(pos, np.float64)[ib], axis=1) > RAIL_LINE_D
        rg_ = (np.asarray(self.weapon[ii_]) == RG).astype(np.float64)
        qr_ = np.asarray(q, np.float64) * rg_
        d_ = RAIL_LINE_PAY * (qr_[:k_] - qr_[k_:]) * far_
        reward[ia] += d_.astype(reward.dtype)
        reward[ib] -= d_.astype(reward.dtype)
        self._pt("rail_line", ia, d_)
        self._pt("rail_line", ib, -d_)
        R_ = self.stats.setdefault("rail_chain", np.zeros(6))
        c2_ = np.asarray(cnt, bool)[ii_]
        far2_ = np.concatenate([far_, far_])
        R_[1] += float((far2_ & c2_).sum())                  # (his fresh sightings beyond RAIL_LINE_D)
        R_[2] += float((far2_ & c2_ & (rg_ > 0)).sum())      # (... with the rail in his hand)
        pl_ = np.concatenate([d_, -d_])
        R_[3] += float(pl_[c2_].sum())                       # (the long line's pay to his seats, net)
        R_[4] += float(np.abs(pl_[c2_]).sum())               # (... its size)
        return d_

    def _rc_pick(self, i, reward, r_long):
        """(RAIL_CHAIN) player i took a railgun while he held none: RAIL_PICK_PAY, once a life, zero-sum (the others lose as much)"""
        if getattr(self, "rc_paid", None) is None or len(self.rc_paid) != self.n:
            self.rc_paid = np.zeros(self.n, bool)
        i = int(i)
        if self.rc_paid[i] or RAIL_PICK_PAY <= 0:
            return
        self.rc_paid[i] = True
        p_ = float(RAIL_PICK_PAY)
        reward[i] += p_
        r_long[i] += p_
        self._pt("rail_pick", i, p_)
        R = self.stats.setdefault("rail_chain", np.zeros(6))
        R[0] += float(self.script[i] == 0 and bool(self._counted(i)))
        for o_ in self._mates(i):
            reward[o_] -= p_
            r_long[o_] -= p_
            self._pt("rail_pick", o_, -p_)

    # ---------------------------------------------------------------- (2.2d) two log lines (RAIL_WOULD, FREE_SEE): read only, never paid
    def _free_see(self, j, it, dj, s):
        """(FREE_SEE, from _cb_pick at a free big pickup of the enemy) player j's clear line from his eye to item it's place + 16 units up now;
        dj his distance from the item: stats["free_see"] (with a line: count, distance summed; without: the same; dead or out of play)"""
        F_ = self.stats.setdefault("free_see", np.zeros(6))
        j = int(j)
        if self.hp[j] <= 0 or (RESPAWN_QL and self.rsp_wait[j] > 0):
            F_[4] += 1
            return
        eye = self._eye(s)[j:j + 1].astype(np.float32)
        ip = (self.item_pos[it].astype(np.float64) + np.array([0, 0, 16.0])).astype(np.float32)[None, :]
        ok = bool(self._los(eye, ip)[0])
        F_[0 if ok else 2] += 1
        F_[1 if ok else 3] += float(dj)

    def _rw_frame(self, s, st):
        """(RAIL_WOULD, after this frame's damage) each counted seat's window of RW_SECS: opened at a frame the enemy is in his sight (none open);
        a possible rail hit when his crosshair crosses the enemy's body with a clear line at any frame of it; the damage he dealt the enemy in
        it; booked into stats["rail_would"] [band, owned the rail, (windows, possible, dealt)] when it ends. Reads the state; draws nothing"""
        n_seats = self.n
        window_frames = int(round(RW_SECS / DT))
        if getattr(self, "rw_t0", None) is None or len(self.rw_t0) != n_seats:
            self.rw_t0 = np.full(n_seats, -1, np.int64)           # (the frame its window began; -1: none open)
            self.rw_f = 0
            self.rw_band = np.zeros(n_seats, np.int64)
            self.rw_own = np.zeros(n_seats, np.int64)
            self.rw_hit = np.zeros(n_seats, bool)
            self.rw_dmg = np.zeros(n_seats, np.float64)
        counters = self.stats.setdefault("rail_would", np.zeros((len(RW_BANDS) + 1, 2, 3)))
        self.rw_f += 1
        frame = self.rw_f
        seat_ids = np.arange(n_seats)
        enemy = self._others_arr()[:, 0]
        waiting = (self.rsp_wait[:n_seats] > 0)
        alive = (self.hp[:n_seats] > 0) & ~waiting
        counted = (self.script[:n_seats] == 0) & (self.run_k[:n_seats] < 0) & np.asarray(self._counted(seat_ids), bool)
        visible_now = (
            np.asarray(self.visible, bool)[:n_seats]
            if getattr(self, "visible", None) is not None and len(self.visible) >= n_seats
            else np.zeros(n_seats, bool)
        )
        opens = (self.rw_t0 < 0) & counted & visible_now & alive & alive[enemy]
        if opens.any():
            dist = np.linalg.norm(np.asarray(s[enemy[opens], :3], np.float64) - np.asarray(s[seat_ids[opens], :3], np.float64), axis=1)
            self.rw_t0[opens] = frame
            self.rw_band[opens] = np.digitize(dist, RW_BANDS)
            self.rw_own[opens] = np.asarray(self.has[seat_ids[opens], RG], bool).astype(np.int64)
            self.rw_hit[opens] = False
            self.rw_dmg[opens] = 0.0
        window_open = self.rw_t0 >= 0
        for (dealer, victim), dmg in st["by"].items():      # (the damage he dealt the enemy this frame, every weapon)
            if int(dealer) != int(victim) and dmg > 0 and 0 <= int(dealer) < n_seats and window_open[int(dealer)]:
                self.rw_dmg[int(dealer)] += float(dmg)
        tested = np.nonzero(window_open & ~self.rw_hit & alive & alive[enemy])[0]
        if len(tested):                                      # (his crosshair: the rail's own test, the box first, then the world along it)
            eye = self._eye(s)[:n_seats].astype(np.float32)
            yaw_rad, pitch_rad = (
                np.radians(np.asarray(self.yaw[tested], np.float64)),
                np.radians(np.asarray(self.pitch[tested], np.float64)),
            )
            view_dir = np.stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1).astype(
                np.float32
            )
            rail_range = float(W_RANGE[RG])
            enemy_pos = np.asarray(s[enemy[tested], :3], np.float32)
            box_top = np.where(self.duck[enemy[tested]], TOP_DUCK, TOP)
            box_hit = self._seg_box(eye[tested], eye[tested] + view_dir * rail_range, enemy_pos, box_top)
            if box_hit.any():
                box_seat = tested[box_hit]
                wall_fraction = self.w.rays_each(eye[box_seat], view_dir[box_hit][:, None, :], rail_range, mask=self.sight)[:, 0]
                line_end = eye[box_seat] + view_dir[box_hit] * rail_range * wall_fraction[:, None]
                self.rw_hit[box_seat] = self._seg_box(eye[box_seat], line_end, enemy_pos[box_hit], box_top[box_hit])
        ending = np.nonzero(window_open & (frame - self.rw_t0 >= window_frames - 1))[0]
        for seat in ending:                                       # (a window ends after its RW_SECS: booked, the seat free for the next)
            band, owns_rail = int(self.rw_band[seat]), int(self.rw_own[seat])
            counters[band, owns_rail, 0] += 1
            counters[band, owns_rail, 1] += float(W_DMG[RG]) * float(self.rw_hit[seat])
            counters[band, owns_rail, 2] += float(self.rw_dmg[seat])
            self.rw_t0[seat] = -1

    # ---------------------------------------------------------------- whole games and late rounds (GAME_P, LATE_P, WIN_PAY)
    # ---------------------------------------------------------------- the pay split by term (PAY_SPLIT; record only)
