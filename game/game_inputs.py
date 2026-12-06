"""(carry stage 4) the inputs: observe() and the groups it is built from: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameInputsPart:
    """the inputs: observe() and the groups it is built from"""

    def _more(self, pos, rot, c, si, visible, opp_vel, seen_t):
        """the inputs of N_MORE"""
        n = self.n
        ar = np.arange(n)
        haz = np.zeros((n, 32), np.float32)
        if len(self.hurt_zones):
            ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            see = True
            for r_, dist in enumerate(HAZ_DIST):
                sx = pos[:, 0:1] + (c[:, None] * np.cos(ang)[None] - si[:, None] * np.sin(ang)[None]) * dist
                sy = pos[:, 1:2] + (si[:, None] * np.cos(ang)[None] + c[:, None] * np.sin(ang)[None]) * dist
                starts = _stack([sx, sy, np.repeat(pos[:, 2:3], 8, 1)], 2).reshape(-1, 3).astype(np.float32)
                fr = self.w.rays(starts, np.array([[0, 0, -1.0]], np.float32), 1200.0).reshape(n, 8)
                ez = pos[:, 2:3] - fr * 1200.0               # the floor under that spot
                for hz in self.hurt_zones:
                    inxy = (sx >= hz[0]) & (sx <= hz[3]) & (sy >= hz[1]) & (sy <= hz[4])
                    kill = hz[6] >= 1000
                    hit = inxy & ((ez <= hz[5]) if kill else ((ez >= hz[2] - 8) & (ez <= hz[5] + 8)))
                    k0 = 16 * r_ + (8 if kill else 0)
                    haz[:, k0:k0 + 8] = np.maximum(haz[:, k0:k0 + 8], hit & see)
        else:  # (LAVA: always)
            see = True
            ca_, sa_ = c[:, None] * _HAZ_COS[None], si[:, None] * _HAZ_SIN[None]     # (both radii: one call each, below)
            cb_, sb_ = si[:, None] * _HAZ_COS[None], c[:, None] * _HAZ_SIN[None]
            R_ = len(HAZ_DIST)
            sx = _stack([pos[:, 0:1] + (ca_ - sa_) * dist for dist in HAZ_DIST])     # (radii, players, 8)
            sy = _stack([pos[:, 1:2] + (cb_ + sb_) * dist for dist in HAZ_DIST])
            starts = _stack([sx, sy, np.broadcast_to(np.repeat(pos[:, 2:3], 8, 1), sx.shape)], 3).reshape(-1, 3).astype(np.float32)
            fr = self.w.rays(starts, np.array([[0, 0, -1.0]], np.float32), 1200.0).reshape(R_, n, 8)
            ez = pos[None, :, 2:3] - fr * 1200.0             # the floor under that spot (a liquid's bottom: the ray goes through it)
            cc = self.w.contents_n(_stack([sx, sy, ez + 4.0], 3).reshape(-1, 3)).reshape(R_, n, 8)
            for r_ in range(R_):
                haz[:, 16 * r_:16 * r_ + 8] = (((cc[r_] & (C_LAVA | C_SLIME)) != 0) & (fr[r_] < 0.999)) & see
        self.last_vel = np.where(visible[:, None], opp_vel, self.last_vel).astype(np.float32)
        lv = rot(self.last_vel) / 400.0 * (seen_t < 5.0)[:, None]
        pd = np.zeros((n, 3), np.float32)
        if len(self.pads):
            k = _norm(self.pads[None] - pos[:, None], axis=2).argmin(1)
            pd = _clip(rot(self.pad_dest[k] - pos) / 1000.0, -3, 3)
        own = np.zeros((n, 18), np.float32)
        dist = np.where(self.ra, _norm(self.rp - pos[:, None, :], axis=2), 1e9)
        to_ = self.rp[:n] - self._ov_eye[:, None, :]
        dd_ = _norm(to_, axis=2) + 1e-6
        see_ = self.ra[:n] & (dd_ < PROJ_FAR) & ((to_ * self._ov_fdir[:, None, :]).sum(2) / dd_ > self.fov()[2][:n, None])
        ii_, kk_ = np.nonzero(see_)
        if len(ii_):
            cl_ = (self.w.lines(self._ov_eye[ii_], self.rp[ii_, kk_]) if self.sight is None else
                   self.w.lines(self._ov_eye[ii_], self.rp[ii_, kk_], mask=self.sight)) >= 0.999
            see_[ii_[~cl_], kk_[~cl_]] = False
        dist = np.where(see_, dist[:n], 1e9)
        order = np.argsort(dist, axis=1)[:, :2]
        for j in range(2):
            idx = order[:, j]
            ok = dist[ar, idx] < 1e8
            own[:, 9 * j:9 * j + 3] = _clip(rot(self.rp[ar, idx] - pos) / 1000.0, -3, 3) * ok[:, None]
            own[:, 9 * j + 3:9 * j + 6] = rot(self.rv[ar, idx]) / 1000.0 * ok[:, None]
            kind = self.rw[ar, idx]
            own[:, 9 * j + 6], own[:, 9 * j + 7], own[:, 9 * j + 8] = ok & (kind == RL), ok & (kind == GL), ok & (kind == PG)
        return np.concatenate([haz, lv, pd, own], 1).astype(np.float32)

    def _dense(self, eye, yaw, pit):
        """the inputs of N_DENSE (nothing when the experiment is off)"""
        return np.zeros((self.n, 0), np.float32)
        zf = np.where(self.zoom, ZOOM, 1.0)[:, None]
        gy = (yaw[:, None, None] + DENSE_YAW[None, None, :] * zf[:, :, None]).repeat(len(DENSE_PITCH), 1).reshape(self.n, -1)
        gp = (pit[:, None, None] + DENSE_PITCH[None, :, None] * zf[:, :, None]).repeat(len(DENSE_YAW), 2).reshape(self.n, -1)
        vd = _stack([np.cos(gp) * np.cos(gy), np.cos(gp) * np.sin(gy), -np.sin(gp)], 2).astype(np.float32)
        return self.w.rays_each(eye, vd, 2000.0).astype(np.float32)

    def _pad_ear(self, yaw):
        """the inputs of N_PAD and N_EAR"""
        rel = self.ear[:, 0] - yaw
        on = (self.ear_t < 3.0).astype(np.float32)
        ear_ = self._evd("ear", _stack([(self.ear_t < 0.06).astype(np.float32), np.exp(-2.0 * self.ear_t),     # from his view now)
                                       self.ear[:, 0], self.ear[:, 1], self.ear[:, 2], self.ear[:, 3], on,
                                       ((self.ear_hum == RG) & (self.ear_t < 0.5)).astype(np.float32),
                                       ((self.ear_hum == LG) & (self.ear_t < 0.5)).astype(np.float32)], 1).astype(np.float32))
        rel_ = ear_[:, 2] - yaw
        return _stack([self.pad / (PAD_DEG / 2.0), (self.pad_lift > 0).astype(np.float32), ear_[:, 0], ear_[:, 1],
                       np.sin(rel_) * ear_[:, 6], np.cos(rel_) * ear_[:, 6], ear_[:, 3] * ear_[:, 6], ear_[:, 4] * ear_[:, 6],
                       ear_[:, 5] * ear_[:, 6], ear_[:, 7], ear_[:, 8]], 1).astype(np.float32)
        return _stack([self.pad / (PAD_DEG / 2.0), (self.pad_lift > 0).astype(np.float32),
                         (self.ear_t < 0.06).astype(np.float32), np.exp(-2.0 * self.ear_t),
                         np.sin(rel) * on, np.cos(rel) * on, self.ear[:, 1] * on, self.ear[:, 2] * on, self.ear[:, 3] * on,
                         ((self.ear_hum == RG) & (self.ear_t < 0.5)).astype(np.float32),
                         ((self.ear_hum == LG) & (self.ear_t < 0.5)).astype(np.float32)], 1).astype(np.float32)

    # ---- (2.3c) EASY_LOG, STUCK_LOG: counters only (see their switches). Nothing here draws a number or writes the game's state.
    def _ez_game(self):
        """(EASY_LOG, STUCK_LOG) [n] the seats on a game frame: a NORMAL match's, no script, run, jump run, items room, drill or race"""
        n = self.n
        g_ = self._others_arr().shape[1] + 1
        ok = np.repeat(np.asarray(self.kind) == NORMAL, g_)[:n] & (np.asarray(self.script)[:n] == 0) & (np.asarray(self.run_k)[:n] < 0)
        ok &= ~np.asarray(self.jrun, bool)[:n] & ~np.asarray(self.items_room, bool)[:n]
        if RDRILL and getattr(self, "rdr_m", None) is not None:
            ok &= ~np.repeat(np.asarray(self.rdr_m, bool), g_)[:n]
        if getattr(self, "lab", None) is not None:
            ok[:] = False
        if getattr(self, "count_even", False):               # (the trainer: his counted seats only, the even ones; a check's player: ez_who, his
            ok &= np.asarray(self._counted(np.arange(n)), bool)   # side's seats)
        who_ = getattr(self, "ez_who", None)
        if who_ is not None and len(who_) >= n:
            ok &= np.asarray(who_[:n], bool)
        return ok

    def _fight(self, pos, eye, rot, visible):
        """the inputs added on 2026-10-05 (see N_FIGHT)"""
        n = self.n
        opp = self.foe
        t = self.shot_t
        known = (t < 5.0).astype(np.float32)
        reload_ = _clip((W_REFIRE[self.shot_w] - t) / 1.5, 0.0, 1.0) * known
        shots = np.concatenate([(t < 0.06).astype(np.float32)[:, None], np.exp(-2.0 * t)[:, None],
                                (np.minimum(t, 3.0) / 3.0)[:, None], _EYE_NW[self.shot_w][:, OBS_W] * known[:, None],
                                reload_[:, None], (self.shot_seen & (t < 5.0)).astype(np.float32)[:, None]], 1)
        fade = np.exp(-4.0 * self.trail_t)
        on = (self.trail_t < 1.0).astype(np.float32)
        trail = np.concatenate([_clip(rot(self.trail_p - eye) / 500.0, -4, 4) * on[:, None], fade[:, None]], 1)
        v_ = visible.astype(np.float32)
        body = _stack([self.duck[opp].astype(np.float32) * v_, (self.state[opp, 6] < 0.5).astype(np.float32) * v_], 1)
        body = _stack([self._sm_e["duck"].astype(np.float32) * v_, self._sm_e["air"].astype(np.float32) * v_], 1)
        hand = np.concatenate([(self.key_last - np.array([1, 1, 0]))[:, :2].astype(np.float32),
                               (self.key_last[:, 2:3] == 1).astype(np.float32) - (self.key_last[:, 2:3] == 2).astype(np.float32),
                               (self.key_tok / KEY_BURST)[:, None],
                               (self.key_hold >= FINGER_HOLD[None, :]).astype(np.float32)], 1)
        mouse = np.concatenate([self.zoom.astype(np.float32)[:, None],
                                (self.mouse_hold >= MOUSE_HOLD[None, :]).astype(np.float32)], 1)
        heard = (self.pain_t < 1.5).astype(np.float32)
        pain = np.concatenate([_EYE4[self.pain_b] * heard[:, None], np.exp(-3.0 * self.pain_t)[:, None]], 1)
        shots, pain = self._evd("shots", shots), self._evd("pain", pain)     # point in the world, seen from where he is now)
        tw_ = self._evd("trail", np.concatenate([self.trail_p, fade[:, None], on[:, None]], 1).astype(np.float32))
        trail = np.concatenate([_clip(rot(tw_[:, :3] - eye) / 500.0, -4, 4) * tw_[:, 4:5], tw_[:, 3:4]], 1)
        return np.concatenate([shots, trail, body, hand, mouse, pain], 1).astype(np.float32)

    def _item_blocks(self, slots, pos, eye, fdir, up, rot):
        """(the frame budget, 2026-10-29) _item_block for many (ids, rank) at once, side by side: the same numbers, with one
        distance table, one sight cone and one call of traces (rays_md: the same trace as rays_each, ray by ray)"""
        n = self.n
        out = np.zeros((n, 6 * len(slots)), np.float32)
        live = [(b_, np.array(ids), r_) for b_, (ids, r_) in enumerate(slots) if len(ids) > r_]
        if not live:
            return out
        ar = np.arange(n)
        dall = _norm(self.item_pos[None, :, :] - pos[:, None, :], axis=2)
        its = _stack([ids_[dall[:, ids_].argmin(1) if r_ == 0 else np.argsort(dall[:, ids_], axis=1)[:, r_]]
                        for _, ids_, r_ in live])            # (blocks, n) the item of each block, per player
        p = self.item_pos[its]
        tov = p - eye
        dd = _norm(tov, axis=2) + 1e-6
        u = (tov / dd[..., None]).astype(np.float32)
        infov = ((u * fdir).sum(2) > self.fov()[2][:n]) & (dd < 1500)
        sees = np.zeros(infov.shape, bool)
        bi, ci = np.nonzero(infov)                           # only trace toward items in view and in range
        if len(bi):
            fr = self.w.rays_md(eye[ci], u[bi, ci], np.full(len(bi), 1500.0, np.float32), mask=self.sight)
            sees[bi, ci] = fr * 1500.0 >= dd[bi, ci] - 24
        isup = up[ar[None, :], its]
        for k_, (b_, _, _) in enumerate(live):
            o_ = out[:, 6 * b_:6 * b_ + 6]
            o_[:, 0:3] = rot(p[k_] - pos) / 1000.0
            o_[:, 3] = 1.0
            o_[:, 4] = sees[k_] & isup[k_]
            o_[:, 5] = sees[k_] & ~isup[k_]
        return out

    # ---------------------------------------------------------------- observation
    def observe(self):
        s = self.state
        pos, vel, ground = s[:, :3], s[:, 3:6], s[:, 6]
        n = self.n
        self._belief_update()
        yaw, pit = np.radians(self.yaw), np.radians(self.pitch)
        c, si = np.cos(yaw), np.sin(yaw)

        def rot(v):
            a_, b_, z_ = c * v[:, 0] + si * v[:, 1], -si * v[:, 0] + c * v[:, 1], v[:, 2]
            o_ = np.empty((len(a_), 3), np.result_type(a_, b_, z_))     # (np.stack's own result, made without it)
            o_[:, 0], o_[:, 1], o_[:, 2] = a_, b_, z_
            return o_
        wd = self.wall_dirs
        dirs = _stack([c[:, None] * wd[None, :, 0] - si[:, None] * wd[None, :, 1],
                         si[:, None] * wd[None, :, 0] + c[:, None] * wd[None, :, 1],
                         np.zeros((n, N_WALL), np.float32)], 2)
        walls = self.w.rays_each(pos, dirs, 512.0)
        self.walls = walls
        if self.fov_sight:                                   # only what the eyes cover (see FOV_H, FOV_V)
            wa = _WALL_A
            fh, fv, _ = self.fov()
            see = (np.abs(wa)[None, :] <= fh[:, None]) & (np.abs(pit)[:, None] <= fv[:, None])
            walls = np.where(see, walls, UNSEEN).astype(np.float32)
        off = _stack([c[:, None] * self.floor_off[None, :, 0] - si[:, None] * self.floor_off[None, :, 1],
                        si[:, None] * self.floor_off[None, :, 0] + c[:, None] * self.floor_off[None, :, 1]], 2)
        starts = np.concatenate([pos[:, None, :2] + off, np.repeat(pos[:, None, 2:3], N_FLOOR, 1)], 2)
        floors = self.w.rays(starts.reshape(-1, 3).astype(np.float32), np.array([[0, 0, -1.0]], np.float32),
                             256.0).reshape(n, N_FLOOR)
        self._obs_rays = (pos.copy(), self.yaw.copy(), self.walls, floors, starts)    # (the same rays his legs' inputs trace: _legs_pre)
        eye = self._eye(s)
        fdir = _stack([np.cos(pit) * c, np.cos(pit) * si, -np.sin(pit)], 1)
        self._ov_eye, self._ov_fdir = eye, fdir
        opp = self.foe
        # Reaction time: what the player knows about the opponent (where, how fast, visible or not) is
        # REACT_FRAMES old. The player's own view is current, so the crosshair-to-enemy readings respond to
        # mouse movement immediately, as on a real screen.
        self.opp_hist.append((self.known.copy(), self.acquired.copy(), vel[opp].copy(), self.seen_t.copy()))
        # (2026-10-05) How the enemy is MOVING is read later than where he is: a person follows steady movement
        # closely but needs about 200 ms to pick up a change of direction. So a well-timed reversal shakes the aim.
        keep = max(self.react_frames + FOCUS_LOSS, self.vel_frames) + 1
        while len(self.opp_hist) > keep:
            self.opp_hist.pop(0)
        known, visible, _, seen_t = self.opp_hist[max(0, len(self.opp_hist) - 1 - self.react_frames)]
        rf_ = self.react_frames if self.react_seat is None else self.react_seat     # (SEAT_DELAYS) one number, or one a seat
        if self.react_seat is not None:                      # ... each seat by its own delay (react_frames is the largest)
            pk_ = np.maximum(0, len(self.opp_hist) - 1 - rf_)
            known, visible, seen_t = (_hist_pick(self.opp_hist, j_, pk_) for j_ in (0, 1, 3))
        if self.focus_on:                                    # the delay per player: sharp while focus lasts, then dull
            self.focus = np.where(self.acquired, self.focus - DT, self.focus + FOCUS_REFILL * DT)
            self.focus = _clip(self.focus, -0.5, FOCUS_SECS).astype(np.float32)
            fg_ = self._sa("AIM2_FOCUS_GAIN")
            fg_ = (np.asarray(fg_).astype(np.int64) if np.ndim(fg_) else int(fg_))
            dly = rf_ + np.where(self.focus > 0, -fg_, FOCUS_LOSS)
            dly = np.where(self.script == 0, np.maximum(dly, 1), rf_)
            L_ = len(self.opp_hist)
            pick = np.maximum(0, L_ - 1 - dly)
            ar_ = np.arange(n)
            known = _hist_pick(self.opp_hist, 0, pick, ar_)
            visible = _hist_pick(self.opp_hist, 1, pick, ar_)
            seen_t = _hist_pick(self.opp_hist, 3, pick, ar_)
        opp_vel = self.opp_hist[max(0, len(self.opp_hist) - 1 - self.vel_frames)][2]
        self._evd_keep = self.react_frames + FOCUS_LOSS + 1
        d_ = (dly if self.focus_on else np.broadcast_to(np.asarray(rf_, np.int64), (n,)))
        self._evd_pick = np.clip(self._evd_keep - 1 - np.asarray(d_, np.int64), 0, self._evd_keep - 1)
        self._sm_note(opp, rf_, pick if self.focus_on else None)
        opp_vel = self._vel_percept(opp_vel)
        self.ear_t += DT
        self.resp_t += DT
        self.it_t += DT                                      # the memory aids (N_MEM) keep their own time here, so the
        self.e_life += DT                                    # game-server plugin, which does not call step(), has them too
        self.life_t += DT
        v_ = np.nonzero(visible)[0]
        self.e_got[v_, self._slot(opp[v_]), 2 + (self._sm_e["weapon"][v_])] = 1.0     # the weapon seen in the enemy's hands
        known_w = None                                       # (AIM2_SPLIT) the world picture's place, apart from the aim's
        self._aim2_note(eye, n)
        psg_ = self._sa("PERCEPT_SIGMA")                     # (SEAT_AIM: one a seat in a check; else the simulator's own)
        sa_, sb_ = self._sa("AIM3_SIZE_A"), self._sa("AIM3_SIZE_B")
        if np.any(np.asarray(sb_) != 0.0) or np.any(np.asarray(sa_) != 1.0):
            sz_ = np.minimum(np.degrees(np.arctan2(15.0, np.linalg.norm(known - eye, axis=1) + 1e-6)), AIM3_SIZE_MAX)
            psg_ = (np.asarray(psg_, np.float64) * (sa_ + sb_ * sz_)).astype(np.float32)
        if np.any(np.asarray(psg_) > 0):                     # the enemy is seen a little off from where he is
            rho = math.exp(-DT / PERCEPT_TAU)
            ft_ = self._sa("FLINCH_TAU")
            self.flinch = (self.flinch * (math.exp(-DT / ft_) if not np.ndim(ft_) else np.exp(-DT / ft_))).astype(np.float32)
            sig_ = (psg_ + self.flinch)[:, None]
            sig_ = (psg_ * np.where(np.asarray(self.zoom, bool)[:n], ZOOM, 1.0) + self.flinch)[:, None]
            a2w_ = self._sa("AIM2_W")
            zf_ = np.where(np.asarray(self.zoom, bool)[:n], ZOOM, 1.0)
            b_ = psg_ * (np.where(self.focus[:n] > 0, self._sa("AIM2_FOCUS_SIG"), 1.0) if (True and self.focus_on) else 1.0)
            a2_ = (self._aim2_err(n, pick if self.focus_on else None, rf_) * a2w_)
            zall_ = (1.0 - a2w_ * (1.0 - zf_))     # (W = 0: the flinch unscaled as before)
            sig_ = (b_ * zf_ + (self.flinch + a2_) * zall_)[:, None]
            psp_ = self._sa("PERCEPT_SPEED")
            if np.any(np.asarray(psp_) > 0):                 # a target that crosses the view fast is judged worse
                tb_ = known - eye
                br_ = _stack([np.degrees(np.arctan2(tb_[:, 1], tb_[:, 0])),
                                np.degrees(np.arctan2(tb_[:, 2], np.hypot(tb_[:, 0], tb_[:, 1]) + 1e-6))], 1).astype(np.float32)
                dy_ = (br_[:, 0] - self.bearing[:, 0] + 180.0) % 360.0 - 180.0
                w_ = np.hypot(dy_, br_[:, 1] - self.bearing[:, 1]) / DT * (visible & self.bearing_ok)
                cap_ = PERCEPT_SPEED_MAX
                wh_ = np.asarray(self.weapon)[:len(w_)]
                cap_ = np.where(wh_ == RG, PERCEPT_SPEED_MAX_RG or PERCEPT_SPEED_MAX,
                                np.where(wh_ == LG, PERCEPT_SPEED_MAX_LG or PERCEPT_SPEED_MAX, PERCEPT_SPEED_MAX)).astype(np.float32)
                sig_ = sig_ + (np.minimum(psp_ * w_, cap_) * ((1.0 - a2w_)))[:, None]
                self.bearing, self.bearing_ok = br_, visible.copy()
            self.percept = (rho * self.percept + math.sqrt(1.0 - rho * rho) * sig_ *
                            self.rng.normal(0, 1, (n, 2))).astype(np.float32)
            t_ = known - eye
            hd_ = np.hypot(t_[:, 0], t_[:, 1]) + 1e-6
            d_ = _norm(t_, axis=1)
            off = np.tan(np.radians(self.percept)) * d_[:, None] * (visible & (self.script == 0))[:, None]
            dk_ = _stack([-t_[:, 1] / hd_ * off[:, 0], t_[:, 0] / hd_ * off[:, 0], off[:, 1]], 1).astype(np.float32)
            sw_ = self._sa("AIM2_SPLIT_W")
            known_w = (known + ((1.0 - sw_) if not np.ndim(sw_) else (1.0 - sw_)[:, None]) * dk_).astype(np.float32)
            known = known + dk_
        if True and known_w is None:
            known_w = known.copy()
        self._rf_known0 = known.copy()                   # (the place before it: DRIFT_IN's jump test, see _drift)
        known = self._range_percept(known, eye, visible)
        known_w = (known_w + (known_w - eye) * self._rf_g[:, None]).astype(np.float32)
        known_a = known                                      # the aim's place (the sight error on it)
        known = known_w
        rel = rot(known - pos) / 1000.0
        exact = visible.astype(np.float32)
        ovel = rot(opp_vel) / 400.0 * exact[:, None]
        to = known_a + np.array([0, 0, 4.0], np.float32) - eye
        hd = np.hypot(to[:, 0], to[:, 1]) + 1e-6
        ang_yaw = np.arctan2(to[:, 1], to[:, 0]) - yaw
        ang_pit = -np.arctan2(to[:, 2], hd) - pit
        tw_ = known + np.array([0, 0, 4.0], np.float32) - eye
        hw_ = np.hypot(tw_[:, 0], tw_[:, 1]) + 1e-6
        self._a2_dang = _stack([np.degrees((np.arctan2(to[:, 1], to[:, 0]) - np.arctan2(tw_[:, 1], tw_[:, 0]) + np.pi)
                                             % (2 * np.pi) - np.pi),
                                  np.degrees(-np.arctan2(to[:, 2], hd) + np.arctan2(tw_[:, 2], hw_))], 1).astype(np.float32)
        known_a_hs = known_a
        ld5_ = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(ld5_ > 0):
            d5_ = (ld5_ * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT).astype(np.float32) * visible.astype(np.float32)
            air5_ = self._sm_e["air"]
            known_a_hs = (known_a + _stack([opp_vel[:, 0] * d5_, opp_vel[:, 1] * d5_,
                                            np.where(air5_, opp_vel[:, 2] * d5_ - 400.0 * d5_ * d5_, 0.0)], 1)).astype(np.float32)
            ja5_ = np.nonzero(visible & air5_ & (d5_ > 0))[0]
            if len(ja5_):
                top5_ = np.maximum(known_a_hs[ja5_, 2], known_a[ja5_, 2]) + 16.0
                fr5_ = self.w.rays(_stack([known_a_hs[ja5_, 0], known_a_hs[ja5_, 1], top5_], 1).astype(np.float32),
                                   np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
                known_a_hs[ja5_, 2] = np.where(fr5_ < 1.0, np.maximum(known_a_hs[ja5_, 2], top5_ - fr5_ * 1024.0 + 24.0), known_a_hs[ja5_, 2])
            to = known_a_hs + np.array([0, 0, 4.0], np.float32) - eye
            hd = np.hypot(to[:, 0], to[:, 1]) + 1e-6
            ang_yaw = np.arctan2(to[:, 1], to[:, 0]) - yaw
            ang_pit = -np.arctan2(to[:, 2], hd) - pit
        # reticle distance to the enemy, in degrees: coarse (+-15) and fine (+-2) readings, both axes
        ey = np.degrees((ang_yaw + np.pi) % (2 * np.pi) - np.pi)
        ep_ = np.degrees(ang_pit)
        dist3 = _norm(to, axis=1) + 1e-6
        duck_ot_ = self.duck[opp]
        duck_ot_ = self._sm_e["duck"]
        on_target = self._seg_box(eye, eye + fdir.astype(np.float32) * 4000.0, known_a_hs,
                                  np.where(duck_ot_, TOP_DUCK, TOP)) & visible
        dist3 = _norm(known + np.array([0, 0, 4.0], np.float32) - eye, axis=1) + 1e-6
        size = np.degrees(np.arctan2(20.0, dist3)) / 10.0      # how big the target looks
        opp_feat = np.concatenate([[exact], [np.exp(-seen_t)], rel.T, ovel.T, [np.sin(ang_yaw)], [np.cos(ang_yaw)],
                                   [np.cos(ang_pit)], [np.sin(ang_pit)],
                                   [_clip(ey / 15.0, -1, 1)], [_clip(ey / 2.0, -1, 1)],
                                   [_clip(ep_ / 15.0, -1, 1)], [_clip(ep_ / 2.0, -1, 1)],
                                   [on_target.astype(np.float32)], [_clip(size, 0, 1)]], 0).T * (seen_t < 5)[:, None]
        # incoming projectiles (the opponent's), nearest N_PROJ: position, velocity, kind (rocket / grenade / plasma)
        rk = np.zeros((n, 9 * N_PROJ), np.float32)
        oth = self.others                                    # everybody else's projectiles
        orp, orv = self.rp[oth].reshape(n, -1, 3), self.rv[oth].reshape(n, -1, 3)
        ora, orw = self.ra[oth].reshape(n, -1), self.rw[oth].reshape(n, -1)
        dist = np.where(ora, _norm(orp - pos[:, None, :], axis=2), 1e9)
        order = np.argsort(dist, axis=1)[:, :N_PROJ]
        ar = np.arange(n)
        for j in (()):    # (the frame budget, 2026-10-29: PROJ_SEE's block replaces it below)
            idx = order[:, j]
            ok = dist[ar, idx] < 1500
            if self.fov_sight:
                to_p = orp[ar, idx] - eye
                dn = _norm(to_p, axis=1) + 1e-6
                ok &= ((to_p * fdir).sum(1) / dn > self.fov()[2]) | (dn < 400.0)
            rk[:, 9 * j:9 * j + 3] = rot(orp[ar, idx] - pos) / 1000.0 * ok[:, None]
            rk[:, 9 * j + 3:9 * j + 6] = rot(orv[ar, idx]) / 1000.0 * ok[:, None]
            kind = orw[ar, idx]
            rk[:, 9 * j + 6] = ok & (kind == RL)
            rk[:, 9 * j + 7] = ok & (kind == GL)
            rk[:, 9 * j + 8] = ok & (kind == PG)
        self._pm = None                                      # (N_V15's part of the projectiles, for _v15)
        rk, self._pm = self._proj(pos, eye, fdir, rot, vel)
        # items: where the nearest one of each big kind is (map knowledge), and whether it is up, but only
        # while looking at it from within 1500 units (no timers given: remembering them is the player's job)
        up = np.repeat(self.item_up, self.G, axis=0)                          # per player (its match)
        items = self._item_blocks([(ids, 0) for ids in self.slot_items], pos, eye, fdir, up, rot)
        own = _stack([self.hp / 200.0, self.armor / 200.0, np.minimum(self.cool, 1.5) / 1.5, self.pitch / 90.0,
                        (self.hp <= 0).astype(np.float32)], 1)
        # movement-round goal: where it is and the next waypoint on the way (zeros in every other round)
        goal = np.zeros((n, N_GOAL), np.float32)
        gi = np.nonzero(self.goal >= 0)[0]
        if len(gi) and self.field is not None:
            f = self.field
            g = self.goal[gi]
            node, _ = f.locate(pos[gi])
            nx = f.next[g, node]
            wp = np.where((nx >= 0)[:, None], f.nodes[np.maximum(nx, 0)], f.goals[g])
            cg, sg = c[gi], si[gi]

            def rotg(v):
                return _stack([cg * v[:, 0] + sg * v[:, 1], -sg * v[:, 0] + cg * v[:, 1], v[:, 2]], 1)
            goal[gi, 0] = 1.0
            goal[gi, 1:4] = rotg(f.goals[g] - pos[gi]) / 2000.0
            goal[gi, 4:7] = _clip(rotg(wp - pos[gi]) / 500.0, -1, 1)
        for cc in (np.unique(self.course[self.course >= 0]) if (self.course >= 0).any() else ()):
            C = self.courses[int(cc)]
            ci_ = np.nonzero(self.course == cc)[0]
            cg, sg = c[ci_], si[ci_]

            def ahead(dist_):
                pr = np.minimum(self.prog[ci_] + dist_, C["cum"][-1])
                return _stack([np.interp(pr, C["cum"], C["path"][:, 0]), np.interp(pr, C["cum"], C["path"][:, 1])], 1)

            def rotc(v):
                return _stack([cg * v[:, 0] + sg * v[:, 1], -sg * v[:, 0] + cg * v[:, 1]], 1)
            goal[ci_, 0] = 1.0
            if self.fov_sight:                               # the track has to be seen; only its far end is known
                goal[ci_, 1:3] = _clip(rotc(C["path"][-1][None] - pos[ci_, :2]) / 2000.0, -3, 3)
            else:
                goal[ci_, 1:3] = rotc(ahead(600.0) - pos[ci_, :2]) / 2000.0
                goal[ci_, 4:6] = _clip(rotc(ahead(200.0) - pos[ci_, :2]) / 500.0, -1, 1)
        obs = np.concatenate([rot(vel) / 400.0, ground[:, None], own, (self.mv) / 30.0, walls, floors, opp_feat, rk,
                              _EYE_NW[self.weapon][:, OBS_W], self.has[:, OBS_W].astype(np.float32),
                              (self.ammo / AMMO_MAX)[:, OBS_W], items, goal, self._extra(pos, vel, eye, fdir, up, rot, c, si,
                                                                                         yaw, pit, visible),
                              self._fight(pos, eye, rot, visible), self._mem(opp), self._routes(pos, rot),
                              self._ffa(pos, eye, rot, yaw, pit), self._pad_ear(yaw),   # the group block keeps its place
                              self._more(pos, rot, c, si, visible, opp_vel, seen_t), self._dense(eye, yaw, pit),
                              self._v9(pos, rot), self._intent(pos, rot, known, seen_t), self._drops(pos, eye, rot, fdir),
                              self._v14(vel, yaw, pit, eye, known, opp_vel, visible, opp),
                              self._v15(pos, yaw, pit, eye, known, seen_t, visible),
                              self._v02(pos, eye, rot, c, si, known, opp), self._b2(pos, c, si), self._b3(pos), self._es(opp),
                              self._raim(eye, yaw, pit, fdir, known, opp_vel, visible, opp, known_a), self._pref(pos, eye, yaw, pit, visible),
                              self._emerge(eye, yaw, pit, visible), self._drift(ey, ep_, visible, pos, known, opp), self._sm(pos, rot),
                              self._ord(pos, eye, yaw, pit), self._yt(), self._sp(pos, c, si, known, visible, opp),
                              self._ins(pos, eye, yaw, pit, rot),
                              self._dodge(pos, vel, known, opp_vel, visible, seen_t, opp, rf_, pick if self.focus_on else None),
                              self._fgo(pos, eye, yaw, pit), self._ahi(eye, yaw),
                              self._b24h(pos, eye, yaw, pit, c, si, known, visible),
                              self._b25m(pos, s, yaw, c, si),
                              self._b25b(pos, s, yaw, c, si), self._b30c()], 1)
        return obs.astype(np.float32)

    def _ffa(self, pos, eye, rot, yaw, pit):
        """more than two players (see N_FFA): up to two more enemies in view besides the one attended to, nearest
        the crosshair first: there, where (3), direction (yaw sin, cos; pitch sin), whether he faces this player.
        Then: enemies in view / 5, players beyond two / 4. Positions are as old as the reaction time."""
        n, G = self.n, self.G
        out = np.zeros((n, N_FFA), np.float32)
        if G == 2:
            return out
        self.ffa_hist.append((self.state[:, :3].copy(), self.acq2.copy(), self.yaw.copy()))
        while len(self.ffa_hist) > self.react_frames + 1:
            self.ffa_hist.pop(0)
        p_old, acq, yaw_old = self.ffa_hist[0]
        ar = np.arange(n)
        rest = acq.copy()
        rest[ar, self.fidx] = False                          # the attended enemy has his own inputs
        to = p_old[self.others] + np.array([0, 0, 4.0], np.float32) - eye[:, None, :]
        dist = _norm(to, axis=2) + 1e-6
        fdir = _stack([np.cos(pit) * np.cos(yaw), np.cos(pit) * np.sin(yaw), -np.sin(pit)], 1)
        off = np.where(rest, 1.0 - (to * fdir[:, None, :]).sum(2) / dist, 9.0)
        order = np.argsort(off, axis=1)
        for j in range(min(2, G - 2)):
            k = order[:, j]
            on = rest[ar, k]
            t_ = to[ar, k]
            o = self.others[ar, k]
            ay = np.arctan2(t_[:, 1], t_[:, 0]) - yaw
            ap = -np.arctan2(t_[:, 2], np.hypot(t_[:, 0], t_[:, 1]) + 1e-6) - pit
            back = np.arctan2(pos[:, 1] - p_old[o, 1], pos[:, 0] - p_old[o, 0]) - np.radians(yaw_old[o])
            blk = np.concatenate([np.ones((n, 1), np.float32), rot(p_old[o] - pos) / 1000.0,
                                  _stack([np.sin(ay), np.cos(ay), np.sin(ap), np.cos(back)], 1),
                                  np.eye(NW, dtype=np.float32)[self.weapon[o]][:, [RL, RG, LG]]], 1)   # what he holds (v9)
            out[:, 11 * j:11 * j + 11] = blk * on[:, None]
        out[:, 16] = acq.sum(1) / 5.0
        out[:, 17] = (G - 2) / 4.0
        return out

    def _b30c(self):
        """(3.0c, FINGER_IN) the inputs of N_30C (see there); zeros with the switch off. Reads only."""
        n = self.n
        out = np.zeros((n, N_30C), np.float32)
        wait_ = lambda hold_, cnt_: np.clip(np.maximum(0, hold_ - 1 - np.asarray(cnt_, np.int64)) / 4.0, 0.0, 2.0)   # noqa: E731
        out[:, 0:5] = wait_(FINGER_HOLD[None, :], self.key_hold[:n])
        out[:, 5] = wait_(MOUSE_HOLD[0], self.mouse_hold[:n, 0])
        wk_ = getattr(self, "wkey_hold", None)
        out[:, 6] = wait_(4, wk_[:n] if (wk_ is not None and len(wk_) >= n) else np.full(n, 4, np.int64))
        out[:, 7] = np.asarray(self.walk_last[:n], bool)
        out[:, 8] = np.asarray(self.fire_last[:n], bool)
        return out

    @staticmethod
    def _chain_3wps(F_, g, nd, g_after=None, nd_after=None):
        """3-step nav-graph lookahead with teleporter/pad via-portal handling and optional via->macro chaining."""
        M_ = len(g)
        g_cur = g.copy()
        c_cur = nd.copy()
        done_goal = c_cur < 0
        has_after = g_after is not None and nd_after is not None
        on_first = np.full(M_, has_after, dtype=bool)
        wps, portals = [], []
        for _ in range(3):
            cs = np.maximum(c_cur, 0)
            nx = np.where(done_goal, -1, F_.next[g_cur, cs])
            via = F_.via[g_cur, cs]
            use_via = (~done_goal) & (nx >= 0) & (~np.isnan(via[:, 0]))
            wp = np.where((nx >= 0)[:, None], F_.nodes[np.maximum(nx, 0)], F_.goals[g_cur])
            wp = np.where(use_via[:, None], via, wp)
            wps.append(wp)
            portals.append(use_via)
            hit_first_end = on_first & (nx < 0)
            if has_after and hit_first_end.any():
                g_cur = np.where(hit_first_end, g_after, g_cur)
                c_cur = np.where(hit_first_end, nd_after, nx)
                on_first = on_first & (~hit_first_end)
                done_goal = c_cur < 0
            else:
                c_cur = nx
                done_goal = done_goal | (nx < 0)
        return wps[0], wps[1], wps[2], portals[0], portals[1]

    def _tangent_250(self, pos, c, si):
        """(2.5b) unit 2D world-frame corridor tangent ~250 u ahead along the active path."""
        n = self.n
        ux, uy = c[:n].copy(), si[:n].copy()
        if self.courses and (self.course[:n] >= 0).any():
            for cc in np.unique(self.course[:n][self.course[:n] >= 0]):
                C = self.courses[int(cc)]
                ci_ = np.nonzero(self.course[:n] == cc)[0]
                pr = np.minimum(self.prog[ci_] + 250.0, C["cum"][-1])
                ax = np.interp(pr, C["cum"], C["path"][:, 0])
                ay = np.interp(pr, C["cum"], C["path"][:, 1])
                dx, dy = ax - pos[ci_, 0], ay - pos[ci_, 1]
                nm = np.hypot(dx, dy)
                ux[ci_] = np.where(nm >= 1e-4, dx / np.maximum(nm, 1e-6), c[ci_])
                uy[ci_] = np.where(nm >= 1e-4, dy / np.maximum(nm, 1e-6), si[ci_])
        R = self.route
        if R is not None:
            node = R.locate(pos)
            k = self.intent[:n]
            gi = self._trip_goal(k, node)
            alt = self._alt()
            for m_, X_ in alt:
                gi[m_] = self._trip_goal(k[m_], node[m_], X_, who=np.nonzero(m_)[0])
            covered = (self.course[:n] >= 0) if self.courses else np.zeros(n, bool)
            flds = []
            for m_, X_ in alt:
                mb = m_ & ~covered
                if mb.any():
                    flds.append((mb, X_))
                    covered |= mb
            if (~covered).any():
                flds.append((~covered, R))
            has_via = False and getattr(self, "nr_n", -1) == n and bool(self.nr_tg)
            for mb, F_ in flds:
                idx = np.nonzero(mb)[0]
                g = np.maximum(gi[idx], 0)
                nd = node[idx]
                ok = (gi[idx] >= 0) & (F_.T[g, nd] < 1e8)
                wp1, wp2, wp3, p1, p2 = self._chain_3wps(F_, g, nd)
                d1 = np.hypot(wp1[:, 0] - pos[idx, 0], wp1[:, 1] - pos[idx, 1])
                d2 = np.hypot(wp2[:, 0] - pos[idx, 0], wp2[:, 1] - pos[idx, 1])
                tgt = np.where((p1 | (d1 >= 200.0))[:, None], wp1[:, :2],
                               np.where((p2 | (d2 >= 160.0))[:, None], wp2[:, :2], wp3[:, :2]))
                if has_via:
                    g0_f = self.nr_g0.get(id(F_))
                    vb = (k[idx] > 0) & (k[idx] != EN_INTENT) & (self.via_c[idx] >= 0) & (self.run_k[idx] < 0)
                    if g0_f is not None and vb.any():
                        vc = self.via_c[idx[vb]]
                        gvx = g0_f + vc
                        ok_v = F_.T[gvx, nd[vb]] < 1e8
                        nd_v = self.nr_node[vc]
                        v1, v2, v3, vp1, vp2 = self._chain_3wps(F_, gvx, nd[vb], g[vb], nd_v)
                        dv1 = np.hypot(v1[:, 0] - pos[idx[vb], 0], v1[:, 1] - pos[idx[vb], 1])
                        dv2 = np.hypot(v2[:, 0] - pos[idx[vb], 0], v2[:, 1] - pos[idx[vb], 1])
                        tgt_v = np.where((vp1 | (dv1 >= 200.0))[:, None], v1[:, :2],
                                         np.where((vp2 | (dv2 >= 160.0))[:, None], v2[:, :2], v3[:, :2]))
                        tgt[vb] = np.where(ok_v[:, None], tgt_v, tgt[vb])
                        ok[vb] = ok[vb] | ok_v
                dx = tgt[:, 0] - pos[idx, 0]
                dy = tgt[:, 1] - pos[idx, 1]
                nm = np.hypot(dx, dy)
                good = ok & (nm >= 1e-4)
                ux[idx] = np.where(good, dx / np.maximum(nm, 1e-6), c[idx])
                uy[idx] = np.where(good, dy / np.maximum(nm, 1e-6), si[idx])
        return ux, uy

    def _b25b(self, pos, s, yaw, c, si):
        """(2.5b) 16 clean-sheet proprioceptive CGaz, 250u tangent, speed, pmf_jump_held & radial hazard cols."""
        n = self.n
        out = np.zeros((n, N_25B), np.float32)
        return out
        vx, vy = s[:n, 3], s[:n, 4]
        spd = np.hypot(vx, vy)
        psi_v = np.where(spd >= 20.0, np.arctan2(vy, vx), yaw[:n])
        psi = yaw[:n]
        air = s[:n, 6] < 0.5
        jump_held_now = self.key_last[:n, 2] > 0.5
        v_w = np.where(air & jump_held_now, 261.28, 320.0)
        theta_opt = np.where(spd > v_w - 2.56, np.arccos(_clip((v_w - 2.56) / np.maximum(spd, 1e-6), -1.0, 1.0)), 0.0)
        psi_wa = psi_v + theta_opt - np.pi / 4.0
        d_wa = np.arctan2(np.sin(psi_wa - psi), np.cos(psi_wa - psi))
        psi_wd = psi_v - theta_opt + np.pi / 4.0
        d_wd = np.arctan2(np.sin(psi_wd - psi), np.cos(psi_wd - psi))
        out[:, 0] = np.sin(d_wa).astype(np.float32)
        out[:, 1] = np.cos(d_wa).astype(np.float32)
        out[:, 2] = np.sin(d_wd).astype(np.float32)
        out[:, 3] = np.cos(d_wd).astype(np.float32)
        ux, uy = self._tangent_250(pos, c, si)
        out[:, 4] = (c[:n] * ux + si[:n] * uy).astype(np.float32)
        out[:, 5] = (-si[:n] * ux + c[:n] * uy).astype(np.float32)
        out[:, 6] = _clip((spd - 320.0) / 320.0, -1.0, 2.0).astype(np.float32)
        out[:, 7] = self.jump_held[:n].astype(np.float32)
        _, _, _, floors96, starts96 = self._obs_rays
        ez96 = starts96[:n, :, 2] - floors96[:n] * 256.0
        pts96 = np.stack([starts96[:n, :, 0], starts96[:n, :, 1], ez96 + 4.0], 2).reshape(-1, 3).astype(np.float32)
        cc96 = self.w.contents_n(pts96).reshape(n, N_FLOOR)
        haz96 = (floors96[:n] >= 0.99) | ((cc96 & (C_LAVA | C_SLIME)) != 0)
        if self.courses and (self.course[:n] >= 0).any():
            for cc in np.unique(self.course[:n][self.course[:n] >= 0]):
                ci_ = np.nonzero(self.course[:n] == cc)[0]
                haz96[ci_] |= (ez96[ci_] <= self.courses[int(cc)]["fall_z"] + 32.0)
        if len(self.hurt_zones):
            sx96, sy96 = starts96[:n, :, 0], starts96[:n, :, 1]
            for hz in self.hurt_zones:
                inxy = (sx96 >= hz[0]) & (sx96 <= hz[3]) & (sy96 >= hz[1]) & (sy96 <= hz[4])
                kill = hz[6] >= 1000
                hit = inxy & ((ez96 <= hz[5]) if kill else ((ez96 >= hz[2] - 8) & (ez96 <= hz[5] + 8)))
                haz96 |= hit
        out[:, 8:16] = haz96.astype(np.float32)
        out *= np.float32(MOVE25B_G)
        return out

    def _b25m(self, pos, s, yaw, c, si):
        """(2.5a) 28 kinesthetic, strafe-cone, route lookahead & ledge-sight columns (zeros when MOVE25_G == 0)."""
        n = self.n
        out = np.zeros((n, N_25M), np.float32)
        return out
        pos32 = np.asarray(pos, np.float32)
        c32 = np.asarray(c, np.float32)
        si32 = np.asarray(si, np.float32)
        out[:, 0] = _clip(self.hb[:n, 0] / 30.0, -2.0, 2.0)
        out[:, 1] = _clip(self.hb[:n, 1] / 30.0, -2.0, 2.0)
        out[:, 2] = (~self.jump_held[:n] | (self.key_hold[:n, THUMB] >= FINGER_HOLD[THUMB])).astype(np.float32)
        out[:, 3] = _clip((FINGER_HOLD[THUMB] - self.key_hold[:n, THUMB]) / 4.0, 0.0, 1.0)
        out[:, 4] = _clip(np.maximum(FINGER_HOLD[RING] - self.key_hold[:n, RING],
                                     FINGER_HOLD[INDEX] - self.key_hold[:n, INDEX]) / 4.0, 0.0, 1.0)
        out[:, 5] = self.walk_last[:n].astype(np.float32)
        air = s[:n, 6] < 0.5
        if air.any():
            fr_d = self.w.rays(pos32[air], np.array([[0.0, 0.0, -1.0]], np.float32), 512.0)[:, 0]
            h_ = np.maximum(0.0, fr_d * 512.0 - 24.0)
            vz = s[air, 5]
            t_land = (vz + np.sqrt(np.maximum(0.0, vz * vz + 1600.0 * h_))) / 800.0
            out[air, 6] = _clip(t_land / 0.5, 0.0, 1.0)
        v_xy = np.hypot(s[:n, 3], s[:n, 4])
        vw_ = np.where(air & (self.key_last[:n, 2] > 0.5), 261.28, 320.0)
        cos_opt = np.where(v_xy > 50.0, np.minimum(1.0, vw_ / np.maximum(v_xy, vw_)), 1.0)
        out[:, 7] = cos_opt.astype(np.float32)
        fast = v_xy > 50.0
        if fast.any():
            vel_yaw = np.arctan2(s[fast, 4], s[fast, 3])
            off_opt = np.radians(45.0) - np.arccos(_clip(cos_opt[fast], 0.0, 1.0))
            d1 = (yaw[fast] - (vel_yaw + off_opt) + np.pi) % (2.0 * np.pi) - np.pi
            d2 = (yaw[fast] - (vel_yaw - off_opt) + np.pi) % (2.0 * np.pi) - np.pi
            d_near = np.where(np.abs(d1) <= np.abs(d2), d1, d2)
            out[fast, 8] = _clip(np.degrees(d_near) / 45.0, -1.0, 1.0).astype(np.float32)
        R = self.route
        if R is not None:
            node = R.locate(pos)
            k = self.intent[:n]
            gi = self._trip_goal(k, node)
            alt = self._alt()
            for m_, X_ in alt:
                gi[m_] = self._trip_goal(k[m_], node[m_], X_, who=np.nonzero(m_)[0])
            covered = np.zeros(n, bool)
            flds = []
            for m_, X_ in alt:
                mb = m_ & ~covered
                if mb.any():
                    flds.append((mb, X_))
                    covered |= mb
            if (~covered).any():
                flds.append((~covered, R))
            for mb, F_ in flds:
                idx = np.nonzero(mb)[0]
                g = np.maximum(gi[idx], 0)
                nd = node[idx]
                t = F_.T[g, nd]
                ok = (gi[idx] >= 0) & (t < 1e8)
                n1 = F_.next[g, nd]
                wp1 = np.where((n1 >= 0)[:, None], F_.nodes[np.maximum(n1, 0)], F_.goals[g])
                n2 = np.where(n1 >= 0, F_.next[g, np.maximum(n1, 0)], -1)
                wp2 = np.where((n2 >= 0)[:, None], F_.nodes[np.maximum(n2, 0)], F_.goals[g])
                n3 = np.where(n2 >= 0, F_.next[g, np.maximum(n2, 0)], -1)
                wp3 = np.where((n3 >= 0)[:, None], F_.nodes[np.maximum(n3, 0)], F_.goals[g])
                ci, si_ = c[idx], si[idx]
                for col0, wp_k in ((9, wp1), (12, wp2), (15, wp3)):
                    dv = wp_k - pos[idx]
                    rv = _stack([ci * dv[:, 0] + si_ * dv[:, 1], -si_ * dv[:, 0] + ci * dv[:, 1], dv[:, 2]], 1)
                    out[idx, col0:col0 + 3] = _clip(rv / 300.0, -1.5, 1.5) * ok[:, None]
                if hasattr(F_, "jd"):
                    out[idx, 18] = ((F_.jd[g, nd] < 256.0) & ok).astype(np.float32)
                out[idx, 19] = ((~np.isnan(F_.via[g, nd, 0])) & ok).astype(np.float32)
                out[idx, 20] = ((wp1[:, 2] < pos[idx, 2] - 48.0) & ok).astype(np.float32)
                out[idx, 21] = ok.astype(np.float32)
        fwd_xy = _stack([c32, si32, np.zeros(n, np.float32)], 1).astype(np.float32)
        dn_dir = np.array([[0.0, 0.0, -1.0]], np.float32)
        for col_i, d_ in ((22, 16.0), (23, 40.0)):
            fr_fwd = self.w.rays_each(pos32, fwd_xy[:, None, :], np.float32(d_))[:, 0]
            d_eff = np.float32(d_) * fr_fwd * np.float32(0.95)
            p_dn = _stack([pos32[:, 0] + c32 * d_eff, pos32[:, 1] + si32 * d_eff, pos32[:, 2]], 1).astype(np.float32)
            fr_dn = self.w.rays(p_dn, dn_dir, 256.0)[:, 0]
            out[:, col_i] = _clip((fr_dn * 256.0 - 24.0) / 232.0, 0.0, 1.0)
        p_shin = _stack([pos32[:, 0], pos32[:, 1], pos32[:, 2] - np.float32(18.0)], 1).astype(np.float32)
        p_waist = _stack([pos32[:, 0], pos32[:, 1], pos32[:, 2] + np.float32(8.0)], 1).astype(np.float32)
        fr_shin = self.w.rays_each(p_shin, fwd_xy[:, None, :], 64.0)[:, 0]
        fr_waist = self.w.rays_each(p_waist, fwd_xy[:, None, :], 64.0)[:, 0]
        out[:, 24] = _clip(fr_waist - fr_shin, -1.0, 1.0)
        p_ceil = _stack([pos32[:, 0] + c32 * np.float32(32.0), pos32[:, 1] + si32 * np.float32(32.0),
                         pos32[:, 2] + np.float32(24.0)], 1).astype(np.float32)
        out[:, 25] = (1.0 - self.w.rays(p_ceil, np.array([[0.0, 0.0, 1.0]], np.float32), 40.0)[:, 0]).astype(np.float32)
        out *= np.float32(MOVE25_G)
        return out

    def _b24h(self, pos, eye, yaw, pit, c, si, known, visible):
        """(2.4h) 54 columns: 30 foveal+mid-field 3D sight rays (0..29), 16 360-deg close-range <=256 u wall rays (30..45),
        4 causal step_to_cover cols (46..49), and 4 unseen corner/lip rocket splash cols (50..53)."""
        n = self.n
        out = np.zeros((n, N_24H), np.float32)
        if self._obs_dead(N_24H + N_25M + N_25B + N_30C, N_24H) or (SIGHT24_G <= 0.0 and RAIM_BELIEF <= 0.0):
            return out
        sg_ = float(SIGHT24_G)
        zf = np.where(self.zoom[:n], ZOOM, 1.0)[:, None]
        vg = self.view_grid_24h
        gy = yaw[:n, None] + vg[None, :, 0] * zf
        gp = pit[:n, None] + vg[None, :, 1] * zf
        vd30 = _stack([np.cos(gp) * np.cos(gy), np.cos(gp) * np.sin(gy), -np.sin(gp)], 2).astype(np.float32)
        out[:, :30] = self.w.rays_each(eye[:n].astype(np.float32), vd30, 3000.0, mask=self.sight) * sg_
        out[:, 30:46] = np.minimum(self.walls[:n] * 2.0, 1.0).astype(np.float32) * sg_
        k_m = self.kind[np.arange(n) // (self._others_arr().shape[1] + 1)]
        alone = (k_m == MOVE) | (k_m == SOLO) | (k_m == RCE) | ((k_m == COURSE) & ~self.gun[:n])
        vis_b = np.asarray(visible, bool)[:n]
        bsrc_, bok_ = self._bel_src("cover24", np.nonzero((~alone) & (self.hp[:n] > 0) & ~vis_b)[0])
        bel_ok = np.asarray(bok_ if bok_ is not None else np.zeros(n, bool), bool)[:n]
        bt_now = np.asarray(getattr(self, "v02_bt_now", np.full(n, 99.0, np.float32)), np.float32)[:n]
        has_ref = (~alone) & (self.hp[:n] > 0) & (vis_b | (bel_ok & (bt_now < 5.0)))
        idx = np.nonzero(has_ref)[0]
        if len(idx):
            bel_a = np.asarray(self.v02_bel if bsrc_ is None else bsrc_, np.float32)
            ref_pos = np.where(vis_b[idx, None], known[idx], bel_a[idx]).astype(np.float32)
            ref_eye = ref_pos + np.array([0.0, 0.0, VIEW_H], np.float32)
            e_i = eye[idx].astype(np.float32)
            out[idx, 46] = (1.0 - self._v02_clear(e_i, ref_eye).astype(np.float32)) * sg_
            ci, si_ = c[idx], si[idx]
            for col_i, w_i in ((47, 4), (48, 12), (49, 8)):
                wd = self.wall_dirs[w_i]
                dv = _stack([ci * wd[0] - si_ * wd[1], si_ * wd[0] + ci * wd[1],
                             np.zeros(len(idx), np.float32)], 1).astype(np.float32)
                d_step = np.minimum(72.0, np.maximum(0.0, self.walls[idx, w_i] * 512.0 - 18.0))
                step_eye = (e_i + dv * d_step[:, None]).astype(np.float32)
                out[idx, col_i] = (1.0 - self._v02_clear(step_eye, ref_eye).astype(np.float32)) * sg_
        out[:, 50:54] = self._raim_lip[:n]
        return out

    def _ahi(self, eye, yaw):
        """(2.2c, AHEAD_IN) the inputs of N_AH (see AHEAD_IN): for 1, 2 and 4 s the brain's place of the enemy from his eye (forward, left, up in
        his yaw; its distance; thousands of units), then that there is an answer. Reads only; keeps nothing."""
        n = self.n
        out = np.zeros((n, N_AH), np.float32)
        fut = getattr(self, "brain_fut", None)
        if not True or fut is None or len(fut) < n:
            return out
        ok = np.asarray(getattr(self, "brain_ok", np.zeros(n, bool)), bool)[:n].astype(np.float32)
        r_ = np.radians(np.asarray(yaw, np.float64)[:n])
        c_, s_ = np.cos(r_), np.sin(r_)
        e_ = np.asarray(eye, np.float64)[:n]
        for k_ in range(3):
            d_ = np.asarray(fut[:n, k_], np.float64) - e_
            out[:, 4 * k_] = (c_ * d_[:, 0] + s_ * d_[:, 1]) / 1000.0 * ok
            out[:, 4 * k_ + 1] = (-s_ * d_[:, 0] + c_ * d_[:, 1]) / 1000.0 * ok
            out[:, 4 * k_ + 2] = d_[:, 2] / 1000.0 * ok
            out[:, 4 * k_ + 3] = np.hypot(d_[:, 0], d_[:, 1]) / 1000.0 * ok
        out[:, 12] = ok
        return out

    def _fgo(self, pos, eye, yaw, pit):
        """(2.2b, FIGHT) the inputs of N_FG (see there). Reads only; keeps nothing."""
        n = self.n
        out = np.zeros((n, N_FG), np.float32)
        k = self.fgt_k[:n]
        for j_ in range(4):
            out[:, j_] = k == j_ + 1
        br_ = self.stats.get("brain_read")                   # (its reading of the belief counts no reader: the counters as without it)
        br_ = None if br_ is None else np.copy(br_)
        bel, bok = self._bel_base("hunt", np.zeros(0, np.int64)) if k.any() else (None, None)
        if br_ is not None:
            self.stats["brain_read"] = br_
        else:
            self.stats.pop("brain_read", None)
        if bel is None:
            bel, bok = np.zeros((n, 3), np.float32), np.zeros(n, bool)
        bel, bok = np.asarray(bel, np.float32)[:n], np.asarray(bok, bool)[:n]
        him_ = k == 1
        pt = np.where(him_[:, None], bel, self.cmb_rt[:n])
        pok = np.where(him_, bok, (k > 1) & self.cmb_ok[:n])
        lk = np.where(him_[:, None], bel, self.cmb_lk[:n])
        lok = np.where(him_, bok, (k > 1) & self.cmb_lok[:n])
        for c0_, p_, o_, ht_ in ((4, pt, pok, True), (10, lk, lok, False)):
            ey_, ep_ = self._aim_at(eye, p_, yaw, pit)
            of_ = o_.astype(np.float32)
            out[:, c0_] = np.sin(np.radians(ey_)) * of_
            out[:, c0_ + 1] = np.cos(np.radians(ey_)) * of_
            out[:, c0_ + 2] = np.clip(ep_ / 90.0, -1.0, 1.0) * of_
            out[:, c0_ + 3] = np.minimum(np.linalg.norm(p_ - eye, axis=1) / 2000.0, 2.0) * of_
            if ht_:
                out[:, c0_ + 4] = np.clip((p_[:, 2] - pos[:, 2]) / 200.0, -3.0, 3.0) * of_
                out[:, c0_ + 5] = of_
            else:
                out[:, c0_ + 4] = of_
        on_tgt_ = (self.intent[:n] > 0) | (False)
        out[:, 15] = np.where(on_tgt_, np.minimum(self.intent_t[:n] / 10.0, 2.0), 0.0)
        sc_ = np.asarray(self.fg_score, np.float32)
        if len(sc_) == n:
            out[:, 16:20] = np.clip(sc_, -5.0, 5.0)
        return out * np.float32(FG_IN_G)

    # ------------------------------------------------------------------------------------------- 2.0b: the table of the map
    def _sp_bel(self):
        """(SPACE_IN) the believed place of the unseen enemy and that he believes one, as _bel_base reads them (the rule's, or the
        brain's for a life on it), without the readers' counters"""
        bel, ok = getattr(self, "v02_bel", None), getattr(self, "v02_bel_ok", None)
        if bel is None or ok is None or len(bel) != self.n:
            return None, None
        self._brain_init()
        on = self.brain_life
        if on.any():
            bt = getattr(self, "v02_bt_now", None)
            win = (np.asarray(bt, np.float32) < BRAIN_KNOWN) if (BRAIN_KNOWN > 0 and bt is not None and len(bt) == self.n) \
                else np.ones(self.n, bool)
            return (np.where(on[:, None], self.brain_bel, np.asarray(bel, np.float32)).astype(np.float32),
                    np.where(on, self.brain_ok & win, np.asarray(ok, bool)))
        return np.asarray(bel, np.float32), np.asarray(ok, bool)

    def _sp(self, pos, c, si, known, visible, opp):
        """(2.0b) the inputs of N_SP + N_SPT (see SPACE_IN). Keeps sp_w (the weapon last seen in the enemy's hand) and nothing else"""
        n = self.n
        out = np.zeros((n, N_SP + N_SPT), np.float32)
        S = self.space
        return out
        opp = np.asarray(opp, np.int64)
        vis = np.asarray(visible, bool)[:n]
        if self.sp_w is None or len(self.sp_w) != n:
            self.sp_w = np.full(n, MG, np.int64)
        self.sp_w = np.where(self._evd("sp_dead", self.hp[opp] <= 0), MG,
                             np.where(vis, self._sm_e["weapon"], self.sp_w)).astype(np.int64)
        bel, bok = self._sp_bel()
        if bel is None:
            bel, bok = np.asarray(known, np.float32)[:n], np.zeros(n, bool)
        place = np.where(vis[:, None], np.asarray(known, np.float32)[:n], bel)
        ok = (vis | bok) & (self.hp[:n] > 0)
        if not ok.any() or SPACE_GATE <= 0:
            return out
        me, en = S.at(pos), S.at(place)
        wm, we = self.weapon[:n], self.sp_w
        thr, put = S.threat(en, me, we), S.threat(me, en, wm)
        d, gain = S.safer(me, en, we)
        _, agg = S.zone_cover(me, en, wm, we)
        blk = np.zeros((n, N_SP), np.float32)
        blk[:, 0] = 1.0
        blk[:, 1] = np.minimum(thr / SP_DMG, 1.5)
        blk[:, 2] = np.minimum(put / SP_DMG, 1.5)
        blk[:, 3] = np.clip((put - thr) / SP_DMG, -1.5, 1.5)
        g_ = np.minimum(gain / SP_GAIN, 1.0)
        blk[:, 4] = (c * d[:, 0] + si * d[:, 1]) * g_
        blk[:, 5] = (-si * d[:, 0] + c * d[:, 1]) * g_
        blk[:, 6] = g_
        blk[:, 7] = agg
        tg = np.zeros((n, len(INTENTS), 3), np.float32)
        R = self.route
        same_ = R is not None and len(R.nodes) == S.n
        for k_ in range(1, len(INTENTS)):
            if k_ == EN_INTENT:
                continue
            g = self.intent_gi[k_] if k_ < len(self.intent_gi) else -1
            if g is not None and g >= 0 and g < len(self.route_item):
                tp = self.item_pos[self.route_item[g]]
            elif k_ >= HOLD_INTENT and (k_ - HOLD_INTENT) < len(self.hold_pos):
                tp, g = self.hold_pos[k_ - HOLD_INTENT], -1
            else:
                continue
            tn = np.full(n, int(S.at(tp[None])[0]), np.int64)
            t_at = S.threat(en, tn, we)
            tg[:, k_, 0] = np.minimum(t_at / SP_DMG, 1.5)
            tg[:, k_, 1] = np.clip((S.threat(tn, en, wm) - t_at) / SP_DMG, -1.5, 1.5)
            way = t_at * 0.0
            if g >= 0 and same_ and g < len(R.next):         # (the way's next points: the walking map's own, the table's numbers)
                cur = np.asarray(R.locate(pos), np.int64)
                for _ in range(SP_HOPS):
                    nx = R.next[g, cur]
                    cur = np.where(nx >= 0, nx, cur)
                    way = np.maximum(way, S.threat(en, cur, we))
            else:
                way = t_at
            tg[:, k_, 2] = np.minimum(way / SP_DMG, 1.5)
        out[:, :N_SP] = blk
        out[:, N_SP:] = tg.reshape(n, -1)
        out *= (ok.astype(np.float32) * np.float32(SPACE_GATE))[:, None]
        return out

    def _yt(self):
        """(1.7b) the inputs of N_YT (see there): the yellow armors' timers from the item belief. Reads only; keeps nothing."""
        n = self.n
        out = np.zeros((n, N_YT), np.float32)
        if not True or not self.route_item:
            return out
        for j_, lab_ in enumerate(("YA", "YA2")):
            if lab_ not in self.route_goal:
                continue
            g_ = self.route_goal.index(lab_)
            if g_ >= self.bel_t.shape[1]:
                continue
            bt_ = self.bel_t[:n, g_]
            kn_ = (bt_ < 90.0).astype(np.float32)
            out[:, 2 * j_] = kn_
            out[:, 2 * j_ + 1] = np.minimum(np.maximum(bt_, 0.0) / 25.0, 2.0) * kn_
        return out

    def _fin_belief(self):
        """(2.1, the finish time) his BELIEF of the enemy's stack, never the truth -> (stack [n], its spread [n], he has one [n],
        the distance's band [n] of FIN_BANDS). A life on the brain (BRAIN_READ): the brain's stack band odds times BRAIN_BAND_MID
        and the spread of those odds (no answer: no belief); any other seat: the stack belief of EN_STACK (what he dealt, heard and
        saw) and its spread; neither: none. The distance: to the enemy in his view, else to where he believes him, else FIN_MID.
        A read: the readers' counters are put back."""
        n = self.n
        ar = np.arange(n)
        foe = self._others_arr()[:n, 0]
        st, sd, ok = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, bool)
        eh = getattr(self, "es_h", None)
        if True and eh is not None and len(eh) == n:
            so = self._slot(foe)
            st = (self.es_h[ar, so] + self.es_a[ar, so]).astype(np.float32)
            sd = np.sqrt(np.maximum(self.es_vh[ar, so] + self.es_va[ar, so], 0.0)).astype(np.float32)
            ok = np.ones(n, bool)
        bl = getattr(self, "brain_life", None)
        if True and bl is not None and len(bl) == n and np.asarray(bl, bool).any():
            on = np.asarray(bl, bool)
            b = np.asarray(self.brain_band, np.float64)[:n]
            tot = b.sum(1)
            bo = on & np.asarray(self.brain_ok, bool)[:n] & (tot > 1e-6)
            m = (b @ BRAIN_BAND_MID.astype(np.float64)) / np.maximum(tot, 1e-6)
            v = (b @ (BRAIN_BAND_MID.astype(np.float64) ** 2)) / np.maximum(tot, 1e-6) - m * m
            st = np.where(on, np.where(bo, m, 0.0), st).astype(np.float32)
            sd = np.where(on, np.where(bo, np.sqrt(np.maximum(v, 0.0)), 0.0), sd).astype(np.float32)
            ok = np.where(on, bo, ok)
        pos = self.state[:n, :3].astype(np.float32)
        vis = np.asarray(getattr(self, "visible", np.zeros(n, bool)), bool)[:n]
        bel, bok = self._ins_bel()
        d = np.where(vis, np.linalg.norm(pos - pos[foe], axis=1), np.where(bok, np.linalg.norm(pos - bel, axis=1), FIN_MID))
        return st, sd, ok, np.digitize(d, FIN_BANDS).astype(np.int64)

    def _fin(self):
        """(2.1, the finish time; see FIN_T) -> (fin [n, NW], fin_hi [n, NW], fire [n, NW], he has a belief [n]), as the inputs
        carry them: seconds to finish the enemy with each weapon / FIN_T and the cautious one (his believed stack plus its spread),
        at most 2 (2: a weapon he cannot use, a rate of 0, no belief); seconds of fire he has with it / FIN_FIRE_T, at most 2 (the
        gauntlet he owns: 2). A dead seat: zeros."""
        n = self.n
        st, sd, ok, band = self._fin_belief()
        alive = self.hp[:n] > 0
        has = self.has[:n].astype(bool)
        am = np.asarray(self.ammo[:n], np.float32)
        isg = (np.arange(NW) == G)[None, :]
        use = has & ((am > 0) | isg) & alive[:, None]
        rate = np.asarray(FIN_RATE, np.float32)[:, band].T    # [n, NW]
        can = use & ok[:, None] & (rate > 0)
        r_ = np.maximum(rate, 1e-6)
        fin = np.where(can, np.minimum(st[:, None] / r_ / FIN_T, 2.0), 2.0)
        fhi = np.where(can, np.minimum((st + sd)[:, None] / r_ / FIN_T, 2.0), 2.0)
        fire = np.where(use, np.where(isg, 2.0, np.minimum(am * W_REFIRE[None, :] / FIN_FIRE_T, 2.0)), 0.0)
        af = alive[:, None]
        return (fin * af).astype(np.float32), (fhi * af).astype(np.float32), (fire * af).astype(np.float32), ok & alive

    def _ins_bel(self):
        """(2.1) where he believes the enemy [n, 3] and that he believes a place [n], read for the instruction (the readers'
        counters as without the reading)"""
        n = self.n
        br_ = self.stats.get("brain_read")
        br_ = None if br_ is None else np.copy(br_)
        try:
            bel, bok = self._bel_base("hunt", np.zeros(0, np.int64))
        finally:
            if br_ is not None:
                self.stats["brain_read"] = br_
            else:
                self.stats.pop("brain_read", None)
        if bel is None or bok is None or len(bel) != n:
            return np.zeros((n, 3), np.float32), np.zeros(n, bool)
        return np.asarray(bel, np.float32)[:n], np.asarray(bok, bool)[:n]

    def _obs_dead(self, from_end, width):
        """(FAST_OBS) True if all `width` columns ending `from_end - width` from OBS_DIM are absent from _obs_keep_mask."""
        return False
        km = getattr(self, "_obs_keep_mask", None)
        if km is None or len(km) < from_end:
            return False
        i0 = len(km) - from_end
        return not bool(km[i0:i0 + width].any())

    def _ins(self, pos, eye, yaw, pit, rot):
        """(2.1, INSTR) the inputs of N_INS (see there). Reads only; keeps nothing."""
        n = self.n
        out = np.zeros((n, N_INS), np.float32)
        return out
        ar = np.arange(n)
        c1 = N_INS - N_FIN                                   # (third pass) the finish time: the weapon in his hand, for every living seat
        fin_, fhi_, fire_, fok_ = self._fin()
        hw_ = np.clip(self.weapon[:n], 0, NW - 1)
        tail = np.stack([fin_[ar, hw_], fhi_[ar, hw_], fire_[ar, hw_], fok_.astype(np.float32)], 1)
        out[:, c1 + 3:] = tail
        v = self.ins_v[:n]
        on = v > 0
        if not on.any():
            return out
        f = on.astype(np.float32)
        c = 0
        out[ar, v] = 1.0                                     # the verb ("none" for a seat under none: zeroed below)
        c += len(INS_VERBS)
        st = self.ins_st[:n]
        out[:, c], out[:, c + 1], out[:, c + 2] = st == INS_DOING, st == INS_DONE, st == INS_FAILED
        out[:, c + 3] = np.minimum(self.ins_t[:n] / 10.0, 2.0)
        c += 4
        pok = self.ins_pok[:n]
        pf = pok.astype(np.float32)
        rel = self.ins_p[:n] - pos
        r_ = rot(rel)
        out[:, c] = np.clip(r_[:, 0] / 1000.0, -2.0, 2.0) * pf
        out[:, c + 1] = np.clip(r_[:, 1] / 1000.0, -2.0, 2.0) * pf
        out[:, c + 2] = np.clip(rel[:, 2] / 200.0, -3.0, 3.0) * pf
        if self.om is not None and self.route is not None and pok.any():
            w_ = np.nonzero(pok)[0]
            R = self.route
            out[w_, c + 3] = np.minimum(self.om["walk"][R.locate(pos[w_]), R.locate(self.ins_p[w_])] / 10.0, 2.0)
        out[:, c + 4] = pf
        c += 5
        ook = self.ins_ook[:n]
        of = ook.astype(np.float32)
        pt = self.ins_o[:n]
        ey, ep = self._aim_at(eye, pt, yaw, pit)
        dist = np.linalg.norm(pt - eye, axis=1)
        out[:, c] = np.clip(ey / 180.0, -1.0, 1.0) * of
        out[:, c + 1] = np.clip(ep / 90.0, -1.0, 1.0) * of
        out[:, c + 2] = np.minimum(dist / 1000.0, 3.0) * of
        out[:, c + 3] = (np.abs(ey) < math.degrees(FOV_H)) & (np.abs(ep) < math.degrees(FOV_V)) & ook
        if ook.any():
            w_ = np.nonzero(ook)[0]
            out[w_, c + 4] = self._v02_clear(eye[w_], pt[w_])
        c += 5
        w = self.ins_w[:n]
        hw = np.nonzero(on & (w >= 0))[0]
        out[hw, c + np.clip(w[hw], 0, NW - 1)] = 1.0
        c += NW
        out[:, c] = (w >= 0) & (self.weapon[:n] == w)
        c += 1
        # the firing solution on the point: rockets and plasma fly straight (the flight time alone); a grenade's low arc as _v15's
        # (the game lofts it by 0.2), within reach or none
        fly = np.zeros(n, np.float32)
        ay, ap = ey.copy(), ep.copy()
        sol = np.zeros(n, bool)
        for wp_ in (RL, PG):
            m = ook & (w == wp_)
            fly[m] = dist[m] / float(P_SPEED[wp_])
            sol |= m
        m = ook & (w == GL)
        if m.any():
            to = pt - eye
            D = np.hypot(to[:, 0], to[:, 1]) + 1e-6
            v_, g_ = float(P_SPEED[GL]), float(P_GRAV[GL])
            disc = v_ ** 4 - g_ * (g_ * D * D + 2.0 * to[:, 2] * v_ * v_)
            th = np.arctan2(v_ * v_ - np.sqrt(np.maximum(disc, 0.0)), g_ * D)
            reach = m & (disc >= 0.0)
            ap = np.where(reach, np.degrees(-(th - 0.2 * np.cos(th)) - pit), ap)
            fly = np.where(reach, D / np.maximum(v_ * np.cos(th), 1.0), fly).astype(np.float32)
            sol |= reach
        sf = sol.astype(np.float32)
        wk = (self.ins_when[:n] >= 0) & ook
        wn = np.maximum(self.ins_when[:n], 0.0)
        out[:, c] = sf
        out[:, c + 1] = np.minimum(fly / 2.0, 2.0) * sf
        out[:, c + 2] = np.clip(ay / 180.0, -1.0, 1.0) * sf
        out[:, c + 3] = np.clip(ap / 90.0, -1.0, 1.0) * sf
        out[:, c + 4] = wk
        out[:, c + 5] = np.minimum(wn / 4.0, 2.0) * wk
        out[:, c + 7] = self.ins_q[:n] > 0                   # (second pass) quiet asked
        out[:, c + 6] = np.clip((fly - wn) / 2.0, -1.0, 1.0) * sf * wk
        wa_ = np.clip(w, 0, NW - 1)                          # (third pass) the finish time of the weapon asked for
        aw_ = (w >= 0).astype(np.float32)
        out[:, c1], out[:, c1 + 1], out[:, c1 + 2] = fin_[ar, wa_] * aw_, fhi_[ar, wa_] * aw_, fire_[ar, wa_] * aw_
        out = out * f[:, None]
        out[:, c1 + 3:] = tail                               # (live under an instruction or not)
        return out

    def _ord(self, pos, eye, yaw, pit):
        """(1.7, COMBAT) the inputs of N_ORD (see there). Reads only; keeps nothing."""
        n = self.n
        out = np.zeros((n, N_ORD), np.float32)
        return out
        k = self.cmb_k[:n]
        fut, fok, bel, bok, pred, pok = self._cmb_ahead()
        pt = np.zeros((n, 3), np.float32)
        ok = np.zeros(n, bool)
        it = self.intent[:n]
        m = (k == 0) & (it == EN_INTENT)                     # the target as chosen: the enemy where he believes him
        pt[m], ok[m] = bel[m], bok[m]
        m = (k == 0) & (it >= 1) & (it < EN_INTENT)          # ... an item: the brain's place for him 1 s ahead
        pt[m], ok[m] = pred[m, 0], pok[m]
        hj = it - HOLD_INTENT
        m = np.nonzero((k == 0) & (hj >= 0) & (hj < self.hold_n) & pok)[0]
        if len(m) and len(self.hold_node):                   # ... a holding place: the first of the brain's places ahead its lane sees
            R = self.route
            pn = R.locate(pred[m].reshape(-1, 3)).reshape(len(m), 3)
            see = self.om["vis"][self.hold_node[hj[m]][:, None], pn]
            has = see.any(1)
            first = see.argmax(1)
            pt[m[has]] = pred[m[has], first[has]]
            ok[m[has]] = True
        m = k > 0                                            # an order: its look point
        pt[m], ok[m] = self.cmb_lk[:n][m], self.cmb_lok[:n][m]
        out[:, 0], out[:, 1], out[:, 2] = k == 1, k == 2, k == 3
        out[:, 3] = k == 2
        ey, ep = self._aim_at(eye, pt, yaw, pit)
        okf = ok.astype(np.float32)
        out[:, 4] = np.sin(np.radians(ey)) * okf
        out[:, 5] = np.cos(np.radians(ey)) * okf
        out[:, 6] = np.clip(ep / 90.0, -1.0, 1.0) * okf
        out[:, 7] = np.minimum(np.linalg.norm(pt - eye, axis=1) / 2000.0, 2.0) * okf
        out[:, 8] = np.clip((pt[:, 2] - pos[:, 2]) / 200.0, -3.0, 3.0) * okf
        out[:, 9] = okf
        return out

    def _b2(self, pos, c, si):
        """the inputs of N_B2 (see there): the map's holding places, slot by slot"""
        n = len(pos)
        H = len(self.hold_pos)
        blk = np.zeros((n, HOLD_SLOTS, B2_F), np.float32)
        if not H:
            return blk.reshape(n, -1)
        rel = self.hold_pos[None, :, :] - pos[:, None, :]
        blk[:, :H, 0] = (c[:, None] * rel[:, :, 0] + si[:, None] * rel[:, :, 1]) / 1500.0
        blk[:, :H, 1] = (-si[:, None] * rel[:, :, 0] + c[:, None] * rel[:, :, 1]) / 1500.0
        blk[:, :H, 2] = rel[:, :, 2] / 1500.0
        blk[:, :H, :3] = _clip(blk[:, :H, :3], -2.0, 2.0)
        blk[:, :H, 3] = 1.0
        R = self.route
        if R is not None and self.v02_ways is not None and len(self.hold_node) == H:
            na = R.locate(pos)
            v_ = self.v02_ways[self.hold_node[None, :], na[:, None]]     # (the way from his point to the place's, sixteenths of a second)
            t_ = v_ / 16.0 + (_norm(R.nodes[na] - pos, axis=1) / 320.0)[:, None]
            blk[:, :H, 3] = np.where(v_ < 255, np.minimum(t_, V02_WAY_MAX) / V02_WAY_MAX, 1.0)
        blk[:, :H, 4:6] = self.hold_feat[None, :, :]
        if self.hold_n:
            blk[:, :H, 6] = (self.intent[:n, None] - HOLD_INTENT) == np.arange(H)[None, :]
        blk[:, :H, 7] = 1.0
        return blk.reshape(n, -1)

    def _b3(self, pos):
        """the inputs of N_B3 (see WAYS): his way now; for his target, how much longer the second and the third way are
        than the shortest from where he stands, and whether each differs from it from here. After _intent() (it leaves
        the target's row, his point and the shortest's seconds)."""
        n = len(pos)
        out = np.zeros((n, N_B3), np.float32)
        return out
        out[np.arange(n), np.where(self.run_k[:n] >= 0, 0, self.way[:n])] = 1.0
        X, st = self.way_field, getattr(self, "_way_obs", None)
        if X is not None and st is not None:
            g, node, ok, t = st
            for k in range(N_WAYS - 1):
                out[:, N_WAYS + k] = _clip((X.wT[k, g, node] - t) / B3_LONGER, 0.0, 1.0) * ok
                out[:, 2 * N_WAYS - 1 + k] = X.wdiff[k, g, node] * ok
        return out

    def _extra(self, pos, vel, eye, fdir, up, rot, c, si, yaw, pit, visible):
        """the inputs added after duel_gru_v3 (see N_EXTRA)"""
        n = self.n
        ar = np.arange(n)
        opp = self.foe
        # clock (item timers are 25 s and 35 s) and score of the round (against the best of the others)
        t = np.repeat(self.round_t, self.G)
        best = self.frags_r[self.others].max(1)
        clock = _stack([np.minimum(t / 120.0, 2.0), np.sin(2 * np.pi * t / 25.0), np.cos(2 * np.pi * t / 25.0),
                          np.sin(2 * np.pi * t / 35.0), np.cos(2 * np.pi * t / 35.0), np.minimum(self.frags_r / 10.0, 2.0),
                          np.minimum(best / 10.0, 2.0),
                          _clip((self.frags_r - best) / 5.0, -2, 2)], 1)
        if GAME_ON and self.game.any():                      # a whole game or a late round: the clock is the share of the game played
            gm_ = self.game[ar // (self._others_arr().shape[1] + 1)] > 0     # (seconds / 120 held at 2 would stand still from 4:00 on)
            clock[:, 0] = np.where(gm_, t / GAME_LEN, clock[:, 0])
        cs_ = self._clock_seats()
        if cs_ is not None:                                  # a check: each seat on the clock and the score of its own training
            ct_, cg_ = cs_
            clock[:, 0] = np.where(cg_, ct_ / GAME_LEN, np.minimum(ct_ / 120.0, 2.0))
            clock[:, 1], clock[:, 2] = np.sin(2 * np.pi * ct_ / 25.0), np.cos(2 * np.pi * ct_ / 25.0)
            clock[:, 3], clock[:, 4] = np.sin(2 * np.pi * ct_ / 35.0), np.cos(2 * np.pi * ct_ / 35.0)
            if self.clock_score is not None:
                oth_ = self._others_arr()
                adj_ = np.asarray(self.clock_score, np.float32)
                assert adj_.shape == (n, oth_.shape[1] + 1), "clock_score: his own score and each other player's, a seat"
                own_ = self.frags_r + adj_[:, 0]
                best_ = (self.frags_r[oth_] + adj_[:, 1:]).max(1)
                clock[:, 5], clock[:, 6] = np.minimum(own_ / 10.0, 2.0), np.minimum(best_ / 10.0, 2.0)
                clock[:, 7] = _clip((own_ - best_) / 5.0, -2, 2)
        xitems = self._item_blocks(self.xslots, pos, eye, fdir, up, rot)
        # sounds: how long ago and roughly where, per category; which pickup it was
        fresh = self.snd_t < 5.0
        rel = _stack([rot(self.snd_pos[:, j] - pos) / 1000.0 for j in range(4)], 1) * fresh[:, :, None]
        snd = np.concatenate([np.exp(-self.snd_t), rel.reshape(n, 12),
                              _EYE4[self.snd_kind] * fresh[:, :1]], 1)
        sw_ = self._evd("snd", np.concatenate([np.exp(-self.snd_t), self.snd_pos.reshape(n, 12),     # seen from where he is now)
                                               _EYE4[self.snd_kind], fresh.astype(np.float32)], 1).astype(np.float32))
        fr_ = sw_[:, 20:24] > 0.5
        rel = _stack([rot(sw_[:, 4 + 3 * j:7 + 3 * j] - pos) / 1000.0 for j in range(4)], 1) * fr_[:, :, None]
        snd = np.concatenate([sw_[:, :4], rel.reshape(n, 12), sw_[:, 16:20] * fr_[:, :1]], 1)
        # where on the map, and which map
        where = (pos - self.lo) / np.maximum(self.hi - self.lo, 1.0) * 2.0 - 1.0
        # sight: a coarse picture along the view, what is above, and long horizontal distances
        zf = np.where(self.zoom, ZOOM, 1.0)[:, None]                 # zoomed: the picture covers a smaller angle
        gy, gp = yaw[:, None] + self.view_grid[None, :, 0] * zf, pit[:, None] + self.view_grid[None, :, 1] * zf
        vd = _stack([np.cos(gp) * np.cos(gy), np.cos(gp) * np.sin(gy), -np.sin(gp)], 2).astype(np.float32)
        view = self.w.rays_each(eye, vd, 2000.0, mask=self.sight)   # what he sees where he looks (a clip brush is not drawn)
        ud = self.up_dirs
        udw = _stack([c[:, None] * ud[None, :, 0] - si[:, None] * ud[None, :, 1],
                        si[:, None] * ud[None, :, 0] + c[:, None] * ud[None, :, 1],
                        np.repeat(ud[None, :, 2], n, 0)], 2).astype(np.float32)
        above = self.w.rays_each(eye, udw, 512.0)
        if self.fov_sight:
            ae_ = getattr(self, "_ud_ang", None)             # (the frame budget, 2026-10-29: the fixed rays' angles made once)
            if ae_ is None or ae_[0] is not ud:
                ae_ = self._ud_ang = (ud, np.where(np.hypot(ud[:, 0], ud[:, 1]) > 1e-3, np.arctan2(ud[:, 1], ud[:, 0]), 0.0),
                                      np.arcsin(_clip(ud[:, 2], -1, 1)))
            az, el = ae_[1], ae_[2]
            fh, fv, _ = self.fov()
            see = (np.abs(az)[None, :] <= fh[:, None]) & (np.abs(el[None, :] + pit[:, None]) <= fv[:, None])
            above = np.where(see, above, UNSEEN).astype(np.float32)
        ld = self.long_dirs
        ldw = _stack([c[:, None] * ld[None, :, 0] - si[:, None] * ld[None, :, 1],
                        si[:, None] * ld[None, :, 0] + c[:, None] * ld[None, :, 1],
                        np.zeros((n, N_LONG), np.float32)], 2).astype(np.float32)
        far = self.w.rays_each(pos, ldw, 2000.0)
        if self.fov_sight:
            lq_ = getattr(self, "_ld_ang", None)
            if lq_ is None or lq_[0] is not ld:
                lq_ = self._ld_ang = (ld, np.arctan2(ld[:, 1], ld[:, 0]))
            la_ = lq_[1]
            see = (np.abs(la_)[None, :] <= fh[:, None]) & (np.abs(pit)[:, None] <= fv[:, None])
            far = np.where(see, far, UNSEEN).astype(np.float32)
        # the enemy while in view: weapon in hand, whether he faces this player, damage dealt to him this life
        v_ = visible.astype(np.float32)[:, None]
        oy = np.radians(self._sm_e["yaw"])     # (SENSE_MINOR: as seen, a little off)
        back = np.arctan2(pos[:, 1] - self.state[opp, 1], pos[:, 0] - self.state[opp, 0]) - oy
        back = np.arctan2(pos[:, 1] - self._sm_e["pos"][:, 1], pos[:, 0] - self._sm_e["pos"][:, 0]) - oy
        enemy = np.concatenate([_EYE_NW[self._sm_e["weapon"]][:, OBS_W] * v_,
                                _stack([np.sin(back), np.cos(back)], 1) * v_,
                                np.minimum((self.dmg_life)
                                           / 200.0, 2.0)[:, None]], 1)
        # nearest teleporter (entrance and exit) and jump pad
        tp = np.zeros((n, 11), np.float32)
        if len(self.tele_in):
            k = _norm(self.tele_in[None] - pos[:, None], axis=2).argmin(1)
            tp[:, 0:3] = rot(self.tele_in[k] - pos) / 1000.0
            tp[:, 3:6] = rot(self.tele_out[k] - pos) / 1000.0
            tp[:, 6] = 1.0
        if len(self.pads):
            k = _norm(self.pads[None] - pos[:, None], axis=2).argmin(1)
            tp[:, 7:10] = rot(self.pads[k] - pos) / 1000.0
            tp[:, 10] = 1.0
        fb_ = self.fb
        enemy[:, -1:] = self._evd("dlife", enemy[:, -1:])
        fb_ = self._evd("fb", self.fb)
        return np.concatenate([clock, xitems, snd, where, view, above, far, enemy, fb_, tp,
                               self.duck[:, None].astype(np.float32)], 1).astype(np.float32)

