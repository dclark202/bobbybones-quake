"""(carry stage 4) the inputs: observe() and the groups it is built from: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
import input_layout as _LAYOUT  # noqa: E402  (the inputs list 30c reads, in its order)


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
        # (carry, part B) the blocks list 30c reads, in their order (game/input_layout.py); the ones it reads nothing of (the
        # movement goal, more enemies, the dense view, pre-fire places, emergence, drift, the order, space and targets, the instruction,
        # the 2.5 movement groups) are not computed
        parts = [("motion", rot(vel) / 400.0), ("ground", ground[:, None]), ("own", own), ("mv", (self.mv) / 30.0), ("walls", walls),
                 ("floors", floors), ("opp_feat", opp_feat), ("rk", rk), ("weapon_in_hand", _EYE_NW[self.weapon][:, OBS_W]),
                 ("has", self.has[:, OBS_W].astype(np.float32)), ("ammo", (self.ammo / AMMO_MAX)[:, OBS_W]), ("items", items)]
        parts.append(("extra", self._extra(pos, vel, eye, fdir, up, rot, c, si, yaw, pit, visible)))
        parts.append(("fight", self._fight(pos, eye, rot, visible)))
        parts.append(("mem", self._mem(opp)))
        parts.append(("routes", self._routes(pos, rot)))
        parts.append(("pad_ear", self._pad_ear(yaw)))
        parts.append(("more", self._more(pos, rot, c, si, visible, opp_vel, seen_t)))
        parts.append(("v9", self._v9(pos, rot)))
        parts.append(("intent", self._intent(pos, rot, known, seen_t)))
        parts.append(("drops", self._drops(pos, eye, rot, fdir)))
        parts.append(("v14", self._v14(vel, yaw, pit, eye, known, opp_vel, visible, opp)))
        parts.append(("v15", self._v15(pos, yaw, pit, eye, known, seen_t, visible)))
        parts.append(("v02", self._v02(pos, eye, rot, c, si, known, opp)))
        parts.append(("b2", self._b2(pos, c, si)))
        parts.append(("b3", self._b3(pos)))
        parts.append(("es", self._es(opp)))
        parts.append(("raim", self._raim(eye, yaw, pit, fdir, known, opp_vel, visible, opp, known_a)))
        parts.append(("sm", self._sm(pos, rot)))
        parts.append(("yt", self._yt()))
        parts.append(("dodge", self._dodge(pos, vel, known, opp_vel, visible, seen_t, opp, rf_, pick if self.focus_on else None)))
        parts.append(("fgo", self._fgo(pos, eye, yaw, pit)))
        parts.append(("ahi", self._ahi(eye, yaw)))
        parts.append(("b24h", self._b24h(pos, eye, yaw, pit, c, si, known, visible)))
        parts.append(("b30c", self._b30c()))
        return _LAYOUT.assemble(parts).astype(np.float32)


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




    def _obs_dead(self, from_end, width):
        """(FAST_OBS) True if all `width` columns ending `from_end - width` from OBS_DIM are absent from _obs_keep_mask."""
        return False
        km = getattr(self, "_obs_keep_mask", None)
        if km is None or len(km) < from_end:
            return False
        i0 = len(km) - from_end
        return not bool(km[i0:i0 + width].any())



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

