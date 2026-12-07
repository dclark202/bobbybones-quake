"""(carry stage 4) the inputs: observe() and the groups it is built from: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from inputs_declared import GROUPS  # noqa: E402  (the inputs, by group)

BELIEF_FIRST = "game left and his noise"                     # the first group that reads his belief of the enemy (_v02_update)


class Frame:
    """the frame's shared values, made once per observe() call and read by every block of inputs (a row per seat)"""
    __slots__ = ("n", "pos", "vel", "ground", "yaw", "pit", "c", "si", "rot", "eye", "fdir", "opp", "known", "known_a", "visible",
                 "seen_t", "opp_vel", "rf", "pick", "up", "floors", "rk", "v02")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
# n        seats
# pos      his place (feet), units                         vel      his velocity, units a second
# ground   on the ground (1) or not (0)                    yaw, pit his view's yaw and pitch, radians
# c, si    cosine and sine of his yaw                       rot      a function: a world vector into his view's frame (forward, left, up)
# eye      his eye's place, units                          fdir     his view's direction (unit vector)
# opp      each seat's enemy (the seat's number)
# known    the enemy's place in his picture of the world: as old as his reaction time, with his error of sight
# known_a  the enemy's place his aim reads (the aim's own error of sight)
# visible  he sees the enemy (as old as his reaction time)  seen_t  seconds since he last saw or heard him (as old)
# opp_vel  the enemy's velocity as he reads it (older still: the velocity delay, then the reading's error)
# rf       his reaction delay, frames (one number, or one a seat)
# pick     with focus on: each seat's delay into the sightings' history, frames ago; else None
# up       per seat, each item of his match is there (True) or taken
# floors   the eight floor rays' fractions (the same rays his legs' inputs read)
# rk       the nearest two enemy projectiles he sees: place, velocity, kind (9 each; _proj)
# v02      his belief of the enemy this frame, as _v02_update left it (before its clocks ran on): a dict


class GameInputsPart:
    """the inputs: observe() and the groups it is built from"""

    def _item_blocks(self, F, slots, exists):
        """(the frame budget, 2026-10-29) _item_block for many (ids, rank) at once, side by side: the same numbers, with one
        distance table, one sight cone and one call of traces (rays_md: the same trace as rays_each, ray by ray).
        exists: per slot, whether its "the map has it" column is made (5 or 6 columns a slot: where (3), [exists], up in view,
        taken in view)"""
        pos, eye, fdir, up, rot = F.pos, F.eye, F.fdir, F.up, F.rot
        n = self.n
        w_ = [6 if e_ else 5 for e_ in exists]
        o0_ = np.concatenate([[0], np.cumsum(w_)]).astype(np.int64)
        out = np.zeros((n, int(o0_[-1])), np.float32)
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
            o_ = out[:, o0_[b_]:o0_[b_ + 1]]
            o_[:, 0:3] = rot(p[k_] - pos) / 1000.0
            if exists[b_]:
                o_[:, 3] = 1.0
            o_[:, -2] = sees[k_] & isup[k_]
            o_[:, -1] = sees[k_] & ~isup[k_]
        return out

    # ---------------------------------------------------------------- observation
    def observe(self):
        """the inputs of every seat, by group: {group: [seats, its inputs]}, each group's columns in the order game/inputs_declared.py
        declares them"""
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
        self.it_t += DT                                      # the memory aids (the group "memory") keep their own time here, so the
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
        to = known_a + np.array([0, 0, 4.0], np.float32) - eye
        hd = np.hypot(to[:, 0], to[:, 1]) + 1e-6
        tw_ = known + np.array([0, 0, 4.0], np.float32) - eye
        hw_ = np.hypot(tw_[:, 0], tw_[:, 1]) + 1e-6
        self._a2_dang = _stack([np.degrees((np.arctan2(to[:, 1], to[:, 0]) - np.arctan2(tw_[:, 1], tw_[:, 0]) + np.pi)
                                             % (2 * np.pi) - np.pi),
                                  np.degrees(-np.arctan2(to[:, 2], hd) + np.arctan2(tw_[:, 2], hw_))], 1).astype(np.float32)
        F = Frame(n=n, pos=pos, vel=vel, ground=ground, yaw=yaw, pit=pit, c=c, si=si, rot=rot, eye=eye, fdir=fdir, opp=opp,
                  known=known, known_a=known_a, visible=visible, seen_t=seen_t, opp_vel=opp_vel, rf=rf_,
                  pick=pick if self.focus_on else None, up=np.repeat(self.item_up, self.G, axis=0), floors=floors)
        self._pm = None                                      # (the projectiles beyond the nearest two, for the projectiles' group)
        F.rk, self._pm = self._proj(F)
        out = {}
        for g in GROUPS:                                     # each group's function, in the declarations' order
            if g.name == BELIEF_FIRST:                       # his belief of the enemy brought up to this frame (_v02_update), before the
                self._v02_update(F)                          # first group that reads it (as the inputs' old order had it)
            out[g.name] = getattr(self, g.function)(F).astype(np.float32)
        return out


    def _in_keys_held_and_waits(self, F):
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





    def _in_where_the_brain_expects_the_enemy(self, F):
        """(2.2c, AHEAD_IN) the inputs of N_AH (see AHEAD_IN): for 1, 2 and 4 s the brain's place of the enemy from his eye (forward, left, up in
        his yaw; its distance; thousands of units), then that there is an answer. Reads only; keeps nothing."""
        eye, yaw = F.eye, F.yaw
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

    def _in_fight_options(self, F):
        """(2.2b, FIGHT) the inputs of N_FG (see there). Reads only; keeps nothing."""
        pos, eye, yaw, pit = F.pos, F.eye, F.yaw, F.pit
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



    def _in_yellow_armor_timers(self, F):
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







    def _in_ways(self, F):
        """the inputs of N_B3 (see WAYS): his way now; for his target, how much longer the second and the third way are
        than the shortest from where he stands, and whether each differs from it from here. After _intent() (it leaves
        the target's row, his point and the shortest's seconds)."""
        pos = F.pos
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

