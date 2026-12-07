"""(carry stage 4) the inputs made from his belief of the enemy: places, rocket aim, pre-fire, emergence, the rule-made groups: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameInputsBeliefPart:
    """the inputs made from his belief of the enemy: places, rocket aim, pre-fire, emergence, the rule-made groups"""

    def _in_rocket_aim(self, F):
        """the inputs of N_RAIM (see RL_AIM): with the rocket launcher in his hand, the backstop; with the enemy in view
        too, the floor aim point and the nearest wall by it. Reads only; keeps nothing."""
        eye, yaw, pit, fdir, known, opp_vel, visible, known_a = F.eye, F.yaw, F.pit, F.fdir, F.known, F.opp_vel, F.visible, F.known_a
        n = self.n
        out = np.zeros((n, N_RAIM), np.float32)
        self._raim_lip = np.zeros((n, 4), np.float32)
        ii = np.nonzero((self.weapon[:n] == RL) & (self.hp[:n] > 0))[0]
        if not len(ii):
            return out
        e_ = eye[ii].astype(np.float32)
        f_ = fdir[ii].astype(np.float32)
        kn = known[ii].astype(np.float32)
        vis = np.asarray(visible, bool)[ii]
        # ---- the backstop: where a rocket fired now along his view would burst
        fr = self.w.rays_each(e_, f_[:, None, :], RAIM_FAR, mask=self.sight)[:, 0]
        bd = fr * RAIM_FAR
        bp = e_ + f_ * bd[:, None]
        out[ii, 0] = 1.0
        out[ii, 1] = np.minimum(bd / 2000.0, 2.0)
        out[ii, 2] = _clip((bp[:, 2] - e_[:, 2]) / 300.0, -1.0, 1.0)
        out[ii, 3] = _clip((bd - _norm(kn - e_, axis=1)) / 500.0, -1.0, 1.0) * vis
        kn_a = kn if (known_a is None or not True) else known_a[ii].astype(np.float32)   # (AIM2_SPLIT) the aim's place
        out[ii, 4] = _clip(1.0 - _norm(bp - kn_a, axis=1) / P_RADIUS[RL], 0.0, 1.0) * vis * (fr < 1.0)
        bsrc_, bok_ = self._bel_src("splash24", ii[~vis])
        bel_ok = np.asarray(bok_ if bok_ is not None else np.zeros(n, bool), bool)
        bt_now = np.asarray(getattr(self, "v02_bt_now", np.full(n, 99.0, np.float32)), np.float32)
        uu = np.nonzero(~vis)[0]
        uu = uu[bel_ok[ii[uu]] & (bt_now[ii[uu]] < 2.5)]
        if len(uu):
            k_u = ii[uu]
            e_u, bp_u, fr_u = e_[uu], bp[uu], fr[uu]
            bel_u = np.asarray(self.v02_bel if bsrc_ is None else bsrc_, np.float32)[k_u]
            bt_u = bt_now[k_u]
            s_rb = float(RAIM_BELIEF)
            rb_w = (s_rb * 0.65 * np.exp(-bt_u / 1.5)).astype(np.float32)
            out[k_u, 4] = _clip(1.0 - _norm(bp_u - bel_u, axis=1) / P_RADIUS[RL], 0.0, 1.0) * (fr_u < 1.0) * rb_w
            st_u = (bel_u + np.array([0.0, 0.0, 16.0], np.float32)).astype(np.float32)
            frd_u = self.w.rays(st_u, np.array([[0.0, 0.0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
            found_u = frd_u < 1.0
            fz_u = np.where(found_u, st_u[:, 2] - frd_u * 1024.0, bel_u[:, 2] - 24.0)
            fp_u = _stack([bel_u[:, 0], bel_u[:, 1], fz_u + PF_LIFT], 1).astype(np.float32)
            clr_fp = self._v02_clear(e_u, fp_u)
            cf_ = np.nonzero(clr_fp > 0.5)[0]
            if len(cf_):
                kc_ = k_u[cf_]
                ey_u, ep_u = self._aim_at(e_u[cf_], fp_u[cf_], yaw[kc_], pit[kc_])
                t_u = _norm(fp_u[cf_] - e_u[cf_], axis=1) / float(P_SPEED[RL])
                out[kc_, 5] = rb_w[cf_]
                out[kc_, 6] = _clip(ey_u / 30.0, -1.0, 1.0) * s_rb
                out[kc_, 7] = _clip(ey_u / 2.0, -1.0, 1.0) * s_rb
                out[kc_, 8] = _clip(ep_u / 15.0, -1.0, 1.0) * s_rb
                out[kc_, 9] = _clip(ep_u / 2.0, -1.0, 1.0) * s_rb
                out[kc_, 10] = found_u[cf_].astype(np.float32) * s_rb
                out[kc_, 11] = _clip((bel_u[cf_, 2] - 24.0 - fz_u[cf_]) / 200.0, 0.0, 2.0) * found_u[cf_] * s_rb
                out[kc_, 12] = _clip(t_u / 1.5, 0.0, 2.0) * s_rb
                out[kc_, 13] = s_rb
            mid_u = (fp_u + np.array([0.0, 0.0, 24.0 - PF_LIFT], np.float32)).astype(np.float32)
            an8 = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
            dw8 = _stack([np.cos(an8), np.sin(an8), np.zeros(8)], 1).astype(np.float32)
            fw8 = self.w.rays_each(mid_u, np.repeat(dw8[None], len(k_u), 0), 110.0, mask=self.sight)
            cand = mid_u[:, None, :] + dw8[None, :, :] * (np.minimum(fw8, 0.65) * 110.0)[:, :, None]
            cand[:, :, 2] = np.where(fw8 < 0.99, mid_u[:, 2:3], fp_u[:, 2:3])
            e_rep = np.repeat(e_u[:, None, :], 8, 1).reshape(-1, 3).astype(np.float32)
            clr8 = self._v02_clear(e_rep, cand.reshape(-1, 3).astype(np.float32)).reshape(len(k_u), 8)
            dist8 = _norm(cand - bel_u[:, None, :], axis=2)
            ovl8 = _clip(1.0 - dist8 / float(P_RADIUS[RL]), 0.0, 1.0)
            val8 = clr8 & (dist8 <= float(P_RADIUS[RL]))
            bj = np.where(val8, ovl8, -1.0).argmax(1)
            ar_u = np.arange(len(k_u))
            has_c = val8[ar_u, bj]
            ey_c, ep_c = self._aim_at(e_u, cand[ar_u, bj], yaw[k_u], pit[k_u])
            hc_f = has_c.astype(np.float32)
            self._raim_lip[k_u, 0] = hc_f * rb_w
            self._raim_lip[k_u, 1] = _clip(ey_c / 30.0, -1.0, 1.0) * hc_f * s_rb
            self._raim_lip[k_u, 2] = _clip(ep_c / 15.0, -1.0, 1.0) * hc_f * s_rb
            self._raim_lip[k_u, 3] = ovl8[ar_u, bj].astype(np.float32) * hc_f * s_rb
        jj = np.nonzero(vis)[0]
        if not len(jj):
            return out
        # ---- the floor aim point: the floor under where he will be when the rocket gets there
        k = ii[jj]
        e2, kn2, ov = e_[jj], kn[jj], opp_vel[k].astype(np.float32)
        air = self._sm_e["air"][k]
        feet = kn2 - np.array([0, 0, 24.0], np.float32)
        ld5_ = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(ld5_ > 0):
            rf_k = self.react_frames if self.react_seat is None else np.asarray(self.react_seat)[k]
            ld_k = ld5_[k] if np.ndim(ld5_) else ld5_
            d5_ = (np.asarray(ld_k, np.float64) * np.asarray(rf_k, np.float64) * DT).astype(np.float32) * np.ones(len(k), np.float32)
            feet = (feet + _stack([ov[:, 0] * d5_, ov[:, 1] * d5_, np.where(air, ov[:, 2] * d5_ - 400.0 * d5_ * d5_, 0.0)], 1)).astype(np.float32)
            ov = _stack([ov[:, 0], ov[:, 1], np.where(air, ov[:, 2] - 800.0 * d5_, ov[:, 2])], 1).astype(np.float32)
        c_ = float(P_SPEED[RL])
        t = _norm(feet - e2, axis=1) / c_
        for _ in range(3):                                   # the flight time and his place by then, each from the other
            t = np.minimum(t, 3.0)
            dz = np.where(air, ov[:, 2] * t - 400.0 * t * t, 0.0)
            m = feet + _stack([ov[:, 0] * t, ov[:, 1] * t, dz], 1)
            aimz = np.minimum(m[:, 2], feet[:, 2])           # (aimed at the floor: no higher than his feet now)
            t = _norm(_stack([m[:, 0], m[:, 1], aimz], 1) - e2, axis=1) / c_
        t = np.minimum(t, 3.0)
        dz = np.where(air, ov[:, 2] * t - 400.0 * t * t, 0.0)
        m = (feet + _stack([ov[:, 0] * t, ov[:, 1] * t, dz], 1)).astype(np.float32)
        top = np.maximum(m[:, 2], feet[:, 2]) + 40.0
        st = _stack([m[:, 0], m[:, 1], top], 1).astype(np.float32)
        frd = self.w.rays(st, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        found = frd < 1.0
        fz = np.where(found, top - frd * 1024.0, m[:, 2])
        fp = _stack([m[:, 0], m[:, 1], fz + PF_LIFT], 1).astype(np.float32)
        ey, ep = self._aim_at(e2, fp, yaw[k], pit[k])
        ey, ep = ey + self._a2_dang[k, 0], ep + self._a2_dang[k, 1]
        o = 5
        out[k, o] = 1.0
        out[k, o + 1], out[k, o + 2] = _clip(ey / 30.0, -1, 1), _clip(ey / 2.0, -1, 1)
        out[k, o + 3], out[k, o + 4] = _clip(ep / 15.0, -1, 1), _clip(ep / 2.0, -1, 1)
        out[k, o + 5] = found
        out[k, o + 6] = _clip((m[:, 2] - fz) / 200.0, 0.0, 2.0) * found
        out[k, o + 7] = _clip(t / 1.5, 0.0, 2.0)
        out[k, o + 8] = self._v02_clear(e2, fp)
        # ---- the nearest wall by that place, at the height of his middle
        o = 14
        mid = (fp + np.array([0, 0, 24.0 - PF_LIFT], np.float32)).astype(np.float32)
        an = np.linspace(0.0, 2 * np.pi, RAIM_WALL_N, endpoint=False)
        dw = _stack([np.cos(an), np.sin(an), np.zeros(RAIM_WALL_N)], 1).astype(np.float32)
        fw = self.w.rays_each(mid, np.repeat(dw[None], len(k), 0), RAIM_WALL, mask=self.sight)
        j_ = fw.argmin(1)
        fmin = fw[np.arange(len(k)), j_]
        hit = fmin < 1.0
        dist = fmin * RAIM_WALL
        wp = mid + dw[j_] * dist[:, None]
        rel = an[j_] - yaw[k]
        wy, wpi = self._aim_at(e2, wp, yaw[k], pit[k])
        out[k, o] = hit
        out[k, o + 1], out[k, o + 2] = np.sin(rel) * hit, np.cos(rel) * hit
        out[k, o + 3] = np.where(hit, dist / RAIM_WALL, 1.0)
        out[k, o + 4], out[k, o + 5] = _clip(wy / 30.0, -1, 1) * hit, _clip(wpi / 15.0, -1, 1) * hit
        return out






