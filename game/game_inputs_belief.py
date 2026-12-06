"""(carry stage 4) the inputs made from his belief of the enemy: places, rocket aim, pre-fire, emergence, the rule-made groups: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameInputsBeliefPart:
    """the inputs made from his belief of the enemy: places, rocket aim, pre-fire, emergence, the rule-made groups"""

    def _v15(self, pos, yaw, pit, eye, known, seen_t, visible):
        """the inputs of N_V15: the jump ahead on his way in a jump run (see JUMPS), and with the grenade launcher in his
        hand how far his view is from the one that lands a grenade where he believes the enemy is"""
        out = np.zeros((len(pos), N_V15), np.float32)
        for m_, J in self._alt():
            ii = np.nonzero(m_)[0]
            node = J.locate(pos[ii])
            gi = self._trip_goal(self.intent[ii], node, J, who=ii)
            g = np.maximum(gi, 0)
            jd_, ji_ = J.jd[g, node], J.ji[g, node]
            out[ii, :JL.N_JUMP] = JL.inputs(J.jumps if getattr(J, "rj", False) else self.jumps, jd_, np.where(gi >= 0, ji_, -1),   # (RJ_RUN_P, RJ_OPEN: its own list)
                                           _norm(J.nodes[node] - pos[ii], axis=1))
        on = (self.weapon == GL) & (self.hp > 0) & (visible | (seen_t < GL_KNOWN))
        if on.any():
            to = known - np.array([0, 0, 20.0], np.float32) - eye       # (the floor at his feet, about)
            D = np.hypot(to[:, 0], to[:, 1]) + 1e-6
            v_, g_ = float(P_SPEED[GL]), 800.0
            disc = v_ ** 4 - g_ * (g_ * D * D + 2.0 * to[:, 2] * v_ * v_)
            reach = on & (disc >= 0.0)
            th = np.arctan2(v_ * v_ - np.sqrt(np.maximum(disc, 0.0)), g_ * D)   # the low arc; the game lofts a grenade by 0.2
            ey = np.degrees((np.arctan2(to[:, 1], to[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
            ep = np.degrees(-(th - 0.2 * np.cos(th)) - pit)
            tf = D / np.maximum(v_ * np.cos(th), 1.0)
            out[:, JL.N_JUMP:JL.N_JUMP + 6] = _stack([_clip(ey / 30.0, -1, 1), _clip(ey / 2.0, -1, 1), _clip(ep / 15.0, -1, 1),
                                           _clip(ep / 2.0, -1, 1), _clip(tf / 1.5, 0, 2), np.ones(len(pos))], 1) * reach[:, None]
        if getattr(self, "_pm", None) is not None:           # the projectiles he sees beyond the nearest two, and what each is about to do
            out[:, JL.N_JUMP + 6:N_V15 - N_LEGS - N_EN] = self._pm
        out[:, N_V15 - N_EN - 2], out[:, N_V15 - N_EN - 1] = (self.legs & ~self.solo_now) if SOLO_SELF else self.legs, self.legs_on
        out[:, N_V15 - 1] = self.intent == EN_INTENT
        return out

    def _raim(self, eye, yaw, pit, fdir, known, opp_vel, visible, opp, known_a=None):
        """the inputs of N_RAIM (see RL_AIM): with the rocket launcher in his hand, the backstop; with the enemy in view
        too, the floor aim point and the nearest wall by it. Reads only; keeps nothing."""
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

    def _pf_load(self):
        """(PREFIRE) the map's lists of places a weapon: {weapon: (places [P, 3], their share / 15 [P], walking-map points [P])}"""
        out = {}
        R = self.route
        here_ = os.path.join(_paths.SIM, "pro_places")
        for w_, k_ in zip((RL, GL, PG), PF_KINDS):
            f_ = os.path.join(here_, "{}_{}.json".format(self.pf_map, k_))
            pl_ = []
            if os.path.exists(f_):
                with open(f_, encoding="utf-8") as fh_:
                    pl_ = json.load(fh_).get("places") or []
            if pl_ and R is not None:
                pp_ = np.array([p_["pos"] for p_ in pl_], np.float32).reshape(-1, 3)
                sh_ = np.array([min(1.0, float(p_.get("share", 0.0) or 0.0) / 15.0) for p_ in pl_], np.float32)
                out[w_] = (pp_, sh_, R.locate(pp_))
        return out

    def _pref(self, pos, eye, yaw, pit, visible):
        """the inputs of N_PREF (see PREFIRE): the pros' blind-shot places of one weapon on the enemy's believed way to him.
        Reads the belief _v02 made this frame (v02_bel, v02_bel_ok, v02_bt_now); keeps only the map's lists (pf_lists)."""
        n = self.n
        out = np.zeros((n, N_PREF), np.float32)
        if not True or self._obs_dead(N_PREF + N_EMG + N_DRIFT + N_ITEMS + N_ORD + N_YT + N_SP + N_SPT + N_INS + N_DG + N_FG + N_AH + N_24H + N_25M + N_25B + N_30C, N_PREF):
            return out
        R, W = self.route, self.v02_ways
        if R is None or W is None:
            return out
        if getattr(self, "pf_lists", None) is None:
            self.pf_lists = self._pf_load()
        L = self.pf_lists
        if not L:
            return out
        on = np.asarray(self.v02_bel_ok, bool)[:n] & ~np.asarray(visible, bool)[:n] & (self.hp[:n] > 0)
        okw = {w_: self.has[:n, w_].astype(bool) & (self.ammo[:n, w_] >= 1) & (w_ in L) for w_ in (RL, GL, PG)}
        pick = np.full(n, -1, np.int64)
        for w_ in (PG, GL, RL):                              # the fallback: the first of PF_KINDS he has (rockets written last: first)
            pick = np.where(okw[w_], w_, pick)
        hand = self.weapon[:n]
        for w_ in (RL, GL, PG):                              # the weapon in his hand, when it has a list
            pick = np.where((hand == w_) & okw[w_], w_, pick)
        pick = np.where(on, pick, -1)
        S_ = PF_SLOTS
        for w_, kc_ in zip((RL, GL, PG), range(3)):
            ii = np.nonzero(pick == w_)[0]
            if not len(ii):
                continue
            pps, shs, pn = L[w_]
            S = min(S_, len(pps))
            p_, e_ = pos[ii], eye[ii].astype(np.float32)
            na, nb = R.locate(p_), R.locate(np.asarray(self.v02_bel, np.float32)[ii])
            wb = W[pn[None, :], nb[:, None]].astype(np.float32)      # the way from the believed place to each place (16ths of a second)
            wm = W[na[:, None], pn[None, :]].astype(np.float32)      # ... from each place to him
            wbm = W[na, nb].astype(np.float32)[:, None]              # ... from the believed place to him
            ok = (wb < 255) & (wm < 255) & (_norm(pps[None, :, :] - p_[:, None, :], axis=2) >= PF_SELF)
            det = np.maximum(np.where(wbm < 255, wb + wm - wbm, wb + wm), 0.0) / 16.0
            score = np.where(ok, det + 0.01 * wb / 16.0, np.inf)
            order = np.argsort(score, axis=1, kind="stable")[:, :S]
            ar = np.arange(len(ii))[:, None]
            valid = np.isfinite(score[ar, order])
            pp = (pps[order] + np.array([0, 0, PF_LIFT], np.float32)).astype(np.float32)        # (k, S, 3)
            ey, ep = self._aim_at(e_[:, None, :], pp, yaw[ii][:, None], pit[ii][:, None])
            to = pp - e_[:, None, :]
            d = _norm(to, axis=2)
            bt = np.asarray(self.v02_bt_now, np.float32)[ii]
            since = bt - np.minimum(bt, 1.0)                 # (the believed place is where he was a second after the last news)
            blk = np.zeros((len(ii), PF_SLOTS, PF_F), np.float32)
            blk[:, :S, 0] = _clip(ey / 30.0, -1, 1)
            blk[:, :S, 1] = _clip(ep / 15.0, -1, 1)
            blk[:, :S, 2] = np.minimum(d / 2000.0, 1.5)
            blk[:, :S, 3] = _clip((wb[ar, order] / 16.0 - since[:, None]) / 5.0, -1, 1)
            blk[:, :S, 5] = self._v02_clear(np.repeat(e_, S, axis=0), pp.reshape(-1, 3)).reshape(len(ii), S)
            blk[:, :S, 6] = np.minimum(det[ar, order] / 5.0, 1.0)
            blk[:, :S, 7] = shs[order]
            if w_ == GL:                                     # (the grenade's low arc, as the grenade arc inputs)
                D = np.hypot(to[..., 0], to[..., 1]) + 1e-6
                v_, g_ = float(P_SPEED[GL]), 800.0
                disc = v_ ** 4 - g_ * (g_ * D * D + 2.0 * to[..., 2] * v_ * v_)
                reach = disc >= 0.0
                th = np.arctan2(v_ * v_ - np.sqrt(np.maximum(disc, 0.0)), g_ * D)
                epg = np.degrees(-(th - 0.2 * np.cos(th)) - pit[ii][:, None])
                blk[:, :S, 8] = _clip(epg / 15.0, -1, 1) * reach
                blk[:, :S, 4] = _clip(D / np.maximum(v_ * np.cos(th), 1.0) / 1.5, 0.0, 2.0) * reach
            else:
                blk[:, :S, 4] = _clip(d / float(P_SPEED[w_]) / 1.5, 0.0, 2.0)
            blk[:, :S, 9] = 1.0
            blk[:, :S, 10 + kc_] = 1.0
            blk[:, :S] *= valid[:, :, None]
            out[ii] = blk.reshape(len(ii), -1)
        return out

    def _emg_fwd(self):
        """(EMERGE_IN) the walking map's links forward, padded: [points, K] targets (-1: none) and their seconds"""
        R = self.route
        fwd = [[] for _ in range(len(R.nodes))]
        for b_, lst in enumerate(R.radj):
            for a_, c_ in lst:
                fwd[a_].append((b_, c_))
        K = max(1, max(len(f_) for f_ in fwd))
        to = np.full((len(fwd), K), -1, np.int64)
        co = np.full((len(fwd), K), 1e18, np.float64)
        for a_, f_ in enumerate(fwd):
            for j_, (b_, c_) in enumerate(f_):
                to[a_, j_], co[a_, j_] = b_, c_
        return to, co

    def _emerge_path(self, due, bel_due, eye_due):
        """(EMERGE_IN / W24_FEAT) greedy shortest-path doorway emergence point for seats `due` given believed positions `bel_due`."""
        R, W = self.route, self.v02_ways
        to_, co_ = self.emg_links
        u = R.locate(bel_due).astype(np.int64)
        me = R.locate(self.state[due, :3]).astype(np.int64)
        way = W[me, u] < 255
        path = np.full((len(due), EMG_STEPS + 1), -1, np.int64)
        path[:, 0] = u
        cur, act = u.copy(), way & (u != me)
        L = np.ones(len(due), np.int64)
        for k_ in range(1, EMG_STEPS + 1):              # the greedy way: the link that leaves the least way to him
            a_ = np.nonzero(act)[0]
            if not len(a_):
                break
            cand = to_[cur[a_]]
            wv = np.where(cand == me[a_, None], 0.0, np.where(cand >= 0, W[me[a_, None], np.maximum(cand, 0)], 255).astype(np.float64))
            wv = np.where(wv >= 255, 1e9, wv / 16.0)
            c_ = np.where(cand >= 0, co_[cur[a_]] + wv, 1e18)
            nx = cand[np.arange(len(a_)), c_.argmin(1)]
            bad = (nx < 0) | (path[a_, :k_] == nx[:, None]).any(1)
            ok_ = ~bad
            path[a_[ok_], k_] = nx[ok_]
            cur[a_[ok_]] = nx[ok_]
            L[a_[ok_]] += 1
            act[a_[bad]] = False
            act[a_[ok_]] = nx[ok_] != me[a_[ok_]]
        ii, kk = np.nonzero(path >= 0)
        pts = (R.nodes[path[ii, kk]] + np.array([0, 0, VIEW_H], np.float32)).astype(np.float32)
        fr = self.w.lines(eye_due[ii], pts) if self.sight is None else self.w.lines(eye_due[ii], pts, mask=self.sight)
        vis = np.zeros(path.shape, bool)
        vis[ii, kk] = fr >= 0.999
        kk = np.arange(path.shape[1])[None, :]           # walked back from his own point while the eyes see it: the point is
        brk = np.ones(path.shape, bool)                  # after the last break (a hidden point) on the way, or his own point
        brk[:, 1:] = ~(vis[:, :-1] & vis[:, 1:])         # when he does not see even that
        j_ = np.where(brk & (kk >= 1) & (kk <= (L - 1)[:, None]), kk, 0).max(1)
        pt = (R.nodes[path[np.arange(len(due)), j_]] + np.array([0, 0, VIEW_H], np.float32)).astype(np.float32)
        return np.where(way[:, None], pt, 0.0), (way & (j_ == 0) & vis[np.arange(len(due)), 0]), way

    def _emerge(self, eye, yaw, pit, visible):
        """the inputs of N_EMG (see EMERGE_IN): the emergence point of the enemy he believes in. Keeps the point (emg_pt,
        emg_ok: worked out, at the belief, a way) between its readings."""
        n = self.n
        out = np.zeros((n, N_EMG), np.float32)
        R, W = self.route, self.v02_ways
        if R is None or W is None:
            return out
        if getattr(self, "emg_pt", None) is None or len(self.emg_pt) != n:
            self.emg_pt, self.emg_ok = np.zeros((n, 3), np.float32), np.zeros((n, 3), bool)
            self.emg_tick = 0
        if getattr(self, "emg_links", None) is None:
            self.emg_links = self._emg_fwd()
        self.emg_tick += 1
        bt = np.asarray(self.v02_bt_now, np.float32)[:n]
        live = np.asarray(self.v02_bel_ok, bool)[:n] & (bt <= EMG_FRESH) & ~np.asarray(visible, bool)[:n] & (self.hp[:n] > 0)
        self.emg_ok[~live] = False
        due = np.nonzero(live & ((self.emg_tick + np.arange(n)) % EMG_EVERY == 0))[0]
        if len(due):
            pt_, j0_, way = self._emerge_path(due, np.asarray(self.v02_bel, np.float32)[due], eye[due].astype(np.float32))
            self.emg_pt[due] = pt_
            self.emg_ok[due, 0] = True
            self.emg_ok[due, 1] = j0_
            self.emg_ok[due, 2] = way
        on = live & self.emg_ok[:, 0]
        pw = on & self.emg_ok[:, 2]
        ey, ep = self._aim_at(eye, self.emg_pt, yaw, pit)
        d = _norm(self.emg_pt - eye, axis=1)
        out[:, 0] = on
        out[:, 1] = np.sin(np.radians(ey)) * pw
        out[:, 2] = np.cos(np.radians(ey)) * pw
        out[:, 3] = _clip(ey / 30.0, -1, 1) * pw
        out[:, 4] = _clip(ep / 15.0, -1, 1) * pw
        out[:, 5] = np.minimum(d / 1500.0, 2.0) * pw
        out[:, 6] = on & self.emg_ok[:, 1]
        out[:, 7] = pw
        return out

    def _v02(self, pos, eye, rot, c, si, known, opp):
        """the inputs of N_V02 (see there). known: the enemy's last known place as the other inputs have it (as old as his
        reaction time, with his error of sight). Their clocks are kept here, so a game server's plugin, which does not
        call step(), has them too."""
        n = self.n
        ar = np.arange(n)
        ar2 = ar[:, None]
        out = np.zeros((n, N_V02), np.float32)
        oth = self._others_arr()
        sl = self._slot(oth)
        grp = ar // (oth.shape[1] + 1)
        seen2, acq2, kn2 = self._v02_others()
        # seen or heard (running within HEAR) on this frame: it reaches these inputs as late as it can reach the older ones
        # (his reaction time, and a frame more when his focus is used up), so that nothing here tells of an enemy sooner
        # (in a group: and they turn to another enemy as late after his attention has)
        self.v02_q.append((seen2 <= 0.0, np.array(acq2, bool), np.array(kn2, np.float32), np.array(self._slot(opp), np.int64)))
        while len(self.v02_q) > self.react_frames + FOCUS_LOSS + 1:
            self.v02_q.pop(0)
        fresh, acq2, kn2, so = self.v02_q[0]
        if self.react_seat is not None:                      # (SEAT_DELAYS) each seat as late as its own delay
            pk_ = np.maximum(0, len(self.v02_q) - 1 - (self.react_seat + FOCUS_LOSS))
            fresh, acq2, kn2, so = (_hist_pick(self.v02_q, j_, pk_) for j_ in range(4))
        if fresh.any():
            self.v02_bt[ar2, sl] = np.where(fresh, 0.0, self.v02_bt[ar2, sl])
            hi_, hk_ = np.nonzero(fresh & ~acq2)             # ... heard only (running within HEAR): the rough place
            if len(hi_):
                self.v02_ht[hi_, sl[hi_, hk_]] = 0.0
                self.v02_hp[hi_, sl[hi_, hk_]] = kn2[hi_, hk_]
        bt = self.v02_bt[ar, so]
        bel_ok = bt < V02_KNOWN
        bel = (known + self.last_vel * np.minimum(bt, 1.0)[:, None]).astype(np.float32)     # (the extrapolation of the pre-fire rule)
        self.v02_bel, self.v02_bel_ok = bel, bel_ok          # (LEGS_LOOK: where his legs look; kept, changes nothing)
        self.v02_bt_now = bt                                 # (RULE_BLIND: how old his belief is, seconds)
        # ---- the game
        if self.v02_left is not None:
            left = np.broadcast_to(np.asarray(self.v02_left, np.float32), (n,))
        else:
            len_ = np.where(self.kind == NORMAL, self.round_len, np.where(self.kind == MOVE, self.move_len, 15.0))
            if self.fixed_kind is not None:
                len_ = np.full(len(self.kind), self.round_len)
            len_ = len_ * self.round_fac
            if GAME_ON:                                  # (a whole game or a late round: the share of the game left)
                len_ = np.where(self.game > 0, GAME_LEN, len_)
            left = _clip(1.0 - self.round_t / np.maximum(len_, 1e-3), 0.0, 1.0)[grp]
            cs_ = self._clock_seats()
            if cs_ is not None:                              # (a check: his own clock; a whole-games network: the share of the game left)
                lg_ = len_[grp] if isinstance(len_, np.ndarray) else len_
                lg_ = np.where(cs_[1], GAME_LEN, lg_)
                if self.clock_len is not None:
                    cl_ = np.asarray(self.clock_len, np.float64)
                    lg_ = np.where(cl_ > 0, cl_, lg_)
                left = _clip(1.0 - cs_[0] / np.maximum(lg_, 1e-3), 0.0, 1.0)
        out[:, 0] = left
        out[:, 1] = self.v02_loud
        out[:, 2] = self.v02_by < 1.0
        # ---- his position
        o = V02_GAME
        out[:, o] = _clip((pos[:, 2] - bel[:, 2]) / 300.0, -1.0, 1.0) * bel_ok
        if len(self.v02_zs):
            out[:, o + 1] = np.searchsorted(self.v02_zs, pos[:, 2] + 1.0) / float(len(self.v02_zs))
        else:
            out[:, o + 1] = _clip((pos[:, 2] - self.lo[2]) / max(1.0, float(self.hi[2] - self.lo[2])), 0.0, 1.0)
        if self.v02_cell is not None:
            size_, lo_, dims_, idx_, rows_ = self.v02_cell
            ci = np.floor(pos / size_).astype(np.int64) - lo_
            ok = ((ci >= 0) & (ci < dims_)).all(1)
            ci = _clip(ci, 0, dims_ - 1)
            out[:, o + 2:o + 9] = rows_[np.where(ok, idx_[ci[:, 0], ci[:, 1], ci[:, 2]], 0)]
        # ---- the enemy as he believes him
        o = V02_GAME + V02_POS
        ht = self.v02_ht[ar, so]
        out[:, o] = bel_ok
        out[:, o + 1:o + 4] = _clip(rot(bel - pos) / 1500.0, -2.0, 2.0) * bel_ok[:, None]
        out[:, o + 4] = np.minimum(ht, 20.0) / 20.0
        out[:, o + 5:o + 8] = _clip(rot(self.v02_hp[ar, so] - pos) / 1500.0, -2.0, 2.0) * (ht < 90.0)[:, None]
        out[:, o + 8] = np.where(bel_ok, np.minimum(bt * 400.0, 3000.0) / 3000.0, 1.0)
        way = np.ones((n, 3), np.float32)
        R = self.route
        if R is not None:
            nb = R.locate(bel)
            if self.v02_ways is not None:
                na = R.locate(pos)
                v_ = self.v02_ways[nb, na]
                t_ = v_ / 16.0 + _norm(R.nodes[na] - pos, axis=1) / 320.0
                way[:, 0] = np.where(bel_ok & (v_ < 255), np.minimum(t_, V02_WAY_MAX) / V02_WAY_MAX, 1.0)
            for j_, g_ in enumerate(self.v02_big):
                if g_ >= 0:
                    t_ = R.T[g_, nb]
                    way[:, 1 + j_] = np.where(bel_ok & (t_ < 1e8), np.minimum(t_, V02_WAY_MAX) / V02_WAY_MAX, 1.0)
        out[:, o + 9:o + 12] = way
        dm_ = getattr(self, "dmg_on", None)                  # (a group of more than two: the damage dealt to that player)
        out[:, o + 12] = np.minimum((self.dmg_life if dm_ is None or dm_.shape[1] == 2 else dm_[ar, so]) / 200.0, 2.0)
        el = self.e_life[ar, so]
        cs_ = self._clock_seats()                            # (a check: his own clock)
        out[:, o + 13] = np.minimum(np.minimum(el, self.round_t[grp] if cs_ is None else cs_[0]), 60.0) / 60.0
        out[:, o + 14] = el < 90.0
        out[:, o + 15:o + 18] = np.minimum(self.v02_pk[ar, so], 2.0) / 2.0
        out[:, o + 18:o + 21] = self.e_got[ar, so][:, [2 + RL, 2 + RG, 2 + LG]]
        hw_ = self._evd("v02_h", np.concatenate([ht[:, None], self.v02_hp[ar, so]], 1).astype(np.float32))     # pickups and
        out[:, o + 4] = np.minimum(hw_[:, 0], 20.0) / 20.0                                                     # weapons he noted
        out[:, o + 5:o + 8] = _clip(rot(hw_[:, 1:4] - pos) / 1500.0, -2.0, 2.0) * (hw_[:, 0] < 90.0)[:, None]
        out[:, o + 12:o + 21] = self._evd("v02_e", out[:, o + 12:o + 21])
        # ---- the items: since he last took the one of each slot
        o = V02_GAME + V02_POS + V02_BEL
        out[:, o:o + V02_ITEMS] = 1.0
        if self.nI:
            d_it = _norm(self.item_pos[None, :, :] - pos[:, None, :], axis=2)
            for j_, (ids_, rank_) in enumerate(self.v02_slots):
                if len(ids_) > rank_:
                    dj_ = d_it[:, ids_]
                    near_ = dj_.argmin(1) if rank_ == 0 else np.argsort(dj_, axis=1)[:, rank_]
                    out[:, o + j_] = np.minimum(self.v02_took[ar, ids_[near_]], 40.0) / 40.0
        # ---- the places
        o = V02_GAME + V02_POS + V02_BEL + V02_ITEMS
        P = len(self.v02_pp)
        if P:
            S = min(V02_SLOTS, P)
            d_pl = _norm(self.v02_pp[None, :, :] - pos[:, None, :], axis=2)
            order = np.argsort(d_pl, axis=1)[:, :S]
            self.v02_tick += 1
            sel = np.nonzero((self.v02_tick + ar) % V02_SEE_EVERY == 0)[0]      # the look: every V02_SEE_EVERY frames a player
            if len(sel):
                pi_ = order[sel]
                ends_ = (self.v02_pp[pi_].reshape(-1, 3) + np.array([0, 0, V02_SEE_LIFT], np.float32)).astype(np.float32)
                self.v02_see[sel[:, None], pi_] = self._v02_clear(np.repeat(eye[sel], S, axis=0).astype(np.float32), ends_).reshape(len(sel), S)
            pp_ = self.v02_pp[order]                         # (players, slots, 3)
            rel = pp_ - pos[:, None, :]
            see = self.v02_see[ar2, order]
            blk = np.zeros((n, V02_SLOTS, V02_PF), np.float32)
            blk[:, :S, 0] = (c[:, None] * rel[:, :, 0] + si[:, None] * rel[:, :, 1]) / 1500.0
            blk[:, :S, 1] = (-si[:, None] * rel[:, :, 0] + c[:, None] * rel[:, :, 1]) / 1500.0
            blk[:, :S, 2] = rel[:, :, 2] / 1500.0
            blk[:, :S, :3] = _clip(blk[:, :S, :3], -2.0, 2.0)
            blk[:, :S, 3] = np.minimum(d_pl[ar2, order] / 2000.0, 1.5)
            blk[:, :S, 4] = see
            blk[:, :S, 5] = np.where(bel_ok[:, None], np.minimum(_norm(pp_ - bel[:, None, :], axis=2) / 1500.0, 1.0), 1.0)
            blk[:, :S, 6:10] = self.v02_pf[order]
            nearest_ = _norm(self.v02_pp[None, :, :] - bel[:, None, :], axis=2).argmin(1)
            blk[:, :S, 10] = (order == nearest_[:, None]) & bel_ok[:, None]
            blk[:, :S, 11] = 1.0
            out[:, o:] = blk.reshape(n, -1)
            out[:, V02_GAME + 9] = see.sum(1) / float(V02_SLOTS)
        # ---- their clocks
        self.v02_bt = np.minimum(self.v02_bt + DT, 99.0).astype(np.float32)
        self.v02_ht = np.minimum(self.v02_ht + DT, 99.0).astype(np.float32)
        self.v02_took = np.minimum(self.v02_took + DT, 99.0).astype(np.float32)
        self.v02_by = np.minimum(self.v02_by + DT, 99.0).astype(np.float32)
        self.v02_loud = (self.v02_loud * (1.0 - DT / V02_LOUD_T)).astype(np.float32)
        return out

    def _v14(self, vel, yaw, pit, eye, known, opp_vel, visible, opp):
        """the inputs of N_V14: his own movement read out for strafe jumping (4), and where a rocket or a plasma ball fired
        now would meet the enemy he sees (6)"""
        sp = np.hypot(vel[:, 0], vel[:, 1])
        moving = sp > 50.0
        dv = np.arctan2(vel[:, 1], vel[:, 0]) - yaw
        own = _stack([_clip(sp / 400.0, 0, 3), np.sin(dv) * moving, np.cos(dv) * moving,
                        _clip((sp - self.sp_hist[:, 3]) / 100.0, -1, 1)], 1)
        cs = LEAD_SPEED[self.weapon]
        on = visible & (cs > 0) & (self.hp > 0)
        c_ = np.maximum(cs, 1.0)
        r0 = known + np.array([0, 0, 4.0], np.float32) - eye
        air = self._sm_e["air"]
        ov_v = opp_vel
        ld_ = np.asarray(self._sa("AIM3_LEAD"), np.float64)
        if np.any(ld_ > 0):
            d_ = (ld_ * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT).astype(np.float32) * np.ones(self.n, np.float32)
            r0 = r0 + np.stack([opp_vel[:, 0] * d_, opp_vel[:, 1] * d_, np.where(air, opp_vel[:, 2] * d_, 0.0)], 1).astype(np.float32)
        ld5_ = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(ld5_ > 0):
            d5_ = (ld5_ * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT).astype(np.float32) * np.ones(self.n, np.float32)
            r0 = (r0 - _stack([np.zeros(self.n, np.float32), np.zeros(self.n, np.float32), np.where(air, 400.0 * d5_ * d5_, 0.0)], 1)).astype(np.float32)
            ov_v = _stack([opp_vel[:, 0], opp_vel[:, 1], np.where(air, opp_vel[:, 2] - 800.0 * d5_, opp_vel[:, 2])], 1).astype(np.float32)
        t = _norm(r0, axis=1) / c_
        for _ in range(3):                                   # the flight time and the enemy's place by then, each from the other
            t = np.minimum(t, 3.0)
            dz = np.where(air, ov_v[:, 2] * t - 400.0 * t * t, 0.0)
            m = r0 + _stack([ov_v[:, 0] * t, ov_v[:, 1] * t, dz], 1)
            t = _norm(m, axis=1) / c_
        t = np.minimum(t, 3.0)
        meet = eye + m
        top = np.maximum(meet[:, 2], known[:, 2]) + 16.0     # the floor under the meeting point: he does not fall through it
        st = _stack([meet[:, 0], meet[:, 1], top], 1).astype(np.float32)
        fr = self.w.rays(st, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        floor = top - fr * 1024.0
        meet[:, 2] = np.where(fr < 1.0, np.maximum(meet[:, 2], floor + 28.0), meet[:, 2])
        to = meet - eye
        hd = np.hypot(to[:, 0], to[:, 1]) + 1e-6
        ey = np.degrees((np.arctan2(to[:, 1], to[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
        ep = np.degrees(-np.arctan2(to[:, 2], hd) - pit)
        ef = np.degrees(-np.arctan2(floor + 2.0 - eye[:, 2], hd) - pit)
        ey, ep, ef = ey + self._a2_dang[:, 0], ep + self._a2_dang[:, 1], ef + self._a2_dang[:, 1]
        lead = _stack([_clip(ey / 30.0, -1, 1), _clip(ey / 2.0, -1, 1), _clip(ep / 15.0, -1, 1), _clip(ep / 2.0, -1, 1),
                         _clip(t / 1.5, 0, 2), np.where(fr < 1.0, _clip((ef - ep) / 15.0, 0, 1), 1.0)], 1) * on[:, None]
        return np.concatenate([own, lead], 1).astype(np.float32)

