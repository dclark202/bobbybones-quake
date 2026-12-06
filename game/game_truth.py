"""(carry stage 4) the truth labels the trainer learns from (aux) and the counters: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameTruthPart:
    """the truth labels the trainer learns from (aux) and the counters"""

    def _aware_log(self):
        """(AWARE_LOG) the awareness counters of this frame (see AWARE_LOG); called after observe()"""
        n, s = self.n, self.state
        ar = np.arange(n)
        opp = self._others_arr()[:, 0]
        if getattr(self, "aw_pend", None) is None or len(self.aw_pend) != n:
            self.aw_pend, self.aw_t0 = np.zeros(n, bool), np.zeros(n)
            self.aw_pos, self.aw_last = np.zeros((n, 3)), np.full(n, -99.0)
            self.aw_clock = 0.0
        self.aw_clock += DT
        t = self.aw_clock
        alive = self.hp[:n] > 0
        game = (self.script[:n] == 0) & (self.run_k[:n] < 0) & self._counted(ar)
        inview = np.asarray(self.visible, bool)[:n] | np.asarray(self.acquired, bool)[:n]
        en_alive = alive[opp]
        yaw = np.asarray(self.yaw[:n], np.float64)

        def off_(to):
            d_ = np.asarray(to, np.float64)[:, :2] - s[:n, :2].astype(np.float64)
            a_ = (np.degrees(np.arctan2(d_[:, 1], d_[:, 0])) - yaw + 180.0) % 360.0 - 180.0
            return np.where(np.hypot(d_[:, 0], d_[:, 1]) >= 100.0, np.abs(a_), np.nan)
        sp = np.hypot(s[:n, 3], s[:n, 4])
        bel = getattr(self, "v02_bel", None)
        if bel is not None:
            bpos = np.asarray(bel, np.float64)[:n]
            fresh = np.asarray(self.v02_bel_ok, bool)[:n] & (np.asarray(getattr(self, "v02_bt_now", np.zeros(n)))[:n] <= 5.0)
        else:
            bpos, fresh = np.zeros((n, 3)), np.zeros(n, bool)
        base = game & alive & (sp >= 250.0) & ~inview & en_alive
        ob = off_(bpos)
        m_ = base & fresh & ~np.isnan(ob)
        self.stats["aw_bel"] += (float(m_.sum()), float((m_ & (ob <= 30.0)).sum()))
        ot = off_(s[opp, :3])
        m_ = base & ~np.isnan(ot)
        self.stats["aw_tru"] += (float(m_.sum()), float((m_ & (ot <= 30.0)).sum()))
        R = self.route
        W = getattr(self, "v02_ways", None)
        self.aw_tick = getattr(self, "aw_tick", 0) + 1
        if R is not None and W is not None and self.aw_tick % 8 == 0:
            if getattr(R, "_fwd", None) is None:
                R._fwd, R._from = [[] for _ in range(len(R.nodes))], getattr(R, "_from", {}) or {}
                for b_, lst in enumerate(R.radj):
                    for a_, c_ in lst:
                        R._fwd[a_].append((b_, c_))
            m_ = base & fresh
            ids = np.nonzero(m_)[0]
            if len(ids):
                eb = R.locate(bpos[ids].astype(np.float32))
                em = R.locate(s[ids, :3].astype(np.float32))
                for j_, i_ in enumerate(ids):
                    u, me = int(eb[j_]), int(em[j_])
                    if W[me, u] >= 255:
                        self.stats["aw_emg"][2] += 1.0
                        continue
                    path = [u]
                    for _ in range(96):
                        if u == me:
                            break
                        nxt, bc = -1, 1e18
                        for v_, c_ in R._fwd[u]:
                            wv = 0.0 if v_ == me else (W[me, v_] / 16.0 if W[me, v_] < 255 else 1e9)
                            if c_ + wv < bc:
                                nxt, bc = v_, c_ + wv
                        if nxt < 0 or nxt in path:
                            break
                        u = nxt
                        path.append(u)
                    eye = s[i_, :3].astype(np.float32) + np.array([0, 0, VIEW_H], np.float32)
                    pt, at_bel = None, True
                    for k_ in range(len(path) - 1, -1, -1):
                        q_ = R.nodes[path[k_]].astype(np.float32) + np.array([0, 0, VIEW_H], np.float32)
                        if self.w.trace(eye, q_, mask=self.sight)["fraction"] >= 0.999:
                            pt, at_bel = q_, k_ == 0
                        else:
                            break
                    if pt is None:                           # (not even his own point: the first step of the way)
                        pt = R.nodes[path[-1]].astype(np.float32) + np.array([0, 0, VIEW_H], np.float32)
                    d_ = pt.astype(np.float64) - eye
                    if np.hypot(d_[0], d_[1]) < 100.0:
                        continue
                    yr_, pr_ = np.radians(float(self.yaw[i_])), np.radians(float(self.pitch[i_]))
                    dv_ = np.array([np.cos(pr_) * np.cos(yr_), np.cos(pr_) * np.sin(yr_), -np.sin(pr_)])
                    cos_ = float(np.dot(dv_, d_) / max(1e-6, _norm(d_)))
                    self.stats["aw_emg"][0] += 1.0
                    self.stats["aw_emg"][1] += float(cos_ >= np.cos(np.radians(30.0)))
                    self.stats["aw_emg"][3] += float(at_bel)
        ht_ = np.asarray(getattr(self, "v02_ht", np.full((n, 1), 99.0)))[:n]
        near = ~inview & ((ht_ < 2.0).any(1) | (fresh & (_norm(bpos - s[:n, :3], axis=1) < 700.0)))
        sit = [inview, near, ~inview & ~near]
        ga = game & alive
        can_ = np.asarray(getattr(self, "aw_can", np.zeros(n, bool)), bool)[:n]
        for k_, c_ in enumerate(sit):
            self.stats["aw_speed"][2 * k_] += float((ga & c_).sum())
            self.stats["aw_speed"][2 * k_ + 1] += float(sp[ga & c_].sum())
            self.stats["aw_off"][k_] += float((ga & c_ & can_).sum())
        snd = np.asarray(self.snd_t[:n], np.float64)
        got = snd < 0.5 * DT
        pain = np.asarray(getattr(self, "pain_t", np.full(n, 99.0))[:n], np.float64) < 0.5 * DT
        heard = got.any(1) | pain
        hpos = np.where(got.any(1)[:, None], np.asarray(self.snd_pos[:n], np.float64)[ar, got.argmax(1)], s[opp, :3])
        drop = self.aw_pend & ~alive
        self.aw_pend &= ~drop
        if self.aw_pend.any():
            op = off_(self.aw_pos)
            dt_ = t - self.aw_t0
            fin = self.aw_pend & ~np.isnan(op) & (op <= 30.0)
            nev = self.aw_pend & ~fin & (dt_ > 2.0)
            np.add.at(self.stats["aw_snd"], _clip((dt_[fin] / 0.1).astype(np.int64), 0, 19), 1.0)
            self.stats["aw_snd"][20] += float(nev.sum())
            self.aw_pend &= ~(fin | nev)
        new = heard & alive & game & ~inview & ~self.aw_pend & ((t - self.aw_last) >= 1.0)
        self.aw_last = np.where(heard, t, self.aw_last)
        if new.any():
            oh = off_(hpos)
            ok_ = new & ~np.isnan(oh)
            fac = ok_ & (oh <= 30.0)
            self.stats["aw_snd"][21] += float(fac.sum())
            st_ = ok_ & ~fac
            self.aw_pend |= st_
            self.aw_t0 = np.where(st_, t, self.aw_t0)
            self.aw_pos = np.where(st_[:, None], hpos, self.aw_pos)

    def _trk_on(self, foe, grp):
        """(TRACK_TRUTH) [n] bool: a duel's game with both players alive and in play (as PREAIM_PAY's `both`)"""
        n = self.n
        if self._others_arr().shape[1] != 1 or self.lab is not None or self.fixed_kind is not None:
            return np.zeros(n, bool)
        game = (self.kind[grp] == NORMAL) & (self.mode[grp] < 0) & (self.run_k[:n] < 0) & (self.run_k[foe] < 0)
        rw_ = getattr(self, "rsp_wait", None)
        alive = (self.hp[:n] > 0) & ((np.asarray(rw_[:n]) <= 0) if rw_ is not None else True)
        return game & alive & alive[foe]

    def _trk_step(self):
        """(TRACK_TRUTH) once a frame, after the senses: the seconds since each player last had the enemy in view (60 from
        the enemy's spawn until he is seen). State kept for aux() only: nothing else reads it"""
        n = self.n
        foe = getattr(self, "foe", None)
        if foe is None:
            foe = self._others_arr()[:, 0]
        vis = np.asarray(self.visible, bool)[:n]
        life = np.asarray(self.life_t[:n], np.float64)
        if getattr(self, "trk_unseen", None) is None or len(self.trk_unseen) != n:
            self.trk_unseen = np.full(n, TRACK_UNSEEN_CAP)
            self.trk_life = life.copy()
        born = life[foe] < self.trk_life[foe]                # (the enemy's life clock began again: he spawned)
        gone = (self.hp[foe] <= 0) | born
        u_ = np.where(vis, 0.0, np.minimum(self.trk_unseen + DT, TRACK_UNSEEN_CAP))
        self.trk_unseen = np.where(gone & ~vis, TRACK_UNSEEN_CAP, u_)
        if TRACK_Z:                                          # (TRACK_Z) every player's horizontal velocity, the last TRACK_Z_WIN frames
            new_ = life < self.trk_life                      # (of his life: a spawn clears his rows)
            if getattr(self, "trk_vh", None) is None or self.trk_vh.shape[1] != n:
                self.trk_vh = np.zeros((TRACK_Z_WIN, n, 2))
                self.trk_vc = np.zeros(n)
                self.trk_vi = 0
            self.trk_vh[:, new_] = 0.0
            self.trk_vc[new_] = 0.0
            self.trk_vh[self.trk_vi % TRACK_Z_WIN] = np.asarray(self.state[:n, 3:5], np.float64)
            if getattr(self, "trk_zseen", None) is None or len(self.trk_zseen) != n:
                self.trk_zseen = np.full(n, -1, np.int64)
            if self.zones is not None:                       # (the zone he last saw the enemy in; the enemy's spawn forgets it)
                zf_ = self.zones.locate(self.state[foe, :3])
                self.trk_zseen = np.where(vis, zf_, np.where(gone, -1, self.trk_zseen))
            self.trk_vi += 1
            self.trk_vc = np.minimum(self.trk_vc + 1.0, TRACK_Z_WIN)
        self.trk_life = life.copy()

    def _race_cols(self, out, C, s, foe):
        """(TRACK_RACE) aux()'s columns of the item race (see TRACK_RACE): reads only"""
        n = self.n
        for k_, (cm_, ce_) in ((1, ("race_me_mh", "race_en_mh")), (2, ("race_me_ra", "race_en_ra"))):
            out[:, C[cm_]] = RACE_CAP
            out[:, C[ce_]] = RACE_CAP
            if self.route is None:
                continue
            gs_ = self.intent_more.get(k_)
            if gs_ is None:
                gs_ = np.array([self.intent_gi[k_]] if self.intent_gi[k_] >= 0 else [], np.int64)
            gs_ = gs_[gs_ < len(self.route.T)]
            if not len(gs_):
                continue
            nm_ = self.route.locate(s[:n, :3])
            ne_ = self.route.locate(s[foe, :3])
            out[:, C[cm_]] = np.minimum(self.route.T[gs_][:, nm_].min(0), RACE_CAP)
            out[:, C[ce_]] = np.minimum(self.route.T[gs_][:, ne_].min(0), RACE_CAP)

    def _trk_cols(self, out, C, s, foe, grp, c, si):
        """(TRACK_TRUTH) aux()'s columns of the belief readout (see TRACK_TRUTH): reads only"""
        n = self.n
        ar = np.arange(n)
        vf_ = np.asarray(s[foe, 3:5], np.float64)
        out[:, C["en_vfwd"]] = c * vf_[:, 0] + si * vf_[:, 1]
        out[:, C["en_vleft"]] = -si * vf_[:, 0] + c * vf_[:, 1]
        for w_ in TRACK_OWN:
            out[:, C["en_own_" + w_]] = np.asarray(self.has[foe, WEAPONS.index(w_)], np.float32)
        out[:, C["trk_on"]] = self._trk_on(foe, grp)
        u_ = getattr(self, "trk_unseen", None)
        out[:, C["unseen_s"]] = u_ if (u_ is not None and len(u_) == n) else TRACK_UNSEEN_CAP
        bel_ = getattr(self, "v02_bel", None)
        if bel_ is not None and len(bel_) == n:
            d_ = np.asarray(bel_, np.float64) - s[:, :3]
            ok_ = np.asarray(self.v02_bel_ok, bool)
            out[:, C["bel_ok"]] = ok_
            out[:, C["bel_fwd"]] = np.where(ok_, c * d_[:, 0] + si * d_[:, 1], 0.0)
            out[:, C["bel_left"]] = np.where(ok_, -si * d_[:, 0] + c * d_[:, 1], 0.0)
            out[:, C["bel_up"]] = np.where(ok_, d_[:, 2], 0.0)
            bt_ = getattr(self, "v02_bt_now", None)
            out[:, C["bel_age"]] = np.asarray(bt_, np.float32) if bt_ is not None and len(bt_) == n else -1.0
        else:
            out[:, C["bel_age"]] = -1.0
        if True and getattr(self, "es_h", None) is not None:
            k_ = self._slot(foe)
            out[:, C["es_stack"]] = self.es_h[ar, k_] + self.es_a[ar, k_]
        else:
            out[:, C["es_stack"]] = -1.0
        if TRACK_RACE:                                       # (TRACK_RACE) the seconds of way to the mega and the red armor
            self._race_cols(out, C, s, foe)
        if TRACK_Z:                                          # (TRACK_Z) the zone the enemy stands in; his speed and way, 0.2 s
            Z_ = self.zones
            out[:, C["en_zone"]] = Z_.locate(s[foe, :3]) if Z_ is not None else -1
            out[:, C["zone_n"]] = Z_.k if Z_ is not None else 0
            out[:, C["zone_map"]] = self.zone_map
            vh_ = getattr(self, "trk_vh", None)
            if vh_ is not None and vh_.shape[1] == n:
                cnt_ = np.maximum(self.trk_vc[foe], 1.0)
                mv_ = vh_[:, foe].sum(0) / cnt_[:, None]
                out[:, C["en_spd8"]] = _norm(vh_[:, foe], axis=2).sum(0) / cnt_
                out[:, C["en_mvf8"]] = c * mv_[:, 0] + si * mv_[:, 1]
                out[:, C["en_mvl8"]] = -si * mv_[:, 0] + c * mv_[:, 1]
            zs_ = getattr(self, "trk_zseen", None)
            out[:, C["zone_seen"]] = zs_ if (zs_ is not None and len(zs_) == n) else -1

    def aux(self, st=None, fall=None, events=(), died=None):
        """info["aux"] (see AUX_COLS): [players, len(AUX_COLS)] float32, the game as it truly stands now and, given step()'s
        books of the frame (st: the damage by attacker and by victim; fall: the fall damage; events: the frags; died), what
        happened in it. With nothing given the event columns are zero (a simulator's first frame). Reads only: no random
        number, no state changed."""
        n = self.n
        s = self.state
        C = {k_: i_ for i_, k_ in enumerate(AUX_COLS)}
        out = np.zeros((n, len(AUX_COLS)), np.float32)
        oth = self._others_arr()
        foe = getattr(self, "foe", None)                     # (a group: the enemy he attends to)
        if foe is None:
            foe = oth[:, 0]
        grp = np.arange(n) // (oth.shape[1] + 1)
        yr = np.radians(self.yaw)
        c, si = np.cos(yr), np.sin(yr)
        d = s[foe, :3] - s[:, :3]
        out[:, C["en_fwd"]] = c * d[:, 0] + si * d[:, 1]
        out[:, C["en_left"]] = -si * d[:, 0] + c * d[:, 1]
        out[:, C["en_up"]] = d[:, 2]
        kd = self.kind[grp]
        about = (kd != MOVE) & (kd != SOLO) & (kd != RCE) & ((kd != COURSE) | self.gun)      # (the rounds in which he can see another player)
        out[:, C["en_alive"]] = about & (self.hp[foe] > 0)
        out[:, C["en_in_view"]] = np.asarray(self.visible, bool)
        for k_, id_ in enumerate(self.big_ids):              # the mega, the red armor
            out[:, C["mega_s"] + k_] = AUX_ITEM_CAP if id_ < 0 else np.where(self.item_up[grp, id_], 0.0,
                                                                             np.minimum(self.item_t[grp, id_], AUX_ITEM_CAP))
        out[:, C["x"]:C["x"] + 3] = s[:, :3]
        out[:, C["yaw"]] = (self.yaw + 180.0) % 360.0 - 180.0
        out[:, C["pitch"]] = self.pitch
        out[:, C["eye_h"]] = np.where(self.duck, VIEW_H_DUCK, VIEW_H)
        sf_ = self.script[foe]                               # what the enemy goes for: a network's seat its intention, the item runner
        tg_ = np.where(sf_ == 0, self.intent[foe],           # and the lobber what the rule names them, nothing to say of the rest
                       np.where((sf_ == 3) & (self.sc_persona[foe] != HOLDER) & (self.sc_persona[foe] != WATCHER), self.intent_teach[foe], -1))
        out[:, C["en_target"]] = np.where(about, tg_, -1)
        sk_ = self.hp[foe] + self.armor[foe]                 # his stack's band, the weapon in his hand
        out[:, C["en_band"]] = (sk_ >= AUX_BANDS[0]).astype(np.float32) + (sk_ >= AUX_BANDS[1]) + (sk_ > AUX_BANDS[2])
        out[:, C["en_weapon"]] = self.weapon[foe]
        nr_ = np.full(n, -1, np.int64)                       # the landmark nearest the enemy, by seconds of way from where he is
        if self.route is not None:
            nd_ = self.route.locate(s[foe, :3])
            bt_ = np.full(n, 1e8, np.float32)                # (a way of 1e8 s or more is no way)
            for k_ in range(1, len(INTENTS)):                # in the order of INTENTS: of two equally near the first
                gs_ = self.intent_more.get(k_)               # (NEAREST: the rows of a kind with several items)
                if gs_ is None:
                    gs_ = np.array([self.intent_gi[k_]] if self.intent_gi[k_] >= 0 else [], np.int64)
                gs_ = gs_[gs_ < len(self.route.T)]
                if k_ == EN_INTENT or not len(gs_):
                    continue
                t_ = self.route.T[gs_][:, nd_].min(0)
                nr_ = np.where(t_ < bt_, k_, nr_)
                bt_ = np.minimum(bt_, t_)
        out[:, C["en_near"]] = np.where(about, nr_, -1)
        if TRACK_TRUTH:                                      # (v0.3.11) the belief readout's truth (see TRACK_TRUTH)
            self._trk_cols(out, C, s, foe, grp, c, si)
        if st is not None:
            for (i_, v_), d_ in st["by"].items():            # (the damage as booked per attacker: _book)
                out[i_, C["dmg_dealt"]] += d_
            out[:, C["dmg_taken"]] = st["dmg_taken"] + (0.0 if fall is None else fall)
            for e_ in events:
                if e_["killer"] >= 0 and e_["killer"] != e_["victim"]:
                    out[e_["killer"], C["frag"]] = 1.0
                    out[e_["victim"], C["fragged"]] = 1.0
            for i_, k_ in getattr(self, "aux_take", ()):     # who took the mega (0) or the red armor (1) in this step: he, or
                c_ = C["mega_take"] + k_                     # another player of his match (he, if both did: a jump run's item stays)
                out[oth[i_], c_] = np.where(out[oth[i_], c_] == 1.0, 1.0, 2.0)
                out[i_, c_] = 1.0
        if died is not None:
            out[:, C["died"]] = died
        if "win_game" in C and self._hd_live():             # (HEAD_EVENTS) the win label (labels only)
            out[:, C["win_game"]] = self.hd_gid_ran
            out[:, C["win_band"]] = self.hd_band
        if CONTROL_TRUTH:                                    # (CONTROL_TRUTH) no label here: step()'s _ctl_step gives it
            out[:, C["ctl_lab"]] = -1.0
            out[:, C["ctl_one"]] = -1.0
            out[:, C["ctl_mh"]] = -1.0
            out[:, C["ctl_ra"]] = -1.0
        if FIGHT_TRUTH:                                      # (FIGHT_TRUTH) no label here: step()'s _fight_step gives it
            out[:, C["fo_win"]] = -1.0
            out[:, C["fo_lose"]] = -1.0
        return out

    def _fight_step(self, done, out, st, died):
        """(FIGHT_TRUTH) once a frame at the end of step(): this frame's contacts (damage either way between a player and his enemy)
        and deaths into the books of the last FIGHT_D frames' queries, and the label of the frame FIGHT_D ago into out (info["aux"];
        see FIGHT_TRUTH). State kept for this only: no random number, nothing else reads it"""
        n, D, PF = self.n, FIGHT_D, FIGHT_PF
        R_ = D + 1
        BIG = np.iinfo(np.int64).max
        oth = self._others_arr()
        if getattr(self, "fo_fc", None) is None or self.fo_fc.shape != (R_, n):
            self.fo_f = 0
            self.fo_okq = np.zeros((R_, n), bool)            # per query frame (a ring of R_ rows): a duel's game with both alive,
            self.fo_fc = np.full((R_, n), BIG, np.int64)      # the first contact at or after it, his first death after it,
            self.fo_md = np.full((R_, n), BIG, np.int64)      # his enemy's first death after it,
            self.fo_fd = np.full((R_, n), BIG, np.int64)
            self.fo_rs = np.zeros((R_, n), bool)             # a round end after it
        F = self.fo_f
        C = {k_: i_ for i_, k_ in enumerate(AUX_COLS)}
        ok_ = np.zeros(n, bool)
        foe = oth[:, 0]                                      # (a duel's enemy; with more players no label: ok_ stays 0)
        grp = np.arange(n) // (oth.shape[1] + 1)
        if oth.shape[1] == 1 and self.lab is None and self.fixed_kind is None:
            ok_ = (self.kind[grp] == NORMAL) & (self.mode[grp] < 0) & (self.run_k[:n] < 0) & (self.run_k[foe] < 0) & \
                (self.hp[:n] > 0) & (self.hp[foe] > 0)
        r0 = F % R_                                         # 1. this frame as a query
        self.fo_okq[r0] = ok_
        self.fo_fc[r0], self.fo_md[r0], self.fo_fd[r0], self.fo_rs[r0] = BIG, BIG, BIG, False
        ct_ = np.zeros(n, bool)                              # 2. this frame's contacts: for the queries of the last PF frames
        for (i_, v_), d_ in (st["by"].items() if st is not None else ()):
            if i_ != v_ and d_ > 0 and 0 <= i_ < n and 0 <= v_ < n:
                ct_[i_] = ct_[v_] = True
        if ct_.any():
            rows_ = [(F - j) % R_ for j in range(min(PF, F) + 1)]
            for r_ in rows_:
                self.fo_fc[r_, ct_] = np.minimum(self.fo_fc[r_, ct_], F)
        dd_ = np.asarray(died, bool)[:n] if died is not None else np.zeros(n, bool)
        dn_ = np.asarray(done, bool)[:n]
        if dd_.any() or dn_.any():                           # 3. deaths and round ends: for the queries before this frame
            rows_ = [(F - j) % R_ for j in range(1, min(D, F) + 1)]
            vi_ = np.nonzero(dd_)[0]
            fo_ = foe[vi_]
            for r_ in rows_:
                self.fo_md[r_, vi_] = np.minimum(self.fo_md[r_, vi_], F)
                self.fo_fd[r_, fo_] = np.minimum(self.fo_fd[r_, fo_], F)
                self.fo_rs[r_, dn_] = True
        out[:, C["fo_age"]] = min(F, D + 1)
        out[:, C["fo_ok"]] = ok_
        if F >= D:                                           # 4. the label of the frame D ago
            q, rq = F - D, (F - D) % R_
            lab_ = self.fo_okq[rq] & (self.fo_fc[rq] <= q + PF) & ~self.fo_rs[rq]
            md_, fd_ = self.fo_md[rq], self.fo_fd[rq]
            win_ = (fd_ <= F) & (fd_ <= md_)
            lose_ = (md_ <= F) & (md_ <= fd_)
            out[:, C["fo_win"]] = np.where(lab_, win_.astype(np.float32), -1.0)
            out[:, C["fo_lose"]] = np.where(lab_, lose_.astype(np.float32), -1.0)
        self.fo_f = F + 1

    def _ctl_step(self, done, out):
        """(CONTROL_TRUTH) once a frame at the end of step(): the books of the mega's and the red armor's spawns (who took
        each), and the label "in control" of the frame CONTROL_D ago into out (info["aux"]; see CONTROL_TRUTH). State kept
        for this only: no random number, nothing else reads it"""
        n, D, M = self.n, CONTROL_D, CONTROL_M
        oth = self._others_arr()
        per = oth.shape[1] + 1
        G = n // per
        grp = np.arange(n) // per
        if getattr(self, "ctl_sp", None) is None or self.ctl_sp.shape[0] != G:
            self.ctl_f = 0                                   # frames since the books began
            self.ctl_rnd = np.zeros(G, np.int64)             # the round each match is in (a count of its ends)
            self.ctl_sp = np.zeros((G, 2, M), np.int64)      # per match and item: an instance's spawn frame,
            self.ctl_tk = np.full((G, 2, M), np.iinfo(np.int64).max, np.int64)   # the frame it was taken (max: not yet),
            self.ctl_by = np.full((G, 2, M), -1, np.int64)   # by whom, its round (-1: an empty slot)
            self.ctl_rn = np.full((G, 2, M), -1, np.int64)
            self.ctl_open = np.full((G, 2), -1, np.int64)    # the slot of the instance lying there now (-1: none)
            self.ctl_next = np.zeros((G, 2), np.int64)       # the next slot to write
            self.ctl_q_ok = np.zeros((D, n), bool)           # the last D frames: a duel's game, the round
            self.ctl_q_rn = np.zeros((D, G), np.int64)
        F = self.ctl_f
        for i_, k_ in getattr(self, "aux_take", ()):         # 1. this frame's takes close the instance lying there
            g_ = int(grp[i_])
            s_ = self.ctl_open[g_, k_]
            if s_ >= 0:
                self.ctl_tk[g_, k_, s_], self.ctl_by[g_, k_, s_] = F, int(i_)
                self.ctl_open[g_, k_] = -1
        dg_ = np.zeros(G, bool)                              # 2. a round's end: what lies there stays untaken in that round
        np.logical_or.at(dg_, grp, np.asarray(done, bool))
        self.ctl_rnd += dg_
        self.ctl_open[dg_] = -1
        for k_, id_ in enumerate(self.big_ids):              # 3. an item lying there with no open instance has come up
            if id_ < 0:
                continue
            new_ = np.nonzero(self.item_up[:G, id_] & (self.ctl_open[:, k_] < 0))[0]
            for g_ in new_:
                s_ = int(self.ctl_next[g_, k_])
                self.ctl_sp[g_, k_, s_], self.ctl_tk[g_, k_, s_] = F, np.iinfo(np.int64).max
                self.ctl_by[g_, k_, s_], self.ctl_rn[g_, k_, s_] = -1, self.ctl_rnd[g_]
                self.ctl_open[g_, k_] = s_
                self.ctl_next[g_, k_] = (s_ + 1) % M
        ok_ = np.zeros(n, bool)                              # this frame as a query: a duel's game (trk_on without "alive")
        if oth.shape[1] == 1 and self.lab is None and self.fixed_kind is None:
            foe = oth[:, 0]
            ok_ = (self.kind[grp] == NORMAL) & (self.mode[grp] < 0) & (self.run_k[:n] < 0) & (self.run_k[foe] < 0)
        C = {k_: i_ for i_, k_ in enumerate(AUX_COLS)}
        out[:, C["ctl_age"]] = min(F, D + 1)
        out[:, C["ctl_ok"]] = ok_
        if F >= D:                                           # 4. the label of the frame D ago, from the books
            q = F - D
            qok = self.ctl_q_ok[q % D]
            qrn = self.ctl_q_rn[q % D]
            sp = self.ctl_sp.reshape(G, 2 * M)
            tk = self.ctl_tk.reshape(G, 2 * M)
            by = self.ctl_by.reshape(G, 2 * M)
            rn = self.ctl_rn.reshape(G, 2 * M)
            cand = (rn == qrn[:, None]) & (tk > q) & (sp <= F)
            key_ = np.where(cand, sp, np.iinfo(np.int64).max)
            od_ = np.argsort(key_, axis=1, kind="stable")[:, :2]
            ga_ = np.arange(G)[:, None]
            c2_ = cand[ga_, od_]                             # [G, 2]: the first two instances after the query frame
            taken_ = tk[ga_, od_] <= F
            live_ = self.ctl_rnd == qrn                      # the round of the query frame goes on (an untaken one: 0.5)
            res_ = c2_ & (taken_ | live_[:, None])           # resolved: taken, or lying there all the horizon
            byq_ = by[ga_, od_][grp]                         # [n, 2]
            v_ = np.where(taken_[grp], (byq_ == np.arange(n)[:, None]).astype(np.float32), 0.5)
            one_ = qok & res_[grp, 0]
            two_ = qok & res_[grp, 0] & res_[grp, 1]
            out[:, C["ctl_one"]] = np.where(one_, v_[:, 0], -1.0)
            out[:, C["ctl_lab"]] = np.where(two_, v_.mean(1), -1.0)
            for k_, c_ in ((0, "ctl_mh"), (1, "ctl_ra")):       # each item alone: its first instance after the query frame
                ck_ = cand[:, k_ * M:(k_ + 1) * M]
                j_ = np.argmin(np.where(ck_, sp[:, k_ * M:(k_ + 1) * M], np.iinfo(np.int64).max), axis=1) + k_ * M
                h_ = ck_.any(1)
                tj_ = tk[np.arange(G), j_] <= F
                r_ = h_ & (tj_ | live_)
                vj_ = np.where(tj_[grp], (by[np.arange(G), j_][grp] == np.arange(n)).astype(np.float32), 0.5)
                out[:, C[c_]] = np.where(qok & r_[grp], vj_, -1.0)
        self.ctl_q_ok[F % D] = ok_                           # 5. this frame into the ring of queries
        self.ctl_q_rn[F % D] = self.ctl_rnd
        self.ctl_f = F + 1

