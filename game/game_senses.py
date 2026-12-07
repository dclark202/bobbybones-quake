"""(carry stage 4) what he hears and sees of the enemy, his beliefs of the enemy: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameSensesPart:
    """what he hears and sees of the enemy, his beliefs of the enemy"""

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
            self.brain_rng = np.random.default_rng([int(getattr(self, "brain_seed", 0)), 0xB4A1])
            self.brain_tick = 0
            self.ahead_life = np.zeros(n, bool)          # (BLIND_AHEAD_P) the life's draw for the waiver on "will be"
            self.ahead_rng = np.random.default_rng([int(getattr(self, "brain_seed", 0)), 0xA4EAD])

    def set_brain_g(self, g):
        """(BRAIN_READ) each seat's chance that a life begun from now on reads the brain's answer: a number or [n]"""
        self._brain_init()
        self.brain_g[:] = _clip(np.broadcast_to(np.asarray(g, np.float32), (self.n,)), 0.0, 1.0)

    def brain_draw(self, i, on=None):
        """(BRAIN_READ) a life of seat(s) i begins: drawn on the brain with chance brain_g (on: given, a plugin's own draw).
        One number of brain_rng a seat whatever g is (g = 0: never on)."""
        self._brain_init()
        ii = np.atleast_1d(np.asarray(i, np.int64))
        u = self.brain_rng.random(len(ii))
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
        bs = np.where(self.brain_ok, self.brain_band @ BRAIN_BAND_MID, np.inf)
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

    def hear(self, noisy, foot=None):
        """noisy: players who made a sound this frame. Everybody notes the nearest enemy he hears (see N_EAR). foot (LG_DEAF):
        those of noisy whose sound was a footstep alone"""
        s, n = self.state, self.n
        oth = self._others_arr()
        d = _norm(s[oth, :3] - s[:, None, :3], axis=2)
        hum = ((self.weapon == RG) | (self.weapon == LG))[oth] & (d < HUM_RANGE)       # the weapon's hum, always there
        ok = ((noisy[oth] & (d < EAR_RANGE)) | hum) & (self.hp[oth] > 0) & (self.hp > 0)[:, None]
        lv_ = self._lgd_lvl(np.arange(n))[:, None]
        ft_ = (np.zeros(oth.shape, bool) if foot is None else np.asarray(foot, bool)[oth]) & noisy[oth]
        r_ev_ = np.where(lv_ == 2, min(EAR_RANGE, LGD_FIRE_EVT), EAR_RANGE)
        r_ft_ = np.where(lv_ == 2, min(EAR_RANGE, LGD_FIRE_STEP), np.where(lv_ == 1, min(EAR_RANGE, LGD_STEP), EAR_RANGE))
        hum = hum & ~((self.weapon[oth] == LG) & (lv_ >= 1))
        ok = (((noisy[oth] & ~ft_ & (d < r_ev_)) | (ft_ & (d < r_ft_))) | hum) & (self.hp[oth] > 0) & (self.hp > 0)[:, None]
        muf_ = ft_ & (lv_ >= 1)
        g_ = self._hear_ok(np.broadcast_to(np.arange(n)[:, None], oth.shape), oth)
        ok, hum = ok & g_, hum & g_
        d = np.where(ok, d, 1e9)
        k = d.argmin(1)
        ar = np.arange(n)
        got = np.nonzero(d[ar, k] < 1e8)[0]
        if not len(got):
            return
        src = oth[got, k[got]]
        to = s[src, :3] - s[got, :3]
        dist = d[got, k[got]]
        z_ = self.rng.normal(0, 1, (len(got), 4))        # error drifts; the distance as loud as it sounds; no closing speed
        rho_ = math.exp(-DT / max(HF_HUM_TAU, 1e-3))
        self.hf_hum[got] = (rho_ * self.hf_hum[got] + math.sqrt(1.0 - rho_ * rho_) * HF_DIR * z_[:, 0]).astype(np.float32)
        only_hum_ = hum[got, k[got]] & ~noisy[oth][got, k[got]]
        mf_ = muf_[got, k[got]] & ~only_hum_
        sd_ = HF_DIR + np.where(mf_, LGD_DIR * (dist / LGD_STEP) ** 2, 0.0)
        ang = np.arctan2(to[:, 1], to[:, 0]) + np.radians(np.where(only_hum_, self.hf_hum[got], sd_ * z_[:, 1]))
        up = _clip((to[:, 2] + HF_UP * z_[:, 2]) / 200.0, -1.5, 1.5)
        dist = _clip(dist * (1.0 + (HF_LOUD + np.where(mf_, LGD_LOUD, 0.0)) * z_[:, 3]), 0.0, EAR_RANGE)
        close = np.zeros(len(got))
        self.ear[got] = _stack([ang, up, 1.0 - dist / EAR_RANGE, _clip(close / 400.0, -1.5, 1.5)], 1)
        self.ear_t[got] = 0.0
        self.ear_hum[got] = np.where(hum[got, k[got]], self.weapon[src], -1)
        dz_ = up * 200.0                                     # (his belief of the enemy: when and about where he last heard that player, from
        dh_ = np.sqrt(np.maximum(dist * dist - dz_ * dz_, 0.0))     # what the sound tells him: direction, height, loudness)
        self.v02_ht[got, self._slot(src)] = 0.0
        self.v02_hp[got, self._slot(src)] = s[got, :3] + _stack([np.cos(ang) * dh_, np.sin(ang) * dh_, dz_], 1)

    def _hf_steps(self, ground, ground_was, vel, duck, alive):
        """(HEAR_FIX) this frame's footsteps and jumps, for every player: a footstep every HF_STEP_FRAMES frames while on
        the ground faster than HF_STEP_SPEED, not crouched (the first at once); a jump: off the ground, going up. Keeps
        hf_cnt, sets hf_ev (a footstep or a jump: what tells the enemy's place); returns the footsteps. The plugins call it
        once a frame for all seats, as step() does."""
        ground, ground_was, duck, alive = (np.asarray(x_, bool) for x_ in (ground, ground_was, duck, alive))
        vel = np.asarray(vel, np.float32)
        run_ = ground & (np.hypot(vel[:, 0], vel[:, 1]) > HF_STEP_SPEED) & ~duck & alive
        cnt_ = np.where(run_, self.hf_cnt + 1, -1)
        foot_ = run_ & ((self.hf_cnt < 0) | (cnt_ >= HF_STEP_FRAMES))
        self.hf_cnt = np.where(foot_, 0, cnt_).astype(np.int64)
        self.hf_ev = foot_ | (ground_was & ~ground & (vel[:, 2] > 100.0) & alive)
        self.hf_foot = foot_
        return foot_

    def _hf_place(self, hh, src, muff=None):
        """(HEAR_FIX) where players hh place the enemies src they heard: HF_DIR degrees off across, HF_LOUD of the distance
        off along (one draw a sound), the height HF_UP units off. muff (LG_DEAF): the muffled footsteps among them, with
        LGD_DIR x (d / LGD_STEP)^2 degrees and LGD_LOUD more"""
        s = self.state
        z_ = self.rng.normal(0, 1, (len(hh), 3))
        tv_ = s[src, :3] - s[hh, :3]
        dh_ = np.hypot(tv_[:, 0], tv_[:, 1]) + 1e-6
        if muff is None:
            a_ = np.arctan2(tv_[:, 1], tv_[:, 0]) + np.radians(HF_DIR * z_[:, 0])
            r_ = dh_ * np.maximum(0.2, 1.0 + HF_LOUD * z_[:, 1])
        else:
            mf_ = np.asarray(muff, bool)
            a_ = np.arctan2(tv_[:, 1], tv_[:, 0]) + np.radians((HF_DIR + np.where(mf_, LGD_DIR * (dh_ / LGD_STEP) ** 2, 0.0)) * z_[:, 0])
            r_ = dh_ * np.maximum(0.2, 1.0 + (HF_LOUD + np.where(mf_, LGD_LOUD, 0.0)) * z_[:, 1])
        return _stack([s[hh, 0] + np.cos(a_) * r_, s[hh, 1] + np.sin(a_) * r_, s[src, 2] + HF_UP * z_[:, 2]], 1).astype(np.float32)

    def _lgd_lvl(self, lis):
        """(LG_DEAF) listeners lis: 0 the LG not in his hand (or dead), 1 in hand, 2 firing it"""
        lis = np.asarray(lis)
        on_ = (self.weapon[lis] == LG) & (self.hp[lis] > 0)
        return np.where(on_ & self.lgd_fire[lis], 2, np.where(on_, 1, 0))

    def _evt_reach(self, lis):
        """the reach of an enemy's event sound (HEAR_EVT) for listeners lis; with LG_DEAF, LGD_FIRE_EVT at most while he
        fires the lightning gun. Off: HEAR_EVT itself"""
        base = HEAR_EVT     # (TRAIL_EAR_FIX: the reach stays HEAR_EVT)
        return np.where(self._lgd_lvl(lis) == 2, min(base, LGD_FIRE_EVT), base)

    def _lgd_hear_reach(self, lis, src):
        """(LG_DEAF) how far listeners lis place the enemies src from a sound this frame (HEAR): a footstep alone within
        LGD_STEP with his LG in hand, LGD_FIRE_STEP firing it; a jump within LGD_FIRE_EVT at most while firing"""
        lv_ = self._lgd_lvl(lis)
        ft_ = self.hf_foot[np.asarray(src)]
        r_ft_ = np.where(lv_ == 2, min(HEAR, LGD_FIRE_STEP), np.where(lv_ == 1, min(HEAR, LGD_STEP), HEAR))
        r_ev_ = np.where(lv_ == 2, min(HEAR, LGD_FIRE_EVT), HEAR)
        return np.where(ft_, r_ft_, r_ev_)

    def _lgd_muff(self, lis, src):
        """(LG_DEAF) which of the sounds of enemies src that listeners lis placed were muffled footsteps; None with it off"""
        ft_ = self.hf_foot[np.asarray(src)]
        return ft_ & (self._lgd_lvl(lis) >= 1)

    def _hear_ok(self, lis, src=None, pos=None):
        """(HEAR_QL) the game sends player lis the sounds of player src (his box) or of the point pos (an item's place): his
        eye's cluster sees one of theirs in the map's PVS (sim/pvs.py). Arrays of one shape (pos: one point or one a lis);
        True everywhere with HEAR_QL off"""
        lis = np.asarray(lis)
        if not True or self.pvs is None or lis.size == 0:
            return np.ones(lis.shape, bool)
        key_ = (id(self.state), self.state[:, :3].tobytes(), self.duck.tobytes())     # (the places too: a plugin writes the state in place)
        if getattr(self, "_pvs_key", None) != key_:           # every player's eye cluster and box clusters, once a frame
            self._pvs_key = key_
            self._pvs_eye = self.pvs.clusters(self._eye(self.state))
            self._pvs_box = self.pvs.box_clusters(self.state[:, :3])
        ce = self._pvs_eye[lis.reshape(-1)]
        if src is not None:
            ok = self.pvs.sees(ce[:, None], self._pvs_box[np.asarray(src).reshape(-1)]).any(1)
        else:
            pc = self.pvs.clusters(np.asarray(pos, np.float32).reshape(-1, 3))
            ok = self.pvs.sees(ce, np.broadcast_to(pc, ce.shape))
        return ok.reshape(lis.shape)

    def _hear1(self, j, i):
        """(HEAR_QL) one listener j, one player i: see _hear_ok"""
        return (not True) or bool(self._hear_ok(np.array([int(j)]), np.array([int(i)]))[0])

    def _wait_on(self, v):
        """(RESPAWN_QL) player v has just died: in a fight round (not an item run, a jump run, a drill, the lab) he is out
        of play for RESPAWN_QL_FRAMES before he respawns (step: the waits run down); False: he respawns now"""
        if not RESPAWN_QL or int(self.kind[self._match_of(v)]) != NORMAL or self.run_k[v] >= 0 or self.jrun[v] or self.rjrun[v]:
            return False
        self.rsp_wait[v] = RESPAWN_QL_FRAMES
        self.stats["rsp_waits"] += 1
        return True

    def _death_seen(self, j, v, killer):
        """(SENSE_MINOR) player j knows of v's death: he is v or the killer, has v in view, or is within earshot"""
        if j == v or j == killer:
            return True
        return self._sees(j, v) or (_norm(self.state[j, :3] - self.state[v, :3]) < HEAR_EVT and self._hear1(j, v))

    def _sees(self, j, v):
        """player j has player v in view (noticed)"""
        a2_ = getattr(self, "acq2", None)
        return bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(v) - self._slot(j)) % (a2_.shape[1] + 1) - 1])

    def _note_close(self, vh, s, to, dist):
        """players vh have their enemy in view: their own speed toward him (plus = closing in), booked by health plus armor"""
        own = (s[vh, 3:6] * to[vh]).sum(1) / dist[vh]
        st_ = self.hp[vh] + self.armor[vh]
        b_ = np.where(st_ < 60.0, 0, np.where(st_ <= 125.0, 1, 2))
        np.add.at(self.stats["close_v"], b_, own)
        np.add.at(self.stats["close_n"], b_, 1)
        dz_ = to[vh, 2] + self._eye(s)[vh, 2] - s[vh, 2]     # the enemy's feet above his own (B-160)
        np.add.at(self.stats["high"], np.where(dz_ > 48.0, 0, np.where(dz_ < -48.0, 2, 1)), 1)

    def _sm_update(self):
        """(SM_ITEMS) what each player knows about the small items: as _belief_update's rule for the bigger ones"""
        ids = self.sm_ids
        if not ids:
            return
        n = self.n
        if self.sm_bel is None or len(self.sm_bel) != n:
            self.sm_bel = np.full((n, len(ids)), 99.0, np.float32)
        self.sm_bel = np.minimum(self.sm_bel + DT, 99.0).astype(np.float32)
        gsz = self._others_arr().shape[1] + 1
        grp = np.arange(n) // gsz
        up = self.item_up[:, ids]
        pos = self.state[:, :3]
        if self.sm_prev is not None and self.sm_prev.shape == up.shape:
            for m, g in zip(*np.nonzero(self.sm_prev & ~up)):     # taken since the last look: who is in earshot knows
                q = np.arange(m * gsz, (m + 1) * gsz)
                near = np.linalg.norm(pos[q] - self.item_pos[ids[g]], axis=1) < self._evt_reach(q)
                near &= self._hear_ok(q, pos=self.item_pos[ids[g]])
                self.sm_bel[q[near], g] = 0.0
        self.sm_prev = up.copy()
        if self.bel_tick % 16:                               # the look at their places: every 0.4 s
            return
        eye = self._eye(self.state)
        yr_, pr_ = np.radians(self.yaw), np.radians(self.pitch)
        fdir = np.stack([np.cos(pr_) * np.cos(yr_), np.cos(pr_) * np.sin(yr_), -np.sin(pr_)], 1)
        cone = self.fov()[2][:n]
        for g, it in enumerate(ids):
            tov = self.item_pos[it][None, :] - eye
            dd = np.linalg.norm(tov, axis=1) + 1e-6
            u = (tov / dd[:, None]).astype(np.float32)
            ci = np.nonzero(((u * fdir).sum(1) > cone) & (dd < BELIEF_SEE) & (self.hp > 0))[0]
            if not len(ci):
                continue
            fr = self.w.rays_each(eye[ci], u[ci][:, None, :], BELIEF_SEE, mask=self.sight)[:, 0]
            sees = ci[fr * BELIEF_SEE >= dd[ci] - 24]
            if not len(sees):
                continue
            there = up[grp[sees], g]
            resp = float(self.item_def[it][2])
            bt = self.sm_bel[sees, g]
            self.sm_bel[sees, g] = np.where(there, 99.0, np.where(bt >= resp, resp / 2.0, bt))

    def _in_small_items(self, F):
        """the inputs of N_ITEMS (see SM_ITEMS); zeros with it off"""
        pos, rot = F.pos, F.rot
        n = self.n
        out = np.zeros((n, N_ITEMS), np.float32)
        ids, P = self.sm_ids, self.sm_places
        if not True or not ids or self.sm_bel is None or len(self.sm_bel) != n:
            return out
        R = self.route
        ar = np.arange(n)
        where = []                                           # a place's point: its member nearest its middle
        for g_ in P:
            q_ = self.item_pos[[ids[k_] for k_ in g_]]
            where.append(q_[np.linalg.norm(q_ - q_.mean(0), axis=1).argmin()])
        where = np.array(where, np.float32)
        if R is not None and self.sm_g0 is None:
            self.sm_g0 = R.add_goals(where)
        if R is not None:
            node = R.locate(pos)
            off = np.linalg.norm(R.nodes[node] - pos, axis=1) / 320.0
            T = R.T[self.sm_g0:self.sm_g0 + len(P), node] + off[None, :]      # places x players
        else:
            T = np.linalg.norm(where[:, None, :] - pos[None, :, :], axis=2) / 320.0
        order = np.argsort(T, axis=0)[:SM_SLOTS]             # slots x players: nearest first
        there = np.zeros((len(P), n), bool)
        gives = np.zeros((len(P), n), np.float32)
        for p_, g_ in enumerate(P):
            kind, val, resp, cap, _ = self.item_def[ids[g_[0]]]
            up_ = np.stack([self.sm_bel[:, k_] >= float(self.item_def[ids[k_]][2]) for k_ in g_], 0)
            there[p_] = up_.any(0)
            have = self.hp if kind == "hp" else self.armor
            gives[p_] = np.minimum(np.maximum(float(cap) - have, 0.0), float(val) * up_.sum(0)) / 50.0
        kinds = np.array([SM_KINDS[self.item_def[ids[g_[0]]][:2]] for g_ in P])
        if SM_PASS:                                          # (SM_PASS, a counter) by the truth, not by what he knows
            if self.sm_open is None or self.sm_open.shape != (len(P), n):
                self.sm_open, self.sm_took = np.zeros((len(P), n), bool), np.zeros((n, len(P)), bool)
            gsz_ = self._others_arr().shape[1] + 1
            upt_ = self.item_up[ar // gsz_]
            gv_ = np.zeros((len(P), n), np.float32)
            for p_, g_ in enumerate(P):
                kind, val, resp, cap, _ = self.item_def[ids[g_[0]]]
                have = self.hp[:n] if kind == "hp" else self.armor[:n]
                gv_[p_] = np.minimum(np.maximum(float(cap) - have, 0.0), float(val) * upt_[:, [ids[k_] for k_ in g_]].sum(1))
            alive_ = (self.hp[:n] > 0)[None, :]
            new_ = ~self.sm_open & (T < 1.0) & (gv_ > 0) & alive_
            hit_ = (self.sm_open | new_) & self.sm_took.T
            st_ = self.stats["sm_pass"]
            np.add.at(st_, kinds, new_.sum(1))
            np.add.at(st_, 5 + kinds, hit_.sum(1))
            self.sm_open = (self.sm_open | new_) & ~self.sm_took.T & (T < 2.0) & alive_
            self.sm_took[:] = False
        for s_ in range(order.shape[0]):
            b = s_ * SM_F
            if s_ == SM_SLOTS - 1:                           # the last slot holds a place (fewer places on a map: zero)
                out[:, b] = 1.0
                b += 1
            pk = order[s_]
            out[ar, b + kinds[pk]] = 1.0
            ip = where[pk]
            out[:, b + 5:b + 8] = np.clip(rot(ip - pos) / 1000.0, -3, 3)
            t_ = T[pk, ar]
            out[:, b + 8] = np.where(t_ < 1e8, np.minimum(t_ / 10.0, 3.0), 3.0)
            if R is not None:
                nx = R.next[self.sm_g0 + pk, node]
                st = rot(np.where((nx >= 0)[:, None], R.nodes[np.maximum(nx, 0)], ip) - pos)[:, :2]
                out[:, b + 9:b + 11] = st / (np.linalg.norm(st, axis=1, keepdims=True) + 1e-6)
            out[:, b + 11] = there[pk, ar]
            out[:, b + 12] = gives[pk, ar]
        return out

    def _belief_update(self):
        """ITEM_BELIEF: what each player knows about the things he can go for (see ITEM_BELIEF)"""
        self._sm_update()
        if not self.route_item:
            return
        n = self.n
        eye = self._eye(self.state)
        yr_, pr_ = np.radians(self.yaw), np.radians(self.pitch)
        fdir = _stack([np.cos(pr_) * np.cos(yr_), np.cos(pr_) * np.sin(yr_), -np.sin(pr_)], 1)
        gsz = self._others_arr().shape[1] + 1
        grp = np.arange(n) // gsz
        items = np.array(self.route_item)
        up = self.item_up[:, items]                          # (matches, goals): the truth
        self.bel_t = np.minimum(self.bel_t + DT, 99.0).astype(np.float32)
        pos = self.state[:, :3]
        if self.bel_prev is not None and self.bel_prev.shape == up.shape:
            for m, g in zip(*np.nonzero(self.bel_prev & ~up)):     # taken since the last look: who is in earshot knows
                q = np.arange(m * gsz, (m + 1) * gsz)
                near = _norm(pos[q] - self.item_pos[items[g]], axis=1) < self._evt_reach(q)
                near &= self._hear_ok(q, pos=self.item_pos[items[g]])
                self.bel_t[q[near], g] = 0.0
                ip_ = self.item_pos[items[g]]
                took_ = _norm(pos[q] - ip_, axis=1) < 120.0         # (the one who took it)
                kn_ = np.asarray(self.known, np.float32)[q]
                saw_ = np.asarray(self.acquired, bool)[q] & (_norm(kn_ - ip_, axis=1) < 150.0)
                hq_ = q[near & ~took_ & ~saw_]
                if len(hq_):
                    self.bel_t[hq_, g] = self.rng.normal(0, SM_ITEM_SD, len(hq_)).astype(np.float32)
        self.bel_prev = up.copy()
        self.bel_tick += 1
        if self.bel_tick % 4:                                # the look at the items' places: ten times a second
            return
        for g, it in enumerate(items):
            tov = self.item_pos[it][None, :] - eye
            dd = _norm(tov, axis=1) + 1e-6
            u = (tov / dd[:, None]).astype(np.float32)
            ci = np.nonzero(((u * fdir).sum(1) > self.fov()[2][:n]) & (dd < BELIEF_SEE) & (self.hp > 0))[0]
            if not len(ci):
                continue
            fr = self.w.rays_each(eye[ci], u[ci][:, None, :], BELIEF_SEE, mask=self.sight)[:, 0]
            sees = ci[fr * BELIEF_SEE >= dd[ci] - 24]
            if not len(sees):
                continue
            there = up[grp[sees], g]
            resp = float(self.item_def[it][2])
            bt = self.bel_t[sees, g]
            self.bel_t[sees, g] = np.where(there, 99.0, np.where(bt >= resp, resp / 2.0, bt))

    def note_pickup(self, i, k):
        """player i took the mega health (k = 0) or the red armor (k = 1): he knows, and so do those in earshot"""
        s = self.state
        self.it_t[i, k] = 0.0
        for j in self._mates(i):
            if _norm(s[j, :3] - s[i, :3]) < self._evt_reach(j) and self._hear1(j, i):     # (HEAR_QL: where the game sends it)
                self.it_t[j, k] = 0.0
                if True and not self._sees(j, i):
                    self.it_t[j, k] = float(self.rng.normal(0, SM_ITEM_SD))   # (SENSE_MINOR) heard, not seen: a little off
                self.e_got[j, self._slot(i), k] = 1.0

    def note_death(self, v, killer):
        """player v died: his killer knows, and those in earshot"""
        s = self.state
        for j in self._mates(v):
            self.e_life[j, self._slot(v)] = 0.0
            self.e_got[j, self._slot(v)] = 0.0
            self._v02_void(j, v)
            self._es_set(j, self._slot(v), spawn=True)
            self.es_dmg[j, self._slot(v)] = 0.0

    def note_hit(self, v, dmg):
        """player v took dmg from an enemy: the flinch (used by the game-server plugin; step() does the same itself)"""
        add = min(FLINCH_MAX, FLINCH_PER_DMG * float(dmg))
        self.flinch[v] = min(FLINCH_MAX, float(self.flinch[v]) + add)

    def note_respawn(self, k, who=None):
        """item k came back: the players (who, or every member of the item's match) within earshot hear it"""
        kind, val, resp, cap, lab = self.item_def[k]
        cat = 0 if lab == "MH" else 1 if lab == "RA" else 2 if kind == "wp" else 3
        idx = np.arange(self.n) if who is None else np.asarray(who)
        near = _norm(self.state[idx, :3] - self.item_pos[k][None, :], axis=1) < HEAR_EVT
        near &= self._hear_ok(idx, pos=self.item_pos[k])
        self.resp_t[idx[near], cat] = 0.0

    def note_shots(self, src):
        """players src fired this frame: the opponent notes it if he has the shooter in view (after the noticing
        delay) or is within earshot; a bullet, rail or lightning line that he can see is remembered as a trail"""
        src = np.asarray(src)
        if not len(src):
            return
        s = self.state
        lis = self.others[src].reshape(-1)                  # every other member of the shooter's group
        src = np.repeat(src, self.G - 1)
        k_ = np.repeat(self.kind, self.G)[lis]
        alone = k_ == MOVE
        d = _norm(s[src, :3] - s[lis, :3], axis=1)
        d = np.where(self._hear_ok(lis, src), d, 1e9)     # (HEAR_QL: heard where the game sends it)
        acq_p = self.acquired[lis]
        seen = acq_p & ~alone
        ok = (seen | (d < self._evt_reach(lis))) & ~alone & (self.hp[lis] > 0)
        self.shot_src[lis[ok]] = src[ok]
        self.shot_t[lis[ok]] = 0.0
        self.shot_w[lis[ok]] = self.weapon[src[ok]]
        self.shot_seen[lis[ok]] = seen[ok]
        # the line of a hitscan shot (not rockets, grenades, plasma: those are projectiles he sees anyway)
        hit = np.isin(self.weapon[src], (RG, LG)) & ~alone & (self.hp[lis] > 0)
        if hit.any():
            sh, li, acq_h = src[hit], lis[hit], acq_p[hit]
            eye = self._eye(s)
            yr, pr = np.radians(self.yaw[sh]), np.radians(self.pitch[sh])
            dv = _stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1)
            reach = np.where(self.weapon[sh] == LG, 768.0, 4000.0)
            along = _clip(((eye[li] - eye[sh]) * dv).sum(1), 0.0, reach)
            near = eye[sh] + dv * along[:, None]
            to = near - eye[li]
            dn = _norm(to, axis=1) + 1e-6
            yl, pl = np.radians(self.yaw[li]), np.radians(self.pitch[li])
            fl = _stack([np.cos(pl) * np.cos(yl), np.cos(pl) * np.sin(yl), -np.sin(pl)], 1)
            vis = (acq_h | ((to * fl).sum(1) / dn > self.fov()[2][li])) & (dn < 2000.0)
            for k in np.nonzero(vis)[0]:
                if acq_h[k] or self.w.trace(eye[li[k]], near[k].astype(np.float32), mask=self.sight)["fraction"] >= 0.999:
                    self.trail_t[li[k]] = 0.0
                    self.trail_p[li[k]] = near[k]
                    if TRAIL_RELOAD >= 0.5 and self.hp[li[k]] > 0:
                        self.shot_t[li[k]] = 0.0
                        self.shot_w[li[k]] = int(self.weapon[sh[k]])
                        self.shot_seen[li[k]] = True

    def _hear(self, cat, src, kind=None):
        """players src made a sound of category cat: their opponents hear it within HEAR_EVT (rough position)"""
        src = np.asarray(src)
        if not len(src):
            return
        s = self.state
        lis = self.others[src].reshape(-1)
        src = np.repeat(src, self.G - 1)
        if kind is not None and np.ndim(kind):
            kind = np.repeat(np.asarray(kind), self.G - 1)
        k_ = np.repeat(self.kind, self.G)[src]
        ok = (_norm(s[src, :3] - s[lis, :3], axis=1) < HEAR_EVT) & (k_ != MOVE)
        ok &= self._hear_ok(lis, src)
        ok &= self.rsp_wait[src] <= 0
        ok &= _norm(s[src, :3] - s[lis, :3], axis=1) < self._evt_reach(lis)
        src, lis = src[ok], lis[ok]
        if not len(src):
            return
        self.snd_t[lis, cat] = 0.0
        self.snd_pos[lis, cat] = s[src, :3] + self.rng.normal(0, 60, (len(src), 3)).astype(np.float32) * \
            np.array([1, 1, 0.3], np.float32)
        if kind is not None:
            self.snd_kind[lis] = np.asarray(kind)[ok] if np.ndim(kind) else kind
        self.v02_ht[lis, self._slot(src)] = 0.0              # (his belief of the enemy: when and about where he last heard that player)
        self.v02_hp[lis, self._slot(src)] = self.snd_pos[lis, cat]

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

    def _in_dodge(self, F):
        """(2.0d, DODGE_IN) the inputs of N_DG (see there). Keeps its own history of every player's facing and place (beside
        opp_hist and as long, as sm_hist), the crossing of the last DG_BACK seconds and the fading sums; a random stream of its
        own (the simulator's is not touched). Called once a frame by observe()"""
        pos, vel, known, opp_vel, visible, seen_t, opp, rf_, pick = F.pos, F.vel, F.known, F.opp_vel, F.visible, F.seen_t, F.opp, F.rf, F.pick
        n = self.n
        out = np.zeros((n, N_DG), np.float32)
        g = self.dg_st
        nb_ = max(1, int(round(DG_BACK / DT)))
        if g is None or len(g["face"]) != n:
            g = self.dg_st = dict(hist=[], face=np.zeros((n, 2), np.float32), cross=[], hs=np.zeros(n, np.float32),
                                  hl=np.zeros(n, np.float32), lgn=np.zeros(n, np.float32), lgh=np.zeros(n, np.float32),
                                  rng=np.random.default_rng(int(self.rng.bit_generator.state["state"]["state"] % (2 ** 63))
                                                            if "state" in self.rng.bit_generator.state.get("state", {}) else 0))
        ar = np.arange(n)
        o_ = np.asarray(opp, np.int64).reshape(-1)[:n]
        # the enemy's facing and place at the sighting his other inputs are read from
        g["hist"].append((self.yaw[:n].astype(np.float32).copy(), self.pitch[:n].astype(np.float32).copy(),
                          self.state[:n, :3].astype(np.float32).copy()))
        L_ = max(1, len(self.opp_hist))
        while len(g["hist"]) > L_:
            g["hist"].pop(0)
        while len(g["hist"]) < L_:
            g["hist"].insert(0, g["hist"][0])
        pk = np.asarray(pick, np.int64) if pick is not None else np.broadcast_to(np.maximum(0, L_ - 1 - np.asarray(rf_, np.int64)), (n,))
        pk = np.clip(pk, 0, L_ - 1)
        H = [np.stack([h_[k_] for h_ in g["hist"]]) for k_ in range(3)]
        rho = math.exp(-DT / max(SM_FACE_TAU, 1e-3))
        g["face"] = (rho * g["face"] + math.sqrt(1.0 - rho * rho) * SM_FACE_DEG * g["rng"].normal(0, 1, (n, 2))).astype(np.float32)
        beam = np.asarray(getattr(self, "dg_fire", np.zeros(n, bool)), bool)[:n][o_]
        beam = self._evd("dg_beam", beam)
        err = np.where(beam[:, None], 0.0, g["face"])
        ey_ = np.radians(H[0][pk, o_] + err[:, 0])
        ep_ = np.radians(H[1][pk, o_] + err[:, 1])
        epos = H[2][pk, o_]
        ey_ = np.radians(np.where(beam, H[0][pk, o_], self._sm_e["yaw"]))      # his facing as the facing input does (the beam: exact)
        epos = np.asarray(known, np.float32)[:n]
        eeye = epos + np.array([0, 0, VIEW_H], np.float32)
        fd = np.stack([np.cos(ep_) * np.cos(ey_), np.cos(ep_) * np.sin(ey_), -np.sin(ep_)], 1)
        me = pos[:n] + np.array([0, 0, 4.0], np.float32)
        r = me - eeye
        rh = np.hypot(r[:, 0], r[:, 1]) + 1e-6
        u = np.stack([-r[:, 1] / rh, r[:, 0] / rh], 1)        # around the enemy, + counter-clockwise
        t = (r * fd).sum(1)
        miss = eeye + fd * np.maximum(t, 0.0)[:, None] - me
        lr = np.where(t > 0, (miss[:, :2] * u).sum(1) / 100.0, 3.0 * np.sign((fd[:, :2] * u).sum(1) + 1e-9))
        ud = np.where(t > 0, miss[:, 2] / 100.0, 0.0)
        live = (self.hp[:n] > 0) & (self.hp[o_] > 0)
        live = (self.hp[:n] > 0) & self._evd("dg_alive", self.hp[o_] > 0)
        vis = np.asarray(visible, bool)[:n] & live
        out[:, 0] = np.clip(lr, -3, 3) * vis
        out[:, 1] = np.clip(ud, -3, 3) * vis
        # his crossing of the enemy's line of fire, from where he believes the enemy is
        rk = pos[:n] - np.asarray(known, np.float32)[:n]
        rkh2 = rk[:, 0] ** 2 + rk[:, 1] ** 2 + 1.0
        rv = vel[:n] - np.asarray(opp_vel, np.float32)[:n] * vis[:, None]
        cr = np.degrees((rk[:, 0] * rv[:, 1] - rk[:, 1] * rv[:, 0]) / rkh2) / 100.0
        sens = live & (np.asarray(seen_t)[:n] < 5)
        cr = np.where(sens, cr, 0.0).astype(np.float32)
        g["cross"].append(cr)
        while len(g["cross"]) > nb_ + 1:
            g["cross"].pop(0)
        out[:, 2] = np.clip(cr, -3, 3)
        out[:, 3] = np.clip(cr - g["cross"][0], -3, 3) * sens
        # what he feels: damage taken (this frame's, as fb has it) and the enemy's lightning ticks he perceived
        tk_ = np.asarray(self.fb[:n, 1], np.float32) * 100.0
        g["hs"] = (g["hs"] * math.exp(-DT / DG_TAU_S) + tk_).astype(np.float32)
        g["hl"] = (g["hl"] * math.exp(-DT / DG_TAU_L) + tk_).astype(np.float32)
        hit_ = np.asarray(getattr(self, "dg_lghit", np.zeros(n)), np.float32)[:n]
        shot_ = np.asarray(getattr(self, "dg_fire_lg", np.zeros(n, bool)), bool)[:n][o_]
        seen_ = (shot_ & np.asarray(visible, bool)[:n]) | (hit_ > 0)
        g["lgn"] = (g["lgn"] * math.exp(-DT / DG_TAU_LG) + np.maximum(seen_.astype(np.float32), hit_)).astype(np.float32)
        g["lgh"] = (g["lgh"] * math.exp(-DT / DG_TAU_LG) + hit_).astype(np.float32)
        out[:, 4] = np.where(g["hs"] >= 0.5, np.minimum(g["hs"] / 50.0, 2.0), 0.0)      # (a sum under half a point reads none)
        out[:, 5] = np.where(g["hl"] >= 0.5, np.minimum(g["hl"] / 200.0, 2.0), 0.0)
        out[:, 6] = np.where(g["lgn"] >= 0.5, np.minimum(g["lgh"] / np.maximum(g["lgn"], 1e-6), 1.0), 0.0)
        out[:, 4:7] = self._evd("dg_felt", out[:, 4:7])
        # (the beams and hits are this frame's: spent once read, so an observe() without a step reads none)
        self.dg_fire = np.zeros(n, bool)
        self.dg_fire_lg = np.zeros(n, bool)
        self.dg_lghit = np.zeros(n, np.float32)
        return out

    def _sm_note(self, opp, rf_, pick):
        """(SENSE_MINOR) keeps every player's facing, crouch, air and weapon a frame (sm_hist, beside opp_hist and as long)
        and reads the enemy's at the sighting his place is read from (opp_hist's pick: pick, else rf_ frames back), and his
        place then (for the facing input); his facing with a drifting error (sm_face). -> self._sm_e, per player. Called once a frame by observe()"""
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
        self.sm_face = (rho * self.sm_face + math.sqrt(1.0 - rho * rho) * SM_FACE_DEG * self.rng.normal(0, 1, n)).astype(np.float32)
        o_ = np.asarray(opp, np.int64)
        H = [_hist_pick(self.sm_hist, k_, pk, o_) for k_ in range(5)]     # (each entry read where it is: _hist_pick)
        self._sm_e = dict(yaw=H[0] + self.sm_face, duck=H[1], air=H[2], weapon=H[3], pos=H[4])

    def _proj(self, F):
        """the enemy projectiles he sees (PROJ_SEE): inside his view cone, within PROJ_FAR, the line from his eyes clear.
        -> the old inputs for the nearest two (place, speed, kind), and the projectiles group's part: the same for the next four, then
        for all six a grenade's fuse left, the seconds to its closest pass, that distance in splash radii"""
        pos, eye, fdir, rot, vel = F.pos, F.eye, F.fdir, F.rot, F.vel
        n, S6 = len(pos), N_PROJ + N_PROJ_MORE
        oth = self._others_arr()
        P, V = self.rp[oth].reshape(n, -1, 3), self.rv[oth].reshape(n, -1, 3)
        A, W, G = self.ra[oth].reshape(n, -1), self.rw[oth].reshape(n, -1), self.rage[oth].reshape(n, -1)
        to = P - eye[:, None, :]
        dist = _norm(to, axis=2) + 1e-6
        see = A & (dist < PROJ_FAR) & ((to * fdir[:, None, :]).sum(2) / dist > self.fov()[2][:, None])
        ii, kk = np.nonzero(see)
        if len(ii):
            clear = (self.w.lines(eye[ii], P[ii, kk]) if self.sight is None else self.w.lines(eye[ii], P[ii, kk], mask=self.sight)) >= 0.999
            see[ii[~clear], kk[~clear]] = False
        P, V, G, see = self._proj_fix(P, V, A, G, see)
        to = P - eye[:, None, :]
        dist = _norm(to, axis=2) + 1e-6
        d = np.where(see, dist, 1e9)
        base, more = np.zeros((n, S6, 9), np.float32), np.zeros((n, S6, 3), np.float32)
        if not (d < 1e8).any():                              # (the frame budget, 2026-10-29) none in sight: every row below is
            return base[:, :N_PROJ].reshape(n, -1), np.concatenate([base[:, N_PROJ:].reshape(n, -1), more.reshape(n, -1)], 1)  # times ok = 0
        order = np.argsort(d, axis=1)[:, :S6]
        ar = np.arange(n)
        global _PROJ_RAD
        if _PROJ_RAD is None:
            _PROJ_RAD = np.ones(NW, np.float32)
            _PROJ_RAD[RL], _PROJ_RAD[GL], _PROJ_RAD[PG] = P_RADIUS[RL], P_RADIUS[GL], P_RADIUS[PG]
            _PROJ_RAD.flags.writeable = False
        rad = _PROJ_RAD
        for j in range(order.shape[1]):
            idx = order[:, j]
            ok = d[ar, idx] < 1e8
            p_, v_, w_ = P[ar, idx], V[ar, idx], W[ar, idx]
            base[:, j, 0:3] = rot(p_ - pos) / 1000.0 * ok[:, None]
            base[:, j, 3:6] = rot(v_) / 1000.0 * ok[:, None]
            base[:, j, 6], base[:, j, 7], base[:, j, 8] = ok & (w_ == RL), ok & (w_ == GL), ok & (w_ == PG)
            rel, rv_ = p_ - pos, v_ - vel                    # (as if both kept their speed: a grenade's bounce is not foreseen)
            t_ = _clip(-(rel * rv_).sum(1) / np.maximum((rv_ * rv_).sum(1), 1.0), 0.0, 2.0)
            near = _norm(rel + rv_ * t_[:, None], axis=1)
            more[:, j, 0] = np.where(w_ == GL, _clip((P_FUSE[GL] - G[ar, idx]) / P_FUSE[GL], 0.0, 1.0), 0.0) * ok
            more[:, j, 1] = t_ / 2.0 * ok
            more[:, j, 2] = _clip(near / rad[w_], 0.0, 3.0) / 3.0 * ok
        return base[:, :N_PROJ].reshape(n, -1), np.concatenate([base[:, N_PROJ:].reshape(n, -1), more.reshape(n, -1)], 1)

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
        self._pf_last = see
        return P0, V0, np.where(Y0, G0, 99.0).astype(np.float32), see

    def proj_clear(self, seats=None):
        """(PROJ_FIX) nothing followed: a plugin calls it where it clears opp_hist (a new life)"""
        if getattr(self, "pf_run", None) is None:
            return
        s_ = slice(None) if seats is None else seats
        self.pf_run[s_] = 0
        for h_ in self.pf_hist:
            h_[4][s_] = False

    def _v02_init(self, bsp):
        """the memory and the map tables of the inputs of his belief of the enemy"""
        n = self.n
        ng_ = self._others_arr().shape[1] + 1
        self.v02_left = None                                # a game server sets it: the share of the game's time left
        self.v02_loud = np.zeros(n, np.float32)             # how loud he has been (0 to 1; see V02_LOUD_T)
        self.v02_by = np.full(n, 99.0, np.float32)          # seconds since he made a noise with an enemy believed in earshot
        self.v02_bt = np.full((n, ng_), 99.0, np.float32)   # per other player (by his place in the group, as e_got): seconds since
        #   he last saw or heard him in this round and that player's life as he knows it (99: nothing believed)
        self.v02_ht = np.full((n, ng_), 99.0, np.float32)   # ... seconds since he last heard him,
        self.v02_hp = np.zeros((n, ng_, 3), np.float32)     # ... and about where
        self.v02_pk = np.zeros((n, ng_, 3), np.float32)     # ... his pickups heard or seen this life: mega, red, yellow or green armor
        self.v02_took = np.full((n, self.nI), 99.0, np.float32)     # per item: seconds since this player took it (99: not in this round)
        self.v02_tick = 0
        self.v02_q = []                                     # the last frames' sightings: they reach these inputs a reaction time late
        self.v02_slots = [(np.asarray(ids_, np.int64), 0) for ids_ in self.slot_items] + [(np.asarray(ids_, np.int64), r_) for ids_, r_ in self.xslots]
        R = self.route
        zs_ = R.nodes[~R.dead][:, 2] if R is not None else self.spots[:, 2] if self.spots is not None else np.zeros(0, np.float32)
        self.v02_zs = np.sort(np.asarray(zs_, np.float32))  # the heights of the map's standing places
        self.v02_ways = R.ways() if R is not None else None     # seconds of way between any two points (RouteField.ways)
        here_ = os.path.join(_paths.SIM, "pro_places")
        name = os.path.splitext(os.path.basename(bsp))[0].lower()
        self.v02_cell = None                                # the pros' numbers by cell: size, lowest cell, cells a side, cell -> row, rows
        f_ = os.path.join(here_, name + "_cells.json")
        if os.path.exists(f_):
            with open(f_, encoding="utf-8") as fh_:
                pc_ = json.load(fh_)
            cl_ = [c_ for c_ in (pc_.get("cells") or []) if c_.get("outcome_over_expected") is not None]
            if cl_:
                ci_ = np.array([c_["cell"] for c_ in cl_], np.int64).reshape(-1, 3)
                lo_ = ci_.min(0)
                dims_ = ci_.max(0) - lo_ + 1
                idx_ = np.zeros(tuple(int(x_) for x_ in dims_), np.int32)
                rows_ = np.zeros((len(cl_) + 1, 7), np.float32)
                top_ = math.log1p(max(float(c_.get("sightings", 0.0)) for c_ in cl_)) or 1.0
                for k_, c_ in enumerate(cl_):
                    ws_ = c_.get("weapon_shares") or {}
                    rows_[k_ + 1] = (min(1.0, max(-1.0, float(c_["outcome_over_expected"]) / 0.3)), math.log1p(float(c_.get("sightings", 0.0))) / top_,
                                     float(ws_.get("rockets", 0.0)) / 100.0, float(ws_.get("rail", 0.0)) / 100.0, float(ws_.get("lightning", 0.0)) / 100.0,
                                     min(1.0, float(c_.get("push_share", 0.0) or 0.0) / 50.0), 1.0)
                    idx_[tuple(int(x_) for x_ in ci_[k_] - lo_)] = k_ + 1
                self.v02_cell = (np.array(pc_["cell"], np.float32), lo_, dims_, idx_, rows_)
        self.pf_map = name                                  # (PREFIRE: its lists of places a weapon are read at the first use)
        self.v02_pp = np.zeros((0, 3), np.float32)          # the pros' places: where,
        self.v02_pf = np.zeros((0, 4), np.float32)          # ... the share of their blind shots, met, hit, how standing there fares
        f_ = os.path.join(here_, name + ".json")
        if os.path.exists(f_):
            with open(f_, encoding="utf-8") as fh_:
                pl_ = json.load(fh_).get("places") or []
            if pl_:
                self.v02_pp = np.array([p_["pos"] for p_ in pl_], np.float32).reshape(-1, 3)
                self.v02_pf = np.array([[min(1.0, float(p_.get("share", 0.0) or 0.0) / 15.0), min(1.0, float(p_.get("met_share", 0.0) or 0.0) / 100.0),
                                         min(1.0, float(p_.get("hit_share", 0.0) or 0.0) / 100.0),
                                         min(1.0, max(-1.0, float((p_.get("standing_there") or {}).get("outcome_over_expected", 0.0) or 0.0) / 0.3))]
                                        for p_ in pl_], np.float32)
        self.v02_see = np.zeros((n, len(self.v02_pp)), bool)    # per player and place: the line from his eyes was clear at the last look

    def _v02_others(self):
        """per other player of his group (the columns of _others_arr): seconds since seen or heard, noticed in view, his
        last known place"""
        s2_ = getattr(self, "seen2", None)
        if s2_ is None:
            return self.seen_t[:, None], self.acquired[:, None], self.known[:, None, :]
        return s2_, self.acq2, self.known2

    def _v02_round(self, done):
        """a new round for these players: nothing is believed, nothing was taken (his belief of the enemy)"""
        self.v02_bt[done], self.v02_ht[done], self.v02_pk[done], self.v02_took[done] = 99.0, 99.0, 0.0, 99.0
        self.v02_loud[done], self.v02_by[done], self.v02_see[done] = 0.0, 99.0, False
        for q_ in self.v02_q:                                # (the sightings of the round before, still on their way)
            q_[0][done] = False
        self._es_set(done, slice(None), spawn=True)

    # ---- B-257: the enemy's stack, believed (see EN_STACK)
    def _es_init(self):
        """the belief's state: per player and other player of his group (by his place in the group, as v02_bt): expected
        health and armor, their variances, seconds since pinned; and the damage he has dealt each, not yet taken off"""
        n = self.n
        ng_ = self._others_arr().shape[1] + 1
        self.es_h = np.full((n, ng_), SPAWN_HP, np.float32)
        self.es_a = np.zeros((n, ng_), np.float32)
        self.es_vh = np.zeros((n, ng_), np.float32)
        self.es_va = np.zeros((n, ng_), np.float32)
        self.es_pin = np.zeros((n, ng_), np.float32)
        self.es_dmg = np.zeros((n, ng_), np.float32)        # the damage he dealt each since the last frame of the belief

    def _es_set(self, rows, cols, spawn=True):
        """rows' belief of cols: a known spawn (spawn=True) or nothing known (the unseen enemy's average and spread)"""
        if spawn:
            self.es_h[rows, cols], self.es_a[rows, cols], self.es_vh[rows, cols], self.es_va[rows, cols] = SPAWN_HP, 0.0, 0.0, 0.0
            self.es_pin[rows, cols] = 0.0
        else:
            self.es_h[rows, cols], self.es_a[rows, cols] = ES_MU_H, ES_MU_A
            self.es_vh[rows, cols], self.es_va[rows, cols] = ES_SD_H ** 2, ES_SD_A ** 2
            self.es_pin[rows, cols] = 99.0

    def note_dealt(self, i, v, dmg):
        """(EN_STACK) player i hit player v (another of his group, alive after the hit) for dmg points (health and armor
        together, before the armor's share): his belief of v's stack loses it at the next frame of the belief. step()
        does it for the hits of each frame; a game server's plugin calls it with the game's count of what he dealt."""
        if True and dmg > 0:
            self.es_dmg[i, self._slot(v)] += float(dmg)

    def _es_take(self, j, k, kind, val, cap):
        """player j saw or heard player k (by place in the group) take a health or armor item of value val to cap"""
        if kind == "hp":
            h, v = float(self.es_h[j, k]), float(self.es_vh[j, k])
            if cap <= 100:                                   # (+25 and +50: taken only under 100, so he was under 100)
                h = min(h, 99.0)
            sd = math.sqrt(max(v, 1.0))
            f = min(1.0, max(0.0, (cap - (h + val)) / (2.0 * sd) + 0.5))      # (the share of the belief the cap does not cut)
            self.es_h[j, k], self.es_vh[j, k] = min(float(cap), h + val), v * f
        else:
            a, v = float(self.es_a[j, k]), float(self.es_va[j, k])
            sd = math.sqrt(max(v, 1.0))
            f = min(1.0, max(0.0, (cap - (a + val)) / (2.0 * sd) + 0.5))
            self.es_a[j, k], self.es_va[j, k] = min(float(cap), a + val), v * f

    def _es_update(self):
        """a frame of the belief (observe() calls it; a game server's plugin on a frame without observe()): the damage he
        dealt, a pain sound heard, the tick above 100, the drift while unseen, the clocks"""
        n = self.n
        ar = np.arange(n)
        oth = self._others_arr()
        sl = self._slot(oth)                                 # (players, others): their places in the group
        ar2 = ar[:, None]
        # the damage he dealt: off the armor's share while it lasts (as _damage), the rest off the health (never below 1:
        # the blow that kills is not counted, note_dealt)
        d = self.es_dmg
        if (d > 0).any():
            save = np.minimum(self.es_a, np.ceil(ARMOR_ABSORB * d))
            self.es_a = (self.es_a - save).astype(np.float32)
            self.es_h = np.maximum(self.es_h - (d - save), 1.0).astype(np.float32)
        self.es_dmg = np.zeros_like(self.es_h)
        # a pain sound heard on this frame pins the health into its band
        pt_ = getattr(self, "pain_t", None)
        if pt_ is not None:
            fresh = np.nonzero(pt_[:n] < 0.5 * DT)[0]
            if len(fresh):
                src_ = getattr(self, "pain_src", None)
                who_ = oth[fresh, 0] if src_ is None else np.where(src_[fresh] >= 0, src_[fresh], oth[fresh, 0])
                k_ = self._slot(who_)
                b_ = self.pain_b[fresh]
                h_, v_ = self.es_h[fresh, k_], self.es_vh[fresh, k_]
                lo_ = np.where(b_ == 0, 1.0, 25.0 * b_).astype(np.float32)
                hi_ = np.where(b_ >= 3, 1e9, 25.0 * b_ + 24.0).astype(np.float32)
                inb = (h_ >= lo_) & (h_ <= hi_)
                low = b_ < 3
                self.es_h[fresh, k_] = np.where(low & ~inb, 0.5 * (lo_ + np.minimum(hi_, 99.0)), np.where(~low & ~inb, 87.5, h_))
                self.es_vh[fresh, k_] = np.where(low, np.where(inb, np.minimum(v_, ES_BAND_VAR), ES_BAND_VAR),
                                                 np.where(inb, v_, np.maximum(v_, ES_BAND_VAR)))
                self.es_pin[fresh, k_] = np.where(low, 0.0, self.es_pin[fresh, k_])
        # health and armor over 100 tick down a point a second
        self.es_h = np.where(self.es_h > 100.0, np.maximum(100.0, self.es_h - DT), self.es_h).astype(np.float32)
        self.es_a = np.where(self.es_a > 100.0, np.maximum(100.0, self.es_a - DT), self.es_a).astype(np.float32)
        # unseen: toward the unseen enemy's average, the spread toward its spread
        acq_ = np.zeros(self.es_h.shape, bool)
        acq_[ar2, sl] = np.asarray(self._v02_others()[1], bool)
        k_ = (DT / ES_TAU) * ~acq_
        self.es_h = (self.es_h + k_ * (ES_MU_H - self.es_h)).astype(np.float32)
        self.es_a = (self.es_a + k_ * (ES_MU_A - self.es_a)).astype(np.float32)
        self.es_vh = (self.es_vh + 2.0 * k_ * (ES_SD_H ** 2 - self.es_vh)).astype(np.float32)
        self.es_va = (self.es_va + 2.0 * k_ * (ES_SD_A ** 2 - self.es_va)).astype(np.float32)
        self.es_pin = np.minimum(self.es_pin + DT, 99.0).astype(np.float32)

    def _in_enemy_stack(self, F):
        """the inputs of N_ES (see EN_STACK), about the enemy opp of each player (in a group: the one he attends to)"""
        opp = F.opp
        n = self.n
        out = np.zeros((n, N_ES), np.float32)
        self._es_update()
        ar = np.arange(n)
        so = self._slot(opp)
        out[:, 0] = np.minimum(self.es_pin[ar, so], 30.0) / 30.0
        grp = ar // (self._others_arr().shape[1] + 1)
        out[self.kind[grp] == MOVE] = 0.0                    # (no enemy about)
        out = self._evd("es", out)
        return out

    def note_hunt(self, valid):
        """HUNT (and FIGHT_TARGET): the enemy as his target is reached when he is in view, given up where nothing is
        believed of him any more (valid: his intention has a route goal). step() calls it; a game server's plugin from
        intent_release()"""
        en_ = self.intent == EN_INTENT
        vis_ = np.asarray(self.visible, bool)[:len(en_)]
        vis_ = vis_ & (np.asarray(self.cmb_k)[:len(en_)] != 3)
        self.intent_done = self.intent_done | (en_ & vis_)
        self.intent_arr = self.intent_arr | (en_ & vis_)      # (1.7a) arrived, not ended: the keep choice may keep the hunt
        self.intent_gone = self.intent_gone | (en_ & ~np.asarray(valid, bool))
        return en_, vis_

    def _v02_void(self, j, v):
        """player j knows that player v died: where he believed him, and where he heard him, is void (his belief of the enemy)"""
        self.v02_bt[j, self._slot(v)] = self.v02_ht[j, self._slot(v)] = 99.0
        for q_ in self.v02_q:
            q_[0][j, (self._slot(v) - self._slot(j)) % (q_[0].shape[1] + 1) - 1] = False

    def note_noise(self, shot, hop, steps):
        """the noise each player made this frame, by the events hear() is called with: a shot with anything but the
        gauntlet, a jump or a landing, a frame of running steps (his belief of the enemy: how loud he has been; that he made a noise with
        an enemy believed in earshot). A game server's plugin calls it beside hear()."""
        up_ = self.hp > 0
        add_ = (np.asarray(steps, np.float32) + V02_LOUD_EVT * (np.asarray(shot, np.float32) + np.asarray(hop, np.float32))) * up_
        self.v02_loud = np.minimum(1.0, self.v02_loud + (DT / V02_LOUD_T) * add_).astype(np.float32)
        oth_ = self._others_arr()
        kn_ = self._v02_others()[2]
        near_ = ((self.v02_bt[np.arange(self.n)[:, None], self._slot(oth_)] < V02_BY_KNOWN)
                 & (_norm(kn_ - self.state[:, None, :3], axis=2) < EAR_RANGE)).any(1)
        self.v02_by = np.where((np.asarray(shot, bool) | np.asarray(hop, bool) | np.asarray(steps, bool)) & near_ & up_, 0.0, self.v02_by).astype(np.float32)

    def note_take(self, i, it):
        """player i took item it: he knows when (his belief of the enemy: since he last took it); a mega, a red, a yellow or a green armor is
        counted by every other player who hears it (as the pickup sound: HEAR_EVT) or has him in view. A game server's
        plugin calls it at every pickup."""
        self.v02_took[i, it] = 0.0
        lab = self.item_def[it][4]
        if True and self.item_def[it][0] in ("hp", "ar") and int(self.kind[self._match_of(i)]) != MOVE:
            kd_, val_, _, cap_, _ = self.item_def[it]        # (B-257) every health and armor pickup heard or seen: the belief of his stack
            a2_ = getattr(self, "acq2", None)
            for j in self._mates(i):
                sees = bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(i) - self._slot(j)) % (a2_.shape[1] + 1) - 1])
                if sees or (_norm(self.state[j, :3] - self.state[i, :3]) < self._evt_reach(j) and self._hear1(j, i)):
                    self._es_take(j, self._slot(i), kd_, float(val_), float(cap_))
        k = 0 if lab == "MH" else 1 if lab == "RA" else 2 if lab in ("YA", "GA") else -1
        if k < 0 or int(self.kind[self._match_of(i)]) == MOVE:     # (alone on the map: nobody else is about)
            return
        s = self.state
        a2_ = getattr(self, "acq2", None)
        for j in self._mates(i):
            sees = bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(i) - self._slot(j)) % (a2_.shape[1] + 1) - 1])
            if sees or (_norm(s[j, :3] - s[i, :3]) < self._evt_reach(j) and self._hear1(j, i)):
                self.v02_pk[j, self._slot(i), k] += 1.0

    def _v02_clear(self, a, b):
        """is the line a -> b clear, for many pairs, as the eye sees (the sight mask); b may lie V02_SEE_TOL deep in a wall"""
        dd = _norm(b - a, axis=1)
        if self.new_lib:
            fr = self.w.lines(a, b) if self.sight is None else self.w.lines(a, b, mask=self.sight)
        else:
            u_ = ((b - a) / np.maximum(dd, 1e-6)[:, None]).astype(np.float32)
            fr = self.w.rays_each(a, u_[:, None, :], 4096.0)[:, 0] * 4096.0 / np.maximum(dd, 1e-6)
        return fr * dd >= dd - V02_SEE_TOL

    def note_holds(self):
        """TARGETS: who stands at the holding place that is his intention: it is reached (he may choose anew at every
        reading; it stays his target while he chooses it). step() calls it; a game server's plugin must, every frame.
        Returns who stands at his place, and who reached it on this frame."""
        at = self._hold_at(np.arange(self.n), self.intent)
        new = at & ~self.intent_done
        self.intent_done = self.intent_done | at
        self.intent_arr = self.intent_arr | at                # (1.7a) arrived, not ended: the keep choice may hold the place
        return at, new

    def _setup_sight_rays_and_cells(self, su):
        """The directions of his sight rays (the view grids, the rays above him, the long level rays), the map's bounds and its
        cells' table (the map reader), the clocks of the item-respawn sounds.
        Reads from the set-up's record: bsp, nav
        Sets on the game: cell_n, cell_table, cell_zmid, hi, lo, long_dirs, resp_t, up_dirs, view_grid, view_grid_24h"""
        bsp, nav = su.bsp, su.nav
        va, vp = np.radians([-40, -20, 0, 20, 40]), np.radians([-25, 0, 25])
        self.view_grid = np.array([(y, q) for q in vp for y in va], np.float32)        # yaw, pitch offsets
        va24 = [-40, -28, -20, -9, 0, 9, 20, 28, 40]
        vp24 = [-25, -11, 0, 11, 25]
        self.view_grid_24h = np.radians([(y, q) for q in vp24 for y in va24
                                         if not (q in (-25, 0, 25) and y in (-40, -20, 0, 20, 40))]).astype(np.float32)
        self.up_dirs = np.array([[0, 0, 1.0]] + [[math.cos(t) * 0.7071, math.sin(t) * 0.7071, 0.7071]
                                                 for t in np.radians([0])], np.float32)     # straight up; up and ahead
        la = np.linspace(0, 2 * np.pi, 8, endpoint=False)[[0, 1, 7]]     # the long rays in his field of view: ahead, 45 deg each side
        self.long_dirs = _stack([np.cos(la), np.sin(la)], 1).astype(np.float32)
        self.lo, self.hi = [np.asarray(v, np.float32) for v in self.w.bounds()]
        self.cell_n = np.maximum(1, np.ceil((self.hi[:2] - self.lo[:2]) / CELL_SIZE)).astype(np.int64)   # map cells (the group "map reader")
        self.cell_zmid = float(self.lo[2] + self.hi[2]) / 2.0
        self.cell_table = None                              # the map reader's 16 numbers per cell (the group "map reader")
        if nav:
            ct_ = os.path.join(os.path.dirname(nav), "cells_{}.npy".format(os.path.splitext(os.path.basename(bsp))[0]))
            if os.path.exists(ct_):
                self.cell_table = np.load(ct_).astype(np.float32)
        self.resp_t = np.full(self.n, 99.0, np.float32)[:, None].repeat(4, 1)   # seconds since an item respawn was heard: mega, red, weapon, small

    def _setup_senses_and_memory(self, su):
        """The error on his sight of the enemy and his flinch; what he knows of the items and of the enemy (taken, deaths); his
        life's clocks; the mouse pad; his hearing's state; the share of random stacks and spawns near a big item.
        Reads from the set-up's record: group, n_matches
        Hands on: seats2
        Sets on the game: _air_land_f, bearing, bearing_ok, bel_prev, bel_t, bel_tick, big_got, e_got, e_life, ear, ear_hum, ear_t,
            first_wp, flinch, hf_cnt, hf_ev, hf_foot, hf_hum, it_t, item_up_t, jrun_dmin, jump_held, last_vel, lgd_fire, lgq_t, life_t,
            m25_phi, near_item_p, pad, pad_lift, pad_on, percept, percept_sigma, race_n, run_chain_left, self_debt, stack_p, walk_last,
            wr_"""
        group, n_matches = su.group, su.n_matches
        nn2 = group * n_matches
        self.percept = np.zeros((self.n, 2), np.float32)  # error on the seen direction to the enemy (yaw, pitch), degrees
        self.percept_sigma = PERCEPT_SIGMA
        self.bearing = np.zeros((self.n, 2), np.float32)    # the true direction to the enemy last frame (yaw, pitch; for PERCEPT_SPEED)
        self.bearing_ok = np.zeros(self.n, bool)
        self.flinch = np.zeros(self.n, np.float32)        # extra error on that direction after being hit, degrees
        ng_ = len(self._mates(0)) + 1                       # players per group
        self.it_t = np.full((self.n, 2), 99.0, np.float32)  # seconds since mega / red armor were last known taken (99 = not known)
        self.race_n = np.zeros((self.n, 2), np.int64)       # (1.9a, the item race: the truth) how many megas / red armors each player has taken
        self.bel_t = np.full((self.n, len(ROUTE_ITEMS)), 99.0, np.float32)   # the same for every route goal (ITEM_BELIEF)
        self.bel_prev = None                                # the goals' true state at the last look (to notice a pickup)
        self.bel_tick = 0
        self.e_got = np.zeros((self.n, ng_, 11), np.float32)    # per other player: what he is known to have (the group "memory")
        self.e_life = np.full((self.n, ng_), 99.0, np.float32)  # per other player: seconds since his last known death
        self.life_t = np.zeros(self.n, np.float32)          # seconds since this player's own respawn
        self.first_wp = np.zeros(self.n, bool)              # has picked a weapon up in this life (statistics)
        self.big_got = np.zeros((self.n, 3), bool)         # (BIG_PICK) rocket launcher, lightning gun, railgun paid this life
        self.self_debt = np.zeros(self.n, np.float32)       # (SELF_DEBT) health and armor he took off himself, not yet refilled
        self.item_up_t = None                               # per item: seconds it has been lying there
        self.last_vel = np.zeros((self.n, 3), np.float32)   # the enemy's speed and heading when last seen
        self.walk_last = np.zeros(self.n, bool)             # the walk key as the little finger has it
        self.jump_held = np.zeros(self.n, bool)             # (2.5a) whether PMF_JUMP_HELD is active (AUTO_HOP=0)
        self.m25_phi = np.zeros(self.n, np.float32)         # (2.5a) phase-space potential Phi(x, v) on MOVE25 courses
        self.run_chain_left = np.zeros(self.n, np.int64)    # (2.5a) items remaining in chained 3-item lap
        self.jrun_dmin = np.zeros(self.n, np.float32)       # (2.5a) minimum horizontal distance to landing B_ in gap try
        self._air_land_f = np.full(self.n, -1, np.int64)    # (2.5a) frames since landing (-1: airborne)
        self.pad = np.zeros(self.n, np.float32)             # the hand on the mouse pad, degrees from the middle
        self.pad_lift = np.zeros(self.n, np.int64)          # frames the mouse is still in the air
        self.pad_on = True
        self.ear = np.zeros((self.n, 4), np.float32)        # last sound heard: direction (world, radians), height, loudness, closing
        self.ear_t = np.full(self.n, 99.0, np.float32)      # seconds since
        self.ear_hum = np.full(self.n, -1, np.int64)        # the humming weapon heard with it (RG, LG) or -1
        self.hf_cnt = np.full(self.n, -1, np.int64)         # (HEAR_FIX) frames since his last footstep (-1: not running)
        self.hf_ev = np.zeros(self.n, bool)                 # (HEAR_FIX) he made a footstep or a jump this frame
        self.hf_foot = np.zeros(self.n, bool)               # (HEAR_FIX) ... a footstep (LG_DEAF muffles these)
        self.lgd_fire = np.zeros(self.n, bool)              # (LG_DEAF) he is firing the lightning gun (step() and the plugins set it)
        self.lgq_t = None                                   # (LG_QUIET_COST) seconds since he last had the enemy acquired: made when on
        self.wr_ = None                                     # (WATCH_PAY, LG_QUIET_COST) the ring of the last 2 s: made when on
        self.hf_hum = np.zeros(self.n, np.float32)          # (HEAR_FIX) the drifting direction error on a hum (degrees)
        self.stack_p = 0.0                                  # v9: share of spawns with a random stack (health 100-200, armor 0-150)
        self.near_item_p = 0.0                              # v9: share of spawns within 2 s of the mega or the red armor
        su.seats2 = nn2

    def _step_sight_and_hearing(self, rec):
        """Sight and hearing of every other member (in view, noticed, heard, last known place), the enemy he attends to, the
        aim's counters, the teacher's update.
        Reads from the step's record: events, n_seats, seat_ids, state
        Hands on: info
        Changes on the game: acq2, acquired, foe, known, known2, seen2, seen_t, stats, vis2, vis_run, vis_run2, visible"""
        ar, events, n, s = rec.seat_ids, rec.events, rec.n_seats, rec.state

        # senses: sight (line of sight + field of view) and hearing (rough position), for every other member
        eye = self._eye(s)
        yr, pr = np.radians(self.yaw), np.radians(self.pitch)
        fdir = _stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1)
        pkind = np.repeat(self.kind, self.G)
        off = np.zeros((n, self.G - 1), np.float32)
        for k_ in range(self.G - 1):
            opp = self.others[:, k_]
            to = s[opp, :3] - eye
            dist = _norm(to, axis=1) + 1e-6
            cosang = (to * fdir).sum(1) / dist
            off[:, k_] = 1.0 - cosang
            infov = cosang > self.fov()[2]
            cand = np.nonzero(infov & (dist < 4000))[0]
            vis = np.zeros(n, bool)
            if len(cand):
                vis[cand] = self._los(eye[cand], s[opp[cand], :3] + np.array([0, 0, 8.0], np.float32))
            vis &= pkind != MOVE                             # movement: no other player
            vis &= self.rsp_wait[opp] <= 0
            heard = (~vis) & (dist < HEAR) & (np.hypot(s[opp, 3], s[opp, 4]) > 250) & (pkind != MOVE)
            heard = (~vis) & (dist < HEAR) & self.hf_ev[opp] & (pkind != MOVE)
            heard &= self.rsp_wait[opp] <= 0
            heard &= self._hear_ok(ar, opp)
            heard &= dist < self._lgd_hear_reach(ar, opp)
            self.vis2[:, k_] = vis
            self.vis_run2[:, k_] = np.where(vis, self.vis_run2[:, k_] + 1, 0)
            acq = vis & (self.vis_run2[:, k_] >= self._acq_need() + self.acq_extra2[:, k_])
            self.acq2[:, k_] = acq
            self.known2[acq, k_] = s[opp[acq], :3]
            if heard.any() and True:                     # (HEAR_FIX) placed by the sound: its direction and loudness
                self.known2[heard, k_] = self._hf_place(np.nonzero(heard)[0], opp[heard], muff=self._lgd_muff(ar[heard], opp[heard]))
            elif heard.any():
                self.known2[heard, k_] = s[opp[heard], :3] + self.rng.normal(0, 80, (int(heard.sum()), 3)).astype(np.float32) * \
                    np.array([1, 1, 0], np.float32)
            self.seen2[:, k_] = np.where(acq | heard, 0.0, self.seen2[:, k_] + DT)
        self.foe = self.others[ar, self.fidx]
        opp = self.foe
        vis = self.vis2[ar, self.fidx]
        self.visible = vis
        self.vis_run = self.vis_run2[ar, self.fidx]
        self.acquired = self.acq2[ar, self.fidx]
        self.known = self.known2[ar, self.fidx]
        self.seen_t = self.seen2[ar, self.fidx]
        to = s[opp, :3] - eye
        dist = _norm(to, axis=1) + 1e-6
        vh = np.nonzero(vis & (self.script == 0))[0]        # aim quality while the enemy is in view
        if len(vh):
            cosang = _clip((to[vh] * fdir[vh]).sum(1) / dist[vh], -1, 1)
            self.stats["aim_err"] += float(np.degrees(np.arccos(cosang)).sum())
            self.stats["aim_frames"] += len(vh)
            self.stats["on_target"] += int(self._seg_box(eye[vh], eye[vh] + fdir[vh].astype(np.float32) * 4000.0,
                                                         s[opp[vh], :3],
                                                         np.where(self.duck[opp[vh]], TOP_DUCK, TOP)).sum())
            nv = vh[pkind[vh] == NORMAL]
            np.add.at(self.stats["w_dist"], (np.digitize(dist[nv], [300.0, 700.0]), self.weapon[nv]), 1)
            self._note_close(vh, s, to, dist)
        self._teach_update()
        info = dict(events=events)
        rec.info = info

