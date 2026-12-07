"""(carry stage 4) the pay and its books: the contest, the rail chain, the win judge, the pay terms: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GamePayPart:
    """the pay and its books: the contest, the rail chain, the win judge, the pay terms"""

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
        g_ = self._others_arr().shape[1] + 1
        if g_ != 2:
            return
        n, M = self.n, self.M
        pos = np.asarray(s[:n, :3], np.float64)
        if self.pa_closed is None:
            self.pa_closed = np.zeros(M)                     # seconds the line between a match's two players has been shut
            self.pa_since = np.zeros(n)                      # seconds since he was placed
            self.pa_pos = pos.copy()
            self.pa_life = np.asarray(self.life_t[:n], np.float64).copy()
        moved = _norm(pos - self.pa_pos, axis=1) >= 100.0
        born = np.asarray(self.life_t[:n], np.float64) < self.pa_life
        self.pa_since = np.where(moved | born, 0.0, self.pa_since + DT)
        self.pa_pos = pos.copy()
        self.pa_life = np.asarray(self.life_t[:n], np.float64).copy()
        a_ = np.arange(0, n, g_)
        b_ = a_ + 1
        game = (self.kind[:M] == NORMAL) & (self.mode[:M] < 0) & (self.run_k[a_] < 0) & (self.run_k[b_] < 0)
        alive = (self.hp[:n] > 0) & (self.rsp_wait[:n] <= 0)
        both = game & alive[a_] & alive[b_]
        op = np.zeros(M, bool)
        c_ = np.nonzero(both)[0]
        if len(c_):
            vis_ = np.asarray(self.visible, bool)[:n]
            kn_ = vis_[a_[c_]] | vis_[b_[c_]]                # in view: the line is clear
            op[c_[kn_]] = True
            r_ = c_[~kn_]
            if len(r_):
                eye = self._eye(s)
                up_ = np.array([0, 0, 8.0], np.float32)
                ia_, ib_ = a_[r_], b_[r_]
                near_ = _norm(s[ib_, :3] - eye[ia_], axis=1) < 4000
                r_, ia_, ib_ = r_[near_], ia_[near_], ib_[near_]
                if len(r_):
                    l1_ = self._los(eye[ia_], s[ib_, :3] + up_)
                    op[r_[l1_]] = True
                    r2_ = ~l1_
                    if r2_.any():
                        l2_ = self._los(eye[ib_[r2_]], s[ia_[r2_], :3] + up_)
                        op[r_[r2_][l2_]] = True
        sh_ = PREAIM_SHUT - 1e-6
        fresh = op & (self.pa_closed >= sh_) & (self.pa_since[a_] >= sh_) & (self.pa_since[b_] >= sh_)
        self.pa_closed = np.where(~game, 0.0, np.where(op, 0.0, self.pa_closed + DT))
        X_ = self.stats["preaim_x"]
        cnt = (self.script[:n] == 0) & self._counted(np.arange(n))
        X_[0] += float(cnt[a_[both]].sum() + cnt[b_[both]].sum())
        f_ = np.nonzero(fresh)[0]
        self.wr_ = None                                  # (both off, by a live setting: the ring begins again when one is on)
        if not len(f_):
            return
        ii_ = np.concatenate([a_[f_], b_[f_]])
        jj_ = np.concatenate([b_[f_], a_[f_]])
        eye = self._eye(s)
        yr, pr = np.radians(self.yaw[ii_]), np.radians(self.pitch[ii_])
        fd_ = _stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1)
        to_ = s[jj_, :3] + np.array([0, 0, 8.0], np.float32) - eye[ii_]
        cos_ = (to_ * fd_).sum(1) / (_norm(to_, axis=1) * _norm(fd_, axis=1) + 1e-9)
        err = np.degrees(np.arccos(_clip(cos_, -1.0, 1.0)))
        q = _clip(1.0 - err / 60.0, 0.0, 1.0)
        if RAIL_CHAIN and RAIL_LINE_PAY > 0:                 # (2.2c) THE LONG LINE: beyond RAIL_LINE_D, the pre-aim grade with the rail in hand
            self._rc_line(a_[f_], b_[f_], q, pos, cnt, reward)
        P_ = self.stats["preaim"]
        c2_ = cnt[ii_]
        w_ = self.weapon[ii_][c2_]
        np.add.at(P_[0], w_, 1.0)
        np.add.at(P_[1], w_, err[c2_])
        np.add.at(P_[2], w_, (err[c2_] <= 15.0).astype(np.float64))
        np.add.at(P_[3], w_, q[c2_])

    # ---------------------------------------------------------------- (2.2c) the contest pay (CONTEST) and the rail chain (RAIL_CHAIN)
    def _cb_init(self):
        """(CONTEST) the books, made at the first frame (and again if the seats change): the contested items (the map's route goals of
        CB_LABS), each seat's rings (his bursts, the damage he dealt and took, his rung 1 a frame), the marks and the caps"""
        n, M = self.n, self.M
        its, gis, labs = [], [], []
        if self.route is not None:
            for gi_, (lab_, it_) in enumerate(zip(self.route_goal, self.route_item)):
                if lab_ in CB_LABS:
                    its.append(int(it_))
                    gis.append(int(gi_))
                    labs.append(lab_)
        nC = max(1, len(its))
        self.cb_it, self.cb_gi, self.cb_lab = np.asarray(its, np.int64), np.asarray(gis, np.int64), list(labs)
        self.cb_ix = {int(it_): k_ for k_, it_ in enumerate(its)}
        self.cb_big = np.array([l_ in CB_BIG for l_ in labs], bool)
        self.cb_int = np.array([INTENTS.index(l_) if l_ in INTENTS else -1 for l_ in labs], np.int64)
        self.cb_n, self.cb_f = n, 0
        self.cb_L, self.cb_R1, self.cb_LOG = int(round(CB_BACK / DT)), int(round(CB_R1 / DT)), int(round(CB_LOG / DT))
        self.cb_dd, self.cb_dt = np.zeros((n, self.cb_L)), np.zeros((n, self.cb_L))
        self.cb_r1 = np.zeros((n, nC, self.cb_R1), np.float32)
        self.cb_bt = np.full((n, CB_K), -10 ** 9, np.int64)
        self.cb_bp = np.zeros((n, CB_K, 3), np.float64)
        self.cb_bw = np.zeros((n, CB_K))                     # (0.25 x the splash's share of a rocket's; 0: it hurt the enemy, no rung 2)
        self.cb_bf = np.zeros((n, CB_K))                     # (the near-miss grade against the enemy at the burst)
        self.cb_bwp = np.zeros((n, CB_K), np.int64)
        self.cb_bnear = np.full((n, CB_K), -1, np.int64)     # (readouts: the contested item within CB_NEAR of the burst, and if it was taken)
        self.cb_bfol = np.zeros((n, CB_K), bool)
        self.cb_bk = np.zeros(n, np.int64)
        self.cb_way = np.full((n, nC), 99.0)
        self.cb_qi = np.zeros((n, nC))
        self.cb_r2 = np.zeros((n, nC))
        self.cb_stl = np.full((n, nC), -10 ** 9, np.int64)
        self.cb_mv = np.zeros((M, nC))
        self.cb_chg = np.zeros((n, nC))
        self.cb_rt = np.full(M, -1.0)
        self.stats.setdefault("contest", np.zeros(len(CB_COLS)))
        self.stats.setdefault("contest_burst", np.zeros((len(CB_BCOLS), 2, 3)))

    def _cb_on(self):
        return CONTEST and getattr(self, "cb_n", -1) == self.n and len(self.cb_it) > 0

    def _cb_game(self):
        """(CONTEST) [M] the matches the contest pay counts in: a game or a normal round of two (no run, no room, no test map)"""
        g_ = self._others_arr().shape[1] + 1
        n = self.n
        ok = (self.kind[:self.M] == NORMAL) & (self.mode[:self.M] < 0)
        bad = (self.run_k[:n] >= 0) | np.asarray(self.jrun[:n], bool) | (self.script[:n] != 0)
        ok &= ~bad.reshape(-1, g_).any(1)
        return ok

    def _cb_flat(self, k):
        """(CONTEST) the contested item k's flat pay for this pay: ITEM_FLAT's (a second yellow as YA), or CONTEST_WPN for a weapon"""
        lab_ = self.cb_lab[k]
        if lab_ in ("RL", "RG", "LG"):
            return float(CONTEST_WPN)
        return float(ITEM_FLAT.get("YA" if lab_ == "YA2" else lab_, 0.0))

    def _cb_value(self, o, it):
        """(CONTEST) what item it (health or armor) would pay player o if he took it now, by the pickup's own rules (the table by the point,
        ITEM_RATE, ITEM_FLAT)"""
        kind, val, resp, cap, lab = self.item_def[it]
        cur = float(self.hp[o] if kind == "hp" else self.armor[o])
        gain = max(0.0, min(float(cap), cur + float(val)) - cur)
        if gain <= 0.0:
            return 0.0
        pay_ = self.item_reward * gain / 100.0
        if ITEM_PT_LO > 0:
            lo_ = min(max(0.0, 100.0 - cur), gain)
            fl_r = lo_ * ITEM_PT_LO + (gain - lo_) * ITEM_PT_HI
            return pay_ + fl_r
        if ITEM_RATE_HP > 0 or ITEM_RATE_AR > 0:
            return pay_ + gain * (ITEM_RATE_HP if kind == "hp" else ITEM_RATE_AR)
        return pay_ + float(ITEM_FLAT.get(lab, 0.0)) if (ITEM_FLAT and lab in ITEM_FLAT) else pay_

    def _cb_reach(self, w, d):
        """(CONTEST) [m] a weapon in hand that does damage at distance d by the game's own numbers (MECHANICS: the lightning gun 768, the
        shotgun 1500, the hitscan guns 8192, the projectiles always, the gauntlet never)"""
        w = np.asarray(w, np.int64)
        lim = np.where(w == LG, 768.0, np.where(w == SG, 1500.0, np.where((w == RL) | (w == GL) | (w == PG), 1e9, 8192.0)))
        return (w != G) & (np.asarray(d, np.float64) <= lim)

    def _cb_burst(self, i, wpn, ep, victims, s):
        """(CONTEST) player i's rocket, grenade or plasma ball bursts at ep: kept in his ring (the enemy's near-miss grade at the burst, no
        rung 2 when it hurt him); the readouts' count of bursts near an item"""
        if not self._cb_on():
            return
        i = int(i)
        hit_ = set(int(v_) for v_, d_, _, _, _ in victims if d_ > 0 and int(v_) != i)
        R = float(P_RADIUS[wpn])
        out_ = float(NEAR_OUT)
        e_ = np.asarray(ep, np.float64)
        fe, hurt = 0.0, False
        for v in (int(x_) for x_ in self._others_arr()[i]):
            if v in hit_:
                hurt = True
                continue
            if self.hp[v] <= 0 or (RESPAWN_QL and self.rsp_wait[v] > 0):
                continue
            c = np.asarray(s[v, :3], np.float64)
            hi_ = c + MAXS
            if self.duck[v]:
                hi_ = hi_.copy()
                hi_[2] = c[2] + TOP_DUCK
            d = float(np.linalg.norm(e_ - np.clip(e_, c + MINS, hi_)))
            fe = max(fe, 1.0 if d <= R else max(0.0, (out_ - d) / (out_ - R)))
        k = int(self.cb_bk[i] % CB_K)
        self.cb_bk[i] += 1
        self.cb_bt[i, k] = self.cb_f
        self.cb_bp[i, k] = e_
        self.cb_bw[i, k] = 0.0 if hurt else 0.25 * min(1.0, float(P_SPLASH[wpn]) / float(P_SPLASH[RL]))
        self.cb_bf[i, k] = fe
        self.cb_bwp[i, k] = int(wpn)
        di_ = np.linalg.norm(self.item_pos[self.cb_it].astype(np.float64) - e_[None, :], axis=1)
        j_ = int(np.argmin(di_))
        near = j_ if di_[j_] <= CB_NEAR else -1
        self.cb_bnear[i, k], self.cb_bfol[i, k] = near, False
        if near >= 0 and self.script[i] == 0 and bool(self._counted(i)) and int(wpn) in (RL, GL, PG):
            g_ = self._others_arr().shape[1] + 1
            m, it = i // g_, int(self.cb_it[near])
            resp_ = float(self.item_def[it][2])
            st_ = 0 if self.item_up[m, it] else (1 if self.item_t[m, it] <= CB_BACK else (2 if self.item_t[m, it] >= resp_ - CB_BACK else -1))
            if st_ >= 0:
                self.stats["contest_burst"][(RL, GL, PG).index(int(wpn)), 0 if self.visible[i] else 1, st_] += 1

    def _cb_begin(self):
        """(CONTEST) a new frame: the books made or remade, the frame's number"""
        if getattr(self, "cb_n", -1) != self.n:
            self._cb_init()
        self.cb_f += 1

    def _cb_press(self, j, k):
        """(CONTEST) player j's pressure on contested item k now (the window CB_BACK): -> (p, rung 1, rung 2, rung 3, taken off)"""
        r1 = 0.25 * float(self.cb_r1[j, k].max())
        r2 = float(self.cb_r2[j, k])
        r3 = min(0.5, 0.5 * float(self.cb_dd[j].sum()) / 100.0)
        tk = 0.5 * float(self.cb_dt[j].sum()) / 100.0
        return max(0.0, min(1.0, r1 + r2 + r3) - tk), r1, r2, r3, tk

    def _cb_ways(self, s):
        """(CONTEST) [n, contested items] each seat's seconds of way to each contested item: the route's table at his node (the same
        seconds the item seek and the routes' inputs read), and his distance to the node at 320 units a second"""
        n = self.n
        R_ = self.route
        node = R_.locate(s[:n, :3])
        off_ = np.linalg.norm(R_.nodes[node] - s[:n, :3], axis=1) / 320.0
        return np.asarray(R_.T[self.cb_gi][:, node], np.float64).T + off_[:, None]

    def _cb_frame(self, s, st, reward, r_long):
        """(CONTEST) after this frame's damage, before its pickups: the rings (damage dealt and taken, rung 1), each seat's seconds of way to
        each contested item, rung 2 now, the steal's marks, the caps of a new spawn or round, and THE PAY BY THE SECOND"""
        if not self._cb_on():
            return
        n, M, F = self.n, self.M, self.cb_f
        g_ = self._others_arr().shape[1] + 1
        ar = np.arange(n)
        opp = self._others_arr()[:, 0]
        nC = len(self.cb_it)
        C = self.stats["contest"]
        # 1. the damage rings (dealt to an enemy, taken from an enemy: this frame's slot)
        sl_ = F % self.cb_L
        self.cb_dd[:, sl_] = 0.0
        self.cb_dt[:, sl_] = 0.0
        for (i_, v_), d_ in st["by"].items():
            if int(i_) != int(v_) and d_ > 0:
                self.cb_dd[int(i_), sl_] += float(d_)
                self.cb_dt[int(v_), sl_] += float(d_)
        # 2. a new round (its clock went back) or an item down: a new spawn's caps and marks
        rt_ = np.asarray(self.round_t[:M], np.float64)
        nr_ = rt_ < self.cb_rt
        self.cb_rt = rt_.copy()
        up_ = np.asarray(self.item_up[:M][:, self.cb_it], bool)
        fresh_ = (~up_) | nr_[:, None]
        if fresh_.any():
            self.cb_mv[fresh_] = 0.0
            fs_ = np.repeat(fresh_, g_, axis=0)
            self.cb_chg[fs_] = 0.0
            self.cb_stl[fs_] = -10 ** 9
        # 3. the seconds of way of every seat to every contested item (the route's table: his node's seconds, and to the node at 320 a second)
        alive = (self.hp[:n] > 0) & ~((self.rsp_wait[:n] > 0))
        self.cb_way = np.where(alive[:, None], self._cb_ways(s), 99.0)
        # 4. rung 1: the enemy in his view, or the item on a clear line, his crosshair within 60 degrees, a weapon that reaches
        eye = self._eye(s)[:n].astype(np.float64)
        yr, pr = np.radians(np.asarray(self.yaw[:n], np.float64)), np.radians(np.asarray(self.pitch[:n], np.float64))
        fd_ = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1)
        to_e = np.asarray(s[opp, :3], np.float64) + np.array([0, 0, 8.0]) - eye
        de_ = np.linalg.norm(to_e, axis=1) + 1e-9
        qe_ = np.clip(1.0 - np.degrees(np.arccos(np.clip((to_e * fd_).sum(1) / de_, -1.0, 1.0))) / 60.0, 0.0, 1.0)
        qe_ = qe_ * np.asarray(self.visible, bool)[:n] * self._cb_reach(self.weapon[:n], de_) * alive
        gm_ = np.repeat(self._cb_game(), g_)
        upn_ = np.repeat(up_, g_, axis=0)
        cand_ = upn_ & gm_[:, None] & alive[:, None] & (self.cb_way[opp] < CB_SEC_WAY)
        qi_ = np.zeros((n, nC))
        if cand_.any():
            jj_, kk_ = np.nonzero(cand_)
            ip_ = self.item_pos[self.cb_it[kk_]].astype(np.float64) + np.array([0, 0, 16.0])
            to_i = ip_ - eye[jj_]
            di_ = np.linalg.norm(to_i, axis=1) + 1e-9
            q_ = np.clip(1.0 - np.degrees(np.arccos(np.clip((to_i * fd_[jj_]).sum(1) / di_, -1.0, 1.0))) / 60.0, 0.0, 1.0)
            q_ = q_ * self._cb_reach(self.weapon[jj_], di_)
            lk_ = q_ > 0
            if lk_.any():
                los_ = self._los(eye[jj_[lk_]].astype(np.float32), ip_[lk_].astype(np.float32))
                q2_ = q_[lk_] * los_
                q_ = q_.copy()
                q_[lk_] = q2_
            qi_[jj_, kk_] = q_
        self.cb_qi = qi_
        self.cb_r1[:, :, F % self.cb_R1] = np.maximum(qi_, qe_[:, None]).astype(np.float32)
        # 5. rung 2 now: his bursts of the window that hurt nobody, graded against the item's place or the enemy, summed, at most 0.5
        self.cb_r2 = np.zeros((n, nC))
        ok_b = (F - self.cb_bt < self.cb_L) & (self.cb_bw > 0)
        if ok_b.any():
            bj_, bk_ = np.nonzero(ok_b)
            ep_ = self.cb_bp[bj_, bk_]
            di_ = np.linalg.norm(ep_[:, None, :] - self.item_pos[self.cb_it].astype(np.float64)[None, :, :], axis=2)
            Rw_ = np.asarray([float(P_RADIUS.get(int(w_), 120.0)) for w_ in self.cb_bwp[bj_, bk_]])[:, None]
            out_ = float(NEAR_OUT)
            fi_ = np.where(di_ <= Rw_, 1.0, np.maximum(0.0, (out_ - di_) / (out_ - Rw_)))
            v_ = self.cb_bw[bj_, bk_][:, None] * np.maximum(fi_, self.cb_bf[bj_, bk_][:, None])
            np.add.at(self.cb_r2, bj_, v_)
            self.cb_r2 = np.minimum(self.cb_r2, 0.5)
        dd4_ = self.cb_dd.sum(1)
        # 6. the steal's marks: the enemy headed for the item (his target) with under CB_STEAL_WAY seconds of way, while he pressured it
        hd_ = (np.asarray(self.intent[:n], np.int64)[opp][:, None] == self.cb_int[None, :]) & (self.cb_way[opp] < CB_STEAL_WAY) & upn_ \
            & alive[opp][:, None] & gm_[:, None]
        pr_ = (self.cb_r2 > 0) | (dd4_ > 0)[:, None]
        self.cb_stl = np.where(hd_ & pr_, F, self.cb_stl)
        # 7. THE PAY BY THE SECOND (the mega and the armors): the enemy nearer and within CB_SEC_WAY, his pressure now
        sc_ = cand_ & self.cb_big[None, :] & (self.cb_way[opp] < self.cb_way) & alive[opp][:, None]
        if sc_.any():
            gm_m = self._cb_game()
            for j, k in zip(*np.nonzero(sc_)):
                j, k = int(j), int(k)
                o, m = int(opp[j]), j // g_
                if not gm_m[m]:
                    continue
                pres = min(1.0, 2.0 * float(self.cb_r2[j, k]) + 0.25 * float(qi_[j, k]))
                if pres <= 0.0:
                    continue
                if CONTEST_LOG:                              # (2.2d) the counters only: the frame counted, nothing paid
                    if self.script[j] == 0 and bool(self._counted(j)):
                        C[16] += 1
                    continue
                flat_ = self._cb_flat(k)
                base_ = min(flat_, self._cb_value(o, int(self.cb_it[k])))
                amt = float(CONTEST_W) / 5.0 * base_ * pres * DT
                amt = min(amt, max(0.0, CB_CAP * flat_ - self.cb_mv[m, k]), max(0.0, CB_CAP * base_ - self.cb_chg[o, k]))
                if amt <= 0.0:
                    if self.script[j] == 0 and bool(self._counted(j)):
                        C[17] += 1
                    continue
                self.cb_mv[m, k] += amt
                self.cb_chg[o, k] += amt
                reward[j] += amt
                reward[o] -= amt
                r_long[j] += amt
                r_long[o] -= amt
                self._pt("contest_sec", j, amt)
                self._pt("contest_sec", o, -amt)
                if self.script[j] == 0 and bool(self._counted(j)):
                    C[14] += amt
                    C[16] += 1
                if self.script[o] == 0 and bool(self._counted(o)):
                    C[15] += amt
        # 8. (readouts) his bursts near an item that leave the 8 s window with nobody having taken it
        ag_ = (F - self.cb_bt == self.cb_LOG) & (self.cb_bnear >= 0) & ~self.cb_bfol
        if ag_.any():
            aj_ = np.nonzero(ag_)[0]
            cn_ = (self.script[aj_] == 0) & self._counted(aj_)
            C[18] += float(cn_.sum())

    def _cb_pick(self, i, it, pay, reward, r_long, s):
        """(CONTEST) player i took contested item it, paid `pay` by it: each other player's pressure on it moves pay x (CONTEST_W x p -
        CEDE_W x (1 - p)) from i to him (at no pressure: from him to i), capped; then i's steal, if he made one"""
        k = self.cb_ix.get(int(it))
        if k is None or not self._cb_on():
            return
        i = int(i)
        g_ = self._others_arr().shape[1] + 1
        m = i // g_
        if not self._cb_game()[m]:
            return
        C = self.stats["contest"]
        F = self.cb_f
        flat_ = self._cb_flat(k)
        base_ = min(flat_, max(0.0, float(pay)))
        big_ = bool(self.cb_big[k])
        for j in (int(x_) for x_ in self._others_arr()[i]):
            p, r1, r2, r3, tk = self._cb_press(j, k)
            T = 0.0 if CONTEST_LOG else base_ * (float(CONTEST_W) * p - float(CEDE_W) * (1.0 - p))   # (2.2d CONTEST_LOG: nothing moves)
            if T > 0:
                T = min(T, max(0.0, CB_CAP * flat_ - self.cb_mv[m, k]), max(0.0, CB_CAP * base_ - self.cb_chg[i, k]))
                self.cb_mv[m, k] += T
                self.cb_chg[i, k] += T
                if T < base_ * float(CONTEST_W) * p - 1e-12 and self.script[j] == 0 and bool(self._counted(j)):
                    C[17] += 1
            if not CONTEST_LOG:                              # (2.2d CONTEST_LOG: no write to the pay at all)
                reward[i] -= T
                reward[j] += T
                r_long[i] -= T
                r_long[j] += T
                self._pt("contest", i, -T)
                self._pt("contest", j, T)
            cj_ = self.script[j] == 0 and bool(self._counted(j))
            if cj_:
                if big_:
                    C[0] += 1
                    C[1] += float(p > 0)
                    C[2] += p
                    C[3] += r1
                    C[4] += r2
                    C[5] += r3
                    C[6] += tk
                    if p <= 0:
                        C[7] += 1
                        dj_ = float(np.linalg.norm(np.asarray(s[j, :3], np.float64) - self.item_pos[it].astype(np.float64)))
                        C[8] += dj_
                        C[21 + (0 if dj_ < 1000 else 1 if dj_ < 2000 else 2)] += 1
                        if FREE_SEE:                         # (2.2d) did he have a clear line from his eye to the item's place then
                            self._free_see(j, it, dj_, s)
                else:
                    C[9] += 1
                    C[10] += float(p > 0)
                C[12 if T > 0 else 13] += abs(T)
            ci_ = self.script[i] == 0 and bool(self._counted(i))
            if ci_:
                C[13 if T > 0 else 12] += abs(T)
            fo_ = (self.cb_bnear[j] == k) & (F - self.cb_bt[j] < self.cb_LOG)      # (readouts: his bursts near it, taken; those 4 to 8 s before)
            if cj_:
                C[19] += float((fo_ & ~self.cb_bfol[j] & (F - self.cb_bt[j] >= self.cb_L)).sum())
            self.cb_bfol[j] |= fo_
        for o in (int(x_) for x_ in self._others_arr()[i]):    # THE STEAL: he took the item the enemy was headed for, having pressured it
            if F - int(self.cb_stl[i, k]) <= int(round(CB_STEAL_T / DT)):
                S = min(float(CONTEST_W) * flat_, max(0.0, CB_CAP * flat_ - self.cb_mv[m, k]))
                if CONTEST_LOG:                              # (2.2d) the counters only: the steal counted, nothing paid
                    if self.script[i] == 0 and bool(self._counted(i)):
                        C[11] += 1
                elif S > 0:
                    self.cb_mv[m, k] += S
                    reward[i] += S
                    reward[o] -= S
                    r_long[i] += S
                    r_long[o] -= S
                    self._pt("contest", i, S)
                    self._pt("contest", o, -S)
                    if self.script[i] == 0 and bool(self._counted(i)):
                        C[11] += 1
                        C[12] += S
                    if self.script[o] == 0 and bool(self._counted(o)):
                        C[13] += S
                self.cb_stl[i, k] = -10 ** 9
        if big_ and self.script[i] == 0 and bool(self._counted(i)):
            C[20] += 1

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
        n = self.n
        L_ = int(round(RW_SECS / DT))
        if getattr(self, "rw_t0", None) is None or len(self.rw_t0) != n:
            self.rw_t0 = np.full(n, -1, np.int64)           # (the frame its window began; -1: none open)
            self.rw_f = 0
            self.rw_band = np.zeros(n, np.int64)
            self.rw_own = np.zeros(n, np.int64)
            self.rw_hit = np.zeros(n, bool)
            self.rw_dmg = np.zeros(n, np.float64)
        RW = self.stats.setdefault("rail_would", np.zeros((len(RW_BANDS) + 1, 2, 3)))
        self.rw_f += 1
        F = self.rw_f
        ar = np.arange(n)
        opp = self._others_arr()[:, 0]
        out_ = (self.rsp_wait[:n] > 0)
        alive = (self.hp[:n] > 0) & ~out_
        cnt = (self.script[:n] == 0) & (self.run_k[:n] < 0) & np.asarray(self._counted(ar), bool)
        vis = np.asarray(self.visible, bool)[:n] if getattr(self, "visible", None) is not None and len(self.visible) >= n else np.zeros(n, bool)
        new_ = (self.rw_t0 < 0) & cnt & vis & alive & alive[opp]
        if new_.any():
            d_ = np.linalg.norm(np.asarray(s[opp[new_], :3], np.float64) - np.asarray(s[ar[new_], :3], np.float64), axis=1)
            self.rw_t0[new_] = F
            self.rw_band[new_] = np.digitize(d_, RW_BANDS)
            self.rw_own[new_] = np.asarray(self.has[ar[new_], RG], bool).astype(np.int64)
            self.rw_hit[new_] = False
            self.rw_dmg[new_] = 0.0
        op_ = self.rw_t0 >= 0
        for (i_, v_), d_ in st["by"].items():               # (the damage he dealt the enemy this frame, every weapon)
            if int(i_) != int(v_) and d_ > 0 and 0 <= int(i_) < n and op_[int(i_)]:
                self.rw_dmg[int(i_)] += float(d_)
        tst_ = np.nonzero(op_ & ~self.rw_hit & alive & alive[opp])[0]
        if len(tst_):                                        # (his crosshair: the rail's own test, the box first, then the world along it)
            eye = self._eye(s)[:n].astype(np.float32)
            yr, pr = np.radians(np.asarray(self.yaw[tst_], np.float64)), np.radians(np.asarray(self.pitch[tst_], np.float64))
            fd_ = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
            rng_ = float(W_RANGE[RG])
            c_ = np.asarray(s[opp[tst_], :3], np.float32)
            tp_ = np.where(self.duck[opp[tst_]], TOP_DUCK, TOP)
            hb_ = self._seg_box(eye[tst_], eye[tst_] + fd_ * rng_, c_, tp_)
            if hb_.any():
                k_ = tst_[hb_]
                fr_ = self.w.rays_each(eye[k_], fd_[hb_][:, None, :], rng_, mask=self.sight)[:, 0]
                end_ = eye[k_] + fd_[hb_] * rng_ * fr_[:, None]
                self.rw_hit[k_] = self._seg_box(eye[k_], end_, c_[hb_], tp_[hb_])
        dn_ = np.nonzero(op_ & (F - self.rw_t0 >= L_ - 1))[0]
        for i_ in dn_:                                       # (a window ends after its RW_SECS: booked, the seat free for the next)
            b_, o_ = int(self.rw_band[i_]), int(self.rw_own[i_])
            RW[b_, o_, 0] += 1
            RW[b_, o_, 1] += float(W_DMG[RG]) * float(self.rw_hit[i_])
            RW[b_, o_, 2] += float(self.rw_dmg[i_])
            self.rw_t0[i_] = -1

    # ---------------------------------------------------------------- whole games and late rounds (GAME_P, LATE_P, WIN_PAY)
    # ---------------------------------------------------------------- the pay split by term (PAY_SPLIT; record only)
    def _pt_begin(self):
        """(PAY_SPLIT) the frame's books: per player and term, the pay booked so far; the reward at the last mark"""
        if not PAY_SPLIT:
            return
        n = self.n
        self.pt = np.zeros((n, len(PAY_TERMS)), np.float64)
        self.pt_sub = np.zeros(n, np.float64)               # booked by name since the last mark
        self.pt_last = np.zeros(n, np.float64)
        g_ = self._others_arr().shape[1] + 1
        self.pt_gm = (self.game[np.arange(n) // g_] > 0) if GAME_ON else np.zeros(n, bool)

    def _ps(self, name, reward):
        """(PAY_SPLIT) a mark: what the reward gained since the last one, less what was booked by name, goes to `name`"""
        if not PAY_SPLIT:
            return
        r_ = np.asarray(reward[:self.n], np.float64)
        self.pt[:, PT_IX[name]] += r_ - self.pt_last - self.pt_sub
        self.pt_last = r_.copy()
        self.pt_sub[:] = 0.0

    def _pt(self, name, idx, val):
        """(PAY_SPLIT) a pay booked where it is paid: players idx (an index or an array), value(s) val"""
        if not PAY_SPLIT:
            return
        idx = np.atleast_1d(np.asarray(idx, np.int64))
        val = np.broadcast_to(np.asarray(val, np.float64), idx.shape)
        np.add.at(self.pt[:, PT_IX[name]], idx, val)
        np.add.at(self.pt_sub, idx, val)

    def _pt_end(self, info):
        """(PAY_SPLIT) the frame's split into info and the counters (his counted seats)"""
        if not PAY_SPLIT:
            return
        info["pay_terms"] = self.pt.astype(np.float32)
        P_ = self.stats.get("pay_terms")
        if P_ is None:
            P_ = self.stats["pay_terms"] = np.zeros((3, len(PAY_TERMS)))
        c_ = self._counted(np.arange(self.n)) & (self.script[:self.n] == 0)
        P_[0] += self.pt[c_].sum(0)
        P_[1] += self.pt[c_ & self.pt_gm].sum(0)
        P_[2] += np.abs(self.pt[c_]).sum(0)

    def _wb_on(self):
        """(WIN_W / FADE_V) is the blend on in this frame's games?"""
        if not (GAME_ON and (WIN_W > 0 or FADE_V > 0 or WIN_ADD > 0)):
            return False
        if self.wb_tab is None:
            raise RuntimeError("WIN_W / FADE_V: no win_chance.json (or no whole games: GAME_P / LATE_P)")
        return True

    def item_race(self, idx):
        """(1.9a, JUDGE_ITEMS; the self-play rows of tools/run/ws_eval.py) the next mega's and red armor's race for players idx, the
        truth: -> dict(present [k, 2] the map has it, tsp [k, 2] seconds until it is back (0: up), walk [k, 2] his seconds of walking
        to it on the route field (dead: his respawn's wait + the judge's dead_walk; no way: 60), took [k, 2] how many he has
        taken). A read: nothing changes"""
        idx = np.atleast_1d(np.asarray(idx, np.int64))
        k = len(idx)
        g_ = self._others_arr().shape[1] + 1
        m = idx // g_
        far_ = float(self.ji_P.get("far", 60.0)) if self.ji_P is not None else 60.0
        dw_ = float(self.ji_P.get("dead_walk", 8.0)) if self.ji_P is not None else 8.0
        pres, tsp, walk = np.zeros((k, 2), bool), np.zeros((k, 2), np.float64), np.full((k, 2), far_, np.float64)
        R = self.route                                   # (his seconds to it on the route field: the way he would take, its jumps, pads and
        nh = R.locate(self.state[idx, :3].astype(np.float32)) if R is not None else None    # teleporters in it; R.T)
        for j_, (lab_, it_) in enumerate(zip(("MH", "RA"), self.big_ids)):
            if it_ < 0:
                continue
            pres[:, j_] = True
            tsp[:, j_] = np.where(self.item_up[m, it_], 0.0, self.item_t[m, it_])
            if nh is not None and lab_ in self.route_goal:
                wt_ = np.asarray(R.T[self.route_goal.index(lab_), nh], np.float64)
                walk[:, j_] = np.where(wt_ < 1e4, np.minimum(wt_, far_), far_)
        dead_ = (self.hp[idx] <= 0) | (self.rsp_wait[idx] > 0)
        walk = np.where(dead_[:, None], np.minimum(np.asarray(self.rsp_wait[idx], np.float64)[:, None] + dw_, far_), walk)
        return dict(present=pres, tsp=tsp, walk=walk, took=np.asarray(self.race_n[idx]).copy())

    def _wb_items_off(self, m, left):
        """(1.9a, JUDGE_ITEMS) the items' part of the head's chance for the first seat of matches m: the judge with the items' race
        less the judge without it (the same stacks, weapons, lead and time as _wb_chance)"""
        import win_judge as wj_
        g_ = self._others_arr().shape[1] + 1
        a_, b_ = m * g_, m * g_ + 1
        d_ = (self.frags_r[a_] - self.frags_r[b_]).astype(np.float64)
        left = np.maximum(np.broadcast_to(np.asarray(left, np.float64), m.shape), 0.0)
        dead_ = (self.hp <= 0) | (self.rsp_wait > 0)
        w_ = lambda i_: np.where(dead_[i_][:, None], 0.0, self.has[i_][:, [RL, LG, RG]].astype(np.float64))     # noqa: E731
        hp_, ar_ = np.asarray(self.hp, np.float64), np.asarray(self.armor, np.float64)
        p1_ = wj_.chance_items(self.wb_judge, self.ji_P, d_, left, hp_[a_], ar_[a_], dead_[a_], w_(a_), hp_[b_], ar_[b_], dead_[b_], w_(b_),
                               self.item_race(a_), self.item_race(b_))
        p0_ = wj_.chance(self.wb_judge, d_, left, wj_.parts(hp_[a_], ar_[a_], dead_[a_]), w_(a_), wj_.parts(hp_[b_], ar_[b_], dead_[b_]), w_(b_))
        return p1_ - p0_

    def _wb_chance(self, m, left):
        """(WIN_W) the blend's chance for the first seat of matches m with `left` seconds to play: the judge's (WIN_JUDGE), else
        W(lead, left) of win_chance.json"""
        m = np.atleast_1d(np.asarray(m, np.int64))
        g_ = self._others_arr().shape[1] + 1
        a_, b_ = m * g_, m * g_ + 1
        d_ = (self.frags_r[a_] - self.frags_r[b_]).astype(np.float64)
        left = np.broadcast_to(np.asarray(left, np.float64), m.shape)
        if self.wb_judge is not None:                        # (WIN_JUDGE) the judge's chance in the table's place
            import win_judge as wj_
            dead_ = (self.hp <= 0) | (self.rsp_wait > 0)
            st_ = lambda i_: (wj_.parts(self.hp[i_], self.armor[i_], dead_[i_]),                             # noqa: E731
                              np.where(dead_[i_][:, None], 0.0, self.has[i_][:, [RL, LG, RG]].astype(np.float64)))
            (ea_, wa_), (eb_, wb_) = st_(a_), st_(b_)
            return wj_.chance(self.wb_judge, d_, np.maximum(left, 0.0), ea_, wa_, eb_, wb_)
        W_ = self._win_p(d_, left, tab=self.wb_tab)
        return W_

    def _wsh_start(self, m, left):
        """(WIN_SHAPE_K) a game begins in match m with `left` seconds to play: its PSI there (with the start's stacks), or
        nothing kept with the shaping off"""
        self.wsh_prev[m] = np.nan

    def _wsh_cut(self, m):
        """(WIN_SHAPE_K) match m's round ends here with its game not played to its end: the end is terminal, so its PSI is 0
        there and this frame's shaping is k x (0 - PSI before), not k x (g PSI now - PSI before): take g k PSI now back"""
        return
        g_ = self._others_arr().shape[1] + 1
        c_ = WIN_SHAPE_K * WIN_SHAPE_G * float(self.wsh_now[m])
        a_, b_ = m * g_, m * g_ + 1
        self.wsh_pay[a_] -= c_                               # (paid after the blend with the frame's shaping)
        self.wsh_pay[b_] += c_
        S_ = self.stats.get("win_shape")
        if S_ is not None and c_ != 0.0:
            for q_, x_ in ((a_, -c_), (b_, c_)):
                if self._counted(np.array([q_]))[0] and self.script[q_] == 0:
                    S_ += (0.0, x_, abs(x_), x_, 1.0)
        self.wsh_now[m] = np.nan

    def _wb_blend(self, reward, info):
        """(WIN_W / FADE_V) the frame's pay in the games cut into combat, win and other and paid by the blend (see WIN_W)"""
        gm = self.wb_gm
        on = self._wb_on()
        WB = self.stats.get("win_blend")
        if not gm.any() or WB is None:
            return
        r64 = np.asarray(reward, np.float64)
        oth = r64 - self.wb_cb
        new = r64
        if on:
            w_, v_, g_ = float(WIN_W), float(FADE_V), float(WIN_GAIN)
            paid_ = (w_ * g_ + float(WIN_ADD)) * (self.wh_raw if (JUDGE_PAY and self.ji_P is not None) else self.wb_raw)   # (2.2b, JUDGE_PAY: the judge with the items)
            new = np.where(gm, (1.0 - v_) * oth + (1.0 - w_) * self.wb_cb + paid_, r64)
            reward[gm] = new[gm]
            if v_ > 0 or False:                           # (WIN_LONG) the win part into r_long too
                rl_ = np.asarray(self.r_long[gm], np.float64) * (1.0 - v_) + (0.0)
                self.r_long[gm] = rl_.astype(self.r_long.dtype)
            info["win_blend"] = _stack([self.wb_raw, self.wb_cb, np.where(gm, paid_, 0.0)], 1).astype(np.float32)
            if PAY_SPLIT:                                    # the terms scaled with the pay they stand for
                cb_ix = [PT_IX[k_] for k_ in ("frag", "death", "dmg_dealt", "dmg_taken")]
                sc_ = np.full(len(PAY_TERMS), 1.0 - v_)
                sc_[cb_ix] = 1.0 - w_
                sc_[PT_IX["win_part"]] = 0.0
                self.pt[gm] *= sc_
                self.pt[gm, PT_IX["win_part"]] = paid_[gm]
        c_ = gm & self._counted(np.arange(self.n)) & (self.script[:self.n] == 0)
        WB += (float(c_.sum()), float(self.wb_raw[c_].sum()), float(np.abs(self.wb_raw[c_]).sum()), float(self.wb_cb[c_].sum()),
               float(np.abs(self.wb_cb[c_]).sum()), float(np.abs(oth[c_]).sum()), float(np.abs(np.asarray(new)[c_]).sum()),
               float(c_.sum()) if on else 0.0)

    def _win_p(self, d, left, tab=None):
        """the chance of winning the game for a player d frags ahead with `left` seconds to play (win_chance.json: a
        straight line between its time steps; a lead beyond the table counts as its last column)"""
        p, step, D = self.win_tab if tab is None else tab
        x = _clip(np.asarray(left, np.float64) / step, 0.0, p.shape[0] - 1.0)
        i0 = np.minimum(x.astype(np.int64), p.shape[0] - 2)
        f = x - i0
        j = (_clip(np.rint(np.asarray(d, np.float64)), -D, D) + D).astype(np.int64)
        return p[i0, j] * (1.0 - f) + p[i0 + 1, j] * f

    def _wb_result(self, m):
        """(WIN_END) a game that really ended (at its limit) pays its result: scale x (result - the chance paid up to now) to
        seat a, the minus to seat b, on this frame (the blend pays wb_raw after the ends)"""
        if self.g_tick[m] < GAME_FRAMES:
            return
        q = self._seats(m)
        a_, b_ = int(q[0]), int(q[1])
        d = float(self.frags_r[a_] - self.frags_r[b_])
        res = 1.0 if d > 0 else (0.0 if d < 0 else 0.5)
        y = self.wb_scale * (res - float(self.wb_p[m]))
        self.wb_raw[a_] += y
        self.wb_raw[b_] -= y
        if self.ji_P is not None and self.wb_judge is not None:    # (1.9a) the head's: the result less its chance with the items' part
            yh_ = y - self.wb_scale * float(self.wh_off[m])
            self.wh_raw[a_] += yh_
            self.wh_raw[b_] -= yh_
            self.wh_off[m], self.wh_tick[m] = 0.0, -10
        self.wb_p[m] = res
        self.stats["win_end"] += (1.0, abs(y), float(abs(y) > 0.1 * self.wb_scale))

    def _big_seq(self, i, b_, had):
        """(BIG_PICK_SEQ) player i picks up the big weapon b_ (0 rocket launcher, 1 lightning gun, 2 railgun; had: he held
        it before the pickup): the pay by order, and the weapon marked as got this life"""
        st = self.stats.get("big_seq")
        if st is None:                                       # (also when turned on by live.json in a running simulator)
            st = self.stats["big_seq"] = np.zeros(6)
        own_ = self.big_got[i] | self.has[i, [RL, LG, RG]]
        own_[b_] = self.big_got[i, b_] or had
        self.big_got[i, b_] = True
        if own_[b_]:
            return 0.0
        k_ = int(own_.sum())                                 # the big ones he had before: 0 = this is his first
        p_ = float(BIG_PICK_SEQ[k_]) if k_ < len(BIG_PICK_SEQ) else 0.0
        st[k_] += 1
        st[3 + k_] += p_
        return p_

    def _step_costs_sounds_and_counters(self, rec):
        """The pay begins (the jerk cost, the books); the sound clocks; jumps and teleports heard; the speed history; this
        frame's fall damage worked out; the weapon-switch and blind-fire costs; the frame's counters; the movement rounds' pay.
        Reads from the step's record: fire, jerk, n_seats, policy, seat_kind, state, state_before, switched, waiting, walk, way_left
        Hands on: fall_dmg, fallers, pay_game, reward, way_left
        Changes on the game: pain_t, phi, r_long, shot_t, snd_t, sp_hist, stats, trail_t, wb_cb"""
        fire, human, jerk, n, out_, phi = rec.fire, rec.policy, rec.jerk, rec.n_seats, rec.waiting, rec.way_left
        pkind, prev, s, sw, walk = rec.seat_kind, rec.state_before, rec.state, rec.switched, rec.walk
        reward = -JERK_COST * COST_JERK_W * jerk.astype(np.float32)
        self._pt_begin()
        self._ps("jerk", reward)
        wb_on_ = self._wb_on()                               # (WIN_W / FADE_V) the blend this frame (live: read once a frame)
        self.wb_cb[:] = 0.0
        self.r_long = r_long = np.zeros(n, np.float32)      # the game's part of this frame's pay (see r_long in __init__)
        self.snd_t += DT
        self.shot_t += DT
        self.pain_t += DT
        self.trail_t += DT
        self._hear(2, np.nonzero((prev[:, 6] > 0.5) & (s[:, 6] < 0.5) & (s[:, 5] > 100))[0])      # jumps
        self._hear(3, np.nonzero(_norm(s[:, :3] - prev[:, :3], axis=1) > 200)[0])       # teleports
        self.sp_hist = np.roll(self.sp_hist, 1, 1)
        self.sp_hist[:, 0] = np.hypot(prev[:, 3], prev[:, 4])
        # fall damage (Quake 3 rule: from the speed of the landing)
        land = (prev[:, 6] < 0.5) & (s[:, 6] > 0.5)
        delta = prev[:, 5] ** 2 * 0.0001
        delta = np.where(self.duck, delta * 2.0, delta)
        fall = np.where(land & (prev[:, 5] < 0), np.where(delta > FALL_FAR, 10.0, np.where(delta > FALL_MED, 5.0, 0.0)), 0.0)
        if out_ is not None:                                 # (RESPAWN_QL) a body waiting to respawn takes no fall damage
            fall = np.where(out_, 0.0, fall)
        fallers = np.nonzero(fall > 0)[0]
        reward -= SWITCH_COST * COST_FIRE_W * sw
        self.stats["w_switch"] = self.stats.get("w_switch", 0.0) + float(np.sum(np.asarray(sw) * (self.script == 0)))   # (v0.5.1: his weapon
        #                                                    switches, counted whatever the switch cost is: FADE_V takes it to 0)
        self._ps("weapon_switch", reward)
        self._ps("hop", reward)
        blind = fire & (self.seen_t > 1.0) & (pkind != MOVE)
        if BLIND_RULE:                                       # (rockets by where they land, below; plasma and grenades free)
            bill = blind & np.isin(self.weapon, (MG, SG, LG, RG, HMG))
            pf_ = np.nonzero(bill & (self.seen_t <= PREFIRE_T))[0]
            if len(pf_):                                     # pre-fire: the crosshair on where the enemy must be by now
                yr_, pr_ = np.radians(self.yaw[pf_]), np.radians(self.pitch[pf_])
                fd_ = _stack([np.cos(pr_) * np.cos(yr_), np.cos(pr_) * np.sin(yr_), -np.sin(pr_)], 1)
                to_ = (self.known[pf_] + self.last_vel[pf_] * np.minimum(self.seen_t[pf_], 1.0)[:, None]
                       + np.array([0, 0, 4.0], np.float32) - self._eye(s)[pf_])
                bb_ = self._blind_src(pf_) if BLIND_BRAIN else None      # (BLIND_BRAIN) a life on the brain: its place
                if bb_ is not None:
                    to_ = np.where(bb_[0][:, None], bb_[1] + np.array([0, 0, 4.0], np.float32) - self._eye(s)[pf_], to_)
                al_ = (to_ * fd_).sum(1)
                near_ = (al_ > 0) & (_norm(to_ - al_[:, None] * fd_, axis=1) <= PREFIRE_R)
                if bb_ is not None:                          # (... with no answer there: no exemption)
                    near_ &= ~(bb_[0] & ~bb_[2])
                bill[pf_[near_]] = False
                self.stats["prefire_frames"] += int(near_.sum())
            reward -= BLIND_FIRE_W * BLIND_FIRE_COST * bill     # (1.4c: BLIND_FIRE_W, 1 unset: 1.0 x the cost is the cost)
            self.stats["blind_bill"] += int(bill.sum())
        else:
            reward -= BLIND_FIRE_W * BLIND_FIRE_COST * blind
        self._ps("blind_fire", reward)
        fight = human & (pkind != MOVE)
        lg_, up_ = self.legs_on, human & (self.hp > 0)
        gm_ = up_ & (pkind == NORMAL) & (self.run_k < 0)
        sp_ = np.hypot(prev[:, 3], prev[:, 4])
        self.stats["legs"] += np.array([lg_.sum(), (lg_ & np.asarray(self.visible, bool)).sum(), (self.legs & ~lg_ & ~self.legs_wh).sum(), up_.sum(), (lg_ & gm_).sum(),
                                        gm_.sum(), sp_[lg_].sum(), sp_[up_ & ~lg_].sum()], np.float64)
        if LEGS_LAB:
            self._legs_count(sp_)
        self.stats["switches"] += int((sw & fight).sum())
        self.stats["hand_w"] += np.bincount(self.weapon[fight & (self.hp > 0)], minlength=NW)
        self.stats["hand_g"] += np.bincount(self.weapon[fight & (pkind == NORMAL) & (self.hp > 0)], minlength=NW)
        self.stats["blind_w"] += np.bincount(self.weapon[blind & fight], minlength=NW)
        self.stats["fire_frames"] += int((fire & fight).sum())
        self.stats["blind_frames"] += int((blind & fight).sum())
        self.stats["play_frames"] += int(fight.sum())
        self.stats["duck_frames"] += int((self.duck & fight).sum())
        self.stats["walk_frames"] += int((walk & fight).sum())
        self.stats["bot_frames"] += int((self.script >= 2).sum())
        np.add.at(self.stats["vs_persona"][2], self.sc_persona[self.script >= 2], 1)
        self.stats["aim_round_frames"] += int((human & (pkind == AIM)).sum())
        # movement rounds: reward = seconds gained toward the goal (nav-graph time), like movement_env
        mi = np.nonzero(self.goal >= 0)[0]
        if len(mi):
            phi, _ = self.field.potential(self.goal[mi], s[mi, :3])
            reward[mi] += MOVE_SCALE * (_clip(self.phi[mi] - phi, -0.5, 0.5) - DT)
            r_long[mi] += MOVE_SCALE * (_clip(self.phi[mi] - phi, -0.5, 0.5) - DT)
            self.phi[mi] = phi
            gp = self.field.goals[self.goal[mi]]
            arrived = (np.hypot(gp[:, 0] - s[mi, 0], gp[:, 1] - s[mi, 1]) < 40) & (np.abs(gp[:, 2] - s[mi, 2]) < 64)
            sp = np.hypot(s[mi, 3], s[mi, 4])
            self.stats["move_frames"] += len(mi)
            self.stats["move_speed"] += float(sp.sum())
            self.stats["move_fast"] += int(((sp > 330) & (s[mi, 6] < 0.5)).sum())
            for i, v in zip(mi[arrived], sp[arrived]):
                reward[i] += MOVE_ARRIVE * (0.5 + min(1.5, float(v) / 320.0))   # arriving fast is worth more
                r_long[i] += MOVE_ARRIVE * (0.5 + min(1.5, float(v) / 320.0))
                self.stats["move_arrive"] += 1
                self._new_goal(int(i))
        self._ps("move_round", reward)
        self.stats["jerk"] += float(jerk.sum())
        rec.fall_dmg, rec.fallers, rec.way_left, rec.pay_game, rec.reward = fall, fallers, phi, r_long, reward

    def _step_damage_pay(self, rec):
        """Damage dealt and taken this frame: the dodge's fire marks, pain sounds heard, the damage per member of the group, the
        damage pay, near misses, the contest, the rail and high-hit pays, flinch, the hit feedback, the keep choice's clocks.
        Reads from the step's record: damage_book, fall_dmg, n_seats, pay_game, reward, seat_ids, shots_out, shots_weapon, state
        Hands on: attacker, kill_weapon, reward
        Changes on the game: dg_fire, dg_fire_lg, dg_lghit, dmg_life, dmg_on, fb, flinch, khit_t, out_qt, pain_b, pain_src, pain_t,
            percept, slot, soak, stats, wb_cb"""
        ar, do_fire, do_w, fall, n = rec.seat_ids, rec.shots_out, rec.shots_weapon, rec.fall_dmg, rec.n_seats
        r_long, reward, s, st = rec.pay_game, rec.reward, rec.state, rec.damage_book
        dmg_taken, attacker, kill_w = st["dmg_taken"], st["attacker"], st["kill_w"]
        df_ = np.asarray(do_fire, bool)[:n]
        dw_ = np.asarray(do_w)[:n]
        self.dg_fire = df_ & ((dw_ == LG) | (dw_ == RG))
        self.dg_fire_lg = df_ & (dw_ == LG)
        self.dg_lghit = np.zeros(n, np.float32)
        for v_ in st.get("dg_lg", ()):
            self.dg_lghit[v_] += 1.0

        # shaping (curriculum): reward damage dealt to the opponent
        hurt = np.nonzero((dmg_taken > 0) & (self.hp > 0))[0]              # pain sounds: the others hear them within earshot
        if len(hurt):
            lis_ = self.others[hurt].reshape(-1)
            hurt = np.repeat(hurt, self.G - 1)
            near_ = _norm(s[hurt, :3] - s[lis_, :3], axis=1) < self._evt_reach(lis_)
            near_ &= self._hear_ok(lis_, hurt)
            self.pain_t[lis_[near_]] = 0.0
            self.pain_src[lis_[near_]] = hurt[near_]
            self.pain_b[lis_[near_]] = np.minimum(3, (self.hp[hurt[near_]] // 25).astype(np.int64))
        dealt_to = np.zeros((n, self.G), np.float32)         # per attacker and member of the group (see _book)
        for (i_, v_), d_ in st["by"].items():
            dealt_to[i_, self.slot[v_]] += d_
        dealt = dealt_to.sum(1)
        self.dmg_on += dealt_to
        opp_all = np.where((attacker >= 0) & (attacker != ar), attacker, self.foe)     # a hit is felt from the attacker's side
        for (i_, v_), d_ in st["by"].items():
            if i_ != v_ and self.hp[v_] > 0:
                self.note_dealt(i_, v_, d_)
        high_ = self._high(st["by"], s, n)                  # (B-160) who stood higher at each hit; with HIGH_PAY what that adds for the two
        taken = dmg_taken + fall                            # from the opponent, own splash and falls alike
        self.stats["soak"] += float(self.soak[self.script == 0].sum())
        self.soak[:] = 0.0
        if DMG_ENEMY_ONLY:                                   # (the weight on an enemy's damage; his own splash, falls and hazards at full cost)
            taken_c = np.asarray(taken, np.float64) - (1.0 - self.dmg_taken_w) * np.asarray(st["dmg_enemy"], np.float64)
            reward += (self.dmg_reward * (np.asarray(dealt, np.float64) - taken_c)).astype(np.float32)
            self.wb_cb += self.dmg_reward * (np.asarray(dealt, np.float64) - taken_c)
            if PAY_SPLIT:
                self._pt("dmg_dealt", ar, self.dmg_reward * dealt)
                self._pt("dmg_taken", ar, -self.dmg_reward * taken_c)
        else:
            reward += self.dmg_reward * (dealt - self.dmg_taken_w * taken)   # damage taken against damage dealt
            self.wb_cb += self.dmg_reward * (np.asarray(dealt, np.float64) - self.dmg_taken_w * np.asarray(taken, np.float64))   # (WIN_W: combat)
            if PAY_SPLIT:
                self._pt("dmg_dealt", ar, self.dmg_reward * dealt)
                self._pt("dmg_taken", ar, -self.dmg_reward * self.dmg_taken_w * np.asarray(taken, np.float64))
        if NEAR_MISS:                                        # (2.2b) the near misses of this frame: paid to the shooter, charged to the enemy (never in dealt)
            reward += self.nm_pay[:len(reward)].astype(reward.dtype)
            self._pt("near_miss", ar, self.nm_pay[:len(ar)])
        if CONTEST:                                          # (2.2c) the contest pay's rings and marks; the pay by the second
            self._cb_frame(s, st, reward, r_long)
        if RAIL_WOULD:                                       # (2.2d) what a rail would have dealt against what he dealt (a log line only)
            self._rw_frame(s, st)
        if high_ is not None:                                # (HIGH_PAY) a hit from above is worth more to both, one from below less
            reward += self.dmg_reward * (high_[0] - self.dmg_taken_w * high_[1])
        self._ps("high", reward)
        self._rail(s, st, do_fire, do_w, reward)            # (RAIL_FAR_PAY) the long rail's pay (switch on) and its counters (always)
        self._ps("rail", reward)
        self._ps("style", reward)
        self.dmg_life += dealt
        hitby = (attacker >= 0) & (attacker != ar) & (dmg_taken > 0)
        if self.flinch_on and hitby.any():                  # a hit throws the aim off at once, and for a moment after
            fm_ = self._sa("FLINCH_MAX")
            add = np.minimum(fm_, self._sa("FLINCH_PER_DMG") * dmg_taken) * hitby * (self.script == 0)
            self.flinch = np.minimum(fm_, self.flinch + add).astype(np.float32)
            af_ = self._sa("AIM2_FLINCH")
            if np.ndim(af_):                                 # (SEAT_AIM) the kick for the seats without AIM2_FLINCH
                self.percept = (self.percept + (add * (af_ <= 0))[:, None] * self.rng.normal(0, 1, (n, 2))).astype(np.float32)
            elif not af_:                                    # (AIM2_FLINCH: the sustained error only)
                self.percept = (self.percept + add[:, None] * self.rng.normal(0, 1, (n, 2))).astype(np.float32)
        ang = np.arctan2(s[opp_all, 1] - s[:, 1], s[opp_all, 0] - s[:, 0]) - np.radians(self.yaw)
        self.fb = _stack([np.minimum(dealt / 100.0, 2.0), np.minimum(dmg_taken / 100.0, 2.0),
                            np.sin(ang) * hitby, np.cos(ang) * hitby], 1).astype(np.float32)
        un_ = hitby[:self.n] & ~np.asarray(self.visible, bool)[:self.n]                   # (1.7a, the keep choice's number) hit, the enemy out of view
        self.khit_t = np.where(un_, 0.0, np.minimum(self.khit_t[:self.n] + DT, 99.0)).astype(np.float32)
        de_ = np.zeros(n, bool)
        for (i_, v_), d_ in st["by"].items():
            if i_ != v_ and d_ > 0:
                de_[i_] = True
        qr_ = (de_ | hitby | np.asarray(self.visible, bool)[:n])[:self.n]
        self.out_qt = np.where(qr_, 0.0, np.minimum(self.out_qt[:self.n] + DT, 99.0)).astype(np.float32)
        rec.attacker, rec.kill_weapon, rec.reward = attacker, kill_w, reward

    def _step_item_decay_and_seek(self, rec):
        """Health and armor above 100 tick down (ITEM_DECAY charges back what was paid above 100), and the item-seek pay.
        Reads from the step's record: n_seats, pay_game, reward, state, way_gained, way_left
        Hands on: pay_game, reward, way_gained, way_left
        Changes on the game: armor, hp, pt_bal, seek_phi, stats"""
        gain, n, phi, r_long, reward, s = rec.way_gained, rec.n_seats, rec.way_left, rec.pay_game, rec.reward, rec.state
        if ITEM_DECAY > 0 and self.pt_bal is not None and len(self.pt_bal) == self.n:
            # (ITEM_DECAY) the tick-down above 100 charges back what was paid above 100 (not the spawn's 125, not what damage took
            # first); the enemy gains it
            n_ = self.n
            st_ = np.stack([self.hp[:n_], self.armor[:n_]], 1).astype(np.float64)
            self.pt_bal = np.minimum(self.pt_bal, np.maximum(0.0, st_ - 100.0))
            dk_ = np.minimum(np.clip(st_ - 100.0, 0.0, DT), self.pt_bal)
            self.pt_bal -= dk_
            dec_ = dk_.sum(1)
            dec_ *= (self.run_k[:n_] < 0) & ~np.asarray(self.jrun[:n_], bool)
            if dec_.any():
                g_ = self._others_arr().shape[1] + 1
                c_ = ITEM_DECAY * min(1.0, ITEM_PT_MIX) * dec_
                back_ = np.repeat(c_.reshape(-1, g_).sum(1), g_) - c_    # (each mate gains it all, as the pickups' zero-sum)
                reward[:n_] += back_ - c_
                r_long[:n_] += back_ - c_
                self.stats["item_pt"][2] += float(dec_.sum())
                if PAY_SPLIT:
                    self._pt("item_decay", np.arange(n_), back_ - c_)
        self.hp = np.where(self.hp > 100, np.maximum(100.0, self.hp - DT), self.hp)
        self.armor = np.where(self.armor > 100, np.maximum(100.0, self.armor - DT), self.armor)
        if self.item_seek > 0 and self.route is not None:
            # Going for the items pays as he goes: seconds of travel gained toward the nearest big item that is lying
            # there and that he can use (mega below 200 health, red armor below 200 armor, a weapon he does not have).
            # Only steady movement counts: a jump in the figure (item taken, death, teleporter) pays nothing.
            R_ = self.route
            node = R_.locate(s[:, :3])
            off_ = _norm(R_.nodes[node] - s[:, :3], axis=1) / 320.0
            up_ = self.item_up[np.arange(n) // (self._others_arr().shape[1] + 1)]
            phi = np.full(n, 15.0, np.float32)
            for gi, lab_ in enumerate(self.route_goal):
                use = up_[:, self.route_item[gi]] & ((self.hp < 200) if lab_ == "MH" else (self.armor < 200) if lab_ == "RA"
                                                    else ~self.has[:, WEAPONS.index(lab_.lower())])
                phi = np.where(use, np.minimum(phi, R_.T[gi, node] + off_), phi)
            gain = self.seek_phi - phi
            reward += self.item_seek * np.where(np.abs(gain) < 0.4, gain, 0.0) * (self.script == 0) * (self.hp > 0)
            r_long += self.item_seek * np.where(np.abs(gain) < 0.4, gain, 0.0) * (self.script == 0) * (self.hp > 0)
            self.seek_phi = phi.astype(np.float32)
        self._ps("item_seek", reward)
        rec.way_gained, rec.way_left, rec.pay_game, rec.reward = gain, phi, r_long, reward

    def _step_stack_and_drops(self, rec):
        """The pay for the stack he keeps, the dropped weapons (DROPS), the win shadow's flat frags cleared.
        Reads from the step's record: pay_game, reward, seat_kind
        Hands on: reward
        Changes on the game: bare_t, stats, ws_flat"""
        pkind, r_long, reward = rec.seat_kind, rec.pay_game, rec.reward
        self._ps("stack_diff", reward)
        if STACK_PAY or STACK_WPN or STACK_BARE or STACK_LOW:   # pay for the stack he keeps (see STACK_PAY)
            on = (pkind == NORMAL) & (self.hp > 0) & (self.script == 0) & (self.run_k < 0)
            big = self.has[:, [RL, LG, RG]].sum(1)
            over = (_clip(self.hp - 100.0, 0.0, 100.0) + _clip(self.armor, 0.0, 100.0)) / 200.0
            if getattr(self, "bare_t", None) is None or len(self.bare_t) != len(self.hp):
                self.bare_t = np.zeros(len(self.hp), np.float32)       # seconds of this life without a big weapon
            self.bare_t = np.where(on & (big == 0), self.bare_t + DT, 0.0).astype(np.float32)
            low = _clip((STACK_LOW_AT - (self.hp + self.armor)) / STACK_LOW_AT, 0.0, 1.0)
            pay = (STACK_PAY * over + STACK_WPN * big / 3.0
                   - STACK_BARE * np.minimum(STACK_BARE_MAX, self.bare_t / STACK_BARE_RAMP)
                   - STACK_LOW * low) * (DT / 60.0)
            reward += np.where(on, pay, 0.0)
            r_long += np.where(on, pay, 0.0)
            self.stats["stack_frames"] += int(on.sum())
            self.stats["stack_over"] += float(over[on].sum())
            self.stats["stack_big"] += float(big[on].sum())
            self.stats["stack_bare"] += int((on & (big == 0)).sum())
            self.stats["stack_low"] += int((on & (low > 0)).sum())
            self.stats["stack_cost"] += float((STACK_BARE * np.minimum(STACK_BARE_MAX, self.bare_t / STACK_BARE_RAMP) + STACK_LOW * low)[on].sum()) * DT / 60.0

        self._ps("stack_keep", reward)
        if (self.drop_w >= 0).any():                         # weapons that dead players left (see DROPS)
            self._drops_step(reward)

        self._ps("drops", reward)

        self._ps("know", reward)
        if WIN_SHADOW:
            self.ws_flat[:] = 0.0
        rec.reward = reward

