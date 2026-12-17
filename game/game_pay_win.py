"""Pay breakdown counters and win-judge blending."""
from game_base3 import *  # noqa: F401,F403


class GamePayWinPart:
    """Pay breakdown tracking and win-probability judge blending."""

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

    def _judge_owns(self, idx):
        """[k, 3] float64: the big three (rocket launcher, lightning gun, railgun) the judge counts players idx as owning: those they own,
        less (ex_3.0_2) the ones each one's pay counts never his (UNOWNED_IN_PAY)"""
        has_ = np.asarray(self.has[idx])[:, [RL, LG, RG]]
        un_ = np.asarray(self.seat("UNOWNED_IN_PAY"), bool)[idx][:, [RL, LG, RG]]
        return (has_ & ~un_).astype(np.float64)

    def _wb_items_off(self, m, left):
        """(1.9a, JUDGE_ITEMS) the items' part of the head's chance for the first seat of matches m: the judge with the items' race
        less the judge without it (the same stacks, weapons, lead and time as _wb_chance)"""
        import win_judge as wj_
        g_ = self._others_arr().shape[1] + 1
        a_, b_ = m * g_, m * g_ + 1
        d_ = (self.frags_r[a_] - self.frags_r[b_]).astype(np.float64)
        left = np.maximum(np.broadcast_to(np.asarray(left, np.float64), m.shape), 0.0)
        dead_ = (self.hp <= 0) | (self.rsp_wait > 0)
        w_ = lambda i_: np.where(dead_[i_][:, None], 0.0, self._judge_owns(i_))     # noqa: E731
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
                              np.where(dead_[i_][:, None], 0.0, self._judge_owns(i_)))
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
