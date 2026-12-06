"""(carry stage 4) the rounds: whole games, overtime, the pros' starts and the other starts: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameRoundsPart:
    """the rounds: whole games, overtime, the pros' starts and the other starts"""

    def _pro_hop(self, pos):
        """is this a place where the pros are in the air for most of their moving time (see PRO_JUMP)"""
        air, lo, zmid, cell = self.pro_air
        cx = _clip(((pos[:, 0] - lo[0]) / cell).astype(np.int64), 0, air.shape[2] - 1)
        cy = _clip(((pos[:, 1] - lo[1]) / cell).astype(np.int64), 0, air.shape[1] - 1)
        return air[(pos[:, 2] > zmid).astype(np.int64), cy, cx] > PRO_JUMP_AT

    def _game_init(self):
        """the books of whole games and late rounds (see GAME_P): per match what it is (0 nothing, 1 a whole game, 2 a late
        round), the game's clock in frames and the first seat's chance of winning as last paid; per player what WIN_PAY
        has paid him in this game and what the flat pay for his frags and deaths would have"""
        self.game = np.zeros(self.M, np.int64)
        self.g_tick = np.zeros(self.M, np.int64)
        self.g_p = np.full(self.M, 0.5, np.float64)
        self.g_win = np.zeros(self.n, np.float64)
        self.g_flat = np.zeros(self.n, np.float64)
        self.win_pay = np.zeros(self.n, np.float32)         # this frame's pay by the game, per player (info["win_pay"])
        self._late_m = []                                   # late rounds begun in this step: drawn after the round's reset
        self.win_tab, self.win_scale = None, 0.0
        self.ws_tab, self.ws_scale = None, 0.0               # (WIN_SHADOW) the same table, recorded only
        self.ws_p = np.full(self.M, 0.5, np.float64)
        self.win_shadow = np.zeros(self.n, np.float32)
        self.ws_flat = np.zeros(self.n, np.float32)
        if GAME_ON:
            self.stats["games"] = np.zeros(len(GAMES_COLS))
        self.g_ot = np.zeros(self.M, np.int64)     # (OVERTIME) overtime periods begun in match m's game
        if GAME_ON and True:
            self.stats["overtime"] = np.zeros(len(OT_COLS))
        if GAME_ON and (False or WIN_SHADOW):
            f_ = _paths.repo(S.WIN_CHANCE)
            with open(f_, encoding="utf-8") as fh_:
                wc_ = json.load(fh_)
            p_ = np.array(wc_["p"], np.float64)             # [time left][lead]
            left_, d_ = np.array(wc_["left_s"], np.float64), np.array(wc_["diffs"], np.int64)
            D_ = int(d_[-1])
            assert p_.shape == (len(left_), len(d_)) and np.array_equal(d_, np.arange(-D_, D_ + 1)), "win_chance.json: the table's shape"
            assert left_[0] == 0.0 and np.allclose(np.diff(left_), left_[1]) and abs(left_[-1] - GAME_LEN) < 1e-6, "win_chance.json: the time steps"
            assert np.abs(p_ + p_[:, ::-1] - 1.0).max() < 1e-9, "win_chance.json: p(-d) must be 1 - p(d)"
            assert np.array_equal(p_[0], np.where(d_ > 0, 1.0, np.where(d_ < 0, 0.0, 0.5))), "win_chance.json: 1 / 0.5 / 0 at the limit"
            assert (np.diff(p_, axis=1) >= 0).all() and p_[-1, D_ + 1] > 0.5, "win_chance.json: the chance must rise with the lead"
            if WIN_SHADOW:
                self.ws_tab = (p_, float(left_[1]), D_)
                self.ws_scale = 1.0 / (float(p_[-1, D_ + 1]) - 0.5)
                self.stats["win_shadow"] = np.zeros(len(WS_COLS))
        # (WIN_W / FADE_V, v0.5.1) the blend's own chance, kept up in every game whatever the switches (they are live)
        self.wb_tab, self.wb_scale = None, 0.0
        self.wb_p = np.full(self.M, 0.5, np.float64)
        self.wh_raw = np.zeros(self.n, np.float64)           # (1.9a, JUDGE_ITEMS) the head's win part of this frame: the judge with the items
        self.wh_off = np.zeros(self.M, np.float64)           # ... the items' part of the chance as last counted (the chance with them less without)
        self.wh_tick = np.full(self.M, -10, np.int64)        # ... the game's frame it was counted on (another than the frame before: a new start)
        self.ji_P = None                                     # (JUDGE_ITEMS) the items' numbers (sim/win_judge.py items_load)
        self._ir_nodes = None
        self.wb_raw = np.zeros(self.n, np.float64)           # this frame's win part at G = 1, per player
        self.wb_cb = np.zeros(self.n, np.float64)            # this frame's combat pay (frags, deaths, damage), per player
        self.wb_gm = np.zeros(self.n, bool)                  # this frame: a game under way in his match
        self.wb_left = np.zeros(self.M)                      # the seconds left the blend's chance read this frame, per match
        self.wsh_prev = np.full(self.M, np.nan)              # (WIN_SHAPE_K, v0.6.1) the first seat's PSI the frame before (nan: not kept)
        self.wsh_now = np.full(self.M, np.nan)               # ... and this frame's (for a round cut before the game's end)
        self.wsh_pay = np.zeros(self.n, np.float64)          # ... this frame's shaping, per player
        self.wb_judge = None                                 # (WIN_JUDGE) the judge's numbers, or None
        if GAME_ON:
            f_ = _paths.repo(S.WIN_CHANCE)
            if os.path.exists(f_):
                with open(f_, encoding="utf-8") as fh_:
                    wc_ = json.load(fh_)
                p_ = np.array(wc_["p"], np.float64)
                left_, d_ = np.array(wc_["left_s"], np.float64), np.array(wc_["diffs"], np.int64)
                D_ = int(d_[-1])
                assert p_.shape == (len(left_), len(d_)) and np.array_equal(d_, np.arange(-D_, D_ + 1)), "win_chance.json: the table's shape"
                assert left_[0] == 0.0 and np.allclose(np.diff(left_), left_[1]) and abs(left_[-1] - GAME_LEN) < 1e-6, "win_chance.json: the time steps"
                assert np.abs(p_ + p_[:, ::-1] - 1.0).max() < 1e-9, "win_chance.json: p(-d) must be 1 - p(d)"
                assert np.array_equal(p_[0], np.where(d_ > 0, 1.0, np.where(d_ < 0, 0.0, 0.5))), "win_chance.json: 1 / 0.5 / 0 at the limit"
                self.wb_tab = (p_, float(left_[1]), D_)
                self.wb_scale = 1.0 / (float(p_[-1, D_ + 1]) - 0.5)
                self.stats["win_blend"] = np.zeros(len(WB_COLS))
                if WIN_END:                                  # (WIN_END) games paid their result: count, |the term| summed, terms over 0.1 of a game
                    self.stats["win_end"] = np.zeros(3)
                if WIN_JUDGE:                               # (WIN_JUDGE) the judge in the table's place, its own scale
                    import win_judge as wj_
                    self.wb_judge = wj_.load(WIN_JUDGE)[0]
                    if JUDGE_ITEMS:                          # (1.9a) the head's judge reads the items' race
                        self.ji_P = wj_.items_load(JUDGE_ITEMS)
                    z1_, w0_, s0_ = np.ones(1), np.zeros((1, 3)), wj_.parts(np.full(1, wj_.SPAWN), np.zeros(1), np.zeros(1, bool))
                    p1_ = float(wj_.chance(self.wb_judge, z1_, z1_ * GAME_LEN, s0_, w0_, s0_, w0_)[0])
                    assert p1_ > 0.5, "WIN_JUDGE: a lead of 1 must be worth more than a level score"
                    self.wb_scale = 1.0 / (p1_ - 0.5)

    def _game_ok(self):
        """whole games are duels on a real map: not the test map's rooms, not a test room, not a group of more than two"""
        return GAME_ON and self.lab is None and self.fixed_kind is None and self._others_arr().shape[1] == 1

    def _game_rates(self):
        """round starts a second of playing time, by kind_p's shares: an ordinary game round, a whole game, a late round,
        and the other kinds together (aim, one weapon, movement)"""
        kp = np.asarray(self.kind_p, np.float64)
        return (float(kp[0]) * max(0.0, 1.0 - GAME_P - LATE_P - MOMENT_P) / self.round_len, float(kp[0]) * GAME_P / GAME_LEN,
                float(kp[0]) * LATE_P / LATE_LEN, float((kp[1:] / np.array([15.0, 15.0, self.move_len])).sum()))

    def _game_draw(self, m):
        """is match m's new round a whole game or a late round (by their shares of the playing time)? Then it begins here"""
        if not self._game_ok():
            return False
        if MOMENTS:                                          # (... or a round begun from a saved moment)
            return self._moment_draw(m)
        r0, rg, rl, rx = self._game_rates()
        if rg + rl <= 0:
            return False
        u = self.rng.random() * (r0 + rg + rl + rx)
        if u >= rg + rl:
            return False
        self._game_start(m, late=bool(u >= rg))
        return True

    def _game_start(self, m, late):
        """match m begins a whole game, or a late round of one (see GAME_P): both seats are networks with the game's
        spawn, every item lies there, clock and score at nothing. A late round's clock, score, stacks and item clocks
        are drawn after the round's reset (_late_start)"""
        q = self._seats(m)
        self.kind[m], self.mode[m] = NORMAL, -1
        self.game[m] = 2 if late else 1
        self.g_tick[m], self.round_t[m], self.g_p[m] = 0, 0.0, 0.5
        self.ws_p[m] = 0.5
        self.wb_p[m] = 0.5
        self.g_ot[m] = 0
        self.script[q], self.goal[q], self.frags_r[q], self.snd_t[q] = 0, -1, 0, 99.0
        self.hold_ahead[q] = False
        self.g_win[q], self.g_flat[q] = 0.0, 0.0
        for i in q:
            self.load_sets[int(i)] = ()                     # the game's spawn: machine gun and gauntlet
        self._spawn(int(q[0]), avoid=None)
        self._spawn(int(q[1]), avoid=self.w.state()[int(q[0]), :3])
        if (False or self.wb_judge is not None) and self.wb_tab is not None:    # (WIN_STACK, WIN_JUDGE) the blend's chance at the start with the spawned stacks
            self.wb_p[m] = float(self._wb_chance(m, GAME_LEN)[0])
        self.item_up[m], self.item_t[m] = True, 0.0
        self.contest_t[m] = -1.0
        if STAGGER_START and not late and self.stag_first[m]:      # (STAGGER_START) the match's first whole game: a drawn point of its clock
            t_ = int(self.stag_rng.integers(0, GAME_FRAMES + 1))
            self.g_tick[m], self.round_t[m] = t_, np.float32(t_ * DT)
            if self.win_tab is not None:
                self.g_p[m] = float(self._win_p(np.zeros(1), np.array([GAME_LEN - t_ * DT]))[0])
            if self.ws_tab is not None:
                self.ws_p[m] = float(self._win_p(np.zeros(1), np.array([GAME_LEN - t_ * DT]), tab=self.ws_tab)[0])
            if self.wb_tab is not None:
                self.wb_p[m] = float(self._wb_chance(m, GAME_LEN - t_ * DT)[0])
            self.stats["stagger"] += (1.0, t_ * DT)
        self._wsh_start(m, GAME_LEN - int(self.g_tick[m]) * DT)     # (WIN_SHAPE_K) PSI at the start, with the spawned stacks
        if not late:
            self.stag_first[m] = False
        self.stats["games"][15] += 1
        self._hd_game(q, 2 if late else 1)                  # (HEAD_EVENTS) the win label's game number
        if MOMENTS:
            self._moment_game(m, late)
        if late:
            self._late_m.append(int(m))

    def _late_start(self, m):
        """the late round of match m (see LATE_P): the clock at LATE_AT, a drawn score, the stacks that go with it and
        the items' clocks as in the middle of a game"""
        rng = self.rng
        q = [int(x) for x in self._seats(m)]
        d = int(rng.integers(-LATE_LEAD, LATE_LEAD + 1))    # the first seat's lead
        base = int(rng.integers(LATE_BASE[0], LATE_BASE[1] + 1))
        stacked = []
        for i, d_ in zip(q, (d, -d)):
            self.frags_r[i] = base + max(d_, 0)
            if rng.random() < 0.5 + LATE_STACK * d_:         # the leader more often has the stack
                stacked.append(i)
                self.hp[i] = float(rng.uniform(100.0, 200.0))       # (as the random stack of stack_p)
                self.armor[i] = float(rng.uniform(0.0, 150.0))
                for w_ in (RL, LG, RG):                      # (as the holder's start, the weapons the map has)
                    if w_ in self.map_weapons:
                        self.has[i, w_] = True
                        self.ammo[i, w_] = max(float(self.ammo[i, w_]), float(AMMO_MAX[w_]) * 0.4)
                self.first_wp[i] = True
        self.g_tick[m], self.round_t[m] = LATE_FRAME, LATE_AT
        self._es_set(np.array(q), slice(None), spawn=False)
        self.g_p[m] = float(self._win_p(d, GAME_LEN - LATE_AT)) if self.win_tab is not None else 0.5
        if self.ws_tab is not None:
            self.ws_p[m] = float(self._win_p(d, GAME_LEN - LATE_AT, tab=self.ws_tab))
        if self.wb_tab is not None:
            self.wb_p[m] = float(self._wb_chance(m, GAME_LEN - LATE_AT)[0])
        self._wsh_start(m, GAME_LEN - LATE_AT)               # (WIN_SHAPE_K) PSI with the drawn stacks
        for it in range(self.nI):
            kind, val, resp, cap, lab = self.item_def[it]
            p_ = LATE_DOWN[0] if lab in ("MH", "RA", "YA", "GA") else LATE_DOWN[1] if kind == "wp" else LATE_DOWN[2]
            if rng.random() >= p_:
                continue
            left = float(rng.uniform(0.0, resp))            # seconds until it is back
            self.item_up[m, it], self.item_t[m, it] = False, left
            who = stacked or q
            i = int(who[int(rng.integers(len(who)))])       # who took it: he knows when it is back
            self.v02_took[i, it] = resp - left
            if lab in ("MH", "RA"):
                self.it_t[i, 0 if lab == "MH" else 1] = resp - left
            for g, ri in enumerate(self.route_item):
                if ri == it and g < self.bel_t.shape[1]:
                    self.bel_t[i, g] = resp - left
                    if self.bel_prev is not None and self.bel_prev.shape[0] == self.M and g < self.bel_prev.shape[1]:
                        self.bel_prev[m, g] = False          # (not "taken since the last look": nobody hears it now)

    def _game_step(self, reward):
        """a frame of the whole games and late rounds: their clock, to the frame, and with WIN_PAY the change in each
        player's chance of winning the game since the frame before (this frame's frags and deaths are in the score)"""
        self.win_pay[:] = 0.0
        if WIN_SHADOW:
            self.win_shadow[:] = 0.0
        self.wb_raw[:] = 0.0
        self.wb_gm[:] = False
        self.wh_raw[:] = 0.0
        self.wsh_pay[:] = 0.0
        gm = np.nonzero(self.game > 0)[0]
        if not len(gm):
            return
        self.g_tick[gm] += 1
        self.round_t[gm] = (self.g_tick[gm] * DT).astype(np.float32)    # (a sum of float32 steps is frames off after ten minutes)
        ov_ = gm[self.g_tick[gm] > GAME_FRAMES]
        if len(ov_):
            self.round_t[ov_] = (self._ot_fold(self.g_tick[ov_]) * DT).astype(np.float32)
            self.stats["overtime"][4] += len(ov_)
        G = self.stats["games"]
        G[13] += int((self.game[gm] == 1).sum())
        G[14] += int((self.game[gm] == 2).sum())
        if self.wb_tab is not None:                          # (WIN_W / FADE_V) the win part at G = 1, kept up whatever the switches
            gb_ = self._others_arr().shape[1] + 1
            ab_, bb_ = gm * gb_, gm * gb_ + 1
            self.wb_gm[ab_], self.wb_gm[bb_] = True, True
            lb_ = GAME_LEN - self.g_tick[gm] * DT
            lb_ = np.where(self.g_tick[gm] > GAME_FRAMES, self._ot_left(self.g_tick[gm], self.round_t[gm]), lb_)
            if WIN_END:                                  # (WIN_END) a level limit frame that goes on: the next period's start
                lb_ = np.where(self._ot_goes_on(gm, ab_, bb_), OT_LEN, lb_)
            self.wb_left[:] = 0.0
            self.wb_left[gm] = lb_
            pb_ = self._wb_chance(gm, lb_)
            yb_ = self.wb_scale * (pb_ - self.wb_p[gm])
            self.wb_p[gm] = pb_
            self.wb_raw[ab_], self.wb_raw[bb_] = yb_, -yb_
            if self.ji_P is not None and self.wb_judge is not None:    # (1.9a, JUDGE_ITEMS) the head's: the same change, and the items' part's
                off_ = self._wb_items_off(gm, lb_)          # change since the frame before (a game's first counted frame: its base, no pay)
                cont_ = self.g_tick[gm] == self.wh_tick[gm] + 1
                yh_ = yb_ + self.wb_scale * np.where(cont_, off_ - self.wh_off[gm], 0.0)
                self.wh_off[gm], self.wh_tick[gm] = off_, self.g_tick[gm]
                self.wh_raw[ab_], self.wh_raw[bb_] = yh_, -yh_
            self.wsh_now[:] = np.nan
            self.wsh_prev[:] = np.nan                    # (off: forgotten; opened again it reads PSI afresh)
        if self.ws_tab is not None:                          # (WIN_SHADOW) what WIN_PAY would pay this frame: recorded, never paid
            gw_ = self._others_arr().shape[1] + 1
            aw_, bw_ = gm * gw_, gm * gw_ + 1
            lw_ = GAME_LEN - self.g_tick[gm] * DT
            lw_ = np.where(self.g_tick[gm] > GAME_FRAMES, self._ot_left(self.g_tick[gm], self.round_t[gm]), lw_)
            pw_ = self._win_p(self.frags_r[aw_] - self.frags_r[bw_], lw_, tab=self.ws_tab)
            yw_ = self.ws_scale * (pw_ - self.ws_p[gm])
            self.ws_p[gm] = pw_
            self.win_shadow[aw_], self.win_shadow[bw_] = yw_, -yw_
            WS_ = self.stats["win_shadow"]
            for q_ in (aw_, bw_):
                c_ = q_[self._counted(q_) & (self.script[q_] == 0)]
                WS_ += (float(self.win_shadow[c_].sum()), float(np.abs(self.win_shadow[c_]).sum()), float(self.ws_flat[c_].sum()),
                        float(np.abs(self.ws_flat[c_]).sum()), float(len(c_)), float((self.ws_flat[c_] != 0).sum()))
        if self.win_tab is None:
            return
        g_ = self._others_arr().shape[1] + 1
        a_, b_ = gm * g_, gm * g_ + 1
        left_ = GAME_LEN - self.g_tick[gm] * DT
        left_ = np.where(self.g_tick[gm] > GAME_FRAMES, self._ot_left(self.g_tick[gm], self.round_t[gm]), left_)
        p = self._win_p(self.frags_r[a_] - self.frags_r[b_], left_)
        pay = self.win_scale * (p - self.g_p[gm])
        self.g_p[gm] = p
        if self._wb_on():                                    # (WIN_W / FADE_V) the blend pays the win part in its place
            return
        reward[a_] += pay
        reward[b_] -= pay
        self.win_pay[a_], self.win_pay[b_] = pay, -pay
        self.g_win[a_] += pay
        self.g_win[b_] -= pay

    def _ot_left(self, tick, round_t):
        """(OVERTIME, WIN_PAY / WIN_SHADOW) the seconds left in the period for frames past the limit: the folded clock's, except
        on a period's last frame (tick GAME_FRAMES + k * OT_FRAMES), where the fold shows the next period's start (120 s) but
        the period is over: 0 there, so a game decided in overtime pays its outcome (1 / 0, a draw 0.5) on its last frame
        (until 2026-10-24 it read 120 s there: the last frame paid the wrong amount, even the wrong sign)"""
        last_ = (np.asarray(tick, np.int64) - GAME_FRAMES) % OT_FRAMES == 0
        return np.where(last_, 0.0, GAME_LEN - np.asarray(round_t).astype(np.float64))

    def _ot_fold(self, tick):
        """(OVERTIME) a game's frame past the limit as the plugin shows it: the last OT_LEN seconds again, period after
        period (frame GAME_FRAMES + k * OT_FRAMES, k >= 1, shows the period's start)"""
        return GAME_FRAMES - OT_FRAMES + (np.asarray(tick, np.int64) - GAME_FRAMES) % OT_FRAMES

    def _ot_ends(self, ends):
        """(OVERTIME) of the matches at their limit, a game with the score level goes on for another period (up to OT_CAP);
        a game in a period goes on to its end; the rest end"""
        OS = self.stats["overtime"]
        keep = []
        for m in ends:
            m = int(m)
            if self.game[m] not in OT_KINDS or (MOMENTS and int(self.g_end[m]) != GAME_FRAMES):
                keep.append(m)
                continue
            if self.g_tick[m] < GAME_FRAMES + OT_FRAMES * int(self.g_ot[m]):
                continue                                     # (in a period)
            q = self._seats(m)
            if self.frags_r[int(q[0])] == self.frags_r[int(q[1])] and self.g_ot[m] < OT_CAP:
                OS[0] += int(self.g_ot[m] == 0)
                OS[1] += 1
                self.g_ot[m] += 1
                continue
            keep.append(m)
        return np.array(keep, np.int64)

    def _ot_over(self, m):
        """(OVERTIME) a game that went to overtime is over: into the counters"""
        if self.g_ot[m] <= 0:
            return
        OS = self.stats["overtime"]
        q = self._seats(m)
        d = float(self.frags_r[int(q[0])] - self.frags_r[int(q[1])])
        OS[2 if d != 0 else 3] += 1
        if m * 2 >= self.M:
            OS[5] += 1
            OS[6 if d > 0 else 7 if d == 0 else 8] += 1
        self.g_ot[m] = 0

    def _ot_goes_on(self, gm, a_, b_):
        """(WIN_END) of the games gm (their seats a_, b_): on a limit frame (regulation's last or an overtime period's last)
        with the score level, the game goes on into another period (as _ot_ends decides it on this frame)"""
        t_ = self.g_tick[gm].astype(np.int64)
        lim_ = (t_ == GAME_FRAMES) | ((t_ > GAME_FRAMES) & ((t_ - GAME_FRAMES) % OT_FRAMES == 0))
        on_ = lim_ & (self.frags_r[a_] == self.frags_r[b_]) & np.isin(self.game[gm], OT_KINDS) & (self.g_ot[gm] < OT_CAP)
        if MOMENTS:
            on_ &= self.g_end[gm] == GAME_FRAMES
        return on_

    def _game_end(self, m):
        """the whole game or late round of match m is over, at the limit (level is a draw: no overtime): into the counters"""
        if WIN_END and self.wb_tab is not None:              # (WIN_END) the result, before anything is cleared
            self._wb_result(m)
        self._hd_result(m)                                   # (HEAD_EVENTS) the win label: the band of the final margin
        self._ot_over(m)
        if MOMENTS and self.game[m] > 2:                     # (a round begun from a saved moment: its own counters)
            return self._moment_end(m)
        q = self._seats(m)
        a_, b_ = int(q[0]), int(q[1])
        d = float(self.frags_r[a_] - self.frags_r[b_])
        G = self.stats["games"]
        G[0 if self.game[m] == 1 else 1] += 1
        G[2] += int(d == 0)
        if self.game[m] == 1:
            G[3] += float(self.frags_r[a_] + self.frags_r[b_])
        if m * 2 >= self.M:                                 # the trainer's league half: the first seat is his, the second the league's
            G[4] += 1
            G[5] += int(d > 0)
            G[6] += int(d == 0)
            G[7] += int(d < 0)
            G[8] += d
            G[9] += float(self.g_win[a_])
            G[10] += float(self.g_flat[a_])
        G[11] += abs(float(self.g_win[a_]))
        G[12] += abs(float(self.g_flat[a_]))
        self.game[m] = 0
        self.g_win[q], self.g_flat[q] = 0.0, 0.0

    # ---------------------------------------------------------------- rounds begun from saved moments (MID_START_P, SPAWN_START_P)
    def _moment_init(self, seed):
        """(MID_START_P, SPAWN_START_P) the books: the saved moments (spawn moments, mid-game moments: the newest are
        kept), the rounds to put in place at this step's end, per match the frame its game ends at and the frames of a
        whole game at which a mid-game moment is saved"""
        self.rng_mom = np.random.default_rng([abs(int(seed)), 0xC2])     # the draws' own random stream
        self.mom_bank = ([], [])
        self.mom_n = [0, 0]                                  # moments saved so far, by kind (the bank's oldest is replaced)
        self.mom_put = []
        self.mom_first = True                                # the second half of the matches: a spawn start's spawning player is the first seat
        self.g_end = np.full(self.M, GAME_FRAMES, np.int64)
        self.g_snap = np.full((self.M, MID_PER_GAME), -1, np.int64)
        self.stats["moments"] = np.zeros(len(MOMENT_COLS))
        self.rail_m = np.zeros(self.M, bool)                 # (RAIL_START_P) match m is in a rail start
        self.rail_pairs = None                               # ... the map's pairs of places (None: no rail starts here)
        self.pro_mo = None                                   # (PRO_START_P) the map's pro moments (None: no pro starts here)
        self.ppl_mo = None                                   # (PEOPLE_START_SHARE) the map's moments of people's duels (None: none)

    def _pro_start_init(self, bsp):
        """(PRO_START_P) the map's moments of the pros' duels (sim/pro_moments/<map>.npz; none: no pro starts here) and of
        people's (PEOPLE_START_SHARE: PEOPLE_MOMENTS_DIR/<map>.npz), each file's items matched to this simulator's (same
        class, within 48 units), the books"""
        self.stats["pro_start"] = np.zeros(len(PRO_START_COLS))
        self.stats["people_start"] = np.zeros(len(PEOPLE_START_COLS))
        self.pro_mm = np.zeros(self.M, bool)                 # match m is in a pro start
        self.pro_t0 = np.zeros(self.M, np.int64)             # ... the game's frame it began at
        self.pro_s0 = np.zeros(self.n, np.float32)           # ... each seat's score at its start
        self._pro_put = []
        if getattr(self, "lab", None) is not None:
            return
        mapn_ = os.path.splitext(os.path.basename(bsp))[0].lower() + ".npz"
        self.pro_mo = self._moments_load(os.path.join(_paths.SIM, "pro_moments", mapn_), "pro starts")
        if self.pro_mo is not None:
            self.pro_mean = self._moments_mean(self.pro_mo)
        self.ppl_mo = self._moments_load(os.path.join(PEOPLE_MOMENTS_DIR, mapn_), "people's starts")
        if self.ppl_mo is not None:
            self.ppl_mean = self._moments_mean(self.ppl_mo)
        self._gen_init(os.path.join(GEN_PLACES_DIR, mapn_))

    def _gen_init(self, f_):
        """(GEN_START_SHARE) the map's safe places and the pros' heat on them (none: no generated starts here), the books"""
        self.stats["gen_start"] = np.zeros(len(GEN_START_COLS))
        self.gen_pl, self.gen_bias, self.gen_bt, self.gen_bm = None, {}, -1e9, None
        self.gen_map = os.path.splitext(os.path.basename(f_))[0]
        if not os.path.exists(f_):
            return
        with np.load(f_) as z_:
            pos_, heat_ = z_["pos"].astype(np.float32), z_["heat"].astype(np.float64)
        if len(pos_) < 8:
            return
        self.gen_pl, self.gen_heat = pos_, heat_
        self.gen_near = {}                                   # (label -> the places his ways reach that item from quickly, its index)
        R_ = getattr(self, "route", None)
        node_ = None
        if R_ is not None:                                   # (each place's nearest point of the walking map)
            node_ = np.array([int(_norm(R_.nodes - p_, axis=1).argmin()) for p_ in pos_])
        for it in range(self.nI):
            lab_ = self.item_def[it][4]
            if lab_ and lab_ not in self.gen_near:
                if node_ is not None and it in self.route_item:
                    g_ = self.route_item.index(it)
                    ix_ = np.nonzero(R_.T[g_, node_] <= GEN_NEAR_S)[0]
                else:
                    ix_ = np.nonzero(_norm(pos_ - self.item_pos[it], axis=1) <= GEN_NEAR)[0]
                if len(ix_):
                    self.gen_near[lab_] = (ix_, it)
        self.gen_mean = float(GAME_LEN - 0.5 * (GEN_T_LO + GEN_T_HI))

    def _gen_bias_now(self):
        """(GEN_START_SHARE) the bias file, re-read when it changed (at most every GEN_RELOAD seconds); its place weights"""
        import time as _t
        now_ = _t.time()
        if now_ - self.gen_bt >= GEN_RELOAD:
            self.gen_bt = now_
            try:
                mt_ = os.path.getmtime(GEN_BIAS)
            except OSError:
                mt_ = None
            if mt_ != getattr(self, "gen_mt", None) or self.gen_bm is None:
                self.gen_mt = mt_
                b_ = {}
                if mt_ is not None:
                    try:
                        with open(GEN_BIAS, encoding="utf-8") as fh_:
                            b_ = json.load(fh_)
                    except (OSError, ValueError):
                        b_ = self.gen_bias                   # (a file being written: the last one stays)
                self.gen_bias = b_ if isinstance(b_, dict) else {}
                h_ = np.power(self.gen_heat, float(self.gen_bias.get("heat", 1.0)))
                h_ = h_ / h_.sum() if h_.sum() > 0 else np.full(len(h_), 1.0 / len(h_))
                u_ = float(_clip(self.gen_bias.get("uniform", 0.1), 0.0, 1.0))
                self.gen_bm = np.cumsum((1.0 - u_) * h_ + u_ / len(h_))
                self.stats["gen_start"][4] += 1
        return self.gen_bias

    def _gen_place(self, rng, among=None):
        c_ = self.gen_bm
        if among is not None:
            w_ = np.diff(np.concatenate([[0.0], c_]))[among]
            return int(among[min(len(among) - 1, int(np.searchsorted(np.cumsum(w_), rng.random() * w_.sum(), side="right")))])
        return min(len(c_) - 1, int(np.searchsorted(c_, rng.random() * c_[-1], side="right")))

    def _gen_moment(self):
        """(GEN_START_SHARE) a new generated moment in the moments' format (one row; the items in this simulator's order)"""
        rng, B = self.rng_mom, self._gen_bias_now()
        mb_ = (B.get("maps") or {}).get(self.gen_map) or {}
        own_b, hand_b, near_b = mb_.get("own") or {}, mb_.get("hand") or {}, mb_.get("near") or {}
        base_own = float(_clip(B.get("own", 0.5), 0.0, 1.0))
        clock = float(rng.uniform(GEN_T_LO, GEN_T_HI))
        tot = int(rng.poisson(clock / 60.0 * rng.uniform(1.0, 3.0)))
        a_ = int(rng.binomial(tot, rng.beta(2.5, 2.5)))
        P = dict(clock=np.array([clock], np.float32), score=np.array([[a_, tot - a_]], np.int16),
                 pos=np.zeros((1, 2, 3), np.float32), vel=np.zeros((1, 2, 3), np.float32), yaw=np.zeros((1, 2), np.float32),
                 pitch=np.zeros((1, 2), np.float32), hp=np.zeros((1, 2), np.float32), armor=np.zeros((1, 2), np.float32),
                 has=np.zeros((1, 2, NW), bool), ammo=np.zeros((1, 2, NW), np.int16), weapon=np.zeros((1, 2), np.int8),
                 life=np.zeros((1, 2), np.float32), est=np.zeros((1, 2), np.int8),
                 item_left=np.zeros((1, self.nI), np.float32), item_who=np.full((1, self.nI), -1, np.int8),
                 imap=np.arange(self.nI, dtype=np.int64))
        near_it, near_lab = -1, None                         # (the bias: the first seat near an item's spawn)
        labs_ = [l_ for l_ in near_b if l_ in self.gen_near]
        if labs_:
            ps_ = np.array([max(0.0, float(near_b[l_])) for l_ in labs_])
            if ps_.sum() > 0.6:
                ps_ = ps_ * (0.6 / ps_.sum())
            u_ = rng.random()
            c_ = np.cumsum(ps_)
            if u_ < c_[-1]:
                near_lab = labs_[int(np.searchsorted(c_, u_, side="right"))]
        if near_lab is not None:
            ix_, near_it = self.gen_near[near_lab]
            j0 = self._gen_place(rng, ix_)
        else:
            j0 = self._gen_place(rng)
        p0 = self.gen_pl[j0]
        cand_ = np.array([self._gen_place(rng) for _ in range(40)])
        d_ = _norm(self.gen_pl[cand_] - p0, axis=1)
        eye_ = np.array([0.0, 0.0, 26.0], np.float32)
        seen_ = self.w.lines(np.repeat((p0 + eye_)[None, :], len(cand_), 0), self.gen_pl[cand_] + eye_) >= 0.999
        ok_ = np.nonzero((d_ >= GEN_FAR) & ~seen_)[0]
        if len(ok_):
            j1 = int(cand_[ok_[0]])
        elif (~seen_).any():
            j1 = int(cand_[np.nonzero(~seen_)[0][int(np.argmax(d_[~seen_]))]])
        else:
            j1 = int(cand_[int(np.argmax(d_))])
        big_ = [w_ for w_ in self.map_weapons if w_ not in (MG, G)]
        GS_ = self.stats["gen_start"]
        for s_, j_ in enumerate((j0, j1)):
            P["pos"][0, s_] = self.gen_pl[j_]
            yaw_ = float(rng.uniform(-180.0, 180.0))
            P["yaw"][0, s_], P["pitch"][0, s_] = yaw_, float(rng.uniform(-15.0, 15.0))
            if rng.random() < 0.5:
                sp_, a2_ = float(rng.uniform(0.0, 320.0)), math.radians(float(rng.uniform(-180.0, 180.0)))
                P["vel"][0, s_, :2] = (sp_ * math.cos(a2_), sp_ * math.sin(a2_))
            u_ = rng.random()
            P["hp"][0, s_] = rng.uniform(25, 75) if u_ < 0.25 else rng.uniform(75, 125) if u_ < 0.70 else rng.uniform(125, 200)
            u_ = rng.random()
            P["armor"][0, s_] = 0.0 if u_ < 0.30 else rng.uniform(1, 50) if u_ < 0.60 else rng.uniform(50, 100) if u_ < 0.85 else rng.uniform(100, 200)
            has_ = P["has"][0, s_]
            has_[MG] = has_[G] = True
            for w_ in big_:
                pw_ = min(0.95, base_own + max(0.0, float(own_b.get(WEAPONS[w_].upper(), 0.0))))
                has_[w_] = rng.random() < pw_
            if s_ == 0 and near_lab is not None and self.item_def[near_it][0] == "wp":
                has_[int(self.item_def[near_it][1])] = rng.random() < 0.5     # (half: the pickup, half: its use)
            for w_ in np.nonzero(has_)[0]:
                if w_ != G:
                    P["ammo"][0, s_, w_] = int(round(float(rng.uniform(0.25, 1.0)) * float(AMMO_MAX[w_])))
            cand_ = [w_ for w_ in big_ if has_[w_]]
            wt_ = [max(0.0, float(hand_b.get(WEAPONS[w_].upper(), 1.0))) for w_ in cand_]
            cand_.append(MG)
            wt_.append(0.4)
            wt_ = np.array(wt_, np.float64)
            P["weapon"][0, s_] = cand_[min(len(cand_) - 1, int(np.searchsorted(np.cumsum(wt_), rng.random() * wt_.sum(), side="right")))]
            P["life"][0, s_] = float(rng.uniform(0.0, min(clock, 100.0)))
            GS_[2] += float(has_[big_].sum()) if big_ else 0.0
            GS_[3] += float(int(P["weapon"][0, s_]) != MG)
        for it in range(self.nI):
            resp_ = float(self.item_def[it][2])
            if it == near_it:
                continue                                     # (the item the bias put him near: it is there)
            if rng.random() >= 0.55:
                P["item_left"][0, it] = float(rng.uniform(0.0, resp_))
                if self.item_def[it][4] in ("MH", "RA", "YA"):
                    P["item_who"][0, it] = int(rng.random() < 0.5)
        GS_[0] += 1
        GS_[1] += float(near_lab is not None)
        return P

    @staticmethod
    def _moments_mean(P):
        return float(np.mean(GAME_LEN - P["clock"]))

    def _moments_load(self, f_, what):
        """a moments file (tools/pro_moments.py, tools/people_moments.py) as a dict with its items matched to this
        simulator's (imap), or None (no file, no moments, a big item not matched)"""
        if not os.path.exists(f_):
            return None
        z_ = np.load(f_)
        if not len(z_["clock"]):
            return None
        P = {k_: np.asarray(z_[k_]) for k_ in z_.files}
        cls_ = [e_["classname"] for e_ in self.w.entities if e_.get("classname") in ITEM_DEFS and "origin" in e_]
        fcls, fpos = [str(c_) for c_ in P["item_cls"]], P["item_pos"].astype(np.float32)
        imap = np.full(self.nI, -1, np.int64)
        used = set()
        for j_ in range(self.nI):
            cand = [c_ for c_ in range(len(fcls)) if fcls[c_] == cls_[j_] and c_ not in used]
            if cand:
                d_ = [float(_norm(fpos[c_] - self.item_pos[j_])) for c_ in cand]
                if min(d_) <= 48.0:
                    imap[j_] = cand[int(np.argmin(d_))]
                    used.add(int(imap[j_]))
        if (imap < 0).any() and any(self.item_def[j_][4] in ("MH", "RA", "YA") for j_ in np.nonzero(imap < 0)[0]):
            print("{}: the items of {} do not match this simulator's (a big item missing): none here".format(what, f_), flush=True)
            return None
        P["imap"] = imap
        P["item_left"] = P["item_left"].astype(np.float32)
        if "weight" in P:                                    # (MOMENT_WEIGHTED) the draw's running sum
            w_ = np.maximum(P["weight"].astype(np.float64), 0.0)
            P["wcum"] = np.cumsum(w_) if w_.sum() > 0 else None
        return P                                             # (a dict: no array of it is taken into a saved moment)

    def _pro_ok(self):
        """(PRO_START_P) this map has pro starts now: the pros' moments, or people's with PEOPLE_START_SHARE on"""
        return self.pro_mo is not None or (PEOPLE_START_SHARE > 0 and self.ppl_mo is not None) or (GEN_START_SHARE > 0 and getattr(self, "gen_pl", None) is not None)

    def _pro_mean_now(self):
        """(PRO_START_P) the starts' mean length (for the shares): the pros' as before, or the two sources' by the share"""
        g_ = GEN_START_SHARE if getattr(self, "gen_pl", None) is not None else 0.0
        if self.pro_mo is None and self.ppl_mo is None:
            return self.gen_mean
        s_ = PEOPLE_START_SHARE if self.ppl_mo is not None else 0.0
        if s_ <= 0:
            m_ = self.pro_mean
        elif self.pro_mo is None:
            m_ = self.ppl_mean
        else:
            m_ = (1.0 - s_) * self.pro_mean + s_ * self.ppl_mean
        return m_ if g_ <= 0 else (1.0 - g_) * m_ + g_ * self.gen_mean

    def _pro_pick(self, first=False):
        """(PRO_START_P) the source (0 the pros, 1 people: PEOPLE_START_SHARE) and the moment of a new pro start; with both
        switches off one draw, as before. first (MIX_FIRST, a match's first round): the moment for what is left of a pro start in
        progress (see MIX_FIRST)"""
        rng, src = self.rng_mom, 0
        P = self.ppl_mo if src else self.pro_mo
        if first:                                            # (MIX_FIRST) a pro start drawn by its length, a point of it drawn evenly,
            L_ = GAME_LEN - np.asarray(P["clock"], np.float64)   # the moment whose time left is nearest what is left at that point
            L_ = np.maximum(L_, 0.0)
            j_ = min(len(L_) - 1, int(np.searchsorted(np.cumsum(L_), rng.random() * L_.sum(), side="right")))
            left_ = rng.random() * L_[j_]
            return src, int(np.argmin(np.abs(L_ - left_)))
        k = int(rng.integers(len(P["clock"])))
        return src, k

    def _pro_start(self, m, k, src=0):
        """(PRO_START_P) match m, just begun as a whole game (its round's reset done), is put at pro moment k: which seat
        plays which pro drawn evenly; places, speeds, views, stacks, weapons, the score, the clock and the items as the
        moment has them; each seat knows the items its pro took (when they are back) and nothing of the enemy"""
        P, rng, PS_ = (self._gen_moment() if src == 2 else self.ppl_mo if src else self.pro_mo), self.rng_mom, self.stats["pro_start"]
        q = [int(x) for x in self._seats(m)]
        flip = int(rng.random() < 0.5)
        ok_w = np.zeros(NW, bool)
        ok_w[self.map_weapons] = True
        ok_w[MG] = ok_w[G] = True
        tick = int(min(GAME_FRAMES - 1, max(1, round(float(P["clock"][k]) / DT))))
        for j_, i in enumerate(q):
            s_ = j_ ^ flip                                   # (the pro this seat plays: 0 the demo's player, 1 his enemy)
            p_, v_ = P["pos"][k, s_].astype(np.float64), P["vel"][k, s_].astype(np.float64)
            yaw_, pit_ = float(P["yaw"][k, s_]), float(_clip(P["pitch"][k, s_], -89.0, 89.0))
            self.w.reset(i, (p_[0], p_[1], p_[2]), (v_[0], v_[1], v_[2]), yaw_)
            self.yaw[i], self.pitch[i] = yaw_, pit_
            self.hp[i] = float(_clip(P["hp"][k, s_], 1.0, 200.0))
            self.armor[i] = float(_clip(P["armor"][k, s_], 0.0, 200.0))
            has_ = P["has"][k, s_].astype(bool) & ok_w
            has_[MG] = has_[G] = True
            self.has[i] = has_
            self.ammo[i] = np.where(has_, np.minimum(P["ammo"][k, s_].astype(np.float32), AMMO_MAX), 0.0)
            self.ammo[i, G] = 0.0
            w_ = int(P["weapon"][k, s_])
            self.weapon[i] = w_ if 0 <= w_ < NW and has_[w_] else MG
            self.life_t[i] = float(max(0.0, P["life"][k, s_]))
            self.first_wp[i] = bool(has_[[RL, RG, LG, SG, GL, PG, HMG]].any())
            self.mv[i], self.cmd[i] = 0.0, 0.0
            self.hb[i] = 0.0
            self.h6[i] = 0.0
            self.h7[i] = 0.0
            self.jump_held[i] = False
            self.walk_last[i] = False
            self._air_land_f[i] = -1
            self.turn_dir[i], self.rev_wait[i] = 0.0, 0.0
            self.cool[i], self.fire_cd[i] = 0.0, 0.0
            self.fire_q[i] = False
            self.zoom[i], self.duck[i] = False, False
            self.ra[i] = False
            self.vis_run[i], self.acquired[i], self.visible[i] = 0, False, False
            self.frags_r[i] = float(P["score"][k, s_])
            self.pro_s0[i] = self.frags_r[i]
            if bool(self._counted(i)):
                PS_[14] += 1
                PS_[15] += float(P["est"][k, s_] > 0)
                if src == 1:                                 # (PEOPLE_START_SHARE) seat 1 of a people's moment is the person
                    self.stats["people_start"][1] += 1
                    self.stats["people_start"][2] += float(s_ == 1)
        qa = np.array(q)
        self.g_tick[m], self.round_t[m] = tick, np.float32(tick * DT)
        self.game[m] = PRO_KIND
        self._hd_game(qa, PRO_KIND)                          # (HEAD_EVENTS) the win label's game number
        self.g_end[m] = GAME_FRAMES
        self.g_snap[m] = -1                                  # (no moment is saved from it)
        self.g_ot[m] = 0
        self.stats["games"][15] -= 1                         # (_game_start counted a whole game begun)
        d = int(self.frags_r[q[0]] - self.frags_r[q[1]])
        self.g_p[m] = float(self._win_p(d, GAME_LEN - tick * DT)) if self.win_tab is not None else 0.5
        if self.ws_tab is not None:
            self.ws_p[m] = float(self._win_p(d, GAME_LEN - tick * DT, tab=self.ws_tab))
        if self.wb_tab is not None:
            self.wb_p[m] = float(self._wb_chance(m, GAME_LEN - tick * DT)[0])
        self._wsh_start(m, GAME_LEN - tick * DT)             # (WIN_SHAPE_K) PSI with the start's stacks
        im_, L_, W_ = P["imap"], P["item_left"][k], P["item_who"][k]
        for it in range(self.nI):
            c_ = int(im_[it])
            left = float(L_[c_]) if c_ >= 0 else 0.0
            resp = float(self.item_def[it][2])
            left = min(max(left, 0.0), resp)
            self.item_up[m, it], self.item_t[m, it] = left <= 0.0, left
            if left <= 0.0:
                continue
            for g, ri in enumerate(self.route_item):         # (not "taken since the last look": nobody hears it now)
                if ri == it and self.bel_prev is not None and self.bel_prev.shape[0] == self.M and g < self.bel_prev.shape[1]:
                    self.bel_prev[m, g] = False
            who = int(W_[c_]) if c_ >= 0 else -1
            if who < 0:
                continue
            i = q[who ^ flip]                                # (the seat that plays the pro who took it: he knows when it is back)
            lab = self.item_def[it][4]
            self.v02_took[i, it] = resp - left
            if lab in ("MH", "RA"):
                self.it_t[i, 0 if lab == "MH" else 1] = resp - left
            for g, ri in enumerate(self.route_item):
                if ri == it and g < self.bel_t.shape[1]:
                    self.bel_t[i, g] = resp - left
        self._es_set(qa, slice(None), spawn=False)
        for h_ in self.opp_hist:                             # (what was on its way to his eyes was of the spawn places)
            h_[1][qa] = False
        for q_ in getattr(self, "v02_q", ()):
            q_[0][qa] = False
            q_[1][qa] = False
        self.pro_mm[m] = True
        self.pro_t0[m] = tick
        PS_[0] += 1
        if src == 1:
            self.stats["people_start"][0] += 1
        PS_[13] += abs(float(d))
        PS_[16] += tick * DT

    def _fight_start(self, m):
        """(2.2b, FIGHT_START_P) match m, just put at a pro moment by _pro_start, becomes the moment just after a frag: one seat (drawn
        evenly) keeps the moment's place, stack and weapons and has the frag added to his score; the other comes back fresh (the spawn's
        health, no armor, the machine gun and the gauntlet only) at a spawn point by the measured rule (_spawn: the far half of the points
        from the enemy). The win chance's base is read again after it. Counters: stats["fight_start"] (begun, his seat the survivor)"""
        q = [int(x) for x in self._seats(m)]
        if len(q) != 2:
            return
        j = int(self.rng_mom.random() < 0.5)
        win_, new_ = q[j], q[1 - j]
        self._spawn(new_, self.state[win_, :3].copy())
        self.has[new_] = False
        self.has[new_, MG] = self.has[new_, G] = True
        self.ammo[new_] = 0.0
        self.ammo[new_, MG] = 100.0
        self.weapon[new_] = MG
        self.life_t[new_], self.first_wp[new_] = 0.0, False
        self.frags_r[win_] += 1.0
        if self._counted(win_) or self._counted(new_):
            fs_ = self.stats.setdefault("fight_start", np.zeros(2))
            fs_[0] += 1.0
            fs_[1] += float(bool(self._counted(win_)))
        qa = np.array(q)
        tick = int(self.g_tick[m])
        d = int(self.frags_r[q[0]] - self.frags_r[q[1]])
        self.g_p[m] = float(self._win_p(d, GAME_LEN - tick * DT)) if self.win_tab is not None else 0.5
        if self.ws_tab is not None:
            self.ws_p[m] = float(self._win_p(d, GAME_LEN - tick * DT, tab=self.ws_tab))
        if self.wb_tab is not None:
            self.wb_p[m] = float(self._wb_chance(m, GAME_LEN - tick * DT)[0])
        self._wsh_start(m, GAME_LEN - tick * DT)
        self._es_set(qa, slice(None), spawn=False)
        self._replaced = True

    def _moment_game(self, m, late):
        """a whole game or a late round begins in match m: its limit, and a whole game's frames for the mid-game moments"""
        self.g_end[m] = GAME_FRAMES
        self.g_snap[m] = -1
        if not late:
            self.g_snap[m] = self.rng_mom.integers(int(round(MID_LO / DT)), int(round(MID_HI / DT)) + 1, MID_PER_GAME)

    def _moment_draw(self, m):
        """match m's new round: a whole game, a late round, a mid-game start or a spawn start (by their shares of the
        playing time), or none of them. A start from a moment is put in place at this step's end (_moment_step)"""
        r0, rg, rl, rx = self._game_rates()
        kp0 = float(self.kind_p[0])
        rm, rs = kp0 * MID_START_P / MID_MEAN, kp0 * SPAWN_START_P / SPAWN_START_LEN
        rr = kp0 * RAIL_START_P / RAIL_MEAN if self.rail_pairs is not None else 0.0     # (RAIL_START_P: rail range starts)
        rp = kp0 * (PRO_START_P + FIGHT_START_P) / self._pro_mean_now() if PRO_START_P > 0 and self._pro_ok() else 0.0     # (PRO_START_P: pro starts; 2.2b: FIGHT_START_P)
        first_ = MIX_FIRST and bool(self.mix_first[m])       # (MIX_FIRST) the match's first round: each kind by its share of the time
        if first_:
            self.mix_first[m] = False
            r0, rg, rl, rx = r0 * self.round_len, rg * GAME_LEN, rl * LATE_LEN, float(np.asarray(self.kind_p, np.float64)[1:].sum())
            rm, rs, rr = rm * MID_MEAN, rs * SPAWN_START_LEN, rr * RAIL_MEAN
            rp = rp * self._pro_mean_now() if rp > 0 else 0.0
        if rg + rl + rm + rs + rr + rp <= 0:
            return False
        u = self.rng.random() * (r0 + rg + rl + rx + rm + rs + rr + rp)
        if u >= rg + rl + rm + rs + rr + rp:
            return False
        if u < rg + rl:
            self._game_start(m, late=bool(u >= rg))
            return True
        if u >= rg + rl + rm + rs + rr:                      # (PRO_START_P) a pro start: a whole game's start, then the moment
            self._game_start(m, late=False)                  # (after the round's reset: _pro_start)
            fs_ = FIGHT_START_P > 0 and self.rng_mom.random() < FIGHT_START_P / (PRO_START_P + FIGHT_START_P)    # (2.2b: a fight start)
            self._pro_put.append((int(m),) + self._pro_pick(first_)[::-1] + ((True,) if fs_ else ()))     # (m, moment, source: PEOPLE_START_SHARE)
            return True
        kd = 3 if u < rg + rl + rm else 4 if u < rg + rl + rm + rs else 5
        bank = self.mom_bank[0 if kd == 4 else 1]            # (the bank: spawn moments, mid-game moments; a rail start: a mid moment)
        if kd == 4 and self.mom_first and m * 2 >= self.M:   # (the first seat is his there: he is the one who spawns)
            bank = [b_ for b_ in bank if b_["who"] == 0]
        if not bank:                                         # nothing saved yet (a process's first minutes): a whole game or one of
            self.stats["moments" if kd < 5 else "rail_start"][4 if kd < 5 else 1] += 1     # the other kinds, by their shares of the time (drawn by the rates the
            kp = np.asarray(self.kind_p, np.float64)         # short kinds would take nearly every start, and a whole game at every
            oth = kp0 * max(0.0, 1.0 - GAME_P - LATE_P - MOMENT_P) + float(kp[1:].sum())      # ask would leave none for later)
            if self.rng_mom.random() * (kp0 * GAME_P + oth) >= kp0 * GAME_P:
                return False
            self._game_start(m, late=False)
            return True
        self.mom_put.append((int(m), bank[int(self.rng_mom.integers(len(bank)))], kd))
        return True

    def _moment_names(self):
        """the arrays a moment holds, by name: a row a player, a row a match (see MOMENT_STATIC for what it leaves)"""
        P, Q = [], []
        for k_, v_ in self.__dict__.items():
            if isinstance(v_, np.ndarray) and v_.ndim >= 1 and k_ not in MOMENT_STATIC:
                if v_.shape[0] == self.n:
                    P.append(k_)
                elif v_.shape[0] == self.M:
                    Q.append(k_)
        return P, Q

    def _moment_take(self, m, obs, who=-1):
        """the moment of match m as it stands at this step's end (obs: the inputs just made)"""
        q = self._seats(m)
        P, Q = self._moment_names()
        return dict(q0=int(q[0]), who=int(who), tick=int(self.g_tick[m]), obs=obs[q].copy(),
                    P={k_: getattr(self, k_)[q].copy() for k_ in P},
                    Q={k_: np.array(getattr(self, k_)[m], copy=True) for k_ in Q},
                    H={k_: [tuple(np.array(a_[q], copy=True) for a_ in f_) for f_ in getattr(self, k_)] for k_ in MOMENT_HIST if hasattr(self, k_)},
                    load=[self.load_sets[int(i)] for i in q])

    def _moment_set(self, m, mo, obs):
        """match m becomes the saved moment mo: its players' and its own rows of every array, the delayed sightings, the
        bodies in the movement library (place, speed, view), the inputs of that frame"""
        q = self._seats(m)
        off = int(q[0]) - mo["q0"]
        for k_, v_ in mo["P"].items():
            a_ = getattr(self, k_, None)
            if isinstance(a_, np.ndarray) and a_.shape[0] == self.n and a_.shape[1:] == v_.shape[1:]:
                a_[q] = np.where(v_ >= 0, v_ + off, v_) if k_ in ("shot_src", "pain_src") else v_      # (a player's number: the new seats')
        for k_, v_ in mo["Q"].items():
            a_ = getattr(self, k_, None)
            if isinstance(a_, np.ndarray) and a_.shape[0] == self.M and a_.shape[1:] == v_.shape:
                a_[m] = v_
        for k_, fr_ in mo["H"].items():
            L = getattr(self, k_, None)
            if L is not None and len(L) == len(fr_):         # (as many frames on their way as then: always, but in a simulator's first frames)
                for f_, g_ in zip(L, fr_):
                    for a_, v_ in zip(f_, g_):
                        a_[q] = v_
        hb_ = getattr(self, "hand_buf", None)
        if hb_ is not None:                                  # (the hand statistics' frames on their way belong to the round that ended)
            hb_[:, q] = -1
        for j_, i in enumerate(q):
            self.load_sets[int(i)] = mo["load"][j_]
            s_ = mo["P"]["state"][j_]
            self.w.reset(int(i), (float(s_[0]), float(s_[1]), float(s_[2])), (float(s_[3]), float(s_[4]), float(s_[5])), float(s_[7]))
        obs[q] = mo["obs"]

    def _moment_step(self, obs, done, died, info):
        """a step's end: the rounds drawn from a saved moment are put in place (and the inputs returned are that
        moment's), then this frame's moments are saved"""
        MS = self.stats["moments"]
        if self.mom_put:
            qq = []
            for m, mo, kd in self.mom_put:
                self._moment_set(m, mo, obs)
                if kd == 5:                                  # (RAIL_START_P) a rail start: a mid-game start's frames, at long range
                    self.game[m] = RAIL_KIND                 # (to the limit: a mid-game start's kind; RAIL_START_LEN: a spawn start's)
                    self._hd_game(self._seats(m), RAIL_KIND)
                    self.g_end[m] = GAME_FRAMES if RAIL_START_LEN <= 0 else min(GAME_FRAMES, int(self.g_tick[m]) + RAIL_FRAMES)
                    self.g_snap[m] = -1
                    self.g_ot[m] = 0
                    self._rail_place(m)
                    qq += [int(i) for i in self._seats(m)]
                    continue
                self.game[m] = kd                            # 3 a mid-game start, 4 a spawn start
                self._hd_game(self._seats(m), kd)            # (HEAD_EVENTS) the win label's game number
                self.g_end[m] = GAME_FRAMES if kd == 3 else min(GAME_FRAMES, int(self.g_tick[m]) + SPAWN_FRAMES)
                self.g_snap[m] = -1
                self.g_ot[m] = 0
                MS[kd - 3] += 1
                qq += [int(i) for i in self._seats(m)]
            self.mom_put = []
            if info.get("aux") is not None:                  # (the truth of the frame for --aux: the moment's, not the ended round's)
                info["aux"][qq] = self.aux()[qq]
            if "hand_lab" in info:
                info["hand_lab"][qq] = self.hand_lab[qq]
        nr_ = ~self.rail_m if PRO_START_P <= 0 else ~(self.rail_m | self.pro_mm)     # (rail starts and pro starts count apart)
        MS[5:7] += (float(((self.game == 3) & nr_).sum()), float(((self.game == 4) & nr_).sum()))
        if PRO_START_P > 0 and self.pro_mm.any():            # (PRO_START_P) the pro starts' frames
            PS_ = self.stats["pro_start"]
            PS_[2] += float(self.pro_mm.sum())
            PS_[3] += float((self.pro_mm & ((self.g_tick - self.pro_t0) * DT < PRO_EARLY)).sum())
        if self.rail_m.any():                                # (RAIL_START_P) the rail starts' frames
            RS = self.stats["rail_start"]
            RS[3] += float(self.rail_m.sum())
            RS[4] += float((self.rail_m & ((self.g_tick - self.rail_t0) * DT < RAIL_EARLY)).sum())
        bok = getattr(self, "v02_bel_ok", None)
        g_ = self._others_arr().shape[1] + 1
        for v in np.nonzero((self.rsp_born) & ~done)[0]:    # a respawn in a whole game or a mid-game start: the spawn moment
            m = self._match_of(v)
            if self.game[m] not in (1, 3) or self.rail_m[m] or (PRO_START_P > 0 and self.pro_mm[m]):   # (not from a rail or pro start)
                continue
            if True and self.g_tick[m] >= GAME_FRAMES:  # (OVERTIME) moments are taken before the limit only
                continue
            MS[9] += 1
            if bok is None or not bool(bok[v]):
                continue
            else:
                MS[10] += 1
            self._moment_keep(0, self._moment_take(m, obs, who=int(v) % g_))
            MS[7] += 1
        for m in np.nonzero((self.game == 1) & (self.g_snap == self.g_tick[:, None]).any(1))[0]:
            self._moment_keep(1, self._moment_take(int(m), obs))
            MS[8] += 1

    def _moment_keep(self, kd, mo):
        bank, cap = self.mom_bank[kd], (SPAWN_BANK, MID_BANK)[kd]
        if len(bank) < cap:
            bank.append(mo)
        else:
            bank[self.mom_n[kd] % cap] = mo
        self.mom_n[kd] += 1

    def _moment_end(self, m):
        """the round of match m that began from a saved moment is over: a mid-game start at the game's limit (its result
        counts from the saved score), a spawn start after its seconds"""
        q = self._seats(m)
        MS = self.stats["moments"]
        kd = int(self.game[m])
        if PRO_START_P > 0 and self.pro_mm[m]:               # (PRO_START_P) a pro start: its own counters
            PS_ = self.stats["pro_start"]
            PS_[1] += 1
            got_ = self.frags_r[q] - self.pro_s0[q]
            PS_[8] += float(got_.sum())
            cq_ = self._counted(q)
            PS_[9] += float(got_[cq_].sum())
            if got_.sum() > 0:
                PS_[18] += 1
                PS_[17] += float(got_[cq_].sum() / got_.sum()) if cq_.sum() == 1 else 0.5
            if m * 2 >= self.M:
                d = float(self.frags_r[int(q[0])] - self.frags_r[int(q[1])])
                PS_[4] += 1
                PS_[5 if d > 0 else 6 if d == 0 else 7] += 1
            self.pro_mm[m] = False
            self.game[m] = 0
            self.g_win[q], self.g_flat[q] = 0.0, 0.0
            return
        if self.rail_m[m]:                                   # (RAIL_START_P) a rail start: its own counters
            RS = self.stats["rail_start"]
            RS[2] += 1
            if m * 2 >= self.M:
                d = float(self.frags_r[int(q[0])] - self.frags_r[int(q[1])])
                RS[19] += 1
                RS[20 if d > 0 else 21 if d == 0 else 22] += 1
            self.rail_m[m] = False
            self.rail_shot[q] = False
            self.game[m] = 0
            self.g_win[q], self.g_flat[q] = 0.0, 0.0
            return
        MS[kd - 1] += 1
        if kd == 3 and m * 2 >= self.M:
            d = float(self.frags_r[int(q[0])] - self.frags_r[int(q[1])])
            MS[11] += 1
            MS[12 if d > 0 else 13 if d == 0 else 14] += 1
        self.game[m] = 0
        self.g_win[q], self.g_flat[q] = 0.0, 0.0

