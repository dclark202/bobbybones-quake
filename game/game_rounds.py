"""(carry stage 4) the rounds: whole games, overtime, the pros' starts and the other starts: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_rounds_end import GameRoundsEndPart  # noqa: E402
import events as _events  # noqa: E402  (W-101: the list of what he perceived)


class GameRoundsPart(GameRoundsEndPart):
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
        self.win_tab, self.win_scale = None, 0.0
        self.ws_tab, self.ws_scale = None, 0.0               # (WIN_SHADOW) the same table, recorded only
        self.ws_p = np.full(self.M, 0.5, np.float64)
        self.win_shadow = np.zeros(self.n, np.float32)
        self.ws_flat = np.zeros(self.n, np.float32)
        if GAME_ON:
            self.stats["games"] = np.zeros(len(GAMES_COLS))
        self.g_ot = np.zeros(self.M, np.int64)     # overtime periods begun in match m's game
        if GAME_ON:
            self.stats["overtime"] = np.zeros(len(OT_COLS))
        if GAME_ON and WIN_SHADOW:
            chance_path = _paths.repo(S.WIN_CHANCE)
            with open(chance_path, encoding="utf-8") as chance_file:
                chance_json = json.load(chance_file)
            chance_table = np.array(chance_json["p"], np.float64)             # [time left][lead]
            left_s, leads = np.array(chance_json["left_s"], np.float64), np.array(chance_json["diffs"], np.int64)
            max_lead = int(leads[-1])
            assert chance_table.shape == (len(left_s), len(leads)) and np.array_equal(
                leads, np.arange(-max_lead, max_lead + 1)
            ), "win_chance.json: the table's shape"
            assert (
                left_s[0] == 0.0 and np.allclose(np.diff(left_s), left_s[1]) and abs(left_s[-1] - GAME_LEN) < 1e-6
            ), "win_chance.json: the time steps"
            assert np.abs(chance_table + chance_table[:, ::-1] - 1.0).max() < 1e-9, "win_chance.json: p(-d) must be 1 - p(d)"
            assert np.array_equal(
                chance_table[0], np.where(leads > 0, 1.0, np.where(leads < 0, 0.0, 0.5))
            ), "win_chance.json: 1 / 0.5 / 0 at the limit"
            assert (np.diff(chance_table, axis=1) >= 0).all() and chance_table[-1, max_lead + 1] > 0.5, (
                "win_chance.json: the chance must rise with the lead"
            )
            if WIN_SHADOW:
                self.ws_tab = (chance_table, float(left_s[1]), max_lead)
                self.ws_scale = 1.0 / (float(chance_table[-1, max_lead + 1]) - 0.5)
                self.stats["win_shadow"] = np.zeros(len(WS_COLS))
        # (WIN_W / FADE_V) the blend's own chance, kept up in every game whatever the switches (they are live)
        self.wb_tab, self.wb_scale = None, 0.0
        self.wb_p = np.full(self.M, 0.5, np.float64)
        self.wh_raw = np.zeros(self.n, np.float64)           # (JUDGE_ITEMS) the head's win part of this frame: the judge with the items
        self.wh_off = np.zeros(self.M, np.float64)           # ... the items' part of the chance as last counted (the chance with them less without)
        self.wh_tick = np.full(self.M, -10, np.int64)        # ... the game's frame it was counted on (another than the frame before: a new start)
        self.ji_P = None                                     # (JUDGE_ITEMS) the items' numbers (sim/win_judge.py items_load)
        self._ir_nodes = None
        self.wb_raw = np.zeros(self.n, np.float64)           # this frame's win part at G = 1, per player
        self.wb_cb = np.zeros(self.n, np.float64)            # this frame's combat pay (frags, deaths, damage), per player
        self.wb_gm = np.zeros(self.n, bool)                  # this frame: a game under way in his match
        self.wb_left = np.zeros(self.M)                      # the seconds left the blend's chance read this frame, per match
        self.wsh_prev = np.full(self.M, np.nan)              # (WIN_SHAPE_K) the first seat's PSI the frame before (nan: not kept)
        self.wsh_now = np.full(self.M, np.nan)               # ... and this frame's (for a round cut before the game's end)
        self.wsh_pay = np.zeros(self.n, np.float64)          # ... this frame's shaping, per player
        self.wb_judge = None                                 # (WIN_JUDGE) the judge's numbers, or None
        if GAME_ON:
            chance_path = _paths.repo(S.WIN_CHANCE)
            if os.path.exists(chance_path):
                with open(chance_path, encoding="utf-8") as chance_file:
                    chance_json = json.load(chance_file)
                chance_table = np.array(chance_json["p"], np.float64)
                left_s, leads = np.array(chance_json["left_s"], np.float64), np.array(chance_json["diffs"], np.int64)
                max_lead = int(leads[-1])
                assert chance_table.shape == (len(left_s), len(leads)) and np.array_equal(
                    leads, np.arange(-max_lead, max_lead + 1)
                ), "win_chance.json: the table's shape"
                assert (
                    left_s[0] == 0.0 and np.allclose(np.diff(left_s), left_s[1]) and abs(left_s[-1] - GAME_LEN) < 1e-6
                ), "win_chance.json: the time steps"
                assert np.abs(chance_table + chance_table[:, ::-1] - 1.0).max() < 1e-9, "win_chance.json: p(-d) must be 1 - p(d)"
                assert np.array_equal(
                    chance_table[0], np.where(leads > 0, 1.0, np.where(leads < 0, 0.0, 0.5))
                ), "win_chance.json: 1 / 0.5 / 0 at the limit"
                self.wb_tab = (chance_table, float(left_s[1]), max_lead)
                self.wb_scale = 1.0 / (float(chance_table[-1, max_lead + 1]) - 0.5)
                self.stats["win_blend"] = np.zeros(len(WB_COLS))
                if WIN_END:                                  # (WIN_END) games paid their result: count, |the term| summed, terms over 0.1 of a game
                    self.stats["win_end"] = np.zeros(3)
                if WIN_JUDGE:                               # (WIN_JUDGE) the judge in the table's place, its own scale
                    import win_judge as wj_
                    self.wb_judge = wj_.load(WIN_JUDGE)[0]
                    if JUDGE_ITEMS:                          # the head's judge reads the items' race
                        self.ji_P = wj_.items_load(JUDGE_ITEMS)
                    lead_one, weapons_none, stack_spawn = (
                        np.ones(1),
                        np.zeros((1, 3)),
                        wj_.parts(np.full(1, wj_.SPAWN), np.zeros(1), np.zeros(1, bool)),
                    )
                    lead_one_chance = float(
                        wj_.chance(self.wb_judge, lead_one, lead_one * GAME_LEN, stack_spawn, weapons_none, stack_spawn, weapons_none)[0]
                    )
                    assert lead_one_chance > 0.5, "WIN_JUDGE: a lead of 1 must be worth more than a level score"
                    self.wb_scale = 1.0 / (lead_one_chance - 0.5)

    def _game_ok(self):
        """whole games are duels on a real map: not the test map's rooms, not a test room, not a group of more than two"""
        return GAME_ON and self._others_arr().shape[1] == 1

    def _game_rates(self):
        """round starts a second of playing time, by kind_p's shares: an ordinary game round, a whole game, and the other
        kinds together (aim, one weapon, movement)"""
        kp = np.asarray(self.kind_p, np.float64)
        return (float(kp[0]) * max(0.0, 1.0 - GAME_P - MOMENT_P) / self.round_len, float(kp[0]) * GAME_P / GAME_LEN,
                float((kp[1:] / np.array([15.0, 15.0, self.move_len])).sum()))

    def _game_draw(self, m):
        """is match m's new round a whole game (by its share of the playing time)? Then it begins here"""
        if not self._game_ok():
            return False
        if MOMENTS:                                          # (... or a pro start)
            return self._moment_draw(m)
        r0, rg, rx = self._game_rates()
        if rg <= 0:
            return False
        u = float(self.dice_mu("whole game drawn", [m])[0]) * (r0 + rg + rx)
        if u >= rg:
            return False
        self._game_start(m)
        return True

    def _game_start(self, m):
        """match m begins a whole game (see GAME_P): both seats are networks with the game's spawn, every item lies there,
        clock and score at nothing"""
        q = self._seats(m)
        self.kind[m], self.mode[m] = NORMAL, -1
        self.game[m] = 1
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
        if self.wb_judge is not None and self.wb_tab is not None:    # (WIN_JUDGE) the blend's chance at the start with the spawned stacks
            self.wb_p[m] = float(self._wb_chance(m, GAME_LEN)[0])
        self.item_up[m], self.item_t[m] = True, 0.0
        self.contest_t[m] = -1.0
        if STAGGER_START and self.stag_first[m]:          # (STAGGER_START) the match's first whole game: a drawn point of its clock
            t_ = int(self.dice_view("staggered start", match=m).integers(0, GAME_FRAMES + 1))
            self.g_tick[m], self.round_t[m] = t_, np.float32(t_ * DT)
            if self.win_tab is not None:
                self.g_p[m] = float(self._win_p(np.zeros(1), np.array([GAME_LEN - t_ * DT]))[0])
            if self.ws_tab is not None:
                self.ws_p[m] = float(self._win_p(np.zeros(1), np.array([GAME_LEN - t_ * DT]), tab=self.ws_tab)[0])
            if self.wb_tab is not None:
                self.wb_p[m] = float(self._wb_chance(m, GAME_LEN - t_ * DT)[0])
            self.stats["stagger"] += (1.0, t_ * DT)
        self._wsh_start(m, GAME_LEN - int(self.g_tick[m]) * DT)     # (WIN_SHAPE_K) PSI at the start, with the spawned stacks
        self.stag_first[m] = False
        self.stats["games"][15] += 1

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
        games = np.nonzero(self.game > 0)[0]
        if not len(games):
            return
        self.g_tick[games] += 1
        self.round_t[games] = (self.g_tick[games] * DT).astype(np.float32)    # (a sum of float32 steps is frames off after ten minutes)
        overtime_m = games[self.g_tick[games] > GAME_FRAMES]
        if len(overtime_m):
            self.round_t[overtime_m] = (self._ot_fold(self.g_tick[overtime_m]) * DT).astype(np.float32)
            self.stats["overtime"][4] += len(overtime_m)
        game_counts = self.stats["games"]
        game_counts[13] += int((self.game[games] == 1).sum())
        game_counts[14] += int((self.game[games] == 2).sum())
        if self.wb_tab is not None:                          # (WIN_W / FADE_V) the win part at G = 1, kept up whatever the switches
            seats_per_match = self._others_arr().shape[1] + 1
            first_seat, second_seat = games * seats_per_match, games * seats_per_match + 1
            self.wb_gm[first_seat], self.wb_gm[second_seat] = True, True
            left_s = GAME_LEN - self.g_tick[games] * DT
            left_s = np.where(self.g_tick[games] > GAME_FRAMES, self._ot_left(self.g_tick[games], self.round_t[games]), left_s)
            if WIN_END:                                  # (WIN_END) a level limit frame that goes on: the next period's start
                left_s = np.where(self._ot_goes_on(games, first_seat, second_seat), OT_LEN, left_s)
            self.wb_left[:] = 0.0
            self.wb_left[games] = left_s
            blend_chance = self._wb_chance(games, left_s)
            blend_change = self.wb_scale * (blend_chance - self.wb_p[games])
            self.wb_p[games] = blend_chance
            self.wb_raw[first_seat], self.wb_raw[second_seat] = blend_change, -blend_change
            if self.ji_P is not None and self.wb_judge is not None:    # (JUDGE_ITEMS) the head's: the same change, and the items' part's
                items_part = self._wb_items_off(games, left_s)  # change since the frame before (a game's first counted frame: its base, no pay)
                continued = self.g_tick[games] == self.wh_tick[games] + 1
                head_change = blend_change + self.wb_scale * np.where(continued, items_part - self.wh_off[games], 0.0)
                self.wh_off[games], self.wh_tick[games] = items_part, self.g_tick[games]
                self.wh_raw[first_seat], self.wh_raw[second_seat] = head_change, -head_change
            self.wsh_now[:] = np.nan
            self.wsh_prev[:] = np.nan                    # (off: forgotten; opened again it reads PSI afresh)
        if self.ws_tab is not None:                          # (WIN_SHADOW) what WIN_PAY would pay this frame: recorded, never paid
            shadow_per_match = self._others_arr().shape[1] + 1
            shadow_first, shadow_second = games * shadow_per_match, games * shadow_per_match + 1
            shadow_left_s = GAME_LEN - self.g_tick[games] * DT
            shadow_left_s = np.where(
                self.g_tick[games] > GAME_FRAMES, self._ot_left(self.g_tick[games], self.round_t[games]), shadow_left_s
            )
            shadow_chance = self._win_p(self.frags_r[shadow_first] - self.frags_r[shadow_second], shadow_left_s, tab=self.ws_tab)
            shadow_change = self.ws_scale * (shadow_chance - self.ws_p[games])
            self.ws_p[games] = shadow_chance
            self.win_shadow[shadow_first], self.win_shadow[shadow_second] = shadow_change, -shadow_change
            shadow_counts = self.stats["win_shadow"]
            for seats in (shadow_first, shadow_second):
                counted_seats = seats[self._counted(seats) & (self.script[seats] == 0)]
                shadow_counts += (
                    float(self.win_shadow[counted_seats].sum()),
                    float(np.abs(self.win_shadow[counted_seats]).sum()),
                    float(self.ws_flat[counted_seats].sum()),
                    float(np.abs(self.ws_flat[counted_seats]).sum()),
                    float(len(counted_seats)),
                    float((self.ws_flat[counted_seats] != 0).sum()),
                )
        if self.win_tab is None:
            return
        pay_per_match = self._others_arr().shape[1] + 1
        pay_first, pay_second = games * pay_per_match, games * pay_per_match + 1
        pay_left_s = GAME_LEN - self.g_tick[games] * DT
        pay_left_s = np.where(self.g_tick[games] > GAME_FRAMES, self._ot_left(self.g_tick[games], self.round_t[games]), pay_left_s)
        win_chance = self._win_p(self.frags_r[pay_first] - self.frags_r[pay_second], pay_left_s)
        pay = self.win_scale * (win_chance - self.g_p[games])
        self.g_p[games] = win_chance
        if self._wb_on():                                    # (WIN_W / FADE_V) the blend pays the win part in its place
            return
        reward[pay_first] += pay
        reward[pay_second] -= pay
        self.win_pay[pay_first], self.win_pay[pay_second] = pay, -pay
        self.g_win[pay_first] += pay
        self.g_win[pay_second] -= pay

    def _ot_left(self, tick, round_t):
        """(OVERTIME, WIN_PAY / WIN_SHADOW) the seconds left in the period for frames past the limit: the folded clock's, except
        on a period's last frame (tick GAME_FRAMES + k * OT_FRAMES), where the fold shows the next period's start (120 s) but
        the period is over: 0 there, so a game decided in overtime pays its outcome (1 / 0, a draw 0.5) on its last frame
        (read as 120 s there, the last frame would pay the wrong amount, even the wrong sign)"""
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
            if self.game[m] not in OT_KINDS:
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
        return on_

    def _game_end(self, m):
        """the whole game or late round of match m is over, at the limit (level is a draw: no overtime): into the counters"""
        if WIN_END and self.wb_tab is not None:              # (WIN_END) the result, before anything is cleared
            self._wb_result(m)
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

    # ---------------------------------------------------------------- rounds begun from a moment (PRO_START_P: the pros' moments)
    def _step_respawns_and_deaths(self, rec):
        """Respawns whose wait is over; deaths and frags (pay, counters, events, his memory); the dead respawned or put to
        their next try; players that fell out of the map.
        Reads from the step's record: attacker, damage_book, kill_weapon, n_seats, reward, round_over, state
        Hands on: dead, died, done, events, fell_out, state
        Changes on the game: frags_r, g_flat, hunt_t, rsp_born, rsp_wait, sc_persona, state, stats, wb_cb, ws_flat, x_goal"""
        # deaths, frags, respawns
        self.rsp_born[:] = False                         # point chosen now, by where the enemy is now (see _spawn)
        waiting_seats = np.nonzero(self.rsp_wait > 0)[0]
        self.rsp_wait[waiting_seats] -= 1
        for seat in waiting_seats[self.rsp_wait[waiting_seats] == 0]:
            self._spawn(int(seat), avoid=rec.state[self._others_arr()[seat, 0], :3])
            self.rsp_born[seat] = True
            self.state = rec.state = self.w.state()
        rec.done = rec.round_over                                     # end of the round (memory and returns reset here only)
        rec.died = np.zeros(rec.n_seats, bool)
        rec.events = []
        rec.dead = np.nonzero(self.hp <= 0)[0]
        rec.dead = rec.dead[self.rsp_wait[rec.dead] <= 0]
        for seat in rec.dead:
            killer = rec.damage_book["killer"][seat] if rec.damage_book["killer"][seat] >= 0 else rec.attacker[seat]
            in_game = GAME_ON and bool(self.game[self._match_of(seat)])    # a whole game or a late round (GAME_P): the game's score,
            if in_game:                                                 # and with WIN_PAY the frag is paid by the game (_game_step)
                self.g_flat[seat] -= 1.0
                if WIN_SHADOW:
                    self.ws_flat[seat] -= 1.0
                    if killer >= 0 and killer != seat:
                        self.ws_flat[killer] += 1.0
                if killer >= 0 and killer != seat:
                    self.g_flat[killer] += 1.0
                else:
                    self.frags_r[seat] -= 1                    # (his own hand or the world: a point off him)
            rec.reward[seat] -= 1.0
            self.wb_cb[seat] -= 1.0
            self._pt("death", seat, -1.0)
            rec.died[seat] = True
            if killer >= 0 and killer != seat:
                rec.reward[killer] += 1.0
                self.wb_cb[killer] += 1.0
                self._pt("frag", killer, 1.0)
                self._drop_weapon(int(seat), int(killer))
                self.frags_r[killer] += 1
                self.stats["frags"] += 1
                self.stats[WEAPONS[rec.kill_weapon.get(seat, 0)] + "_frags"] += int(self.script[killer] == 0)
                if self.script[seat] >= 2:                     # the scripted fighter or the item runner
                    self.stats["frags_vs_bot"] += 1
                    self.stats["vs_persona"][0, self.sc_persona[seat]] += 1
                elif self.script[seat] == 1:
                    self.stats["target_kills"] += 1
                if self.script[killer] >= 2:
                    self.stats["bot_frags"] += 1
                    self.stats["sc_frags_w"][int(rec.kill_weapon.get(seat, 0))] += 1
                    self.stats["vs_persona"][1, self.sc_persona[killer]] += 1
                    if self.script[killer] == 3 and self.sc_persona[killer] == HOLDER and float(self.dice_u("holder hunts", [killer])[0]) < HOLD_HUNT_P:
                        self.hunt_t[killer], self.x_goal[killer] = HOLD_HUNT, -1
            else:
                self.stats["suicides"] += 1
            rec.events.append(dict(victim=int(seat), killer=int(killer), weapon=int(rec.kill_weapon.get(seat, -1))))
            self.note_death(int(seat), int(killer))
            _events.keeper(self).death(int(seat), int(killer), int(rec.kill_weapon.get(seat, -1)))     # (W-101) his death, the killer's frag
        for seat in rec.dead:
            if self.jrun[seat]:                                # (a jump run: the next try)
                self._jump_place(int(seat))
                continue
            if self.rjrun[seat]:                               # (a rocket jump run: the next try)
                self._rj_place(int(seat))
                continue
            if self._wait_on(int(seat)):                       # (RESPAWN_QL) out of play for the game's respawn wait
                continue
            self._spawn(int(seat), avoid=rec.state[self.foe[seat], :3], close=True if self.kind[seat // self.G] in (AIM, DRILL) else None)
            if self.goal[seat] >= 0:
                self._new_goal(int(seat))
        map_lo, map_hi = self.w.bounds()
        rec.fell_out = np.nonzero(rec.state[:, 2] < map_lo[2] - 64)[0]            # fell out of the map: a suicide
        rec.fell_out = rec.fell_out[self.rsp_wait[rec.fell_out] <= 0]
        for seat in rec.fell_out:
            if not rec.died[seat]:
                in_game = GAME_ON and bool(self.game[self._match_of(seat)])
                if in_game:                                      # (a whole game: a point off him, and the death is an event)
                    self.g_flat[seat] -= 1.0
                    if WIN_SHADOW:
                        self.ws_flat[seat] -= 1.0
                    self.frags_r[seat] -= 1
                    rec.events.append(dict(victim=int(seat), killer=-1, weapon=-1))
                rec.reward[seat] -= 1.0
                self.wb_cb[seat] -= 1.0
                self._pt("death", seat, -1.0)
                rec.died[seat] = True
                self.stats["suicides"] += 1
                told = [j for j in self._mates(int(seat)) if self.sees_right([j])[0]]
                if told:                                       # (SEES_ENEMY_RIGHT: a fall is a death like any other: the frag message tells it)
                    self.note_death(int(seat), -1, who=told)
                _events.keeper(self).death(int(seat), -1, -1, fell=True)     # (W-101) a death out of the map
                if self._wait_on(int(seat)):                   # (RESPAWN_QL) out of play for the game's respawn wait
                    continue
                self._spawn(int(seat), avoid=rec.state[self.foe[seat], :3])
                if self.jrun[seat]:                            # (a jump run: the next try)
                    self._jump_place(int(seat))
                if self.rjrun[seat]:                           # (a rocket jump run: the next try)
                    self._rj_place(int(seat))
                if self.goal[seat] >= 0:
                    self._new_goal(int(seat))
        self._ps("deaths_other", rec.reward)

