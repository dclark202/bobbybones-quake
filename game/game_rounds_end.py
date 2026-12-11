"""Moments, pro starts, and round-end/round-begin transitions (from game_rounds)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from lgpg import LGPG  # noqa: E402  (3.0e)


class GameRoundsEndPart:
    """pro starts, saved moments, round endings, and round starts"""

    def _moment_init(self, seed):
        """the moments' own random stream (the pro starts' draws)"""
        self.rng_mom = np.random.default_rng([abs(int(seed)), 0xC2])     # the draws' own random stream
        self.pro_mo = None                                   # (PRO_START_P) the map's pro moments (None: no pro starts here)

    def _pro_start_init(self, bsp):
        """(PRO_START_P) the map's moments of the pros' duels (sim/pro_moments/<map>.npz; none: no pro starts here), its items
        matched to this simulator's (same class, within 48 units), the books"""
        self.stats["pro_start"] = np.zeros(len(PRO_START_COLS))
        self.pro_mm = np.zeros(self.M, bool)                 # match m is in a pro start
        self.pro_t0 = np.zeros(self.M, np.int64)             # ... the game's frame it began at
        self.pro_s0 = np.zeros(self.n, np.float32)           # ... each seat's score at its start
        self._pro_put = []
        mapn_ = os.path.splitext(os.path.basename(bsp))[0].lower() + ".npz"
        self.pro_mo = self._moments_load(os.path.join(_paths.SIM, "pro_moments", mapn_), "pro starts")
        if self.pro_mo is not None:
            self.pro_mean = self._moments_mean(self.pro_mo)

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
        return P                                             # (a dict: no array of it is taken into a saved moment)

    def _pro_ok(self):
        """(PRO_START_P) this map has pro starts: the pros' moments"""
        return self.pro_mo is not None

    def _pro_mean_now(self):
        """(PRO_START_P) the starts' mean length (for the shares)"""
        return self.pro_mean

    def _pro_pick(self, first=False):
        """(PRO_START_P) the moment of a new pro start. first (MIX_FIRST, a match's first round): the moment for what is left of
        a pro start in progress (see MIX_FIRST)"""
        rng = self.rng_mom
        P = self.pro_mo
        if first:                                            # (MIX_FIRST) a pro start drawn by its length, a point of it drawn evenly,
            L_ = GAME_LEN - np.asarray(P["clock"], np.float64)   # the moment whose time left is nearest what is left at that point
            L_ = np.maximum(L_, 0.0)
            j_ = min(len(L_) - 1, int(np.searchsorted(np.cumsum(L_), rng.random() * L_.sum(), side="right")))
            left_ = rng.random() * L_[j_]
            return int(np.argmin(np.abs(L_ - left_)))
        k = int(rng.integers(len(P["clock"])))
        return k

    def _pro_start(self, m, k):
        """(PRO_START_P) match m, just begun as a whole game (its round's reset done), is put at pro moment k: which seat
        plays which pro drawn evenly; places, speeds, views, stacks, weapons, the score, the clock and the items as the
        moment has them; each seat knows the items its pro took (when they are back) and nothing of the enemy"""
        moments, rng, pro_counts = self.pro_mo, self.rng_mom, self.stats["pro_start"]
        seats = [int(x) for x in self._seats(m)]
        flip = int(rng.random() < 0.5)
        map_weapon_ok = np.zeros(NW, bool)
        map_weapon_ok[self.map_weapons] = True
        map_weapon_ok[MG] = map_weapon_ok[G] = True
        tick = int(min(GAME_FRAMES - 1, max(1, round(float(moments["clock"][k]) / DT))))
        for seat_no, seat in enumerate(seats):
            pro = seat_no ^ flip                                   # (the pro this seat plays: 0 the demo's player, 1 his enemy)
            pro_pos, pro_vel = moments["pos"][k, pro].astype(np.float64), moments["vel"][k, pro].astype(np.float64)
            pro_yaw, pro_pitch = float(moments["yaw"][k, pro]), float(_clip(moments["pitch"][k, pro], -89.0, 89.0))
            self.w.reset(seat, (pro_pos[0], pro_pos[1], pro_pos[2]), (pro_vel[0], pro_vel[1], pro_vel[2]), pro_yaw)
            self.yaw[seat], self.pitch[seat] = pro_yaw, pro_pitch
            self.hp[seat] = float(_clip(moments["hp"][k, pro], 1.0, 200.0))
            self.armor[seat] = float(_clip(moments["armor"][k, pro], 0.0, 200.0))
            pro_has = moments["has"][k, pro].astype(bool) & map_weapon_ok
            pro_has[MG] = pro_has[G] = True
            self.has[seat] = pro_has
            self.ammo[seat] = np.where(pro_has, np.minimum(moments["ammo"][k, pro].astype(np.float32), AMMO_MAX), 0.0)
            self.ammo[seat, G] = 0.0
            pro_weapon = int(moments["weapon"][k, pro])
            self.weapon[seat] = pro_weapon if 0 <= pro_weapon < NW and pro_has[pro_weapon] else MG
            self.life_t[seat] = float(max(0.0, moments["life"][k, pro]))
            self.first_wp[seat] = bool(pro_has[[RL, RG, LG, SG, GL, PG, HMG]].any())
            self.mv[seat], self.cmd[seat] = 0.0, 0.0
            self.hb[seat] = 0.0
            self.jump_held[seat] = False
            self.walk_last[seat] = False
            self._frames_since_landing[seat] = -1
            self.turn_dir[seat], self.rev_wait[seat] = 0.0, 0.0
            self.cool[seat], self.fire_cd[seat] = 0.0, 0.0
            self.fire_q[seat] = False
            self.zoom[seat], self.duck[seat] = False, False
            self.ra[seat] = False
            self.vis_run[seat], self.acquired[seat], self.visible[seat] = 0, False, False
            self.frags_r[seat] = float(moments["score"][k, pro])
            self.pro_s0[seat] = self.frags_r[seat]
            if bool(self._counted(seat)):
                pro_counts[14] += 1
                pro_counts[15] += float(moments["est"][k, pro] > 0)
        seat_arr = np.array(seats)
        self.lgpg_strip(seat_arr)                            # (3.0e) a round without lightning and plasma: the pros' two taken from both,
        self.first_wp[seat_arr] = self.has[seat_arr][:, [RL, RG, LG, SG, GL, PG, HMG]].any(1)   # before the judge's base reads them
        self.g_tick[m], self.round_t[m] = tick, np.float32(tick * DT)
        self.game[m] = PRO_KIND
        self.g_ot[m] = 0
        self.stats["games"][15] -= 1                         # (_game_start counted a whole game begun)
        score_diff = int(self.frags_r[seats[0]] - self.frags_r[seats[1]])
        self.g_p[m] = float(self._win_p(score_diff, GAME_LEN - tick * DT)) if self.win_tab is not None else 0.5
        if self.ws_tab is not None:
            self.ws_p[m] = float(self._win_p(score_diff, GAME_LEN - tick * DT, tab=self.ws_tab))
        if self.wb_tab is not None:
            self.wb_p[m] = float(self._wb_chance(m, GAME_LEN - tick * DT)[0])
        self._wsh_start(m, GAME_LEN - tick * DT)             # (WIN_SHAPE_K) PSI with the start's stacks
        item_match, items_left_s, items_taker = moments["imap"], moments["item_left"][k], moments["item_who"][k]
        for item in range(self.nI):
            pro_item = int(item_match[item])
            left_s = float(items_left_s[pro_item]) if pro_item >= 0 else 0.0
            respawn_s = float(self.item_def[item][2])
            left_s = min(max(left_s, 0.0), respawn_s)
            self.item_up[m, item], self.item_t[m, item] = left_s <= 0.0, left_s
            if left_s <= 0.0:
                continue
            for goal, goal_item in enumerate(self.route_item):         # (not "taken since the last look": nobody hears it now)
                if goal_item == item and self.bel_prev is not None and self.bel_prev.shape[0] == self.M and goal < self.bel_prev.shape[1]:
                    self.bel_prev[m, goal] = False
            taker_pro = int(items_taker[pro_item]) if pro_item >= 0 else -1
            if taker_pro < 0:
                continue
            seat = seats[taker_pro ^ flip]  # (the seat that plays the pro who took it: he knows when it is back)
            item_label = self.item_def[item][4]
            self.v02_took[seat, item] = respawn_s - left_s
            if item_label in ("MH", "RA"):
                self.it_t[seat, 0 if item_label == "MH" else 1] = respawn_s - left_s
            for goal, goal_item in enumerate(self.route_item):
                if goal_item == item and goal < self.bel_t.shape[1]:
                    self.bel_t[seat, goal] = respawn_s - left_s
        self._es_set(seat_arr, slice(None), spawn=False)
        for delayed_sighting in self.opp_hist:                             # (what was on its way to his eyes was of the spawn places)
            delayed_sighting[1][seat_arr] = False
        for belief_queue in getattr(self, "v02_q", ()):
            belief_queue[0][seat_arr] = False
            belief_queue[1][seat_arr] = False
        self.pro_mm[m] = True
        self.pro_t0[m] = tick
        pro_counts[0] += 1
        pro_counts[13] += abs(float(score_diff))
        pro_counts[16] += tick * DT
        self.item_rows.pro_start(m, seat_arr)                # (3.1, W-102: what the item rows' belief is told at a pro start)

    def _moment_game(self, m):
        """a whole game begins in match m: the draw that once picked its frames for the mid-game moments (the moment bank, cut),
        kept as a bare draw so the pro starts' draws from the same stream stay as they were"""
        self.rng_mom.integers(int(round(MID_LO / DT)), int(round(MID_HI / DT)) + 1, MID_PER_GAME)

    def _moment_draw(self, m):
        """match m's new round: a whole game or a pro start (by their shares of the playing time), or neither. A pro start's
        moment is put in place after the round's reset (_pro_start)"""
        r0, rg, rx = self._game_rates()
        kp0 = float(self.kind_p[0])
        rp = kp0 * PRO_START_P / self._pro_mean_now() if PRO_START_P > 0 and self._pro_ok() else 0.0     # (PRO_START_P: pro starts)
        first_ = MIX_FIRST and bool(self.mix_first[m])       # (MIX_FIRST) the match's first round: each kind by its share of the time
        if first_:
            self.mix_first[m] = False
            r0, rg, rx = r0 * self.round_len, rg * GAME_LEN, float(np.asarray(self.kind_p, np.float64)[1:].sum())
            rp = rp * self._pro_mean_now() if rp > 0 else 0.0
        if rg + rp <= 0:
            return False
        u = self.rng.random() * (r0 + rg + rx + rp)
        if u >= rg + rp:
            return False
        self._game_start(m)
        if u >= rg:                                          # (PRO_START_P) a pro start: a whole game's start, then the moment
            self._pro_put.append((int(m), self._pro_pick(first_)))     # (after the round's reset: _pro_start)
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
        """the moment of match m as it stands at this step's end (obs: the inputs just made, by group)"""
        q = self._seats(m)
        P, Q = self._moment_names()
        return dict(q0=int(q[0]), who=int(who), tick=int(self.g_tick[m]), obs={g_: v_[q].copy() for g_, v_ in obs.items()},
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
        for g_, v_ in mo["obs"].items():
            obs[g_][q] = v_

    def _pro_start_step(self):
        """a step's end: the pro starts' frames counted"""
        if PRO_START_P > 0 and self.pro_mm.any():            # (PRO_START_P) the pro starts' frames
            PS_ = self.stats["pro_start"]
            PS_[2] += float(self.pro_mm.sum())
            PS_[3] += float((self.pro_mm & ((self.g_tick - self.pro_t0) * DT < PRO_EARLY)).sum())

    def _moment_end(self, m):
        """the pro start of match m is over (a round begun from a moment: the only kind left): its own counters"""
        q = self._seats(m)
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


    def _step_round_ends(self, rec):
        """The round clock and the games' clock; the rounds that end (a new round's kind, scripts, weapons and spawns); a new
        round's memory cleared; the contest and the pro starts; the state read again.
        Reads from the step's record: dead, done, fell_out, reward, state
        Hands on: state
        Changes on the game: _pro_put, _replaced, _seats, bel_t, contest_t, drill_mix, drop_w, e_got, e_life, frags_r, goal, hold_ahead,
            it_t, item_t, item_up, jrun, jrun_open, kind, load_sets, mode, rjrun, round_fac, round_t, run_k, sc_persona, script, sm_bel,
            snd_t, state"""
        # short rounds (curriculum): restart both players near each other every ~round_len seconds
        self.round_t += DT
        if GAME_ON:                                          # whole games and late rounds: their clock, and the frame's pay by the game
            self._game_step(rec.reward)
        self._ps("win_pay", rec.reward)
        round_len_s = np.where(self.kind == NORMAL, self.round_len, np.where(self.kind == MOVE, self.move_len, 15.0))
        ending = np.nonzero(self.round_t > round_len_s * self.round_fac)[0]
        if GAME_ON:                                          # (a whole game ends at its limit, to the frame)
            ending = np.nonzero(np.where(self.game > 0, self.g_tick >= GAME_FRAMES, self.round_t > round_len_s * self.round_fac))[0]
            ending = self._ot_ends(ending)
        contest_matches = []
        for match in ending:
            self._lgpg_round_draw(int(match))                # (3.0e) the new round with or without lightning and plasma (game/lgpg.py)
            if GAME_ON and self.game[match]:                     # a whole game or a late round is over: its result into the counters
                self._wsh_cut(int(match))                        # (WIN_SHAPE_K) cut before its end: PSI there is 0 (0 at the end anyway)
                self._game_end(int(match))
            self.round_fac[match] = self.rng.uniform(0.67, 1.33)
            self.drop_w[match] = -1
            self.run_k[self._seats(int(match))] = -1
            self.jrun[self._seats(int(match))] = False
            self.jrun_open[self._seats(int(match))] = False      # (JUMP_WEIGHT: a try cut by the run's end counts nothing)
            self.rjrun[self._seats(int(match))] = False
            run_seats = self._item_run_start(int(match))     # an item run in a share of the rounds
            if run_seats is not None:
                self.round_t[match] = 0.0
                rec.done[run_seats] = True
                continue
            if GAME_ON and self._game_draw(int(match)):          # a whole game or a late round, in their share of the games' time
                rec.done[self._seats(int(match))] = True
                continue
            if self._round_begin(match, rec.done):
                contest_matches.append(int(match))
        if rec.done.any():                                      # a new round: nothing is known
            self.it_t[rec.done], self.e_got[rec.done], self.e_life[rec.done] = 99.0, 0.0, 99.0
            self.bel_t[rec.done] = 99.0
            if self.sm_bel is not None:
                self.sm_bel[rec.done] = 99.0
            self._v02_round(rec.done)
            self.item_rows.new_round(rec.done)               # (3.1, W-102: the item rows' belief begins again)
        for contest_match in contest_matches:                # ... but for the rounds that start as a race for a big item
            self._contest_start(contest_match)
        if PRO_START_P > 0 and self._pro_put:                # ... and for the pro starts: the moment of a pros' duel
            for pro_put in self._pro_put:
                self._pro_start(pro_put[0], pro_put[1])
            self._pro_put = []
        if len(rec.dead) or len(rec.fell_out) or len(ending) or self._replaced:
            self.state = rec.state = self.w.state()
            self._replaced = False

    def _round_begin(self, match, done):
        """An ordinary new round of the match (not an item run, not a whole game): its clock at 0 and its seats' done flags set
        (done: the frame's done flags, changed in place); its kind drawn (kind_p's shares of playing time, weighted by one over
        each kind's length), one-weapon drills, the scripted seat and its persona, the loadouts; scores and sound clocks
        cleared; the spawns, movement goals, the items back. Returns True if the round starts as a race for a big item
        (CONTEST_P).
        Changes on the game: contest_t, drill_mix, frags_r, goal, hold_ahead, item_t, item_up, kind, load_sets, mode, round_t,
            sc_persona, script, snd_t, the bodies (spawns), the random stream"""
        self.round_t[match] = 0.0
        first_seat, second_seat = self.G * match, self.G * match + 1
        match_seats = list(range(self.G * match, self.G * match + self.G))
        done[match_seats] = True
        # kind_p is the share of playing TIME per kind: normal rounds last much longer than the others, so
        # the chance of starting each kind is weighted by 1 / its length
        kind_weights = np.asarray(self.kind_p, np.float64) / np.array([self.round_len, 15.0, 15.0, self.move_len])
        if GAME_ON and self._game_ok():                  # (the whole games' and late rounds' part of the games' time was drawn above)
            kind_weights[0] *= max(0.0, 1.0 - GAME_P - MOMENT_P)
        kind = int(self.rng.choice(4, p=kind_weights / kind_weights.sum()))
        if self.rng.random() < self.drill_p:            # older option: share of one-weapon rounds
            kind = DRILL
        if (kind == MOVE and self.field is None) or self.G > 2:      # more than two players: plain fights only
            kind = NORMAL
        self.kind[match] = kind
        self.mode[match] = -1
        self.script[first_seat] = self.script[second_seat] = 0
        self.goal[first_seat] = self.goal[second_seat] = -1
        if kind == DRILL:
            self.mode[match] = int(self.rng.choice(self.drill_weapons))
            self.drill_mix[match] = self.rng.random() < self.drill_mix_p
        elif kind == AIM:
            self.mode[match] = int(self.rng.choice(self.aim_weapons))
            self.script[second_seat] = 1
        elif kind == NORMAL and self.route is not None and self.rng.random() < self.runner_p:
            self.script[second_seat] = 3                          # the item runner, with the all-round fighter's aim
            self.sc_persona[second_seat] = 0
            if TRICK_P.sum() > 0 and self.rng.random() < TRICK_P.sum():   # ... or one of the three in his place
                self.sc_persona[second_seat] = (HOLDER, LOBBER, WATCHER)[int(self.rng.choice(3, p=TRICK_P / TRICK_P.sum()))]
                self.hold_ahead[second_seat] = self.sc_persona[second_seat] == HOLDER and self.rng.random() < HOLD_STACK
        elif kind == NORMAL and self.G == 2 and self.rng.random() < self.bot_p:
            self.script[second_seat] = 2
        if self.script[second_seat] == 2:
            self.sc_persona[second_seat] = (
                self.persona_force if self.persona_force is not None else int(self.rng.choice(len(PERSONAS), p=self.persona_p))
            )
        for seat in match_seats:
            self.load_sets[seat] = None
        if kind == NORMAL:
            loadout_draw = self.rng.random()
            load_guns = [g for g in LOAD_GUNS if g in self.map_weapons and (self.sg_spawn or g != SG)
                         and not (g in LGPG and self.lgpg_off()[match_seats].any())]   # (3.0e: not in a round without them)
            if loadout_draw < self.loadout_p[0]:
                for seat in match_seats:
                    self.load_sets[seat] = tuple(
                        int(x) for x in self.rng.choice(load_guns, min(len(load_guns), int(self.rng.integers(1, 3))), replace=False)
                    )
            elif loadout_draw < self.loadout_p[0] + self.loadout_p[1]:
                for seat in match_seats:
                    self.load_sets[seat] = ()
            elif loadout_draw >= sum(self.loadout_p[:3]):              # the same single weapon for both (finite ammo)
                drill_guns = [g for g in self.drill_weapons if (g in self.map_weapons or g == MG)
                              and not (g in LGPG and self.lgpg_off()[match_seats].any())] or list(self.drill_weapons)
                self.mode[match] = int(self.rng.choice(drill_guns))
        self.frags_r[first_seat] = self.frags_r[second_seat] = 0
        self.snd_t[first_seat] = self.snd_t[second_seat] = 99.0
        if kind == AIM:
            # the target first, then the shooter close by, facing it
            self._spawn(second_seat, avoid=None)
            self._spawn(first_seat, avoid=self.w.state()[second_seat, :3], close=True)
        else:
            self._spawn(first_seat, avoid=None)
            self._spawn(second_seat, avoid=self.w.state()[first_seat, :3], close=0.0 if kind == MOVE else True if kind == DRILL else None)
            for seat in match_seats[2:]:
                self.script[seat], self.goal[seat], self.frags_r[seat], self.snd_t[seat] = 0, -1, 0, 99.0
                self._spawn(seat, avoid=self.w.state()[seat - 1, :3])
        if kind == MOVE:
            self._new_goal(first_seat)
            self._new_goal(second_seat)
        self.item_up[match] = True
        self.item_t[match] = 0.0
        self.contest_t[match] = -1.0
        if CONTEST_P > 0 and kind == NORMAL and self.rng.random() < CONTEST_P:
            return True
        return False
