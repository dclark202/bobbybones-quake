"""(carry stage 4) one frame of the game (step): methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameStepPart:
    """one frame of the game (step)"""

    def step(self, actions):
        a = np.array(actions, copy=True)
        n = self.n
        self.keep_in = None                                  # (1.4c) the keep column, if the caller sent one
        if NEAR_MISS:                                        # (2.2b) this frame's near misses; each shooter's budget refilled (at most one a second)
            if len(self.nm_pay) != n:
                self.nm_pay, self.nm_bud = np.zeros(n, np.float64), np.ones(n, np.float64)
            self.nm_pay[:] = 0.0
            self.nm_bud = np.minimum(1.0, self.nm_bud + DT)
        if CONTEST:                                          # (2.2c) the contest pay's books: this frame
            self._cb_begin()
        if RDRILL:                                           # (RDRILL) the matches in a drill on this frame (its pay and counters are theirs,
            self.rdr_m0 = self.rdr_m.copy()                  # whatever this step's round ends begin)
        if a.ndim == 2 and a.shape[1] == len(ACTION_DIMS) + 1:
            self.keep_in = a[:, -1].astype(np.int64)
            a = a[:, :-1]
        if KEY_SETS:                                         # (KEY_SETS) his draws as they came, for the fingers' counterfactual (_key_sets)
            self._ks_drawn = a.copy()
        ar = np.arange(n)
        sc = np.nonzero(self.script > 0)[0]
        if len(sc):
            a[sc] = self._script_actions(sc)
        if True and a.shape[1] > LEGS_HEAD:
            self._legs_step(a)
        if a.shape[1] > 7:                                   # (walk and jump both asked by a policy seat: counted; WALK_NO_JUMP lets the jump go)
            wj_ = (a[:, 7] == 1) & (a[:, 2] == 1) & (self.script == 0)
            self.stats["walk_jump"] += int(wj_.sum())
            walk_no_jump(a)
        if self.key_limits:
            self.limit_keys(a)
        human = self.script == 0                            # policy-controlled players (for the statistics)
        self._brain_err_count()
        prev_int, prev_done = self.intent.copy(), self.intent_done.copy()
        prev_nc = None   # (NEAR23) the bound place before this frame
        self.intent_teach = self.intent_rule()
        self.intent_teach = np.where((np.repeat(self.kind, len(self.hp) // len(self.kind)) != NORMAL) & (self.run_k < 0), 0,
                                     self.intent_teach)     # a drill or an aim round: nothing to fetch
        self.intent_teach = np.where((self.intent_teach == 0) & human, -1, self.intent_teach)   # trainer leaves the frame out)
        if RULE_CONTEST > 0:                                 # ... and where he believes the enemy nearer to the item it names
            rc_ = self._rule_contested(self.intent_teach) & human
            self.stats["rule_contest"] += (float(rc_.sum()), float(((self.intent_teach > 0) & human).sum()))
            self.intent_teach = np.where(rc_, -1, self.intent_teach)
        if RULE_HUNT > 0 and True and len(self.hp) == 2 * len(self.kind):   # ... and where hunting is reasonable (RULE_HUNT; duels)
            en_ = self._others_arr()[:, 0]
            bel_ = self.es_h[ar, self._slot(en_)] + self.es_a[ar, self._slot(en_)]
            bel_ = self._stack_src(bel_, np.nonzero(human & (self.intent_teach > 0))[0])
            game_ = np.repeat(self.kind, len(self.hp) // len(self.kind)) == NORMAL
            vis_ = np.asarray(self.visible, bool)[:n] if getattr(self, "visible", None) is not None else np.zeros(n, bool)
            rh_ = human & game_ & (self.run_k < 0) & (self.intent_teach > 0) & ~getattr(self, "rule_big", np.ones(n, bool)) \
                & (self.has[:, [RL, RG, LG]] & (self.ammo[:, [RL, RG, LG]] > 0)).any(1) & ~vis_ & (self.hp > 0) & (self.hp + self.armor >= bel_ + RULE_HUNT)
            self.stats["rule_hunt"] += (float(rh_.sum()), float(((self.intent_teach > 0) & human).sum()))
            self.intent_teach = np.where(rh_, -1, self.intent_teach)
        if OPENINGS:                                         # the first seconds of a life at a spawn point: the pros' opening
            self._open_step(human)
        ch_ = (a[:, 10] if a.shape[1] > 10 else np.zeros(n, np.int64)).copy()
        in_run = self.run_k >= 0
        ch_[in_run] = self.run_k[in_run]                    # an item run: the target is given, not chosen
        self.way_trips = []                                 # (WAY_MEASURE: this step's trips)
        self.aux_take = []                                  # (--aux, "who gets there first") this step's takes of the mega and the red armor
        wy_ = None
        self.intend(ch_, human, wy_)
        self._cmb_points()
        if self.ct_free is not None and len(self.ct_free) == n:   # (CONTACT_FREE) the rule's lesson, the openings' too, is silent in a free contact, from its first reading
            self.intent_teach = np.where(self.ct_free & human, -1, self.intent_teach)
        self.intent_live = self.intent_live & ~in_run       # (and the intention head is not trained on those frames)
        if OPENINGS:                                         # ... how often his reading is the opening's label
            ol_ = (self.op_lab > 0) & self.intent_live & self._counted(ar)
            self.stats["open"][5:7] += (float(ol_.sum()), float((ol_ & (self.intent == self.op_lab)).sum()))
        self.stats["intent_trips"][0] += int((self.intent_changed & (self.intent > 0)).sum())
        self.stats["intent_trips"][2] += int((self.intent_changed & (prev_int > 0) & ~prev_done).sum())
        self.stats["intent_frames"] += np.bincount(self.intent[human], minlength=len(INTENTS))
        pkind = np.repeat(self.kind, self.G)
        walk = (a[:, 7] == 1) & (not self.no_walk)
        key = np.where(walk, WALK, 127).astype(np.int32)   # walking: slower and silent
        fwd = (a[:, 0].astype(np.int32) - 1) * key
        side = (a[:, 1].astype(np.int32) - 1) * key
        jump = np.where(a[:, 2] == 1, 127, np.where(a[:, 2] == 2, -127, 0)).astype(np.int32)   # jump / crouch
        hs_duck0 = self.duck.copy()     # (FIRE_QL) the crouch each had at the frame's start
        was_duck = self.duck.copy()
        self.duck = (a[:, 2] == 2) & (self.hp > 0)
        fire = a[:, 5] == 1
        out_ = (self.rsp_wait > 0)   # (RESPAWN_QL) waiting to respawn: nothing he presses has an effect
        if out_ is not None and out_.any():
            fwd, side, jump, fire = np.where(out_, 0, fwd), np.where(out_, 0, side), np.where(out_, 0, jump), fire & ~out_
            self.stats["rsp_wait_frames"] += int(out_.sum())
        prev = self.state.copy()
        # mouse: the chosen turn speed is followed with a little inertia; jerky commands cost a little
        cmd = _stack([TURN[a[:, 3]], PITCH[a[:, 4]]], 1)
        cmd = cmd * np.where(self.zoom, ZOOM, 1.0).astype(np.float32)[:, None]      # zoomed: the same hand movement turns less
        if out_ is not None and out_.any():                  # (RESPAWN_QL) ... nor his mouse
            cmd = np.where(out_[:, None], 0.0, cmd).astype(cmd.dtype)
        jerk = np.abs(cmd - self.cmd).sum(1)
        if out_ is not None:                                 # (RESPAWN_QL: and costs nothing)
            jerk = np.where(out_, 0.0, jerk).astype(jerk.dtype)
        self.cmd = cmd
        sg_ = np.sign(cmd[:, 0])
        ch_ = (sg_ != 0) & (self.turn_dir != 0) & (sg_ != self.turn_dir)
        self.rev_wait = np.where(ch_, self.t_rev, np.maximum(0.0, self.rev_wait - 1.0)).astype(np.float32)
        self.turn_dir = np.where(sg_ != 0, sg_, self.turn_dir).astype(np.float32)
        sm = np.where(np.abs(cmd) <= 1.0, MOUSE_SMOOTH_FINE, MOUSE_SMOOTH)   # small corrections follow faster
        sm = np.where(np.abs(cmd) <= np.where(self.zoom, ZOOM, 1.0)[:, None] + 1e-6, MOUSE_SMOOTH_FINE, MOUSE_SMOOTH)
        self.mv = sm * self.mv + (1.0 - sm) * cmd
        if self.human_aim:
            zs = np.where(self.zoom, ZOOM, 1.0).astype(np.float32)
            self.mv[:, 0] = _clip(self.mv[:, 0], -TURN_CAP * zs, TURN_CAP * zs)
            v_ = np.where((self.script > 0)[:, None], self.mv, self._hand_band(self.script == 0))
            mn_, mb_ = self._sa("MOTOR_NOISE"), self._sa("MOTOR_BASE")
            mn_, mb_ = (mn_[:, None] if np.ndim(mn_) else mn_), (mb_[:, None] if np.ndim(mb_) else mb_)
            jit = self.rng.normal(0, 1, self.mv.shape).astype(np.float32) * (mn_ * np.abs(v_) + mb_ * zs[:, None])
            jit[self.script > 0] = 0.0
            turn, dpit = v_[:, 0] + jit[:, 0], v_[:, 1] + jit[:, 1]
            turn, dpit = self.pad_turn(turn, dpit, (a[:, 9] == 1) if a.shape[1] > 9 else np.zeros(n, bool), zs, self.script == 0)
        else:
            turn, dpit = self.mv[:, 0], self.mv[:, 1]
        if out_ is not None and out_.any():                  # (RESPAWN_QL) his view stays where it was
            turn, dpit = np.where(out_, 0.0, turn).astype(np.float32), np.where(out_, 0.0, dpit).astype(np.float32)
        # weapon switch (only to weapons owned)
        want = np.where(a[:, 6] == 0, self.weapon, a[:, 6].astype(np.int64) - 1)
        want = np.where(self.has[ar, want], want, self.weapon)
        if out_ is not None:                                 # (RESPAWN_QL) ... and his weapon key does nothing
            want = np.where(out_, self.weapon, want)
        sw = want != self.weapon
        self.weapon = want
        # as in the game: a weapon change only starts once the reload from the last shot is over
        self.cool = np.where(sw, np.maximum(self.cool, self.fire_cd + SWITCH), self.cool)
        moves = _stack([fwd, side, jump], 1).astype(np.int8)
        y0 = self.yaw.copy()
        # the view eases back toward level, but not while an enemy is in sight (no pull against vertical aim)
        lev = np.where(self.seen_t > 0.5, self.level, 1.0)
        p1 = _clip(self.pitch * lev + dpit, -89, 89)
        done_ms = 0
        hs_s1 = None                                         # (FIRE_QL) the state after the frame's first substep
        self.w.backup()
        self.kn_moves, self.kn_subs, self.kn_hit = moves, [], {}
        for ms in self.substeps:
            done_ms += ms
            f = done_ms / 25.0
            ang_ = _stack([self.pitch + (p1 - self.pitch) * f, y0 + turn * f], 1).astype(np.float32)
            self.kn_subs.append((ang_, ms))
            self.w.step(moves, ang_, ms)
            if True and hs_s1 is None:
                hs_s1, hs_yaw1 = self.w.state(), y0 + turn * f
        self.pitch = p1
        self.state = s = self.w.state()
        self.jump_held[moves[:, 2] <= 0] = False
        took_jump = (moves[:, 2] > 0) & (((prev[:, 6] > 0.5) & (s[:, 6] < 0.5) & (s[:, 5] > 100.0))
                                         | ((prev[:, 6] < 0.5) & (prev[:, 5] < 0.0) & (s[:, 5] > 150.0)))
        self.jump_held[took_jump] = True
        self.walk_last = walk.copy()
        nav_m = (pkind == NORMAL) & (self.script == 0) & (self.hp > 0) & ~in_run & (self.seen_t > 1.5) & ~self.visible & self._counted(ar)
        nav_m = nav_m & (self.rsp_wait <= 0)
        if nav_m.any():
            self.stats["nav_frames"] += int(nav_m.sum())
            self.stats["nav_speed"] += float(np.hypot(s[nav_m, 3], s[nav_m, 4]).sum())
        land_imm = (prev[:, 6] < 0.5) & (prev[:, 5] < 0.0) & (s[:, 5] > 150.0) & (moves[:, 2] > 0)
        land_gnd = (prev[:, 6] < 0.5) & (s[:, 6] > 0.5)
        if nav_m.any():
            self.stats["nav_land"] += int((nav_m & (land_gnd | land_imm)).sum())
            rehop_win = (self._air_land_f >= 0) & (self._air_land_f <= 2) & took_jump
            self.stats["nav_rehop"] += int((nav_m & (land_imm | rehop_win)).sum())
        self._air_land_f = np.where(s[:, 6] < 0.5, -1, np.where(land_gnd, 0, np.where(self._air_land_f >= 0, self._air_land_f + 1, 99)))
        cand = np.nonzero(was_duck & ~self.duck & (self.hp > 0))[0]
        if len(cand) > 0:
            offs_d = np.array([[0.0, 0.0, 15.5], [-14.5, -14.5, 15.5], [-14.5, 14.5, 15.5],
                               [14.5, -14.5, 15.5], [14.5, 14.5, 15.5]], np.float32)
            starts = (s[cand, None, :3] + offs_d[None, :, :]).reshape(-1, 3).astype(np.float32)
            fr = self.w.rays(starts, np.array([[0.0, 0.0, 1.0]], np.float32), 16.5)[:, 0].reshape(len(cand), 5)
            blocked = fr.min(1) < 1.0
            if blocked.any():
                self.duck[cand[blocked]] = True
        self.yaw = s[:, 7].copy()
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
        blind = fire & (self.seen_t > 1.0) & (pkind != MOVE) & (pkind != RCE) & ((pkind != COURSE) | self.gun)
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
        fight = human & (pkind != MOVE) & (pkind != RCE) & ((pkind != COURSE) | self.gun)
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
        st = dict(dmg_taken=np.zeros(n, np.float32), dmg_enemy=np.zeros(n, np.float32), attacker=np.full(n, -1), kill_w={}, kicked=False,
                  by={}, killer=np.full(n, -1))               # damage per (attacker, victim) this frame; who took him below zero
        tp_ = np.nonzero((_norm(s[:, :3] - prev[:, :3], axis=1) > 200) & (self.hp > 0) & (pkind == NORMAL)
                         & (self.run_k < 0))[0]          # (games only: in an item or jump run each player is alone)
        for i in tp_:
            for v in self._mates(int(i)):
                if self.hp[v] > 0 and self.run_k[v] < 0 and not (RESPAWN_QL and self.rsp_wait[v] > 0):
                    d_ = np.abs(s[v, :3] - s[i, :3])
                    if d_[0] < MAXS[0] - MINS[0] and d_[1] < MAXS[1] - MINS[1] and d_[2] < MAXS[2] - MINS[2]:
                        # his whole stack as damage, through the armor as any hit (armor takes 2/3 at most, so the
                        # health always goes below zero)
                        self._hit(int(i), int(v), G, float(self.hp[v] + self.armor[v]) + 1.0, np.zeros(3, np.float32), st)
                        self.stats["telefrag"] = self.stats.get("telefrag", 0) + 1
        for v in fallers:
            took_f = self._damage(int(v), float(fall[v]))
            self.stats["fall_dmg"] += float(fall[v])
        for hz in self.hurt_zones:                          # lava and the void
            feet = s[:, 2] + MINS[2]
            inz = (s[:, 0] >= hz[0]) & (s[:, 0] <= hz[3]) & (s[:, 1] >= hz[1]) & (s[:, 1] <= hz[4]) &                 (feet >= hz[2]) & (feet < hz[5]) & (self.hp > 0)
            for v in np.nonzero(inz)[0]:
                d_ = float(self.hp[v] + self.armor[v] + 1.0) if hz[6] >= 1000 else float(hz[6]) * DT
                if hz[6] >= 1000:
                    self.armor[v] = 0.0
                took_ = self._damage(int(v), d_)
                st["dmg_taken"][v] += took_ if hz[6] < 1000 else 0.0     # the void costs the death, nothing more
                self.stats["hurt_dmg"] += d_ if hz[6] < 1000 else 0.0
                self.stats["void_deaths"] += int(hz[6] >= 1000)
        self.lava_t = np.maximum(0.0, self.lava_t - DT).astype(np.float32)
        live_ = np.nonzero(self.hp > 0)[0]
        if len(live_):
            pts_ = s[live_, None, :3] + np.array([[0, 0, MINS[2] + 1.0], [0, 0, 1.0], [0, 0, 26.0]], np.float32)[None]
            cc_ = self.w.contents_n(pts_.reshape(-1, 3)).reshape(len(live_), 3)
            liq_ = (cc_ & (C_LAVA | C_SLIME | C_WATER)) != 0
            depth_ = liq_[:, 0].astype(np.int64) + (liq_[:, 0] & liq_[:, 1]) + (liq_[:, 0] & liq_[:, 1] & liq_[:, 2])
            self.wet[:] = 0
            self.wet[live_] = depth_
            dmg_ = depth_ * (LAVA_DMG * ((cc_[:, 0] & C_LAVA) != 0) + SLIME_DMG * ((cc_[:, 0] & C_SLIME) != 0))
            for k_ in np.nonzero((dmg_ > 0) & (self.lava_t[live_] <= 0))[0]:
                v = int(live_[k_])
                took_ = self._damage(v, float(dmg_[k_]))
                st["dmg_taken"][v] += took_
                self.stats["hurt_dmg"] += float(dmg_[k_])
                self.lava_t[v] = LAVA_TICK

        if self.courses and (self.course >= 0).any() and self._course_step(reward):
            self.state = s = self.w.state()
            self.yaw = s[:, 7].copy()
            hs_s1, hs_yaw1 = s, self.yaw.copy()
        self._ps("course", reward)
        # fire: a shot leaves one frame after the command
        self.cool = np.maximum(0.0, self.cool - DT)
        self.fire_cd = np.maximum(0.0, self.fire_cd - DT)
        do_fire, do_w = self.fire_q, self.fire_w
        ammo_ok = (self.ammo[ar, self.weapon] > 0) | (self.weapon == G)
        shoot = fire & (self.cool <= 1e-4) & ammo_ok & self.has[ar, self.weapon]
        self.lgd_fire = fire & (self.weapon == LG) & ammo_ok & self.has[ar, self.weapon] & (self.hp > 0)
        dry = np.nonzero(fire & (self.cool <= 1e-4) & ~ammo_ok & (self.script == 0) & (self.hp > 0))[0]
        if len(dry):
            can = self.has[dry] & (self.ammo[dry] > 0)
            can[:, G] = True
            self.weapon[dry] = AUTO_ORDER[can[:, AUTO_ORDER].argmax(1)]
            self.cool[dry] = np.maximum(self.cool[dry], NOAMMO_WAIT + SWITCH)
            self.stats["auto_switch"] += len(dry)
        self.cool = np.where(shoot, W_REFIRE[self.weapon], self.cool)
        self.fire_cd = np.where(shoot, W_REFIRE[self.weapon], self.fire_cd)
        if self.human_aim:                                  # nobody fires on the exact frame the reload ends
            slow = shoot & (W_REFIRE[self.weapon] >= 0.4) & (self.script == 0)
            jit_ = np.minimum(self.rng.exponential(RELOAD_JITTER, n), RELOAD_JITTER_MAX).astype(np.float32)   # (drawn as always: the stream is the same)
            jit_ = jit_ * (np.asarray(self._sa("AIM3_RELOAD"), np.float64) * np.ones(n)).astype(np.float32)
            self.cool = self.cool + slow * jit_
        if out_ is not None:                                 # (RESPAWN_QL) a body waiting to respawn pays nothing for the trigger
            reward -= FIRE_TOGGLE_COST * COST_FIRE_W * ((fire != self.fire_prev) & ~out_)
        else:
            reward -= FIRE_TOGGLE_COST * COST_FIRE_W * (fire != self.fire_prev)
        self._ps("fire_toggle", reward)
        self.fire_prev = fire.copy()
        use = shoot & (self.weapon != G)                    # ammo is finite in every round kind
        if getattr(self, "inf_ammo", False):               # test-suite aim rooms: ammo never runs out
            use = use & False
        self.ammo[ar[use], self.weapon[use]] -= 1
        hum_ = (self.script == 0) & (self.hp > 0)
        self.stats["fire_vis"] += int((fire & self.visible & hum_).sum())
        self.stats["vis_frames_h"] += int((self.visible & hum_).sum())
        self._ps("shot_price", reward)
        if BLIND_RULE:
            br_ = np.nonzero(use & (self.weapon == RL) & (self.script == 0) & (self.seen_t > 1.0) & (pkind != MOVE) & (pkind != RCE)
                             & ((pkind != COURSE) | self.gun))[0]
            if len(br_):
                self._blind_rockets(br_, s, reward)
        self._ps("blind_rocket", reward)
        now_rl = shoot & (self.weapon == RL)
        if now_rl.any():
            do_fire = do_fire | now_rl
            do_w = np.where(now_rl, RL, do_w)
        self.fire_q, self.fire_w = shoot & ~now_rl, self.weapon.copy()
        tg_, dk_ = s, self.duck                              # where the enemy's box is for an instant shot (FIRE_QL: the frame's start)
        now_hs = shoot & (HS_W[self.weapon] | (self.weapon == PG) | (self.weapon == GL))
        if now_hs.any():
            do_fire = do_fire | now_hs
            do_w = np.where(now_hs, self.weapon, do_w)
        self.fire_q = self.fire_q & ~now_hs
        hs_now = now_hs | (now_rl)   # (and with RL_QL the rocket's way too) these shots: the first substep's view
        tg_, dk_ = prev, hs_duck0
        self._hear(1, np.nonzero(shoot & (self.weapon != G))[0])
        if self.rj_live:                                     # (RJ_RUN_P) rockets fired in rocket jump runs
            self.stats["rj_shots"] += int((shoot & (self.weapon == RL) & self.rjrun & self._counted(ar)).sum())
        foot_ = self._hf_steps(s[:, 6] > 0.5, prev[:, 6] > 0.5, s[:, 3:6], self.duck, self.hp > 0)
        nz_ = (shoot & (self.weapon != G)) | ((prev[:, 6] > 0.5) != (s[:, 6] > 0.5))
        self.hear(nz_ | foot_, foot=foot_ & ~nz_)
        _nn_spd = HF_STEP_SPEED
        self.note_noise(shoot & (self.weapon != G), (prev[:, 6] > 0.5) != (s[:, 6] > 0.5),      # (N_V02: the same events, for the one who makes them)
                        (s[:, 6] > 0.5) & (np.hypot(s[:, 3], s[:, 4]) > _nn_spd) & ~self.duck)
        self.note_shots(np.nonzero(shoot & (self.weapon != G))[0])
        if do_fire.any():
            yr, pr = np.radians(self.yaw), np.radians(self.pitch)
            fdir = _stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
            eye = self._eye(s)
            if True and hs_now.any():                     # (FIRE_QL) the eye and the yaw of the frame's first substep, the final pitch
                yr = np.where(hs_now, np.radians(hs_yaw1), yr)
                fdir[hs_now] = _stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)[hs_now]
                eye[hs_now] = self._eye(hs_s1)[hs_now]
            for i in np.nonzero(do_fire)[0]:
                wpn = int(do_w[i])
                hm = int(self.script[i] == 0)               # statistics count policy players only
                kind = W_KIND[wpn]
                name = WEAPONS[wpn]
                vs_ = [int(x) for x in self.others[i]]
                if kind == "proj":
                    slot = np.nonzero(~self.ra[i])[0]
                    if len(slot):
                        k = slot[0]
                        self.rp[i, k] = eye[i] + fdir[i] * 14.0
                        self.rv[i, k] = fdir[i] * P_SPEED[wpn]
                        self.rbase[i, k], self.rrest[i, k] = self.rp[i, k], False      # (MISSILE_POINT) its trBase
                        if True and wpn == RL:           # (FIRE_QL) the velocity cut to whole units (SnapVector on trDelta)
                            self.rv[i, k] = np.trunc(self.rv[i, k])
                        if True and wpn == RL:             # (RL_QL) the muzzle at the first of the frame's three moves
                            ahead_, eye_ = (RL_AHEAD_PT, RL_EYE_PT)
                            o_ = prev[i, :3] + (s[i, :3] - prev[i, :3]) / 3.0
                            mz_ = np.trunc(o_ + np.array([0.0, 0.0, eye_ - (VIEW_H - VIEW_H_DUCK) * float(self.duck[i])],
                                                         np.float32) + fdir[i] * 14.0).astype(np.float32)
                            a_ = mz_ + fdir[i] * (ahead_ + DT * P_SPEED[wpn])
                            tr_ = self.w.trace(mz_, a_, mask=self.sight)
                            span_ = ahead_ + DT * P_SPEED[wpn]
                            near_ = mz_ + fdir[i] * min(ahead_, tr_["fraction"] * span_)
                            opp_rl = vs_                    # (RL_QL) whom it can meet within its first stretch
                            got_ = [q_ for q_ in opp_rl if bool(self._seg_box(mz_[None], near_[None].astype(np.float32),
                                                                              s[q_:q_ + 1, :3],
                                                                              np.where(self.duck[q_:q_ + 1], TOP_DUCK, TOP))[0])]
                            if got_ or tr_["fraction"] * span_ <= ahead_:     # it meets something within its first stretch
                                self.stats[name + "_shots"] += hm
                                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                                    self.seat_wc[i, WEAPONS.index(name), 0] += 1
                                self.stats[name + "_shots_vis"] += hm * int(self.visible[i])
                                dv_ = min(got_, key=lambda q_: float(_norm(s[q_, :3] - mz_))) if got_ else None
                                if True and got_:      # (MISSILE_POINT) the trace's end at the body it met
                                    near_ = self._box_entry(mz_, near_.astype(np.float32), s[dv_, :3],
                                                            TOP_DUCK if self.duck[dv_] else TOP)
                                self._explode(i, wpn, near_.astype(np.float32), dv_,
                                              fdir[i] if got_ else None, s, st, back=fdir[i])
                                continue
                            # at this frame's end it is ahead_ beyond the muzzle: placed so that the flight below
                            # (one frame, this one) ends there
                            self.ra[i, k], self.rnew[i, k], self.rw[i, k], self.rage[i, k] = True, False, wpn, 0.0
                            self.rp[i, k] = mz_ + fdir[i] * (ahead_ - DT * P_SPEED[wpn])
                            self.rbase[i, k] = mz_                  # (MISSILE_POINT) its trBase: the muzzle
                            self.stats[name + "_shots"] += hm
                            if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                                self.seat_wc[i, WEAPONS.index(name), 0] += 1
                            self.stats[name + "_shots_vis"] += hm * int(self.visible[i])
                            continue
                        if wpn == GL:                       # Quake lofts grenades a little (forward z + 0.2)
                            d_ = fdir[i].copy()
                            d_[2] += 0.2
                            self.rv[i, k] = d_ / _norm(d_) * P_SPEED[wpn]
                        if True and wpn != RL:           # (FIRE_QL) plasma and grenades as the game launches them
                            self._fire_launch(i, k, wpn, eye[i], fdir[i], s, st)
                            self.stats[name + "_shots"] += hm
                            if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                                self.seat_wc[i, WEAPONS.index(name), 0] += 1
                            self.stats[name + "_shots_vis"] += hm * int(self.visible[i])
                            continue
                        # measured: rockets and grenades do not move on the frame they appear, plasma does
                        self.ra[i, k], self.rnew[i, k], self.rw[i, k], self.rage[i, k] = True, wpn != PG, wpn, 0.0
                        self.stats[name + "_shots"] += hm
                        if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                            self.seat_wc[i, WEAPONS.index(name), 0] += 1
                        self.stats[name + "_shots_vis"] += hm * int(self.visible[i])
                    continue
                if kind == "pellet":                        # shotgun: 20 pellets, gaussian spread; expected hits
                    self.stats[name + "_shots"] += hm * SG_PELLETS
                    if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                        self.seat_wc[i, WEAPONS.index(name), 0] += SG_PELLETS
                    self.stats[name + "_shots_vis"] += hm * SG_PELLETS * int(self.visible[i])
                    for v in vs_:
                        cz_, hz_ = (-4.0, 20.0) if (True and self.duck[v]) else (4.0, 28.0)
                        tpos_ = tg_[v, :3] + np.array([0, 0, cz_], np.float32)
                        to = tpos_ - eye[i]
                        d = float(_norm(to)) + 1e-6
                        if self.w.trace(eye[i], tpos_, mask=self.sight)["fraction"] < 0.999:
                            continue
                        hd = math.hypot(to[0], to[1]) + 1e-6
                        ex = math.degrees(((math.atan2(to[1], to[0]) - yr[i]) + math.pi) % (2 * math.pi) - math.pi)
                        eyv = math.degrees(-math.atan2(to[2], hd) - pr[i])
                        wx, wy = math.degrees(math.atan2(15.0, d)), math.degrees(math.atan2(hz_, d))
                        p = (_phi((wx - ex) / SG_SIGMA) - _phi((-wx - ex) / SG_SIGMA)) * \
                            (_phi((wy - eyv) / SG_SIGMA) - _phi((-wy - eyv) / SG_SIGMA))
                        hits = int(round(SG_PELLETS * min(1.0, max(0.0, p))))
                        if hits:
                            self.stats[name + "_hits"] += hm * hits
                            if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                                self.seat_wc[i, WEAPONS.index(name), 1] += hits
                            self._hit(i, v, wpn, W_DMG[wpn] * hits, fdir[i], st)
                    continue
                rng_ = W_RANGE[wpn]                           # instant trace: rail, lightning, machine guns, gauntlet
                fd = fdir[i]
                if MG_SPREAD > 0 and wpn in (MG, HMG):        # the bullet leaves somewhere inside the cone
                    u_ = np.cross(fd, np.array([0.0, 0.0, 1.0], np.float32))
                    u_ = u_ / (_norm(u_) + 1e-6)
                    v_ = np.cross(fd, u_)
                    th_ = self.rng.random() * 2 * math.pi
                    a_, b_ = math.cos(th_) * (2.0 * self.rng.random() - 1.0), math.sin(th_) * (2.0 * self.rng.random() - 1.0)
                    fd = fd + (u_ * a_ + v_ * b_) * math.tan(math.radians(MG_SPREAD))
                    fd = (fd / _norm(fd)).astype(np.float32)
                fr = self.w.rays_each(eye[i:i + 1], fd[None, None, :], rng_, mask=self.sight)[0, 0]
                end = eye[i] + fd * rng_ * fr
                self.stats[name + "_shots"] += hm
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[i, WEAPONS.index(name), 0] += 1
                self.stats[name + "_shots_vis"] += hm * int(self.visible[i])
                got = [v for v in vs_ if bool(self._seg_box(eye[i:i + 1], end[None], tg_[v:v + 1, :3],
                                                            np.where(dk_[v:v + 1], TOP_DUCK, TOP))[0])]
                if got:                                     # the nearest player on the line takes the shot
                    v = min(got, key=lambda q: float(_norm(tg_[q, :3] - eye[i])))
                    self.stats[name + "_hits"] += hm
                    if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                        self.seat_wc[i, WEAPONS.index(name), 1] += 1
                    self._hit(i, v, wpn, W_DMG[wpn], fdir[i], st)

        if True and self.kn_hit:                        # (KNOCK_NOW) the hit players moved again with their kicks, before the projectiles
            self._knock_now()
            self.state = s = self.w.state()
        else:  # (KNOCK_NOW: always)
            self.kn_hit = None
        # projectiles fly: direct hits on the opponent, explosions on walls, grenades bounce and time out
        fresh = self.rnew.copy()
        self.rnew[:] = False
        alive = np.nonzero(self.ra & ~fresh)
        if True and len(alive[0]):
            self._fly_point(alive, s, st)                    # (MISSILE_POINT) as Quake 3's G_RunMissile
        elif len(alive[0]):
            owner, slot = alive
            wp = self.rw[owner, slot]
            grav = np.where(wp == GL, 800.0, 0.0).astype(np.float32)
            self.rv[owner, slot, 2] -= grav * DT
            self.rage[owner, slot] += DT
            p0 = self.rp[owner, slot]
            vel = self.rv[owner, slot]
            step_len = _norm(vel, axis=1) * DT + 1e-6
            p1r = p0 + vel * DT
            dirs = (p1r - p0) / step_len[:, None]
            fr = self.w.rays_md(p0, dirs, step_len, mask=self.sight)     # per-projectile step length (speeds differ)
            hitpt = p0 + (p1r - p0) * fr[:, None]
            direct = np.zeros(len(owner), bool)
            d_on = np.full(len(owner), -1, np.int64)
            for k_ in range(self.G - 1):
                opp = self.others[owner, k_]
                dk = self._seg_box(p0, hitpt, s[opp, :3], np.where(self.duck[opp], TOP_DUCK, TOP)) & ~direct
                d_on[dk] = opp[dk]
                direct |= dk
            fuse = np.array([P_FUSE[int(x)] for x in wp], np.float32)
            timeout = (fuse > 0) & (self.rage[owner, slot] >= fuse)
            wall = fr < 1
            self.rp[owner, slot] = hitpt
            for q in range(len(owner)):
                i, k, wq = owner[q], slot[q], int(wp[q])
                if direct[q]:
                    self.ra[i, k] = False
                    self._explode(i, wq, hitpt[q], int(d_on[q]), dirs[q], s, st, back=dirs[q])
                elif timeout[q] or (wall[q] and wq != GL):
                    self.ra[i, k] = False
                    self._explode(i, wq, hitpt[q], None, None, s, st, back=dirs[q])
                elif wall[q]:                               # grenade bounce off the surface it hit
                    tr = self.w.trace(p0[q], p0[q] + dirs[q] * float(step_len[q]), mask=self.sight)
                    nrm = tr["normal"]
                    vq = self.rv[i, k]
                    vq = (vq - 2.0 * float(vq @ nrm) * nrm) * GL_BOUNCE
                    if nrm[2] > 0.2 and _norm(vq) < 40:
                        vq[:] = 0.0                         # resting on the floor until the fuse runs out
                    self.rv[i, k] = vq
                    self.rp[i, k] = hitpt[q] + nrm * 0.5
                    rest_ = vq * (DT * (1.0 - float(fr[q])))
                    f2_ = self.w.trace(self.rp[i, k], self.rp[i, k] + rest_, mask=self.sight)["fraction"]
                    self.rp[i, k] = self.rp[i, k] + rest_ * max(0.0, f2_ - 0.01)
        if st["kicked"]:
            self.state = s = self.w.state()                  # knockback changed velocities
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
        if self.gun.any():                                  # run-and-gun: damage pays by how fast the runner is moving
            gsp = _clip(np.hypot(s[:, 3], s[:, 4]) / 320.0, 0.0, 1.5)
            self.stats["gun"][0] += float(dealt[self.gun].sum())
            dealt = np.where(self.gun, dealt * gsp, dealt)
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

        # items: pickups, respawns, decay above 100
        self.item_t = np.maximum(0.0, self.item_t - DT)
        self.contest_t = np.where(self.contest_t > 0, self.contest_t - DT, -1.0).astype(np.float32)
        if self.item_up_t is None:
            self.item_up_t = np.zeros_like(self.item_t)
        self.item_up_t = np.where(self.item_up, self.item_up_t + DT, 0.0).astype(np.float32)
        was_up_ = self.item_up.copy()
        self.item_up |= self.item_t <= 0
        for m_, k_ in zip(*np.nonzero(self.item_up & ~was_up_)):      # an item came back: heard within earshot
            self.note_respawn(int(k_), np.arange(self.n)[np.arange(self.n) // (self._others_arr().shape[1] + 1) == m_])
        for k_, id_ in enumerate(self.big_ids):
            if id_ >= 0:
                self.stats["big_up"][k_] += int(self.item_up[:, id_].sum())
        self.stats["big_frames"] += self.item_up.shape[0]
        if self.nI:
            dxy = _norm(s[:, None, :2] - self.item_pos[None, :, :2], axis=2)
            dz = np.abs(s[:, None, 2] - self.item_pos[None, :, 2])
            touch = (dxy < 36) & (dz < PICK_Z) & np.repeat(self.item_up, self.G, axis=0) & (self.hp > 0)[:, None]
            for i, it in zip(*np.nonzero(touch)):
                m = i // self.G
                if not self.item_up[m, it]:
                    continue                                  # the other player took it this frame
                kind, val, resp, cap, lab = self.item_def[it]
                took = False
                if self.kind[m] != NORMAL and kind in ("wp", "am", "pack") and self.run_k[i] < 0:
                    continue                                  # aim / drill / movement rounds: no weapons or ammo (item runs: everything)
                if RDRILL and self.rdr_m[m]:                  # (RDRILL) a rail drill: no item of any kind
                    self.stats["rdrill"][12] += 1
                    continue
                if JUMP_PAST_PICK and self.jrun[i] and not self.jrun_past[i] and it == self.jrun_it[i]:
                    continue                                  # (JUMP_PAST_PICK) a jump run's own target: only once he is past the jump
                gain = 0.0
                if kind == "hp" and self.hp[i] < cap:
                    gain = min(cap, self.hp[i] + val) - self.hp[i]
                    self.hp[i] += gain
                    took = True
                    self.stats["pick_mega" if lab == "MH" else "pick_hp"] += 1
                elif kind == "ar" and self.armor[i] < cap:
                    gain = min(cap, self.armor[i] + val) - self.armor[i]
                    self.armor[i] += gain
                    took = True
                    self.stats["pick_ra" if lab == "RA" else "pick_ar"] += 1
                elif kind == "wp":
                    had_wp = bool(self.has[i, val])
                    self.has[i, val] = True
                    self.ammo[i, val] = min(AMMO_MAX[val], self.ammo[i, val] + cap)
                    took = True
                    self.stats["pick_wp"] += 1
                    self.stats["pick_wpnew"] += int(not had_wp)
                elif kind == "am" and self.ammo[i, val] < AMMO_MAX[val]:
                    self.ammo[i, val] = min(AMMO_MAX[val], self.ammo[i, val] + cap)
                    took = True
                    self.stats["pick_am"] += 1
                elif kind == "pack" and (self.ammo[i] < AMMO_MAX).any():
                    self.ammo[i] = np.minimum(AMMO_MAX, self.ammo[i] + PACK_AMMO * self.has[i])
                    took = True
                    self.stats["pick_am"] += 1
                if took and (lab in ("MH", "RA", "YA", "GA") or kind == "wp"):
                    self._hear(0, np.array([i]), 0 if lab == "MH" else 1 if lab == "RA" else 2 if kind == "ar" else 3)
                if took:
                    self.note_take(int(i), int(it))          # (N_V02: when he last took it; who heard or saw a big one taken)
                    if PRO_START_P > 0 and self.pro_mm[self._match_of(int(i))]:      # (PRO_START_P) the pro starts' pickups
                        PS_ = self.stats["pro_start"]
                        PS_[12] += 1
                        if lab in ("MH", "RA", "YA"):
                            PS_[10] += 1
                            PS_[11] += float(self._counted(int(i)))
                    if int(it) in self.big_ids:              # (--aux, "who gets there first") the mega or the red armor: who took it
                        self.aux_take.append((int(i), self.big_ids.index(int(it))))
                        if i < len(self.race_n):             # (1.9a) the item race's count (a record of the truth: nothing reads it in play)
                            self.race_n[int(i), self.big_ids.index(int(it))] += 1
                own_ = (bool(self.jrun[i]) and it == self.jrun_it[i]) or (False and self.run_k[i] >= 0)    # (a jump run or MOVE25 course: target stays up)
                if took and lab in ("MH", "RA") and not own_:
                    k_ = 0 if lab == "MH" else 1
                    self.note_pickup(int(i), k_)
                    self.stats["big_wait"][k_] += float(self.item_up_t[m, it])
                    self.stats["big_taken"][k_] += 1
                new_wp = took and kind == "wp" and not had_wp
                if took and kind == "wp" and not self.first_wp[i]:
                    self.first_wp[i] = True
                    self.stats["first_wp"] += np.array([float(self.life_t[i]), 1.0])
                if took and self.items_room[i]:              # the items room: each pickup counts, and he can always take the next
                    reward[i] += ITEMS_ROOM_REWARD
                    r_long[i] += ITEMS_ROOM_REWARD
                    self.hp[i], self.armor[i] = 100.0, 0.0
                    self.stats["lab_items"][0 if lab == "MH" else 1] += 1
                if took:
                    # health and armor by the points gained; a weapon he did not have counts as 25 points, one he
                    # has already (ammo) as nothing, so standing on a weapon's spot earns nothing
                    pts_ = gain if kind in ("hp", "ar") else 25.0 if new_wp else 0.0
                    pay_ = self.item_reward * pts_ / 100.0
                    if (kind, val) in PICK_BY:
                        self.stats["pick_by"][PICK_BY[(kind, val)]] += 1
                        self.stats["pick_by"][8 + PICK_BY[(kind, val)]] += float(pts_)
                    if BIG_PICK_SEQ and kind == "wp" and (not False or False) and not own_:        # (v0.3.8 / 2.4d PICK24) the big three a life by order
                        b_ = (RL, LG, RG).index(int(val)) if int(val) in (RL, LG, RG) else -1
                        pay_ = self._big_seq(i, b_, had_wp) if b_ >= 0 else 0.0
                        if SMALL_ZERO and pay_:              # (SMALL_ZERO) the other loses as much
                            for o_ in self._mates(i):
                                reward[o_] -= pay_
                                r_long[o_] -= pay_
                                if PAY_SPLIT:
                                    self._pt("big_order", o_, -pay_)
                    elif BIG_PICK > 0 and kind == "wp" and (not False or False) and not own_:      # (v0.3.1) the big three once a life, nothing else
                        b_ = (RL, LG, RG).index(int(val)) if int(val) in (RL, LG, RG) else -1
                        pay_ = BIG_PICK if b_ >= 0 and not self.big_got[i, b_] else 0.0
                        if b_ >= 0:
                            self.big_got[i, b_] = True
                    if BIG_ONCE and kind == "wp" and BIG_PICK > 0 and not BIG_PICK_SEQ and pay_ > 0 and self.big_got[i].sum() > 1:
                        pay_ = 0.0                                          # (BIG_ONCE) only the first of the three pays
                    per_ = (ITEM_RATE_HP > 0 or ITEM_RATE_AR > 0 or ITEM_PT_LO > 0) and kind in ("hp", "ar") and not own_     # (ITEM_RATE, ITEM_PT_LO) by the points gained
                    if per_ and ITEM_PT_LO > 0:                             # (ITEM_PT_LO) the points at or under 100, and above it
                        old_ = float(self.hp[i] if kind == "hp" else self.armor[i]) - float(gain)
                        lo_ = min(max(0.0, 100.0 - old_), float(gain), float(pts_))
                        fl_r = lo_ * ITEM_PT_LO + (float(pts_) - lo_) * ITEM_PT_HI
                        self.stats["item_pt"][0] += lo_
                        self.stats["item_pt"][1] += float(pts_) - lo_
                        if ITEM_DECAY > 0:                                  # (ITEM_DECAY) what was paid above 100, to charge back as it decays
                            if self.pt_bal is None or len(self.pt_bal) != self.n:
                                self.pt_bal = np.zeros((self.n, 2), np.float64)
                            self.pt_bal[i, 0 if kind == "hp" else 1] += float(pts_) - lo_
                    else:
                        fl_r = float(pts_) * (ITEM_RATE_HP if kind == "hp" else ITEM_RATE_AR) if per_ else 0.0
                    if per_:
                        pay_ += fl_r
                        for o_ in self._mates(i):                           # (zero-sum) the enemy loses as much
                            reward[o_] -= fl_r
                            r_long[o_] -= fl_r
                    elif ITEM_FLAT and lab in ITEM_FLAT and not own_:
                        pay_ += ITEM_FLAT[lab]
                        for o_ in self._mates(i):                           # (zero-sum) the enemy loses as much
                            reward[o_] -= ITEM_FLAT[lab]
                            r_long[o_] -= ITEM_FLAT[lab]
                    if PAY_SPLIT:
                        fl_ = fl_r if per_ else float(ITEM_FLAT[lab]) if (ITEM_FLAT and lab in ITEM_FLAT and not own_) else 0.0
                        if fl_:
                            nm_ = ("item_" + lab) if lab in ("MH", "RA", "YA") else "item_flat_other"
                            self._pt(nm_, i, fl_)
                            for o_ in self._mates(i):
                                self._pt(nm_, o_, -fl_)
                        self._pt("big_order" if kind == "wp" and (BIG_PICK_SEQ or BIG_PICK > 0) else "item_points", i, float(pay_) - fl_)
                    if CONTEST and not own_:                 # (2.2c) the contest pay at this pickup (and his steal), off what it paid him
                        self._cb_pick(i, it, pay_, reward, r_long, s)
                    if RAIL_CHAIN and kind == "wp" and int(val) == RG and not had_wp and not own_ and self.run_k[i] < 0:
                        self._rc_pick(i, reward, r_long)     # (2.2c) the rail taken while he held none: once a life
                    reward[i] += pay_
                    r_long[i] += pay_
                    want_ = lab if lab in ("MH", "RA") else WEAPONS[int(val)].upper() if kind == "wp" else ""
                    if lab == "YA" and it in self.route_item:
                        want_ = self.route_goal[self.route_item.index(it)]    # YA or YA2
                    if want_ in INTENTS and self.intent[i] == INTENTS.index(want_) and not self.intent_done[i]:
                        self.intent_done[i] = True                       # the trip he chose is complete
                        if True and kind == "wp":
                            self.intent_new[i] = True                    # (WEAPON_FREE) a weapon taken ends the choice: read anew at once
                        self.stats["intent_trips"][1] += 1
                        self.stats["intent_reach"] += float(self.intent_t[i])
                    if lab in ("MH", "RA") and self.item_loss > 0:       # the others lose a share: it was theirs to take
                        for o_ in self._mates(i):
                            if self.hp[o_] > 0 and self.run_k[o_] < 0:      # (not in an item run: there everybody is alone)
                                reward[o_] -= self.item_loss * self.item_reward * gain / 100.0
                                self._pt("item_loss", o_, -self.item_loss * self.item_reward * gain / 100.0)
                                r_long[o_] -= self.item_loss * self.item_reward * gain / 100.0
                    if self.contest_t[m] > 0 and it == self.contest_it[m]:    # the item the round began as a race for
                        self.stats["contest_taken"] += int(self.script[i] == 0)
                        self.contest_t[m] = -1.0
                    if SM_PASS and self.sm_took is not None and int(it) in self.sm_place_of:
                        self.sm_took[i, self.sm_place_of[int(it)]] = True      # (SM_PASS) he took one of this place's items
                    if not own_:
                        self.item_up[m, it] = False
                        self.item_t[m, it] = resp
        self._ps("items_other", reward)
        if ITEM_DECAY > 0 and self.pt_bal is not None and len(self.pt_bal) == self.n:
            # (ITEM_DECAY) the tick-down above 100 charges back what was paid above 100 (not the spawn's 125, not what damage took
            # first); the enemy gains it
            n_ = self.n
            st_ = np.stack([self.hp[:n_], self.armor[:n_]], 1).astype(np.float64)
            self.pt_bal = np.minimum(self.pt_bal, np.maximum(0.0, st_ - 100.0))
            dk_ = np.minimum(np.clip(st_ - 100.0, 0.0, DT), self.pt_bal)
            self.pt_bal -= dk_
            dec_ = dk_.sum(1)
            dec_ *= (self.run_k[:n_] < 0) & ~np.asarray(self.jrun[:n_], bool) & ~np.asarray(self.items_room[:n_], bool)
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
        m25_done = np.zeros(n, bool)
        if self.route is not None:
            # The chosen way pays as he goes (see INTENTS): seconds of it gained, while the item is up or comes up before
            # he can be there. Only steady movement counts; a changed intention starts a new count.
            R_ = self.route
            node = R_.locate(s[:, :3])
            gi_ = self._trip_goal(self.intent, node)
            alt_ = self._alt()
            for m_, X_ in alt_:                              # (a jump run, or jumps open in games: the ways with those jumps)
                gi_[m_] = self._trip_goal(self.intent[m_], node[m_], X_, who=np.nonzero(m_)[0])
            valid = gi_ >= 0
            g_ = np.maximum(gi_, 0)
            t_ = R_.T[g_, node]
            for m_, X_ in alt_:
                t_ = np.where(m_, X_.T[g_, node], t_)
            tb_ = t_                                         # (the shortest set's seconds)
            phi = np.where(valid, t_ + _norm(R_.nodes[node] - s[:, :3], axis=1) / 320.0, 0.0)
            grp = np.arange(n) // (self._others_arr().shape[1] + 1)
            it_ = np.array(self.route_item)[np.minimum(g_, len(self.route_item) - 1)]     # (a holding place's row is no item's: "soon" below)
            soon = self.item_up[grp, it_] | (self.item_t[grp, it_] < phi + 5.0) | (self.intent >= EN_INTENT)
            nb_ = None
            if nb_ is not None:                              # (NEAR23) a bound place: "soon" = there by his knowledge and of use to him
                soon = np.where(nb_, self.nr_ok[:n], soon)
            gone_before = self.intent_gone.copy()
            self.intent_gone = valid & ~soon & (self.intent > 0)
            gb_ = np.minimum(g_, self.bel_t.shape[1] - 1)
            rs_ = np.array([float(self.item_def[i_][2]) for i_ in it_], np.float32)
            bt_ = self.bel_t[np.arange(n), gb_]
            soon_b = (bt_ >= rs_) | (np.maximum(0.0, rs_ - bt_) < phi + 5.0) | (self.intent >= EN_INTENT)
            self.intent_gone = valid & ~soon_b & (self.intent > 0) & (self.intent < HOLD_INTENT)
            if nb_ is not None:                              # (NEAR23) a bound place gone by his knowledge, or of no use to him now
                self.intent_gone = np.where(nb_, nb_ & ~self.nr_ok[:n] & (self.hp[:n] > 0) & ~self.intent_done[:n], self.intent_gone)
                ng_ = nb_ & self.intent_gone & ~gone_before[:n] & self._ez_game()
                if ng_.any():
                    self.stats["nr"][3] += float(ng_.sum())
                    kk_ = self.nr_ckind[np.nonzero(ng_)[0], self.near_c[:n][ng_]]
                    np.add.at(self.stats["nr_kind"][:, 2], np.maximum(kk_, 0), 1.0)
            en_, vis_ = self.note_hunt(valid)            # nothing is known of him any more (FIGHT_TARGET, HUNT)
            self._cmb_arrive()
            self._fg_note()
            self.stats["en_frames"] += np.array([(en_ & (self.script == 0) & (self.hp > 0)).sum(), (en_ & self.legs_on).sum(),
                                                 (en_ & vis_ & (self.script == 0)).sum()], np.float64)
            if self.hold_n:                                  # a holding place as the target (TARGETS): reached where he stands at it,
                hd_ = self.intent >= HOLD_INTENT             # given up where no way leads to it
                at_, new_ = self.note_holds()
                self.intent_gone = self.intent_gone | (hd_ & (~valid | (t_ >= 1e8)))
                up_ = hd_ & (self.script == 0) & (self.hp > 0)
                new_ = new_ & up_
                self.stats["intent_trips"][1] += int(new_.sum())
                self.stats["intent_reach"] += float(self.intent_t[new_].sum())
                self.stats["hold_frames"] += np.array([up_.sum(), (up_ & self.legs_on).sum(), (up_ & at_).sum(),
                                                       (up_ & np.asarray(self.visible, bool)[:len(up_)]).sum(), new_.sum(),
                                                       np.hypot(s[:, 3], s[:, 4])[up_ & ~at_].sum()], np.float64)
            self.intent_phi0 = np.where(self.intent_changed, np.maximum(phi, 1.0), self.intent_phi0).astype(np.float32)
            # Only ground never reached before on this trip pays (the least seconds-to-go so far). Until 2026-10-08 every
            # frame's change paid unless it was a jump of 0.4 s or more: a fall cost nothing and the walk back was paid
            # again (at Blood Run's red armor four falls in a minute paid 2.9 times the armor), and backing off from a goal
            # chosen close by ran the trip's balance far below zero. Now a trip pays at most its item and never less than 0.
            self.intent_best = np.where(self.intent_changed, phi, self.intent_best).astype(np.float32)
            gain = np.maximum(0.0, self.intent_best - phi)
            self.intent_best = np.minimum(self.intent_best, phi).astype(np.float32)
            pay = valid & soon & ~self.intent_changed & ~self.intent_done & (self.script == 0) & (self.hp > 0) & ~self.rjrun   # (RJ_RUN_P: nothing for the way)
            if self.hold_n:                                  # (nothing is paid for the way to a holding place, nor for speed on it)
                pay = pay & (self.intent < HOLD_INTENT)
            pay = pay & (self.intent != EN_INTENT)
            worth =self.item_reward * np.array(INTENT_VALUE, np.float32)[self.intent]      # the whole way is worth the pickup
            # a trip given up pays nothing (v9); one whose item another player took is not given up
            claw = self.intent_changed & (prev_int > 0) & ~prev_done & ~in_run & ~gone_before[:len(prev_int)]
            reward -= self.intent_paid * claw
            self._pt("way_claw", ar, -(self.intent_paid * claw))
            fast_ = np.where(self.intent_paid > 0, self.intent_fast, 0.0)      # the part of it that was pay for speed (a new life
            r_long -= (self.intent_paid - fast_) * claw                        # put intent_paid to nothing: _fresh)
            self.intent_fast = np.where(claw | self.intent_done, 0.0, fast_).astype(np.float32)
            self.intent_paid = np.where(claw | self.intent_done, 0.0, self.intent_paid).astype(np.float32)
            pay_now = self.intent_seek * worth * gain / self.intent_phi0 * pay
            sw_chg = self.intent_changed                     # (2.1a, INSTR) a change of target the instruction made is the head's decision:
            reward += pay_now - INTENT_SWITCH * (sw_chg & (prev_int > 0) & ~in_run)
            self._pt("way", ar, pay_now)
            r_long += pay_now - INTENT_SWITCH * (sw_chg & (prev_int > 0) & ~in_run)
            self.intent_paid = (self.intent_paid + pay_now).astype(np.float32)
            if self.hold_n:                                  # (leaving a holding place costs nothing, as leaving "nothing")
                free_ = INTENT_SWITCH * (sw_chg & (prev_int >= HOLD_INTENT) & ~in_run)
                reward += free_
                r_long += free_
            if PACE_PAY or SPEED_PAY or SPEED_PAY_RUN:       # faster than running pace on his way, nobody about (see PACE_PAY, SPEED_PAY)
                if getattr(self, "pace_g", None) is None or len(self.pace_g) != n:
                    self.pace_g = np.zeros(n, np.float32)    # new ground gained lately (seconds of the way; 0.5 = running pace)
                self.pace_g = (0.95 * self.pace_g + np.where(pay, gain, 0.0)).astype(np.float32)
                sp_h = np.hypot(s[:, 3], s[:, 4])
                trip = pay & ~in_run & ~self.visible & (self.seen_t > 1.5)
                if SPEED_LOS:                                # (SPEED_LOS) out of his line of sight, whichever way he faces
                    c_ = np.nonzero(trip & (sp_h > SPEED_LO))[0]
                    if len(c_):
                        eye_ = self._eye(s)[c_]
                        for o_ in self._others_arr()[c_].T:     # (every other player of his group)
                            los_ = self._los(eye_, s[o_, :3] + np.array([0, 0, 8.0], np.float32))
                            los_ &= _norm(s[o_, :3] - s[c_, :3], axis=1) < 4000
                            los_ &= self.rsp_wait[o_] <= 0
                            trip[c_[los_]] = False
                fast = trip & (self.pace_g > 0.3)
                pace_now = PACE_PAY * DT * _clip(sp_h / 320.0 - 1.0, 0.0, 1.0) * fast
                if SPEED_PAY or SPEED_PAY_RUN:               # per stretch of new ground, by the speed he covers it at (see SPEED_PAY)
                    new_ = np.minimum(np.where(pay, gain, 0.0), 3.0 * DT)      # (a teleporter's leap counts as three frames' running)
                    sp_f = (320.0 / SPEED_HI) * new_ * _clip((sp_h - SPEED_LO) / (SPEED_HI - SPEED_LO), 0.0, 1.0)
                    run_ok = in_run & (self.script == 0) & (self.hp > 0) & ~self.rjrun & ~False     # (RJ_RUN_P: nor for speed)
                    pace_now = pace_now + SPEED_PAY * sp_f * trip
                    reward += SPEED_PAY_RUN * sp_f * run_ok
                    self._spr_now = (SPEED_PAY_RUN * sp_f * run_ok).astype(np.float32)   # (JRUN_SPEED_BACK) given back with a failed try
                    self._pt("speed_run", ar, SPEED_PAY_RUN * sp_f * run_ok)
                    self.stats["speed_pay"] += float((SPEED_PAY * sp_f * trip).sum())
                    self.stats["speed_pay_run"] += float((SPEED_PAY_RUN * sp_f * run_ok).sum())
                    self.stats["speed_frames"] += int(((sp_f > 0) & (trip | run_ok)).sum())
                reward += pace_now
                self._pt("speed", ar, pace_now)
                self.intent_paid = (self.intent_paid + pace_now).astype(np.float32)     # a trip given up gives it back
                self.intent_fast = (self.intent_fast + pace_now).astype(np.float32)     # ... as pay for speed, not the game's
                self.stats["pace_pay"] += float(pace_now.sum())
                self.stats["pace_frames"] += int((fast & (sp_h > 320.0)).sum())
                self.stats["trip_frames"] += int(trip.sum())
                self.stats["trip_speed"] += float(sp_h[trip].sum())
            self._ps("intent_switch", reward)
            run = in_run & (self.script == 0)
            if run.any():                                   # item runs: the way gained against the clock, a bonus on taking it
                alive = run & (self.hp > 0)
                aw_ = alive & ~self.rjrun                    # (RJ_RUN_P: a rocket jump run pays its arrival only, below)
                reward += RUN_SCALE * (np.where(pay, gain, 0.0) - DT) * aw_
                r_long += RUN_SCALE * (np.where(pay, gain, 0.0) - DT) * aw_
                sp_ = np.hypot(s[:, 3], s[:, 4])
                self.stats["move_frames"] += int(aw_.sum())
                self.stats["move_speed"] += float(sp_[aw_].sum())
                self.stats["move_fast"] += int(((sp_ > 330) & (s[:, 6] < 0.5) & aw_).sum())
                arr = run & self.intent_done & (self.run_k > 0) & (self.intent == self.run_k) & ~self.rjrun     # (the pickup may be booked after this block: no "since last frame" test)
                gone = run & ~arr & (self.run_k > 0) & (self.intent == self.run_k) & valid & ~soon & ~self.intent_done & ~self.rjrun
                rr = np.nonzero(alive & self.rjrun)[0] if self.rj_live else ()     # (RJ_RUN_P) rocket jump runs: at the landing, or not
                if len(rr):
                    self._rj_step(rr, s, prev, reward, r_long)
                self.jrun_new[:] = False
                jr = np.nonzero(alive & self.jrun)[0]       # jump runs: over the gap, fallen short of it, or out of time
                if len(jr):
                    self.stats["jump_frames"] += len(jr)
                    self.jrun_t[jr] -= DT
                    kk_ = self.jrun_k[jr]
                    A_, B_, p_ = self.jump_a[kk_], self.jump_b[kk_], s[jr, :3]
                    self.jrun_paid[jr] += (pay_now[jr] + RUN_SCALE * np.where(pay[jr], gain[jr], 0.0)).astype(np.float32)
                    if JRUN_SPEED_BACK and getattr(self, "_spr_now", None) is not None and len(self._spr_now) == n:
                        if getattr(self, "jrun_spd", None) is None or len(self.jrun_spd) != n:
                            self.jrun_spd = np.zeros(n, np.float32)
                        self.jrun_spd[jr] += self._spr_now[jr]   # (its own counter: the speed pay is in reward only, not r_long)
                    self.jrun_edge[jr] |= (np.hypot(p_[:, 0] - A_[:, 0], p_[:, 1] - A_[:, 1]) < 120.0) & (np.abs(p_[:, 2] - A_[:, 2]) < 64.0)
                    landed_ = (s[jr, 6] > 0.5) | ((prev[jr, 5] < 0.0) & (s[jr, 5] > 0.0))   # on the floor, or touched it and jumped again inside the frame
                    ov_ = ~self.jrun_over[jr] & self.jrun_edge[jr] & (_norm(p_ - B_, axis=1) < 110.0) & (landed_ | arr[jr])
                    if JUMP_OVER_ANY:                        # (JUMP_OVER_ANY) over it from his own take-off
                        L_ = self.jrun_lift[jr]
                        gap_ = np.hypot(A_[:, 0] - B_[:, 0], A_[:, 1] - B_[:, 1])
                        if JUMP_OVER_ANY >= 2:                   # (=2) from the take-off's side, at its height
                            u_ = (A_[:, :2] - B_[:, :2]) / np.maximum(gap_, 1e-6)[:, None]
                            far_ = ((L_[:, :2] - B_[:, :2]) * u_).sum(1) >= 0.5 * gap_
                            high_ = np.abs(L_[:, 2] - A_[:, 2]) <= 48.0
                            ring_ = 128.0
                        else:
                            far_ = np.hypot(L_[:, 0] - B_[:, 0], L_[:, 1] - B_[:, 1]) >= 0.6 * gap_
                            high_ = L_[:, 2] >= np.minimum(A_[:, 2], B_[:, 2]) - 48.0
                            ring_ = 110.0
                        at_ = (_norm(p_ - B_, axis=1) < ring_) & (p_[:, 2] >= B_[:, 2] - 40.0)
                        if JUMP_OVER_ANY >= 2:                   # (=2) this rule alone: "been at the take-off, then at the landing
                            ov_ = ~self.jrun_over[jr] & at_ & far_ & high_ & landed_    # some way" counted walks round (Hektik 15)
                            if JUMP_OVER_ANY >= 3:               # (=3) ... and down no shorter than the gap less 64 u from the take-off
                                ov_ &= ((p_[:, :2] - A_[:, :2]) * -u_).sum(1) >= gap_ - 64.0
                        else:
                            ov_ |= ~self.jrun_over[jr] & at_ & far_ & high_ & landed_
                        self.jrun_lift[jr[landed_]] = p_[landed_]
                    self.jrun_over[jr[ov_]] = True
                    _ov_pay = JUMP_OVER_PAY
                    if _ov_pay > 0:                          # (JUMP_OVER_PAY) over the gap: paid once a try, kept
                        reward[jr[ov_]] += _ov_pay
                        r_long[jr[ov_]] += _ov_pay
                    for i_ in (jr[ov_ & self.jrun_open[jr]] if JUMP_WEIGHT else ()):   # (JUMP_WEIGHT) over: into his success
                        self._jump_learn(int(self.jrun_k[i_]), True)
                        self.jrun_open[i_] = False
                    oc_ = ov_ & self._counted(jr)
                    self.stats["jump_far"][1] += int((oc_ & ~self.jrun_far[jr]).sum())
                    self.stats["jump_far"][3] += int((oc_ & self.jrun_far[jr]).sum())
                    past_ = ov_ | ((_norm(p_ - B_, axis=1) < 110.0) & landed_)     # landed at the jump's landing, over it or
                    self.jrun_past[jr[past_]] = True                                        # round it: from here the plain ways with
                    self.jrun_f[jr[past_]] = 0                                              # the pros' jumps, to the item
                    _jstat_cap = 63
                    np.add.at(self.stats["jump_over"], np.minimum(kk_[ov_ & self._counted(jr)], _jstat_cap), 1)
                    at_gap_ = np.hypot(p_[:, 0] - B_[:, 0], p_[:, 1] - B_[:, 1]) < np.hypot(A_[:, 0] - B_[:, 0], A_[:, 1] - B_[:, 1]) + 150.0
                    short_ = self.jrun_edge[jr] & ~self.jrun_over[jr] & at_gap_ & (p_[:, 2] < np.minimum(A_[:, 2], B_[:, 2]) - 90.0)
                    np.add.at(self.stats["jump_short"], np.minimum(kk_[short_ & self._counted(jr)], _jstat_cap), 1)
                    for i in jr[(short_ | (self.jrun_t[jr] <= 0)) & ~arr[jr]]:
                        reward[i] -= float(self.jrun_paid[i])    # a try that ends without the item gives back what its way paid
                        r_long[i] -= float(self.jrun_paid[i])
                        if JRUN_SPEED_BACK and getattr(self, "jrun_spd", None) is not None:
                            reward[i] -= float(self.jrun_spd[i])  # ... and its speed pay (JRUN_SPEED_BACK; reward only)
                        self._jump_place(int(i))
                for i in np.nonzero(arr | gone | (run & (self.run_k == 0)))[0]:
                    if self.jrun_new[i]:
                        continue
                    if arr[i]:
                        reward[i] += RUN_ARRIVE
                        r_long[i] += RUN_ARRIVE
                        self.stats["move_arrive"] += 1
                    if self.jrun[i]:
                        if self.rc is not None:              # (ROUTE_COPY) the try ends at the armor, or not
                            self.rc_arr[i] = bool(arr[i])
                        self._jump_place(int(i))            # the next try
                    else:
                        self._run_pick(int(i))
            self.intent_phi = phi.astype(np.float32)

        self._ps("runs", reward)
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
        # deaths, frags, respawns
        self.rsp_born[:] = False                         # point chosen now, by where the enemy is now (see _spawn)
        back_ = np.nonzero(self.rsp_wait > 0)[0]
        self.rsp_wait[back_] -= 1
        for v in back_[self.rsp_wait[back_] == 0]:
            self._spawn(int(v), avoid=s[self._others_arr()[v, 0], :3])
            self.rsp_born[v] = True
            self.state = s = self.w.state()
        done = m25_done                                     # end of the round (memory and returns reset here only)
        died = np.zeros(n, bool)
        events = []
        dead = np.nonzero(self.hp <= 0)[0]
        dead = dead[self.rsp_wait[dead] <= 0]
        for v in dead:
            k = st["killer"][v] if st["killer"][v] >= 0 else attacker[v]
            gm_ = GAME_ON and bool(self.game[self._match_of(v)])    # a whole game or a late round (GAME_P): the game's score,
            if gm_:                                                 # and with WIN_PAY the frag is paid by the game (_game_step)
                self.g_flat[v] -= 1.0
                if WIN_SHADOW:
                    self.ws_flat[v] -= 1.0
                    if k >= 0 and k != v:
                        self.ws_flat[k] += 1.0
                if k >= 0 and k != v:
                    self.g_flat[k] += 1.0
                else:
                    self.frags_r[v] -= 1                    # (his own hand or the world: a point off him)
            reward[v] -= 1.0
            self.wb_cb[v] -= 1.0
            self._pt("death", v, -1.0)
            if k >= 0 and k != v and self.cf_side[k] and self.cf_side[v] and self.cf_side[k] != self.cf_side[v]:
                self.stats["cf_stack_kills" if self.cf_side[k] == 1 else "cf_plain_kills"] += 1
            died[v] = True
            if k >= 0 and k != v:
                reward[k] += 1.0
                self.wb_cb[k] += 1.0
                self._pt("frag", k, 1.0)
                self._drop_weapon(int(v), int(k))
                self.frags_r[k] += 1
                self.stats["frags"] += 1
                self.stats[WEAPONS[kill_w.get(v, 0)] + "_frags"] += int(self.script[k] == 0)
                if self.script[v] >= 2:                     # the scripted fighter or the item runner
                    self.stats["frags_vs_bot"] += 1
                    self.stats["vs_persona"][0, self.sc_persona[v]] += 1
                elif self.script[v] == 1:
                    self.stats["target_kills"] += 1
                if self.script[k] >= 2:
                    self.stats["bot_frags"] += 1
                    self.stats["sc_frags_w"][int(kill_w.get(v, 0))] += 1
                    self.stats["vs_persona"][1, self.sc_persona[k]] += 1
                    if self.script[k] == 3 and self.sc_persona[k] == HOLDER and self.rng.random() < HOLD_HUNT_P:
                        self.hunt_t[k], self.x_goal[k] = HOLD_HUNT, -1
            else:
                self.stats["suicides"] += 1
            events.append(dict(victim=int(v), killer=int(k), weapon=int(kill_w.get(v, -1))))
            self.note_death(int(v), int(k))
        for v in dead:
            if self.jrun[v]:                                # (a jump run: the next try)
                self._jump_place(int(v))
                continue
            if self.rjrun[v]:                               # (a rocket jump run: the next try)
                self._rj_place(int(v))
                continue
            if self._wait_on(int(v)):                       # (RESPAWN_QL) out of play for the game's respawn wait
                continue
            self._spawn(int(v), avoid=s[self.foe[v], :3], close=True if self.kind[v // self.G] in (AIM, DRILL) else None)
            if self.goal[v] >= 0:
                self._new_goal(int(v))
        lo, hi = self.w.bounds()
        out = np.nonzero(s[:, 2] < lo[2] - 64)[0]            # fell out of the map: a suicide
        out = out[self.rsp_wait[out] <= 0]
        for v in out:
            if not died[v]:
                gm_ = GAME_ON and bool(self.game[self._match_of(v)])
                if gm_:                                      # (a whole game: a point off him, and the death is an event)
                    self.g_flat[v] -= 1.0
                    if WIN_SHADOW:
                        self.ws_flat[v] -= 1.0
                    self.frags_r[v] -= 1
                    events.append(dict(victim=int(v), killer=-1, weapon=-1))
                reward[v] -= 1.0
                self.wb_cb[v] -= 1.0
                self._pt("death", v, -1.0)
                died[v] = True
                self.stats["suicides"] += 1
                if self._wait_on(int(v)):                   # (RESPAWN_QL) out of play for the game's respawn wait
                    continue
                self._spawn(int(v), avoid=s[self.foe[v], :3])
                if self.jrun[v]:                            # (a jump run: the next try)
                    self._jump_place(int(v))
                if self.rjrun[v]:                           # (a rocket jump run: the next try)
                    self._rj_place(int(v))
                if self.goal[v] >= 0:
                    self._new_goal(int(v))
        self._ps("deaths_other", reward)
        # short rounds (curriculum): restart both players near each other every ~round_len seconds
        self.round_t += DT
        if GAME_ON:                                          # whole games and late rounds: their clock, and the frame's pay by the game
            self._game_step(reward)
        self._ps("win_pay", reward)
        cf_ = np.nonzero(self.cf_t > 0)[0]
        if len(cf_):
            self.cf_t[cf_] -= DT
            for m_ in cf_[self.cf_t[cf_] <= 0]:
                self._collect_to_fight(int(m_))
        klen = np.where(self.kind == NORMAL, self.round_len, np.where(self.kind == MOVE, self.move_len, 15.0))
        if RDRILL:                                           # (RDRILL) a drill lasts RDR_LEN seconds to the frame (no round_fac)
            klen = np.where(self.kind == RDR, (RDR_LEN - 0.5 * DT) / self.round_fac, klen)
        if self.fixed_kind is not None:
            klen = np.full(self.M, self.round_len)
        ends = np.nonzero(self.round_t > klen * self.round_fac)[0]
        if GAME_ON:                                          # (a whole game ends at its limit, to the frame)
            ends = np.nonzero(np.where(self.game > 0, self.g_tick >= (self.g_end if MOMENTS else GAME_FRAMES), self.round_t > klen * self.round_fac))[0]
            ends = self._ot_ends(ends)
        contest_m = []
        for m in ends:
            if GAME_ON and self.game[m]:                     # a whole game or a late round is over: its result into the counters
                self._wsh_cut(int(m))                        # (WIN_SHAPE_K) cut before its end: PSI there is 0 (0 at the end anyway)
                self._game_end(int(m))
            if RDRILL and self.rdr_m[m]:                     # (RDRILL) a drill is over
                self._rdr_end(int(m))
            self.round_fac[m] = self.rng.uniform(0.67, 1.33)
            self.drop_w[m] = -1
            self.run_k[self._seats(int(m))] = -1
            self.jrun[self._seats(int(m))] = False
            self.jrun_open[self._seats(int(m))] = False      # (JUMP_WEIGHT: a try cut by the run's end counts nothing)
            self.rjrun[self._seats(int(m))] = False
            self.cf_side[self._seats(int(m))] = 0
            self.cf_t[m] = -1.0
            q_ = self._item_run_start(int(m))                # an item run in a share of the rounds (RUN_LEN)
            if q_ is not None:
                self.round_t[m] = 0.0
                done[q_] = True
                continue
            rck_ = 0
            if rck_:                                         # (RACE) a race stretch, in its share of the playing time (before the drill's and the games' draws)
                self.round_t[m] = 0.0
                self._rc_start(int(m), stagger=rck_ == 2)
                done[self._seats(int(m))] = True
                continue
            rdk_ = self._rdr_draw(int(m)) if RDRILL else 0
            if rdk_:                                         # (RDRILL) a rail drill, in its share of the playing time (before the games' draw)
                self.round_t[m] = 0.0
                self._rdr_start(int(m), stagger=rdk_ == 2)
                done[self._seats(int(m))] = True
                continue
            if GAME_ON and self._game_draw(int(m)):          # a whole game or a late round, in their share of the games' time
                done[self._seats(int(m))] = True
                continue
            self.round_t[m] = 0.0
            a_, b_ = self.G * m, self.G * m + 1
            P = list(range(self.G * m, self.G * m + self.G))
            done[P] = True
            # kind_p is the share of playing TIME per kind: normal rounds last much longer than the others, so
            # the chance of starting each kind is weighted by 1 / its length
            wts = np.asarray(self.kind_p, np.float64) / np.array([self.round_len, 15.0, 15.0, self.move_len])
            if GAME_ON and self._game_ok():                  # (the whole games' and late rounds' part of the games' time was drawn above)
                wts[0] *= max(0.0, 1.0 - GAME_P - LATE_P - MOMENT_P)
            kd = int(self.rng.choice(4, p=wts / wts.sum()))
            if self.rng.random() < self.drill_p:            # older option: share of one-weapon rounds
                kd = DRILL
            if self.fixed_kind is not None:
                kd = self.fixed_kind[0]
            if (kd == MOVE and self.field is None) or self.G > 2:      # more than two players: plain fights only
                kd = NORMAL
            self.kind[m] = kd
            self.mode[m] = -1
            self.script[a_] = self.script[b_] = 0
            self.goal[a_] = self.goal[b_] = -1
            if self.fixed_kind is not None:                 # test rooms decide who the odd player is
                self.script[b_] = self.fixed_kind[1]
                if kd == AIM:
                    self.mode[m] = int(self.rng.choice(self.aim_weapons))
                elif kd == DRILL:
                    self.mode[m] = int(self.rng.choice(self.drill_weapons))
            elif kd == DRILL:
                self.mode[m] = int(self.rng.choice(self.drill_weapons))
                self.drill_mix[m] = self.rng.random() < self.drill_mix_p
            elif kd == AIM:
                self.mode[m] = int(self.rng.choice(self.aim_weapons))
                self.script[b_] = 1
            elif kd == NORMAL and self.route is not None and self.rng.random() < self.runner_p:
                self.script[b_] = 3                          # the item runner, with the all-round fighter's aim
                self.sc_persona[b_] = 0
                if True and TRICK_P.sum() > 0 and self.rng.random() < TRICK_P.sum():   # ... or one of the three in his place
                    self.sc_persona[b_] = (HOLDER, LOBBER, WATCHER)[int(self.rng.choice(3, p=TRICK_P / TRICK_P.sum()))]   # (until 2026-10-10
                    self.hold_ahead[b_] = self.sc_persona[b_] == HOLDER and self.rng.random() < HOLD_STACK              # only in the yard's rounds)
            elif kd == NORMAL and self.G == 2 and self.rng.random() < self.bot_p:
                self.script[b_] = 2
            if self.script[b_] == 2:
                self.sc_persona[b_] = self.persona_force if self.persona_force is not None else \
                    int(self.rng.choice(len(PERSONAS), p=self.persona_p))
            for q in P:
                self.load_sets[q] = None
            if kd == NORMAL and self.fixed_kind is None:
                u = self.rng.random()
                guns = [g for g in LOAD_GUNS if g in self.map_weapons and (self.sg_spawn or g != SG)]
                if u < self.loadout_p[0]:
                    for q in P:
                        self.load_sets[q] = tuple(int(x) for x in self.rng.choice(guns, min(len(guns), int(self.rng.integers(1, 3))), replace=False))
                elif u < self.loadout_p[0] + self.loadout_p[1]:
                    for q in P:
                        self.load_sets[q] = ()
                elif u >= sum(self.loadout_p[:3]):              # the same single weapon for both (finite ammo)
                    dw = [g for g in self.drill_weapons if g in self.map_weapons or g == MG] or list(self.drill_weapons)
                    self.mode[m] = int(self.rng.choice(dw))
            self.frags_r[a_] = self.frags_r[b_] = 0
            self.snd_t[a_] = self.snd_t[b_] = 99.0
            if kd == AIM or (self.fixed_kind is not None and kd == NORMAL):
                # the target first, then the shooter close by, facing it
                self._spawn(b_, avoid=None)
                self._spawn(a_, avoid=self.w.state()[b_, :3], close=True)
            else:
                self._spawn(a_, avoid=None)
                self._spawn(b_, avoid=self.w.state()[a_, :3], close=0.0 if kd == MOVE else True if kd == DRILL else None)
                for q in P[2:]:
                    self.script[q], self.goal[q], self.frags_r[q], self.snd_t[q] = 0, -1, 0, 99.0
                    self._spawn(q, avoid=self.w.state()[q - 1, :3])
            if kd == MOVE:
                self._new_goal(a_)
                self._new_goal(b_)
            self.item_up[m] = True
            self.item_t[m] = 0.0
            self.contest_t[m] = -1.0
            if CONTEST_P > 0 and kd == NORMAL and self.fixed_kind is None and self.rng.random() < CONTEST_P:
                contest_m.append(int(m))
        if done.any():                                      # a new round: nothing is known
            self.it_t[done], self.e_got[done], self.e_life[done] = 99.0, 0.0, 99.0
            self.bel_t[done] = 99.0
            if self.sm_bel is not None:
                self.sm_bel[done] = 99.0
            self._v02_round(done)
        for m_ in contest_m:                                 # ... but for the rounds that start as a race for a big item
            self._contest_start(m_)
        if GAME_ON and self._late_m:                         # ... and for the late rounds: a drawn score, stacks, item clocks
            for m_ in self._late_m:
                self._late_start(m_)
            self._late_m = []
        if PRO_START_P > 0 and self._pro_put:                # ... and for the pro starts: the moment of a pros' duel
            for pp_ in self._pro_put:
                self._pro_start(pp_[0], pp_[1], pp_[2])
                if len(pp_) > 3:                             # (2.2b, FIGHT_START_P) ... and a fight start: one seat just fragged
                    self._fight_start(pp_[0])
            self._pro_put = []
        if RDRILL:                                           # (RDRILL) the drills' placements, loadouts, counters; his seats flagged
            self._rdr_step(s, st, do_fire, do_w, died)
        if len(dead) or len(out) or len(ends) or self._replaced:
            self.state = s = self.w.state()
            self._replaced = False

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
            vis &= (pkind != MOVE) & (pkind != SOLO) & (pkind != RCE) & ((pkind != COURSE) | self.gun)   # movement / solo / race / course: no other player
            vis &= self.rsp_wait[opp] <= 0
            heard = (~vis) & (dist < HEAR) & (np.hypot(s[opp, 3], s[opp, 4]) > 250) & (pkind != MOVE) & (pkind != SOLO) & (pkind != RCE) & (pkind != COURSE)
            heard = (~vis) & (dist < HEAR) & self.hf_ev[opp] & (pkind != MOVE) & (pkind != SOLO) & (pkind != RCE) & (pkind != COURSE)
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
        self._preaim(s, reward)                              # (PREAIM_PAY) fresh sightings: the counters, always; the pay with the switch on
        self._ps("preaim", reward)
        if TRACK_TRUTH:                                      # (TRACK_TRUTH) the seconds each has not seen the enemy, for info["aux"]
            self._trk_step()
        self.lgq_t = None                                # (off, by a live setting: his clock begins again when it is on)
        self._ps("lg_quiet", reward)
        if GAME_ON:                                          # (WIN_W / FADE_V) the blend in the games; its counters always
            self._wb_blend(reward, info)
        if RDRILL:                                           # (RDRILL) his drill frames: the hands' damage pay of a landed rail and the far rail only
            self._rdr_pay(reward)
        self._pt_end(info)
        info["r_long"] = self.r_long.copy()                  # the game's part of this frame's pay, per player
        if LEGS_LAB:                                         # (stage C, part 1) what his legs chose on the frames they carried him, or
            info["legs_lab"], info["legs_held"] = self.legs_lab.copy(), self.legs_wh.copy()      # would have in a withheld stretch
        if GAME_ON:
            info["win_pay"] = self.win_pay.copy()            # (WIN_PAY) the frame's pay by the game, per player
        if WIN_SHADOW:
            info["win_shadow"] = self.win_shadow.copy()      # (WIN_SHADOW) what WIN_PAY would have paid this frame (never paid)
            info["flat_frag"] = self.ws_flat.copy()          # ... and the flat frag pay of whole games this frame
        self._hand_step(done, died)                          # the weapon in his hand with nobody in view: the counters, always;
        if RJ_TEACH:                                         # (RJ_TEACH) "jump and fire now" for his next frame, for the trainer's --rj-teach
            info["rj_lab"] = self.rj_teach_label()
        info["aux"] = self.aux(st, fall, events, died)      # (stage B, part 1) the truth the trainer's --aux lesson is made of
        if CONTROL_TRUTH:                                    # (CONTROL_TRUTH) "in control" of the frame CONTROL_D ago (labels only)
            self._ctl_step(done, info["aux"])
        if FIGHT_TRUTH:                                      # (FIGHT_TRUTH) the fight odds' label of the frame FIGHT_D ago (labels only)
            self._fight_step(done, info["aux"], st, died)
        obs = self.observe()
        if AWARE_LOG:                                        # (AWARE_LOG) measuring only
            self._aware_log()
        if MOMENTS:                                          # the rounds begun from a saved moment are put in place; this frame's
            self._moment_step(obs, done, died, info)         # moments are saved
        return obs, reward.astype(np.float32), done, info

