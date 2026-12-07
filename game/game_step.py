"""(carry stage 4) one frame of the game (step): methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class StepRecord:
    """The step's record: the values one phase of step() hands to a later one, for this frame only. Made at the top of step()
    and dropped at its end (never kept on the game). A phase unpacks what it reads at its top and writes back what it hands on
    at its end; a note's last brackets give the name the phases' code uses. (The inputs' record is Frame, game/game_inputs.py.)"""
    __slots__ = (
        "act",                   # the actions, a row a seat: keep column cut off, scripted and legs' seats filled in, the fingers' limits applied (a)
        "actions",               # the actions as the caller sent them (actions)
        "attacker",              # who last hurt each seat this frame, -1 nobody (attacker)
        "damage_book",           # this frame's damage: taken, by an enemy, attacker, kill weapon, knocked, by (attacker, victim), killer (st)
        "dead",                  # the seats that died this frame (dead)
        "died",                  # died this frame, by seat (died)
        "done",                  # the round is over for this seat: the done flags (done)
        "duck_at_start",         # the crouch at the frame's start, for instant shots (hs_duck0)
        "duck_before",           # the crouch at the frame's start, a copy of its own, for standing up (was_duck)
        "events",                # this frame's frags and deaths (events)
        "fall_dmg",              # fall damage this frame, by seat (fall)
        "fallers",               # the seats with fall damage (fallers)
        "fell_out",              # the seats that fell out of the map (out)
        "fire",                  # the fire key held; nobody's while waiting to respawn (fire)
        "has_target",            # he has a target with a way (valid)
        "in_run",                # in an item run, run_k >= 0 (in_run)
        "info",                  # what the step returns beside the inputs, the pay and the done flags (info)
        "intent_before",         # the intention before this frame's reading (prev_int)
        "intent_done_before",    # ... and whether its item had been taken (prev_done)
        "item_soon",             # his target's item is up, or comes up before he can be there (soon)
        "jerk",                  # how much the turn command changed: the jerk cost's measure (jerk)
        "kill_weapon",           # the weapon that killed each victim, by seat (kill_w)
        "moves",                 # forward, side and jump-or-crouch keys as the engine takes them (moves)
        "n_seats",               # the number of seats, self.n (n)
        "pay_game",              # the game's part of this frame's pay; the same array as self.r_long (r_long)
        "pitch_turn",            # the pitch change this frame, after the hand (dpit)
        "policy",                # the seats a network plays, script 0 (human)
        "reward",                # this frame's pay, by seat (reward)
        "round_over",            # the seats whose round ended this frame, so far; becomes done (m25_done)
        "seat_ids",              # 0 .. n - 1 (ar)
        "seat_kind",             # each seat's round kind: NORMAL, AIM, DRILL, MOVE (pkind)
        "shots_first_sub",       # ... those aimed with the first substep's view (hs_now)
        "shots_out",             # the shots leaving this frame (do_fire)
        "shots_weapon",          # ... their weapons (do_w)
        "state",                 # the engine's state now, read again after each change: knockback, spawns (s)
        "state_before",          # the engine's state at the frame's start (prev)
        "state_sub1",            # the engine's state after the frame's first substep (hs_s1)
        "switched",              # the weapon key changed his weapon (sw)
        "target_duck",           # ... and its crouch (dk_)
        "target_state",          # where each target's box is for an instant shot: the frame's start (tg_)
        "waiting",               # waiting to respawn (out_)
        "walk",                  # the walk key held (walk)
        "way_gained",            # seconds of way gained: a pickup's, the item seek's, the way pay's; handed on whole as way_left (gain)
        "way_left",              # seconds of way left: the movement rounds', the item seek's, the way pay's; each sets it under its own condition only, so it is handed on whole (phi)
        "way_pay_now",           # what the way paid this frame (pay_now)
        "way_pays",              # the seats the way pays this frame (pay)
        "yaw_sub1",              # his yaw at the first substep (hs_yaw1)
        "yaw_turn",              # the yaw change this frame, after the hand (turn)
    )

    def __init__(self):
        for k in self.__slots__:
            setattr(self, k, None)


class GameStepPart:
    """one frame of the game (step)"""

    def step(self, actions):
        """One frame of the game: its phases in the order a frame runs them. Each phase's docstring says what it reads and what it
        changes; the values one phase hands to a later one go on the step's record (StepRecord, made here, dropped at the end).
        Returns the inputs by group, the pay, the done flags and info."""
        rec = StepRecord()                              # (the frame's values handed from phase to phase)
        rec.actions = actions
        self._step_take_actions(rec)
        self._step_target(rec)
        self._step_keys_mouse_and_weapon(rec)
        self._step_move(rec)
        self._step_costs_sounds_and_counters(rec)
        self._step_telefrags_falls_lava(rec)
        self._step_trigger(rec)
        self._step_shots(rec)
        self._step_projectiles(rec)
        self._step_damage_pay(rec)
        self._step_items(rec)
        self._step_item_decay_and_seek(rec)
        self._step_way_pay(rec)
        self._step_run_pay(rec)
        self._step_stack_and_drops(rec)
        self._step_respawns_and_deaths(rec)
        self._step_round_ends(rec)
        self._step_sight_and_hearing(rec)
        return self._step_finish(rec)

    def _step_move(self, rec):
        """The engine moves everyone through the frame's substeps (the view turning on the way); then the jump held, the travel
        counters, the landings, a crouch kept under a ceiling, the yaw as the engine has it.
        Reads from the step's record: duck_before, in_run, moves, pitch_turn, seat_ids, seat_kind, state_before, walk, yaw_sub1,
            yaw_turn
        Hands on: state, state_sub1, yaw_sub1
        Changes on the game: _air_land_f, duck, jump_held, kn_hit, kn_moves, kn_subs, pitch, state, stats, walk_last, yaw"""
        ar, dpit, hs_yaw1, in_run, moves = rec.seat_ids, rec.pitch_turn, rec.yaw_sub1, rec.in_run, rec.moves
        pkind, prev, turn, walk, was_duck = rec.seat_kind, rec.state_before, rec.yaw_turn, rec.walk, rec.duck_before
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
        rec.state_sub1, rec.yaw_sub1, rec.state = hs_s1, hs_yaw1, s

    def _step_items(self, rec):
        """Items: their respawn clocks, items back (heard), the big items' counters, and the pickups (health, armor, weapons,
        ammo) with their pay.
        Reads from the step's record: pay_game, reward, state, way_gained
        Hands on: way_gained
        Changes on the game: ammo, armor, big_got, big_ids, contest_t, first_wp, has, hp, intent_done, intent_new, item_t, item_up,
            item_up_t, pt_bal, race_n, sm_place_of, sm_took, stats"""
        gain, r_long, reward, s = rec.way_gained, rec.pay_game, rec.reward, rec.state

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
                    self.note_take(int(i), int(it))          # (his belief of the enemy: when he last took it; who heard or saw a big one taken)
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
        rec.way_gained = gain

    def _step_finish(self, rec):
        """The frame's last pay (pre-aim), the pay's books closed into info, the hand's counters, the truth labels, the inputs.
        Returns the step's value: the inputs by group, the pay, the done flags, info.
        Reads from the step's record: damage_book, died, done, events, fall_dmg, info, reward, state
        Changes on the game: lgq_t"""
        died, done, events, fall, info, reward = rec.died, rec.done, rec.events, rec.fall_dmg, rec.info, rec.reward
        s, st = rec.state, rec.damage_book
        self._preaim(s, reward)                              # (PREAIM_PAY) fresh sightings: the counters, always; the pay with the switch on
        self._ps("preaim", reward)
        if TRACK_TRUTH:                                      # (TRACK_TRUTH) the seconds each has not seen the enemy, for info["aux"]
            self._trk_step()
        self.lgq_t = None                                # (off, by a live setting: his clock begins again when it is on)
        self._ps("lg_quiet", reward)
        if GAME_ON:                                          # (WIN_W / FADE_V) the blend in the games; its counters always
            self._wb_blend(reward, info)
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
        if MOMENTS:                                          # (PRO_START_P) the pro starts' frames counted
            self._pro_start_step()
        return obs, reward.astype(np.float32), done, info

