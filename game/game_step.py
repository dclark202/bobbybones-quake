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
        "duck_at_start",         # the crouch at the frame's start, for instant shots (hs_duck0)
        "duck_before",           # the crouch at the frame's start, a copy of its own, for standing up (was_duck)
        "fall_dmg",              # fall damage this frame, by seat (fall)
        "fallers",               # the seats with fall damage (fallers)
        "fire",                  # the fire key held; nobody's while waiting to respawn (fire)
        "in_run",                # in an item run, run_k >= 0 (in_run)
        "intent_before",         # the intention before this frame's reading (prev_int)
        "intent_done_before",    # ... and whether its item had been taken (prev_done)
        "jerk",                  # how much the turn command changed: the jerk cost's measure (jerk)
        "kill_weapon",           # the weapon that killed each victim, by seat (kill_w)
        "moves",                 # forward, side and jump-or-crouch keys as the engine takes them (moves)
        "n_seats",               # the number of seats, self.n (n)
        "pay_game",              # the game's part of this frame's pay; the same array as self.r_long (r_long)
        "pitch_turn",            # the pitch change this frame, after the hand (dpit)
        "policy",                # the seats a network plays, script 0 (human)
        "reward",                # this frame's pay, by seat (reward)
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
        return self._step_rest_of_frame(rec)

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

    def _step_rest_of_frame(self, rec):
        """The rest of the frame, as it was (split into its phases by the next commit).
        Reads from the step's record: attacker, damage_book, fall_dmg, in_run, intent_before, intent_done_before, kill_weapon, n_seats,
            pay_game, reward, seat_ids, seat_kind, state, state_before
        Changes on the game: _pro_put, _replaced, _seats, _spr_now, acq2, acquired, ammo, armor, bare_t, bel_t, big_got, big_ids,
            contest_t, drill_mix, drop_w, e_got, e_life, first_wp, foe, frags_r, g_flat, goal, has, hold_ahead, hp, hunt_t, intent_best,
            intent_done, intent_fast, intent_gone, intent_new, intent_paid, intent_phi, intent_phi0, it_t, item_t, item_up, item_up_t,
            jrun, jrun_edge, jrun_f, jrun_lift, jrun_new, jrun_open, jrun_over, jrun_paid, jrun_past, jrun_spd, jrun_t, kind, known,
            known2, lgq_t, load_sets, mode, pace_g, pt_bal, race_n, rjrun, round_fac, round_t, rsp_born, rsp_wait, run_k, sc_persona,
            script, seek_phi, seen2, seen_t, sm_bel, sm_place_of, sm_took, snd_t, state, stats, vis2, vis_run, vis_run2, visible, wb_cb,
            ws_flat, x_goal"""
        ar, attacker, fall, in_run, kill_w = rec.seat_ids, rec.attacker, rec.fall_dmg, rec.in_run, rec.kill_weapon
        n, pkind, prev, prev_done = rec.n_seats, rec.seat_kind, rec.state_before, rec.intent_done_before
        prev_int, r_long, reward, s, st = rec.intent_before, rec.pay_game, rec.reward, rec.state, rec.damage_book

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
            gone_before = self.intent_gone.copy()
            gb_ = np.minimum(g_, self.bel_t.shape[1] - 1)
            rs_ = np.array([float(self.item_def[i_][2]) for i_ in it_], np.float32)
            bt_ = self.bel_t[np.arange(n), gb_]
            soon_b = (bt_ >= rs_) | (np.maximum(0.0, rs_ - bt_) < phi + 5.0) | (self.intent >= EN_INTENT)
            self.intent_gone = valid & ~soon_b & (self.intent > 0) & (self.intent < HOLD_INTENT)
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
        klen = np.where(self.kind == NORMAL, self.round_len, np.where(self.kind == MOVE, self.move_len, 15.0))
        ends = np.nonzero(self.round_t > klen * self.round_fac)[0]
        if GAME_ON:                                          # (a whole game ends at its limit, to the frame)
            ends = np.nonzero(np.where(self.game > 0, self.g_tick >= GAME_FRAMES, self.round_t > klen * self.round_fac))[0]
            ends = self._ot_ends(ends)
        contest_m = []
        for m in ends:
            if GAME_ON and self.game[m]:                     # a whole game or a late round is over: its result into the counters
                self._wsh_cut(int(m))                        # (WIN_SHAPE_K) cut before its end: PSI there is 0 (0 at the end anyway)
                self._game_end(int(m))
            self.round_fac[m] = self.rng.uniform(0.67, 1.33)
            self.drop_w[m] = -1
            self.run_k[self._seats(int(m))] = -1
            self.jrun[self._seats(int(m))] = False
            self.jrun_open[self._seats(int(m))] = False      # (JUMP_WEIGHT: a try cut by the run's end counts nothing)
            self.rjrun[self._seats(int(m))] = False
            q_ = self._item_run_start(int(m))                # an item run in a share of the rounds (RUN_LEN)
            if q_ is not None:
                self.round_t[m] = 0.0
                done[q_] = True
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
                wts[0] *= max(0.0, 1.0 - GAME_P - MOMENT_P)
            kd = int(self.rng.choice(4, p=wts / wts.sum()))
            if self.rng.random() < self.drill_p:            # older option: share of one-weapon rounds
                kd = DRILL
            if (kd == MOVE and self.field is None) or self.G > 2:      # more than two players: plain fights only
                kd = NORMAL
            self.kind[m] = kd
            self.mode[m] = -1
            self.script[a_] = self.script[b_] = 0
            self.goal[a_] = self.goal[b_] = -1
            if kd == DRILL:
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
            if kd == NORMAL:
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
            if kd == AIM:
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
            if CONTEST_P > 0 and kd == NORMAL and self.rng.random() < CONTEST_P:
                contest_m.append(int(m))
        if done.any():                                      # a new round: nothing is known
            self.it_t[done], self.e_got[done], self.e_life[done] = 99.0, 0.0, 99.0
            self.bel_t[done] = 99.0
            if self.sm_bel is not None:
                self.sm_bel[done] = 99.0
            self._v02_round(done)
        for m_ in contest_m:                                 # ... but for the rounds that start as a race for a big item
            self._contest_start(m_)
        if PRO_START_P > 0 and self._pro_put:                # ... and for the pro starts: the moment of a pros' duel
            for pp_ in self._pro_put:
                self._pro_start(pp_[0], pp_[1])
            self._pro_put = []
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

