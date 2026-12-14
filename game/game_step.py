"""One frame of the game (step): methods of the game (DuelEnv)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_hand import pitch_after  # noqa: E402


class StepRecord:
    """The step's record: the values one phase of step() hands to a later one, for this frame only. Made at the top of step()
    and dropped at its end (never kept on the game). A phase reads and writes its fields by name. (The inputs' record is Frame, game/game_inputs.py.)"""
    __slots__ = (
        "act",                   # the actions, a row a seat: keep column cut off, scripted and legs' seats filled in, the fingers' limits applied
        "actions",               # the actions as the caller sent them
        "attacker",              # who last hurt each seat this frame, -1 nobody
        "damage_book",           # this frame's damage: taken, by an enemy, attacker, kill weapon, knocked, by (attacker, victim), killer
        "dead",                  # the seats that died this frame
        "died",                  # died this frame, by seat
        "done",                  # the round is over for this seat: the done flags
        "duck_at_start",         # the crouch at the frame's start, for instant shots
        "duck_before",           # the crouch at the frame's start, a copy of its own, for standing up
        "events",                # this frame's frags and deaths
        "fall_dmg",              # fall damage this frame, by seat
        "fallers",               # the seats with fall damage
        "fell_out",              # the seats that fell out of the map
        "fire",                  # the fire key held; nobody's while waiting to respawn
        "has_target",            # he has a target with a way
        "in_run",                # in an item run, run_k >= 0
        "info",                  # what the step returns beside the inputs, the pay and the done flags
        "intent_before",         # the intention before this frame's reading
        "intent_done_before",    # ... and whether its item had been taken
        "item_soon",             # his target's item is up, or comes up before he can be there
        "jerk",                  # how much the turn command changed: the jerk cost's measure
        "kill_weapon",           # the weapon that killed each victim, by seat
        "moves",                 # forward, side and jump-or-crouch keys as the engine takes them
        "n_seats",               # the number of seats, self.n
        "pay_game",              # the game's part of this frame's pay; the same array as self.r_long
        "pitch_turn",            # the pitch change this frame, after the hand
        "policy",                # the seats a network plays, script 0
        "reward",                # this frame's pay, by seat
        "round_over",            # the seats whose round ended this frame, so far; becomes done
        "seat_ids",              # 0 .. n - 1
        "seat_kind",             # each seat's round kind: NORMAL, AIM, DRILL, MOVE
        "shots_first_sub",       # ... those aimed with the first substep's view
        "shots_out",             # the shots leaving this frame
        "shots_weapon",          # ... their weapons
        "state",                 # the engine's state now, read again after each change: knockback, spawns
        "state_before",          # the engine's state at the frame's start
        "state_sub1",            # the engine's state after the frame's first substep
        "switched",              # the weapon key changed his weapon
        "target_duck",           # ... and its crouch
        "target_state",          # where each target's box is for an instant shot: the frame's start
        "waiting",               # waiting to respawn
        "walk",                  # the walk key held
        "way_gained",            # seconds of way gained: a pickup's, the item seek's, the way pay's; handed on whole as way_left
        "way_left",              # seconds of way left: the movement rounds', the item seek's, the way pay's; each sets it under its own condition only, so it is handed on whole
        "way_pay_now",           # what the way paid this frame
        "way_pays",              # the seats the way pays this frame
        "yaw_sub1",              # his yaw at the first substep
        "yaw_turn",              # the yaw change this frame, after the hand
    )

    def __init__(self):
        for k in self.__slots__:
            setattr(self, k, None)


class GameStepPart:
    """one frame of the game (step)"""

    def step(self, actions, land=None):
        """One frame of the game: its phases in the order a frame runs them. Each phase's docstring says what it reads and what it
        changes; the values one phase hands to a later one go on the step's record (StepRecord, made here, dropped at the end).
        Returns the inputs by group, the pay, the done flags and info.
        land: (3.0g G3) None, or a function land(game, rec) called once the frame has played and before the inputs are made (observe):
        the trainer's copies land there (game/match_copy.py land), so a copy's inputs of its first frame are made from its own state"""
        self.dice_tick()                                # (3.0g G1a) every match's frame count one more: this frame's dice
        rec = StepRecord()                              # (the frame's values handed from phase to phase)
        rec.actions = actions
        self._en_reset()                                # (ENEMY_WAY: the hunting seats' slots and rows are made anew each frame)
        self._cf_begin(rec)                             # (3.0f S2) the aim label and the fight's close: the frame-start facts (reads only)
        self._step_take_actions(rec)
        self._step_target(rec)
        self._step_keys_mouse_and_weapon(rec)
        self._step_move(rec)
        self._step_costs_sounds_and_counters(rec)
        self._step_telefrags_falls_lava(rec)
        self._step_trigger(rec)
        self._cf_before_shots(rec)                      # (3.0f S2) the aim label: the weapon in his hand after the weapon key (reads only)
        self._step_shots(rec)
        self._step_projectiles(rec)
        self._step_damage_pay(rec)
        self._step_items(rec)
        self._step_item_decay_and_seek(rec)
        self._step_way_pay(rec)
        self._step_run_pay(rec)
        self._step_stack_and_drops(rec)
        self._step_respawns_and_deaths(rec)
        self._weapon_split(rec)                              # (3.0e) the weapon readouts (game/weapon_readouts.py; read only)
        self._step_round_ends(rec)
        self._cf_end(rec)                               # (3.0f S2) what happened this frame; the aim grids settled now; the fights that close
        self._step_sight_and_hearing(rec)
        return self._step_finish(rec, land)

    def _step_move(self, rec):
        """The engine moves everyone through the frame's substeps (the view turning on the way); then the jump held, the travel
        counters, the landings, a crouch kept under a ceiling, the yaw as the engine has it.
        Reads from the step's record: duck_before, in_run, moves, pitch_turn, seat_ids, seat_kind, state_before, walk, yaw_sub1,
            yaw_turn
        Hands on: state, state_sub1, yaw_sub1
        Changes on the game: _frames_since_landing, duck, jump_held, kn_hit, kn_moves, kn_subs, pitch, state, stats, walk_last, yaw"""
        yaw_start = self.yaw.copy()
        # the view eases back toward level, but not while an enemy is in sight (no pull against vertical aim)
        pitch_end = pitch_after(self.pitch, self.seen_t, self.level, rec.pitch_turn)   # (game_hand: one rule with the trigger's facts)
        elapsed_ms = 0
        rec.state_sub1 = None                                         # the state after the frame's first substep
        self.w.backup()
        self.kn_moves, self.kn_subs, self.kn_hit = rec.moves, [], {}
        for substep_ms in self.substeps:
            elapsed_ms += substep_ms
            share_done = elapsed_ms / 25.0
            view_angles = _stack([self.pitch + (pitch_end - self.pitch) * share_done, yaw_start + rec.yaw_turn * share_done], 1).astype(
                np.float32
            )
            self.kn_subs.append((view_angles, substep_ms))
            self.w.step(rec.moves, view_angles, substep_ms)
            if rec.state_sub1 is None:
                rec.state_sub1, rec.yaw_sub1 = self.w.state(), yaw_start + rec.yaw_turn * share_done
        self.pitch = pitch_end
        self.state = rec.state = self.w.state()
        self.jump_held[rec.moves[:, 2] <= 0] = False
        took_jump = (rec.moves[:, 2] > 0) & (
            ((rec.state_before[:, 6] > 0.5) & (rec.state[:, 6] < 0.5) & (rec.state[:, 5] > 100.0))
            | ((rec.state_before[:, 6] < 0.5) & (rec.state_before[:, 5] < 0.0) & (rec.state[:, 5] > 150.0))
        )
        self.jump_held[took_jump] = True
        self.walk_last = rec.walk.copy()
        navigating = (
            (rec.seat_kind == NORMAL)
            & (self.script == 0)
            & (self.hp > 0)
            & ~rec.in_run
            & (self.seen_t > 1.5)
            & ~self.visible
            & self._counted(rec.seat_ids)
        )
        navigating = navigating & (self.rsp_wait <= 0)
        if navigating.any():
            self.stats["nav_frames"] += int(navigating.sum())
            self.stats["nav_speed"] += float(np.hypot(rec.state[navigating, 3], rec.state[navigating, 4]).sum())
        hop_landing = (rec.state_before[:, 6] < 0.5) & (rec.state_before[:, 5] < 0.0) & (rec.state[:, 5] > 150.0) & (rec.moves[:, 2] > 0)
        landed = (rec.state_before[:, 6] < 0.5) & (rec.state[:, 6] > 0.5)
        if navigating.any():
            self.stats["nav_land"] += int((navigating & (landed | hop_landing)).sum())
            rehop_in_time = (self._frames_since_landing >= 0) & (self._frames_since_landing <= 2) & took_jump
            self.stats["nav_rehop"] += int((navigating & (hop_landing | rehop_in_time)).sum())
        self._frames_since_landing = np.where(
            rec.state[:, 6] < 0.5, -1, np.where(landed, 0, np.where(self._frames_since_landing >= 0, self._frames_since_landing + 1, 99))
        )
        standing_up = np.nonzero(rec.duck_before & ~self.duck & (self.hp > 0))[0]
        if len(standing_up) > 0:
            head_corners = np.array(
                [[0.0, 0.0, 15.5], [-14.5, -14.5, 15.5], [-14.5, 14.5, 15.5], [14.5, -14.5, 15.5], [14.5, 14.5, 15.5]], np.float32
            )
            ray_starts = (rec.state[standing_up, None, :3] + head_corners[None, :, :]).reshape(-1, 3).astype(np.float32)
            ray_fraction = self.w.rays(ray_starts, np.array([[0.0, 0.0, 1.0]], np.float32), 16.5)[:, 0].reshape(len(standing_up), 5)
            ceiling_low = ray_fraction.min(1) < 1.0
            if ceiling_low.any():
                self.duck[standing_up[ceiling_low]] = True
        self.yaw = rec.state[:, 7].copy()

    def _step_items(self, rec):
        """Items: their respawn clocks, items back (heard), the big items' counters, and the pickups (health, armor, weapons,
        ammo) with their pay.
        Reads from the step's record: pay_game, reward, state, way_gained
        Hands on: way_gained
        Changes on the game: ammo, armor, big_got, big_ids, contest_t, first_wp, has, hp, intent_done, intent_new, item_t, item_up,
            item_up_t, pt_bal, race_n, sm_place_of, sm_took, stats"""
        self._items_respawn()
        self._items_pickups(rec)
        self._ps("items_other", rec.reward)

    def _items_respawn(self):
        """The items' respawn clocks run down (and the race item's clock of each group); an item whose clock reaches 0 is back,
        heard within earshot (note_respawn); the counters of the frames each big item is up.
        Changes on the game: contest_t, item_t, item_up, item_up_t, stats (big_up, big_frames), and what note_respawn changes"""
        self.item_t = np.maximum(0.0, self.item_t - DT)
        self.contest_t = np.where(self.contest_t > 0, self.contest_t - DT, -1.0).astype(np.float32)
        if self.item_up_t is None:
            self.item_up_t = np.zeros_like(self.item_t)
        self.item_up_t = np.where(self.item_up, self.item_up_t + DT, 0.0).astype(np.float32)
        was_up = self.item_up.copy()
        self.item_up |= self.item_t <= 0
        for group, item in zip(*np.nonzero(self.item_up & ~was_up)):      # an item came back: heard within earshot
            self.note_respawn(int(item), np.arange(self.n)[np.arange(self.n) // (self._others_arr().shape[1] + 1) == group])
        for big, item_id in enumerate(self.big_ids):
            if item_id >= 0:
                self.stats["big_up"][big] += int(self.item_up[:, item_id].sum())
        self.stats["big_frames"] += self.item_up.shape[0]

    def _items_pickups(self, rec):
        """The pickups: every living seat that touches an item that is up takes it if he can use it (health, armor, a weapon,
        ammo, a pack), and is paid for it; the enemy loses as much where the pay is zero-sum; the item's clock starts.
        Reads from the step's record: pay_game, reward, state, way_gained
        Hands on: way_gained (the points of health or armor the last pickup of the frame gained, or way_gained as it came: one
            name for both, as the old code had it; handed on unchanged in meaning so the game stays the same)
        Changes on the game: ammo, armor, big_got, contest_t, first_wp, has, hp, intent_done, intent_new, item_t, item_up,
            pt_bal, race_n, sm_took, stats, and what note_take, note_pickup, _hear, _big_seq, _cb_pick, _rc_pick, _pt change"""
        points_gained = rec.way_gained      # (the points a pickup gained; handed on as way_gained, as the old code's one name did)
        if self.nI:
            dist_xy = _norm(rec.state[:, None, :2] - self.item_pos[None, :, :2], axis=2)
            dist_z = np.abs(rec.state[:, None, 2] - self.item_pos[None, :, 2])
            touching = (dist_xy < 36) & (dist_z < PICK_Z) & np.repeat(self.item_up, self.G, axis=0) & (self.hp > 0)[:, None]
            for seat, item in zip(*np.nonzero(touching)):
                group = seat // self.G
                if not self.item_up[group, item]:
                    continue                                  # the other player took it this frame
                item_kind, amount, respawn_s, cap, label = self.item_def[item]
                took = False
                if self.kind[group] != NORMAL and item_kind in ("wp", "am", "pack") and self.run_k[seat] < 0:
                    continue                                  # aim / drill / movement rounds: no weapons or ammo (item runs: everything)
                if JUMP_PAST_PICK and self.jrun[seat] and not self.jrun_past[seat] and item == self.jrun_it[seat]:
                    continue                                  # (JUMP_PAST_PICK) a jump run's own target: only once he is past the jump
                points_gained = 0.0
                if item_kind == "hp" and self.hp[seat] < cap:
                    points_gained = min(cap, self.hp[seat] + amount) - self.hp[seat]
                    self.hp[seat] += points_gained
                    took = True
                    self.stats["pick_mega" if label == "MH" else "pick_hp"] += 1
                elif item_kind == "ar" and self.armor[seat] < cap:
                    points_gained = min(cap, self.armor[seat] + amount) - self.armor[seat]
                    self.armor[seat] += points_gained
                    took = True
                    self.stats["pick_ra" if label == "RA" else "pick_ar"] += 1
                elif item_kind == "wp":
                    had_weapon = bool(self.has[seat, amount])
                    self.has[seat, amount] = True
                    self.ammo[seat, amount] = min(AMMO_MAX[amount], self.ammo[seat, amount] + cap)
                    took = True
                    self.stats["pick_wp"] += 1
                    self.stats["pick_wpnew"] += int(not had_weapon)
                elif item_kind == "am" and self.ammo[seat, amount] < AMMO_MAX[amount]:
                    self.ammo[seat, amount] = min(AMMO_MAX[amount], self.ammo[seat, amount] + cap)
                    took = True
                    self.stats["pick_am"] += 1
                elif item_kind == "pack" and (self.ammo[seat] < AMMO_MAX).any():
                    self.ammo[seat] = np.minimum(AMMO_MAX, self.ammo[seat] + PACK_AMMO * self.has[seat])
                    took = True
                    self.stats["pick_am"] += 1
                if took and (label in ("MH", "RA", "YA", "GA") or item_kind == "wp"):
                    self._hear(0, np.array([seat]), 0 if label == "MH" else 1 if label == "RA" else 2 if item_kind == "ar" else 3)
                if took:
                    self.note_take(int(seat), int(item))       # (his belief of the enemy: when he last took it; who heard or saw a big one taken)
                    if PRO_START_P > 0 and self.pro_mm[self._match_of(int(seat))]:      # (PRO_START_P) the pro starts' pickups
                        pro_start_stats = self.stats["pro_start"]
                        pro_start_stats[12] += 1
                        if label in ("MH", "RA", "YA"):
                            pro_start_stats[10] += 1
                            pro_start_stats[11] += float(self._counted(int(seat)))
                    if int(item) in self.big_ids:              # (--aux, "who gets there first") the mega or the red armor: who took it
                        self.aux_take.append((int(seat), self.big_ids.index(int(item))))
                        if seat < len(self.race_n):         # the item race's count (a record of the truth: nothing reads it in play)
                            self.race_n[int(seat), self.big_ids.index(int(item))] += 1
                own_target = bool(self.jrun[seat]) and item == self.jrun_it[seat]    # (a jump run's own target: it stays up)
                if took and label in ("MH", "RA") and not own_target:
                    big = 0 if label == "MH" else 1
                    self.note_pickup(int(seat), big)
                    self.stats["big_wait"][big] += float(self.item_up_t[group, item])
                    self.stats["big_taken"][big] += 1
                new_weapon = took and item_kind == "wp" and not had_weapon
                if took and item_kind == "wp" and not self.first_wp[seat]:
                    self.first_wp[seat] = True
                    self.stats["first_wp"] += np.array([float(self.life_t[seat]), 1.0])
                if took:
                    # health and armor by the points gained; a weapon he did not have counts as 25 points, one he
                    # has already (ammo) as nothing, so standing on a weapon's spot earns nothing
                    points = points_gained if item_kind in ("hp", "ar") else 25.0 if new_weapon else 0.0
                    pay = self.item_reward * points / 100.0
                    if (item_kind, amount) in PICK_BY:
                        self.stats["pick_by"][PICK_BY[(item_kind, amount)]] += 1
                        self.stats["pick_by"][8 + PICK_BY[(item_kind, amount)]] += float(points)
                    if BIG_PICK_SEQ and item_kind == "wp" and not own_target:     # the big three a life by order
                        big_weapon = (RL, LG, RG).index(int(amount)) if int(amount) in (RL, LG, RG) else -1
                        pay = self._big_seq(seat, big_weapon, had_weapon) if big_weapon >= 0 else 0.0
                        if SMALL_ZERO and pay:              # (SMALL_ZERO) the other loses as much
                            for other in self._mates(seat):
                                rec.reward[other] -= pay
                                rec.pay_game[other] -= pay
                                if PAY_SPLIT:
                                    self._pt("big_order", other, -pay)
                    elif BIG_PICK > 0 and item_kind == "wp" and not own_target:   # the big three once a life, nothing else
                        big_weapon = (RL, LG, RG).index(int(amount)) if int(amount) in (RL, LG, RG) else -1
                        pay = BIG_PICK if big_weapon >= 0 and not self.big_got[seat, big_weapon] else 0.0
                        if big_weapon >= 0:
                            self.big_got[seat, big_weapon] = True
                    if BIG_ONCE and item_kind == "wp" and BIG_PICK > 0 and not BIG_PICK_SEQ and pay > 0 and self.big_got[seat].sum() > 1:
                        pay = 0.0                                          # (BIG_ONCE) only the first of the three pays
                    # (ITEM_RATE_HP, ITEM_RATE_AR, ITEM_PT_LO) health and armor paid by the points gained
                    pay_by_points = (ITEM_RATE_HP > 0 or ITEM_RATE_AR > 0 or ITEM_PT_LO > 0) and item_kind in ("hp", "ar") and not own_target
                    if pay_by_points and ITEM_PT_LO > 0:                             # (ITEM_PT_LO) the points at or under 100, and above it
                        points_before = float(self.hp[seat] if item_kind == "hp" else self.armor[seat]) - float(points_gained)
                        points_to_100 = min(max(0.0, 100.0 - points_before), float(points_gained), float(points))
                        points_pay = points_to_100 * ITEM_PT_LO + (float(points) - points_to_100) * ITEM_PT_HI
                        self.stats["item_pt"][0] += points_to_100
                        self.stats["item_pt"][1] += float(points) - points_to_100
                        if ITEM_DECAY > 0:                                  # (ITEM_DECAY) what was paid above 100, to charge back as it decays
                            if self.pt_bal is None or len(self.pt_bal) != self.n:
                                self.pt_bal = np.zeros((self.n, 2), np.float64)
                            self.pt_bal[seat, 0 if item_kind == "hp" else 1] += float(points) - points_to_100
                    else:
                        points_pay = float(points) * (ITEM_RATE_HP if item_kind == "hp" else ITEM_RATE_AR) if pay_by_points else 0.0
                    if pay_by_points:
                        pay += points_pay
                        for other in self._mates(seat):                           # (zero-sum) the enemy loses as much
                            rec.reward[other] -= points_pay
                            rec.pay_game[other] -= points_pay
                    elif ITEM_FLAT and label in ITEM_FLAT and not own_target:
                        pay += ITEM_FLAT[label]
                        for other in self._mates(seat):                           # (zero-sum) the enemy loses as much
                            rec.reward[other] -= ITEM_FLAT[label]
                            rec.pay_game[other] -= ITEM_FLAT[label]
                    if PAY_SPLIT:
                        item_part = points_pay if pay_by_points else float(ITEM_FLAT[label]) if (ITEM_FLAT and label in ITEM_FLAT and not own_target) else 0.0
                        if item_part:
                            part_name = ("item_" + label) if label in ("MH", "RA", "YA") else "item_flat_other"
                            self._pt(part_name, seat, item_part)
                            for other in self._mates(seat):
                                self._pt(part_name, other, -item_part)
                        self._pt("big_order" if item_kind == "wp" and (BIG_PICK_SEQ or BIG_PICK > 0) else "item_points", seat, float(pay) - item_part)
                    if CONTEST and not own_target:          # the contest pay at this pickup (and his steal), off what it paid him
                        self._cb_pick(seat, item, pay, rec.reward, rec.pay_game, rec.state)
                    if RAIL_CHAIN and item_kind == "wp" and int(amount) == RG and not had_weapon and not own_target and self.run_k[seat] < 0:
                        self._rc_pick(seat, rec.reward, rec.pay_game)     # the rail taken while he held none: once a life
                    rec.reward[seat] += pay
                    rec.pay_game[seat] += pay
                    target_name = label if label in ("MH", "RA") else WEAPONS[int(amount)].upper() if item_kind == "wp" else ""
                    if label == "YA" and item in self.route_item:
                        target_name = self.route_goal[self.route_item.index(item)]    # YA or YA2
                    if target_name in INTENTS and self.intent[seat] == INTENTS.index(target_name) and not self.intent_done[seat]:
                        self.intent_done[seat] = True                       # the trip he chose is complete
                        if item_kind == "wp":
                            self.intent_new[seat] = True            # a weapon taken ends the choice: read anew at once
                        self.stats["intent_trips"][1] += 1
                        self.stats["intent_reach"] += float(self.intent_t[seat])
                    if label in ("MH", "RA") and self.item_loss > 0:       # the others lose a share: it was theirs to take
                        for other in self._mates(seat):
                            if self.hp[other] > 0 and self.run_k[other] < 0:      # (not in an item run: there everybody is alone)
                                rec.reward[other] -= self.item_loss * self.item_reward * points_gained / 100.0
                                self._pt("item_loss", other, -self.item_loss * self.item_reward * points_gained / 100.0)
                                rec.pay_game[other] -= self.item_loss * self.item_reward * points_gained / 100.0
                    if self.contest_t[group] > 0 and item == self.contest_it[group]:    # the item the round began as a race for
                        self.stats["contest_taken"] += int(self.script[seat] == 0)
                        self.contest_t[group] = -1.0
                    if SM_PASS and self.sm_took is not None and int(item) in self.sm_place_of:
                        self.sm_took[seat, self.sm_place_of[int(item)]] = True      # (SM_PASS) he took one of this place's items
                    if not own_target:
                        self.item_up[group, item] = False
                        self.item_t[group, item] = respawn_s
        rec.way_gained = points_gained

    def _step_finish(self, rec, land=None):
        """The frame's last pay (pre-aim), the pay's books closed into info, the hand's counters, the truth labels, the inputs.
        Returns the step's value: the inputs by group, the pay, the done flags, info.
        Reads from the step's record: damage_book, died, done, events, fall_dmg, info, reward, state
        Changes on the game: lgq_t"""
        self._preaim(rec.state, rec.reward)                  # (PREAIM_PAY) fresh sightings: the counters, always; the pay with the switch on
        self._ps("preaim", rec.reward)
        if TRACK_TRUTH:                                      # (TRACK_TRUTH) the seconds each has not seen the enemy, for info["aux"]
            self._trk_step()
        self.lgq_t = None                                    # (off, by a live setting: his clock begins again when it is on)
        self._ps("lg_quiet", rec.reward)
        if GAME_ON:                                          # (WIN_W / FADE_V) the blend in the games; its counters always
            self._wb_blend(rec.reward, rec.info)
        self._pt_end(rec.info)
        rec.info["r_long"] = self.r_long.copy()              # the game's part of this frame's pay, per player
        if LEGS_LAB:                                         # what his legs chose on the frames they carried him, or would have in a withheld stretch
            rec.info["legs_lab"], rec.info["legs_held"] = self.legs_lab.copy(), self.legs_wh.copy()
        if GAME_ON:
            rec.info["win_pay"] = self.win_pay.copy()        # the frame's pay by the game, per player
        if WIN_SHADOW:
            rec.info["win_shadow"] = self.win_shadow.copy()  # (WIN_SHADOW) what the game's pay would have paid this frame (never paid)
            rec.info["flat_frag"] = self.ws_flat.copy()      # ... and the flat frag pay of whole games this frame
        self._hand_step(rec.done, rec.died)                  # the weapon in his hand with nobody in view: the counters, always
        if RJ_TEACH:                                         # (RJ_TEACH) "jump and fire now" for his next frame, for the trainer's --rj-teach
            rec.info["rj_lab"] = self.rj_teach_label()
        rec.info["aux"] = self.aux(rec.damage_book, rec.fall_dmg, rec.events, rec.died)   # the truth the trainer's --aux lesson is made of
        if CONTROL_TRUTH:                                    # (CONTROL_TRUTH) "in control" of the frame CONTROL_D ago (labels only)
            self._ctl_step(rec.done, rec.info["aux"])
        if FIGHT_TRUTH:                                      # (FIGHT_TRUTH) the fight odds' label of the frame FIGHT_D ago (labels only)
            self._fight_step(rec.done, rec.info["aux"], rec.damage_book, rec.died)
        if land is not None:                                 # (3.0g G3) the copies land here: after the frame, before the inputs
            land(self, rec)
        obs = self.observe()
        if AWARE_LOG:                                        # (AWARE_LOG) measuring only
            self._aware_log()
        if MOMENTS:                                          # (PRO_START_P) the pro starts' frames counted
            self._pro_start_step()
        return obs, rec.reward.astype(np.float32), rec.done, rec.info
