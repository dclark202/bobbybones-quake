"""(carry stage 4) the pay and its books: the contest, the rail chain, the win judge, the pay terms: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403
from game_pay_items import GamePayItemsPart
from game_pay_combat import GamePayCombatPart
from game_pay_win import GamePayWinPart


class GamePayPart(GamePayItemsPart, GamePayCombatPart, GamePayWinPart):
    """the pay and its books: the contest, the rail chain, the win judge, the pay terms"""

    def _step_costs_sounds_and_counters(self, rec):
        """The pay begins (the jerk cost, the books); the sound clocks; jumps and teleports heard; the speed history; this
        frame's fall damage worked out; the blind-fire cost; the frame's counters; the movement rounds' pay.
        Reads from the step's record: fire, jerk, n_seats, policy, seat_kind, state, state_before, switched, waiting, walk, way_left
        Hands on: fall_dmg, fallers, pay_game, reward, way_left
        Changes on the game: pain_t, phi, r_long, shot_t, snd_t, sp_hist, stats, trail_t, wb_cb"""
        rec.reward = -JERK_COST * COST_JERK_W * rec.jerk.astype(np.float32)
        self._pt_begin()
        self._ps("jerk", rec.reward)
        self._wb_on()                    # (WIN_W / FADE_V) the answer is not used; the call stays: it raises when the blend has no table
        self.wb_cb[:] = 0.0
        # the game's part of this frame's pay (see r_long in _setup_pay_parts_and_first_spawns)
        self.r_long = rec.pay_game = np.zeros(rec.n_seats, np.float32)
        self.snd_t += DT
        self.shot_t += DT
        self.pain_t += DT
        self.trail_t += DT
        self._hear(2, np.nonzero((rec.state_before[:, 6] > 0.5) & (rec.state[:, 6] < 0.5) & (rec.state[:, 5] > 100))[0])      # jumps
        self._hear(3, np.nonzero(_norm(rec.state[:, :3] - rec.state_before[:, :3], axis=1) > 200)[0])       # teleports
        self.sp_hist = np.roll(self.sp_hist, 1, 1)
        self.sp_hist[:, 0] = np.hypot(rec.state_before[:, 3], rec.state_before[:, 4])
        # fall damage (Quake 3 rule: from the speed of the landing)
        landed = (rec.state_before[:, 6] < 0.5) & (rec.state[:, 6] > 0.5)
        fall_delta = rec.state_before[:, 5] ** 2 * 0.0001
        fall_delta = np.where(self.duck, fall_delta * 2.0, fall_delta)
        rec.fall_dmg = np.where(
            landed & (rec.state_before[:, 5] < 0), np.where(fall_delta > FALL_FAR, 10.0, np.where(fall_delta > FALL_MED, 5.0, 0.0)), 0.0
        )
        if rec.waiting is not None:                                 # (RESPAWN_QL) a body waiting to respawn takes no fall damage
            rec.fall_dmg = np.where(rec.waiting, 0.0, rec.fall_dmg)
        rec.fallers = np.nonzero(rec.fall_dmg > 0)[0]
        # his weapon switches, counted
        self.stats["w_switch"] = self.stats.get("w_switch", 0.0) + float(np.sum(np.asarray(rec.switched) * (self.script == 0)))
        self._ps("hop", rec.reward)
        blind = rec.fire & (self.seen_t > 1.0) & (rec.seat_kind != MOVE)
        if BLIND_RULE:                                       # (rockets by where they land, below; plasma and grenades free)
            billed = blind & np.isin(self.weapon, (MG, SG, LG, RG, HMG))
            prefire_seats = np.nonzero(billed & (self.seen_t <= PREFIRE_T))[0]
            if len(prefire_seats):                                     # pre-fire: the crosshair on where the enemy must be by now
                yaw_rad, pitch_rad = np.radians(self.yaw[prefire_seats]), np.radians(self.pitch[prefire_seats])
                view_dir = _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
                to_belief = (
                    self.known[prefire_seats]
                    + self.last_vel[prefire_seats] * np.minimum(self.seen_t[prefire_seats], 1.0)[:, None]
                    + np.array([0, 0, 4.0], np.float32)
                    - self._eye(rec.state)[prefire_seats]
                )
                brain_place = self._blind_src(prefire_seats) if BLIND_BRAIN else None      # (BLIND_BRAIN) a life on the brain: its place
                if brain_place is not None:
                    to_belief = np.where(
                        brain_place[0][:, None],
                        brain_place[1] + np.array([0, 0, 4.0], np.float32) - self._eye(rec.state)[prefire_seats],
                        to_belief,
                    )
                along = (to_belief * view_dir).sum(1)
                on_line = (along > 0) & (_norm(to_belief - along[:, None] * view_dir, axis=1) <= PREFIRE_R)
                if brain_place is not None:                          # (... with no answer there: no exemption)
                    on_line &= ~(brain_place[0] & ~brain_place[2])
                billed[prefire_seats[on_line]] = False
                self.stats["prefire_frames"] += int(on_line.sum())
            rec.reward -= BLIND_FIRE_W * BLIND_FIRE_COST * billed
            self.stats["blind_bill"] += int(billed.sum())
        else:
            rec.reward -= BLIND_FIRE_W * BLIND_FIRE_COST * blind
        self._ps("blind_fire", rec.reward)
        fight = rec.policy & (rec.seat_kind != MOVE)
        on_legs, alive_policy = self.legs_on, rec.policy & (self.hp > 0)
        in_game = alive_policy & (rec.seat_kind == NORMAL) & (self.run_k < 0)
        speed_before = np.hypot(rec.state_before[:, 3], rec.state_before[:, 4])
        self.stats["legs"] += np.array(
            [
                on_legs.sum(),
                (on_legs & np.asarray(self.visible, bool)).sum(),
                (self.legs & ~on_legs & ~self.legs_wh).sum(),
                alive_policy.sum(),
                (on_legs & in_game).sum(),
                in_game.sum(),
                speed_before[on_legs].sum(),
                speed_before[alive_policy & ~on_legs].sum(),
            ],
            np.float64,
        )
        if LEGS_LAB:
            self._legs_count(speed_before)
        self.stats["switches"] += int((rec.switched & fight).sum())
        self.stats["hand_w"] += np.bincount(self.weapon[fight & (self.hp > 0)], minlength=NW)
        self.stats["hand_g"] += np.bincount(self.weapon[fight & (rec.seat_kind == NORMAL) & (self.hp > 0)], minlength=NW)
        self.stats["blind_w"] += np.bincount(self.weapon[blind & fight], minlength=NW)
        self.stats["fire_frames"] += int((rec.fire & fight).sum())
        self.stats["blind_frames"] += int((blind & fight).sum())
        self.stats["play_frames"] += int(fight.sum())
        self.stats["duck_frames"] += int((self.duck & fight).sum())
        self.stats["walk_frames"] += int((rec.walk & fight).sum())
        self.stats["bot_frames"] += int((self.script >= 2).sum())
        np.add.at(self.stats["vs_persona"][2], self.sc_persona[self.script >= 2], 1)
        self.stats["aim_round_frames"] += int((rec.policy & (rec.seat_kind == AIM)).sum())
        # movement rounds: reward = seconds gained toward the goal (nav-graph time), like movement_env
        move_seats = np.nonzero(self.goal >= 0)[0]
        if len(move_seats):
            rec.way_left, _ = self.field.potential(self.goal[move_seats], rec.state[move_seats, :3])
            rec.reward[move_seats] += MOVE_SCALE * (_clip(self.phi[move_seats] - rec.way_left, -0.5, 0.5) - DT)
            rec.pay_game[move_seats] += MOVE_SCALE * (_clip(self.phi[move_seats] - rec.way_left, -0.5, 0.5) - DT)
            self.phi[move_seats] = rec.way_left
            goal_pos = self.field.goals[self.goal[move_seats]]
            arrived = (np.hypot(goal_pos[:, 0] - rec.state[move_seats, 0], goal_pos[:, 1] - rec.state[move_seats, 1]) < 40) & (
                np.abs(goal_pos[:, 2] - rec.state[move_seats, 2]) < 64
            )
            speed_now = np.hypot(rec.state[move_seats, 3], rec.state[move_seats, 4])
            self.stats["move_frames"] += len(move_seats)
            self.stats["move_speed"] += float(speed_now.sum())
            self.stats["move_fast"] += int(((speed_now > 330) & (rec.state[move_seats, 6] < 0.5)).sum())
            for seat, speed_ups in zip(move_seats[arrived], speed_now[arrived]):
                rec.reward[seat] += MOVE_ARRIVE * (0.5 + min(1.5, float(speed_ups) / 320.0))   # arriving fast is worth more
                rec.pay_game[seat] += MOVE_ARRIVE * (0.5 + min(1.5, float(speed_ups) / 320.0))
                self.stats["move_arrive"] += 1
                self._new_goal(int(seat))
        self._ps("move_round", rec.reward)
        self.stats["jerk"] += float(rec.jerk.sum())

    def _dealt_paid(self, rec, dealt):
        """(ex_3.0_2, DMG_W) [seats] the damage each dealt this frame as his pay weighs it: each point by the weight of the weapon that
        dealt it, his own seat's (DMG_W), from the damage book's per-weapon record (by_w: the points the book's "by" sums); `dealt` itself
        (its numbers to the bit) where every dealer's weight of every weapon he dealt with is 1"""
        W = np.asarray(self.seat("DMG_W"), np.float64)
        by_w = rec.damage_book.get("by_w") or {}
        extra = np.zeros(len(dealt), np.float64)
        for (i, v, w), d in by_w.items():
            if i != v and i < len(extra) and W[i, w] != 1.0:
                extra[i] += (W[i, w] - 1.0) * float(d)
        if not extra.any():
            return dealt
        return np.asarray(dealt, np.float64) + extra

    def _step_damage_pay(self, rec):
        """Damage dealt and taken this frame: the dodge's fire marks, pain sounds heard, the damage per member of the group, the
        damage pay, near misses, the contest, the rail and high-hit pays, flinch, the hit feedback, the keep choice's clocks.
        Reads from the step's record: damage_book, fall_dmg, n_seats, pay_game, reward, seat_ids, shots_out, shots_weapon, state
        Hands on: attacker, kill_weapon, reward
        Changes on the game: dg_fire, dg_fire_lg, dg_lghit, dmg_life, dmg_on, fb, flinch, khit_t, out_qt, pain_b, pain_src, pain_t,
            percept, slot, soak, stats, wb_cb"""
        dmg_taken, rec.attacker, rec.kill_weapon = rec.damage_book["dmg_taken"], rec.damage_book["attacker"], rec.damage_book["kill_w"]
        firing = np.asarray(rec.shots_out, bool)[:rec.n_seats]
        fire_weapon = np.asarray(rec.shots_weapon)[:rec.n_seats]
        self.dg_fire = firing & ((fire_weapon == LG) | (fire_weapon == RG))
        self.dg_fire_lg = firing & (fire_weapon == LG)
        self.dg_lghit = np.zeros(rec.n_seats, np.float32)
        for victim in rec.damage_book.get("dg_lg", ()):
            self.dg_lghit[victim] += 1.0
        hurt =np.nonzero((dmg_taken > 0) & (self.hp > 0))[0]              # pain sounds: the others hear them within earshot
        if len(hurt):
            listeners = self.others[hurt].reshape(-1)
            hurt = np.repeat(hurt, self.G - 1)
            in_earshot = _norm(rec.state[hurt, :3] - rec.state[listeners, :3], axis=1) < self._evt_reach(listeners)
            in_earshot &= self._hear_ok(listeners, hurt)
            self.pain_t[listeners[in_earshot]] = 0.0
            self.pain_src[listeners[in_earshot]] = hurt[in_earshot]
            self.pain_b[listeners[in_earshot]] = np.minimum(3, (self.hp[hurt[in_earshot]] // 25).astype(np.int64))
        dealt_to = np.zeros((rec.n_seats, self.G), np.float32)         # per attacker and member of the group (see _book)
        for (dealer, victim), dmg in rec.damage_book["by"].items():
            dealt_to[dealer, self.slot[victim]] += dmg
        dealt = dealt_to.sum(1)
        self.dmg_on += dealt_to
        dealt_paid = self._dealt_paid(rec, dealt)                   # (ex_3.0_2) the damage he dealt as his pay weighs it (DMG_W)
        # a hit is felt from the attacker's side
        hit_from = np.where((rec.attacker >= 0) & (rec.attacker != rec.seat_ids), rec.attacker, self.foe)
        for (dealer, victim), dmg in rec.damage_book["by"].items():
            if dealer != victim and self.hp[victim] > 0:
                self.note_dealt(dealer, victim, dmg)
        # who stood higher at each hit; with HIGH_PAY what that adds for the two
        high_hits = self._high(rec.damage_book["by"], rec.state, rec.n_seats)
        taken = dmg_taken + rec.fall_dmg                            # from the opponent, own splash and falls alike
        self.stats["soak"] += float(self.soak[self.script == 0].sum())
        self.soak[:] = 0.0
        if DMG_ENEMY_ONLY:                                   # (the weight on an enemy's damage, and (3.0e) on his own splash: falls and
            taken_cost = (np.asarray(taken, np.float64)      # hazards at full cost)
                          - (1.0 - self.dmg_taken_w) * (np.asarray(rec.damage_book["dmg_enemy"], np.float64)
                                                        + np.asarray(rec.damage_book["dmg_self"], np.float64)))
            rec.reward += (self.dmg_reward * (np.asarray(dealt_paid, np.float64) - taken_cost)).astype(np.float32)
            self.wb_cb += self.dmg_reward * (np.asarray(dealt_paid, np.float64) - taken_cost)
            if PAY_SPLIT:
                self._pt("dmg_dealt", rec.seat_ids, self.dmg_reward * dealt_paid)
                self._pt("dmg_taken", rec.seat_ids, -self.dmg_reward * taken_cost)
        else:
            taken_cost = self.dmg_taken_w * np.asarray(taken, np.float64)
            rec.reward += (self.dmg_reward * (np.asarray(dealt_paid, np.float64) - taken_cost)).astype(np.float32)   # taken against dealt
            self.wb_cb += self.dmg_reward * (np.asarray(dealt_paid, np.float64) - taken_cost)   # (WIN_W: combat)
            if PAY_SPLIT:
                self._pt("dmg_dealt", rec.seat_ids, self.dmg_reward * dealt_paid)
                self._pt("dmg_taken", rec.seat_ids, -self.dmg_reward * taken_cost)
        if NEAR_MISS:                                        # the near misses of this frame: paid to the shooter, charged to the enemy (never in dealt)
            rec.reward += self.nm_pay[:len(rec.reward)].astype(rec.reward.dtype)
            self._pt("near_miss", rec.seat_ids, self.nm_pay[:len(rec.seat_ids)])
        if CONTEST:                                          # the contest pay's rings and marks; the pay by the second
            self._cb_frame(rec.state, rec.damage_book, rec.reward, rec.pay_game)
        if RAIL_WOULD:                                       # what a rail would have dealt against what he dealt (a log line only)
            self._rw_frame(rec.state, rec.damage_book)
        if high_hits is not None:                            # (HIGH_PAY) a hit from above is worth more to both, one from below less
            rec.reward += self.dmg_reward * (high_hits[0] - self.dmg_taken_w * high_hits[1])
        self._ps("high", rec.reward)
        # (RAIL_FAR_PAY, a seat's own: ex_3.0_3) the long rail's pay and its counters (always)
        self._rail(rec.state, rec.damage_book, rec.shots_out, rec.shots_weapon, rec.reward)
        self._ps("rail", rec.reward)
        self._ps("style", rec.reward)
        self.dmg_life += dealt
        hit_by_enemy = (rec.attacker >= 0) & (rec.attacker != rec.seat_ids) & (dmg_taken > 0)
        if self.flinch_on and hit_by_enemy.any():                  # a hit throws the aim off at once, and for a moment after
            flinch_max = self._sa("FLINCH_MAX")
            flinch_add = np.minimum(flinch_max, self._sa("FLINCH_PER_DMG") * dmg_taken) * hit_by_enemy * (self.script == 0)
            self.flinch = np.minimum(flinch_max, self.flinch + flinch_add).astype(np.float32)
            aim_flinch = self._sa("AIM2_FLINCH")
            if np.ndim(aim_flinch):                                 # (one a seat) the kick for the seats without AIM2_FLINCH
                self.percept = (self.percept + (flinch_add * (aim_flinch <= 0))[:, None] * self.dice_n("flinch kick", np.arange(rec.n_seats), 2)).astype(
                    np.float32
                )
            elif not aim_flinch:                                    # (AIM2_FLINCH: the sustained error only)
                self.percept = (self.percept + flinch_add[:, None] * self.dice_n("flinch kick", np.arange(rec.n_seats), 2)).astype(np.float32)
        hit_angle_rad = np.arctan2(rec.state[hit_from, 1] - rec.state[:, 1], rec.state[hit_from, 0] - rec.state[:, 0]) - np.radians(
            self.yaw
        )
        self.fb = _stack(
            [
                np.minimum(dealt / 100.0, 2.0),
                np.minimum(dmg_taken / 100.0, 2.0),
                np.sin(hit_angle_rad) * hit_by_enemy,
                np.cos(hit_angle_rad) * hit_by_enemy,
            ],
            1,
        ).astype(np.float32)
        hit_unseen = hit_by_enemy[:self.n] & ~np.asarray(self.visible, bool)[:self.n]    # (the keep choice's clock) hit, the enemy out of view
        self.khit_t = np.where(hit_unseen, 0.0, np.minimum(self.khit_t[:self.n] + DT, 99.0)).astype(np.float32)
        dealt_any = np.zeros(rec.n_seats, bool)
        for (dealer, victim), dmg in rec.damage_book["by"].items():
            if dealer != victim and dmg > 0:
                dealt_any[dealer] = True
        engaged = (dealt_any | hit_by_enemy | np.asarray(self.visible, bool)[:rec.n_seats])[:self.n]
        self.out_qt = np.where(engaged, 0.0, np.minimum(self.out_qt[:self.n] + DT, 99.0)).astype(np.float32)

    def _step_item_decay_and_seek(self, rec):
        """Health and armor above 100 tick down (ITEM_DECAY charges back what was paid above 100), and the item-seek pay.
        Reads from the step's record: n_seats, pay_game, reward, state, way_gained, way_left
        Hands on: pay_game, reward, way_gained, way_left
        Changes on the game: armor, hp, pt_bal, seek_phi, stats"""
        if ITEM_DECAY > 0 and self.pt_bal is not None and len(self.pt_bal) == self.n:
            # (ITEM_DECAY) the tick-down above 100 charges back what was paid above 100 (not the spawn's 125, not what damage took
            # first); the enemy gains it
            n_seats = self.n
            stack = np.stack([self.hp[:n_seats], self.armor[:n_seats]], 1).astype(np.float64)
            self.pt_bal = np.minimum(self.pt_bal, np.maximum(0.0, stack - 100.0))
            decay = np.minimum(np.clip(stack - 100.0, 0.0, DT), self.pt_bal)
            self.pt_bal -= decay
            decayed = decay.sum(1)
            decayed *= (self.run_k[:n_seats] < 0) & ~np.asarray(self.jrun[:n_seats], bool)
            if decayed.any():
                group_size = self._others_arr().shape[1] + 1
                charge = ITEM_DECAY * min(1.0, ITEM_PT_MIX) * decayed
                # each mate gains it all, as the pickups' zero-sum
                given_back = np.repeat(charge.reshape(-1, group_size).sum(1), group_size) - charge
                rec.reward[:n_seats] += given_back - charge
                rec.pay_game[:n_seats] += given_back - charge
                self.stats["item_pt"][2] += float(decayed.sum())
                if PAY_SPLIT:
                    self._pt("item_decay", np.arange(n_seats), given_back - charge)
        self.hp = np.where(self.hp > 100, np.maximum(100.0, self.hp - DT), self.hp)
        self.armor = np.where(self.armor > 100, np.maximum(100.0, self.armor - DT), self.armor)
        if self.item_seek > 0 and self.route is not None:
            # Going for the items pays as he goes: seconds of travel gained toward the nearest big item that is lying
            # there and that he can use (mega below 200 health, red armor below 200 armor, a weapon he does not have).
            # Only steady movement counts: a jump in the figure (item taken, death, teleporter) pays nothing.
            route = self.route
            node = route.locate(rec.state[:, :3])
            off_node_s = _norm(route.nodes[node] - rec.state[:, :3], axis=1) / 320.0
            item_up = self.item_up[np.arange(rec.n_seats) // (self._others_arr().shape[1] + 1)]
            rec.way_left = np.full(rec.n_seats, 15.0, np.float32)
            for goal, label in enumerate(self.route_goal):
                usable = item_up[:, self.route_item[goal]] & (
                    (self.hp < 200)
                    if label == "MH"
                    else (self.armor < 200) if label == "RA" else ~self.has[:, WEAPONS.index(label.lower())]
                )
                rec.way_left = np.where(usable, np.minimum(rec.way_left, route.T[goal, node] + off_node_s), rec.way_left)
            rec.way_gained = self.seek_phi - rec.way_left
            rec.reward += self.item_seek * np.where(np.abs(rec.way_gained) < 0.4, rec.way_gained, 0.0) * (self.script == 0) * (self.hp > 0)
            rec.pay_game += (
                self.item_seek * np.where(np.abs(rec.way_gained) < 0.4, rec.way_gained, 0.0) * (self.script == 0) * (self.hp > 0)
            )
            self.seek_phi = rec.way_left.astype(np.float32)
        self._ps("item_seek", rec.reward)

    def _step_stack_and_drops(self, rec):
        """The pay for the stack he keeps, the dropped weapons, the win shadow's flat frags cleared.
        Reads from the step's record: pay_game, reward, seat_kind
        Hands on: reward
        Changes on the game: bare_t, stats, ws_flat"""
        pay_game = rec.pay_game
        self._ps("stack_diff", rec.reward)
        if STACK_BARE:                                       # the cost of holding none of the big three (see STACK_BARE; 3.0g H3: the
            #                                                  stack's pays at zero, STACK_PAY, STACK_WPN and STACK_LOW, deleted, rule 7)
            paid = (rec.seat_kind == NORMAL) & (self.hp > 0) & (self.script == 0) & (self.run_k < 0)
            big_weapons = self.has[:, [RL, LG, RG]].sum(1)
            stack_over = (_clip(self.hp - 100.0, 0.0, 100.0) + _clip(self.armor, 0.0, 100.0)) / 200.0
            if getattr(self, "bare_t", None) is None or len(self.bare_t) != len(self.hp):
                self.bare_t = np.zeros(len(self.hp), np.float32)       # seconds of this life without a big weapon
            self.bare_t = np.where(paid & (big_weapons == 0), self.bare_t + DT, 0.0).astype(np.float32)
            stack_pay = -STACK_BARE * np.minimum(STACK_BARE_MAX, self.bare_t / STACK_BARE_RAMP) * (DT / 60.0)
            rec.reward += np.where(paid, stack_pay, 0.0)
            pay_game += np.where(paid, stack_pay, 0.0)
            self.stats["stack_frames"] += int(paid.sum())
            self.stats["stack_over"] += float(stack_over[paid].sum())
            self.stats["stack_big"] += float(big_weapons[paid].sum())
            self.stats["stack_bare"] += int((paid & (big_weapons == 0)).sum())
            self.stats["stack_cost"] += float((STACK_BARE * np.minimum(STACK_BARE_MAX, self.bare_t / STACK_BARE_RAMP))[paid].sum()) * DT / 60.0
        self._ps("stack_keep", rec.reward)
        self._drops_step(rec.reward)                          # weapons that dead players left (every frame: 3.0g G1a, an empty slot's clock
        #                                                      0 whatever another match left)
        self._ps("drops", rec.reward)
        self._ps("know", rec.reward)
        if WIN_SHADOW:
            self.ws_flat[:] = 0.0
