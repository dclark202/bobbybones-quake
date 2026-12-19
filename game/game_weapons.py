"""(carry stage 4) fire, hits, splash, missiles, knockback, dropped weapons: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_weapons_proj import GameWeaponsProjPart  # noqa: E402
import events as _events  # noqa: E402  (W-101: the list of what he perceived)
import fight_readouts as FR_  # noqa: E402  (3.0d-rr: the fight readouts' columns)


def sg_axis_share(half_deg, err_deg):
    """(3.0g G2: split out of sg_pellets_landing, the same arithmetic) the share of the shotgun's gaussian spread SG_SIGMA that falls within
    half_deg of the box's centre along one axis, the aim off it by err_deg"""
    return _phi((half_deg - err_deg) / SG_SIGMA) - _phi((-half_deg - err_deg) / SG_SIGMA)


def sg_halves(dist_units, half_height):
    """(3.0g G2) the box's half-width and half-height in degrees seen from dist_units (half-width 15)"""
    return math.degrees(math.atan2(15.0, dist_units)), math.degrees(math.atan2(half_height, dist_units))


def sg_pellets_of(yaw_share, pitch_share):
    """(3.0g G2) the pellets that land from the two axes' shares: the expected share of SG_PELLETS, rounded"""
    return int(round(SG_PELLETS * min(1.0, max(0.0, yaw_share * pitch_share))))


def sg_aim_errs(aim_point, eye, yaw_rad, pitch_rad):
    """(3.0g G2: moved out of _shot_pellets, the same arithmetic) the shotgun's distance to the box's middle aim_point from the eye and the
    aim's error to it in yaw and in pitch, degrees (yaw_rad, pitch_rad: the shot's view, radians, as _step_shots makes them)"""
    to_target = aim_point - eye
    dist_units = float(_norm(to_target)) + 1e-6
    flat_dist = math.hypot(to_target[0], to_target[1]) + 1e-6
    yaw_err_deg = math.degrees(((math.atan2(to_target[1], to_target[0]) - yaw_rad) + math.pi) % (2 * math.pi) - math.pi)
    pitch_err_deg = math.degrees(-math.atan2(to_target[2], flat_dist) - pitch_rad)
    return dist_units, yaw_err_deg, pitch_err_deg


def sg_pellets_landing(dist_units, half_height, yaw_err_deg, pitch_err_deg):
    """the shotgun's pellets that land on a player's box (its half-height half_height: 28 standing, 20 crouched; half-width 15) at
    dist_units from the eye, the aim off its centre by yaw_err_deg and pitch_err_deg: the expected share of the SG_PELLETS under the
    gaussian spread SG_SIGMA, rounded. One function for the blast (_shot_pellets), the weapon rows' expected damage (game/weapon_rows.py)
    and (3.0g G2) the aim label's shotgun (game/cf_aim.py, axis by axis)"""
    half_width_deg, half_height_deg = sg_halves(dist_units, half_height)
    return sg_pellets_of(sg_axis_share(half_width_deg, yaw_err_deg), sg_axis_share(half_height_deg, pitch_err_deg))


def fire_leaves(cool, ammo_w, weapon, has_w):
    """the trigger's own test (_step_trigger): a fire on this frame leaves with the weapon in his hand, from the reload left after this
    frame's DT is taken off (cool), his ammo for that weapon (ammo_w: the gauntlet needs none) and his owning it (has_w), each [seats]
    -> (leaves [seats] bool, ammo_ok [seats] bool). One function for the trigger and fire_ready below"""
    ammo_ok = (ammo_w > 0) | (weapon == G)
    return (cool <= 1e-4) & ammo_ok & has_w, ammo_ok


def fire_ready(S, wpn):
    """(3.0f, card 3c) "a fire on this frame would leave": for each seat, by the game's own rule, from the state before the frame (S: the
    game, or a copy of its fingers' state holding weapon, cool, fire_cd, ammo, has and rsp_wait: game_base2_keys._KeyState, the
    trainer's Fingers of the workers') and the weapon that will be in his hand this frame (wpn [seats], game/keys_will_play.py
    weapon=True). The frame's own order (_step_keys_mouse_and_weapon, then _step_trigger): a switch to another weapon sets the reload to
    at least the last shot's lock plus SWITCH (so a frame that switches never fires); the reload is lowered by DT; then the trigger's
    test (fire_leaves); a seat waiting to respawn fires nothing (its fire is let go, RESPAWN_QL). Changes nothing -> [seats] bool"""
    wpn = np.asarray(wpn, np.int64)
    in_hand = np.asarray(S.weapon, np.int64)[:len(wpn)]
    cool0 = np.asarray(S.cool)[:len(wpn)]
    switched = wpn != in_hand
    cool = np.where(switched, np.maximum(cool0, np.asarray(S.fire_cd)[:len(wpn)] + SWITCH), cool0)
    cool = np.maximum(0.0, cool - DT)
    ar = np.arange(len(wpn))
    leaves, _ = fire_leaves(cool, np.asarray(S.ammo)[ar, wpn], wpn, np.asarray(S.has)[ar, wpn])
    return leaves & ~(np.asarray(S.rsp_wait)[:len(wpn)] > 0)


class GameWeaponsPart(GameWeaponsProjPart):
    """fire, hits, splash, missiles, knockback, dropped weapons"""

    def _drop_weapon(self, v, killer=-1):
        """player v, killed by another player, leaves the weapon he held (see DROPS)"""
        w = int(self.weapon[v])
        if ALWAYS[w] or self.ammo[v, w] <= 0:
            return
        m = int(v) // (self._others_arr().shape[1] + 1)
        if self.kind[m] != NORMAL:
            return
        s = self.state
        p0 = s[v, :3].astype(np.float32) + np.array([0, 0, 8.0], np.float32)
        yr = np.radians(float(self.yaw[v]))
        fw = np.array([np.cos(yr), np.sin(yr), 0.0], np.float32)
        fr = float(self.w.trace(p0, p0 + fw * (DROP_THROW + 16.0))["fraction"])          # thrown the way he faced, up to a wall
        p1 = p0 + fw * max(0.0, fr * (DROP_THROW + 16.0) - 16.0)
        fl = float(self.w.trace(p1, p1 - np.array([0, 0, 600.0], np.float32))["fraction"])
        if fl >= 0.999:
            return                                            # no floor under it: it fell out of the map
        p1 = p1 - np.array([0, 0, fl * 600.0 - 24.0], np.float32)
        free = np.nonzero(self.drop_w[m] < 0)[0]
        j = int(free[0]) if len(free) else int(self.drop_t[m].argmin())
        self.drop_pos[m, j], self.drop_w[m, j], self.drop_t[m, j] = p1, w, DROP_LIFE
        for q_ in self._seats(m):
            self.drop_kn[q_, j] = self._death_seen(int(q_), int(v), int(killer))
        self.stats["drops"] += 1

    def _drops_step(self, reward):
        """the dropped weapons' time runs; a living player who touches one has it, with its ammunition and its pay (into
        reward and r_long), heard; a weapon he was going for ends his intention"""
        on_floor = self.drop_w >= 0
        self.drop_t = np.where(on_floor, self.drop_t - DT, 0.0).astype(np.float32)
        self.drop_w[on_floor & (self.drop_t <= 0)] = -1
        state = self.state
        for match, slot in zip(*np.nonzero(self.drop_w >= 0)):
            seats = self._seats(int(match))
            from_weapon = state[seats, :3] - self.drop_pos[match, slot][None, :]
            near_idx = np.nonzero(
                (np.hypot(from_weapon[:, 0], from_weapon[:, 1]) < 36) & (np.abs(from_weapon[:, 2]) < PICK_Z) & (self.hp[seats] > 0)
            )[0]
            if not len(near_idx):
                continue
            taker = int(seats[near_idx[np.hypot(from_weapon[near_idx, 0], from_weapon[near_idx, 1]).argmin()]])
            weapon = int(self.drop_w[match, slot])
            if weapon == LG and self.lg_banned(taker):      # (3.0d-rr, NO_LG) a dropped lightning gun he touches is taken as for anyone
                self.drop_w[match, slot] = -1                # (gone, heard, perceived as taken) and gives him nothing: no weapon, no
                self.fr_take(taker, FR_.FR_LG_DROP_BANNED)  # rounds, no pay, not his first weapon
                self._hear(0, np.array([taker]), 3)
                _events.keeper(self).took_drop(taker, weapon, self.drop_pos[match, slot])
                continue
            if weapon == LG:                                 # (3.0d-rr's readout: a dropped lightning gun taken by a seat it can be his)
                self.fr_take(taker, FR_.FR_LG_DROP)
            had_it = bool(self.has[taker, weapon])
            self.has[taker, weapon] = True
            self.ammo[taker, weapon] = min(AMMO_MAX[weapon], self.ammo[taker, weapon] + DROP_AMMO[weapon])
            self.drop_w[match, slot] = -1
            self.stats["pick_drop"] += 1
            self.stats["pick_drop_new"] += int(not had_it)
            self.stats["pick_wp"] += 1
            self.stats["pick_wpnew"] += int(not had_it)
            self._hear(0, np.array([taker]), 3)
            _events.keeper(self).took_drop(taker, weapon, self.drop_pos[match, slot])     # (W-101) the dropped weapon's pickup, as perceived
            if not self.first_wp[taker]:
                self.first_wp[taker] = True
                self.stats["first_wp"] += np.array([float(self.life_t[taker]), 1.0])
            if BIG_PICK_SEQ:                                 # the big three a life, by order
                big_slot = (RL, LG, RG).index(int(weapon)) if int(weapon) in (RL, LG, RG) else -1
                if big_slot >= 0:
                    pay = self._big_seq(taker, big_slot, had_it)
                    reward[taker] += pay
                    self.r_long[taker] += pay
                    if SMALL_ZERO and pay:                    # (SMALL_ZERO) the other loses as much
                        for mate in self._mates(taker):
                            reward[mate] -= pay
                            self.r_long[mate] -= pay
            elif BIG_PICK > 0:                               # the big three once a life, nothing else
                big_slot = (RL, LG, RG).index(int(weapon)) if int(weapon) in (RL, LG, RG) else -1
                if big_slot >= 0 and not self.big_got[taker, big_slot] and not (BIG_ONCE and self.big_got[taker].any()):
                    reward[taker] += BIG_PICK
                    self.r_long[taker] += BIG_PICK
                if big_slot >= 0:
                    self.big_got[taker, big_slot] = True
            weapon_name = WEAPONS[weapon].upper()
            if weapon_name in INTENTS and self.intent[taker] == INTENTS.index(weapon_name) and not self.intent_done[taker]:
                self.intent_done[taker] = True                               # he has what he was going for
                self.intent_new[taker] = True                                # the choice ends: a new reading at once
                self.stats["intent_trips"][1] += 1
                self.stats["intent_reach"] += float(self.intent_t[taker])

    def _in_dropped_weapon(self, F):
        """the inputs of N_DROP: the nearest weapon a dead player left that he can see: where (3), that there is one,
        whether it is a rocket launcher, a lightning gun or a railgun, and the share of its time it has left"""
        n_seats = self.n
        out = np.zeros((n_seats, N_DROP), np.float32)
        if not (self.drop_w >= 0).any():
            return out
        seat_match = np.arange(n_seats) // (self._others_arr().shape[1] + 1)
        drop_weapon = self.drop_w[seat_match]
        drop_pos = self.drop_pos[seat_match]
        to_drop = drop_pos - F.eye[:, None, :]
        dist_units = _norm(to_drop, axis=2) + 1e-6
        drop_dir = (to_drop / dist_units[:, :, None]).astype(np.float32)
        in_view_cone = (
            (drop_weapon >= 0) & ((drop_dir * F.view_dir[:, None, :]).sum(2) > self.fov()[2][:n_seats, None]) & (dist_units < 1500.0)
        )
        seen = np.zeros(drop_weapon.shape, bool)
        seat_idx, slot_idx = np.nonzero(in_view_cone)
        if len(seat_idx):                                    # (each seat's own trace: SENSE_POINT, game_sense_trace.py)
            seen[seat_idx, slot_idx] = self._sense_sees(seat_idx, F.eye[seat_idx].astype(np.float32), drop_pos[seat_idx, slot_idx],
                                                        drop_dir[seat_idx, slot_idx], dist_units[seat_idx, slot_idx], 1500.0)
        seen_dist = np.where(seen, dist_units, 1e9)
        nearest = seen_dist.argmin(1)
        seats = np.arange(n_seats)
        found = seen_dist[seats, nearest] < 1e8
        nearest_weapon = drop_weapon[seats, nearest]
        out[:, 0:3] = _clip(F.rot(drop_pos[seats, nearest] - F.pos) / 1000.0, -3, 3) * found[:, None] + 0.0   # (+ 0: never -0, 3.0g G1a)
        out[:, 3] = found
        out[:, 4], out[:, 5], out[:, 6] = found & (nearest_weapon == RL), found & (nearest_weapon == LG), found & (nearest_weapon == RG)
        out[:, 7] = np.where(found, self.drop_t[seat_match][seats, nearest] / DROP_LIFE, 0.0)
        out[:, 7] *= self.drop_kn[seats, nearest]
        return out

    def _rail(self, s, st, do_fire, do_w, reward):
        """(RAIL_FAR_PAY) the long-range rail: the pay of this frame's rail hits (the shooter gets his own RAIL_FAR_PAY's, the one
        hit loses his own's) into reward,
        and the counters (always): by range to the enemy (origin to origin), < RAIL_FAR_LO, up to RAIL_FAR_HI, beyond;
        shots and hits, frames with the rail in hand (the enemy alive; and of them in view), the pay got and lost.
        Counted: policy seats in games (not runs), as the awareness counters (_counted)."""
        n = self.n
        ar = np.arange(n)
        R = self.stats["rail"]
        far_pay = self.seat("RAIL_FAR_PAY")                  # (ex_3.0_3) [seats] each player's own far-rail bonus
        opp = self._others_arr()[:, 0]
        cnt = (self.script[:n] == 0) & (self.run_k[:n] < 0) & self._counted(ar)
        d_en = _norm(s[opp, :3] - s[:n, :3], axis=1)
        band = np.where(d_en < RAIL_FAR_LO, 0, np.where(d_en <= RAIL_FAR_HI, 1, 2))
        alive = self.hp[:n] > 0
        R[0] += int((cnt & alive).sum())
        sh_ = cnt & np.asarray(do_fire, bool)[:n] & (np.asarray(do_w)[:n] == RG)
        np.add.at(R, 1 + band[sh_], 1)
        hand_ = cnt & alive & (self.weapon[:n] == RG) & (self.hp[opp] > 0)
        np.add.at(R, 7 + band[hand_], 1)
        np.add.at(R, 10 + band[hand_ & np.asarray(self.visible, bool)[:n]], 1)
        for i_, v_ in st.get("rail", ()):
            d_ = float(_norm(s[i_, :3] - s[v_, :3]))
            if cnt[i_]:
                R[4 + (0 if d_ < RAIL_FAR_LO else 1 if d_ <= RAIL_FAR_HI else 2)] += 1
            if far_pay.any():
                share_ = min(1.0, max(0.0, (d_ - RAIL_FAR_LO) / max(1e-6, RAIL_FAR_HI - RAIL_FAR_LO)))
                got_, lost_ = float(far_pay[i_]) * share_, float(far_pay[v_]) * share_   # (ex_3.0_3: each his own value)
                reward[i_] += got_
                reward[v_] -= lost_
                if cnt[i_]:
                    R[13] += got_
                if cnt[v_]:
                    R[14] += lost_

    def _damage(self, v, dmg):
        """armor absorbs 2/3 of the damage while it lasts; returns the total taken (health + armor)"""
        save = min(float(self.armor[v]), math.ceil(dmg * ARMOR_ABSORB))
        self.armor[v] -= save
        self.soak[v] += save
        self.hp[v] -= dmg - save
        return dmg

    # ---------------------------------------------------------------- damage helpers
    def _hit(self, i, v, wpn, dmg, kdir, st):
        """player i's weapon wpn hits player v for dmg, pushing along kdir"""
        if RESPAWN_QL and self.rsp_wait[v] > 0:             # (RESPAWN_QL) a body waiting to respawn: the shot stops on it, nothing more
            return
        if wpn in KNOCK_QL_F:                           # per bullet, tick or pellet, as the game: int points, no floor
            kb1 = min(200, int(float(W_DMG[wpn]) * KNOCK_QL_F[wpn]))
            n_ = max(1, int(round(float(dmg) / float(W_DMG[wpn]))))
            kick_ = (1, np.asarray(kdir, np.float32) * (5.0 * kb1 * n_), 2 * kb1 if 2 * kb1 >= 50 else 0)
        else:
            kf = W_KNOCK[wpn]
            kick_ = (0, np.asarray(kdir, np.float32) * (1000.0 * kf * dmg / 200.0), int(min(200, dmg)))
        if getattr(self, "kn_hit", None) is not None and bool(np.any(kick_[1] != 0)):
            if int(v) not in self.kn_hit:                   # his frame's end before the first kick: kept, and its numbers
                self.w.keep_one(int(v))
                self.kn_hit[int(v)] = (self.w.state()[int(v)].copy(), [])
            self.kn_hit[int(v)][1].append(kick_)
        self._kick(int(v), kick_)
        took_h = self._damage(v, dmg)
        st["dmg_taken"][v] += took_h
        if int(i) != int(v):                                # (DMG_ENEMY_ONLY)
            st["dmg_enemy"][v] += took_h
        self.stats["dmg_h"] += float(dmg) * (self.script[i] == 0)
        self.stats["dmg_from_script"] += float(dmg) * (self.script[v] == 0 and self.script[i] != 0)
        st["attacker"][v] = i
        if wpn == LG and int(i) != int(v):              # a lightning tick on him
            st.setdefault("dg_lg", []).append(int(v))
        if wpn == RG and int(i) != int(v):                  # (RAIL_FAR_PAY) the rail hits of this frame: (shooter, victim)
            st.setdefault("rail", []).append((int(i), int(v)))
        self._book(st, i, v, dmg, wpn)
        st["kicked"] = True
        self.stats["dmg"] += dmg

    def _kick(self, v, kick_):
        if kick_[0]:
            self.w.knockback_t(v, kick_[1], kick_[2])
        else:
            self.w.knockback(v, kick_[1], kick_[2])

    def _knock_now(self):
        """(KNOCK_NOW) each player an instant hit kicked this frame: his frame moved again from its start with the kicks; only where his
        first move is reproduced exactly (nothing else moved him this frame), else the kicks stay on the frame's end"""
        done_ = False
        for v, (pre_, kicks_) in self.kn_hit.items():
            self.w.restore_one(v, 0)
            for ang_, ms_ in self.kn_subs:
                self.w.step_one(v, self.kn_moves[v], ang_[v], ms_)
            again_ = self.w.state()[v]
            if np.array_equal(again_, pre_):
                self.w.restore_one(v, 0)
                for k_ in kicks_:
                    self._kick(v, k_)
                for ang_, ms_ in self.kn_subs:
                    self.w.step_one(v, self.kn_moves[v], ang_[v], ms_)
                done_ = True
                self.stats["knock_now"] = self.stats.get("knock_now", 0) + 1
            else:
                self.w.restore_one(v, 1)
                for k_ in kicks_:
                    self._kick(v, k_)
                self.stats["knock_now_off"] = self.stats.get("knock_now_off", 0) + 1
        self.kn_hit = None
        return done_

    def _book(self, st, i, v, dmg, wpn):
        """player i did dmg to player v: booked per attacker (each attacker is paid for what he dealt, not only the last to
        hit); the frag is his whose hit took the health below zero; also per attacker, victim and weapon (by_w: 3.0d-rr's fight readouts
        and (3.0g-nc) the click label, which reads the damage of his own shot of a weapon, game/cf_click.py)"""
        k_ = (int(i), int(v))
        st["by"][k_] = st["by"].get(k_, 0.0) + float(dmg)
        kw_ = (int(i), int(v), int(wpn))                     # (3.0d-rr's readouts: by weapon too, game/fight_readouts.py)
        st.setdefault("by_w", {})[kw_] = st.setdefault("by_w", {}).get(kw_, 0.0) + float(dmg)
        if st["killer"][v] < 0:
            st["kill_w"][v] = wpn
            if self.hp[v] <= 0:
                st["killer"][v] = i

    def _step_telefrags_falls_lava(self, rec):
        """The frame's damage book begins: telefrags, fall damage, lava and slime.
        Reads from the step's record: fall_dmg, fallers, n_seats, reward, seat_kind, state, state_before
        Hands on: damage_book
        Changes on the game: lava_t, stats, wet"""
        rec.damage_book = dict(
            dmg_taken=np.zeros(rec.n_seats, np.float32),
            dmg_enemy=np.zeros(rec.n_seats, np.float32),
            dmg_self=np.zeros(rec.n_seats, np.float32),     # (3.0e) his own splash on himself (priced as the enemy's damage)
            attacker=np.full(rec.n_seats, -1),
            kill_w={},
            kicked=False,
            by={},
            by_w={},                                        # (3.0g-nc) the same per (attacker, victim, weapon): _book
            killer=np.full(rec.n_seats, -1),
        )  # damage per (attacker, victim) this frame; who took him below zero
        # (games only: in an item or jump run each player is alone)
        teleported = np.nonzero(
            (_norm(rec.state[:, :3] - rec.state_before[:, :3], axis=1) > 200) & (self.hp > 0) & (rec.seat_kind == NORMAL) & (self.run_k < 0)
        )[0]
        for arriver in teleported:
            for victim in self._mates(int(arriver)):
                if self.hp[victim] > 0 and self.run_k[victim] < 0 and not (RESPAWN_QL and self.rsp_wait[victim] > 0):
                    gap = np.abs(rec.state[victim, :3] - rec.state[arriver, :3])
                    if gap[0] < MAXS[0] - MINS[0] and gap[1] < MAXS[1] - MINS[1] and gap[2] < MAXS[2] - MINS[2]:
                        # his whole stack as damage, through the armor as any hit (armor takes 2/3 at most, so the
                        # health always goes below zero)
                        self._hit(
                            int(arriver),
                            int(victim),
                            G,
                            float(self.hp[victim] + self.armor[victim]) + 1.0,
                            np.zeros(3, np.float32),
                            rec.damage_book,
                        )
                        self.stats["telefrag"] = self.stats.get("telefrag", 0) + 1
        for victim in rec.fallers:
            self._damage(int(victim), float(rec.fall_dmg[victim]))   # (what it returns, the damage taken, is not used)
            self.stats["fall_dmg"] += float(rec.fall_dmg[victim])
        self.lava_t = np.maximum(0.0, self.lava_t - DT).astype(np.float32)
        alive_seats = np.nonzero(self.hp > 0)[0]
        if len(alive_seats):
            probe_points = rec.state[alive_seats, None, :3] + np.array([[0, 0, MINS[2] + 1.0], [0, 0, 1.0], [0, 0, 26.0]], np.float32)[None]
            contents = self.w.contents_n(probe_points.reshape(-1, 3)).reshape(len(alive_seats), 3)
            in_liquid = (contents & (C_LAVA | C_SLIME | C_WATER)) != 0
            depth = (
                in_liquid[:, 0].astype(np.int64)
                + (in_liquid[:, 0] & in_liquid[:, 1])
                + (in_liquid[:, 0] & in_liquid[:, 1] & in_liquid[:, 2])
            )
            self.wet[:] = 0
            self.wet[alive_seats] = depth
            liquid_dmg = depth * (LAVA_DMG * ((contents[:, 0] & C_LAVA) != 0) + SLIME_DMG * ((contents[:, 0] & C_SLIME) != 0))
            for alive_idx in np.nonzero((liquid_dmg > 0) & (self.lava_t[alive_seats] <= 0))[0]:
                victim = int(alive_seats[alive_idx])
                took = self._damage(victim, float(liquid_dmg[alive_idx]))
                rec.damage_book["dmg_taken"][victim] += took
                self.stats["hurt_dmg"] += float(liquid_dmg[alive_idx])
                self.lava_t[victim] = LAVA_TICK

        self._ps("course", rec.reward)

    def _step_trigger(self, rec):
        """The trigger: reloads, an empty gun switched, ammo used, blind rockets, which shots leave this
        frame (rockets and instant shots now, the others queued for the next), the shots, steps and landings heard, his belief's noise.
        Reads from the step's record: duck_at_start, fire, n_seats, reward, seat_ids, seat_kind, state, state_before
        Hands on: reward, shots_first_sub, shots_out, shots_weapon, target_duck, target_state
        Changes on the game: ammo, cool, fire_cd, fire_q, fire_w, lgd_fire, stats, weapon"""
        # fire: a shot leaves one frame after the command
        self.cool = np.maximum(0.0, self.cool - DT)
        self.fire_cd = np.maximum(0.0, self.fire_cd - DT)
        rec.shots_out, rec.shots_weapon = self.fire_q, self.fire_w
        leaves, ammo_ok = fire_leaves(self.cool, self.ammo[rec.seat_ids, self.weapon], self.weapon, self.has[rec.seat_ids, self.weapon])
        shoots = rec.fire & leaves                                 # (fire_leaves: the one test, read by fire_ready too)
        self.lgd_fire = rec.fire & (self.weapon == LG) & ammo_ok & self.has[rec.seat_ids, self.weapon] & (self.hp > 0)
        dry_seats = np.nonzero(rec.fire & (self.cool <= 1e-4) & ~ammo_ok & (self.script == 0) & (self.hp > 0))[0]
        if len(dry_seats):
            usable = self.has[dry_seats] & (self.ammo[dry_seats] > 0)
            usable[:, G] = True
            self.weapon[dry_seats] = AUTO_ORDER[usable[:, AUTO_ORDER].argmax(1)]
            self.cool[dry_seats] = np.maximum(self.cool[dry_seats], NOAMMO_WAIT + SWITCH)
            self.stats["auto_switch"] += len(dry_seats)
        self.trig_shoots, self.trig_weapon = shoots.copy(), self.weapon.copy()   # (3.0e: the frame's shots by weapon, for game/weapon_readouts.py)
        self.cool = np.where(shoots, W_REFIRE[self.weapon], self.cool)
        self.fire_cd = np.where(shoots, W_REFIRE[self.weapon], self.fire_cd)
        if self.human_aim:                                  # nobody fires on the exact frame the reload ends
            slow_reload = shoots & (W_REFIRE[self.weapon] >= 0.4) & (self.script == 0)
            jitter_s = np.minimum(-np.log(self.dice_u("reload jitter", np.arange(rec.n_seats))) * RELOAD_JITTER, RELOAD_JITTER_MAX).astype(np.float32)
            jitter_s = jitter_s * (np.asarray(self._sa("AIM3_RELOAD"), np.float64) * np.ones(rec.n_seats)).astype(np.float32)
            self.cool = self.cool + slow_reload * jitter_s
        uses_ammo = shoots & (self.weapon != G)                    # ammo is finite in every round kind
        if getattr(self, "inf_ammo", False):               # test-suite aim rooms: ammo never runs out
            uses_ammo = uses_ammo & False
        self.ammo[rec.seat_ids[uses_ammo], self.weapon[uses_ammo]] -= 1
        network_alive = (self.script == 0) & (self.hp > 0)
        self.stats["fire_vis"] += int((rec.fire & self.visible & network_alive).sum())
        self.stats["vis_frames_h"] += int((self.visible & network_alive).sum())
        self._ps("shot_price", rec.reward)
        if BLIND_RULE:
            blind_seats = np.nonzero(
                uses_ammo & (self.weapon == RL) & (self.script == 0) & (self.seen_t > 1.0) & (rec.seat_kind != MOVE)
            )[0]
            if len(blind_seats):
                self._blind_rockets(blind_seats, rec.state, rec.reward)
        self._ps("blind_rocket", rec.reward)
        fires_rocket = shoots & (self.weapon == RL)
        if fires_rocket.any():
            rec.shots_out = rec.shots_out | fires_rocket
            rec.shots_weapon = np.where(fires_rocket, RL, rec.shots_weapon)
        self.fire_q, self.fire_w = shoots & ~fires_rocket, self.weapon.copy()
        leaves_now = shoots & (HS_W[self.weapon] | (self.weapon == PG) | (self.weapon == GL))
        if leaves_now.any():
            rec.shots_out = rec.shots_out | leaves_now
            rec.shots_weapon = np.where(leaves_now, self.weapon, rec.shots_weapon)
        self.fire_q = self.fire_q & ~leaves_now
        rec.shots_first_sub = leaves_now | fires_rocket     # these shots and the rockets aim with the first substep's view
        # where the enemy's box is for an instant shot: the frame's start
        rec.target_state, rec.target_duck = rec.state_before, rec.duck_at_start
        self._hear(1, np.nonzero(shoots & (self.weapon != G))[0])
        if self.rj_live:                                     # (RJ_RUN_P) rockets fired in rocket jump runs
            self.stats["rj_shots"] += int((shoots & (self.weapon == RL) & self.rjrun & self._counted(rec.seat_ids)).sum())
        footstep = self._hf_steps(rec.state[:, 6] > 0.5, rec.state_before[:, 6] > 0.5, rec.state[:, 3:6], self.duck, self.hp > 0)
        noisy = (shoots & (self.weapon != G)) | ((rec.state_before[:, 6] > 0.5) != (rec.state[:, 6] > 0.5))
        self.hear(noisy | footstep, foot=footstep & ~noisy)
        step_noise_ups = HF_STEP_SPEED
        # his belief of the enemy: the same events, for the one who makes them
        self.note_noise(
            shoots & (self.weapon != G),
            (rec.state_before[:, 6] > 0.5) != (rec.state[:, 6] > 0.5),
            (rec.state[:, 6] > 0.5) & (np.hypot(rec.state[:, 3], rec.state[:, 4]) > step_noise_ups) & ~self.duck,
        )
        self.note_shots(np.nonzero(shoots & (self.weapon != G))[0])

    def _step_shots(self, rec):
        """The shots that leave: projectiles launched (a rocket meeting something within its first stretch explodes at once),
        the shotgun's pellets, the instant traces (rail, lightning, machine guns, gauntlet) and their hits; then the knockback of
        the hit players.
        Reads from the step's record: damage_book, shots_first_sub, shots_out, shots_weapon, state, state_before, state_sub1,
            target_duck, target_state, yaw_sub1
        Hands on: state
        Changes on the game: kn_hit, ra, rage, rbase, rnew, rp, rrest, rv, rw, seat_wc, state, stats"""
        if rec.shots_out.any():
            eye, aim_dir, yaw_rad, pitch_rad = self._shot_aim(rec, rec.shots_first_sub)
            for shooter in np.nonzero(rec.shots_out)[0]:
                wpn = int(rec.shots_weapon[shooter])
                network_seat = int(self.script[shooter] == 0)   # 1 for a seat a network plays: the statistics count only those
                weapon_kind = W_KIND[wpn]
                weapon_name = WEAPONS[wpn]
                enemies = [int(x) for x in self.others[shooter]]
                if weapon_kind == "proj":
                    self._shot_projectile(rec, shooter, wpn, network_seat, weapon_name, enemies, eye, aim_dir)
                elif weapon_kind == "pellet":
                    self._shot_pellets(rec, shooter, wpn, network_seat, weapon_name, enemies, eye, aim_dir, yaw_rad, pitch_rad)
                else:
                    self._shot_instant(rec, shooter, wpn, network_seat, weapon_name, enemies, eye, aim_dir)

        if self.kn_hit:                        # the hit players moved again with their kicks, before the projectiles
            self._knock_now()
            self.state = rec.state = self.w.state()
        else:
            self.kn_hit = None

    def _shot_aim(self, rec, first_sub):
        """every seat's shot as _step_shots aims it this frame: the eye, yaw and pitch at the frame's end, and for the seats first_sub [n]
        (FIRE_QL: the instant shots and the rockets) the eye and the yaw of the frame's first substep with the final pitch -> (eye [n, 3],
        aim_dir [n, 3] float32, yaw_rad [n], pitch_rad [n]). Reads the step's record: state, state_sub1, yaw_sub1. One function for the
        shots and (3.0g-nc) the click label's shot he did not fire (game/cf_click.py), read just before the shots leave"""
        yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
        aim_dir = _stack(
            [np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1
        ).astype(np.float32)
        eye = self._eye(rec.state)
        if first_sub.any():                                   # the eye and the yaw of the frame's first substep, the final pitch
            yaw_rad = np.where(first_sub, np.radians(rec.yaw_sub1), yaw_rad)
            aim_dir[first_sub] = _stack(
                [np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1
            ).astype(np.float32)[first_sub]
            eye[first_sub] = self._eye(rec.state_sub1)[first_sub]
        return eye, aim_dir, yaw_rad, pitch_rad

    def _pellets_on(self, rec, eye_i, yaw_i, pitch_i, enemy):
        """the shotgun's pellets that land on the enemy's box (the box an instant shot tests, rec.target_state; his crouch now), the blast
        from eye_i along yaw_i, pitch_i (radians): 0 where the line to the box's middle is blocked. One function for the blast
        (_shot_pellets) and (3.0g-nc) the click label's blast he did not fire (game/cf_click.py)"""
        center_dz, half_height = (-4.0, 20.0) if self.duck[enemy] else (4.0, 28.0)
        aim_point = rec.target_state[enemy, :3] + np.array([0, 0, center_dz], np.float32)
        if self.w.trace(eye_i, aim_point, mask=self.sight)["fraction"] < 0.999:
            return 0
        dist_units, yaw_err_deg, pitch_err_deg = sg_aim_errs(aim_point, eye_i, yaw_i, pitch_i)
        return sg_pellets_landing(dist_units, half_height, yaw_err_deg, pitch_err_deg)

    def _shot_meets(self, rec, eye, end_pos, enemy):
        """[k] bool: an instant shot's line from eye [k, 3] to end_pos [k, 3] (_shot_line's end) meets the enemy's box (the box an
        instant shot tests: rec.target_state, rec.target_duck) of the seats enemy [k]. One function for _shot_instant and (3.0g-nc) the
        click label's rail he did not fire (game/cf_click.py)"""
        enemy = np.asarray(enemy, np.int64)
        return self._seg_box(eye, end_pos, rec.target_state[enemy, :3], np.where(rec.target_duck[enemy], TOP_DUCK, TOP))

    def _shot_pellets(self, rec, shooter, wpn, network_seat, weapon_name, enemies, eye, aim_dir, yaw_rad, pitch_rad):
        """The shooter's shotgun blast: 20 pellets with a gaussian spread; each enemy in clear line takes the expected number of
        pellets that land on his box (rounded), seen from the eye with the aim of the shot (yaw_rad, pitch_rad: every seat's
        aim in radians). The shot and the hits are counted (network_seat: 1 for a seat a network plays).
        Reads from the step's record: damage_book, target_state
        Changes on the game: seat_wc, stats (and through _hit the damage book, the bodies hit, hp, armor)"""
        self.stats[weapon_name + "_shots"] += network_seat * SG_PELLETS
        if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
            self.seat_wc[shooter, WEAPONS.index(weapon_name), 0] += SG_PELLETS
        self.stats[weapon_name + "_shots_vis"] += network_seat * SG_PELLETS * int(self.visible[shooter])
        for enemy in enemies:
            pellets_hit = self._pellets_on(rec, eye[shooter], yaw_rad[shooter], pitch_rad[shooter], enemy)
            if pellets_hit:
                self.stats[weapon_name + "_hits"] += network_seat * pellets_hit
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[shooter, WEAPONS.index(weapon_name), 1] += pellets_hit
                self._hit(shooter, enemy, wpn, W_DMG[wpn] * pellets_hit, aim_dir[shooter], rec.damage_book)

    def _shot_line(self, eye, shot_dir, range_units):
        """(the shot rule, the same for every seat; 3.1, W-105) an instant shot's line, as the real game traces it (Bullet_Fire, the
        railgun, lightning and gauntlet: no box, MASK_SHOT): a point trace from each eye along its direction up to the weapon's range,
        with the shot's mask without the bodies (the sight mask; a body on the line is the box test after it). eye [n, 3], shot_dir
        [n, 3] (unit), range_units a number -> (the fraction of the range [n], the line's end [n, 3])"""
        eye = np.asarray(eye, np.float32).reshape(-1, 3)
        shot_dir = np.asarray(shot_dir, np.float32).reshape(-1, 3)
        reach = np.float32(range_units)
        fraction = self.w.lines(eye, (eye + shot_dir * reach).astype(np.float32), mask=self.sight)
        return fraction, (eye + shot_dir * (reach * fraction)[:, None]).astype(np.float32)

    def _shot_instant(self, rec, shooter, wpn, network_seat, weapon_name, enemies, eye, aim_dir):
        """The shooter's instant shot (rail, lightning, machine guns, gauntlet): a thin line along the aim (a machine gun's bullet
        somewhere inside its cone) up to the weapon's range (_shot_line); the nearest enemy whose box is on the line takes it. The shot
        and the hit are counted (network_seat: 1 for a seat a network plays).
        Reads from the step's record: damage_book, target_duck, target_state
        Changes on the game: seat_wc, stats (a machine gun's spread: the match's dice) (and through _hit the damage book,
            the bodies hit, hp, armor)"""
        range_units = W_RANGE[wpn]
        shot_dir = aim_dir[shooter]
        if MG_SPREAD > 0 and wpn in (MG, HMG):        # the bullet leaves somewhere inside the cone
            side_axis = np.cross(shot_dir, np.array([0.0, 0.0, 1.0], np.float32))
            side_axis = side_axis / (_norm(side_axis) + 1e-6)
            up_axis = np.cross(shot_dir, side_axis)
            u_ = self.dice_u("machine gun spread", [shooter], 3)[0]    # (a bullet's three numbers; a second bullet the site's next count)
            spread_angle_rad = u_[0] * 2 * math.pi
            side_share, up_share = (
                math.cos(spread_angle_rad) * (2.0 * u_[1] - 1.0),
                math.sin(spread_angle_rad) * (2.0 * u_[2] - 1.0),
            )
            shot_dir = shot_dir + (side_axis * side_share + up_axis * up_share) * math.tan(math.radians(MG_SPREAD))
            shot_dir = (shot_dir / _norm(shot_dir)).astype(np.float32)
        end_pos = self._shot_line(eye[shooter:shooter + 1], shot_dir[None, :], range_units)[1][0]
        self.stats[weapon_name + "_shots"] += network_seat
        if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
            self.seat_wc[shooter, WEAPONS.index(weapon_name), 0] += 1
        self.stats[weapon_name + "_shots_vis"] += network_seat * int(self.visible[shooter])
        enemies_hit = [enemy for enemy in enemies if bool(self._shot_meets(rec, eye[shooter:shooter + 1], end_pos[None], [enemy])[0])]
        if enemies_hit:                                     # the nearest player on the line takes the shot
            hit_enemy = min(enemies_hit, key=lambda enemy: float(_norm(rec.target_state[enemy, :3] - eye[shooter])))
            self.stats[weapon_name + "_hits"] += network_seat
            if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                self.seat_wc[shooter, WEAPONS.index(weapon_name), 1] += 1
            self._hit(shooter, hit_enemy, wpn, W_DMG[wpn], aim_dir[shooter], rec.damage_book)

