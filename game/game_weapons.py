"""(carry stage 4) fire, hits, splash, missiles, knockback, dropped weapons: methods of the game (DuelEnv), moved here verbatim from the one module."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameWeaponsPart:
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
            had_it = bool(self.has[taker, weapon])
            self.has[taker, weapon] = True
            self.ammo[taker, weapon] = min(AMMO_MAX[weapon], self.ammo[taker, weapon] + DROP_AMMO[weapon])
            self.drop_w[match, slot] = -1
            self.stats["pick_drop"] += 1
            self.stats["pick_drop_new"] += int(not had_it)
            self.stats["pick_wp"] += 1
            self.stats["pick_wpnew"] += int(not had_it)
            self._hear(0, np.array([taker]), 3)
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
            elif not had_it:
                reward[taker] += self.item_reward * 25.0 / 100.0             # as any weapon he did not have
                self.r_long[taker] += self.item_reward * 25.0 / 100.0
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
        if len(seat_idx):
            ray_fraction = self.w.rays_each(
                F.eye[seat_idx].astype(np.float32), drop_dir[seat_idx, slot_idx][:, None, :], 1500.0, mask=self.sight
            )[:, 0]
            seen[seat_idx, slot_idx] = ray_fraction * 1500.0 >= dist_units[seat_idx, slot_idx] - 24
        seen_dist = np.where(seen, dist_units, 1e9)
        nearest = seen_dist.argmin(1)
        seats = np.arange(n_seats)
        found = seen_dist[seats, nearest] < 1e8
        nearest_weapon = drop_weapon[seats, nearest]
        out[:, 0:3] = _clip(F.rot(drop_pos[seats, nearest] - F.pos) / 1000.0, -3, 3) * found[:, None]
        out[:, 3] = found
        out[:, 4], out[:, 5], out[:, 6] = found & (nearest_weapon == RL), found & (nearest_weapon == LG), found & (nearest_weapon == RG)
        out[:, 7] = np.where(found, self.drop_t[seat_match][seats, nearest] / DROP_LIFE, 0.0)
        out[:, 7] *= self.drop_kn[seats, nearest]
        return out

    def _rail(self, s, st, do_fire, do_w, reward):
        """(RAIL_FAR_PAY) the long-range rail: the zero-sum pay of this frame's rail hits (with the switch on) into reward,
        and the counters (always): by range to the enemy (origin to origin), < RAIL_FAR_LO, up to RAIL_FAR_HI, beyond;
        shots and hits, frames with the rail in hand (the enemy alive; and of them in view), the pay got and lost.
        Counted: policy seats in games (not runs), as the awareness counters (_counted)."""
        n = self.n
        ar = np.arange(n)
        R = self.stats["rail"]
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
            if RAIL_FAR_PAY > 0:
                b_ = RAIL_FAR_PAY * min(1.0, max(0.0, (d_ - RAIL_FAR_LO) / max(1e-6, RAIL_FAR_HI - RAIL_FAR_LO)))
                reward[i_] += b_
                reward[v_] -= b_
                if cnt[i_]:
                    R[13] += b_
                if cnt[v_]:
                    R[14] += b_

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
        hit); the frag is his whose hit took the health below zero"""
        k_ = (int(i), int(v))
        st["by"][k_] = st["by"].get(k_, 0.0) + float(dmg)
        if st["killer"][v] < 0:
            st["kill_w"][v] = wpn
            if self.hp[v] <= 0:
                st["killer"][v] = i

    def _fly_point(self, alive, s, st):
        """the projectiles' frame as Quake 3's G_RunMissile, G_MissileImpact, G_BounceMissile and G_ExplodeMissile do it: a
        point trace from where it is to where its trajectory puts it at the frame's end, then the impact, the bounce, the fuse.
        alive: the flying projectiles (owners, slots); s: the state; st: the frame's damage book"""
        owner, slot = alive
        weapon = self.rw[owner, slot]
        gravity = np.where(weapon == GL, 800.0, 0.0).astype(np.float32)
        at_rest = self.rrest[owner, slot]
        gravity = np.where(at_rest, 0.0, gravity).astype(np.float32)       # TR_STATIONARY: a grenade at rest does not fall
        vel_start = self.rv[owner, slot].copy()                           # the velocity at the frame's start
        self.rv[owner, slot, 2] -= gravity * DT
        self.rage[owner, slot] += DT
        pos_start = self.rp[owner, slot].copy()
        pos_end = pos_start + vel_start * DT                                         # TR_LINEAR, or TR_GRAVITY's exact parabola
        pos_end[:, 2] -= 0.5 * gravity * DT * DT
        trace_fraction = self.w.lines(pos_start, pos_end, mask=PLAYER_MASK if self.sight is None else self.sight)  # a point (mins, maxs 0)
        stop_pos = (pos_start + (pos_end - pos_start) * trace_fraction[:, None]).astype(np.float32)
        fuse_s = np.array([P_FUSE[int(x)] for x in weapon], np.float32)
        fuse_out = (fuse_s > 0) & (self.rage[owner, slot] >= fuse_s)
        hit_wall = trace_fraction < 1
        self.rp[owner, slot] = stop_pos
        for proj in range(len(owner)):
            shooter, proj_slot, proj_weapon = owner[proj], slot[proj], int(weapon[proj])
            travel = pos_end[proj] - pos_start[proj]
            travel_len = float(_norm(travel))
            travel_dir = (travel / travel_len).astype(np.float32) if travel_len > 1e-9 else np.array([0.0, 0.0, -1.0], np.float32)
            body_hit, end_pos = None, stop_pos[proj]
            for mate in self._mates(int(shooter)):     # the first body on the way (the trace's end there, its box entered 1/8 short)
                if bool(
                    self._seg_box(
                        pos_start[proj : proj + 1],
                        stop_pos[proj : proj + 1],
                        s[mate : mate + 1, :3],
                        np.where(self.duck[mate : mate + 1], TOP_DUCK, TOP),
                    )[0]
                ):
                    entry = self._box_entry(pos_start[proj], stop_pos[proj], s[mate, :3], TOP_DUCK if self.duck[mate] else TOP)
                    if body_hit is None or _norm(entry - pos_start[proj]) < _norm(end_pos - pos_start[proj]):
                        body_hit, end_pos = int(mate), entry
            if body_hit is not None or (hit_wall[proj] and proj_weapon != GL):  # G_MissileImpact: the blast at the end, cut toward trBase
                self.ra[shooter, proj_slot] = False
                end_pos = self._snap_towards(end_pos, self.rbase[shooter, proj_slot])
                self._explode(shooter, proj_weapon, end_pos, body_hit, travel_dir if body_hit is not None else None, s, st, back=None)
                continue
            if hit_wall[proj]:                                            # G_BounceMissile
                wall_trace = self.w.trace(pos_start[proj], pos_end[proj], mask=self.sight)
                normal = np.asarray(wall_trace["normal"], np.float32)
                vel_at_hit = vel_start[proj].copy()
                # the velocity at "the moment of the hit" as Quake Live takes it: the frame's start plus the part of
                # the frame NOT flown, in whole ms (measured on 37 recorded bounces after a first one, each put in at the
                # game's place and velocity of the frame before: new place within 0.2 units and new velocity within 1 u/s in
                # all 37, mean 0.2; Quake 3's G_BounceMissile takes the part flown, which the recording does not follow)
                vel_at_hit[2] -= float(gravity[proj]) * (math.floor(1000.0 * DT * (1.0 - float(trace_fraction[proj])) + 1e-6) / 1000.0)
                vel_bounced = ((vel_at_hit - 2.0 * float(vel_at_hit @ normal) * normal) * GL_BOUNCE).astype(np.float32)
                if normal[2] > 0.2 and float(_norm(vel_bounced)) < 40.0:
                    self.rv[shooter, proj_slot] = 0.0           # it lies one unit off the surface, cut to whole units
                    self.rrest[shooter, proj_slot] = True       # (measured: at rest at -761.0, 513.0 over a floor at 512)
                    self.rp[shooter, proj_slot] = np.trunc(stop_pos[proj] + normal)
                else:
                    self.rv[shooter, proj_slot] = vel_bounced  # one unit off the surface; the rest of the frame is lost
                    self.rp[shooter, proj_slot] = stop_pos[proj] + normal
                self.rbase[shooter, proj_slot] = self.rp[shooter, proj_slot]
            if fuse_out[proj]:                                         # G_ExplodeMissile: where it is, SnapVector
                self.ra[shooter, proj_slot] = False
                self._explode(shooter, proj_weapon, np.trunc(self.rp[shooter, proj_slot]).astype(np.float32), None, None, s, st, back=None)

    @staticmethod
    def _box_entry(p0, p1, c, top):
        """where the segment p0 -> p1 enters the player box at c (its top `top` above the origin), backed off by
        SURFACE_CLIP_EPSILON (0.125) as the game's trace ends; p0 itself when it starts inside"""
        lo = c + MINS - 0.125
        hi = (c + MAXS + 0.125).copy()
        hi[2] = c[2] + top + 0.125
        d = p1 - p0
        tn = 0.0
        for a_ in range(3):
            if abs(float(d[a_])) < 1e-9:
                continue
            t0, t1 = (lo[a_] - p0[a_]) / d[a_], (hi[a_] - p0[a_]) / d[a_]
            tn = max(tn, float(min(t0, t1)))
        return (p0 + d * min(1.0, tn)).astype(np.float32)

    def _fire_launch(self, i, k, wpn, eye, fd, s, st):
        """(FIRE_QL) player i's plasma ball or grenade into slot k on the frame of the command (self.rv[i, k] its velocity,
        the grenade's lofted): from the game's muzzle, FIRE_FLY of flight by the frame's end. Placed where it is
        FIRE_FLY - DT after the launch so that this frame's flight (below in step) carries it to the end; what the
        stretch before that meets it meets now: the first body on it (where it ends the frame) or, for plasma, a wall.
        A grenade that meets a wall there leaves from the muzzle and bounces in the flight (25 ms late: a wall closer
        than about 24 units)."""
        g_ = 800.0 if wpn == GL else 0.0
        mz = np.trunc(eye + fd * FIRE_MZ).astype(np.float32)        # Quake 3's SnapVector on the muzzle
        v0 = np.trunc(self.rv[i, k]).astype(np.float32)            # ... and on its velocity
        ta = FIRE_FLY - DT
        pa = (mz + v0 * ta).astype(np.float32)
        pa[2] -= 0.5 * g_ * ta * ta
        self.rbase[i, k], self.rrest[i, k], self.rage[i, k] = mz, False, 0.0
        if ta > 0:
            fr = float(self.w.lines(mz[None], pa[None], mask=PLAYER_MASK if self.sight is None else self.sight)[0])
            hp_ = (mz + (pa - mz) * fr).astype(np.float32)
            d_on, ep = None, hp_
            for v_ in (self._mates(int(i))):    # (RACE: no body but his own in a race)
                if bool(self._seg_box(mz[None], hp_[None], s[v_:v_ + 1, :3], np.where(self.duck[v_:v_ + 1], TOP_DUCK, TOP))[0]):
                    e_ = self._box_entry(mz, hp_, s[v_, :3], TOP_DUCK if self.duck[v_] else TOP)
                    if d_on is None or _norm(e_ - mz) < _norm(ep - mz):
                        d_on, ep = int(v_), e_
            dq = pa - mz
            dirq = (dq / max(1e-6, float(_norm(dq)))).astype(np.float32)
            if d_on is not None or (fr < 1 and wpn != GL):           # it meets him, or the plasma a wall: the blast now
                self._explode(i, wpn, self._snap_towards(ep, mz), d_on,
                              dirq if d_on is not None else None, s, st, back=None)
                return
            if fr < 1:                                               # a grenade at a wall within the first stretch
                self.rp[i, k], self.rv[i, k] = mz, v0
                self.ra[i, k], self.rnew[i, k], self.rw[i, k] = True, False, wpn
                return
        self.rp[i, k] = pa
        self.rv[i, k] = v0 - np.array([0.0, 0.0, g_ * ta], np.float32)
        self.ra[i, k], self.rnew[i, k], self.rw[i, k] = True, False, wpn

    @staticmethod
    def _snap_towards(v, to):
        """Quake 3's SnapVectorTowards: each axis cut to a whole unit ((int), toward zero), plus one where `to` lies above"""
        t_ = np.trunc(np.asarray(v, np.float64))
        return np.where(np.asarray(to, np.float64) <= np.asarray(v, np.float64), t_, t_ + 1.0).astype(np.float32)

    def _near_miss(self, i, wpn, ep, victims, s):
        """(NEAR_MISS) player i's projectile (wpn) bursts at ep: for each enemy of his it deals nothing to (not in victims), alive
        and in play, the shooter is paid NEAR_PAY points of damage's pay x f (f 1 within the splash radius of his box, falling straight to 0
        at NEAR_OUT), at most his budget (one full near miss a second); the enemy is charged the same. Nothing else is touched."""
        hit_ = set(int(v_) for v_, d_, _, _, _ in victims if d_ > 0)
        C = self.stats.setdefault("near_miss", np.zeros(6))
        cnt_ = bool(self._counted(i)) and self.script[i] == 0
        C[5] += float(cnt_)
        R = float(P_RADIUS[wpn])
        out_ = float(NEAR_OUT)
        for v in (int(x_) for x_ in self._others_arr()[i]):
            if v in hit_ or self.hp[v] <= 0 or (RESPAWN_QL and self.rsp_wait[v] > 0):
                continue
            c = s[v, :3]
            hi_ = c + MAXS
            if self.duck[v]:
                hi_ = hi_.copy()
                hi_[2] = c[2] + TOP_DUCK
            d = float(np.linalg.norm(np.asarray(ep, np.float64) - np.clip(np.asarray(ep, np.float64), c + MINS, hi_)))
            C[0] += float(cnt_)
            f = 1.0 if d <= R else max(0.0, (out_ - d) / (out_ - R))
            if f <= 0.0:
                continue
            fe = min(f, float(self.nm_bud[i]))
            self.nm_bud[i] -= fe
            C[4] += (f - fe) * cnt_
            if fe <= 0.0:
                continue
            pay = float(NEAR_PAY) * fe * float(self.dmg_reward)
            self.nm_pay[i] += pay
            self.nm_pay[v] -= pay
            C[1] += float(cnt_)
            C[2] += fe * cnt_
            C[3] += pay * cnt_

    def _explode(self, i, wpn, ep, direct_on, hit_dir, s, st, back=None):
        """projectile of player i (weapon wpn) explodes at ep; direct_on = player hit directly or None;
        back = the way it flew (a rocket's blast point is cut to whole units toward where it came from: _explode_ql)"""
        if wpn == RL:
            return self._explode_ql(i, ep, direct_on, hit_dir, s, st, back)
        direct_dmg = W_DMG[wpn]
        victims = []                                      # (player, health damage, knockback points, direction, direct)
        if direct_on is not None:
            victims.append((direct_on, direct_dmg, direct_dmg, hit_dir, True))
        for seat in [i] + [int(x) for x in self.others[i]]:  # splash on everybody in the group (owner too)
            if seat == direct_on:
                continue
            body_pos = s[seat, :3]
            blast_pos = ep.copy()                         # measured: splash acts SPLASH_NEAR units closer than
            to_body_flat = body_pos[:2] - ep[:2]          # the plain box distance (horizontally toward the player)
            flat_dist = float(_norm(to_body_flat))
            if flat_dist > 1e-3:
                blast_pos[:2] += to_body_flat / flat_dist * min(SPLASH_NEAR, flat_dist)
            box_max = body_pos + MAXS
            if self.duck[seat]:
                box_max = box_max.copy()
                box_max[2] = body_pos[2] + TOP_DUCK
            box_point = _clip(blast_pos, body_pos + MINS, box_max)
            dist_units = float(_norm(blast_pos - box_point))
            radius = P_RADIUS[wpn]
            if dist_units < radius and (
                self.w.trace(ep, body_pos, mask=self.sight)["fraction"] >= 0.999
                or any(
                    self.w.trace(ep, body_pos + np.array([ox_, oy_, 0.0], np.float32), mask=self.sight)["fraction"] >= 0.999
                    for ox_, oy_ in ((15.0, 15.0), (15.0, -15.0), (-15.0, 15.0), (-15.0, -15.0))
                )
            ):
                falloff = 1.0 - dist_units / radius
                push_dir = body_pos - blast_pos
                push_dir[2] += 24.0                           # as in Quake 3: splash pushes upward
                push_len = float(_norm(push_dir))
                push_dir = push_dir / push_len if push_len > 1e-3 else np.array([0, 0, 1.0], np.float32)
                victims.append((seat, P_SPLASH[wpn] * falloff, P_SPLASH[wpn] * falloff, push_dir, False))
        if NEAR_MISS:                                     # a burst that deals the enemy nothing, near him: the near miss's pay
            self._near_miss(i, wpn, ep, victims, s)
        if CONTEST:                                       # the burst into his ring (the contest pay's rung 2)
            self._cb_burst(i, wpn, ep, victims, s)
        for seat, dmg, push_pts, push_dir, is_direct in victims:
            if RESPAWN_QL and self.rsp_wait[seat] > 0:         # (RESPAWN_QL) a body waiting to respawn: the blast does nothing to it
                continue
            dmg_taken = dmg * (SELF_FACTOR if seat == i else 1.0)
            push_factor = W_KNOCK[wpn] if is_direct else (SPLASH_KNOCK_SELF if seat == i else SPLASH_KNOCK)
            self.w.knockback(
                int(seat), np.asarray(push_dir, np.float32) * (1000.0 * push_factor * push_pts / 200.0), int(min(200, push_pts))
            )
            st["kicked"] = True
            took = self._damage(seat, dmg_taken)
            st["dmg_taken"][seat] += took
            if seat != i:
                st["dmg_enemy"][seat] += took                 # (DMG_ENEMY_ONLY)
                st["attacker"][seat] = i
                self._book(st, i, seat, dmg_taken, wpn)
                self.stats["dmg_h"] += float(dmg_taken) * (self.script[i] == 0)
                self.stats["dmg_from_script"] += float(dmg_taken) * (self.script[seat] == 0 and self.script[i] != 0)
                self.stats["dmg"] += dmg_taken
                self.stats[WEAPONS[wpn] + "_hits"] += int(self.script[i] == 0)
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[i, wpn, 1] += 1
                if is_direct and wpn == RL:
                    self.stats["direct"] += 1
            else:
                self.stats["self_dmg"] += dmg_taken
                if st["attacker"][seat] < 0:
                    st["attacker"][seat] = seat
                if self.hp[seat] <= 0 and st["killer"][seat] < 0:
                    st["killer"][seat] = seat

    def _explode_ql(self, i, ep, direct_on, hit_dir, s, st, back):
        """a rocket of player i explodes at ep, as Quake 3's G_MissileImpact / G_RadiusDamage / G_Damage count it with Quake
        Live's numbers (measured)"""
        wpn = RL
        ep = np.asarray(ep, np.float64).copy()
        if back is not None:                              # SnapVectorTowards(endpos, the start): whole units, toward it
            whole_units = np.trunc(ep)                    # (int) v, or (int) v + 1 where the start lies above it
            ep = np.where(np.asarray(back) >= 0, whole_units, whole_units + 1.0)
        ep = ep.astype(np.float32)
        victims = []                                      # (player, damage points, push points, direction, direct)
        if direct_on is not None:                         # a direct hit: 100, pushed by 100 x 0.9 (W_KNOCK)
            victims.append((direct_on, float(W_DMG[wpn]), float(W_DMG[wpn] * W_KNOCK[wpn]), hit_dir, True))
        radius = P_RADIUS[wpn]
        box_pad = RL_BOX_PT
        for seat in [i] + [int(x) for x in self.others[i]]:  # splash on everybody in the group, the owner too
            if seat == direct_on:
                continue
            body_pos = s[seat, :3]
            box_max = body_pos + MAXS + box_pad
            if self.duck[seat]:
                box_max = box_max.copy()
                box_max[2] = body_pos[2] + TOP_DUCK + box_pad
            box_point = _clip(ep, body_pos + MINS - box_pad, box_max)
            dist_units = float(_norm(ep - box_point))
            if dist_units < radius and (
                self.w.trace(ep, body_pos, mask=self.sight)["fraction"] >= 0.999
                or any(
                    self.w.trace(ep, body_pos + np.array([ox_, oy_, 0.0], np.float32), mask=self.sight)["fraction"] >= 0.999
                    for ox_, oy_ in ((15.0, 15.0), (15.0, -15.0), (-15.0, 15.0), (-15.0, -15.0))
                )
            ):
                falloff = 1.0 - dist_units / radius
                push_dir = (body_pos - ep).astype(np.float32)
                push_dir[2] += 24.0
                push_len = float(_norm(push_dir))
                push_dir = push_dir / push_len if push_len > 1e-3 else np.array([0, 0, 1.0], np.float32)
                splash_push = int(RL_KNOCK_BASE * falloff * (RL_KNOCK_SELF if seat == i else RL_KNOCK_OTHER))
                victims.append((seat, float(int(P_SPLASH[wpn] * falloff)), float(splash_push), push_dir, False))
        if NEAR_MISS:                                     # the same for a rocket
            self._near_miss(i, wpn, ep, victims, s)
        if CONTEST:                                       # the same for a rocket
            self._cb_burst(i, wpn, ep, victims, s)
        for seat, dmg, push_pts, push_dir, is_direct in victims:
            if RESPAWN_QL and self.rsp_wait[seat] > 0:         # (RESPAWN_QL) a body waiting to respawn: the blast does nothing to it
                continue
            dmg_taken = float(max(1, int(dmg * SELF_FACTOR) if seat == i else int(dmg)))     # G_Damage: at least 1
            if push_pts > 0:
                self.w.knockback(int(seat), np.asarray(push_dir, np.float32) * (5.0 * push_pts), int(min(200, push_pts)))
            st["kicked"] = True
            took = self._damage(seat, dmg_taken)
            st["dmg_taken"][seat] += took
            if seat != i:
                st["dmg_enemy"][seat] += took                 # (DMG_ENEMY_ONLY)
                st["attacker"][seat] = i
                self._book(st, i, seat, dmg_taken, wpn)
                self.stats["dmg_h"] += float(dmg_taken) * (self.script[i] == 0)
                self.stats["dmg_from_script"] += float(dmg_taken) * (self.script[seat] == 0 and self.script[i] != 0)
                self.stats["dmg"] += dmg_taken
                self.stats[WEAPONS[wpn] + "_hits"] += int(self.script[i] == 0)
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[i, wpn, 1] += 1
                if is_direct:
                    self.stats["direct"] += 1
            else:
                self.stats["self_dmg"] += dmg_taken
                if st["attacker"][seat] < 0:
                    st["attacker"][seat] = seat
                if self.hp[seat] <= 0 and st["killer"][seat] < 0:
                    st["killer"][seat] = seat

    def _blind_rockets(self, ii, s, reward):
        """rockets fired with no enemy in view (see BLIND_RULE): free as a rocket jump, near where he thinks the enemy is,
        or on a way the enemy is likely to take from there; any other costs BLIND_RL_DMG points of damage"""
        yr, pr = np.radians(self.yaw[ii]), np.radians(self.pitch[ii])
        fdir = _stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
        eye = self._eye(s)[ii]
        R = self.route
        for k, i in enumerate(ii):
            L = np.asarray(self.w.trace(eye[k], eye[k] + fdir[k] * 4000.0, mask=self.sight)["endpos"], np.float32)
            B = self.known[i] + self.last_vel[i] * min(float(self.seen_t[i]), 1.0)
            bk_ = True                                       # (BLIND_BRAIN) a life on the brain: its place (none: no "near" nor "way")
            if BLIND_BRAIN:
                bb_ = self._blind_src([i])
                if bb_ is not None:
                    B, bk_ = bb_[1][0], bool(bb_[2][0])
            how = 0
            if _norm(L - s[i, :3]) < BLIND_JUMP:
                how = 1
            elif bk_ and _norm(L - B) < BLIND_NEAR:
                how = 2
            elif len(self.spam_places) and float(_norm(self.spam_places - L, axis=1).min()) < BLIND_PLACES:
                how = 4                                      # (a place the pros fire at with nobody in view)
            elif bk_ and R is not None:
                nb, nl, me = (int(x) for x in R.locate(_stack([B, L, s[i, :3]]).astype(np.float32)))
                if _norm(R.nodes[nl] - L) < BLIND_WAY_R:
                    tb = R.from_node(nb)
                    by = float(self.seen_t[i]) + float(_norm(L - eye[k])) / P_SPEED[RL] + BLIND_SLACK
                    if tb[nl] <= by and (tb[nl] + R.from_node(nl)[me] <= tb[me] + BLIND_SLACK
                                         or bool((tb[nl] + R.T[:len(self.route_goal), nl] <= R.T[:len(self.route_goal), nb] + BLIND_SLACK).any())):
                        how = 3
            self.stats["blind_rl"] += 1
            self.stats["blind_rl_how"][how] += 1
            if not how:
                reward[i] -= BLIND_RL_DMG * self.dmg_reward

    def _step_telefrags_falls_lava(self, rec):
        """The frame's damage book begins: telefrags, fall damage, lava and slime.
        Reads from the step's record: fall_dmg, fallers, n_seats, reward, seat_kind, state, state_before
        Hands on: damage_book
        Changes on the game: lava_t, stats, wet"""
        rec.damage_book = dict(
            dmg_taken=np.zeros(rec.n_seats, np.float32),
            dmg_enemy=np.zeros(rec.n_seats, np.float32),
            attacker=np.full(rec.n_seats, -1),
            kill_w={},
            kicked=False,
            by={},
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
        """The trigger: reloads, an empty gun switched, the fire-toggle cost, ammo used, blind rockets, which shots leave this
        frame (rockets and instant shots now, the others queued for the next), the shots, steps and landings heard, his belief's noise.
        Reads from the step's record: duck_at_start, fire, n_seats, reward, seat_ids, seat_kind, state, state_before, waiting
        Hands on: reward, shots_first_sub, shots_out, shots_weapon, target_duck, target_state
        Changes on the game: ammo, cool, fire_cd, fire_prev, fire_q, fire_w, lgd_fire, stats, weapon"""
        # fire: a shot leaves one frame after the command
        self.cool = np.maximum(0.0, self.cool - DT)
        self.fire_cd = np.maximum(0.0, self.fire_cd - DT)
        rec.shots_out, rec.shots_weapon = self.fire_q, self.fire_w
        ammo_ok = (self.ammo[rec.seat_ids, self.weapon] > 0) | (self.weapon == G)
        shoots = rec.fire & (self.cool <= 1e-4) & ammo_ok & self.has[rec.seat_ids, self.weapon]
        self.lgd_fire = rec.fire & (self.weapon == LG) & ammo_ok & self.has[rec.seat_ids, self.weapon] & (self.hp > 0)
        dry_seats = np.nonzero(rec.fire & (self.cool <= 1e-4) & ~ammo_ok & (self.script == 0) & (self.hp > 0))[0]
        if len(dry_seats):
            usable = self.has[dry_seats] & (self.ammo[dry_seats] > 0)
            usable[:, G] = True
            self.weapon[dry_seats] = AUTO_ORDER[usable[:, AUTO_ORDER].argmax(1)]
            self.cool[dry_seats] = np.maximum(self.cool[dry_seats], NOAMMO_WAIT + SWITCH)
            self.stats["auto_switch"] += len(dry_seats)
        self.cool = np.where(shoots, W_REFIRE[self.weapon], self.cool)
        self.fire_cd = np.where(shoots, W_REFIRE[self.weapon], self.fire_cd)
        if self.human_aim:                                  # nobody fires on the exact frame the reload ends
            slow_reload = shoots & (W_REFIRE[self.weapon] >= 0.4) & (self.script == 0)
            # (drawn as always: the stream is the same)
            jitter_s = np.minimum(self.rng.exponential(RELOAD_JITTER, rec.n_seats), RELOAD_JITTER_MAX).astype(np.float32)
            jitter_s = jitter_s * (np.asarray(self._sa("AIM3_RELOAD"), np.float64) * np.ones(rec.n_seats)).astype(np.float32)
            self.cool = self.cool + slow_reload * jitter_s
        if rec.waiting is not None:                                 # (RESPAWN_QL) a body waiting to respawn pays nothing for the trigger
            rec.reward -= FIRE_TOGGLE_COST * COST_FIRE_W * ((rec.fire != self.fire_prev) & ~rec.waiting)
        else:
            rec.reward -= FIRE_TOGGLE_COST * COST_FIRE_W * (rec.fire != self.fire_prev)
        self._ps("fire_toggle", rec.reward)
        self.fire_prev = rec.fire.copy()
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
            yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
            aim_dir = _stack(
                [np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1
            ).astype(np.float32)
            eye = self._eye(rec.state)
            if rec.shots_first_sub.any():                     # the eye and the yaw of the frame's first substep, the final pitch
                yaw_rad = np.where(rec.shots_first_sub, np.radians(rec.yaw_sub1), yaw_rad)
                aim_dir[rec.shots_first_sub] = _stack(
                    [np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1
                ).astype(np.float32)[rec.shots_first_sub]
                eye[rec.shots_first_sub] = self._eye(rec.state_sub1)[rec.shots_first_sub]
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

    def _shot_projectile(self, rec, shooter, wpn, network_seat, weapon_name, enemies, eye, aim_dir):
        """The shooter's projectile (wpn: rocket, plasma or grenade) leaves into his first free slot; with no slot free nothing
        leaves. A rocket starts at the muzzle of the first of the frame's three moves and explodes at once if it meets a body
        or a wall within its first stretch; plasma and grenades leave as the game launches them (_fire_launch). The shot is
        counted (network_seat: 1 for a seat a network plays). eye, aim_dir: every seat's eye and aim for the shots.
        Reads from the step's record: damage_book, state, state_before
        Changes on the game: ra, rage, rbase, rnew, rp, rrest, rv, rw, seat_wc, stats (and through _explode the damage book,
            the bodies hit, hp, armor)"""
        free_slots = np.nonzero(~self.ra[shooter])[0]
        if not len(free_slots):
            return
        proj_slot = free_slots[0]
        self.rp[shooter, proj_slot] = eye[shooter] + aim_dir[shooter] * 14.0
        self.rv[shooter, proj_slot] = aim_dir[shooter] * P_SPEED[wpn]
        self.rbase[shooter, proj_slot], self.rrest[shooter, proj_slot] = self.rp[shooter, proj_slot], False   # its trBase
        if wpn == RL:                                    # the velocity cut to whole units (SnapVector on trDelta)
            self.rv[shooter, proj_slot] = np.trunc(self.rv[shooter, proj_slot])
            # the muzzle at the first of the frame's three moves
            ahead_units, muzzle_height = (RL_AHEAD_PT, RL_EYE_PT)
            origin_first_move = rec.state_before[shooter, :3] + (rec.state[shooter, :3] - rec.state_before[shooter, :3]) / 3.0
            muzzle = np.trunc(
                origin_first_move
                + np.array([0.0, 0.0, muzzle_height - (VIEW_H - VIEW_H_DUCK) * float(self.duck[shooter])], np.float32)
                + aim_dir[shooter] * 14.0
            ).astype(np.float32)
            stretch_end = muzzle + aim_dir[shooter] * (ahead_units + DT * P_SPEED[wpn])
            stretch_trace = self.w.trace(muzzle, stretch_end, mask=self.sight)
            stretch_units = ahead_units + DT * P_SPEED[wpn]
            stop_pos = muzzle + aim_dir[shooter] * min(ahead_units, stretch_trace["fraction"] * stretch_units)
            # whom it can meet within its first stretch
            bodies_met = [
                enemy
                for enemy in enemies
                if bool(
                    self._seg_box(
                        muzzle[None],
                        stop_pos[None].astype(np.float32),
                        rec.state[enemy : enemy + 1, :3],
                        np.where(self.duck[enemy : enemy + 1], TOP_DUCK, TOP),
                    )[0]
                )
            ]
            if bodies_met or stretch_trace["fraction"] * stretch_units <= ahead_units:     # it meets something within its first stretch
                self.stats[weapon_name + "_shots"] += network_seat
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[shooter, WEAPONS.index(weapon_name), 0] += 1
                self.stats[weapon_name + "_shots_vis"] += network_seat * int(self.visible[shooter])
                body_hit = min(bodies_met, key=lambda enemy: float(_norm(rec.state[enemy, :3] - muzzle))) if bodies_met else None
                if bodies_met:      # the trace's end at the body it met
                    stop_pos = self._box_entry(
                        muzzle, stop_pos.astype(np.float32), rec.state[body_hit, :3], TOP_DUCK if self.duck[body_hit] else TOP
                    )
                self._explode(
                    shooter,
                    wpn,
                    stop_pos.astype(np.float32),
                    body_hit,
                    aim_dir[shooter] if bodies_met else None,
                    rec.state,
                    rec.damage_book,
                    back=aim_dir[shooter],
                )
                return
            # at this frame's end it is ahead_units beyond the muzzle: placed so that the flight (_step_projectiles, this
            # frame) ends there
            self.ra[shooter, proj_slot], self.rnew[shooter, proj_slot] = True, False
            self.rw[shooter, proj_slot], self.rage[shooter, proj_slot] = wpn, 0.0
            self.rp[shooter, proj_slot] = muzzle + aim_dir[shooter] * (ahead_units - DT * P_SPEED[wpn])
            self.rbase[shooter, proj_slot] = muzzle                  # its trBase: the muzzle
            self.stats[weapon_name + "_shots"] += network_seat
            if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                self.seat_wc[shooter, WEAPONS.index(weapon_name), 0] += 1
            self.stats[weapon_name + "_shots_vis"] += network_seat * int(self.visible[shooter])
            return
        if wpn == GL:                       # Quake lofts grenades a little (forward z + 0.2)
            lofted_dir = aim_dir[shooter].copy()
            lofted_dir[2] += 0.2
            self.rv[shooter, proj_slot] = lofted_dir / _norm(lofted_dir) * P_SPEED[wpn]
        # plasma and grenades as the game launches them
        self._fire_launch(shooter, proj_slot, wpn, eye[shooter], aim_dir[shooter], rec.state, rec.damage_book)
        self.stats[weapon_name + "_shots"] += network_seat
        if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
            self.seat_wc[shooter, WEAPONS.index(weapon_name), 0] += 1
        self.stats[weapon_name + "_shots_vis"] += network_seat * int(self.visible[shooter])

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
            center_dz, half_height = (-4.0, 20.0) if self.duck[enemy] else (4.0, 28.0)
            aim_point = rec.target_state[enemy, :3] + np.array([0, 0, center_dz], np.float32)
            to_target = aim_point - eye[shooter]
            dist_units = float(_norm(to_target)) + 1e-6
            if self.w.trace(eye[shooter], aim_point, mask=self.sight)["fraction"] < 0.999:
                continue
            flat_dist = math.hypot(to_target[0], to_target[1]) + 1e-6
            yaw_err_deg = math.degrees(((math.atan2(to_target[1], to_target[0]) - yaw_rad[shooter]) + math.pi) % (2 * math.pi) - math.pi)
            pitch_err_deg = math.degrees(-math.atan2(to_target[2], flat_dist) - pitch_rad[shooter])
            half_width_deg, half_height_deg = math.degrees(math.atan2(15.0, dist_units)), math.degrees(math.atan2(half_height, dist_units))
            hit_share = (_phi((half_width_deg - yaw_err_deg) / SG_SIGMA) - _phi((-half_width_deg - yaw_err_deg) / SG_SIGMA)) * (
                _phi((half_height_deg - pitch_err_deg) / SG_SIGMA) - _phi((-half_height_deg - pitch_err_deg) / SG_SIGMA)
            )
            pellets_hit = int(round(SG_PELLETS * min(1.0, max(0.0, hit_share))))
            if pellets_hit:
                self.stats[weapon_name + "_hits"] += network_seat * pellets_hit
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[shooter, WEAPONS.index(weapon_name), 1] += pellets_hit
                self._hit(shooter, enemy, wpn, W_DMG[wpn] * pellets_hit, aim_dir[shooter], rec.damage_book)

    def _shot_instant(self, rec, shooter, wpn, network_seat, weapon_name, enemies, eye, aim_dir):
        """The shooter's instant shot (rail, lightning, machine guns, gauntlet): a trace along the aim (a machine gun's bullet
        somewhere inside its cone) up to the weapon's range; the nearest enemy whose box is on the line takes it. The shot
        and the hit are counted (network_seat: 1 for a seat a network plays).
        Reads from the step's record: damage_book, target_duck, target_state
        Changes on the game: seat_wc, stats, the random stream (a machine gun's spread) (and through _hit the damage book,
            the bodies hit, hp, armor)"""
        range_units = W_RANGE[wpn]
        shot_dir = aim_dir[shooter]
        if MG_SPREAD > 0 and wpn in (MG, HMG):        # the bullet leaves somewhere inside the cone
            side_axis = np.cross(shot_dir, np.array([0.0, 0.0, 1.0], np.float32))
            side_axis = side_axis / (_norm(side_axis) + 1e-6)
            up_axis = np.cross(shot_dir, side_axis)
            spread_angle_rad = self.rng.random() * 2 * math.pi
            side_share, up_share = (
                math.cos(spread_angle_rad) * (2.0 * self.rng.random() - 1.0),
                math.sin(spread_angle_rad) * (2.0 * self.rng.random() - 1.0),
            )
            shot_dir = shot_dir + (side_axis * side_share + up_axis * up_share) * math.tan(math.radians(MG_SPREAD))
            shot_dir = (shot_dir / _norm(shot_dir)).astype(np.float32)
        ray_fraction = self.w.rays_each(eye[shooter:shooter + 1], shot_dir[None, None, :], range_units, mask=self.sight)[0, 0]
        end_pos = eye[shooter] + shot_dir * range_units * ray_fraction
        self.stats[weapon_name + "_shots"] += network_seat
        if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
            self.seat_wc[shooter, WEAPONS.index(weapon_name), 0] += 1
        self.stats[weapon_name + "_shots_vis"] += network_seat * int(self.visible[shooter])
        enemies_hit = [
            enemy
            for enemy in enemies
            if bool(
                self._seg_box(
                    eye[shooter : shooter + 1],
                    end_pos[None],
                    rec.target_state[enemy : enemy + 1, :3],
                    np.where(rec.target_duck[enemy : enemy + 1], TOP_DUCK, TOP),
                )[0]
            )
        ]
        if enemies_hit:                                     # the nearest player on the line takes the shot
            hit_enemy = min(enemies_hit, key=lambda enemy: float(_norm(rec.target_state[enemy, :3] - eye[shooter])))
            self.stats[weapon_name + "_hits"] += network_seat
            if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                self.seat_wc[shooter, WEAPONS.index(weapon_name), 1] += 1
            self._hit(shooter, hit_enemy, wpn, W_DMG[wpn], aim_dir[shooter], rec.damage_book)

    def _step_projectiles(self, rec):
        """The projectiles fly: direct hits, explosions on walls, grenades bounce and time out; the state read again after a
        knockback.
        Reads from the step's record: damage_book, state
        Hands on: state
        Changes on the game: ra, rage, rnew, rp, rv, state"""
        # projectiles fly: direct hits on the opponent, explosions on walls, grenades bounce and time out
        launched_now = self.rnew.copy()
        self.rnew[:] = False
        flying = np.nonzero(self.ra & ~launched_now)
        if len(flying[0]):
            self._fly_point(flying, rec.state, rec.damage_book)                    # as Quake 3's G_RunMissile
        if rec.damage_book["kicked"]:
            self.state = rec.state = self.w.state()                  # knockback changed velocities
