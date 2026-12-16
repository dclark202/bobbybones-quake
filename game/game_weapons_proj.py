"""Projectiles, explosions, near misses, and blind rockets (from game_weapons)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameWeaponsProjPart:
    """projectile flight, launch, splash explosions, near misses, and blind rockets"""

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
                if is_direct:                                 # (3.0d-rr's readouts: a direct hit on the enemy, game/fight_readouts.py)
                    st.setdefault("direct", []).append((int(i), int(wpn)))
            else:
                self.stats["self_dmg"] += dmg_taken
                st["dmg_self"][seat] += took                  # (3.0e) his own splash: priced as the enemy's damage (game_pay)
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
                    st.setdefault("direct", []).append((int(i), int(wpn)))   # (3.0d-rr's readouts, game/fight_readouts.py)
            else:
                self.stats["self_dmg"] += dmg_taken
                st["dmg_self"][seat] += took                  # (3.0e) his own splash: priced as the enemy's damage (game_pay)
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
