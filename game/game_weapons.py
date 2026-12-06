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
        for hz in self.hurt_zones:                           # (into lava or a pit: gone)
            if hz[0] <= p1[0] <= hz[3] and hz[1] <= p1[1] <= hz[4] and p1[2] - 24.0 <= hz[5] + 8.0:
                return
        free = np.nonzero(self.drop_w[m] < 0)[0]
        j = int(free[0]) if len(free) else int(self.drop_t[m].argmin())
        self.drop_pos[m, j], self.drop_w[m, j], self.drop_t[m, j] = p1, w, DROP_LIFE
        for q_ in self._seats(m):
            self.drop_kn[q_, j] = self._death_seen(int(q_), int(v), int(killer))
        self.stats["drops"] += 1

    def _drops_step(self, reward):
        """the dropped weapons' time runs; a living player who touches one has it (see DROPS)"""
        live = self.drop_w >= 0
        self.drop_t = np.where(live, self.drop_t - DT, 0.0).astype(np.float32)
        self.drop_w[live & (self.drop_t <= 0)] = -1
        s = self.state
        for m, j in zip(*np.nonzero(self.drop_w >= 0)):
            q = self._seats(int(m))
            d = s[q, :3] - self.drop_pos[m, j][None, :]
            near = np.nonzero((np.hypot(d[:, 0], d[:, 1]) < 36) & (np.abs(d[:, 2]) < PICK_Z) & (self.hp[q] > 0))[0]
            if not len(near):
                continue
            i = int(q[near[np.hypot(d[near, 0], d[near, 1]).argmin()]])
            w = int(self.drop_w[m, j])
            had = bool(self.has[i, w])
            self.has[i, w] = True
            self.ammo[i, w] = min(AMMO_MAX[w], self.ammo[i, w] + DROP_AMMO[w])
            self.drop_w[m, j] = -1
            self.stats["pick_drop"] += 1
            self.stats["pick_drop_new"] += int(not had)
            self.stats["pick_wp"] += 1
            self.stats["pick_wpnew"] += int(not had)
            self._hear(0, np.array([i]), 3)
            if not self.first_wp[i]:
                self.first_wp[i] = True
                self.stats["first_wp"] += np.array([float(self.life_t[i]), 1.0])
            if BIG_PICK_SEQ:                                 # (v0.3.8) the big three a life by order
                b_ = (RL, LG, RG).index(int(w)) if int(w) in (RL, LG, RG) else -1
                if b_ >= 0:
                    p_ = self._big_seq(i, b_, had)
                    reward[i] += p_
                    self.r_long[i] += p_
                    if SMALL_ZERO and p_:                    # (SMALL_ZERO) the other loses as much
                        for o_ in self._mates(i):
                            reward[o_] -= p_
                            self.r_long[o_] -= p_
            elif BIG_PICK > 0:                               # (v0.3.1) the big three once a life, nothing else
                b_ = (RL, LG, RG).index(int(w)) if int(w) in (RL, LG, RG) else -1
                if b_ >= 0 and not self.big_got[i, b_] and not (BIG_ONCE and self.big_got[i].any()):
                    reward[i] += BIG_PICK
                    self.r_long[i] += BIG_PICK
                if b_ >= 0:
                    self.big_got[i, b_] = True
            elif not had:
                reward[i] += self.item_reward * 25.0 / 100.0             # as any weapon he did not have
                self.r_long[i] += self.item_reward * 25.0 / 100.0
            want_ = WEAPONS[w].upper()
            if want_ in INTENTS and self.intent[i] == INTENTS.index(want_) and not self.intent_done[i]:
                self.intent_done[i] = True                               # he has what he was going for
                self.intent_new[i] = True                            # (WEAPON_FREE) the choice ends: a new reading at once
                self.stats["intent_trips"][1] += 1
                self.stats["intent_reach"] += float(self.intent_t[i])

    def _drops(self, pos, eye, rot, fdir):
        """the inputs of N_DROP: the nearest weapon a dead player left that he can see: where (3), that there is one,
        whether it is a rocket launcher, a lightning gun or a railgun, and the share of its time it has left"""
        n = self.n
        out = np.zeros((n, N_DROP), np.float32)
        if not (self.drop_w >= 0).any():
            return out
        grp = np.arange(n) // (self._others_arr().shape[1] + 1)
        w = self.drop_w[grp]
        p = self.drop_pos[grp]
        tov = p - eye[:, None, :]
        dd = _norm(tov, axis=2) + 1e-6
        u = (tov / dd[:, :, None]).astype(np.float32)
        cand = (w >= 0) & ((u * fdir[:, None, :]).sum(2) > self.fov()[2][:n, None]) & (dd < 1500.0)
        sees = np.zeros(w.shape, bool)
        ci, cj = np.nonzero(cand)
        if len(ci):
            fr = self.w.rays_each(eye[ci].astype(np.float32), u[ci, cj][:, None, :], 1500.0, mask=self.sight)[:, 0]
            sees[ci, cj] = fr * 1500.0 >= dd[ci, cj] - 24
        dsee = np.where(sees, dd, 1e9)
        j = dsee.argmin(1)
        ar = np.arange(n)
        ok = dsee[ar, j] < 1e8
        wj = w[ar, j]
        out[:, 0:3] = _clip(rot(p[ar, j] - pos) / 1000.0, -3, 3) * ok[:, None]
        out[:, 3] = ok
        out[:, 4], out[:, 5], out[:, 6] = ok & (wj == RL), ok & (wj == LG), ok & (wj == RG)
        out[:, 7] = np.where(ok, self.drop_t[grp][ar, j] / DROP_LIFE, 0.0)
        out[:, 7] *= self.drop_kn[ar, j]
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
        if RDRILL:                                           # (RDRILL) the rail's counters are the games': a drill's frames are counted apart (stats["rdr_shot"])
            cnt = cnt & ~np.repeat(self.rdr_m, n // self.M)[:n]
        d_en = _norm(s[opp, :3] - s[:n, :3], axis=1)
        band = np.where(d_en < RAIL_FAR_LO, 0, np.where(d_en <= RAIL_FAR_HI, 1, 2))
        alive = self.hp[:n] > 0
        R[0] += int((cnt & alive).sum())
        sh_ = cnt & np.asarray(do_fire, bool)[:n] & (np.asarray(do_w)[:n] == RG)
        np.add.at(R, 1 + band[sh_], 1)
        hand_ = cnt & alive & (self.weapon[:n] == RG) & (self.hp[opp] > 0)
        np.add.at(R, 7 + band[hand_], 1)
        np.add.at(R, 10 + band[hand_ & np.asarray(self.visible, bool)[:n]], 1)
        rs_ = None
        for i_, v_ in st.get("rail", ()):
            d_ = float(_norm(s[i_, :3] - s[v_, :3]))
            if cnt[i_]:
                R[4 + (0 if d_ < RAIL_FAR_LO else 1 if d_ <= RAIL_FAR_HI else 2)] += 1
                if rs_ is not None and rs_[i_]:
                    b0_ = 0 if d_ < RAIL_FAR_LO else 1 if d_ <= RAIL_FAR_HI else 2
                    RS[8 + b0_] += 1
                    RS[11 + b0_] += int(self.hp[v_] <= 0)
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
        if True and wpn in KNOCK_QL_F:                  # (KNOCK_QL) per bullet, tick or pellet, as the game: int points, no floor
            kb1 = min(200, int(float(W_DMG[wpn]) * KNOCK_QL_F[wpn]))
            n_ = max(1, int(round(float(dmg) / float(W_DMG[wpn]))))
            kick_ = (1, np.asarray(kdir, np.float32) * (5.0 * kb1 * n_), 2 * kb1 if 2 * kb1 >= 50 else 0)
        else:
            kf = W_KNOCK[wpn]
            kick_ = (0, np.asarray(kdir, np.float32) * (1000.0 * kf * dmg / 200.0), int(min(200, dmg)))
        if True and getattr(self, "kn_hit", None) is not None and bool(np.any(kick_[1] != 0)):
            if int(v) not in self.kn_hit:                   # (KNOCK_NOW) his frame's end before the first kick: kept, and its numbers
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
        if True and wpn == LG and int(i) != int(v):     # (DODGE_IN) a lightning tick on him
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
        """player i did dmg to player v: booked per attacker (until 2026-10-08 a victim had one attacker per frame, the
        last to hit, who was paid for everything the victim took in it and for the frag); the frag is his whose hit
        took the health below zero"""
        k_ = (int(i), int(v))
        st["by"][k_] = st["by"].get(k_, 0.0) + float(dmg)
        if st["killer"][v] < 0:
            st["kill_w"][v] = wpn
            if self.hp[v] <= 0:
                st["killer"][v] = i

    def _fly_point(self, alive, s, st):
        """(MISSILE_POINT) the projectiles' frame as Quake 3's G_RunMissile, G_MissileImpact, G_BounceMissile and
        G_ExplodeMissile do it (see MISSILE_POINT): a point trace from where it is to where its trajectory puts it at the
        frame's end, then the impact, the bounce, the fuse"""
        owner, slot = alive
        wp = self.rw[owner, slot]
        grav = np.where(wp == GL, 800.0, 0.0).astype(np.float32)
        still = self.rrest[owner, slot]
        grav = np.where(still, 0.0, grav).astype(np.float32)       # TR_STATIONARY: a grenade at rest does not fall
        v0 = self.rv[owner, slot].copy()                           # the velocity at the frame's start
        self.rv[owner, slot, 2] -= grav * DT
        self.rage[owner, slot] += DT
        p0 = self.rp[owner, slot].copy()
        p1r = p0 + v0 * DT                                         # TR_LINEAR, or TR_GRAVITY's exact parabola
        p1r[:, 2] -= 0.5 * grav * DT * DT
        fr = self.w.lines(p0, p1r, mask=PLAYER_MASK if self.sight is None else self.sight)     # a point (mins, maxs 0)
        hitpt = (p0 + (p1r - p0) * fr[:, None]).astype(np.float32)
        fuse = np.array([P_FUSE[int(x)] for x in wp], np.float32)
        timeout = (fuse > 0) & (self.rage[owner, slot] >= fuse)
        wall = fr < 1
        self.rp[owner, slot] = hitpt
        for q in range(len(owner)):
            i, k, wq = owner[q], slot[q], int(wp[q])
            dq = p1r[q] - p0[q]
            dn = float(_norm(dq))
            dirq = (dq / dn).astype(np.float32) if dn > 1e-9 else np.array([0.0, 0.0, -1.0], np.float32)
            d_on, ep = None, hitpt[q]
            for v_ in (self._mates(int(i))):   # the first body on the way (the trace's end there,
                if bool(self._seg_box(p0[q:q + 1], hitpt[q:q + 1], s[v_:v_ + 1, :3],          # its box entered 1/8 short)
                                      np.where(self.duck[v_:v_ + 1], TOP_DUCK, TOP))[0]):
                    e_ = self._box_entry(p0[q], hitpt[q], s[v_, :3], TOP_DUCK if self.duck[v_] else TOP)
                    if d_on is None or _norm(e_ - p0[q]) < _norm(ep - p0[q]):
                        d_on, ep = int(v_), e_
            if d_on is not None or (wall[q] and wq != GL):         # G_MissileImpact: the blast at the end, cut toward trBase
                self.ra[i, k] = False
                ep = self._snap_towards(ep, self.rbase[i, k])
                self._explode(i, wq, ep, d_on, dirq if d_on is not None else None, s, st, back=None)
                continue
            if wall[q]:                                            # G_BounceMissile
                tr = self.w.trace(p0[q], p1r[q], mask=self.sight)
                nrm = np.asarray(tr["normal"], np.float32)
                vh = v0[q].copy()
                # the velocity at "the moment of the hit" as Quake Live takes it: the frame's start plus the part of
                # the frame NOT flown, in whole ms (weaponlab5's 37 bounces after a first one, each put in at the game's
                # place and velocity of the frame before: new place within 0.2 units and new velocity within 1 u/s in
                # all 37, mean 0.2; Quake 3's G_BounceMissile takes the part flown, which the record does not follow)
                vh[2] -= float(grav[q]) * (math.floor(1000.0 * DT * (1.0 - float(fr[q])) + 1e-6) / 1000.0)
                vq = ((vh - 2.0 * float(vh @ nrm) * nrm) * GL_BOUNCE).astype(np.float32)
                if nrm[2] > 0.2 and float(_norm(vq)) < 40.0:
                    self.rv[i, k] = 0.0                            # it lies one unit off the surface, cut to whole units
                    self.rrest[i, k] = True                        # (weaponlab5: at rest at -761.0, 513.0 over a floor at 512)
                    self.rp[i, k] = np.trunc(hitpt[q] + nrm)
                else:
                    self.rv[i, k] = vq                             # one unit off the surface; the rest of the frame is lost
                    self.rp[i, k] = hitpt[q] + nrm
                self.rbase[i, k] = self.rp[i, k]
            if timeout[q]:                                         # G_ExplodeMissile: where it is, SnapVector
                self.ra[i, k] = False
                self._explode(i, wq, np.trunc(self.rp[i, k]).astype(np.float32), None, None, s, st, back=None)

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
        """(2.2b, NEAR_MISS) player i's projectile (wpn) bursts at ep: for each enemy of his it deals nothing to (not in victims), alive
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
        back = the way it flew (RL_QL: the blast point is cut to whole units toward where it came from)"""
        if True and wpn == RL:
            return self._explode_ql(i, ep, direct_on, hit_dir, s, st, back)
        base = W_DMG[wpn]
        victims = []                                      # (player, health damage, knockback points, direction, direct)
        if direct_on is not None:
            victims.append((direct_on, base, base, hit_dir, True))
        for v in [i] + [int(x) for x in self.others[i]]:  # splash on everybody in the group (owner too)
            if v == direct_on:
                continue
            c = s[v, :3]
            e2 = ep.copy()                                # measured: splash acts SPLASH_NEAR units closer than
            h = c[:2] - ep[:2]                            # the plain box distance (horizontally toward the player)
            hl = float(_norm(h))
            if hl > 1e-3:
                e2[:2] += h / hl * min(SPLASH_NEAR, hl)
            hi_ = c + MAXS
            if self.duck[v]:
                hi_ = hi_.copy()
                hi_[2] = c[2] + TOP_DUCK
            near = _clip(e2, c + MINS, hi_)
            d = float(_norm(e2 - near))
            R = P_RADIUS[wpn]
            if d < R and (self.w.trace(ep, c, mask=self.sight)["fraction"] >= 0.999
                          or (True and any(self.w.trace(ep, c + np.array([ox_, oy_, 0.0], np.float32), mask=self.sight)["fraction"] >= 0.999
                                            for ox_, oy_ in ((15.0, 15.0), (15.0, -15.0), (-15.0, 15.0), (-15.0, -15.0))))):
                f_ = 1.0 - d / R
                kdir = c - e2
                kdir[2] += 24.0                           # as in Quake 3: splash pushes upward
                kn = float(_norm(kdir))
                kdir = kdir / kn if kn > 1e-3 else np.array([0, 0, 1.0], np.float32)
                victims.append((v, P_SPLASH[wpn] * f_, P_SPLASH[wpn] * f_, kdir, False))
        if NEAR_MISS:                                     # (2.2b) a burst that deals the enemy nothing, near him: the near miss's pay
            self._near_miss(i, wpn, ep, victims, s)
        if CONTEST:                                       # (2.2c) the burst into his ring (the contest pay's rung 2)
            self._cb_burst(i, wpn, ep, victims, s)
        for v, dmg, kpts, kdir, is_direct in victims:
            if RESPAWN_QL and self.rsp_wait[v] > 0:         # (RESPAWN_QL) a body waiting to respawn: the blast does nothing to it
                continue
            take = dmg * (SELF_FACTOR if v == i else 1.0)
            kf = W_KNOCK[wpn] if is_direct else (SPLASH_KNOCK_SELF if v == i else SPLASH_KNOCK)
            self.w.knockback(int(v), np.asarray(kdir, np.float32) * (1000.0 * kf * kpts / 200.0), int(min(200, kpts)))
            st["kicked"] = True
            took_s = self._damage(v, take)
            st["dmg_taken"][v] += took_s
            if v != i:
                st["dmg_enemy"][v] += took_s                 # (DMG_ENEMY_ONLY)
                st["attacker"][v] = i
                self._book(st, i, v, take, wpn)
                self.stats["dmg_h"] += float(take) * (self.script[i] == 0)
                self.stats["dmg_from_script"] += float(take) * (self.script[v] == 0 and self.script[i] != 0)
                self.stats["dmg"] += take
                self.stats[WEAPONS[wpn] + "_hits"] += int(self.script[i] == 0)
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[i, wpn, 1] += 1
                if is_direct and wpn == RL:
                    self.stats["direct"] += 1
            else:
                self.stats["self_dmg"] += take
                if st["attacker"][v] < 0:
                    st["attacker"][v] = v
                if self.hp[v] <= 0 and st["killer"][v] < 0:
                    st["killer"][v] = v

    def _explode_ql(self, i, ep, direct_on, hit_dir, s, st, back):
        """(RL_QL) a rocket of player i explodes at ep, as Quake 3's G_MissileImpact / G_RadiusDamage / G_Damage count it
        with Quake Live's numbers (plugins/rjlab.py, 2026-10-15)"""
        wpn = RL
        ep = np.asarray(ep, np.float64).copy()
        if back is not None:                              # SnapVectorTowards(endpos, the start): whole units, toward it
            t_ = np.trunc(ep)                             # (int) v, or (int) v + 1 where the start lies above it
            ep = np.where(np.asarray(back) >= 0, t_, t_ + 1.0)
        ep = ep.astype(np.float32)
        victims = []                                      # (player, damage points, push points, direction, direct)
        if direct_on is not None:                         # a direct hit: 100, pushed by 100 x 0.9 (W_KNOCK)
            victims.append((direct_on, float(W_DMG[wpn]), float(W_DMG[wpn] * W_KNOCK[wpn]), hit_dir, True))
        R = P_RADIUS[wpn]
        box_ = RL_BOX_PT
        for v in [i] + [int(x) for x in self.others[i]]:  # (RL_QL) splash on everybody in the group, the owner too
            if v == direct_on:
                continue
            c = s[v, :3]
            hi_ = c + MAXS + box_
            if self.duck[v]:
                hi_ = hi_.copy()
                hi_[2] = c[2] + TOP_DUCK + box_
            near = _clip(ep, c + MINS - box_, hi_)
            d = float(_norm(ep - near))
            if d < R and (self.w.trace(ep, c, mask=self.sight)["fraction"] >= 0.999
                          or (True and any(self.w.trace(ep, c + np.array([ox_, oy_, 0.0], np.float32), mask=self.sight)["fraction"] >= 0.999
                                            for ox_, oy_ in ((15.0, 15.0), (15.0, -15.0), (-15.0, 15.0), (-15.0, -15.0))))):
                f_ = 1.0 - d / R
                kdir = (c - ep).astype(np.float32)
                kdir[2] += 24.0
                kn = float(_norm(kdir))
                kdir = kdir / kn if kn > 1e-3 else np.array([0, 0, 1.0], np.float32)
                kp = int(RL_KNOCK_BASE * f_ * (RL_KNOCK_SELF if v == i else RL_KNOCK_OTHER))
                victims.append((v, float(int(P_SPLASH[wpn] * f_)), float(kp), kdir, False))
        if NEAR_MISS:                                     # (2.2b) the same for a rocket of RL_QL
            self._near_miss(i, wpn, ep, victims, s)
        if CONTEST:                                       # (2.2c) the same for a rocket of RL_QL
            self._cb_burst(i, wpn, ep, victims, s)
        for v, dmg, kpts, kdir, is_direct in victims:
            if RESPAWN_QL and self.rsp_wait[v] > 0:         # (RESPAWN_QL) a body waiting to respawn: the blast does nothing to it
                continue
            take = float(max(1, int(dmg * SELF_FACTOR) if v == i else int(dmg)))     # G_Damage: at least 1
            if kpts > 0:
                self.w.knockback(int(v), np.asarray(kdir, np.float32) * (5.0 * kpts), int(min(200, kpts)))
            st["kicked"] = True
            took_s = self._damage(v, take)
            st["dmg_taken"][v] += took_s
            if v != i:
                st["dmg_enemy"][v] += took_s                 # (DMG_ENEMY_ONLY)
                st["attacker"][v] = i
                self._book(st, i, v, take, wpn)
                self.stats["dmg_h"] += float(take) * (self.script[i] == 0)
                self.stats["dmg_from_script"] += float(take) * (self.script[v] == 0 and self.script[i] != 0)
                self.stats["dmg"] += take
                self.stats[WEAPONS[wpn] + "_hits"] += int(self.script[i] == 0)
                if self.seat_wc is not None:                  # (a check's readouts: shots and hits by seat and weapon)
                    self.seat_wc[i, wpn, 1] += 1
                if is_direct:
                    self.stats["direct"] += 1
            else:
                self.stats["self_dmg"] += take
                if st["attacker"][v] < 0:
                    st["attacker"][v] = v
                if self.hp[v] <= 0 and st["killer"][v] < 0:
                    st["killer"][v] = v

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

