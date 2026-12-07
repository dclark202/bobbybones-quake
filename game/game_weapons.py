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

    def _in_dropped_weapon(self, F):
        """the inputs of N_DROP: the nearest weapon a dead player left that he can see: where (3), that there is one,
        whether it is a rocket launcher, a lightning gun or a railgun, and the share of its time it has left"""
        pos, eye, rot, fdir = F.pos, F.eye, F.rot, F.fdir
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

    def _step_telefrags_falls_lava(self, rec):
        """The frame's damage book begins: telefrags, fall damage, lava and slime.
        Reads from the step's record: fall_dmg, fallers, n_seats, reward, seat_kind, state, state_before
        Hands on: damage_book
        Changes on the game: lava_t, stats, wet"""
        fall, fallers, n, pkind, prev = rec.fall_dmg, rec.fallers, rec.n_seats, rec.seat_kind, rec.state_before
        reward, s = rec.reward, rec.state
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

        self._ps("course", reward)
        rec.damage_book = st

    def _step_trigger(self, rec):
        """The trigger: reloads, an empty gun switched, the fire-toggle cost, ammo used, blind rockets, which shots leave this
        frame (rockets and instant shots now, the others queued for the next), the shots, steps and landings heard, his belief's noise.
        Reads from the step's record: duck_at_start, fire, n_seats, reward, seat_ids, seat_kind, state, state_before, waiting
        Hands on: reward, shots_first_sub, shots_out, shots_weapon, target_duck, target_state
        Changes on the game: ammo, cool, fire_cd, fire_prev, fire_q, fire_w, lgd_fire, stats, weapon"""
        ar, fire, hs_duck0, n, out_, pkind = rec.seat_ids, rec.fire, rec.duck_at_start, rec.n_seats, rec.waiting, rec.seat_kind
        prev, reward, s = rec.state_before, rec.reward, rec.state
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
            br_ = np.nonzero(use & (self.weapon == RL) & (self.script == 0) & (self.seen_t > 1.0) & (pkind != MOVE))[0]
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
        self.note_noise(shoot & (self.weapon != G), (prev[:, 6] > 0.5) != (s[:, 6] > 0.5),      # (his belief of the enemy: the same events, for the one who makes them)
                        (s[:, 6] > 0.5) & (np.hypot(s[:, 3], s[:, 4]) > _nn_spd) & ~self.duck)
        self.note_shots(np.nonzero(shoot & (self.weapon != G))[0])
        rec.target_duck, rec.shots_out, rec.shots_weapon, rec.shots_first_sub, rec.reward = dk_, do_fire, do_w, hs_now, reward
        rec.target_state = tg_

    def _step_shots(self, rec):
        """The shots that leave: projectiles launched (a rocket meeting something within its first stretch explodes at once),
        the shotgun's pellets, the instant traces (rail, lightning, machine guns, gauntlet) and their hits; then the knockback of
        the hit players.
        Reads from the step's record: damage_book, shots_first_sub, shots_out, shots_weapon, state, state_before, state_sub1,
            target_duck, target_state, yaw_sub1
        Hands on: state
        Changes on the game: kn_hit, ra, rage, rbase, rnew, rp, rrest, rv, rw, seat_wc, state, stats"""
        dk_, do_fire, do_w, hs_now = rec.target_duck, rec.shots_out, rec.shots_weapon, rec.shots_first_sub
        hs_s1, hs_yaw1, prev, s, st = rec.state_sub1, rec.yaw_sub1, rec.state_before, rec.state, rec.damage_book
        tg_ = rec.target_state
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
        rec.state = s

    def _step_projectiles(self, rec):
        """The projectiles fly: direct hits, explosions on walls, grenades bounce and time out; the state read again after a
        knockback.
        Reads from the step's record: damage_book, state
        Hands on: state
        Changes on the game: ra, rage, rnew, rp, rv, state"""
        s, st = rec.state, rec.damage_book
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
        rec.state = s

