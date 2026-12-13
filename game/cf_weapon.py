"""(3.0f, S2; card 2a) What every weapon would have dealt: the shots the labels need, made once a (seat, weapon, frame) and shared by every
window that reads them, and the 1.5 s windows of the nine weapons. Methods of the game (DuelEnv), part of GameCounterfactualsPart.

The shot of weapon w on frame f leaves as a shot fired that frame would leave (the frame's first substep's yaw, the frame's end pitch,
the eye at the first substep: game_weapons._step_shots), its view turned by w's error less his error to the weapon in his hand
(cf_common._cf_cross). Instant shots are traced as the game traces them (_shot_line, then the enemy's box at the frame's start,
_seg_box; the gauntlet, the lightning gun and the others by their own reach); the machine guns' spread is worked out as the mean over
a fixed grid of the cone's draws (CONE: the game draws an angle around the shot and two shares, game_weapons._shot_instant); the
shotgun by the blast's own rule (sg_pellets_landing). Rockets, plasma and grenades are shells that deal nothing: launched as
_shot_projectile and _fire_launch launch them, flown as _fly_point flies them, frame by frame, to their end (also past the window's
end), and their burst worked out by the game's own burst code run on a copy that changes nothing (cf_common._Dry).

A window of weapon w opens on every frame t0: w ready as the game makes it ready (in his hand: its reload left; else the reload left
and the last shot's reload plus the switch, game_hand.py about 468), it fires on each frame his seen crosshair crosses w's point while
ready, each shot's reload the game's (the spread the game drew for the weapon in his hand, the mean for another: ANSWERS 11), up to his
ammo (a weapon he lacks: as loaded). Its value: cf_common.window_value."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from game_weapons import sg_pellets_landing  # noqa: E402
from game_weapons_proj import GameWeaponsProjPart  # noqa: E402
from cf_common import (NV, RLF, V_WEAPON, WINDOW, SHOT_RING, LABEL_RING, GHOST_MAX_S, JITTER_MEAN, _Dry,  # noqa: E402
                       window_value)

INSTANT_V = (RG, LG, MG, SG, HMG, G)
SHELL_V = (RL, PG, GL, RLF)
CLICK_W = (RL, RG, SG, GL)
BEAM_W = (LG, MG, HMG, PG)
_A = (np.arange(8) + 0.5) * (2.0 * np.pi / 8.0)              # the cone's grid: the angle around the shot ...
_S = (np.arange(4) + 0.5) / 4.0 * 2.0 - 1.0                  # ... and each share (2u - 1), at the middles of equal parts
CONE = np.array([(math.cos(a) * s1, math.sin(a) * s2) for a in _A for s1 in _S for s2 in _S], np.float64)   # [128, 2]


def shot_dirs(yaw_deg, pitch_deg):
    """the shot's direction from yaw and pitch degrees as game_weapons._step_shots makes it (float32)"""
    yaw_rad, pitch_rad = np.radians(yaw_deg), np.radians(pitch_deg)
    return _stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1).astype(np.float32)


class Ghosts:
    """the shells that deal nothing in flight (arrays a shell)"""
    KEYS = ("seat", "v", "f", "w", "rp", "rv", "rbase", "rest", "age")

    def __init__(self):
        self.seat = np.zeros(0, np.int64)
        self.v = np.zeros(0, np.int64)
        self.f = np.zeros(0, np.int64)
        self.w = np.zeros(0, np.int64)
        self.rp = np.zeros((0, 3), np.float32)
        self.rv = np.zeros((0, 3), np.float32)
        self.rbase = np.zeros((0, 3), np.float32)
        self.rest = np.zeros(0, bool)
        self.age = np.zeros(0, np.float32)

    def add(self, **kw):
        for k in self.KEYS:
            setattr(self, k, np.concatenate([getattr(self, k), np.asarray(kw[k], getattr(self, k).dtype)]))

    def keep(self, mask):
        for k in self.KEYS:
            setattr(self, k, getattr(self, k)[mask])


class GameCFWeaponPart:
    """the shots and 2a's windows (see the module's note)"""

    # ------------------------------------------------------------------ the shots
    def _cf_shot_view(self, rec):
        """every seat's shot view this frame: (eye [n, 3] float32, aim_dir [n, 3] float32, yaw degrees, pitch degrees) as
        game_weapons._step_shots makes them for a shot leaving at the frame's first substep"""
        n = self.n
        eye = self._eye(rec.state_sub1)[:n].astype(np.float32)
        yaw = np.asarray(rec.yaw_sub1)[:n]
        pitch = np.asarray(self.pitch)[:n]
        return eye, shot_dirs(yaw, pitch), yaw, pitch

    def _cf_shots_now(self, rec):
        """the shots every label needs this frame (2a's crossings; 2b's shot of the weapon in his hand on its ready frames and a beam's
        four frames): instant ones traced now, shells launched"""
        C, n = self.cf, self.n
        t, r = C.t, C.t % SHOT_RING
        enemy = self._cf_enemy
        s0 = self._cf_s0
        held = np.asarray(self.weapon[:n], np.int64)
        C.held1[r] = held
        rows = np.arange(n)
        # ---- 2b's frames: a click weapon that can fire now (the game's own test, game_weapons.py about 324-328: no switch this frame,
        # its reload over this frame, ammo, owned) with the fire finger free (game_keys._fingers: the hold counted on by one); a beam
        # with the fire finger free
        fire_hold = np.asarray(self.seat("FIRE_HOLD"), np.int64)[:n]
        free = (s0["mh"] + 1 >= fire_hold) if self.key_limits else np.ones(n, bool)
        switched = np.asarray(rec.switched, bool)[:n]
        ammo_ok = (C.ammo0[r][rows, held] > 0) | (held == G)
        can = ~switched & (np.maximum(np.float32(0.0), C.cool0[r] - DT) <= 1e-4) & ammo_ok & C.has0[r][rows, held]
        live = C.alive0[r] & C.on[r]
        C.click_ok[r] = live & np.isin(held, CLICK_W) & can & free
        C.beam_ok[r] = live & np.isin(held, BEAM_W) & free
        need = C.cross[r].copy()
        need[rows[C.click_ok[r]], held[C.click_ok[r]]] = True
        for k in range(4):                                   # the beam windows open on this frame and the three before it
            rk = (t - k) % SHOT_RING
            if C.fr_t[rk] == t - k:
                b = np.nonzero(C.beam_ok[rk])[0]
                need[b, C.held1[rk][b]] = True
        if C.test_held:                                      # (a test's: the shot of the weapon in his hand on every frame)
            need[rows, held] = True
        need &= C.alive0[r][:, None]
        C.need[r] = need
        if not need.any():
            return
        eye, aim_dir, yaw, pitch = self._cf_shot_view(rec)
        seat_idx, v_idx = np.nonzero(need)
        off = C.off[r][seat_idx, v_idx].astype(np.float64)
        zero = (off[:, 0] == 0.0) & (off[:, 1] == 0.0)
        dirs = np.where(zero[:, None], aim_dir[seat_idx], shot_dirs(yaw[seat_idx] + off[:, 0], pitch[seat_idx] + off[:, 1]))
        yaw_k = yaw[seat_idx] + off[:, 0]
        pitch_k = pitch[seat_idx] + off[:, 1]
        en = enemy[seat_idx]
        waiting = (np.asarray(self.rsp_wait)[en] > 0) if RESPAWN_QL else np.zeros(len(en), bool)
        e = np.zeros(len(seat_idx), np.float32)
        p = np.zeros(len(seat_idx), np.float32)
        box = np.asarray(rec.target_state)[en, :3]
        top = np.where(np.asarray(rec.target_duck)[en], TOP_DUCK, TOP)
        for rng_, vs in ((float(W_RANGE[RG]), (RG,)), (float(W_RANGE[LG]), (LG,)), (float(W_RANGE[G]), (G,))):
            q = np.nonzero(np.isin(v_idx, vs))[0]
            if len(q):
                end = self._shot_line(eye[seat_idx[q]], dirs[q], rng_)[1]
                hit = self._seg_box(eye[seat_idx[q]], end, box[q], top[q]) & ~waiting[q]
                p[q] = hit
                e[q] = W_DMG[v_idx[q]] * hit
        q = np.nonzero(np.isin(v_idx, (MG, HMG)))[0]
        if len(q):                                           # the machine guns: the mean over the cone's grid (no draw); the two share
            key = np.stack([seat_idx[q], np.round(off[q, 0], 9) * 0, off[q, 0], off[q, 1]], 1)   # a cone where their views are the same
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            qf = q[first]
            pq = (self._cf_cone(eye[seat_idx[qf]], dirs[qf], box[qf], top[qf]) * ~waiting[qf])[np.asarray(inv).ravel()]
            p[q] = pq
            e[q] = W_DMG[v_idx[q]] * pq
        for k in np.nonzero(v_idx == SG)[0]:                 # the shotgun: the blast's own rule (game_weapons._shot_pellets)
            if waiting[k]:
                continue
            s_, en_ = int(seat_idx[k]), int(en[k])
            center_dz, half_height = (-4.0, 20.0) if rec.target_duck[en_] else (4.0, 28.0)
            aim_point = rec.target_state[en_, :3] + np.array([0, 0, center_dz], np.float32)
            to_target = aim_point - eye[s_]
            dist_units = float(_norm(to_target)) + 1e-6
            if self.w.trace(eye[s_], aim_point, mask=self.sight)["fraction"] < 0.999:
                continue
            flat_dist = math.hypot(to_target[0], to_target[1]) + 1e-6
            yaw_rad, pitch_rad = math.radians(float(yaw_k[k])), math.radians(float(pitch_k[k]))
            yaw_err_deg = math.degrees(((math.atan2(to_target[1], to_target[0]) - yaw_rad) + math.pi) % (2 * math.pi) - math.pi)
            pitch_err_deg = math.degrees(-math.atan2(to_target[2], flat_dist) - pitch_rad)
            pellets_hit = sg_pellets_landing(dist_units, half_height, yaw_err_deg, pitch_err_deg)
            e[k] = W_DMG[SG] * pellets_hit
            p[k] = pellets_hit / float(SG_PELLETS)
        inst = np.isin(v_idx, INSTANT_V)
        C.shot_e[r][seat_idx[inst], v_idx[inst]] = e[inst]
        C.shot_p[r][seat_idx[inst], v_idx[inst]] = p[inst]
        C.shot_land[r][seat_idx[inst], v_idx[inst]] = t
        C.shot_done[r][seat_idx[inst], v_idx[inst]] = True
        sh = np.nonzero(~inst)[0]
        if len(sh):
            self._cf_launch(rec, seat_idx[sh], v_idx[sh], eye[seat_idx[sh]], dirs[sh])

    def _cf_cone(self, eye, dirs, box, top):
        """[k] the share of the machine gun's cone (CONE, the game's draw: game_weapons._shot_instant) whose bullet meets the box"""
        k = len(eye)
        d = dirs.astype(np.float32)
        side = np.cross(d, np.array([0.0, 0.0, 1.0], np.float32))
        side = side / (_norm(side, axis=1)[:, None] + 1e-6)
        up = np.cross(d, side)
        tan_ = math.tan(math.radians(MG_SPREAD))
        m = len(CONE)
        sd = (d[:, None, :] + (side[:, None, :] * CONE[None, :, 0, None] + up[:, None, :] * CONE[None, :, 1, None]) * tan_)
        sd = (sd / _norm(sd, axis=2)[..., None]).astype(np.float32).reshape(-1, 3)
        e_rep = np.repeat(eye, m, 0)
        # (the box's middle and eight corners each in a clear line from the eye: no wall cuts the cone before the box, and each bullet's
        # line is the box test alone; else every bullet's line is traced, _shot_line)
        lo = box + MINS
        hi = (box + MAXS).copy()
        hi[:, 2] = box[:, 2] + top
        sel = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], bool)
        pts = np.concatenate([np.where(sel[None], hi[:, None, :], lo[:, None, :]), (box + np.array([0, 0, 4.0], np.float32))[:, None, :]],
                             1).reshape(-1, 3).astype(np.float32)
        clear = (self.w.lines(np.repeat(eye, 9, 0), pts, mask=self.sight).reshape(k, 9) >= 0.999).all(1)
        end = (e_rep + sd * np.float32(W_RANGE[MG])).astype(np.float32)
        blocked = np.nonzero(~np.repeat(clear, m))[0]
        if len(blocked):
            end[blocked] = self._shot_line(e_rep[blocked], sd[blocked], float(W_RANGE[MG]))[1]
        hit = self._seg_box(e_rep, end, np.repeat(box, m, 0), np.repeat(top, m, 0)).reshape(k, m)
        return hit.mean(1).astype(np.float32)

    def _cf_burst(self, seat, wpn, ep, direct_on, hit_dir, s, back, f=-1, v=-1):
        """a shell that deals nothing bursts: the game's own burst code on a copy that changes nothing (cf_common._Dry) -> (the damage
        to his enemy, his own splash)"""
        en = int(self._cf_enemy[seat])
        far = float(P_RADIUS[wpn]) + 100.0                   # (a burst this far from both bodies reaches neither: the game's rule gives 0)
        if direct_on is None and float(_norm(np.asarray(ep, np.float32) - s[en, :3])) > far and float(
                _norm(np.asarray(ep, np.float32) - s[seat, :3])) > far:
            if self.cf.log is not None:
                self.cf.log.append((self.cf.t, int(seat), int(wpn), np.array(ep, np.float32), direct_on, 0.0, 0.0, int(f), int(v)))
            return 0.0, 0.0
        dry = self.__dict__.get("_cf_dry")
        if dry is None:
            dry = self._cf_dry = _Dry(self)
        n = len(s)
        st = dict(dmg_taken=np.zeros(n, np.float32), dmg_enemy=np.zeros(n, np.float32), dmg_self=np.zeros(n, np.float32),
                  lg_dealt=np.zeros(n, np.float32), attacker=np.full(n, -1), kill_w={}, kicked=False, by={}, killer=np.full(n, -1))
        GameWeaponsProjPart._explode(dry, int(seat), int(wpn), ep, direct_on, hit_dir, s, st, back=back)
        if self.cf.log is not None:                          # (a test's record of the bursts: tests/f30)
            self.cf.log.append((self.cf.t, int(seat), int(wpn), np.array(ep, np.float32), direct_on, float(st["dmg_enemy"][en]),
                                float(st["dmg_self"][seat]), int(f), int(v)))
        return float(st["dmg_enemy"][en]), float(st["dmg_self"][seat])

    def _cf_resolve(self, f, seat, v, e, s_):
        C = self.cf
        rf = f % SHOT_RING
        if C.fr_t[rf] != f:
            return
        C.shot_e[rf, seat, v], C.shot_s[rf, seat, v] = e, s_
        C.shot_p[rf, seat, v] = 1.0 if e > 0 else 0.0
        C.shot_land[rf, seat, v], C.shot_done[rf, seat, v] = C.t, True

    def _cf_launch(self, rec, seats, vs, eye, dirs):
        """shells that deal nothing leave as the game launches them: the rocket from the muzzle of the frame's first move, bursting at
        once on a wall or a body within its first stretch (game_weapons_proj._shot_projectile); plasma and grenades from the muzzle with
        their first flight (_fire_launch). The ones that fly are kept in the ghosts' arrays (cf.ghosts)"""
        C = self.cf
        t = C.t
        if C.ghosts is None:
            from cf_weapon import Ghosts
            C.ghosts = Ghosts()
        state, before = rec.state, rec.state_before
        mask_fly = PLAYER_MASK if self.sight is None else self.sight
        w_of = V_WEAPON[vs]
        for wpn in (RL, PG, GL):
            q = np.nonzero(w_of == wpn)[0]
            if not len(q):
                continue
            S, D, E = seats[q], dirs[q].astype(np.float32), eye[q]
            en = self._cf_enemy[S]
            en_top = np.where(np.asarray(self.duck)[en], TOP_DUCK, TOP)
            if wpn == RL:
                rv = np.trunc((D * P_SPEED[RL]).astype(np.float32))
                ofm = before[S, :3] + (state[S, :3] - before[S, :3]) / 3.0
                lift = np.where(np.asarray(self.duck)[S], np.float32(RL_EYE_PT - (VIEW_H - VIEW_H_DUCK)), np.float32(RL_EYE_PT))
                hv = np.zeros((len(S), 3), np.float32)
                hv[:, 2] = lift
                muzzle = np.trunc(ofm + hv + D * 14.0).astype(np.float32)
                stretch_units = RL_AHEAD_PT + DT * P_SPEED[RL]
                stretch_end = muzzle + D * stretch_units
                frac = self.w.lines(muzzle, stretch_end, mask=self.sight)
                run = np.minimum(RL_AHEAD_PT, frac.astype(np.float64) * stretch_units)
                stop = (muzzle + D * run.astype(np.float32)[:, None]).astype(np.float32)   # (the game: a Python float, taken as float32)
                met = self._seg_box(muzzle, stop, state[en, :3], en_top)
                now = met | (frac.astype(np.float64) * stretch_units <= RL_AHEAD_PT)
                for k in np.nonzero(now)[0]:
                    sp = stop[k]
                    if met[k]:
                        sp = self._box_entry(muzzle[k], stop[k].astype(np.float32), state[en[k], :3], TOP_DUCK if self.duck[en[k]] else TOP)
                    e_, s_ = self._cf_burst(S[k], RL, sp.astype(np.float32), int(en[k]) if met[k] else None, D[k] if met[k] else None,
                                            state, D[k], t, int(vs[q[k]]))
                    self._cf_resolve(t, int(S[k]), int(vs[q[k]]), e_, s_)
                fly = ~now
                rp = muzzle + D * (RL_AHEAD_PT - DT * P_SPEED[RL])
                C.ghosts.add(seat=S[fly], v=vs[q][fly], f=np.full(int(fly.sum()), t), w=np.full(int(fly.sum()), RL), rp=rp[fly],
                             rv=rv[fly], rbase=muzzle[fly], rest=np.zeros(int(fly.sum()), bool), age=np.zeros(int(fly.sum()), np.float32))
                continue
            if wpn == GL:
                lofted = D.copy()
                lofted[:, 2] += 0.2
                rv0 = (lofted / _norm(lofted, axis=1)[:, None] * P_SPEED[wpn]).astype(np.float32)
            else:
                rv0 = (D * P_SPEED[wpn]).astype(np.float32)
            g_ = 800.0 if wpn == GL else 0.0
            mz = np.trunc(E + D * FIRE_MZ).astype(np.float32)
            v0 = np.trunc(rv0).astype(np.float32)
            ta = FIRE_FLY - DT
            pa = (mz + v0 * ta).astype(np.float32)
            pa[:, 2] -= 0.5 * g_ * ta * ta
            fr = self.w.lines(mz, pa, mask=mask_fly)
            hp_ = (mz + (pa - mz) * fr[:, None]).astype(np.float32)
            met = self._seg_box(mz, hp_, state[en, :3], en_top)
            gone = met | ((fr < 1) & (wpn != GL))
            for k in np.nonzero(gone)[0]:
                ep = hp_[k]
                if met[k]:
                    ep = self._box_entry(mz[k], hp_[k], state[en[k], :3], TOP_DUCK if self.duck[en[k]] else TOP)
                dq = pa[k] - mz[k]
                dirq = (dq / max(1e-6, float(_norm(dq)))).astype(np.float32)
                e_, s_ = self._cf_burst(S[k], wpn, self._snap_towards(ep, mz[k]), int(en[k]) if met[k] else None,
                                        dirq if met[k] else None, state, None, t, int(vs[q[k]]))
                self._cf_resolve(t, int(S[k]), int(vs[q[k]]), e_, s_)
            fly = ~gone
            at_wall = (fr < 1) & fly                         # (a grenade at a wall within the first stretch leaves from the muzzle)
            rp = np.where(at_wall[:, None], mz, pa)
            rv = np.where(at_wall[:, None], v0, v0 - np.array([0.0, 0.0, g_ * ta], np.float32)).astype(np.float32)
            nf = int(fly.sum())
            C.ghosts.add(seat=S[fly], v=vs[q][fly], f=np.full(nf, t), w=np.full(nf, wpn), rp=rp[fly], rv=rv[fly], rbase=mz[fly],
                         rest=np.zeros(nf, bool), age=np.zeros(nf, np.float32))

    def _cf_fly(self, rec):
        """the shells that deal nothing fly one frame, as game_weapons_proj._fly_point flies the real ones (G_RunMissile, the impact,
        the bounce, the fuse), against the same state; a burst is the game's own burst code on the dry copy"""
        C = self.cf
        g = C.ghosts
        if g is None or not len(g.seat):
            return
        s = rec.state
        gravity = np.where(g.w == GL, 800.0, 0.0).astype(np.float32)
        gravity = np.where(g.rest, 0.0, gravity).astype(np.float32)
        vel_start = g.rv.copy()
        g.rv[:, 2] -= gravity * DT
        g.age += DT
        pos_start = g.rp.copy()
        pos_end = pos_start + vel_start * DT
        pos_end[:, 2] -= 0.5 * gravity * DT * DT
        frac = self.w.lines(pos_start, pos_end, mask=PLAYER_MASK if self.sight is None else self.sight)
        stop = (pos_start + (pos_end - pos_start) * frac[:, None]).astype(np.float32)
        fuse_s = np.where(g.w == GL, np.float32(P_FUSE[GL]), np.float32(0.0)).astype(np.float32)
        fuse_out = (fuse_s > 0) & (g.age >= fuse_s)
        hit_wall = frac < 1
        g.rp = stop
        en = self._cf_enemy[g.seat]
        top = np.where(np.asarray(self.duck)[en], TOP_DUCK, TOP)
        body = self._seg_box(pos_start, stop, s[en, :3], top)
        keep = np.ones(len(g.seat), bool)
        for k in np.nonzero(body | hit_wall | fuse_out)[0]:
            seat, wpn = int(g.seat[k]), int(g.w[k])
            travel = pos_end[k] - pos_start[k]
            travel_len = float(_norm(travel))
            travel_dir = (travel / travel_len).astype(np.float32) if travel_len > 1e-9 else np.array([0.0, 0.0, -1.0], np.float32)
            body_hit, end_pos = None, stop[k]
            if body[k]:
                body_hit, end_pos = int(en[k]), self._box_entry(pos_start[k], stop[k], s[en[k], :3], TOP_DUCK if self.duck[en[k]] else TOP)
            if body_hit is not None or (hit_wall[k] and wpn != GL):
                keep[k] = False
                end_pos = self._snap_towards(end_pos, g.rbase[k])
                e_, s_ = self._cf_burst(seat, wpn, end_pos, body_hit, travel_dir if body_hit is not None else None, s, None, int(g.f[k]),
                                        int(g.v[k]))
                self._cf_resolve(int(g.f[k]), seat, int(g.v[k]), e_, s_)
                continue
            if hit_wall[k]:                                  # G_BounceMissile (as _fly_point)
                wall_trace = self.w.trace(pos_start[k], pos_end[k], mask=self.sight)
                normal = np.asarray(wall_trace["normal"], np.float32)
                vel_at_hit = vel_start[k].copy()
                vel_at_hit[2] -= float(gravity[k]) * (math.floor(1000.0 * DT * (1.0 - float(frac[k])) + 1e-6) / 1000.0)
                vel_bounced = ((vel_at_hit - 2.0 * float(vel_at_hit @ normal) * normal) * GL_BOUNCE).astype(np.float32)
                if normal[2] > 0.2 and float(_norm(vel_bounced)) < 40.0:
                    g.rv[k] = 0.0
                    g.rest[k] = True
                    g.rp[k] = np.trunc(stop[k] + normal)
                else:
                    g.rv[k] = vel_bounced
                    g.rp[k] = stop[k] + normal
                g.rbase[k] = g.rp[k]
            if fuse_out[k]:                                  # G_ExplodeMissile
                keep[k] = False
                e_, s_ = self._cf_burst(seat, wpn, np.trunc(g.rp[k]).astype(np.float32), None, None, s, None, int(g.f[k]), int(g.v[k]))
                self._cf_resolve(int(g.f[k]), seat, int(g.v[k]), e_, s_)
        old = keep & (g.age >= GHOST_MAX_S)
        for k in np.nonzero(old)[0]:                         # flown out of every window's reach: it dealt nothing
            self._cf_resolve(int(g.f[k]), int(g.seat[k]), int(g.v[k]), 0.0, 0.0)
        g.keep(keep & ~old & (C.fr_t[g.f % SHOT_RING] == g.f))

    # ------------------------------------------------------------------ 2a's windows
    def _cf_cut(self, t0, seats, upto):
        """[len(seats)] the last frame damage counts on in a window from t0: the frame the enemy really died or the round ended (from
        t0 on, up to frame upto), else a big number"""
        C = self.cf
        frames = np.arange(t0, upto + 1)
        rf = frames % SHOT_RING
        hit = (C.en_died[rf][:, seats] | C.done[rf][:, seats]) & (C.fr_t[rf] == frames)[:, None]
        first = hit.argmax(0)
        return np.where(hit.any(0), frames[first], 1 << 60).astype(np.int64)

    def _cf_chain(self, t0, seats):
        """2a's windows from t0 for these seats, every shot variant: [len(seats), NV, WINDOW] bool, the frames each fires a shot"""
        C = self.cf
        r0 = t0 % SHOT_RING
        k = len(seats)
        held0 = C.held0[r0][seats]
        in_hand = held0[:, None] == V_WEAPON[None, :]
        cool0 = C.cool0[r0][seats][:, None]
        cool = np.where(in_hand, cool0, np.maximum(cool0, C.fcd0[r0][seats][:, None] + np.float32(SWITCH))).astype(np.float32)
        has = C.has0[r0][seats][:, V_WEAPON]
        ammo = C.ammo0[r0][seats][:, V_WEAPON]
        loaded = has & (ammo >= 1.0)
        ammo = np.where(loaded & (V_WEAPON[None, :] != G), ammo, np.inf)
        refire = W_REFIRE[V_WEAPON][None, :].astype(np.float32)
        slow_w = (W_REFIRE[V_WEAPON] >= 0.4)[None, :]
        reload_share = (np.asarray(self._sa("AIM3_RELOAD"), np.float64) * np.ones(self.n))[seats].astype(np.float32)
        fired = np.zeros((k, NV, WINDOW), bool)
        rf = (t0 + np.arange(WINDOW)) % SHOT_RING
        cross = C.cross[rf][:, seats]                        # [WINDOW, k, NV] (each gathered once)
        if not cross.any():
            return fired
        alive = C.alive0[rf][:, seats]
        stop_ev = C.me_died[rf][:, seats] | C.done[rf][:, seats] | C.en_died[rf][:, seats]
        jit, slow = C.jit[rf][:, seats], C.slow[rf][:, seats]
        mean_spread = np.float32(JITTER_MEAN) * reload_share[:, None]
        stopped = np.zeros(k, bool)
        dt = np.float32(DT)
        for j in range(WINDOW):
            cool = np.maximum(np.float32(0.0), cool - dt)
            can = cross[j] & (cool <= 1e-4) & (ammo > 0) & (alive[j] & ~stopped)[:, None]
            if can.any():
                fired[:, :, j] = can
                spread = np.where(in_hand, jit[j][:, None], mean_spread)
                spread = np.where(slow_w & slow[j][:, None], spread, np.float32(0.0)).astype(np.float32)
                cool = np.where(can, refire + spread, cool).astype(np.float32)
                ammo = ammo - can
            stopped |= stop_ev[j]
        return fired

    def _cf_events(self, t0, seats, fired):
        """the shots a window fires as events: (e, s, land, ok, resolved) each [len(seats) x NV, WINDOW]"""
        C = self.cf
        k = len(seats)
        rf = (t0 + np.arange(WINDOW)) % SHOT_RING
        S = seats[:, None, None]
        V = np.arange(NV)[None, :, None]
        R = rf[None, None, :]
        e = C.shot_e[R, S, V]
        s_ = C.shot_s[R, S, V]
        land = C.shot_land[R, S, V]
        done = C.shot_done[R, S, V]
        resolved = (~fired | done).reshape(k, -1).all(1)
        return (e.reshape(k * NV, WINDOW), s_.reshape(k * NV, WINDOW), land.reshape(k * NV, WINDOW), (fired & done).reshape(k * NV, WINDOW),
                resolved)

    def _cf_weapon_close(self):
        """2a: the windows that opened WINDOW - 1 frames ago close now (finished at once where every shot has landed, else kept until
        its shells burst); the waiting ones are looked at again"""
        C = self.cf
        t = C.t
        t0 = t - (WINDOW - 1)
        if t0 >= 0 and C.fr_t[t0 % SHOT_RING] == t0:
            seats = np.nonzero(C.on[t0 % SHOT_RING])[0]
            if len(seats):
                fired = self._cf_chain(t0, seats)
                none = ~fired.any((1, 2))                    # (windows that fire nothing: finished now, worth 0)
                if none.any():
                    z = np.zeros((int(none.sum()), NV, WINDOW), np.float32)
                    self._cf_weapon_finish(t0, seats[none], z, z, np.full(z.shape, -1, np.int64), np.zeros(z.shape, bool))
                if (~none).any():
                    C.pending_w.append((t0, seats[~none], fired[~none]))
        keep = []
        for t0, seats, fired in C.pending_w:
            if t - t0 >= SHOT_RING - 1:                      # (its frames are no longer kept: never finished)
                continue
            si, vi, ji = np.nonzero(fired)                   # (the shots fired: resolved when each has landed)
            todo = np.ones(len(seats), bool)
            if len(si):
                notyet = ~C.shot_done[(t0 + ji) % SHOT_RING, seats[si], vi]
                todo[:] = True
                if notyet.any() and t0 + WINDOW - 1 < t:     # (no shell landed since the last look: nothing to finish)
                    todo = ~np.isin(np.arange(len(seats)), si[notyet])
            if not todo.any():
                keep.append((t0, seats, fired))
                continue
            e, s_, land, ok, resolved = self._cf_events(t0, seats, fired)
            if resolved.any():
                self._cf_weapon_finish(t0, seats[resolved], e.reshape(len(seats), NV, WINDOW)[resolved],
                                       s_.reshape(len(seats), NV, WINDOW)[resolved], land.reshape(len(seats), NV, WINDOW)[resolved],
                                       ok.reshape(len(seats), NV, WINDOW)[resolved])
            if (~resolved).any():
                keep.append((t0, seats[~resolved], fired[~resolved]))
        C.pending_w = keep

    def _cf_weapon_finish(self, t0, seats, e, s_, land, ok):
        """2a's finished windows from t0 for these seats: cfw, cfw_real, cfw_rlv, cfw_ok"""
        C = self.cf
        k = len(seats)
        r0 = t0 % SHOT_RING
        li = t0 % LABEL_RING
        if C.lab_t[li] != t0:
            return
        upto = min(C.t, t0 + SHOT_RING - 2)
        cut = self._cf_cut(t0, seats, upto)
        hp0, ar0 = C.en_hp0[r0][seats], C.en_ar0[r0][seats]
        rep = lambda a: np.repeat(a, NV)                    # noqa: E731
        okf = ok.reshape(k * NV, WINDOW)
        some = np.nonzero(okf.any(1))[0]                    # (a window that fires nothing is worth 0: only the others are worked out)
        val = np.zeros(k * NV)
        if len(some):
            val[some] = window_value(e.reshape(k * NV, WINDOW)[some], s_.reshape(k * NV, WINDOW)[some], land.reshape(k * NV, WINDOW)[some],
                                     okf[some], rep(np.full(k, t0))[some], rep(hp0)[some], rep(ar0)[some], rep(cut)[some])[0]
        val = val.reshape(k, NV)
        out = val[:, :NW].copy()
        out[:, RL] = np.maximum(val[:, RL], val[:, RLF])
        C.cfw[li][seats] = out
        C.cfw_rlv[li][seats] = (val[:, RLF] > val[:, RL]).astype(np.int8)
        # what he really dealt in the same frames (every weapon; shells fired before t0 that land inside count, his own after do not)
        frames = t0 + np.arange(WINDOW)
        rf = frames % SHOT_RING
        good = C.fr_t[rf] == frames
        re = np.where(good[None, :], C.real_e[rf][:, seats].T, 0.0)
        rs = np.where(good[None, :], C.real_s[rf][:, seats].T, 0.0)
        some = np.nonzero(((re != 0) | (rs != 0)).any(1))[0]
        rv_ = np.zeros(k)
        if len(some):
            rv_[some] = window_value(re[some], rs[some], np.repeat(frames[None, :], len(some), 0), np.repeat(good[None, :], len(some), 0),
                                     np.full(len(some), t0), hp0[some], ar0[some], cut[some])[0]
        C.cfw_real[li][seats] = rv_
        C.cfw_ok[li][seats] = True
