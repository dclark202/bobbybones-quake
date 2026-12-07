"""The inputs' groups (game/inputs_declared.py says what each input holds): one function a group, a method of the game (DuelEnv),
each taking the frame's record (game_inputs.Frame) and returning its block [seats, its inputs] in the declared order. observe()
calls them in the declarations' order. The groups made from the pros' data alone (the teacher's) are in inputs_teacher_only.py;
groups whose whole old block was one group keep their function where it was (game_targets: routes; game_weapons: dropped weapon;
game_senses: enemy stack, small items, dodge; game_inputs_belief: rocket aim; game_inputs: fight options, yellow armor timers,
where the brain expects the enemy, keys held and waits, ways)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)


class GameInputGroupsPart:
    """the inputs' groups, one function each"""

    # ---------------------------------------------------------------- his own body and hands
    def _in_self(self, F):
        own = _stack([self.hp / 200.0, self.armor / 200.0, np.minimum(self.cool, 1.5) / 1.5, self.pitch / 90.0,
                      (self.hp <= 0).astype(np.float32)], 1)
        focus = _clip(self.focus / FOCUS_SECS, -0.25, 1.0)[:, None]
        return np.concatenate([F.rot(F.vel) / 400.0, F.ground[:, None], own, (self.mv) / 30.0,
                               self.duck[:, None].astype(np.float32), focus], 1)

    def _in_walls(self, F):
        walls = self.walls[:, WALL_SEEN]                     # (all 16 rays feed his legs' inputs; his own inputs read the five ahead)
        if self.fov_sight:                                   # only what the eyes cover (see FOV_H, FOV_V)
            wa = _WALL_A[WALL_SEEN]
            fh, fv, _ = self.fov()
            see = (np.abs(wa)[None, :] <= fh[:, None]) & (np.abs(F.pit)[:, None] <= fv[:, None])
            walls = np.where(see, walls, UNSEEN).astype(np.float32)
        return walls

    def _in_floor(self, F):
        return F.floors

    def _in_weapons(self, F):
        return np.concatenate([_EYE_NW[self.weapon][:, OBS_W], self.has[:, OBS_W].astype(np.float32),
                               (self.ammo / AMMO_MAX)[:, OBS_W]], 1)

    def _in_own_hands(self, F):
        hand = np.concatenate([(self.key_last - np.array([1, 1, 0]))[:, :2].astype(np.float32),
                               (self.key_last[:, 2:3] == 1).astype(np.float32) - (self.key_last[:, 2:3] == 2).astype(np.float32),
                               (self.key_tok / KEY_BURST)[:, None],
                               (self.key_hold >= FINGER_HOLD[None, :]).astype(np.float32)], 1)
        mouse = np.concatenate([self.zoom.astype(np.float32)[:, None],
                                (self.mouse_hold >= MOUSE_HOLD[None, :]).astype(np.float32)], 1)
        pad = _stack([self.pad / (PAD_DEG / 2.0), (self.pad_lift > 0).astype(np.float32)], 1)
        return np.concatenate([hand, mouse, pad], 1).astype(np.float32)

    def _in_his_movement(self, F):
        vel, yaw = F.vel, F.yaw
        sp = np.hypot(vel[:, 0], vel[:, 1])
        moving = sp > 50.0
        dv = np.arctan2(vel[:, 1], vel[:, 0]) - yaw
        return _stack([_clip(sp / 400.0, 0, 3), np.sin(dv) * moving, np.cos(dv) * moving,
                       _clip((sp - self.sp_hist[:, 3]) / 100.0, -1, 1)], 1)

    # ---------------------------------------------------------------- the enemy
    def _in_enemy(self, F):
        pos, eye, fdir, rot, yaw, pit = F.pos, F.eye, F.fdir, F.rot, F.yaw, F.pit
        known, known_a, visible, seen_t, opp_vel = F.known, F.known_a, F.visible, F.seen_t, F.opp_vel
        # as he sees or last saw him
        rel = rot(known - pos) / 1000.0
        exact = visible.astype(np.float32)
        ovel = rot(opp_vel) / 400.0 * exact[:, None]
        to = known_a + np.array([0, 0, 4.0], np.float32) - eye
        hd = np.hypot(to[:, 0], to[:, 1]) + 1e-6
        ang_yaw = np.arctan2(to[:, 1], to[:, 0]) - yaw
        ang_pit = -np.arctan2(to[:, 2], hd) - pit
        known_a_hs = known_a
        ld5_ = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(ld5_ > 0):
            d5_ = (ld5_ * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT).astype(np.float32) * visible.astype(np.float32)
            air5_ = self._sm_e["air"]
            known_a_hs = (known_a + _stack([opp_vel[:, 0] * d5_, opp_vel[:, 1] * d5_,
                                            np.where(air5_, opp_vel[:, 2] * d5_ - 400.0 * d5_ * d5_, 0.0)], 1)).astype(np.float32)
            ja5_ = np.nonzero(visible & air5_ & (d5_ > 0))[0]
            if len(ja5_):
                top5_ = np.maximum(known_a_hs[ja5_, 2], known_a[ja5_, 2]) + 16.0
                fr5_ = self.w.rays(_stack([known_a_hs[ja5_, 0], known_a_hs[ja5_, 1], top5_], 1).astype(np.float32),
                                   np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
                known_a_hs[ja5_, 2] = np.where(fr5_ < 1.0, np.maximum(known_a_hs[ja5_, 2], top5_ - fr5_ * 1024.0 + 24.0), known_a_hs[ja5_, 2])
            to = known_a_hs + np.array([0, 0, 4.0], np.float32) - eye
            hd = np.hypot(to[:, 0], to[:, 1]) + 1e-6
            ang_yaw = np.arctan2(to[:, 1], to[:, 0]) - yaw
            ang_pit = -np.arctan2(to[:, 2], hd) - pit
        # reticle distance to the enemy, in degrees: coarse (+-15) and fine (+-2) readings, both axes
        ey = np.degrees((ang_yaw + np.pi) % (2 * np.pi) - np.pi)
        ep_ = np.degrees(ang_pit)
        on_target = self._seg_box(eye, eye + fdir.astype(np.float32) * 4000.0, known_a_hs,
                                  np.where(self._sm_e["duck"], TOP_DUCK, TOP)) & visible
        dist3 = _norm(known + np.array([0, 0, 4.0], np.float32) - eye, axis=1) + 1e-6
        size = np.degrees(np.arctan2(20.0, dist3)) / 10.0      # how big the target looks
        seen = np.concatenate([[exact], [np.exp(-seen_t)], rel.T, ovel.T, [np.sin(ang_yaw)], [np.cos(ang_yaw)],
                               [np.cos(ang_pit)], [np.sin(ang_pit)],
                               [_clip(ey / 15.0, -1, 1)], [_clip(ey / 2.0, -1, 1)],
                               [_clip(ep_ / 15.0, -1, 1)], [_clip(ep_ / 2.0, -1, 1)],
                               [on_target.astype(np.float32)], [_clip(size, 0, 1)]], 0).T * (seen_t < 5)[:, None]
        # while in view: weapon in hand, whether he faces this player; damage dealt to him this life
        v_ = visible.astype(np.float32)[:, None]
        oy = np.radians(self._sm_e["yaw"])                   # (SENSE_MINOR: as seen, a little off)
        back = np.arctan2(pos[:, 1] - self._sm_e["pos"][:, 1], pos[:, 0] - self._sm_e["pos"][:, 0]) - oy
        held = np.concatenate([_EYE_NW[self._sm_e["weapon"]][:, OBS_W] * v_, _stack([np.sin(back), np.cos(back)], 1) * v_,
                               np.minimum((self.dmg_life) / 200.0, 2.0)[:, None]], 1)
        held[:, -1:] = self._evd("dlife", held[:, -1:])     # (the damage: as old as his reaction time)
        # crouched, in the air
        body = _stack([self._sm_e["duck"].astype(np.float32) * visible, self._sm_e["air"].astype(np.float32) * visible], 1)
        # his velocity when last seen (within 5 s)
        self.last_vel = np.where(visible[:, None], opp_vel, self.last_vel).astype(np.float32)
        lv = rot(self.last_vel) / 400.0 * (seen_t < 5.0)[:, None]
        return np.concatenate([seen, held.astype(np.float32), body, lv], 1)

    def _in_enemy_shots(self, F):
        t = self.shot_t
        known = (t < 5.0).astype(np.float32)
        reload_ = _clip((W_REFIRE[self.shot_w] - t) / 1.5, 0.0, 1.0) * known
        shots = np.concatenate([(t < 0.06).astype(np.float32)[:, None], np.exp(-2.0 * t)[:, None],
                                (np.minimum(t, 3.0) / 3.0)[:, None], _EYE_NW[self.shot_w][:, OBS_W] * known[:, None],
                                reload_[:, None], (self.shot_seen & (t < 5.0)).astype(np.float32)[:, None]], 1)
        shots = self._evd("shots", shots)                   # (as old as his reaction time; the trail's point seen from where he is now)
        fade = np.exp(-4.0 * self.trail_t)
        on = (self.trail_t < 1.0).astype(np.float32)
        tw_ = self._evd("trail", np.concatenate([self.trail_p, fade[:, None], on[:, None]], 1).astype(np.float32))
        trail = np.concatenate([_clip(F.rot(tw_[:, :3] - F.eye) / 500.0, -4, 4) * tw_[:, 4:5], tw_[:, 3:4]], 1)
        return np.concatenate([shots, trail], 1).astype(np.float32)

    def _in_enemy_pain(self, F):
        heard = (self.pain_t < 1.5).astype(np.float32)
        pain = np.concatenate([_EYE4[self.pain_b] * heard[:, None], np.exp(-3.0 * self.pain_t)[:, None]], 1)
        return self._evd("pain", pain).astype(np.float32)

    def _in_hits(self, F):
        return self._evd("fb", self.fb)

    def _in_lead(self, F):
        """where a rocket or a plasma ball fired now would meet the enemy he sees"""
        yaw, pit, eye, known, opp_vel, visible = F.yaw, F.pit, F.eye, F.known, F.opp_vel, F.visible
        cs = LEAD_SPEED[self.weapon]
        on = visible & (cs > 0) & (self.hp > 0)
        c_ = np.maximum(cs, 1.0)
        r0 = known + np.array([0, 0, 4.0], np.float32) - eye
        air = self._sm_e["air"]
        ov_v = opp_vel
        ld_ = np.asarray(self._sa("AIM3_LEAD"), np.float64)
        if np.any(ld_ > 0):
            d_ = (ld_ * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT).astype(np.float32) * np.ones(self.n, np.float32)
            r0 = r0 + np.stack([opp_vel[:, 0] * d_, opp_vel[:, 1] * d_, np.where(air, opp_vel[:, 2] * d_, 0.0)], 1).astype(np.float32)
        ld5_ = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(ld5_ > 0):
            d5_ = (ld5_ * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT).astype(np.float32) * np.ones(self.n, np.float32)
            r0 = (r0 - _stack([np.zeros(self.n, np.float32), np.zeros(self.n, np.float32), np.where(air, 400.0 * d5_ * d5_, 0.0)], 1)).astype(np.float32)
            ov_v = _stack([opp_vel[:, 0], opp_vel[:, 1], np.where(air, opp_vel[:, 2] - 800.0 * d5_, opp_vel[:, 2])], 1).astype(np.float32)
        t = _norm(r0, axis=1) / c_
        for _ in range(3):                                   # the flight time and the enemy's place by then, each from the other
            t = np.minimum(t, 3.0)
            dz = np.where(air, ov_v[:, 2] * t - 400.0 * t * t, 0.0)
            m = r0 + _stack([ov_v[:, 0] * t, ov_v[:, 1] * t, dz], 1)
            t = _norm(m, axis=1) / c_
        t = np.minimum(t, 3.0)
        meet = eye + m
        top = np.maximum(meet[:, 2], known[:, 2]) + 16.0     # the floor under the meeting point: he does not fall through it
        st = _stack([meet[:, 0], meet[:, 1], top], 1).astype(np.float32)
        fr = self.w.rays(st, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        floor = top - fr * 1024.0
        meet[:, 2] = np.where(fr < 1.0, np.maximum(meet[:, 2], floor + 28.0), meet[:, 2])
        to = meet - eye
        hd = np.hypot(to[:, 0], to[:, 1]) + 1e-6
        ey = np.degrees((np.arctan2(to[:, 1], to[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
        ep = np.degrees(-np.arctan2(to[:, 2], hd) - pit)
        ef = np.degrees(-np.arctan2(floor + 2.0 - eye[:, 2], hd) - pit)
        ey, ep, ef = ey + self._a2_dang[:, 0], ep + self._a2_dang[:, 1], ef + self._a2_dang[:, 1]
        return _stack([_clip(ey / 30.0, -1, 1), _clip(ey / 2.0, -1, 1), _clip(ep / 15.0, -1, 1), _clip(ep / 2.0, -1, 1),
                       _clip(t / 1.5, 0, 2), np.where(fr < 1.0, _clip((ef - ep) / 15.0, 0, 1), 1.0)], 1) * on[:, None]

    def _in_grenade_arc(self, F):
        """with the grenade launcher in his hand: how far his view is from the one that lands a grenade where he believes the enemy is"""
        pos, yaw, pit, eye, known, seen_t, visible = F.pos, F.yaw, F.pit, F.eye, F.known, F.seen_t, F.visible
        out = np.zeros((len(pos), 6), np.float32)
        on = (self.weapon == GL) & (self.hp > 0) & (visible | (seen_t < GL_KNOWN))
        if on.any():
            to = known - np.array([0, 0, 20.0], np.float32) - eye       # (the floor at his feet, about)
            D = np.hypot(to[:, 0], to[:, 1]) + 1e-6
            v_, g_ = float(P_SPEED[GL]), 800.0
            disc = v_ ** 4 - g_ * (g_ * D * D + 2.0 * to[:, 2] * v_ * v_)
            reach = on & (disc >= 0.0)
            th = np.arctan2(v_ * v_ - np.sqrt(np.maximum(disc, 0.0)), g_ * D)   # the low arc; the game lofts a grenade by 0.2
            ey = np.degrees((np.arctan2(to[:, 1], to[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
            ep = np.degrees(-(th - 0.2 * np.cos(th)) - pit)
            tf = D / np.maximum(v_ * np.cos(th), 1.0)
            out[:] = _stack([_clip(ey / 30.0, -1, 1), _clip(ey / 2.0, -1, 1), _clip(ep / 15.0, -1, 1),
                             _clip(ep / 2.0, -1, 1), _clip(tf / 1.5, 0, 2), np.ones(len(pos))], 1) * reach[:, None]
        return out

    def _in_projectiles(self, F):
        """the enemy's nearest two he sees (F.rk), his own nearest two in view, and the ones beyond the nearest two (self._pm)"""
        n, pos, rot = F.n, F.pos, F.rot
        ar = np.arange(n)
        own = np.zeros((n, 18), np.float32)
        dist = np.where(self.ra, _norm(self.rp - pos[:, None, :], axis=2), 1e9)
        to_ = self.rp[:n] - self._ov_eye[:, None, :]
        dd_ = _norm(to_, axis=2) + 1e-6
        see_ = self.ra[:n] & (dd_ < PROJ_FAR) & ((to_ * self._ov_fdir[:, None, :]).sum(2) / dd_ > self.fov()[2][:n, None])
        ii_, kk_ = np.nonzero(see_)
        if len(ii_):
            cl_ = (self.w.lines(self._ov_eye[ii_], self.rp[ii_, kk_]) if self.sight is None else
                   self.w.lines(self._ov_eye[ii_], self.rp[ii_, kk_], mask=self.sight)) >= 0.999
            see_[ii_[~cl_], kk_[~cl_]] = False
        dist = np.where(see_, dist[:n], 1e9)
        order = np.argsort(dist, axis=1)[:, :2]
        for j in range(2):
            idx = order[:, j]
            ok = dist[ar, idx] < 1e8
            own[:, 9 * j:9 * j + 3] = _clip(rot(self.rp[ar, idx] - pos) / 1000.0, -3, 3) * ok[:, None]
            own[:, 9 * j + 3:9 * j + 6] = rot(self.rv[ar, idx]) / 1000.0 * ok[:, None]
            kind = self.rw[ar, idx]
            own[:, 9 * j + 6], own[:, 9 * j + 7], own[:, 9 * j + 8] = ok & (kind == RL), ok & (kind == GL), ok & (kind == PG)
        more = self._pm if getattr(self, "_pm", None) is not None else np.zeros((n, 9 * N_PROJ_MORE + 3 * (2 + N_PROJ_MORE)), np.float32)
        return np.concatenate([F.rk, own, more], 1).astype(np.float32)

    # ---------------------------------------------------------------- what he hears and remembers
    def _in_sounds(self, F):
        n, pos, rot = F.n, F.pos, F.rot
        fresh = self.snd_t < 5.0                             # how long ago and roughly where, per category; which pickup it was
        sw_ = self._evd("snd", np.concatenate([np.exp(-self.snd_t), self.snd_pos.reshape(n, 12),     # (seen from where he is now)
                                               _EYE4[self.snd_kind], fresh.astype(np.float32)], 1).astype(np.float32))
        fr_ = sw_[:, 20:24] > 0.5
        rel = _stack([rot(sw_[:, 4 + 3 * j:7 + 3 * j] - pos) / 1000.0 for j in range(4)], 1) * fr_[:, :, None]
        snd = np.concatenate([sw_[:, :4], rel.reshape(n, 12), sw_[:, 16:20] * fr_[:, :1]], 1)
        return np.concatenate([snd, np.exp(-self.resp_t)], 1).astype(np.float32)        # (and the item respawns heard)

    def _in_hearing(self, F):
        ear_ = self._evd("ear", _stack([(self.ear_t < 0.06).astype(np.float32), np.exp(-2.0 * self.ear_t),     # (from his view now)
                                       self.ear[:, 0], self.ear[:, 1], self.ear[:, 2], self.ear[:, 3], (self.ear_t < 3.0).astype(np.float32),
                                       ((self.ear_hum == RG) & (self.ear_t < 0.5)).astype(np.float32),
                                       ((self.ear_hum == LG) & (self.ear_t < 0.5)).astype(np.float32)], 1).astype(np.float32))
        rel_ = ear_[:, 2] - F.yaw
        return _stack([ear_[:, 0], ear_[:, 1], np.sin(rel_) * ear_[:, 6], np.cos(rel_) * ear_[:, 6], ear_[:, 3] * ear_[:, 6],
                       ear_[:, 4] * ear_[:, 6], ear_[:, 5] * ear_[:, 6], ear_[:, 7], ear_[:, 8]], 1).astype(np.float32)

    def _in_memory(self, F):
        n = self.n
        ar = np.arange(n)
        so = self._slot(F.opp)
        known = (self.it_t < 90.0).astype(np.float32)
        items = _stack([known[:, 0], np.minimum(self.it_t[:, 0] / 35.0, 2.0) * known[:, 0],
                        known[:, 1], np.minimum(self.it_t[:, 1] / 25.0, 2.0) * known[:, 1]], 1)
        el = self.e_life[ar, so]
        ek = (el < 90.0).astype(np.float32)
        eg_ = self.e_got[ar, so][:, MEM_COLS]                # (his own respawn's time: now)
        mem_ = self._evd("mem", np.concatenate([items, eg_, ek[:, None], (np.minimum(el / 30.0, 2.0) * ek)[:, None]], 1).astype(np.float32))
        k_ = items.shape[1] + eg_.shape[1]
        return np.concatenate([mem_[:, :k_], np.minimum(self.life_t / 30.0, 2.0)[:, None], mem_[:, k_:]], 1).astype(np.float32)

    # ---------------------------------------------------------------- the clock, the items, the map
    def _in_clock_and_score(self, F):
        n = self.n
        ar = np.arange(n)
        t = np.repeat(self.round_t, self.G)                  # (item timers are 25 s and 35 s; the score against the best of the others)
        best = self.frags_r[self.others].max(1)
        clock = _stack([np.minimum(t / 120.0, 2.0), np.sin(2 * np.pi * t / 25.0), np.cos(2 * np.pi * t / 25.0),
                        np.sin(2 * np.pi * t / 35.0), np.cos(2 * np.pi * t / 35.0), np.minimum(self.frags_r / 10.0, 2.0),
                        np.minimum(best / 10.0, 2.0),
                        _clip((self.frags_r - best) / 5.0, -2, 2)], 1)
        if GAME_ON and self.game.any():                      # a whole game or a late round: the clock is the share of the game played
            gm_ = self.game[ar // (self._others_arr().shape[1] + 1)] > 0     # (seconds / 120 held at 2 would stand still from 4:00 on)
            clock[:, 0] = np.where(gm_, t / GAME_LEN, clock[:, 0])
        cs_ = self._clock_seats()
        if cs_ is not None:                                  # a check: each seat on the clock and the score of its own training
            ct_, cg_ = cs_
            clock[:, 0] = np.where(cg_, ct_ / GAME_LEN, np.minimum(ct_ / 120.0, 2.0))
            clock[:, 1], clock[:, 2] = np.sin(2 * np.pi * ct_ / 25.0), np.cos(2 * np.pi * ct_ / 25.0)
            clock[:, 3], clock[:, 4] = np.sin(2 * np.pi * ct_ / 35.0), np.cos(2 * np.pi * ct_ / 35.0)
            if self.clock_score is not None:
                oth_ = self._others_arr()
                adj_ = np.asarray(self.clock_score, np.float32)
                assert adj_.shape == (n, oth_.shape[1] + 1), "clock_score: his own score and each other player's, a seat"
                own_ = self.frags_r + adj_[:, 0]
                best_ = (self.frags_r[oth_] + adj_[:, 1:]).max(1)
                clock[:, 5], clock[:, 6] = np.minimum(own_ / 10.0, 2.0), np.minimum(best_ / 10.0, 2.0)
                clock[:, 7] = _clip((own_ - best_) / 5.0, -2, 2)
        return clock

    def _in_items(self, F):
        return self._item_blocks(F, [(ids, 0) for ids in self.slot_items], SLOT_EXISTS)

    def _in_more_items(self, F):
        return self._item_blocks(F, self.xslots, (False,) * N_XITEMS)

    def _in_place(self, F):
        n, pos, rot = F.n, F.pos, F.rot
        where = (pos - self.lo) / np.maximum(self.hi - self.lo, 1.0) * 2.0 - 1.0     # where on the map
        tp = np.zeros((n, 11), np.float32)                   # nearest teleporter (entrance and exit) and jump pad
        if len(self.tele_in):
            k = _norm(self.tele_in[None] - pos[:, None], axis=2).argmin(1)
            tp[:, 0:3] = rot(self.tele_in[k] - pos) / 1000.0
            tp[:, 3:6] = rot(self.tele_out[k] - pos) / 1000.0
            tp[:, 6] = 1.0
        if len(self.pads):
            k = _norm(self.pads[None] - pos[:, None], axis=2).argmin(1)
            tp[:, 7:10] = rot(self.pads[k] - pos) / 1000.0
            tp[:, 10] = 1.0
        pd = np.zeros((n, 3), np.float32)                    # where the nearest jump pad sends him
        if len(self.pads):
            k = _norm(self.pads[None] - pos[:, None], axis=2).argmin(1)
            pd = _clip(rot(self.pad_dest[k] - pos) / 1000.0, -3, 3)
        sp = np.zeros((n, 12), np.float32)                   # the four nearest spawn points
        if len(self.spawns):
            d = _norm(self.spawns[None, :, :] - pos[:, None, :], axis=2)
            order = np.argsort(d, axis=1)[:, :4]
            for j in range(min(4, len(self.spawns))):
                sp[:, 3 * j:3 * j + 3] = _clip(rot(self.spawns[order[:, j]] - pos) / 1000.0, -3, 3)
        return np.concatenate([where, tp, pd, sp], 1).astype(np.float32)

    def _in_sight(self, F):
        n, eye, pos, c, si, yaw, pit = F.n, F.eye, F.pos, F.c, F.si, F.yaw, F.pit
        zf = np.where(self.zoom, ZOOM, 1.0)[:, None]         # a coarse picture along the view (zoomed: a smaller angle)
        gy, gp = yaw[:, None] + self.view_grid[None, :, 0] * zf, pit[:, None] + self.view_grid[None, :, 1] * zf
        vd = _stack([np.cos(gp) * np.cos(gy), np.cos(gp) * np.sin(gy), -np.sin(gp)], 2).astype(np.float32)
        view = self.w.rays_each(eye, vd, 2000.0, mask=self.sight)   # what he sees where he looks (a clip brush is not drawn)
        ud = self.up_dirs                                    # what is above
        udw = _stack([c[:, None] * ud[None, :, 0] - si[:, None] * ud[None, :, 1],
                      si[:, None] * ud[None, :, 0] + c[:, None] * ud[None, :, 1],
                      np.repeat(ud[None, :, 2], n, 0)], 2).astype(np.float32)
        above = self.w.rays_each(eye, udw, 512.0)
        if self.fov_sight:
            ae_ = getattr(self, "_ud_ang", None)             # (the frame budget, 2026-10-29: the fixed rays' angles made once)
            if ae_ is None or ae_[0] is not ud:
                ae_ = self._ud_ang = (ud, np.where(np.hypot(ud[:, 0], ud[:, 1]) > 1e-3, np.arctan2(ud[:, 1], ud[:, 0]), 0.0),
                                      np.arcsin(_clip(ud[:, 2], -1, 1)))
            az, el = ae_[1], ae_[2]
            fh, fv, _ = self.fov()
            see = (np.abs(az)[None, :] <= fh[:, None]) & (np.abs(el[None, :] + pit[:, None]) <= fv[:, None])
            above = np.where(see, above, UNSEEN).astype(np.float32)
        ld = self.long_dirs                                  # long level distances
        ldw = _stack([c[:, None] * ld[None, :, 0] - si[:, None] * ld[None, :, 1],
                      si[:, None] * ld[None, :, 0] + c[:, None] * ld[None, :, 1],
                      np.zeros((n, len(ld)), np.float32)], 2).astype(np.float32)
        far = self.w.rays_each(pos, ldw, 2000.0)
        if self.fov_sight:
            lq_ = getattr(self, "_ld_ang", None)
            if lq_ is None or lq_[0] is not ld:
                lq_ = self._ld_ang = (ld, np.arctan2(ld[:, 1], ld[:, 0]))
            la_ = lq_[1]
            see = (np.abs(la_)[None, :] <= fh[:, None]) & (np.abs(pit)[:, None] <= fv[:, None])
            far = np.where(see, far, UNSEEN).astype(np.float32)
        return np.concatenate([view, above, far], 1).astype(np.float32)

    def _in_hazards(self, F):
        """lava or slime at 8 bearings, 96 and then 224 units out"""
        n, pos, c, si = F.n, F.pos, F.c, F.si
        haz = np.zeros((n, 16), np.float32)
        ca_, sa_ = c[:, None] * _HAZ_COS[None], si[:, None] * _HAZ_SIN[None]     # (both radii: one call each, below)
        cb_, sb_ = si[:, None] * _HAZ_COS[None], c[:, None] * _HAZ_SIN[None]
        R_ = len(HAZ_DIST)
        sx = _stack([pos[:, 0:1] + (ca_ - sa_) * dist for dist in HAZ_DIST])     # (radii, players, 8)
        sy = _stack([pos[:, 1:2] + (cb_ + sb_) * dist for dist in HAZ_DIST])
        starts = _stack([sx, sy, np.broadcast_to(np.repeat(pos[:, 2:3], 8, 1), sx.shape)], 3).reshape(-1, 3).astype(np.float32)
        fr = self.w.rays(starts, np.array([[0, 0, -1.0]], np.float32), 1200.0).reshape(R_, n, 8)
        ez = pos[None, :, 2:3] - fr * 1200.0                 # the floor under that spot (a liquid's bottom: the ray goes through it)
        cc = self.w.contents_n(_stack([sx, sy, ez + 4.0], 3).reshape(-1, 3)).reshape(R_, n, 8)
        for r_ in range(R_):
            haz[:, 8 * r_:8 * r_ + 8] = ((cc[r_] & (C_LAVA | C_SLIME)) != 0) & (fr[r_] < 0.999)
        return haz

    def _in_map_reader(self, F):
        """what the map reader says about his cell and the enemy's (the enemy's: while seen or heard within 5 s)"""
        n = self.n
        out = np.zeros((n, 32), np.float32)
        if self.cell_table is not None:
            out[:, 0:16] = self.cell_table[self._cell(F.pos, np.ones(n, bool)).astype(np.int64)]
            out[:, 16:32] = self.cell_table[self._cell(F.known, F.seen_t < 5.0).astype(np.int64)] * (F.seen_t < 5.0)[:, None]
        return out

    # ---------------------------------------------------------------- his belief of the enemy (_v02_update keeps it; these read it)
    def _in_game_left_and_his_noise(self, F):
        n = self.n
        b = F.v02
        if self.v02_left is not None:
            left = np.broadcast_to(np.asarray(self.v02_left, np.float32), (n,))
        else:
            grp = b["grp"]
            len_ = np.where(self.kind == NORMAL, self.round_len, np.where(self.kind == MOVE, self.move_len, 15.0))
            len_ = len_ * self.round_fac
            if GAME_ON:                                      # (a whole game or a late round: the share of the game left)
                len_ = np.where(self.game > 0, GAME_LEN, len_)
            left = _clip(1.0 - self.round_t / np.maximum(len_, 1e-3), 0.0, 1.0)[grp]
            cs_ = self._clock_seats()
            if cs_ is not None:                              # (a check: his own clock; a whole-games network: the share of the game left)
                lg_ = len_[grp] if isinstance(len_, np.ndarray) else len_
                lg_ = np.where(cs_[1], GAME_LEN, lg_)
                if self.clock_len is not None:
                    cl_ = np.asarray(self.clock_len, np.float64)
                    lg_ = np.where(cl_ > 0, cl_, lg_)
                left = _clip(1.0 - cs_[0] / np.maximum(lg_, 1e-3), 0.0, 1.0)
        out = np.zeros((n, 3), np.float32)
        out[:, 0] = left
        out[:, 1] = b["loud"]
        out[:, 2] = b["by"] < 1.0
        return out

    def _in_his_place_on_the_map(self, F):
        n, pos = self.n, F.pos
        out = np.zeros((n, 9), np.float32)
        if len(self.v02_zs):                                 # his height among the map's standing places
            out[:, 0] = np.searchsorted(self.v02_zs, pos[:, 2] + 1.0) / float(len(self.v02_zs))
        else:
            out[:, 0] = _clip((pos[:, 2] - self.lo[2]) / max(1.0, float(self.hi[2] - self.lo[2])), 0.0, 1.0)
        if self.v02_cell is not None:                        # the pros' numbers for his cell
            size_, lo_, dims_, idx_, rows_ = self.v02_cell
            ci = np.floor(pos / size_).astype(np.int64) - lo_
            ok = ((ci >= 0) & (ci < dims_)).all(1)
            ci = _clip(ci, 0, dims_ - 1)
            out[:, 1:8] = rows_[np.where(ok, idx_[ci[:, 0], ci[:, 1], ci[:, 2]], 0)]
        if F.v02["see"] is not None:                         # the share of the pros' blind-shot places nearest him in clear line
            out[:, 8] = F.v02["see"].sum(1) / float(V02_SLOTS)
        return out

    def _in_what_he_knows_of_the_enemy(self, F):
        n, pos, rot = self.n, F.pos, F.rot
        b = F.v02
        ar, so, bel_ok, bt = np.arange(n), b["so"], b["bel_ok"], b["bt"]
        out = np.zeros((n, 18), np.float32)
        hw_ = self._evd("v02_h", np.concatenate([b["ht"][:, None], self.v02_hp[ar, so]], 1).astype(np.float32))   # pickups and
        out[:, 0] = np.minimum(hw_[:, 0], 20.0) / 20.0                                                           # weapons he noted
        out[:, 1:4] = _clip(rot(hw_[:, 1:4] - pos) / 1500.0, -2.0, 2.0) * (hw_[:, 0] < 90.0)[:, None]
        out[:, 4] = np.where(bel_ok, np.minimum(bt * 400.0, 3000.0) / 3000.0, 1.0)
        e_ = np.zeros((n, 9), np.float32)
        dm_ = getattr(self, "dmg_on", None)                  # (a group of more than two: the damage dealt to that player)
        e_[:, 0] = np.minimum((self.dmg_life if dm_ is None or dm_.shape[1] == 2 else dm_[ar, so]) / 200.0, 2.0)
        el = self.e_life[ar, so]
        cs_ = self._clock_seats()                            # (a check: his own clock)
        e_[:, 1] = np.minimum(np.minimum(el, self.round_t[b["grp"]] if cs_ is None else cs_[0]), 60.0) / 60.0
        e_[:, 2] = el < 90.0
        e_[:, 3:6] = np.minimum(self.v02_pk[ar, so], 2.0) / 2.0
        e_[:, 6:9] = self.e_got[ar, so][:, [2 + RL, 2 + RG, 2 + LG]]
        out[:, 5:14] = self._evd("v02_e", e_)
        out[:, 14] = bel_ok                                  # (the last four: the believed place; read by no first layer of 3.0c's)
        out[:, 15:18] = _clip(rot(b["bel"] - pos) / 1500.0, -2.0, 2.0) * bel_ok[:, None]
        return out

    def _in_since_he_took_each_item(self, F):
        n, pos = self.n, F.pos
        ar = np.arange(n)
        out = np.ones((n, V02_ITEMS), np.float32)
        took = F.v02["took"]
        if self.nI:
            d_it = _norm(self.item_pos[None, :, :] - pos[:, None, :], axis=2)
            for j_, (ids_, rank_) in enumerate(self.v02_slots):
                if len(ids_) > rank_:
                    dj_ = d_it[:, ids_]
                    near_ = dj_.argmin(1) if rank_ == 0 else np.argsort(dj_, axis=1)[:, rank_]
                    out[:, j_] = np.minimum(took[ar, ids_[near_]], 40.0) / 40.0
        return out

    def _v02_update(self, F):
        """his belief of the enemy brought up to this frame (the seen or heard of this frame reaches it as late as his reaction
        time), the look at the pros' blind-shot places nearest him, then its clocks run on. F.v02 holds what the belief's groups read,
        as it stood before the clocks ran on. Kept here, so a game server's plugin, which does not call step(), has them too."""
        n, pos, eye, known, opp = self.n, F.pos, F.eye, F.known, F.opp
        ar = np.arange(n)
        ar2 = ar[:, None]
        oth = self._others_arr()
        sl = self._slot(oth)
        grp = ar // (oth.shape[1] + 1)
        seen2, acq2, kn2 = self._v02_others()
        self.v02_q.append((seen2 <= 0.0, np.array(acq2, bool), np.array(kn2, np.float32), np.array(self._slot(opp), np.int64)))
        while len(self.v02_q) > self.react_frames + FOCUS_LOSS + 1:
            self.v02_q.pop(0)
        fresh, acq2, kn2, so = self.v02_q[0]
        if self.react_seat is not None:                      # (SEAT_DELAYS) each seat as late as its own delay
            pk_ = np.maximum(0, len(self.v02_q) - 1 - (self.react_seat + FOCUS_LOSS))
            fresh, acq2, kn2, so = (_hist_pick(self.v02_q, j_, pk_) for j_ in range(4))
        if fresh.any():
            self.v02_bt[ar2, sl] = np.where(fresh, 0.0, self.v02_bt[ar2, sl])
            hi_, hk_ = np.nonzero(fresh & ~acq2)             # ... heard only (running within HEAR): the rough place
            if len(hi_):
                self.v02_ht[hi_, sl[hi_, hk_]] = 0.0
                self.v02_hp[hi_, sl[hi_, hk_]] = kn2[hi_, hk_]
        bt = self.v02_bt[ar, so]
        bel_ok = bt < V02_KNOWN
        bel = (known + self.last_vel * np.minimum(bt, 1.0)[:, None]).astype(np.float32)     # (the extrapolation of the pre-fire rule)
        self.v02_bel, self.v02_bel_ok = bel, bel_ok          # (LEGS_LOOK: where his legs look; kept, changes nothing)
        self.v02_bt_now = bt                                 # (RULE_BLIND: how old his belief is, seconds)
        b = dict(so=so, grp=grp, bt=bt, bel=bel, bel_ok=bel_ok, ht=self.v02_ht[ar, so], loud=self.v02_loud, by=self.v02_by,
                 took=self.v02_took, see=None, order=None, dist=None)
        P = len(self.v02_pp)
        if P:                                                # the look at the pros' blind-shot places: every V02_SEE_EVERY frames a player
            S = min(V02_SLOTS, P)
            d_pl = _norm(self.v02_pp[None, :, :] - pos[:, None, :], axis=2)
            order = np.argsort(d_pl, axis=1)[:, :S]
            self.v02_tick += 1
            sel = np.nonzero((self.v02_tick + ar) % V02_SEE_EVERY == 0)[0]
            if len(sel):
                pi_ = order[sel]
                ends_ = (self.v02_pp[pi_].reshape(-1, 3) + np.array([0, 0, V02_SEE_LIFT], np.float32)).astype(np.float32)
                self.v02_see[sel[:, None], pi_] = self._v02_clear(np.repeat(eye[sel], S, axis=0).astype(np.float32), ends_).reshape(len(sel), S)
            b.update(see=self.v02_see[ar2, order], order=order, dist=d_pl[ar2, order])
        F.v02 = b
        self.v02_bt = np.minimum(self.v02_bt + DT, 99.0).astype(np.float32)     # its clocks
        self.v02_ht = np.minimum(self.v02_ht + DT, 99.0).astype(np.float32)
        self.v02_took = np.minimum(self.v02_took + DT, 99.0).astype(np.float32)
        self.v02_by = np.minimum(self.v02_by + DT, 99.0).astype(np.float32)
        self.v02_loud = (self.v02_loud * (1.0 - DT / V02_LOUD_T)).astype(np.float32)

    # ---------------------------------------------------------------- his goal
    def _in_intention(self, F):
        """the goal he chose: the way to it, its item's state, which goal, how long he has been on it"""
        pos, rot = F.pos, F.rot
        n = self.n
        out = np.zeros((n, 16), np.float32)
        R = self.route
        k = self.intent
        if R is not None:
            node = R.locate(pos)
            gi = self._trip_goal(k, node)
            alt = self._alt()
            for m_, X_ in alt:                               # (a jump run, or jumps open in games: the ways with those jumps)
                gi[m_] = self._trip_goal(k[m_], node[m_], X_, who=np.nonzero(m_)[0])
            valid = gi >= 0
            g = np.maximum(gi, 0)
            off = _norm(R.nodes[node] - pos, axis=1) / 320.0
            t = R.T[g, node]
            nx = R.walk[g, node]
            via_ = R.via[g, node]
            gp_ = R.goals[g]
            for m_, X_ in alt:
                t, nx, via_ = np.where(m_, X_.T[g, node], t), np.where(m_, X_.next[g, node], nx), np.where(m_[:, None], X_.via[g, node], via_)
                gp_ = np.where(m_[:, None], X_.goals[g], gp_)    # (RJ_RUN_P: a try's goal row is the landing)
            ok = valid & (t < 1e8)
            wp = np.where((nx >= 0)[:, None], R.nodes[np.maximum(nx, 0)], gp_)
            wp = np.where(((self.state[:len(node), 6] > 0.5) & ~np.isnan(via_[:, 0]))[:, None], via_, wp)   # a jump pad's plate, a teleporter's entrance
            out[:, 0] = np.minimum((t + off) / 10.0, 2.0) * ok
            out[:, 1:4] = _clip(rot(wp - pos) / 200.0, -1.0, 1.0) * ok[:, None]
            gq_ = np.minimum(g, len(self.route_item) - 1)    # (a holding place's row is no item's: see below)
            ri_ = getattr(self, "_ri_tab", None)             # (the frame budget, 2026-10-29: made once per map)
            if ri_ is None or ri_[0] is not self.route_item:
                ri_ = self._ri_tab = (self.route_item, np.array(self.route_item),
                                      np.array([self.item_def[i_][2] for i_ in self.route_item], np.float32))
            resp_ = ri_[2][gq_]
            bt_ = self.bel_t[np.arange(n), gq_]
            out[:, 4] = (bt_ >= resp_) * valid
            out[:, 5] = np.minimum(np.maximum(0.0, resp_ - bt_) / 30.0, 2.0) * valid
        out[k >= EN_INTENT, 4:6] = 0.0                      # (the enemy, a holding place: no item, nothing to be "up")
        oh_ = _EYE_INT[k]
        out[:, 6:12] = oh_[:, :6]
        out[:, 12] = np.minimum(self.intent_t / 10.0, 2.0)
        out[:, 13:15] = oh_[:, 6:8]                          # (the yellow armors)
        out[:, 15] = self.intent == EN_INTENT
        return out

    # ---------------------------------------------------------------- sight rays, close walls and cover; splash places
    def _in_sight_rays_close_walls_and_cover(self, F):
        """30 foveal and mid-field sight rays, 16 close wall rays all round (<= 256 units), 4 cover flags (would a step put him
        out of the enemy's line)"""
        n, eye, yaw, pit, c, si, known, visible = self.n, F.eye, F.yaw, F.pit, F.c, F.si, F.known, F.visible
        out = np.zeros((n, 50), np.float32)
        sg_ = float(SIGHT24_G)
        zf = np.where(self.zoom[:n], ZOOM, 1.0)[:, None]
        vg = self.view_grid_24h
        gy = yaw[:n, None] + vg[None, :, 0] * zf
        gp = pit[:n, None] + vg[None, :, 1] * zf
        vd30 = _stack([np.cos(gp) * np.cos(gy), np.cos(gp) * np.sin(gy), -np.sin(gp)], 2).astype(np.float32)
        out[:, :30] = self.w.rays_each(eye[:n].astype(np.float32), vd30, 3000.0, mask=self.sight) * sg_
        out[:, 30:46] = np.minimum(self.walls[:n] * 2.0, 1.0).astype(np.float32) * sg_
        k_m = self.kind[np.arange(n) // (self._others_arr().shape[1] + 1)]
        alone = k_m == MOVE
        vis_b = np.asarray(visible, bool)[:n]
        bsrc_, bok_ = self._bel_src("cover24", np.nonzero((~alone) & (self.hp[:n] > 0) & ~vis_b)[0])
        bel_ok = np.asarray(bok_ if bok_ is not None else np.zeros(n, bool), bool)[:n]
        bt_now = np.asarray(getattr(self, "v02_bt_now", np.full(n, 99.0, np.float32)), np.float32)[:n]
        has_ref = (~alone) & (self.hp[:n] > 0) & (vis_b | (bel_ok & (bt_now < 5.0)))
        idx = np.nonzero(has_ref)[0]
        if len(idx):
            bel_a = np.asarray(self.v02_bel if bsrc_ is None else bsrc_, np.float32)
            ref_pos = np.where(vis_b[idx, None], known[idx], bel_a[idx]).astype(np.float32)
            ref_eye = ref_pos + np.array([0.0, 0.0, VIEW_H], np.float32)
            e_i = eye[idx].astype(np.float32)
            out[idx, 46] = (1.0 - self._v02_clear(e_i, ref_eye).astype(np.float32)) * sg_
            ci, si_ = c[idx], si[idx]
            for col_i, w_i in ((47, 4), (48, 12), (49, 8)):
                wd = self.wall_dirs[w_i]
                dv = _stack([ci * wd[0] - si_ * wd[1], si_ * wd[0] + ci * wd[1],
                             np.zeros(len(idx), np.float32)], 1).astype(np.float32)
                d_step = np.minimum(72.0, np.maximum(0.0, self.walls[idx, w_i] * 512.0 - 18.0))
                step_eye = (e_i + dv * d_step[:, None]).astype(np.float32)
                out[idx, col_i] = (1.0 - self._v02_clear(step_eye, ref_eye).astype(np.float32)) * sg_
        return out

    def _in_splash_places(self, F):
        """where a rocket could splash an unseen believed enemy by a corner or a lip: made with the rocket aim (_in_rocket_aim)"""
        return self._raim_lip[:self.n]
