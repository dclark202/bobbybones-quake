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
            ray_angles = _WALL_A[WALL_SEEN]
            half_width_rad, half_height_rad, _ = self.fov()
            in_fov = (np.abs(ray_angles)[None, :] <= half_width_rad[:, None]) & (np.abs(F.pitch)[:, None] <= half_height_rad[:, None])
            walls = np.where(in_fov, walls, UNSEEN).astype(np.float32)
        return walls

    def _in_floor(self, F):
        return F.floors

    def _in_weapons(self, F):
        return np.concatenate([_EYE_NW[self.weapon][:, OBS_W], self.has[:, OBS_W].astype(np.float32),
                               (self.ammo / AMMO_MAX)[:, OBS_W]], 1)

    def _in_own_hands(self, F):
        hand = np.concatenate([(self.key_last - np.array([1, 1, 0]))[:, :2].astype(np.float32),
                               (self.key_last[:, 2:3] == 1).astype(np.float32) - (self.key_last[:, 2:3] == 2).astype(np.float32),
                               (self.key_tok / self.seat("KEY_BURST").astype(np.float32))[:, None],     # (each seat's own budget)
                               (self.key_hold >= FINGER_HOLD[None, :]).astype(np.float32)], 1)
        mouse_holds = np.stack([self.seat("FIRE_HOLD"), np.full(self.n, ZOOM_HOLD, np.int64)], 1)    # (each seat's fire hold)
        mouse = np.concatenate([self.zoom.astype(np.float32)[:, None],
                                (self.mouse_hold >= mouse_holds).astype(np.float32)], 1)
        pad = _stack([self.pad / (self.seat("PAD_DEG") / 2.0).astype(np.float32), (self.pad_lift > 0).astype(np.float32)], 1)
        return np.concatenate([hand, mouse, pad], 1).astype(np.float32)

    def _in_his_movement(self, F):
        speed_ups = np.hypot(F.vel[:, 0], F.vel[:, 1])
        moving = speed_ups > 50.0
        move_angle_rad = np.arctan2(F.vel[:, 1], F.vel[:, 0]) - F.yaw
        return _stack(
            [
                _clip(speed_ups / 400.0, 0, 3),
                np.sin(move_angle_rad) * moving,
                np.cos(move_angle_rad) * moving,
                _clip((speed_ups - self.sp_hist[:, 3]) / 100.0, -1, 1),
            ],
            1,
        )

    # ---------------------------------------------------------------- the enemy
    def _in_enemy(self, F):
        # as he sees or last saw him
        enemy_rel = F.rot(F.known - F.pos) / 1000.0
        in_view = F.visible.astype(np.float32)
        enemy_vel_rel = F.rot(F.enemy_vel) / 400.0 * in_view[:, None]
        to_enemy = F.known_for_aim + np.array([0, 0, 4.0], np.float32) - F.eye
        flat_dist = np.hypot(to_enemy[:, 0], to_enemy[:, 1]) + 1e-6
        yaw_off_rad = np.arctan2(to_enemy[:, 1], to_enemy[:, 0]) - F.yaw
        pitch_off_rad = -np.arctan2(to_enemy[:, 2], flat_dist) - F.pitch
        hitscan_aim = F.known_for_aim
        lead_share = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(lead_share > 0):
            lead_s = (lead_share * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT).astype(
                np.float32
            ) * F.visible.astype(np.float32)
            in_air = self._enemy_as_seen["air"]
            hitscan_aim = (
                F.known_for_aim
                + _stack(
                    [
                        F.enemy_vel[:, 0] * lead_s,
                        F.enemy_vel[:, 1] * lead_s,
                        np.where(in_air, F.enemy_vel[:, 2] * lead_s - 400.0 * lead_s * lead_s, 0.0),
                    ],
                    1,
                )
            ).astype(np.float32)
            seats_in_air = np.nonzero(F.visible & in_air & (lead_s > 0))[0]
            if len(seats_in_air):
                ray_top_z = np.maximum(hitscan_aim[seats_in_air, 2], F.known_for_aim[seats_in_air, 2]) + 16.0
                floor_frac = self.w.rays(
                    _stack([hitscan_aim[seats_in_air, 0], hitscan_aim[seats_in_air, 1], ray_top_z], 1).astype(np.float32),
                    np.array([[0, 0, -1.0]], np.float32),
                    1024.0,
                    mask=self.sight,
                )[:, 0]
                hitscan_aim[seats_in_air, 2] = np.where(
                    floor_frac < 1.0,
                    np.maximum(hitscan_aim[seats_in_air, 2], ray_top_z - floor_frac * 1024.0 + 24.0),
                    hitscan_aim[seats_in_air, 2],
                )
            to_enemy = hitscan_aim + np.array([0, 0, 4.0], np.float32) - F.eye
            flat_dist = np.hypot(to_enemy[:, 0], to_enemy[:, 1]) + 1e-6
            yaw_off_rad = np.arctan2(to_enemy[:, 1], to_enemy[:, 0]) - F.yaw
            pitch_off_rad = -np.arctan2(to_enemy[:, 2], flat_dist) - F.pitch
        # reticle distance to the enemy, in degrees: coarse (+-15) and fine (+-2) readings, both axes
        yaw_off_deg = np.degrees((yaw_off_rad + np.pi) % (2 * np.pi) - np.pi)
        pitch_off_deg = np.degrees(pitch_off_rad)
        on_target = (
            self._seg_box(F.eye, F.eye + F.view_dir.astype(np.float32) * 4000.0, hitscan_aim, np.where(self._enemy_as_seen["duck"], TOP_DUCK, TOP))
            & F.visible
        )
        dist_units = _norm(F.known + np.array([0, 0, 4.0], np.float32) - F.eye, axis=1) + 1e-6
        size = np.degrees(np.arctan2(20.0, dist_units)) / 10.0      # how big the target looks
        as_seen = (
            np.concatenate(
                [
                    [in_view],
                    [np.exp(-F.since_seen)],
                    enemy_rel.T,
                    enemy_vel_rel.T,
                    [np.sin(yaw_off_rad)],
                    [np.cos(yaw_off_rad)],
                    [np.cos(pitch_off_rad)],
                    [np.sin(pitch_off_rad)],
                    [_clip(yaw_off_deg / 15.0, -1, 1)],
                    [_clip(yaw_off_deg / 2.0, -1, 1)],
                    [_clip(pitch_off_deg / 15.0, -1, 1)],
                    [_clip(pitch_off_deg / 2.0, -1, 1)],
                    [on_target.astype(np.float32)],
                    [_clip(size, 0, 1)],
                ],
                0,
            ).T
            * (F.since_seen < 5)[:, None]
        )
        # while in view: weapon in hand, whether he faces this player; damage dealt to him this life
        in_view_col = F.visible.astype(np.float32)[:, None]
        enemy_yaw_rad = np.radians(self._enemy_as_seen["yaw"])                   # (his facing as he sees it, a little off)
        facing_rad = np.arctan2(F.pos[:, 1] - self._enemy_as_seen["pos"][:, 1], F.pos[:, 0] - self._enemy_as_seen["pos"][:, 0]) - enemy_yaw_rad
        held = np.concatenate(
            [
                _EYE_NW[self._enemy_as_seen["weapon"]][:, OBS_W] * in_view_col,
                _stack([np.sin(facing_rad), np.cos(facing_rad)], 1) * in_view_col,
                np.minimum((self.dmg_life) / 200.0, 2.0)[:, None],
            ],
            1,
        )
        held[:, -1:] = self._evd("dlife", held[:, -1:])     # (the damage: as old as his reaction time)
        # crouched, in the air
        body = _stack([self._enemy_as_seen["duck"].astype(np.float32) * F.visible, self._enemy_as_seen["air"].astype(np.float32) * F.visible], 1)
        # his velocity when last seen (within 5 s)
        self.last_vel = np.where(F.visible[:, None], F.enemy_vel, self.last_vel).astype(np.float32)
        last_vel_rel = F.rot(self.last_vel) / 400.0 * (F.since_seen < 5.0)[:, None]
        return np.concatenate([as_seen, held.astype(np.float32), body, last_vel_rel], 1)

    def _in_enemy_shots(self, F):
        since_shot_s = self.shot_t
        recent = (since_shot_s < 5.0).astype(np.float32)
        reload_left = _clip((W_REFIRE[self.shot_w] - since_shot_s) / 1.5, 0.0, 1.0) * recent
        shots = np.concatenate(
            [
                (since_shot_s < 0.06).astype(np.float32)[:, None],
                np.exp(-2.0 * since_shot_s)[:, None],
                (np.minimum(since_shot_s, 3.0) / 3.0)[:, None],
                _EYE_NW[self.shot_w][:, OBS_W] * recent[:, None],
                reload_left[:, None],
                (self.shot_seen & (since_shot_s < 5.0)).astype(np.float32)[:, None],
            ],
            1,
        )
        shots = self._evd("shots", shots)                   # (as old as his reaction time; the trail's point seen from where he is now)
        fade = np.exp(-4.0 * self.trail_t)
        trail_on = (self.trail_t < 1.0).astype(np.float32)
        trail_delayed = self._evd("trail", np.concatenate([self.trail_p, fade[:, None], trail_on[:, None]], 1).astype(np.float32))
        trail = np.concatenate(
            [_clip(F.rot(trail_delayed[:, :3] - F.eye) / 500.0, -4, 4) * trail_delayed[:, 4:5], trail_delayed[:, 3:4]], 1
        )
        return np.concatenate([shots, trail], 1).astype(np.float32)

    def _in_enemy_pain(self, F):
        heard = (self.pain_t < 1.5).astype(np.float32)
        pain = np.concatenate([_EYE4[self.pain_b] * heard[:, None], np.exp(-3.0 * self.pain_t)[:, None]], 1)
        return self._evd("pain", pain).astype(np.float32)

    def _in_hits(self, F):
        return self._evd("fb", self.fb)

    def _in_lead(self, F):
        """where a rocket or a plasma ball fired now would meet the enemy he sees"""
        shot_speed = LEAD_SPEED[self.weapon]
        shown = F.visible & (shot_speed > 0) & (self.hp > 0)
        speed_ups = np.maximum(shot_speed, 1.0)
        to_enemy = F.known + np.array([0, 0, 4.0], np.float32) - F.eye
        in_air = self._enemy_as_seen["air"]
        enemy_vel_led = F.enemy_vel
        aim3_lead_share = np.asarray(self._sa("AIM3_LEAD"), np.float64)
        if np.any(aim3_lead_share > 0):
            aim3_lead_s = (
                aim3_lead_share * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT
            ).astype(np.float32) * np.ones(self.n, np.float32)
            to_enemy = to_enemy + np.stack(
                [F.enemy_vel[:, 0] * aim3_lead_s, F.enemy_vel[:, 1] * aim3_lead_s, np.where(in_air, F.enemy_vel[:, 2] * aim3_lead_s, 0.0)],
                1,
            ).astype(np.float32)
        aim5_lead_share = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(aim5_lead_share > 0):
            aim5_lead_s = (
                aim5_lead_share * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT
            ).astype(np.float32) * np.ones(self.n, np.float32)
            to_enemy = (
                to_enemy
                - _stack(
                    [np.zeros(self.n, np.float32), np.zeros(self.n, np.float32), np.where(in_air, 400.0 * aim5_lead_s * aim5_lead_s, 0.0)],
                    1,
                )
            ).astype(np.float32)
            enemy_vel_led = _stack(
                [F.enemy_vel[:, 0], F.enemy_vel[:, 1], np.where(in_air, F.enemy_vel[:, 2] - 800.0 * aim5_lead_s, F.enemy_vel[:, 2])], 1
            ).astype(np.float32)
        flight_s = _norm(to_enemy, axis=1) / speed_ups
        for _ in range(3):                                   # the flight time and the enemy's place by then, each from the other
            flight_s = np.minimum(flight_s, 3.0)
            drop_z = np.where(in_air, enemy_vel_led[:, 2] * flight_s - 400.0 * flight_s * flight_s, 0.0)
            meet_rel = to_enemy + _stack([enemy_vel_led[:, 0] * flight_s, enemy_vel_led[:, 1] * flight_s, drop_z], 1)
            flight_s = _norm(meet_rel, axis=1) / speed_ups
        flight_s = np.minimum(flight_s, 3.0)
        meet = F.eye + meet_rel
        ray_top_z = np.maximum(meet[:, 2], F.known[:, 2]) + 16.0     # the floor under the meeting point: he does not fall through it
        ray_start = _stack([meet[:, 0], meet[:, 1], ray_top_z], 1).astype(np.float32)
        floor_frac = self.w.rays(ray_start, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        floor_z = ray_top_z - floor_frac * 1024.0
        meet[:, 2] = np.where(floor_frac < 1.0, np.maximum(meet[:, 2], floor_z + 28.0), meet[:, 2])
        to_meet = meet - F.eye
        flat_dist = np.hypot(to_meet[:, 0], to_meet[:, 1]) + 1e-6
        yaw_off_deg = np.degrees((np.arctan2(to_meet[:, 1], to_meet[:, 0]) - F.yaw + np.pi) % (2 * np.pi) - np.pi)
        pitch_off_deg = np.degrees(-np.arctan2(to_meet[:, 2], flat_dist) - F.pitch)
        floor_pitch_deg = np.degrees(-np.arctan2(floor_z + 2.0 - F.eye[:, 2], flat_dist) - F.pitch)
        yaw_off_deg, pitch_off_deg, floor_pitch_deg = (
            yaw_off_deg + self._aim_vs_world_deg[:, 0],
            pitch_off_deg + self._aim_vs_world_deg[:, 1],
            floor_pitch_deg + self._aim_vs_world_deg[:, 1],
        )
        return (
            _stack(
                [
                    _clip(yaw_off_deg / 30.0, -1, 1),
                    _clip(yaw_off_deg / 2.0, -1, 1),
                    _clip(pitch_off_deg / 15.0, -1, 1),
                    _clip(pitch_off_deg / 2.0, -1, 1),
                    _clip(flight_s / 1.5, 0, 2),
                    np.where(floor_frac < 1.0, _clip((floor_pitch_deg - pitch_off_deg) / 15.0, 0, 1), 1.0),
                ],
                1,
            )
            * shown[:, None]
        )

    def _in_grenade_arc(self, F):
        """with the grenade launcher in his hand: how far his view is from the one that lands a grenade where he believes the enemy is"""
        out = np.zeros((len(F.pos), 6), np.float32)
        on = (self.weapon == GL) & (self.hp > 0) & (F.visible | (F.since_seen < GL_KNOWN))
        if on.any():
            to_target = F.known - np.array([0, 0, 20.0], np.float32) - F.eye       # (the floor at his feet, about)
            flat_dist = np.hypot(to_target[:, 0], to_target[:, 1]) + 1e-6
            speed_ups, gravity = float(P_SPEED[GL]), 800.0
            discriminant = speed_ups ** 4 - gravity * (gravity * flat_dist * flat_dist + 2.0 * to_target[:, 2] * speed_ups * speed_ups)
            reach = on & (discriminant >= 0.0)
            # the low arc; the game lofts a grenade by 0.2
            elev_rad = np.arctan2(speed_ups * speed_ups - np.sqrt(np.maximum(discriminant, 0.0)), gravity * flat_dist)
            yaw_off_deg = np.degrees((np.arctan2(to_target[:, 1], to_target[:, 0]) - F.yaw + np.pi) % (2 * np.pi) - np.pi)
            pitch_off_deg = np.degrees(-(elev_rad - 0.2 * np.cos(elev_rad)) - F.pitch)
            flight_s = flat_dist / np.maximum(speed_ups * np.cos(elev_rad), 1.0)
            out[:] = (
                _stack(
                    [
                        _clip(yaw_off_deg / 30.0, -1, 1),
                        _clip(yaw_off_deg / 2.0, -1, 1),
                        _clip(pitch_off_deg / 15.0, -1, 1),
                        _clip(pitch_off_deg / 2.0, -1, 1),
                        _clip(flight_s / 1.5, 0, 2),
                        np.ones(len(F.pos)),
                    ],
                    1,
                )
                * reach[:, None]
            )
        return out

    def _in_projectiles(self, F):
        """the enemy's nearest two he sees (F.near_projectiles), his own nearest two in view, and the ones beyond the nearest
        two (self._projectiles_beyond_two)"""
        rows = np.arange(F.seats)
        own = np.zeros((F.seats, 18), np.float32)
        dist = np.where(self.ra, _norm(self.rp - F.pos[:, None, :], axis=2), 1e9)
        to_proj = self.rp[:F.seats] - self._own_eye[:, None, :]
        proj_dist = _norm(to_proj, axis=2) + 1e-6
        in_view = (
            self.ra[: F.seats]
            & (proj_dist < PROJ_FAR)
            & ((to_proj * self._own_view_dir[:, None, :]).sum(2) / proj_dist > self.fov()[2][: F.seats, None])
        )
        seen_seat, seen_proj = np.nonzero(in_view)
        if len(seen_seat):
            clear = (
                self.w.lines(self._own_eye[seen_seat], self.rp[seen_seat, seen_proj])
                if self.sight is None
                else self.w.lines(self._own_eye[seen_seat], self.rp[seen_seat, seen_proj], mask=self.sight)
            ) >= 0.999
            in_view[seen_seat[~clear], seen_proj[~clear]] = False
        dist = np.where(in_view, dist[:F.seats], 1e9)
        order = np.argsort(dist, axis=1)[:, :2]
        for j in range(2):
            proj = order[:, j]
            found = dist[rows, proj] < 1e8
            own[:, 9 * j:9 * j + 3] = _clip(F.rot(self.rp[rows, proj] - F.pos) / 1000.0, -3, 3) * found[:, None]
            own[:, 9 * j + 3:9 * j + 6] = F.rot(self.rv[rows, proj]) / 1000.0 * found[:, None]
            kind = self.rw[rows, proj]
            own[:, 9 * j + 6], own[:, 9 * j + 7], own[:, 9 * j + 8] = found & (kind == RL), found & (kind == GL), found & (kind == PG)
        more = (
            self._projectiles_beyond_two if getattr(self, "_projectiles_beyond_two", None) is not None else np.zeros((F.seats, 9 * N_PROJ_MORE + 3 * (2 + N_PROJ_MORE)), np.float32)
        )
        return np.concatenate([F.near_projectiles, own, more], 1).astype(np.float32)

    # ---------------------------------------------------------------- what he hears and remembers
    def _in_sounds(self, F):
        fresh = self.snd_t < 5.0                             # how long ago and roughly where, per category; which pickup it was
        heard_delayed = self._evd(
            "snd",
            np.concatenate(
                [
                    np.exp(-self.snd_t),
                    self.snd_pos.reshape(F.seats, 12),
                    _EYE4[self.snd_kind],
                    fresh.astype(np.float32),
                ],
                1,
            ).astype(np.float32),
        )
        fresh_delayed = heard_delayed[:, 20:24] > 0.5      # (the places seen from where he is now)
        rel = _stack([F.rot(heard_delayed[:, 4 + 3 * j:7 + 3 * j] - F.pos) / 1000.0 for j in range(4)], 1) * fresh_delayed[:, :, None]
        snd = np.concatenate([heard_delayed[:, :4], rel.reshape(F.seats, 12), heard_delayed[:, 16:20] * fresh_delayed[:, :1]], 1)
        return np.concatenate([snd, np.exp(-self.resp_t)], 1).astype(np.float32)        # (and the item respawns heard)

    def _in_hearing(self, F):
        ear_delayed = self._evd(                             # (as old as his reaction time; the direction from his view now)
            "ear",
            _stack(
                [
                    (self.ear_t < 0.06).astype(np.float32),
                    np.exp(-2.0 * self.ear_t),
                    self.ear[:, 0],
                    self.ear[:, 1],
                    self.ear[:, 2],
                    self.ear[:, 3],
                    (self.ear_t < 3.0).astype(np.float32),
                    ((self.ear_hum == RG) & (self.ear_t < 0.5)).astype(np.float32),
                    ((self.ear_hum == LG) & (self.ear_t < 0.5)).astype(np.float32),
                ],
                1,
            ).astype(np.float32),
        )
        rel_yaw_rad = ear_delayed[:, 2] - F.yaw
        trend_delayed = self._evd("ear_trend", (self.ear_trend * (self.ear_t < 3.0)).astype(np.float32))   # (HEAR_TREND: 'trend known')
        return _stack(
            [
                ear_delayed[:, 0],
                ear_delayed[:, 1],
                np.sin(rel_yaw_rad) * ear_delayed[:, 6],
                np.cos(rel_yaw_rad) * ear_delayed[:, 6],
                ear_delayed[:, 3] * ear_delayed[:, 6],
                ear_delayed[:, 4] * ear_delayed[:, 6],
                ear_delayed[:, 5] * ear_delayed[:, 6],
                trend_delayed,
                ear_delayed[:, 7],
                ear_delayed[:, 8],
            ],
            1,
        ).astype(np.float32)

    def _in_memory(self, F):
        n_seats = self.n
        rows = np.arange(n_seats)
        enemy_slot = self._slot(F.enemy)
        item_known = (self.it_t < 90.0).astype(np.float32)
        items = _stack(
            [
                item_known[:, 0],
                np.minimum(self.it_t[:, 0] / 35.0, 2.0) * item_known[:, 0],
                item_known[:, 1],
                np.minimum(self.it_t[:, 1] / 25.0, 2.0) * item_known[:, 1],
            ],
            1,
        )
        enemy_life_s = self.e_life[rows, enemy_slot]
        enemy_life_known = (enemy_life_s < 90.0).astype(np.float32)
        enemy_got = self.e_got[rows, enemy_slot][:, MEM_COLS]                # (his own respawn's time: now)
        mem_delayed = self._evd(
            "mem",
            np.concatenate(
                [items, enemy_got, enemy_life_known[:, None], (np.minimum(enemy_life_s / 30.0, 2.0) * enemy_life_known)[:, None]], 1
            ).astype(np.float32),
        )
        n_before = items.shape[1] + enemy_got.shape[1]
        return np.concatenate(
            [mem_delayed[:, :n_before], np.minimum(self.life_t / 30.0, 2.0)[:, None], mem_delayed[:, n_before:]], 1
        ).astype(np.float32)

    # ---------------------------------------------------------------- the clock, the items, the map
    def _in_clock_and_score(self, F):
        n_seats = self.n
        rows = np.arange(n_seats)
        round_s = np.repeat(self.round_t, self.G)  # (item timers are 25 s and 35 s; the score against the best of the others)
        best_frags = self.frags_r[self.others].max(1)
        clock = _stack(
            [
                np.minimum(round_s / 120.0, 2.0),
                np.sin(2 * np.pi * round_s / 25.0),
                np.cos(2 * np.pi * round_s / 25.0),
                np.sin(2 * np.pi * round_s / 35.0),
                np.cos(2 * np.pi * round_s / 35.0),
                np.minimum(self.frags_r / 10.0, 2.0),
                np.minimum(best_frags / 10.0, 2.0),
                _clip((self.frags_r - best_frags) / 5.0, -2, 2),
            ],
            1,
        )
        if GAME_ON and self.game.any():                      # a whole game or a late round: the clock is the share of the game played
            in_game = self.game[rows // (self._others_arr().shape[1] + 1)] > 0  # (seconds / 120 held at 2 would stand still from 4:00 on)
            clock[:, 0] = np.where(in_game, round_s / GAME_LEN, clock[:, 0])
        seat_clock = self._clock_seats()
        if seat_clock is not None:                                  # a check: each seat on the clock and the score of its own training
            seat_clock_s, seat_whole_game = seat_clock
            clock[:, 0] = np.where(seat_whole_game, seat_clock_s / GAME_LEN, np.minimum(seat_clock_s / 120.0, 2.0))
            clock[:, 1], clock[:, 2] = np.sin(2 * np.pi * seat_clock_s / 25.0), np.cos(2 * np.pi * seat_clock_s / 25.0)
            clock[:, 3], clock[:, 4] = np.sin(2 * np.pi * seat_clock_s / 35.0), np.cos(2 * np.pi * seat_clock_s / 35.0)
            if self.clock_score is not None:
                others = self._others_arr()
                score_adj = np.asarray(self.clock_score, np.float32)
                assert score_adj.shape == (n_seats, others.shape[1] + 1), "clock_score: his own score and each other player's, a seat"
                own_score = self.frags_r + score_adj[:, 0]
                best_score = (self.frags_r[others] + score_adj[:, 1:]).max(1)
                clock[:, 5], clock[:, 6] = np.minimum(own_score / 10.0, 2.0), np.minimum(best_score / 10.0, 2.0)
                clock[:, 7] = _clip((own_score - best_score) / 5.0, -2, 2)
        return clock

    def _in_items(self, F):
        return self._item_blocks(F, [(ids, 0) for ids in self.slot_items], SLOT_EXISTS)

    def _in_more_items(self, F):
        return self._item_blocks(F, self.xslots, (False,) * N_XITEMS)

    def _in_place(self, F):
        where = (F.pos - self.lo) / np.maximum(self.hi - self.lo, 1.0) * 2.0 - 1.0     # where on the map
        teleports_pads = np.zeros((F.seats, 11), np.float32)                   # nearest teleporter (entrance and exit) and jump pad
        if len(self.tele_in):
            nearest = _norm(self.tele_in[None] - F.pos[:, None], axis=2).argmin(1)
            teleports_pads[:, 0:3] = F.rot(self.tele_in[nearest] - F.pos) / 1000.0
            teleports_pads[:, 3:6] = F.rot(self.tele_out[nearest] - F.pos) / 1000.0
            teleports_pads[:, 6] = 1.0
        if len(self.pads):
            nearest = _norm(self.pads[None] - F.pos[:, None], axis=2).argmin(1)
            teleports_pads[:, 7:10] = F.rot(self.pads[nearest] - F.pos) / 1000.0
            teleports_pads[:, 10] = 1.0
        pad_dest = np.zeros((F.seats, 3), np.float32)                    # where the nearest jump pad sends him
        if len(self.pads):
            nearest = _norm(self.pads[None] - F.pos[:, None], axis=2).argmin(1)
            pad_dest = _clip(F.rot(self.pad_dest[nearest] - F.pos) / 1000.0, -3, 3)
        spawn_pts = np.zeros((F.seats, 12), np.float32)                   # the four nearest spawn points
        if len(self.spawns):
            spawn_dist = _norm(self.spawns[None, :, :] - F.pos[:, None, :], axis=2)
            order = np.argsort(spawn_dist, axis=1)[:, :4]
            for j in range(min(4, len(self.spawns))):
                spawn_pts[:, 3 * j:3 * j + 3] = _clip(F.rot(self.spawns[order[:, j]] - F.pos) / 1000.0, -3, 3)
        return np.concatenate([where, teleports_pads, pad_dest, spawn_pts], 1).astype(np.float32)

    def _in_sight(self, F):
        zoom_scale = np.where(self.zoom, ZOOM, 1.0)[:, None]         # a coarse picture along the view (zoomed: a smaller angle)
        grid_yaw, grid_pitch = (
            F.yaw[:, None] + self.view_grid[None, :, 0] * zoom_scale,
            F.pitch[:, None] + self.view_grid[None, :, 1] * zoom_scale,
        )
        view_dirs = _stack([np.cos(grid_pitch) * np.cos(grid_yaw), np.cos(grid_pitch) * np.sin(grid_yaw), -np.sin(grid_pitch)], 2).astype(
            np.float32
        )
        view = self.w.rays_each(F.eye, view_dirs, 2000.0, mask=self.sight)   # what he sees where he looks (a clip brush is not drawn)
        up_dirs = self.up_dirs                                    # what is above
        up_dirs_world = _stack(
            [
                F.yaw_cos[:, None] * up_dirs[None, :, 0] - F.yaw_sin[:, None] * up_dirs[None, :, 1],
                F.yaw_sin[:, None] * up_dirs[None, :, 0] + F.yaw_cos[:, None] * up_dirs[None, :, 1],
                np.repeat(up_dirs[None, :, 2], F.seats, 0),
            ],
            2,
        ).astype(np.float32)
        above = self.w.rays_each(F.eye, up_dirs_world, 512.0)
        if self.fov_sight:
            up_angles = getattr(self, "_ud_ang", None)             # (the fixed rays' angles, made once and kept)
            if up_angles is None or up_angles[0] is not up_dirs:
                up_angles = self._ud_ang = (
                    up_dirs,
                    np.where(np.hypot(up_dirs[:, 0], up_dirs[:, 1]) > 1e-3, np.arctan2(up_dirs[:, 1], up_dirs[:, 0]), 0.0),
                    np.arcsin(_clip(up_dirs[:, 2], -1, 1)),
                )
            up_azimuth, up_elev = up_angles[1], up_angles[2]
            half_width_rad, half_height_rad, _ = self.fov()
            in_fov = (np.abs(up_azimuth)[None, :] <= half_width_rad[:, None]) & (
                np.abs(up_elev[None, :] + F.pitch[:, None]) <= half_height_rad[:, None]
            )
            above = np.where(in_fov, above, UNSEEN).astype(np.float32)
        long_dirs = self.long_dirs                                  # long level distances
        long_dirs_world = _stack(
            [
                F.yaw_cos[:, None] * long_dirs[None, :, 0] - F.yaw_sin[:, None] * long_dirs[None, :, 1],
                F.yaw_sin[:, None] * long_dirs[None, :, 0] + F.yaw_cos[:, None] * long_dirs[None, :, 1],
                np.zeros((F.seats, len(long_dirs)), np.float32),
            ],
            2,
        ).astype(np.float32)
        far = self.w.rays_each(F.pos, long_dirs_world, 2000.0)
        if self.fov_sight:
            long_angles = getattr(self, "_ld_ang", None)
            if long_angles is None or long_angles[0] is not long_dirs:
                long_angles = self._ld_ang = (long_dirs, np.arctan2(long_dirs[:, 1], long_dirs[:, 0]))
            long_azimuth = long_angles[1]
            in_fov = (np.abs(long_azimuth)[None, :] <= half_width_rad[:, None]) & (np.abs(F.pitch)[:, None] <= half_height_rad[:, None])
            far = np.where(in_fov, far, UNSEEN).astype(np.float32)
        return np.concatenate([view, above, far], 1).astype(np.float32)

    def _in_hazards(self, F):
        """lava or slime at 8 bearings, 96 and then 224 units out"""
        haz = np.zeros((F.seats, 16), np.float32)
        cos_y_cos_a, sin_y_sin_a = F.yaw_cos[:, None] * _HAZ_COS[None], F.yaw_sin[:, None] * _HAZ_SIN[None]   # (both radii: one call)
        sin_y_cos_a, cos_y_sin_a = F.yaw_sin[:, None] * _HAZ_COS[None], F.yaw_cos[:, None] * _HAZ_SIN[None]
        n_radii = len(HAZ_DIST)
        spot_x = _stack([F.pos[:, 0:1] + (cos_y_cos_a - sin_y_sin_a) * dist for dist in HAZ_DIST])     # (radii, players, 8)
        spot_y = _stack([F.pos[:, 1:2] + (sin_y_cos_a + cos_y_sin_a) * dist for dist in HAZ_DIST])
        starts = (
            _stack([spot_x, spot_y, np.broadcast_to(np.repeat(F.pos[:, 2:3], 8, 1), spot_x.shape)], 3).reshape(-1, 3).astype(np.float32)
        )
        floor_frac = self.w.rays(starts, np.array([[0, 0, -1.0]], np.float32), 1200.0).reshape(n_radii, F.seats, 8)
        floor_z = F.pos[None, :, 2:3] - floor_frac * 1200.0  # the floor under that spot (a liquid's bottom: the ray goes through it)
        contents = self.w.contents_n(_stack([spot_x, spot_y, floor_z + 4.0], 3).reshape(-1, 3)).reshape(n_radii, F.seats, 8)
        for radius in range(n_radii):
            haz[:, 8 * radius:8 * radius + 8] = ((contents[radius] & (C_LAVA | C_SLIME)) != 0) & (floor_frac[radius] < 0.999)
        return haz

    def _in_map_reader(self, F):
        """what the map reader says about his cell and the enemy's (the enemy's: while seen or heard within 5 s)"""
        n_seats = self.n
        out = np.zeros((n_seats, 32), np.float32)
        if self.cell_table is not None:
            out[:, 0:16] = self.cell_table[self._cell(F.pos, np.ones(n_seats, bool)).astype(np.int64)]
            out[:, 16:32] = self.cell_table[self._cell(F.known, F.since_seen < 5.0).astype(np.int64)] * (F.since_seen < 5.0)[:, None]
        return out

    # ---------------------------------------------------------------- his belief of the enemy (_v02_update keeps it; these read it)
    def _in_game_left_and_his_noise(self, F):
        n_seats = self.n
        if self.v02_left is not None:
            left = np.broadcast_to(np.asarray(self.v02_left, np.float32), (n_seats,))
        else:
            group = F.belief["grp"]
            round_len_s = np.where(self.kind == NORMAL, self.round_len, np.where(self.kind == MOVE, self.move_len, 15.0))
            round_len_s = round_len_s * self.round_fac
            if GAME_ON:                                      # (a whole game or a late round: the share of the game left)
                round_len_s = np.where(self.game > 0, GAME_LEN, round_len_s)
            left = _clip(1.0 - self.round_t / np.maximum(round_len_s, 1e-3), 0.0, 1.0)[group]
            seat_clock = self._clock_seats()
            if seat_clock is not None:  # (a check: his own clock; a whole-games network: the share of the game left)
                seat_len_s = round_len_s[group] if isinstance(round_len_s, np.ndarray) else round_len_s
                seat_len_s = np.where(seat_clock[1], GAME_LEN, seat_len_s)
                if self.clock_len is not None:
                    clock_len_s = np.asarray(self.clock_len, np.float64)
                    seat_len_s = np.where(clock_len_s > 0, clock_len_s, seat_len_s)
                left = _clip(1.0 - seat_clock[0] / np.maximum(seat_len_s, 1e-3), 0.0, 1.0)
        out = np.zeros((n_seats, 3), np.float32)
        out[:, 0] = left
        out[:, 1] = F.belief["loud"]
        out[:, 2] = F.belief["by"] < 1.0
        return out

    def _in_his_place_on_the_map(self, F):
        n_seats = self.n
        out = np.zeros((n_seats, 9), np.float32)
        if len(self.v02_zs):                                 # his height among the map's standing places
            out[:, 0] = np.searchsorted(self.v02_zs, F.pos[:, 2] + 1.0) / float(len(self.v02_zs))
        else:
            out[:, 0] = _clip((F.pos[:, 2] - self.lo[2]) / max(1.0, float(self.hi[2] - self.lo[2])), 0.0, 1.0)
        if self.v02_cell is not None:                        # the pros' numbers for his cell
            cell_size, cell_lo, cell_dims, cell_index, cell_rows = self.v02_cell
            cell = np.floor(F.pos / cell_size).astype(np.int64) - cell_lo
            inside = ((cell >= 0) & (cell < cell_dims)).all(1)
            cell = _clip(cell, 0, cell_dims - 1)
            out[:, 1:8] = cell_rows[np.where(inside, cell_index[cell[:, 0], cell[:, 1], cell[:, 2]], 0)]
        if F.belief["see"] is not None:                         # the share of the pros' blind-shot places nearest him in clear line
            out[:, 8] = F.belief["see"].sum(1) / float(V02_SLOTS)
        return out

    def _in_what_he_knows_of_the_enemy(self, F):
        n_seats = self.n
        rows, enemy_slot, bel_ok, belief_age_s = np.arange(n_seats), F.belief["so"], F.belief["bel_ok"], F.belief["bt"]
        out = np.zeros((n_seats, 18), np.float32)
        # the pickups and weapons he heard him take: how long ago, and where
        heard_delayed = self._evd(
            "v02_h", np.concatenate([F.belief["ht"][:, None], self.v02_hp[rows, enemy_slot]], 1).astype(np.float32)
        )
        out[:, 0] = np.minimum(heard_delayed[:, 0], 20.0) / 20.0
        out[:, 1:4] = _clip(F.rot(heard_delayed[:, 1:4] - F.pos) / 1500.0, -2.0, 2.0) * (heard_delayed[:, 0] < 90.0)[:, None]
        out[:, 4] = np.where(bel_ok, np.minimum(belief_age_s * 400.0, 3000.0) / 3000.0, 1.0)
        enemy_cols = np.zeros((n_seats, 9), np.float32)
        dmg_on = getattr(self, "dmg_on", None)                  # (a group of more than two: the damage dealt to that player)
        enemy_cols[:, 0] = np.minimum((self.dmg_life if dmg_on is None or dmg_on.shape[1] == 2 else dmg_on[rows, enemy_slot]) / 200.0, 2.0)
        enemy_life_s = self.e_life[rows, enemy_slot]
        seat_clock = self._clock_seats()                            # (a check: his own clock)
        enemy_cols[:, 1] = (
            np.minimum(np.minimum(enemy_life_s, self.round_t[F.belief["grp"]] if seat_clock is None else seat_clock[0]), 60.0) / 60.0
        )
        enemy_cols[:, 2] = enemy_life_s < 90.0
        enemy_cols[:, 3:6] = np.minimum(self.v02_pk[rows, enemy_slot], 2.0) / 2.0
        enemy_cols[:, 6:9] = self.e_got[rows, enemy_slot][:, [2 + RL, 2 + RG, 2 + LG]]
        out[:, 5:14] = self._evd("v02_e", enemy_cols)
        out[:, 14] = bel_ok                                  # (the last four: the believed place; read by no first layer of 3.0c's)
        out[:, 15:18] = _clip(F.rot(F.belief["bel"] - F.pos) / 1500.0, -2.0, 2.0) * bel_ok[:, None]
        return out

    def _in_since_he_took_each_item(self, F):
        n_seats = self.n
        rows = np.arange(n_seats)
        out = np.ones((n_seats, V02_ITEMS), np.float32)
        took = F.belief["took"]
        if self.nI:
            item_dist = _norm(self.item_pos[None, :, :] - F.pos[:, None, :], axis=2)
            for slot, (item_ids, rank) in enumerate(self.v02_slots):
                if len(item_ids) > rank:
                    slot_dist = item_dist[:, item_ids]
                    nearest = slot_dist.argmin(1) if rank == 0 else np.argsort(slot_dist, axis=1)[:, rank]
                    out[:, slot] = np.minimum(took[rows, item_ids[nearest]], 40.0) / 40.0
        return out

    def _v02_update(self, F):
        """his belief of the enemy brought up to this frame (the seen or heard of this frame reaches it as late as his reaction
        time), the look at the pros' blind-shot places nearest him, then its clocks run on. F.belief holds what the belief's groups read,
        as it stood before the clocks ran on. Kept here, so a game server's plugin, which does not call step(), has them too."""
        n_seats = self.n
        rows = np.arange(n_seats)
        rows_col = rows[:, None]
        others = self._others_arr()
        other_slot = self._slot(others)
        group = rows // (others.shape[1] + 1)
        others_since_seen, others_acquired, others_place = self._v02_others()
        self.v02_q.append(
            (
                others_since_seen <= 0.0,
                np.array(others_acquired, bool),
                np.array(others_place, np.float32),
                np.array(self._slot(F.enemy), np.int64),
            )
        )
        while len(self.v02_q) > self.react_frames + FOCUS_LOSS + 1:
            self.v02_q.pop(0)
        fresh, others_acquired, others_place, enemy_slot = self.v02_q[0]
        if self.react_seat is not None:                      # each seat as late as its own delay
            pick = np.maximum(0, len(self.v02_q) - 1 - (self.react_seat + FOCUS_LOSS))
            fresh, others_acquired, others_place, enemy_slot = (_hist_pick(self.v02_q, j_, pick) for j_ in range(4))
        if fresh.any():
            self.v02_bt[rows_col, other_slot] = np.where(fresh, 0.0, self.v02_bt[rows_col, other_slot])
            heard_seat, heard_other = np.nonzero(fresh & ~others_acquired)  # ... heard only (running within HEAR): the rough place
            if len(heard_seat):
                self.v02_ht[heard_seat, other_slot[heard_seat, heard_other]] = 0.0
                self.v02_hp[heard_seat, other_slot[heard_seat, heard_other]] = others_place[heard_seat, heard_other]
        belief_age_s = self.v02_bt[rows, enemy_slot]
        bel_ok = belief_age_s < V02_KNOWN
        # where he believes the enemy is: the last known place moved on by the enemy's last seen velocity (at most 1 s)
        believed = (F.known + self.last_vel * np.minimum(belief_age_s, 1.0)[:, None]).astype(np.float32)
        self.v02_bel, self.v02_bel_ok = believed, bel_ok          # (the rules, the truth labels and his legs read these)
        self.v02_bt_now = belief_age_s                                 # (how old his belief is, seconds: the rules read it)
        belief = dict(
            so=enemy_slot,
            grp=group,
            bt=belief_age_s,
            bel=believed,
            bel_ok=bel_ok,
            ht=self.v02_ht[rows, enemy_slot],
            loud=self.v02_loud,
            by=self.v02_by,
            took=self.v02_took,
            see=None,
            order=None,
            dist=None,
        )
        n_places = len(self.v02_pp)
        if n_places:  # the look at the pros' blind-shot places: every V02_SEE_EVERY frames a player
            n_near = min(V02_SLOTS, n_places)
            place_dist = _norm(self.v02_pp[None, :, :] - F.pos[:, None, :], axis=2)
            order = np.argsort(place_dist, axis=1)[:, :n_near]
            self.v02_tick += 1
            looking = np.nonzero((self.v02_tick + rows) % V02_SEE_EVERY == 0)[0]
            if len(looking):
                places = order[looking]
                ends = (self.v02_pp[places].reshape(-1, 3) + np.array([0, 0, V02_SEE_LIFT], np.float32)).astype(np.float32)
                self.v02_see[looking[:, None], places] = self._v02_clear(
                    np.repeat(F.eye[looking], n_near, axis=0).astype(np.float32), ends
                ).reshape(len(looking), n_near)
            belief.update(see=self.v02_see[rows_col, order], order=order, dist=place_dist[rows_col, order])
        F.belief = belief
        self.v02_bt = np.minimum(self.v02_bt + DT, 99.0).astype(np.float32)     # its clocks
        self.v02_ht = np.minimum(self.v02_ht + DT, 99.0).astype(np.float32)
        self.v02_took = np.minimum(self.v02_took + DT, 99.0).astype(np.float32)
        self.v02_by = np.minimum(self.v02_by + DT, 99.0).astype(np.float32)
        self.v02_loud = (self.v02_loud * (1.0 - DT / V02_LOUD_T)).astype(np.float32)

    # ---------------------------------------------------------------- his goal
    def _in_intention(self, F):
        """the goal he chose: the way to it, its item's state, which goal, how long he has been on it"""
        n_seats = self.n
        out = np.zeros((n_seats, 16), np.float32)
        route = self.route
        intent = self.intent
        if route is not None:
            node = route.locate(F.pos)
            goal_row = self._trip_goal(intent, node)
            alt_ways = self._alt()
            for seats_on, ways in alt_ways:                               # (a jump run, or jumps open in games: the ways with those jumps)
                goal_row[seats_on] = self._trip_goal(intent[seats_on], node[seats_on], ways, who=np.nonzero(seats_on)[0])
            route = self._ways_rows(route)                             # (ENEMY_WAY: the hunting seats' rows; else the field itself)
            alt_ways = [(seats_on, self._ways_rows(ways)) for seats_on, ways in alt_ways]
            valid = goal_row >= 0
            goal = np.maximum(goal_row, 0)
            node_off_s = _norm(route.nodes[node] - F.pos, axis=1) / 320.0
            time_s = route.T[goal, node]
            next_node = route.walk[goal, node]
            via = route.via[goal, node]
            goal_pos = route.goals[goal]
            for seats_on, ways in alt_ways:
                time_s, next_node, via = (
                    np.where(seats_on, ways.T[goal, node], time_s),
                    np.where(seats_on, ways.next[goal, node], next_node),
                    np.where(seats_on[:, None], ways.via[goal, node], via),
                )
                goal_pos = np.where(seats_on[:, None], ways.goals[goal], goal_pos)    # (RJ_RUN_P: a try's goal row is the landing)
            ok = valid & (time_s < 1e8)
            waypoint = np.where((next_node >= 0)[:, None], route.nodes[np.maximum(next_node, 0)], goal_pos)
            # on the ground: a jump pad's plate, a teleporter's entrance
            waypoint = np.where(((self.state[: len(node), 6] > 0.5) & ~np.isnan(via[:, 0]))[:, None], via, waypoint)
            out[:, 0] = np.minimum((time_s + node_off_s) / 10.0, 2.0) * ok
            out[:, 1:4] = _clip(F.rot(waypoint - F.pos) / 200.0, -1.0, 1.0) * ok[:, None]
            item_row = np.minimum(goal, len(self.route_item) - 1)    # (a holding place's row is no item's: see below)
            route_items = getattr(self, "_route_items_table", None)             # (made once per map and kept)
            if route_items is None or route_items[0] is not self.route_item:
                route_items = self._route_items_table = (
                    self.route_item,
                    np.array(self.route_item),
                    np.array([self.item_def[i_][2] for i_ in self.route_item], np.float32),
                )
            respawn_s = route_items[2][item_row]
            since_taken_s = self.bel_t[np.arange(n_seats), item_row]
            out[:, 4] = (since_taken_s >= respawn_s) * valid
            out[:, 5] = np.minimum(np.maximum(0.0, respawn_s - since_taken_s) / 30.0, 2.0) * valid
        out[intent >= EN_INTENT, 4:6] = 0.0                      # (the enemy, a holding place: no item, nothing to be "up")
        intent_onehot = _EYE_INT[intent]
        out[:, 6:12] = intent_onehot[:, :6]
        out[:, 12] = np.minimum(self.intent_t / 10.0, 2.0)
        out[:, 13:15] = intent_onehot[:, 6:8]                          # (the yellow armors)
        out[:, 15] = self.intent == EN_INTENT
        return out

    # ---------------------------------------------------------------- sight rays, close walls and cover; splash places
    def _in_sight_rays_close_walls_and_cover(self, F):
        """30 foveal and mid-field sight rays, 16 close wall rays all round (<= 256 units), 4 cover flags (would a step put him
        out of the enemy's line)"""
        n_seats = self.n
        out = np.zeros((n_seats, 50), np.float32)
        gain = float(SIGHT24_G)
        zoom_scale = np.where(self.zoom[:n_seats], ZOOM, 1.0)[:, None]
        grid = self.view_grid_24h
        grid_yaw = F.yaw[:n_seats, None] + grid[None, :, 0] * zoom_scale
        grid_pitch = F.pitch[:n_seats, None] + grid[None, :, 1] * zoom_scale
        view_dirs = _stack([np.cos(grid_pitch) * np.cos(grid_yaw), np.cos(grid_pitch) * np.sin(grid_yaw), -np.sin(grid_pitch)], 2).astype(
            np.float32
        )
        out[:, :30] = self.w.rays_each(F.eye[:n_seats].astype(np.float32), view_dirs, 3000.0, mask=self.sight) * gain
        out[:, 30:46] = np.minimum(self.walls[:n_seats] * 2.0, 1.0).astype(np.float32) * gain
        round_kind = self.kind[np.arange(n_seats) // (self._others_arr().shape[1] + 1)]
        alone = round_kind == MOVE
        sees_enemy = np.asarray(F.visible, bool)[:n_seats]
        bel_src, bel_src_ok = self._bel_src("cover24", np.nonzero((~alone) & (self.hp[:n_seats] > 0) & ~sees_enemy)[0])
        bel_ok = np.asarray(bel_src_ok if bel_src_ok is not None else np.zeros(n_seats, bool), bool)[:n_seats]
        belief_age_s = np.asarray(getattr(self, "v02_bt_now", np.full(n_seats, 99.0, np.float32)), np.float32)[:n_seats]
        has_ref = (~alone) & (self.hp[:n_seats] > 0) & (sees_enemy | (bel_ok & (belief_age_s < 5.0)))
        who = np.nonzero(has_ref)[0]
        if len(who):
            believed = np.asarray(self.v02_bel if bel_src is None else bel_src, np.float32)
            ref_pos = np.where(sees_enemy[who, None], F.known[who], believed[who]).astype(np.float32)
            ref_eye = ref_pos + np.array([0.0, 0.0, VIEW_H], np.float32)
            own_eye = F.eye[who].astype(np.float32)
            out[who, 46] = (1.0 - self._v02_clear(own_eye, ref_eye).astype(np.float32)) * gain
            cos_who, sin_who = F.yaw_cos[who], F.yaw_sin[who]
            for col, ray in ((47, 4), (48, 12), (49, 8)):
                wall_dir = self.wall_dirs[ray]
                step_dir = _stack(
                    [
                        cos_who * wall_dir[0] - sin_who * wall_dir[1],
                        sin_who * wall_dir[0] + cos_who * wall_dir[1],
                        np.zeros(len(who), np.float32),
                    ],
                    1,
                ).astype(np.float32)
                step_units = np.minimum(72.0, np.maximum(0.0, self.walls[who, ray] * 512.0 - 18.0))
                step_eye = (own_eye + step_dir * step_units[:, None]).astype(np.float32)
                out[who, col] = (1.0 - self._v02_clear(step_eye, ref_eye).astype(np.float32)) * gain
        return out

    def _in_splash_places(self, F):
        """where a rocket could splash an unseen believed enemy by a corner or a lip: made with the rocket aim (_in_rocket_aim)"""
        return self._splash_places[:self.n]
