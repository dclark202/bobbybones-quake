"""The inputs' groups (game/inputs_declared.py says what each input holds): one function a group, a method of the game (DuelEnv),
each taking the frame's record (game_inputs.Frame) and returning its block [seats, its inputs] in the declared order. observe()
calls them in the declarations' order. The groups made from the pros' data alone (the teacher's) are in inputs_teacher_only.py;
groups whose whole old block was one group keep their function where it was (game_targets: routes; game_weapons: dropped weapon;
game_senses: enemy stack, small items, dodge; game_inputs_belief: rocket aim; game_inputs: fight options, yellow armor timers,
where the brain expects the enemy, keys held and waits, ways)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from inputs_groups_world import GameInputGroupsWorldPart  # noqa: E402
from enemy_ahead import PRESTEP_S, grenade_turn  # noqa: E402


class GameInputGroupsPart(GameInputGroupsWorldPart):
    """the inputs' groups, one function each"""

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
                               (self.ammo / AMMO_MAX)[:, OBS_AMMO]], 1)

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
        # (SEES_ENEMY_RIGHT: the middle of a crouched enemy's box 4 below his origin, not 4 above it, for the aim and the size)
        duck_low = self.sees_right(np.arange(F.seats)) & np.asarray(self._enemy_as_seen["duck"], bool)[:F.seats]
        low = np.zeros((F.seats, 3), np.float32)
        low[duck_low, 2] = -8.0
        any_low = bool(duck_low.any())
        yaw_off_rad, pitch_off_rad = self._aim_rad(F, F.known_for_aim + low if any_low else F.known_for_aim)
        hitscan_aim = F.known_for_aim
        lead_share = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(lead_share > 0):
            hitscan_aim = self._seen_now(F, lead_share)
            yaw_off_rad, pitch_off_rad = self._aim_rad(F, hitscan_aim + low if any_low else hitscan_aim)
        # reticle distance to the enemy, in degrees: coarse (+-15) and fine (+-2) readings, both axes
        yaw_off_deg = np.degrees((yaw_off_rad + np.pi) % (2 * np.pi) - np.pi)
        pitch_off_deg = np.degrees(pitch_off_rad)
        on_target = (
            self._seg_box(F.eye, F.eye + F.view_dir.astype(np.float32) * 4000.0, hitscan_aim, np.where(self._enemy_as_seen["duck"], TOP_DUCK, TOP))
            & F.visible
        )
        dist_units = _norm((F.known + low if any_low else F.known) + np.array([0, 0, 4.0], np.float32) - F.eye, axis=1) + 1e-6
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
        self._forget_the_dead(F)
        last_vel_rel = F.rot(self.last_vel) / 400.0 * (F.since_seen < 5.0)[:, None]
        return np.concatenate([as_seen, held.astype(np.float32), body, last_vel_rel], 1)

    def _forget_the_dead(self, F):
        """(SEES_ENEMY_RIGHT) the enemy's death, or his own, reaches what he remembers (note_death, _fresh: not seen or heard since, as late as his
        other senses): the speed he last saw the enemy at is gone with the place. Every other reader of the place asks how long ago he was seen"""
        since = np.asarray(F.since_seen, np.float32)
        was = self.__dict__.get("_since_before")
        if was is not None and len(was) == len(since):
            gone = (since - was > 1.0) & ~np.asarray(F.visible, bool) & self.sees_right(np.arange(len(since)))
            if gone.any():
                self.last_vel[gone] = 0.0
        self._since_before = since.copy()

    @staticmethod
    def _aim_rad(F, point):
        """from his view (F.yaw, F.pitch) to 4 units above `point` (the enemy's origin as he sees it: his middle), radians: (left-right,
        up-down; Quake's signs), not wrapped. The group "enemy"'s and the weapon rows' (game/weapon_rows.py) one rule"""
        to_enemy = point + np.array([0, 0, 4.0], np.float32) - F.eye
        flat_dist = np.hypot(to_enemy[:, 0], to_enemy[:, 1]) + 1e-6
        return np.arctan2(to_enemy[:, 1], to_enemy[:, 0]) - F.yaw, -np.arctan2(to_enemy[:, 2], flat_dist) - F.pitch

    def _seen_now(self, F, lead_share, delay_frames=None):
        """(AIM5_LEAD's code) the enemy's place his aim reads (F.known_for_aim) carried forward by lead_share of his reaction delay at the
        enemy's velocity as he reads it (F.enemy_vel: itself older still), with gravity while the enemy is in the air and the floor under
        him (each seat's own trace: SENSE_POINT); only while he has him noticed in view. lead_share: one number or one a seat. The group
        "enemy" uses it at AIM5_LEAD (0 in this game: his seen place itself); (3.0e, card 18, W-128) the weapon rows at 1: where the enemy
        would be now, for every instant weapon. delay_frames: the frames to carry it over (None: his reaction delay, react_frames, as
        AIM5_LEAD has it; the weapon rows: how old his seen place truly is this frame, sight_delay_frames, his focus in it) -> [seats, 3]"""
        if delay_frames is None:
            delay_frames = self.react_frames if self.react_seat is None else self.react_seat
        lead_s = (lead_share * np.asarray(delay_frames, np.float64) * DT).astype(np.float32) * F.visible.astype(np.float32)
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
            floor_frac = self._sense_rays(                       # (each seat's own trace: SENSE_POINT)
                seats_in_air,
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
        return hitscan_aim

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
        """where a rocket or a plasma ball fired now would meet the enemy he sees: at the speed of the projectile weapon in his hand. The
        lead itself: _lead (one computation, read here and by the weapon rows, game/weapon_rows.py, for each projectile weapon)"""
        shown = F.visible & (LEAD_SPEED[self.weapon] > 0) & (self.hp > 0)
        return self._lead_cols(self._lead(F, self.weapon, np.arange(self.n))) * shown[:, None]

    def _lead(self, F, weapons, seats):
        """the lead for the seats `seats` (indices), each for its own weapon (weapons [seats of the game]: the rocket launcher or the plasma
        gun; another weapon's numbers mean nothing): where a shot fired now meets the enemy he sees -> dict(yaw_off_deg, pitch_off_deg (from his
        view to the meeting point, with his aim's own sight error), floor_pitch_deg (to the floor under it), floor_frac (below 1: there is
        one within 1024), flight_s (capped at 3), meet [k, 3] (the middle of his box there), place [k, 3] (his origin there)), one row a seat
        of `seats`. Seat by seat: a seat's numbers do not depend on which other seats are asked. (ex_3.0_3, DEVIATIONS.md 34, 35) A seat whose
        PREDICTS_ENEMY_RIGHT is on: the enemy's path and the game's own shot (game/enemy_ahead.py shot_meets); off (every save before
        it): _lead_straight, the sum they trained with"""
        seats = np.asarray(seats, np.int64)
        right = self.predicts(seats)
        if not right.any():
            return self._lead_straight(F, weapons, seats)
        k = len(seats)                                       # (the kinds of number _lead_straight gives: a seat's do not depend on the others')
        out = dict(yaw_off_deg=np.zeros(k, np.float32), pitch_off_deg=np.zeros(k), floor_pitch_deg=np.zeros(k), floor_frac=np.ones(k, np.float32),
                   flight_s=np.zeros(k, np.float32), meet=np.zeros((k, 3), np.float32), place=np.zeros((k, 3), np.float32))
        if not right.all():
            for nm, v in self._lead_straight(F, weapons, seats[~right]).items():
                out[nm][~right] = v
        held, sees = np.asarray(weapons)[seats], np.asarray(F.visible, bool)[seats]
        for w in (RL, PG):
            k_ = np.nonzero(right & sees & (held == w))[0]
            if not len(k_):
                continue
            who = seats[k_]
            M = self.shot_meets(F, who, w)
            out["meet"][k_], out["place"][k_], out["flight_s"][k_] = M["point"], M["place"] + M["error"], M["flight_s"]   # (place: as his aim sees it)
            out["yaw_off_deg"][k_], out["pitch_off_deg"][k_] = self.turn_to(F, who, M["point"] + M["error"])
            below = np.stack([M["point"][:, 0], M["point"][:, 1], M["floor_z"] + 2.0], 1)
            out["floor_pitch_deg"][k_] = self.turn_to(F, who, below + M["error"])[1]
            out["floor_frac"][k_] = np.where(M["floor_found"], 0.0, 1.0)
        return out

    def _lead_straight(self, F, weapons, seats):
        """_lead for a seat whose PREDICTS_ENEMY_RIGHT is off: his seen place led by AIM3_LEAD's share of the reaction delay in a straight line
        (without the fall of that time), three rounds of the flight's time from his eye, the floor under the meeting point"""
        seats = np.asarray(seats, np.int64)
        speed_ups = np.maximum(LEAD_SPEED[np.asarray(weapons)[seats]], 1.0)
        eye = F.eye[seats]
        to_enemy = F.known[seats] + np.array([0, 0, 4.0], np.float32) - eye
        in_air = self._enemy_as_seen["air"][seats]
        enemy_vel = F.enemy_vel[seats]
        enemy_vel_led = enemy_vel
        aim3_lead_share = np.asarray(self._sa("AIM3_LEAD"), np.float64)
        if np.any(aim3_lead_share > 0):
            aim3_lead_s = ((
                aim3_lead_share * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT
            ).astype(np.float32) * np.ones(self.n, np.float32))[seats]
            to_enemy = to_enemy + np.stack(
                [enemy_vel[:, 0] * aim3_lead_s, enemy_vel[:, 1] * aim3_lead_s, np.where(in_air, enemy_vel[:, 2] * aim3_lead_s, 0.0)],
                1,
            ).astype(np.float32)
        aim5_lead_share = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(aim5_lead_share > 0):
            aim5_lead_s = ((
                aim5_lead_share * np.asarray(self.react_frames if self.react_seat is None else self.react_seat, np.float64) * DT
            ).astype(np.float32) * np.ones(self.n, np.float32))[seats]
            to_enemy = (
                to_enemy
                - _stack(
                    [np.zeros(len(seats), np.float32), np.zeros(len(seats), np.float32), np.where(in_air, 400.0 * aim5_lead_s * aim5_lead_s, 0.0)],
                    1,
                )
            ).astype(np.float32)
            enemy_vel_led = _stack(
                [enemy_vel[:, 0], enemy_vel[:, 1], np.where(in_air, enemy_vel[:, 2] - 800.0 * aim5_lead_s, enemy_vel[:, 2])], 1
            ).astype(np.float32)
        flight_s = _norm(to_enemy, axis=1) / speed_ups
        for _ in range(3):                                   # the flight time and the enemy's place by then, each from the other
            flight_s = np.minimum(flight_s, 3.0)
            drop_z = np.where(in_air, enemy_vel_led[:, 2] * flight_s - 400.0 * flight_s * flight_s, 0.0)
            meet_rel = to_enemy + _stack([enemy_vel_led[:, 0] * flight_s, enemy_vel_led[:, 1] * flight_s, drop_z], 1)
            flight_s = _norm(meet_rel, axis=1) / speed_ups
        flight_s = np.minimum(flight_s, 3.0)
        meet = eye + meet_rel
        ray_top_z = np.maximum(meet[:, 2], F.known[seats, 2]) + 16.0     # the floor under the meeting point: he does not fall through it
        ray_start = _stack([meet[:, 0], meet[:, 1], ray_top_z], 1).astype(np.float32)
        floor_frac = self._sense_rays(seats, ray_start, np.array([[0, 0, -1.0]], np.float32), 1024.0,
                                      mask=self.sight)[:, 0]                 # (each seat's own trace: SENSE_POINT)
        floor_z = ray_top_z - floor_frac * 1024.0
        meet[:, 2] = np.where(floor_frac < 1.0, np.maximum(meet[:, 2], floor_z + 28.0), meet[:, 2])
        to_meet = meet - eye
        flat_dist = np.hypot(to_meet[:, 0], to_meet[:, 1]) + 1e-6
        yaw_off_deg = np.degrees((np.arctan2(to_meet[:, 1], to_meet[:, 0]) - F.yaw[seats] + np.pi) % (2 * np.pi) - np.pi)
        pitch_off_deg = np.degrees(-np.arctan2(to_meet[:, 2], flat_dist) - F.pitch[seats])
        floor_pitch_deg = np.degrees(-np.arctan2(floor_z + 2.0 - eye[:, 2], flat_dist) - F.pitch[seats])
        yaw_off_deg, pitch_off_deg, floor_pitch_deg = (
            yaw_off_deg + self._aim_vs_world_deg[seats, 0],
            pitch_off_deg + self._aim_vs_world_deg[seats, 1],
            floor_pitch_deg + self._aim_vs_world_deg[seats, 1],
        )
        return dict(yaw_off_deg=yaw_off_deg, pitch_off_deg=pitch_off_deg, floor_pitch_deg=floor_pitch_deg, floor_frac=floor_frac,
                    flight_s=flight_s, meet=meet, place=(np.asarray(meet, np.float32) - np.array([0, 0, 4.0], np.float32)).astype(np.float32))

    @staticmethod
    def _lead_cols(L):
        """the lead's six numbers from _lead's answer: left-right coarse and fine, up-down coarse and fine, the flight time, how far below
        the meeting point the floor under it lies (1: no floor within reach)"""
        yaw_off_deg, pitch_off_deg = L["yaw_off_deg"], L["pitch_off_deg"]
        return _stack(
            [
                _clip(yaw_off_deg / 30.0, -1, 1),
                _clip(yaw_off_deg / 2.0, -1, 1),
                _clip(pitch_off_deg / 15.0, -1, 1),
                _clip(pitch_off_deg / 2.0, -1, 1),
                _clip(L["flight_s"] / 1.5, 0, 2),
                np.where(L["floor_frac"] < 1.0, _clip((L["floor_pitch_deg"] - pitch_off_deg) / 15.0, 0, 1), 1.0),
            ],
            1,
        )

    def _in_grenade_arc(self, F):
        """with the grenade launcher in his hand: how far his view is from the one that lands a grenade where he believes the enemy is
        (the arc itself: _grenade_aim, one computation, read here and by the weapon rows)"""
        out = np.zeros((len(F.pos), 6), np.float32)
        on = (self.weapon == GL) & (self.hp > 0) & (F.visible | (F.since_seen < GL_KNOWN))
        if on.any():
            A = self._grenade_aim(F)
            reach = on & (A["discriminant"] >= 0.0)
            out[:] = self._grenade_cols(A) * reach[:, None] + 0.0   # (+ 0: never -0, 3.0g G1a)
        return out

    def _grenade_aim(self, F):
        """the grenade's arc for every seat (numpy, no trace): the view that lands a grenade at the floor by the enemy's place as he
        knows it (F.known), on the low arc, lofted by 0.2 as the game lofts it -> dict(yaw_off_deg, pitch_off_deg, flight_s, discriminant
        (>= 0: the arc reaches), target_dist (from his eye)); kept for the weapon rows (game/weapon_rows.py). (ex_3.0_3, DEVIATIONS.md 35) A seat whose
        PREDICTS_ENEMY_RIGHT is on: the arc of the game's own grenade (its muzzle, its loft: game/enemy_ahead.py grenade_turn), to the middle of
        his box where he will be when it gets there (shot_meets) for an enemy in view, to the floor by his old place for one out of view"""
        to_target = F.known - np.array([0, 0, 20.0], np.float32) - F.eye       # (the floor at his feet, about)
        flat_dist = np.hypot(to_target[:, 0], to_target[:, 1]) + 1e-6
        speed_ups, gravity = float(P_SPEED[GL]), 800.0
        discriminant = speed_ups ** 4 - gravity * (gravity * flat_dist * flat_dist + 2.0 * to_target[:, 2] * speed_ups * speed_ups)
        # the low arc; the game lofts a grenade by 0.2
        elev_rad = np.arctan2(speed_ups * speed_ups - np.sqrt(np.maximum(discriminant, 0.0)), gravity * flat_dist)
        yaw_off_deg = np.degrees((np.arctan2(to_target[:, 1], to_target[:, 0]) - F.yaw + np.pi) % (2 * np.pi) - np.pi)
        pitch_off_deg = np.degrees(-(elev_rad - 0.2 * np.cos(elev_rad)) - F.pitch)
        flight_s = flat_dist / np.maximum(speed_ups * np.cos(elev_rad), 1.0)
        A = dict(yaw_off_deg=yaw_off_deg, pitch_off_deg=pitch_off_deg, flight_s=flight_s, discriminant=discriminant,
                 target_dist=_norm(to_target, axis=1))
        right = np.nonzero(self.predicts(np.arange(len(yaw_off_deg))))[0]
        if len(right):
            see = right[np.asarray(F.visible, bool)[right]]
            if len(see):
                M = self.shot_meets(F, see, GL)
                at = M["point"] + M["error"]
                A["yaw_off_deg"][see], A["pitch_off_deg"][see] = self.turn_to(F, see, at)[0], np.degrees(M["turn_up"])
                A["flight_s"][see], A["discriminant"][see] = M["flight_s"], np.where(M["reaches"], 0.0, -1.0)
                A["target_dist"][see] = np.linalg.norm(at - np.asarray(F.eye, np.float64)[see], axis=1)
            for i in right[~np.asarray(F.visible, bool)[right]]:
                turn_up, flight, A["discriminant"][i] = grenade_turn(np.asarray(to_target[i], np.float64), float(F.pitch[i]))
                A["pitch_off_deg"][i], A["flight_s"][i] = np.degrees(turn_up), max(flight - PRESTEP_S[GL], DT)
        self._wr_keep("grenade", A)
        return A

    @staticmethod
    def _grenade_cols(A):
        """the grenade arc's six numbers from _grenade_aim's answer (the last: 1, the arc is worked out)"""
        yaw_off_deg, pitch_off_deg = A["yaw_off_deg"], A["pitch_off_deg"]
        return _stack(
            [
                _clip(yaw_off_deg / 30.0, -1, 1),
                _clip(yaw_off_deg / 2.0, -1, 1),
                _clip(pitch_off_deg / 15.0, -1, 1),
                _clip(pitch_off_deg / 2.0, -1, 1),
                _clip(A["flight_s"] / 1.5, 0, 2),
                np.ones(len(yaw_off_deg)),
            ],
            1,
        )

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
