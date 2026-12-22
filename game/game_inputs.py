"""the inputs: observe(), the frame's record (Frame) and some of the groups: methods of the game (DuelEnv)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from inputs_declared import GROUPS  # noqa: E402  (the inputs, by group)

BELIEF_FIRST = "game left and his noise"                     # the first group that reads his belief of the enemy (_v02_update)
ROWS_GROUP = "weapon choice"                                 # (W-230) the group that keeps for the weapon rows (its place and stack, _wr)


class Frame:
    """the frame's shared values, made once per observe() call and read by every block of inputs (a row per seat)"""
    __slots__ = ("seats", "pos", "vel", "ground", "yaw", "pitch", "yaw_cos", "yaw_sin", "rot", "eye", "view_dir", "enemy", "known",
                 "known_for_aim", "visible", "since_seen", "enemy_vel", "reaction_frames", "sight_delay", "items_up", "floors",
                 "near_projectiles", "belief")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
# seats             the number of seats
# pos               his place (feet), units
# vel               his velocity, units a second
# ground            on the ground (1) or not (0)
# yaw, pitch        his view's yaw and pitch, radians
# yaw_cos, yaw_sin  cosine and sine of his yaw
# rot               a function: a world vector into his view's frame (forward, left, up)
# eye               his eye's place, units
# view_dir          his view's direction (unit vector)
# enemy             each seat's enemy (the seat's number)
# known             the enemy's place in his picture of the world: as old as his reaction time, with his error of sight
# known_for_aim     the enemy's place his aim reads (the aim's own error of sight)
# visible           he sees the enemy (as old as his reaction time)
# since_seen        seconds since he last saw or heard him (as old)
# enemy_vel         the enemy's velocity as he reads it (older still: the velocity delay, then the reading's error)
# reaction_frames   his reaction delay, frames (one number, or one a seat)
# sight_delay       with focus on: each seat's delay into the sightings' history, frames ago; else None
# items_up          per seat, each item of his match is there (True) or taken
# floors            the eight floor rays' fractions (the same rays his legs' inputs read)
# near_projectiles  the nearest two enemy projectiles he sees: place, velocity, kind (9 each; _proj)
# belief            his belief of the enemy this frame, as _v02_update left it (before its clocks ran on): a dict


class GameInputsPart:
    """the inputs: observe() and the groups it is built from"""

    def _item_blocks(self, F, slots, exists):
        """the item slots' inputs for many (ids, rank) at once, side by side: one distance table, one sight cone and one call
        of traces (rays_md: the same trace as rays_each, ray by ray).
        exists: per slot, whether its "the map has it" column is made (5 or 6 columns a slot: where (3), [exists], up in view,
        taken in view)"""
        n_seats = self.n
        widths = [6 if e_ else 5 for e_ in exists]
        starts = np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
        out = np.zeros((n_seats, int(starts[-1])), np.float32)
        live = [(b_, np.array(ids), r_) for b_, (ids, r_) in enumerate(slots) if len(ids) > r_]
        if not live:
            return out
        rows = np.arange(n_seats)
        item_dist = _norm(self.item_pos[None, :, :] - F.pos[:, None, :], axis=2)
        # (blocks, seats) the item of each block, per seat
        items = _stack(
            [ids_[item_dist[:, ids_].argmin(1) if r_ == 0 else np.argsort(item_dist[:, ids_], axis=1)[:, r_]] for _, ids_, r_ in live]
        )
        item_place = self.item_pos[items]
        to_item = item_place - F.eye
        item_dist_eye = _norm(to_item, axis=2) + 1e-6
        to_item_dir = (to_item / item_dist_eye[..., None]).astype(np.float32)
        in_cone = ((to_item_dir * F.view_dir).sum(2) > self.fov()[2][:n_seats]) & (item_dist_eye < 1500)
        sees = np.zeros(in_cone.shape, bool)
        in_block, in_seat = np.nonzero(in_cone)                           # only trace toward items in view and in range
        if len(in_block):                                                 # (each seat's own trace: SENSE_POINT, game_sense_trace.py)
            sees[in_block, in_seat] = self._sense_sees(in_seat, F.eye[in_seat], item_place[in_block, in_seat], to_item_dir[in_block, in_seat],
                                                       item_dist_eye[in_block, in_seat], 1500.0, box_call="md")
        is_up = F.items_up[rows[None, :], items]
        for live_idx, (slot, _, _) in enumerate(live):
            block = out[:, starts[slot]:starts[slot + 1]]
            block[:, 0:3] = F.rot(item_place[live_idx] - F.pos) / 1000.0
            if exists[slot]:
                block[:, 3] = 1.0
            block[:, -2] = sees[live_idx] & is_up[live_idx]
            block[:, -1] = sees[live_idx] & ~is_up[live_idx]
        return out

    # ---------------------------------------------------------------- observation
    def observe(self):
        """the inputs of every seat, by group: {group: [seats, its inputs]}, each group's columns in the order game/inputs_declared.py
        declares them; and (3.0e, card 18) the weapon rows, kept on the game as wrows [seats, 9, game/weapon_rows.py WIDTH]; (3.0e,
        change 19) the targets that lead nowhere for him this round, kept as tabsent [seats, len(INTENTS)] bool (target_absent).
        (W-230) The weapon side (the group ROWS_GROUP, the weapon rows and the side tables) is made only where something reads it
        (rows_read: True but on a server whose save reads none of it, server/seat.py ServerGame); where it is not, the group is left out
        of the answer and the rows, their aim points and the side tables are None: nothing else reads what they keep (the group's
        place and stack and its delay line es_stack feed only the rows and the side tables), so every other number is the same"""
        state = self.state
        pos, vel, ground = state[:, :3], state[:, 3:6], state[:, 6]
        n_seats = self.n
        self._en_reset()                                     # (ENEMY_WAY: the hunting seats' slots and rows are made anew each frame)
        self._belief_update()
        self.item_rows.update()                              # (3.1, W-102: every item's belief, kept by the same rule; read by nothing here)
        yaw, pitch = np.radians(self.yaw), np.radians(self.pitch)
        yaw_cos, yaw_sin = np.cos(yaw), np.sin(yaw)

        def rot(v):
            fwd, left, up = yaw_cos * v[:, 0] + yaw_sin * v[:, 1], -yaw_sin * v[:, 0] + yaw_cos * v[:, 1], v[:, 2]
            out = np.empty((len(fwd), 3), np.result_type(fwd, left, up))     # (np.stack's own result, made without it)
            out[:, 0], out[:, 1], out[:, 2] = fwd, left, up
            return out
        wall_dirs = self.wall_dirs
        wall_ray_dirs = _stack(
            [
                yaw_cos[:, None] * wall_dirs[None, :, 0] - yaw_sin[:, None] * wall_dirs[None, :, 1],
                yaw_sin[:, None] * wall_dirs[None, :, 0] + yaw_cos[:, None] * wall_dirs[None, :, 1],
                np.zeros((n_seats, N_WALL), np.float32),
            ],
            2,
        )
        walls = self.w.rays_each(pos, wall_ray_dirs, 512.0)
        self.walls = walls
        floor_offsets = _stack(
            [
                yaw_cos[:, None] * self.floor_off[None, :, 0] - yaw_sin[:, None] * self.floor_off[None, :, 1],
                yaw_sin[:, None] * self.floor_off[None, :, 0] + yaw_cos[:, None] * self.floor_off[None, :, 1],
            ],
            2,
        )
        floor_starts = np.concatenate([pos[:, None, :2] + floor_offsets, np.repeat(pos[:, None, 2:3], N_FLOOR, 1)], 2)
        floors = self.w.rays(floor_starts.reshape(-1, 3).astype(np.float32), np.array([[0, 0, -1.0]], np.float32), 256.0).reshape(
            n_seats, N_FLOOR
        )
        self._input_rays = (pos.copy(), self.yaw.copy(), self.walls, floors, floor_starts)    # (the rays his legs' inputs trace: _legs_pre)
        eye = self._eye(state)
        view_dir = _stack([np.cos(pitch) * yaw_cos, np.cos(pitch) * yaw_sin, -np.sin(pitch)], 1)
        self._own_eye, self._own_view_dir = eye, view_dir
        enemy = self.foe
        # Reaction time: what the player knows about the opponent (where, how fast, visible or not) is
        # REACT_FRAMES old. The player's own view is current, so the crosshair-to-enemy readings respond to
        # mouse movement immediately, as on a real screen.
        self.opp_hist.append((self.known.copy(), self.acquired.copy(), vel[enemy].copy(), self.seen_t.copy()))
        # How the enemy is MOVING is read later than where he is: a person follows steady movement
        # closely but needs about 200 ms to pick up a change of direction. So a well-timed reversal shakes the aim.
        hist_len = max(self.react_frames + FOCUS_LOSS, self.vel_frames) + 1
        while len(self.opp_hist) > hist_len:
            self.opp_hist.pop(0)
        if np.asarray(self.seat("NOISE_DELAYED"), bool).any():   # (3.0d, NOISE_DELAYED) every other player's last known place, kept as
            kh_ = getattr(self, "_known2_hist", None)            # long as the delay, for "made a noise near a believed enemy"
            if kh_ is None:
                kh_ = self._known2_hist = []
            kh_.append(self.known2.copy())
            while len(kh_) > hist_len:
                kh_.pop(0)
        known, visible, _, since_seen = self.opp_hist[max(0, len(self.opp_hist) - 1 - self.react_frames)]
        reaction_frames = self.react_frames if self.react_seat is None else self.react_seat     # one number, or one a seat
        if self.react_seat is not None:                      # ... each seat by its own delay (react_frames is the largest)
            seat_pick = np.maximum(0, len(self.opp_hist) - 1 - reaction_frames)
            known, visible, since_seen = (_hist_pick(self.opp_hist, j_, seat_pick) for j_ in (0, 1, 3))
        if self.focus_on:                                    # the delay per player: sharp while focus lasts, then dull
            self.focus = np.where(self.acquired, self.focus - DT, self.focus + FOCUS_REFILL * DT)
            self.focus = _clip(self.focus, -0.5, FOCUS_SECS).astype(np.float32)
            focus_gain = self._sa("AIM2_FOCUS_GAIN")
            focus_gain = (np.asarray(focus_gain).astype(np.int64) if np.ndim(focus_gain) else int(focus_gain))
            delay_frames = reaction_frames + np.where(self.focus > 0, -focus_gain, FOCUS_LOSS)
            delay_frames = np.where(self.script == 0, np.maximum(delay_frames, 1), reaction_frames)
            hist_n = len(self.opp_hist)
            focus_pick = np.maximum(0, hist_n - 1 - delay_frames)
            rows = np.arange(n_seats)
            known = _hist_pick(self.opp_hist, 0, focus_pick, rows)
            visible = _hist_pick(self.opp_hist, 1, focus_pick, rows)
            since_seen = _hist_pick(self.opp_hist, 3, focus_pick, rows)
        enemy_vel = self.opp_hist[max(0, len(self.opp_hist) - 1 - self.vel_frames)][2]
        self._delay_history_frames = self.react_frames + FOCUS_LOSS + 1
        delays = (delay_frames if self.focus_on else np.broadcast_to(np.asarray(reaction_frames, np.int64), (n_seats,)))
        self.sight_delay_frames = np.asarray(delays, np.int64).copy()   # (W-128: how old his seen place is this frame, frames: the weapon rows)
        # (ex_3.0_3, DEVIATIONS.md 36) his reading of the enemy's speed is never newer than his sight of him, for a seat whose PREDICTS_ENEMY_RIGHT is on:
        # on a frame his focus is spent the place is a frame older than vel_frames, and the speed told one frame of an enemy no longer in view
        self.vel_age_frames = np.where(self.predicts(np.arange(n_seats)), np.maximum(self.sight_delay_frames, self.vel_frames), self.vel_frames)
        older = np.nonzero(self.vel_age_frames > self.vel_frames)[0]
        if len(older):
            enemy_vel = np.array(enemy_vel)
            enemy_vel[older] = _hist_pick(self.opp_hist, 2, np.maximum(0, len(self.opp_hist) - 1 - self.vel_age_frames[older]), older)
        self._sight_delay_rows = np.clip(self._delay_history_frames - 1 - np.asarray(delays, np.int64), 0, self._delay_history_frames - 1)
        self._sm_note(enemy, reaction_frames, focus_pick if self.focus_on else None)
        enemy_vel = self._vel_percept(enemy_vel)
        self.ear_t += DT
        self.resp_t += DT
        self.it_t += DT                                      # the memory aids (the group "memory") keep their own time here, so the
        self.e_life += DT                                    # game-server plugin, which does not call step(), has them too
        self.life_t += DT
        seats_seeing = np.nonzero(visible)[0]
        # the weapon seen in the enemy's hands
        self.e_got[seats_seeing, self._slot(enemy[seats_seeing]), 2 + (self._enemy_as_seen["weapon"][seats_seeing])] = 1.0
        known_for_aim, known = self._sight_error(known, eye, visible, n_seats, reaction_frames, focus_pick if self.focus_on else None)
        to_aim = known_for_aim + np.array([0, 0, 4.0], np.float32) - eye
        aim_flat = np.hypot(to_aim[:, 0], to_aim[:, 1]) + 1e-6
        to_known = known + np.array([0, 0, 4.0], np.float32) - eye
        known_flat = np.hypot(to_known[:, 0], to_known[:, 1]) + 1e-6
        self._aim_vs_world_deg = _stack(
            [
                np.degrees(
                    (np.arctan2(to_aim[:, 1], to_aim[:, 0]) - np.arctan2(to_known[:, 1], to_known[:, 0]) + np.pi) % (2 * np.pi) - np.pi
                ),
                np.degrees(-np.arctan2(to_aim[:, 2], aim_flat) + np.arctan2(to_known[:, 2], known_flat)),
            ],
            1,
        ).astype(np.float32)
        F = Frame(
            seats=n_seats,
            pos=pos,
            vel=vel,
            ground=ground,
            yaw=yaw,
            pitch=pitch,
            yaw_cos=yaw_cos,
            yaw_sin=yaw_sin,
            rot=rot,
            eye=eye,
            view_dir=view_dir,
            enemy=enemy,
            known=known,
            known_for_aim=known_for_aim,
            visible=visible,
            since_seen=since_seen,
            enemy_vel=enemy_vel,
            reaction_frames=reaction_frames,
            sight_delay=focus_pick if self.focus_on else None,
            items_up=np.repeat(self.item_up, self.G, axis=0),
            floors=floors,
        )
        self._projectiles_beyond_two = None                                      # (the projectiles beyond the nearest two, for the projectiles' group)
        F.near_projectiles, self._projectiles_beyond_two = self._proj(F)
        self._wr = {}                                        # (3.0e, card 18: what the groups keep for the weapon rows, this frame)
        out = {}
        rows_read = self.rows_read
        for group in GROUPS:                                     # each group's function, in the declarations' order
            if group.name == BELIEF_FIRST:  # his belief of the enemy brought up to this frame (_v02_update), before the
                self._v02_update(F)                          # first group that reads it (as the inputs' old order had it)
            if group.name == ROWS_GROUP and not rows_read:   # (W-230: read by nobody, nor the rows it keeps for)
                continue
            out[group.name] = getattr(self, group.function)(F).astype(np.float32)
        if rows_read:
            self.wrows = self._weapon_rows(F)                # (3.0e, card 18) the nine weapon rows a seat (game/weapon_rows.py)
            self._side_tables(F, out)                        # (3.0f S1) with a seat's SIDE_TABLES on: the fair records, erows, sit (game/situation.py)
        else:                                                # (W-230: what the rows and the side tables make, made by nobody here)
            self.wrows = self.waim = self.wr_seen = self.wr_now = self.wr_pitch0 = None
            self.waim_floor = self.wrows_add = self.wrows_known = None
            self.erows = self.erows_known = self.sit = self.sit_known = None
        self.tabsent = self.target_absent()                  # (3.0e, change 19) the targets that lead nowhere for him this round, beside the
        return out                                           # inputs of the same frame (the network's target mask reads it)

    def _sight_error(self, known, eye, visible, n_seats, reaction_frames, focus_pick):
        """the enemy's place as his sight reads it, from the place he knows (known, as old as his reaction time): the
        sight error (a drifting error of PERCEPT_SIGMA times the size term, with the flinch and the slip and off-centre
        terms of AIM2; a fast crossing target judged worse by PERCEPT_SPEED), then the range error. Returns the aim's place
        and the world picture's place (the share AIM2_SPLIT_W of the error left out of it). eye: his eye; visible: he sees
        the enemy; n_seats: the seats; reaction_frames: his reaction delay, frames; focus_pick: with focus on, each seat's pick into the
        sightings' history, else None. Changes on the game: the AIM2 history (_aim2_note), flinch, bearing, bearing_ok,
        percept, the range error (_range_percept); draws from the match's dice."""
        known_world = None                                       # the world picture's place, apart from the aim's
        self._aim2_note(eye, n_seats)
        sigma_deg = self._sa("PERCEPT_SIGMA")                     # (one a seat in a check that seats two aim models; else the setting)
        size_a, size_b = self._sa("AIM3_SIZE_A"), self._sa("AIM3_SIZE_B")
        if np.any(np.asarray(size_b) != 0.0) or np.any(np.asarray(size_a) != 1.0):
            size_deg = np.minimum(np.degrees(np.arctan2(15.0, np.linalg.norm(known - eye, axis=1) + 1e-6)), AIM3_SIZE_MAX)
            sigma_deg = (np.asarray(sigma_deg, np.float64) * (size_a + size_b * size_deg)).astype(np.float32)
        if np.any(np.asarray(sigma_deg) > 0):                     # the enemy is seen a little off from where he is
            keep_share = math.exp(-DT / PERCEPT_TAU)
            flinch_tau = self._sa("FLINCH_TAU")
            self.flinch = (self.flinch * (math.exp(-DT / flinch_tau) if not np.ndim(flinch_tau) else np.exp(-DT / flinch_tau))).astype(
                np.float32
            )
            aim2_w = self._sa("AIM2_W")
            zoom_scale = np.where(np.asarray(self.zoom, bool)[:n_seats], ZOOM, 1.0)
            base_sigma = sigma_deg * (np.where(self.focus[:n_seats] > 0, self._sa("AIM2_FOCUS_SIG"), 1.0) if self.focus_on else 1.0)
            aim2_err_deg = (self._aim2_err(n_seats, focus_pick, reaction_frames) * aim2_w)
            err_zoom = (1.0 - aim2_w * (1.0 - zoom_scale))     # (AIM2_W 0: the flinch and the slip terms not scaled by the zoom)
            sigma = (base_sigma * zoom_scale + (self.flinch + aim2_err_deg) * err_zoom)[:, None]
            speed_gain = self._sa("PERCEPT_SPEED")
            if np.any(np.asarray(speed_gain) > 0):                 # a target that crosses the view fast is judged worse
                to_enemy = known - eye
                bearing = _stack(
                    [
                        np.degrees(np.arctan2(to_enemy[:, 1], to_enemy[:, 0])),
                        np.degrees(np.arctan2(to_enemy[:, 2], np.hypot(to_enemy[:, 0], to_enemy[:, 1]) + 1e-6)),
                    ],
                    1,
                ).astype(np.float32)
                bearing_dyaw = (bearing[:, 0] - self.bearing[:, 0] + 180.0) % 360.0 - 180.0
                cross_speed = np.hypot(bearing_dyaw, bearing[:, 1] - self.bearing[:, 1]) / DT * (visible & self.bearing_ok)
                weapon = np.asarray(self.weapon)[:len(cross_speed)]
                speed_cap = np.where(
                    weapon == RG,
                    PERCEPT_SPEED_MAX_RG or PERCEPT_SPEED_MAX,
                    np.where(weapon == LG, PERCEPT_SPEED_MAX_LG or PERCEPT_SPEED_MAX, PERCEPT_SPEED_MAX),
                ).astype(np.float32)
                sigma = sigma + (np.minimum(speed_gain * cross_speed, speed_cap) * ((1.0 - aim2_w)))[:, None]
                self.bearing, self.bearing_ok = bearing, visible.copy()
            self.percept = (
                keep_share * self.percept + math.sqrt(1.0 - keep_share * keep_share) * sigma * self.dice_n("sight error", np.arange(n_seats), 2)
            ).astype(np.float32)
            to_known = known - eye
            flat_dist = np.hypot(to_known[:, 0], to_known[:, 1]) + 1e-6
            dist_units = _norm(to_known, axis=1)
            off_units = np.tan(np.radians(self.percept)) * dist_units[:, None] * (visible & (self.script == 0))[:, None]
            known_shift = _stack(
                [-to_known[:, 1] / flat_dist * off_units[:, 0], to_known[:, 0] / flat_dist * off_units[:, 0], off_units[:, 1]], 1
            ).astype(np.float32)
            split_w = self._sa("AIM2_SPLIT_W")
            known_world = (known + ((1.0 - split_w) if not np.ndim(split_w) else (1.0 - split_w)[:, None]) * known_shift).astype(np.float32)
            known = known + known_shift
        if known_world is None:
            known_world = known.copy()
        known = self._range_percept(known, eye, visible)
        known_world = (known_world + (known_world - eye) * self._rf_g[:, None]).astype(np.float32)
        return known, known_world

    def _in_keys_held_and_waits(self, F):
        """the inputs of N_30C: the frames each finger, the mouse button and the weapon key must still wait (/ 4), walk and fire
        held. Reads only."""
        n_seats = self.n
        out = np.zeros((n_seats, N_30C), np.float32)
        wait_left = lambda hold, since: np.clip(np.maximum(0, hold - 1 - np.asarray(since, np.int64)) / 4.0, 0.0, 2.0)   # noqa: E731
        out[:, 0:5] = wait_left(FINGER_HOLD[None, :], self.key_hold[:n_seats])
        out[:, 5] = wait_left(self.seat("FIRE_HOLD")[:n_seats], self.mouse_hold[:n_seats, 0])     # (each seat's fire hold)
        wkey_hold = getattr(self, "wkey_hold", None)
        out[:, 6] = wait_left(
            4, wkey_hold[:n_seats] if (wkey_hold is not None and len(wkey_hold) >= n_seats) else np.full(n_seats, 4, np.int64)
        )
        out[:, 7] = np.asarray(self.walk_last[:n_seats], bool)
        out[:, 8] = np.asarray(self.fire_last[:n_seats], bool)
        return out

    def _in_where_the_brain_expects_the_enemy(self, F):
        """the inputs of N_AH: for 1, 2 and 4 s the brain's place of the enemy from his eye (forward, left, up in
        his yaw; its distance; thousands of units), then that there is an answer. Reads only; keeps nothing."""
        n_seats = self.n
        out = np.zeros((n_seats, N_AH), np.float32)
        brain_future = getattr(self, "brain_fut", None)
        if brain_future is None or len(brain_future) < n_seats:
            return out
        has_answer = np.asarray(getattr(self, "brain_ok", np.zeros(n_seats, bool)), bool)[:n_seats].astype(np.float32)
        # (F.yaw is in radians already: the old game turned these places by his yaw read as degrees, about a right angle wrong; right for a seat whose
        # PREDICTS_ENEMY_RIGHT is on, DEVIATIONS.md 36)
        yaw_rad = np.asarray(F.yaw, np.float64)[:n_seats]
        turn_rad = np.where(self.predicts(np.arange(n_seats)), yaw_rad, np.radians(yaw_rad))
        turn_cos, turn_sin = np.cos(turn_rad), np.sin(turn_rad)
        eye64 = np.asarray(F.eye, np.float64)[:n_seats]
        for step in range(3):
            to_place = np.asarray(brain_future[:n_seats, step], np.float64) - eye64
            out[:, 4 * step] = (turn_cos * to_place[:, 0] + turn_sin * to_place[:, 1]) / 1000.0 * has_answer
            out[:, 4 * step + 1] = (-turn_sin * to_place[:, 0] + turn_cos * to_place[:, 1]) / 1000.0 * has_answer
            out[:, 4 * step + 2] = to_place[:, 2] / 1000.0 * has_answer
            out[:, 4 * step + 3] = np.hypot(to_place[:, 0], to_place[:, 1]) / 1000.0 * has_answer
        out[:, 12] = has_answer
        return out

    def _in_fight_options(self, F):
        """the inputs of N_FG: the fight option he took, its two points (where to go, where to look) from his view, how long he
        has been on his goal, the fight network's scores. Reads only; keeps nothing (the
        belief's reading counters are put back as they were)."""
        n_seats = self.n
        out = np.zeros((n_seats, N_FG), np.float32)
        option = self.fgt_k[:n_seats]
        for opt in range(4):
            out[:, opt] = option == opt + 1
        brain_read = self.stats.get("brain_read")  # (its reading of the belief counts no reader: the counters as without it)
        brain_read = None if brain_read is None else np.copy(brain_read)
        believed, believed_ok = self._bel_base("hunt", np.zeros(0, np.int64)) if option.any() else (None, None)
        if brain_read is not None:
            self.stats["brain_read"] = brain_read
        else:
            self.stats.pop("brain_read", None)
        if believed is None:
            believed, believed_ok = np.zeros((n_seats, 3), np.float32), np.zeros(n_seats, bool)
        believed, believed_ok = np.asarray(believed, np.float32)[:n_seats], np.asarray(believed_ok, bool)[:n_seats]
        on_him = option == 1
        go_point = np.where(on_him[:, None], believed, self.cmb_rt[:n_seats])
        go_ok = np.where(on_him, believed_ok, (option > 1) & self.cmb_ok[:n_seats])
        look_point = np.where(on_him[:, None], believed, self.cmb_lk[:n_seats])
        look_ok = np.where(on_him, believed_ok, (option > 1) & self.cmb_lok[:n_seats])
        for col, point, point_ok, with_height in ((4, go_point, go_ok, True), (10, look_point, look_ok, False)):
            yaw_off_deg, pitch_off_deg = self._aim_at(F.eye, point, F.yaw, F.pitch)
            point_on = point_ok.astype(np.float32)
            out[:, col] = np.sin(np.radians(yaw_off_deg)) * point_on
            out[:, col + 1] = np.cos(np.radians(yaw_off_deg)) * point_on
            out[:, col + 2] = np.clip(pitch_off_deg / 90.0, -1.0, 1.0) * point_on
            out[:, col + 3] = np.minimum(np.linalg.norm(point - F.eye, axis=1) / 2000.0, 2.0) * point_on
            if with_height:
                out[:, col + 4] = np.clip((point[:, 2] - F.pos[:, 2]) / 200.0, -3.0, 3.0) * point_on
                out[:, col + 5] = point_on
            else:
                out[:, col + 4] = point_on
        on_goal = self.intent[:n_seats] > 0
        out[:, 15] = np.where(on_goal, np.minimum(self.intent_t[:n_seats] / 10.0, 2.0), 0.0)
        scores = np.asarray(self.fg_score, np.float32)
        if len(scores) == n_seats:
            out[:, 16:20] = np.clip(scores, -5.0, 5.0)
        return out * np.float32(FG_IN_G)

    def _in_yellow_armor_timers(self, F):
        """the inputs of N_YT: the yellow armors' timers from the item belief. Reads only; keeps nothing."""
        n_seats = self.n
        out = np.zeros((n_seats, N_YT), np.float32)
        if not self.route_item:
            return out
        for slot, label in enumerate(("YA", "YA2")):
            if label not in self.route_goal:
                continue
            goal = self.route_goal.index(label)
            if goal >= self.bel_t.shape[1]:
                continue
            since_taken_s = self.bel_t[:n_seats, goal]
            known = (since_taken_s < 90.0).astype(np.float32)
            out[:, 2 * slot] = known
            out[:, 2 * slot + 1] = np.minimum(np.maximum(since_taken_s, 0.0) / 25.0, 2.0) * known
        return out
