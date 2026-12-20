"""the inputs made from his belief of the enemy: the rocket aim and the splash places it makes: methods of the game (DuelEnv). Every
trace here is a sense: each seat's own (SENSE_POINT, game/game_sense_trace.py)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
import rocket_flight as RF  # noqa: E402
from enemy_ahead import arrives  # noqa: E402


class GameInputsBeliefPart:
    """the rocket aim (and with it the splash places)"""

    def _backstop_frac(self, who, own_eye, aim_dir):
        """[len(who)] the share of RAIM_FAR (4096 units) a line from each seat's eye along his view runs before it meets a wall or a floor
        (each seat's own trace: SENSE_POINT): where a rocket fired now would burst. One computation, read by the rocket aim and by the
        weapon rows' own splash (game/weapon_rows.py)"""
        return self._sense_rays_each(who, own_eye, np.asarray(aim_dir)[:, None, :], RAIM_FAR, mask=self.sight)[:, 0]

    def _rl_floor_keep(self, seats, yaw_off_deg, pitch_off_deg, floor_point=None):
        """(the weapon rows) the rocket's floor aim point's left-right and up-down error (degrees) for these seats, kept for
        game/weapon_rows.py: the seats it is made for (seen, or believed and clear) are its "floor point known"; (3.0f S1) and the floor
        point itself [k, 3] (the floor point's square, game/weapon_rows.py waim_floor)
        """
        kept = self.__dict__.setdefault("_wr", {}).get("rl floor")
        if kept is None:
            kept = (np.zeros((self.n, 2), np.float64), np.zeros(self.n, bool))
            self._wr_keep("rl floor", kept)
        kept[0][seats, 0], kept[0][seats, 1], kept[1][seats] = yaw_off_deg, pitch_off_deg, True
        if floor_point is not None and np.asarray(self.seat("SIDE_TABLES"), bool).any():     # (3.0f S1: only for the side tables)
            pts = self.__dict__["_wr"].get("rl floor point")
            if pts is None:
                pts = np.zeros((self.n, 3), np.float64)
                self._wr_keep("rl floor point", pts)
            pts[seats] = floor_point

    def rocket_floor_seen(self, F, seen_seats, eyes, enemy_place):
        """(3.0f S1) the rocket's floor aim point for an enemy he has noticed in view: the floor under where the enemy will be when a
        rocket fired now gets there (his place as he knows it, his velocity as he reads it, gravity while he is in the air), with his aim's
        own sight error (_aim_vs_world_deg). The group "rocket aim" (_rocket_aim_in_view) and the weapon rows (game/weapon_rows.py, a seat
        without the launcher in hand) call this one computation. seen_seats: the seats (indices); eyes: their eyes [k, 3] float32;
        enemy_place: the enemy's place as each knows it (F.known) [k, 3] float32 -> dict(meet, floor_z, floor_found, flight_s,
        floor_point [k, 3], yaw_off_deg, pitch_off_deg, error [k, 3]: his sight error in the two, 0 where PREDICTS_ENEMY_RIGHT is off). Seat by seat; reads only (traces: each seat's own, SENSE_POINT). (ex_3.0_3, DEVIATIONS.md
        35) A seat whose PREDICTS_ENEMY_RIGHT is on: the floor under the enemy on his path when the game's own rocket gets to it
        (game/enemy_ahead.py shot_meets, floor); off: _rocket_floor_straight, the sum they trained with, which leaves the sight delay out"""
        seen_seats = np.asarray(seen_seats, np.int64)
        right = self.predicts(seen_seats)
        if not right.any():
            return dict(self._rocket_floor_straight(F, seen_seats, eyes, enemy_place), error=np.zeros((len(seen_seats), 3)))
        k = len(seen_seats)                                  # (the kinds of number _rocket_floor_straight gives: a seat's do not depend on the others')
        out = dict(meet=np.zeros((k, 3), np.float32), floor_z=np.zeros(k, np.float32), floor_found=np.zeros(k, bool), flight_s=np.zeros(k, np.float32),
                   floor_point=np.zeros((k, 3), np.float32), yaw_off_deg=np.zeros(k), pitch_off_deg=np.zeros(k), error=np.zeros((k, 3)))
        off = np.nonzero(~right)[0]
        if len(off):
            for nm, v in self._rocket_floor_straight(F, seen_seats[off], eyes[off], enemy_place[off]).items():
                out[nm][off] = v
        on = np.nonzero(right)[0]
        M = self.shot_meets(F, seen_seats[on], RL, floor=True)
        out["meet"][on] = M["place"] + np.array([0.0, 0.0, float(MINS[2])])        # (his feet)
        out["floor_found"][on], out["flight_s"][on], out["floor_point"][on] = M["floor_found"], M["flight_s"], M["point"]
        out["error"][on] = M["error"]
        out["floor_z"][on] = np.where(M["floor_found"], M["floor_z"], out["meet"][on, 2])
        out["yaw_off_deg"][on], out["pitch_off_deg"][on] = self.turn_to(F, seen_seats[on], M["point"] + M["error"])
        return out

    def _rocket_floor_straight(self, F, seen_seats, eyes, enemy_place):
        """rocket_floor_seen for a seat whose PREDICTS_ENEMY_RIGHT is off: his seen place led over the flight alone (AIM5_LEAD's share of the
        reaction delay, 0 in this game, before it), three rounds of the flight's time from his eye, gravity while the enemy is in the air"""
        enemy_vel = F.enemy_vel[seen_seats].astype(np.float32)
        in_air = self._enemy_as_seen["air"][seen_seats]
        feet = enemy_place - np.array([0, 0, 24.0], np.float32)
        aim5_lead_share = np.asarray(self._sa("AIM5_LEAD"), np.float64)
        if np.any(aim5_lead_share > 0):
            react_frames_seen = self.react_frames if self.react_seat is None else np.asarray(self.react_seat)[seen_seats]
            lead_share_seen = aim5_lead_share[seen_seats] if np.ndim(aim5_lead_share) else aim5_lead_share
            aim5_lead_s = (np.asarray(lead_share_seen, np.float64) * np.asarray(react_frames_seen, np.float64) * DT).astype(
                np.float32
            ) * np.ones(len(seen_seats), np.float32)
            feet = (
                feet
                + _stack(
                    [
                        enemy_vel[:, 0] * aim5_lead_s,
                        enemy_vel[:, 1] * aim5_lead_s,
                        np.where(in_air, enemy_vel[:, 2] * aim5_lead_s - 400.0 * aim5_lead_s * aim5_lead_s, 0.0),
                    ],
                    1,
                )
            ).astype(np.float32)
            enemy_vel = _stack(
                [enemy_vel[:, 0], enemy_vel[:, 1], np.where(in_air, enemy_vel[:, 2] - 800.0 * aim5_lead_s, enemy_vel[:, 2])], 1
            ).astype(np.float32)
        rocket_speed = float(P_SPEED[RL])
        flight_s = _norm(feet - eyes, axis=1) / rocket_speed
        for _ in range(3):                                   # the flight time and his place by then, each from the other
            flight_s = np.minimum(flight_s, 3.0)
            drop_z = np.where(in_air, enemy_vel[:, 2] * flight_s - 400.0 * flight_s * flight_s, 0.0)
            meet = feet + _stack([enemy_vel[:, 0] * flight_s, enemy_vel[:, 1] * flight_s, drop_z], 1)
            aim_z = np.minimum(meet[:, 2], feet[:, 2])           # (aimed at the floor: no higher than his feet now)
            flight_s = _norm(_stack([meet[:, 0], meet[:, 1], aim_z], 1) - eyes, axis=1) / rocket_speed
        flight_s = np.minimum(flight_s, 3.0)
        drop_z = np.where(in_air, enemy_vel[:, 2] * flight_s - 400.0 * flight_s * flight_s, 0.0)
        meet = (feet + _stack([enemy_vel[:, 0] * flight_s, enemy_vel[:, 1] * flight_s, drop_z], 1)).astype(np.float32)
        ray_top_z = np.maximum(meet[:, 2], feet[:, 2]) + 40.0
        ray_start = _stack([meet[:, 0], meet[:, 1], ray_top_z], 1).astype(np.float32)
        floor_frac = self._sense_rays(seen_seats, ray_start, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        floor_found = floor_frac < 1.0
        floor_z = np.where(floor_found, ray_top_z - floor_frac * 1024.0, meet[:, 2])
        floor_point = _stack([meet[:, 0], meet[:, 1], floor_z + PF_LIFT], 1).astype(np.float32)
        yaw_off_deg, pitch_off_deg = self._aim_at(eyes, floor_point, F.yaw[seen_seats], F.pitch[seen_seats])
        yaw_off_deg, pitch_off_deg = yaw_off_deg + self._aim_vs_world_deg[seen_seats, 0], pitch_off_deg + self._aim_vs_world_deg[seen_seats, 1]
        return dict(meet=meet, floor_z=floor_z, floor_found=floor_found, flight_s=flight_s, floor_point=floor_point,
                    yaw_off_deg=yaw_off_deg, pitch_off_deg=pitch_off_deg)

    def rocket_floor_believed(self, F, seats, eyes, believed):
        """(3.0f S1) the rocket's floor aim point under the believed place of an enemy out of view: the floor straight under it (1024 units
        down from 16 above it; none found: 24 below it), lifted PF_LIFT, and whether the line from his eye to it is clear. The group
        "rocket aim" (_rocket_aim_believed) and the weapon rows (game/weapon_rows.py) call this one computation. seats: the seats; eyes
        [k, 3] float32; believed: the believed place [k, 3] float32 -> dict(floor_frac, floor_found, floor_z, floor_point [k, 3], clear
        [k] bool, yaw_off_deg, pitch_off_deg (from his view to the point; read where clear)). Seat by seat; reads only"""
        ray_start = (believed + np.array([0.0, 0.0, 16.0], np.float32)).astype(np.float32)
        floor_frac = self._sense_rays(seats, ray_start, np.array([[0.0, 0.0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        floor_found = floor_frac < 1.0
        floor_z = np.where(floor_found, ray_start[:, 2] - floor_frac * 1024.0, believed[:, 2] - 24.0)
        floor_point = _stack([believed[:, 0], believed[:, 1], floor_z + PF_LIFT], 1).astype(np.float32)
        floor_clear = self._v02_clear(eyes, floor_point)
        right = np.nonzero(self.predicts(seats))[0]          # (ex_3.0_3, DEVIATIONS.md 36: a rocket fired at it bursts by it, not short of it nor beyond)
        if len(right):
            floor_clear = np.asarray(floor_clear, bool).copy()
            floor_clear[right] = self.rocket_gets_there(np.asarray(seats)[right], eyes[right], floor_point[right])
        clear_rows = np.nonzero(floor_clear > 0.5)[0]
        yaw_off_deg, pitch_off_deg = np.zeros(len(seats)), np.zeros(len(seats))
        if len(clear_rows):
            clear_seats = np.asarray(seats)[clear_rows]
            yaw_off_deg, pitch_off_deg = self._aim_at(eyes[clear_rows], floor_point[clear_rows], F.yaw[clear_seats], F.pitch[clear_seats])
        return dict(floor_frac=floor_frac, floor_found=floor_found, floor_z=floor_z, floor_point=floor_point, clear=floor_clear,
                    yaw_off_deg=yaw_off_deg, pitch_off_deg=pitch_off_deg)

    def _in_rocket_aim(self, F):
        """the inputs of N_RAIM: with the rocket launcher in his hand, the backstop (where a rocket fired along his view would
        burst); with the enemy believed out of view, the floor aim point under the believed place (_rocket_aim_believed, which
        also makes the splash places' inputs); with the enemy in view, the floor aim point and the nearest wall by it
        (_rocket_aim_in_view). Changes on the game: _splash_places (the splash places' inputs, read by _in_splash_places)."""
        n_seats = self.n
        out = np.zeros((n_seats, N_RAIM), np.float32)
        self._splash_places = np.zeros((n_seats, 4), np.float32)
        who = np.nonzero((self.weapon[:n_seats] == RL) & (self.hp[:n_seats] > 0))[0]    # (the rocket launcher in his hand, alive)
        if not len(who):
            return out
        own_eye = F.eye[who].astype(np.float32)
        aim_dir = F.view_dir[who].astype(np.float32)
        known_who = F.known[who].astype(np.float32)
        sees = np.asarray(F.visible, bool)[who]
        # ---- the backstop: where a rocket fired now along his view would burst
        backstop_frac = self._backstop_frac(who, own_eye, aim_dir)
        self._wr_keep("backstop", (who, backstop_frac))     # (read again by the weapon rows' own splash: game/weapon_rows.py)
        backstop_dist = backstop_frac * RAIM_FAR
        backstop = own_eye + aim_dir * backstop_dist[:, None]
        out[who, 0] = 1.0
        out[who, 1] = np.minimum(backstop_dist / 2000.0, 2.0)
        out[who, 2] = _clip((backstop[:, 2] - own_eye[:, 2]) / 300.0, -1.0, 1.0)
        aim_known = known_who if F.known_for_aim is None else F.known_for_aim[who].astype(np.float32)   # the aim's place
        at_burst = known_who
        right = np.nonzero(sees & self.predicts(who))[0]     # (ex_3.0_3, DEVIATIONS.md 35: the enemy where he will be when that rocket is there)
        if len(right):
            at_burst = known_who.copy()
            at_burst[right] = self.enemy_ahead(F, who[right], arrives(RL, np.asarray(backstop_dist, np.float64)[right]), aim=False)
        out[who, 3] = _clip((backstop_dist - _norm(at_burst - own_eye, axis=1)) / 500.0, -1.0, 1.0) * sees
        out[who, 4] = _clip(1.0 - _norm(backstop - aim_known, axis=1) / P_RADIUS[RL], 0.0, 1.0) * sees * (backstop_frac < 1.0)
        if len(right):                                       # (... by the game's own splash, measured to his box, 0 behind a wall; 1: on him)
            L = self.rocket_meets_him(F, who[right], aim_dir[right], np.asarray(backstop_dist, np.float64)[right])
            out[who[right], 4] = np.clip(1.0 - L["dist"] / P_RADIUS[RL], 0.0, 1.0) * (L["points"] > 0) * ((backstop_frac[right] < 1.0) | L["direct"])
        self._rocket_aim_believed(F, out, who, sees, own_eye, backstop, backstop_frac)
        self._rocket_aim_in_view(F, out, who, sees, own_eye, known_who)
        return out

    def _rocket_aim_believed(self, F, out, who, sees, own_eye, backstop, backstop_frac):
        """the rocket aim's part for a believed enemy out of view (believed under 2.5 s ago): the floor aim point under the
        believed place (columns 4 to 13 of out, weighted by the belief's age) and the best point by a lip or a corner to splash
        him (self._splash_places, the group "splash places"). out: the group's block, filled in place; who: the seats with the rocket
        launcher; sees: of those, who sees the enemy; own_eye: their eyes; backstop, backstop_frac: where a rocket along the
        view would burst, and that ray's fraction. Changes on the game: _splash_places; the belief's reading counters (_bel_src)."""
        n_seats = self.n
        bel_src, bel_src_ok = self._bel_src("splash24", who[~sees])
        bel_ok = np.asarray(bel_src_ok if bel_src_ok is not None else np.zeros(n_seats, bool), bool)
        age_all_s = np.asarray(getattr(self, "v02_bt_now", np.full(n_seats, 99.0, np.float32)), np.float32)
        unseen = np.nonzero(~sees)[0]
        unseen = unseen[bel_ok[who[unseen]] & (age_all_s[who[unseen]] < 2.5)]
        if len(unseen):
            unseen_seats = who[unseen]
            eyes, bursts, burst_frac = own_eye[unseen], backstop[unseen], backstop_frac[unseen]
            believed = np.asarray(self.v02_bel if bel_src is None else bel_src, np.float32)[unseen_seats]
            belief_age_s = age_all_s[unseen_seats]
            belief_gain = float(RAIM_BELIEF)
            belief_weight = (belief_gain * 0.65 * np.exp(-belief_age_s / 1.5)).astype(np.float32)
            out[unseen_seats, 4] = (
                _clip(1.0 - _norm(bursts - believed, axis=1) / P_RADIUS[RL], 0.0, 1.0) * (burst_frac < 1.0) * belief_weight
            )
            by_rule = np.nonzero(self.predicts(unseen_seats))[0]   # (... by the game's own splash: to his box there, standing; 0 behind a wall)
            if len(by_rule):
                d, _points, reached = RF.splash_on(self.w, self.sight, bursts[by_rule].astype(np.float32), believed[by_rule], np.zeros(len(by_rule), bool))
                out[unseen_seats[by_rule], 4] = np.clip(1.0 - d / P_RADIUS[RL], 0.0, 1.0) * reached * (burst_frac[by_rule] < 1.0) * belief_weight[by_rule]
            P = self.rocket_floor_believed(F, unseen_seats, eyes, believed)    # (3.0f S1: the floor point's one computation)
            floor_found, floor_z, floor_point, floor_clear = P["floor_found"], P["floor_z"], P["floor_point"], P["clear"]
            clear_rows = np.nonzero(floor_clear > 0.5)[0]
            if len(clear_rows):
                clear_seats = unseen_seats[clear_rows]
                yaw_off_deg, pitch_off_deg = P["yaw_off_deg"], P["pitch_off_deg"]
                flight_s = _norm(floor_point[clear_rows] - eyes[clear_rows], axis=1) / float(P_SPEED[RL])
                self._rl_floor_keep(clear_seats, yaw_off_deg, pitch_off_deg, floor_point[clear_rows])
                out[clear_seats, 5] = belief_weight[clear_rows]
                out[clear_seats, 6] = _clip(yaw_off_deg / 30.0, -1.0, 1.0) * belief_gain
                out[clear_seats, 7] = _clip(yaw_off_deg / 2.0, -1.0, 1.0) * belief_gain
                out[clear_seats, 8] = _clip(pitch_off_deg / 15.0, -1.0, 1.0) * belief_gain
                out[clear_seats, 9] = _clip(pitch_off_deg / 2.0, -1.0, 1.0) * belief_gain
                out[clear_seats, 10] = floor_found[clear_rows].astype(np.float32) * belief_gain
                out[clear_seats, 11] = (
                    _clip((believed[clear_rows, 2] - 24.0 - floor_z[clear_rows]) / 200.0, 0.0, 2.0) * floor_found[clear_rows] * belief_gain
                )
                out[clear_seats, 12] = _clip(flight_s / 1.5, 0.0, 2.0) * belief_gain
                out[clear_seats, 13] = belief_gain
            right = self.predicts(unseen_seats)
            if right.any():
                self._splash_places_of_spot(F, unseen_seats[right], belief_weight[right])
            if not right.all():
                o = ~right
                self._splash_places_around(F, unseen_seats[o], eyes[o], believed[o], floor_point[o], belief_weight[o], belief_gain)

    def _splash_places_of_spot(self, F, seats, belief_weight):
        """the group "splash places" of seats whose PREDICTS_ENEMY_RIGHT is on (ex_3.0_3, DEVIATIONS.md 36): the splash spot of the enemy they believe out of
        view (splash_spot.py, the rockets' row's S1), where it lies on a wall, a ceiling or a floor at another height than the one under the brain's place for
        him; on the floor he stands on it is no corner's and the group stays 0 (the rocket aim's floor point and S1 say that one). Writes _splash_places"""
        S_ = self.splash_spots(F)
        k = np.nonzero(S_["has"][seats] & S_["hidden"][seats])[0]
        if not len(k):
            return
        s_ = seats[k]
        at, mid = S_["point"][s_], S_["middle"][s_]
        k = k[self.burst_on(at, mid[:, 2] + float(MINS[2]) - 4.0) >= 2]   # (the enemy's middle 4 above his origin, his feet 24 below)
        if not len(k):
            return
        s_ = seats[k]
        at, mid = S_["point"][s_], S_["middle"][s_]
        yaw_deg, pitch_deg = self._aim_at(np.asarray(F.eye, np.float32)[s_], at.astype(np.float32), F.yaw[s_], F.pitch[s_])
        self._splash_places[s_, 0] = belief_weight[k]
        self._splash_places[s_, 1] = _clip(yaw_deg / 30.0, -1.0, 1.0) * float(RAIM_BELIEF)
        self._splash_places[s_, 2] = _clip(pitch_deg / 15.0, -1.0, 1.0) * float(RAIM_BELIEF)
        self._splash_places[s_, 3] = _clip(1.0 - _norm(at - mid, axis=1) / float(P_RADIUS[RL]), 0.0, 1.0) * float(RAIM_BELIEF)

    def _splash_places_around(self, F, unseen_seats, eyes, believed, floor_point, belief_weight, belief_gain):
        """the group "splash places" of the other seats (3.0d's end plays with it): the best of 8 points around the believed place, 71.5 units out on open floor
        or by the wall there. Writes _splash_places"""
        middle = (floor_point + np.array([0.0, 0.0, 24.0 - PF_LIFT], np.float32)).astype(np.float32)
        angles8 = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
        dirs8 = _stack([np.cos(angles8), np.sin(angles8), np.zeros(8)], 1).astype(np.float32)
        wall_frac8 = self._sense_rays_each(unseen_seats, middle, np.repeat(dirs8[None], len(unseen_seats), 0), 110.0, mask=self.sight)
        candidates = middle[:, None, :] + dirs8[None, :, :] * (np.minimum(wall_frac8, 0.65) * 110.0)[:, :, None]
        candidates[:, :, 2] = np.where(wall_frac8 < 0.99, middle[:, 2:3], floor_point[:, 2:3])
        eye_rep = np.repeat(eyes[:, None, :], 8, 1).reshape(-1, 3).astype(np.float32)
        clear8 = self._v02_clear(eye_rep, candidates.reshape(-1, 3).astype(np.float32)).reshape(len(unseen_seats), 8)
        dist8 = _norm(candidates - believed[:, None, :], axis=2)
        overlap8 = _clip(1.0 - dist8 / float(P_RADIUS[RL]), 0.0, 1.0)
        valid8 = clear8 & (dist8 <= float(P_RADIUS[RL]))
        best = np.where(valid8, overlap8, -1.0).argmax(1)
        rows = np.arange(len(unseen_seats))
        has_point = valid8[rows, best]
        lip_yaw_deg, lip_pitch_deg = self._aim_at(eyes, candidates[rows, best], F.yaw[unseen_seats], F.pitch[unseen_seats])
        has_point_f = has_point.astype(np.float32)
        self._splash_places[unseen_seats, 0] = has_point_f * belief_weight
        self._splash_places[unseen_seats, 1] = _clip(lip_yaw_deg / 30.0, -1.0, 1.0) * has_point_f * belief_gain
        self._splash_places[unseen_seats, 2] = _clip(lip_pitch_deg / 15.0, -1.0, 1.0) * has_point_f * belief_gain
        self._splash_places[unseen_seats, 3] = overlap8[rows, best].astype(np.float32) * has_point_f * belief_gain

    def _rocket_aim_in_view(self, F, out, who, sees, own_eye, known_who):
        """the rocket aim's part for the enemy in view: the floor aim point under where he will be when the rocket gets there
        (columns 5 to 13 of out) and the nearest wall by it (columns 14 to 19). out: the group's block, filled in place; who: the
        seats with the rocket launcher; sees: of those, who sees the enemy; own_eye: their eyes; known_who: the enemy's place
        they know.
        Reads only."""
        seen_rows = np.nonzero(sees)[0]
        if not len(seen_rows):
            return
        # ---- the floor aim point: the floor under where he will be when the rocket gets there (3.0f S1: the one computation,
        # rocket_floor_seen, which the weapon rows call for a seat without the launcher in hand)
        seen_seats = who[seen_rows]
        eyes = own_eye[seen_rows]
        P = self.rocket_floor_seen(F, seen_seats, eyes, known_who[seen_rows])
        meet, floor_z, floor_found, flight_s, floor_point = P["meet"], P["floor_z"], P["floor_found"], P["flight_s"], P["floor_point"]
        yaw_off_deg, pitch_off_deg = P["yaw_off_deg"], P["pitch_off_deg"]
        self._rl_floor_keep(seen_seats, yaw_off_deg, pitch_off_deg, floor_point)
        col = 5
        out[seen_seats, col] = 1.0
        out[seen_seats, col + 1], out[seen_seats, col + 2] = _clip(yaw_off_deg / 30.0, -1, 1), _clip(yaw_off_deg / 2.0, -1, 1)
        out[seen_seats, col + 3], out[seen_seats, col + 4] = _clip(pitch_off_deg / 15.0, -1, 1), _clip(pitch_off_deg / 2.0, -1, 1)
        out[seen_seats, col + 5] = floor_found
        out[seen_seats, col + 6] = _clip((meet[:, 2] - floor_z) / 200.0, 0.0, 2.0) * floor_found
        out[seen_seats, col + 7] = _clip(flight_s / 1.5, 0.0, 2.0)
        out[seen_seats, col + 8] = self._v02_clear(eyes, floor_point)
        right = np.nonzero(self.predicts(seen_seats))[0]     # (ex_3.0_3, DEVIATIONS.md 36: at the point his aim is told, his sight error in it)
        error = np.zeros((len(seen_seats), 3))
        if len(right):
            error[right] = P["error"][right]
            out[seen_seats[right], col + 8] = self.rocket_gets_there(seen_seats[right], eyes[right], floor_point[right] + error[right])
        # ---- the nearest wall by that place, at the height of his middle
        col = 14
        middle = (floor_point + np.array([0, 0, 24.0 - PF_LIFT], np.float32)).astype(np.float32)
        angles = np.linspace(0.0, 2 * np.pi, RAIM_WALL_N, endpoint=False)
        dirs = _stack([np.cos(angles), np.sin(angles), np.zeros(RAIM_WALL_N)], 1).astype(np.float32)
        wall_frac = self._sense_rays_each(seen_seats, middle, np.repeat(dirs[None], len(seen_seats), 0), RAIM_WALL, mask=self.sight)
        nearest = wall_frac.argmin(1)
        nearest_frac = wall_frac[np.arange(len(seen_seats)), nearest]
        hit = nearest_frac < 1.0
        wall_dist = nearest_frac * RAIM_WALL
        wall_point = middle + dirs[nearest] * wall_dist[:, None]
        wall_bearing = angles[nearest] - F.yaw[seen_seats]
        wall_yaw_deg, wall_pitch_deg = self._aim_at(eyes, wall_point + error.astype(np.float32) if len(right) else wall_point, F.yaw[seen_seats], F.pitch[seen_seats])
        out[seen_seats, col] = hit
        out[seen_seats, col + 1], out[seen_seats, col + 2] = np.sin(wall_bearing) * hit, np.cos(wall_bearing) * hit
        out[seen_seats, col + 3] = np.where(hit, wall_dist / RAIM_WALL, 1.0)
        out[seen_seats, col + 4], out[seen_seats, col + 5] = (
            _clip(wall_yaw_deg / 30.0, -1, 1) * hit,
            _clip(wall_pitch_deg / 15.0, -1, 1) * hit,
        )
