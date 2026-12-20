"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 2) The rockets' row's own inputs: the eighteen columns "rocket: ..." of the weapon rows
(game/weapon_rows.py ADD, R1 to R16 and S1 to S5 on the card) and the trigger's four facts along the view after the turn (weapon_rows.AFTER, the last
four). Methods of the game (DuelEnv), run by observe() through _wr_tables; the trainer, the checks and the server read the same ones.

Everything of the enemy here is what his aim sees (CLAUDE.md rule 12): his place as his aim reads it (Frame.known_for_aim: as old as his
reaction delay, with his sight error), his velocity as he reads it (Frame.enemy_vel), whether he is crouched and in the air as seen
(_enemy_as_seen), for an enemy he has noticed in view. The walls are the map's.

Where the enemy will be is one computation's, game/enemy_ahead.py (his path from where he was seen; what a rocket has flown by then), for every
seat with side tables on, whatever its PREDICTS_ENEMY_RIGHT: no network before ex_3.0_3's reads these columns.

  R1, R2   rocket_along: what a rocket fired now along his view does (enemy_ahead.rocket_meets_him): flown frame by frame, it bursts on the
           enemy's box where the two meet before the wall, else where the line meets the world (_backstop_frac, the backstop's own trace), by
           the game's own splash rule (rocket_flight.splash_on).
  R4 .. R8, R15, R16   enemy_lands: the end of the fall of an enemy seen in the air.
  R9 .. R12   shot_meets: the meeting point. The row's aim error columns turn to the same point for a seat whose PREDICTS_ENEMY_RIGHT is on
           (ex_3.0_3's); off (3.0d's), theirs is the older sum (inputs_groups._lead_straight).
  R12, R16 R12, the aim point (the sight error in it) reached without a wall; R16, a rocket fired at it bursts
           by it (enemy_ahead.rocket_gets_there).
  R13      _rocket_lift: from what the game and the server both know each frame (his rocket gone, or fired and burst at once, close to the
           enemy; damage he dealt on that frame, the hit feedback; the enemy in the air within LIFT_FRAMES, thrown up by it).
  R14      _rocket_ready_clock: the trigger's own test each frame (game_weapons.fire_ready).
  S1 .. S5 game/splash_spot.py: the spot a rocket is worth most at over the places the enemy, seen or hidden, can be, and the crosshair's own."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
import rocket_flight as RF  # noqa: E402
from enemy_ahead import arrives  # noqa: E402
from game_weapons import fire_ready  # noqa: E402

LAND_LOG_FULL = math.log(1.0 + 90.0 / 2.0)                   # R4, R5: 90 degrees reads 1
MARGIN_S, LIFT_S, READY_S = 1.0, 0.5, 0.8                    # the scales of R8, R9, R15; R13; R14, seconds
BOX_DEG = 15.0                                               # R10, R11's scale
LIFT_FRAMES = 2                                              # frames after his rocket's hit in which the enemy must be thrown up
LIFT_RISE = 100.0                                            # units a second: thrown up = his upward speed this much above what it would have been
LIFT_NEAR = 250.0                                            # units: his rocket was this close to the enemy a frame before it was gone


def log_err(deg):
    """R4, R5's scale: sign x log(1 + |error| / 2) / log(1 + 90 / 2), clipped to -1 .. 1 (degrees)"""
    deg = np.asarray(deg, np.float64)
    return np.clip(np.sign(deg) * np.log1p(np.abs(deg) / 2.0) / LAND_LOG_FULL, -1.0, 1.0)


class GameRocketRowPart:
    """the rockets' row's own inputs (see the module's note)"""

    def rocket_along(self, seats, yaw_deg, pitch_deg):
        """[k, 3] float32 for the seats `seats` along the views yaw_deg, pitch_deg [k] (degrees) from their eyes this frame: R1 the distance
        of the burst to the enemy's box when it gets there / 120, clipped at 2 (0: it bursts on him); R2 the points it deals / 100 (1 on him, 0
        behind a wall); his own splash, 1 less the distance from his eye to the burst / 120, clipped to 0 .. 1, 0 while he is dead. The first two
        0 where the enemy is not noticed in view"""
        F, seats = self._rk_F, np.asarray(seats, np.int64)
        k = len(seats)
        out = np.zeros((k, 3), np.float32)
        if not k:
            return out
        yr, pr = np.radians(np.asarray(yaw_deg, np.float64)), np.radians(np.asarray(pitch_deg, np.float64))
        way = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
        eye = np.asarray(F.eye, np.float32)[seats]
        dist = np.asarray(self._backstop_frac(seats, eye, way), np.float64) * RAIM_FAR
        see = self._rk_seen[seats]
        if see.any():
            J = self.rocket_meets_him(F, seats[see], way[see], dist[see])
            out[see, 0] = np.minimum(J["dist"] / P_RADIUS[RL], 2.0)
            out[see, 1] = J["points"] / 100.0
            dist[see] = np.where(J["direct"], np.linalg.norm(J["burst"] - eye[see], axis=1), dist[see])
        out[:, 2] = np.clip(1.0 - dist / float(P_RADIUS[RL]), 0.0, 1.0) * (np.asarray(self.hp[:self.n]) > 0)[seats]
        return out

    def rocket_after(self, seats, dyaw_deg, dpitch_deg):
        """the trigger's four facts after the turn [k, 4] (weapon_rows.AFTER's last four): rocket_along and (S5) splash_spot.spot_along on his view
        moved by dyaw_deg, dpitch_deg [k] (game_hand.shot_view_change), from the same eyes and the same sight as this frame's rows"""
        seats, F = np.asarray(seats, np.int64), self._rk_F
        yaw = np.degrees(np.asarray(F.yaw, np.float64)[seats]) + np.asarray(dyaw_deg, np.float64)
        pitch = np.degrees(np.asarray(F.pitch, np.float64)[seats]) + np.asarray(dpitch_deg, np.float64)
        return np.concatenate([self.rocket_along(seats, yaw, pitch), self.spot_along(seats, yaw, pitch)[:, None]], 1)

    def _rocket_lift(self, F):
        """[n] seconds since that seat's own rocket last threw its enemy up (from the ground, or in the air: higher), 0 from his next landing on
        and while none did (the truth of each frame: self.rk_lift), and the same as the seat sees it: the truth of his sight delay ago, with that
        delay added -> [n]. Thrown up: within LIFT_FRAMES of the hit he is in the air at LIFT_RISE or more above the upward speed he would have"""
        n = self.n
        foe = np.asarray(F.enemy, np.int64)
        st = self.state
        ground = np.asarray(st[:n, 6])[foe] > 0.5
        alive = np.asarray(self.hp[:n])[foe] > 0
        rockets = np.asarray(self.ra[:n], bool) & (np.asarray(self.rw[:n]) == RL)
        lock = np.asarray(self.fire_cd[:n], np.float64)
        place = np.asarray(st[:n, :3], np.float64)[foe]
        P = self.__dict__.get("rk_prev")
        if P is None or len(P["lock"]) != n or P["rockets"].shape != rockets.shape:
            P = dict(rockets=np.zeros_like(rockets), at=np.zeros(rockets.shape + (3,)), lock=lock.copy(), ground=ground.copy(),
                     vz=np.zeros(n))
            self.rk_lift, self.rk_lift_due, self.rk_free, self.rk_hist = np.zeros(n), np.zeros(n, np.int64), np.zeros(n), []
        gone = P["rockets"] & ~rockets & (np.linalg.norm(P["at"] - place[:, None, :], axis=2) <= LIFT_NEAR)
        at_once = (lock > P["lock"]) & (np.asarray(self.weapon[:n]) == RL) & (
            np.linalg.norm(place - np.asarray(st[:n, :3], np.float64), axis=1) <= LIFT_NEAR)
        hit = (gone.any(1) | at_once) & (np.asarray(self.fb[:n, 0]) > 0)
        vz = np.asarray(st[:n, 5], np.float64)[foe]
        self.rk_free = self.rk_free - 800.0 * DT             # the upward speed he would have without the hit: 0 from the ground, else falling
        self.rk_free = np.where(hit, np.where(P["ground"], 0.0, P["vz"] - 800.0 * DT), self.rk_free)
        self.rk_lift_due = np.where(hit & alive, LIFT_FRAMES + 1, np.maximum(self.rk_lift_due - 1, 0))
        hop = ~P["ground"] & (P["vz"] < 0) & (vz > 150.0) & (self.rk_lift_due == 0)     # (a landing jumped off at once: no frame on the ground)
        self.rk_lift = np.where((self.rk_lift > 0) & ~ground & alive & ~hop, self.rk_lift + DT, 0.0)
        off = (self.rk_lift_due > 0) & ~ground & alive & (vz - self.rk_free >= LIFT_RISE)
        self.rk_lift = np.where(off, (LIFT_FRAMES + 2 - self.rk_lift_due) * DT, self.rk_lift)
        self.rk_lift_due = np.where(off | ~alive, 0, self.rk_lift_due)
        self.rk_prev = dict(rockets=rockets.copy(), at=np.asarray(self.rp[:n], np.float64).copy(), lock=lock.copy(), ground=ground.copy(),
                            vz=vz.copy())
        self.rk_hist.append(self.rk_lift.copy())
        while len(self.rk_hist) > max(len(self.opp_hist), 1):
            self.rk_hist.pop(0)
        delay = np.asarray(self.sight_delay_frames, np.int64)[:n]
        seen = _hist_pick(self.rk_hist, None, np.maximum(0, len(self.rk_hist) - 1 - delay), np.arange(n))
        return np.where(seen > 0, seen + delay * DT, 0.0)

    def _rocket_round(self, done):
        """a new round for the seats `done`: no lift, no hit on its way, the rocket's ready clock at 0, nothing of the round before compared"""
        P = self.__dict__.get("rk_prev")
        if P is not None and len(P["lock"]) == len(done):
            self.rk_lift[done], self.rk_lift_due[done] = 0.0, 0
            P["rockets"][done], P["lock"][done], P["ground"][done], P["vz"][done] = False, np.inf, True, 0.0
            for h in self.rk_hist:
                h[done] = 0.0
        if self.__dict__.get("rk_could") is not None and len(self.rk_could) == len(done):
            self.rk_could[done], self.rk_ready_t[done] = False, 0.0

    def _rocket_ready_clock(self):
        """[n] seconds since the rocket in his hand could first fire (0 on the first such frame, and while it cannot): self.rk_ready_t"""
        n = self.n
        can = (np.asarray(self.weapon[:n]) == RL) & (np.asarray(self.hp[:n]) > 0) & fire_ready(self, np.asarray(self.weapon[:n]))
        was = self.__dict__.get("rk_could")
        if was is None or len(was) != n:
            was, self.rk_ready_t = np.zeros(n, bool), np.zeros(n)
        self.rk_ready_t = np.where(can & was, self.rk_ready_t + DT, 0.0)
        self.rk_could = can
        return self.rk_ready_t

    def _wr_rockets(self, F, A, on, seen):
        """the rockets' row's columns "rocket: ..." written into A (wrows_add) for the seats `on` (side tables on); seen [n]: the enemy noticed
        in view, he alive and not alone -> {column's known rule: [n] bool} (weapon_rows._known_flags): "seen", "air", "hand", "spot", "places" """
        from weapon_rows import ADD_IX, _box_half_deg
        n = self.n
        self._rk_F, self._rk_seen = F, np.asarray(seen, bool).copy()
        lift, ready_t = self._rocket_lift(F), self._rocket_ready_clock()
        put = lambda nm, rows, v: A.__setitem__((rows, RL, ADD_IX["rocket: " + nm]), v)   # noqa: E731
        hand = on & (np.asarray(self.weapon[:n]) == RL) & (np.asarray(self.hp[:n]) > 0)
        h_ = np.nonzero(hand)[0]
        put("how long it has been ready", h_, np.minimum(ready_t[h_] / READY_S, 1.0))
        see = on & seen
        air = see & np.asarray(self._enemy_as_seen["air"], bool)[:n]
        yaw, pitch = np.degrees(np.asarray(F.yaw, np.float64)[:n]), np.degrees(np.asarray(F.pitch, np.float64)[:n])
        SP = self.splash_spots(F)                            # (S1 to S5: the enemy seen, or hidden and believed)
        known = dict(seen=see, air=air, hand=hand, spot=on & SP["has"], places=on & SP["places"])
        h_, p_ = np.nonzero(known["spot"])[0], np.nonzero(known["places"])[0]
        if len(h_):
            turn, up = self.turn_to(F, h_, SP["point"][h_])
            put("aim error to the splash spot left-right", h_, log_err(turn))
            put("aim error to the splash spot up-down", h_, log_err(up))
            put("what the splash spot is worth", h_, np.minimum(SP["worth"][h_] / 100.0, 1.0))
            put("flight time to the splash spot", h_, np.minimum(SP["flight_s"][h_], 1.0))
        if len(p_):
            put("what the spot under the crosshair is worth", p_, self.spot_along(p_, yaw[p_], pitch[p_]))
        s_ = np.nonzero(see)[0]
        if not len(s_):
            return known
        eye = np.asarray(F.eye, np.float64)[:n]
        along = self.rocket_along(s_, yaw[s_], pitch[s_])
        put("along the crosshair, distance", s_, along[:, 0])
        put("along the crosshair, damage", s_, along[:, 1])
        M = self.shot_meets(F, s_, RL)
        put("a clear line to the meeting point", s_, self.w.lines(eye[s_].astype(np.float32), (M["point"] + M["error"]).astype(np.float32),
                                                                  mask=self.sight) >= 0.999)
        in_air = air[s_]
        a_ = s_[in_air]
        if len(a_):
            duck = np.asarray(self._enemy_as_seen["duck"], bool)[:n][a_]
            where, error, secs = self.enemy_lands(F, a_)
            floor = where + np.array([0.0, 0.0, MINS[2] + PF_LIFT])
            turn, up = self.turn_to(F, a_, floor + error)
            put("aim error to the landing point left-right", a_, log_err(turn))
            put("aim error to the landing point up-down", a_, log_err(up))
            put("seconds until he lands", a_, np.minimum(secs / MARGIN_S, 1.0))
            put("the landing shot's margin", a_, np.clip((secs - arrives(RL, np.linalg.norm(floor - eye[a_], axis=1))) / MARGIN_S, -1.0, 1.0))
            put("a clear line to the landing point", a_, self.rocket_gets_there(a_, eye[a_], floor + error))
            put("the air shot's margin", a_, np.clip((secs - M["flight_s"][in_air]) / MARGIN_S, -1.0, 1.0))
            to_m = (M["point"] + M["error"])[in_air] - eye[a_]
            half_w, half_h = _box_half_deg(np.arctan2(to_m[:, 1], to_m[:, 0]), to_m, np.where(duck, 20.0, 28.0))
            put("his box at the meeting point, half width", a_, np.minimum(half_w / BOX_DEG, 1.0))
            put("his box at the meeting point, half height", a_, np.minimum(half_h / BOX_DEG, 1.0))
            put("launched by him", a_, np.minimum(lift[a_] / LIFT_S, 1.0))
        return known
