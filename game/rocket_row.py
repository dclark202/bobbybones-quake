"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 2) The rockets' row's own inputs: the thirteen columns "rocket: ..." of the weapon rows
(game/weapon_rows.py ADD, R1 to R16 on the card) and the trigger's three facts along the view after the turn (weapon_rows.AFTER, the last
three). Methods of the game (DuelEnv), run by observe() through _wr_tables; the trainer, the checks and the server read the same ones.

Everything of the enemy here is what his aim sees (CLAUDE.md rule 12): his place as his aim reads it (Frame.known_for_aim: as old as his
reaction delay, with his sight error), his velocity as he reads it (Frame.enemy_vel), whether he is crouched and in the air as seen
(_enemy_as_seen), for an enemy he has noticed in view. The walls are the map's.

  R1, R2   rocket_along: where the line along his view meets the world (_backstop_frac, the backstop's own trace), and what a rocket that
           bursts there deals the enemy then: his seen place carried over its own age and the rocket's flight there (_seen_now, the group
           "enemy"'s lead code: gravity and the floor while he is in the air), the game's own splash rule (rocket_flight.splash_on).
  R4 .. R8, R15, R16   _landing: the arc of an enemy seen in the air, from his seen place at his seen velocity under gravity, his box traced
           through the map in steps of ARC_STEP: a wall turns him along it, a ceiling stops his rise, a floor ends it.
  R9 .. R12   the meeting point: the row's own lead computation (_lead) from his seen place and velocity carried over their own age first
           (_seen_now), his fall over that age with it. The row's older aim error columns carry that part of the fall for a seat whose
           LEAD_FALL is on (ex_3.0_3's), and the two points agree; off (3.0d's), theirs lies 400 x (age x age + 2 x age x flight) units
           too high for an enemy in the air, about 44 at 0.5 s of flight.
  R13      _rocket_lift: from what the game and the server both know each frame (his rocket gone, or fired and burst at once, close to the
           enemy; damage he dealt on that frame, the hit feedback; the enemy on the ground then and in the air within LIFT_FRAMES).
  R14      _rocket_ready_clock: the trigger's own test each frame (game_weapons.fire_ready)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
import rocket_flight as RF  # noqa: E402
from game_weapons import fire_ready  # noqa: E402

ARC_STEP = 0.05                                              # seconds: a step of the landing's arc
ARC_S = 2.0                                                  # seconds: the arc is followed this long (a fall of 1,600 units); past it, the
#                                                              floor straight under where it has come to
FLOOR_Z = 0.7                                                # a surface whose normal points up more than this is stood on (Quake's)
LAND_LOG_FULL = math.log(1.0 + 90.0 / 2.0)                   # R4, R5: 90 degrees reads 1
MARGIN_S, LIFT_S, READY_S = 1.0, 0.5, 0.8                    # the scales of R8, R9, R15; R13; R14, seconds
BOX_DEG = 15.0                                               # R10, R11's scale
LIFT_FRAMES = 2                                              # frames after his rocket's hit in which the enemy must leave the ground
LIFT_NEAR = 250.0                                            # units: his rocket was this close to the enemy a frame before it was gone


def log_err(deg):
    """R4, R5's scale: sign x log(1 + |error| / 2) / log(1 + 90 / 2), clipped to -1 .. 1 (degrees)"""
    deg = np.asarray(deg, np.float64)
    return np.clip(np.sign(deg) * np.log1p(np.abs(deg) / 2.0) / LAND_LOG_FULL, -1.0, 1.0)


class GameRocketRowPart:
    """the rockets' row's own inputs (see the module's note)"""

    def rocket_along(self, seats, yaw_deg, pitch_deg):
        """[k, 3] float32 for the seats `seats` along the views yaw_deg, pitch_deg [k] (degrees) from their eyes this frame: R1 the distance
        of the burst to the enemy's box when it gets there / 120, clipped at 2; R2 the points it deals / 100 (0 behind a wall); his own
        splash, 1 less the distance to the wall or floor / 120, clipped to 0 .. 1. The first two 0 where the enemy is not noticed in view"""
        F, seats = self._rk_F, np.asarray(seats, np.int64)
        n, k = self.n, len(seats)
        out = np.zeros((k, 3), np.float32)
        if not k:
            return out
        yr, pr = np.radians(np.asarray(yaw_deg, np.float64)), np.radians(np.asarray(pitch_deg, np.float64))
        way = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1).astype(np.float32)
        eye = np.asarray(F.eye, np.float32)[seats]
        dist = np.asarray(self._backstop_frac(seats, eye, way), np.float64) * RAIM_FAR
        out[:, 2] = np.clip(1.0 - dist / float(P_RADIUS[RL]), 0.0, 1.0)
        see = self._rk_seen[seats]
        if see.any():
            frames = np.asarray(self.sight_delay_frames, np.float64)[:n].copy()      # (over the age of his seen place, and the flight)
            frames[seats] = frames[seats] + dist / RF.RL_SPEED / DT
            place = np.asarray(self._seen_now(F, np.float64(1.0), frames), np.float32)[seats]
            burst = (eye + way * dist[:, None]).astype(np.float32)
            duck = np.asarray(self._enemy_as_seen["duck"], bool)[:n][seats]
            d, points, reached = RF.splash_on(self.w, self.sight, burst, place, duck)
            out[:, 0] = np.minimum(d / P_RADIUS[RL], 2.0) * see
            out[:, 1] = points * reached / 100.0 * see
        return out

    def rocket_after(self, seats, dyaw_deg, dpitch_deg):
        """the trigger's three facts after the turn [k, 3] (weapon_rows.AFTER's last three): rocket_along on his view moved by dyaw_deg,
        dpitch_deg [k] (game_hand.shot_view_change), from the same eyes and the same sight as this frame's rows"""
        seats, F = np.asarray(seats, np.int64), self._rk_F
        return self.rocket_along(seats, np.degrees(np.asarray(F.yaw, np.float64)[seats]) + np.asarray(dyaw_deg, np.float64),
                                 np.degrees(np.asarray(F.pitch, np.float64)[seats]) + np.asarray(dpitch_deg, np.float64))

    def _landing(self, place, vel, duck):
        """where each of k falling players lands: place, vel [k, 3] (origin, units a second), duck [k]: the box traced along the arc ->
        (origin at the landing [k, 3], seconds until it [k])"""
        at, secs = np.asarray(place, np.float64).copy(), np.zeros(len(place))
        for j in range(len(at)):
            p, v, t = at[j].astype(np.float32), np.asarray(vel[j], np.float64).copy(), 0.0
            top = np.array([MAXS[0], MAXS[1], TOP_DUCK if duck[j] else TOP], np.float32)
            for _step in range(int(round(ARC_S / ARC_STEP))):
                left = ARC_STEP
                for _ in range(3):                           # (a wall met within the step: the rest of it along the wall)
                    end = (p + v * left).astype(np.float32)
                    end[2] -= 400.0 * left * left
                    T = self.w.trace(p, end, MINS, top)
                    if T["startsolid"]:                      # (the seen place, with its error, inside a wall: as a point then)
                        T = self.w.trace(p, end)
                    went = left * T["fraction"]
                    p, t, left = T["endpos"].astype(np.float32), t + went, left - went
                    v[2] -= 800.0 * went
                    if T["fraction"] >= 1.0 or T["normal"][2] > FLOOR_Z:
                        break
                    v = v - min(0.0, float(v @ T["normal"])) * T["normal"]
                if T["fraction"] < 1.0 and T["normal"][2] > FLOOR_Z:
                    break
                t += left                                    # (pressed against walls for the rest of the step: the time still runs)
            else:
                T = self.w.trace(p, p - np.array([0.0, 0.0, 4096.0], np.float32), MINS, top)
                p = T["endpos"]
            at[j], secs[j] = p, t
        return at, secs

    def _rocket_lift(self, F):
        """[n] seconds since the enemy of each seat was lifted off the ground by that seat's own rocket, 0 while he was not (the truth of
        each frame: self.rk_lift), and the same as the seat sees it: the truth of his sight delay ago, with that delay added -> [n]"""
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
            self.rk_lift, self.rk_lift_due, self.rk_hist = np.zeros(n), np.zeros(n, np.int64), []
        gone = P["rockets"] & ~rockets & (np.linalg.norm(P["at"] - place[:, None, :], axis=2) <= LIFT_NEAR)
        at_once = (lock > P["lock"]) & (np.asarray(self.weapon[:n]) == RL) & (
            np.linalg.norm(place - np.asarray(st[:n, :3], np.float64), axis=1) <= LIFT_NEAR)
        hit = (gone.any(1) | at_once) & (np.asarray(self.fb[:n, 0]) > 0)
        vz = np.asarray(st[:n, 5], np.float64)[foe]
        hop = ~P["ground"] & (P["vz"] < 0) & (vz > 150.0) & ~hit       # (a landing jumped off at once: no frame on the ground)
        lifted = self.rk_lift > 0
        self.rk_lift = np.where(lifted & ~ground & alive & ~hop, self.rk_lift + DT, 0.0)
        self.rk_lift_due = np.where(hit & P["ground"] & alive & (self.rk_lift == 0), LIFT_FRAMES + 1, np.maximum(self.rk_lift_due - 1, 0))
        off = (self.rk_lift_due > 0) & ~ground & alive & (self.rk_lift == 0)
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
        in view, he alive and not alone -> {column's known rule: [n] bool} (weapon_rows._known_flags): "seen", "air", "hand" """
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
        known = dict(seen=see, air=air, hand=hand)
        s_ = np.nonzero(see)[0]
        if not len(s_):
            return known
        yaw, pitch = np.degrees(np.asarray(F.yaw, np.float64)[:n]), np.degrees(np.asarray(F.pitch, np.float64)[:n])
        eye = np.asarray(F.eye, np.float64)[:n]
        along = self.rocket_along(s_, yaw[s_], pitch[s_])
        put("splash at the crosshair, distance", s_, along[:, 0])
        put("splash at the crosshair, damage", s_, along[:, 1])
        old_s = np.asarray(self.sight_delay_frames, np.float64)[:n]
        vel_now = np.array(F.enemy_vel, np.float32)          # (his seen place and velocity carried to now, his fall with them)
        vel_now[:n, 2] -= np.where(np.asarray(self._enemy_as_seen["air"], bool)[:n], 800.0 * old_s * DT, 0.0).astype(np.float32)
        place_now = np.asarray(self._seen_now(F, np.float64(1.0), old_s.copy()), np.float32)
        L = self._lead(F, np.full(n, RF.RL_SPEED, np.float32), s_, now=(place_now, vel_now))
        meet = np.asarray(L["meet"], np.float64)
        put("a clear line to the meeting point", s_, self._v02_clear(eye[s_].astype(np.float32), meet.astype(np.float32)))
        in_air = air[s_]
        a_ = s_[in_air]
        if len(a_):
            duck = np.asarray(self._enemy_as_seen["duck"], bool)[:n][a_]
            where, secs = self._landing(np.asarray(F.known_for_aim)[a_], np.asarray(F.enemy_vel)[a_], duck)
            secs = np.maximum(secs - np.asarray(self.sight_delay_frames, np.float64)[a_] * DT, 0.0)   # (from now: his seen place is old)
            floor = where + np.array([0.0, 0.0, MINS[2] + PF_LIFT])
            to = floor - eye[a_]
            turn = (np.degrees(np.arctan2(to[:, 1], to[:, 0])) - yaw[a_] + 180.0) % 360.0 - 180.0
            up = -np.degrees(np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1]) + 1e-6)) - pitch[a_]
            put("aim error to the landing point left-right", a_, log_err(turn))
            put("aim error to the landing point up-down", a_, log_err(up))
            put("seconds until he lands", a_, np.minimum(secs / MARGIN_S, 1.0))
            put("the landing shot's margin", a_, np.clip((secs - np.linalg.norm(to, axis=1) / RF.RL_SPEED) / MARGIN_S, -1.0, 1.0))
            put("a clear line to the landing point", a_, self._v02_clear(eye[a_].astype(np.float32), floor.astype(np.float32)))
            put("the air shot's margin", a_, np.clip((secs - np.asarray(L["flight_s"], np.float64)[in_air]) / MARGIN_S, -1.0, 1.0))
            to_m = meet[in_air] - eye[a_]
            half_w, half_h = _box_half_deg(np.arctan2(to_m[:, 1], to_m[:, 0]), to_m, np.where(duck, 20.0, 28.0))
            put("his box at the meeting point, half width", a_, np.minimum(half_w / BOX_DEG, 1.0))
            put("his box at the meeting point, half height", a_, np.minimum(half_h / BOX_DEG, 1.0))
            put("launched by him", a_, np.minimum(lift[a_] / LIFT_S, 1.0))
        return known
