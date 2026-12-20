"""(ex_3.0_3, DEVIATIONS.md 35) Where the enemy he sees will be: the one computation read by every input that needs the enemy's place at any
moment but the one he was seen at, for a seat whose PREDICTS_ENEMY_RIGHT is on (and by the rockets' row's own columns, game/rocket_row.py,
which have no other). One path a seat a frame, made when first asked for, kept for the frame:

  it starts at   the enemy's place as he sees it (Frame.known), which is sight_delay_frames old this frame, at the enemy's velocity as he reads it
                 (Frame.enemy_vel), which is vel_frames old: the fall between the two ages is put back into it (800 units a second, a second);
  it runs        with no key pressed or let go: in the air his box falls along its arc, a wall turns him along it, a ceiling stops his rise,
                 a floor he can stand on ends the fall; on the ground his box runs on at that speed over slopes and up and down steps, along
                 walls, and off a ledge, where it falls again. Jump pads, teleporters and water are not followed;
  it ends        at no time of its own: it is followed as far as it is asked for, END_S at most, from there in a straight line.

Everything of the enemy here is what he sees (CLAUDE.md rule 12): the seen place, the velocity as read, crouched and in the air as seen. His
sight error (Frame.known_for_aim less Frame.known) is added to every place the path gives, so that his aim carries it as before.

A shot meets him at the moment its own flight ends there: shot_meets looks for the seconds from now (the frame the inputs are read on) after which
a shot fired now has flown as far as the enemy's place then. How far a shot has flown is the game's own (below).

Proven against where the enemy truly was and with the game's own rocket, plasma ball and grenade: tests/ex303/test_predicts_enemy.py."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
import rocket_flight as RF  # noqa: E402

GRAVITY = 800.0
STAND_Z = 0.7                                                # a surface whose normal points up more than this is stood on (Quake's)
STEP_UP = 18.0                                               # units he steps up, or down without leaving the ground (Quake's STEPSIZE)
AIR_S, RUN_S, FINE_S = 0.05, 0.1, 0.025                       # seconds: a step of the fall; of the run; of the run by a wall, a step or a ledge
END_S = 3.0                                                  # seconds after the place was seen: the path's end (the longest flight the inputs tell)
AGREE_S, ROUNDS = 0.0005, 40                                 # the flight's time and the path's agree: within half a thousandth of a second
#
# What a shot has flown, from his eye along his view, tau seconds from now. It leaves on the frame after now, and the game puts it at the frame's
# end farther on than the frame is long (its prestep): the rocket RL_AHEAD_PT beyond its muzzle (14 from the eye), the plasma ball and the grenade
# FIRE_FLY seconds of flight beyond theirs (FIRE_MZ).
MUZZLE = {RL: 14.0, PG: FIRE_MZ, GL: FIRE_MZ}
PRESTEP_S = {RL: RL_AHEAD_PT / RF.RL_SPEED - DT, PG: FIRE_FLY - DT, GL: FIRE_FLY - DT}   # seconds of flight the shot is ahead of the clock


def arrives(w, units):
    """seconds from now until a shot of weapon w fired now has flown `units` from his eye (a number or an array): no sooner than the end of the
    frame it leaves on"""
    return np.maximum((units - MUZZLE[w]) / float(P_SPEED[w]) - PRESTEP_S[w], DT)


class Path:
    """one enemy's path from where he was seen (seconds count from that moment). legs: (the second it begins, place, velocity, falling)"""
    __slots__ = ("w", "top", "legs", "t", "p", "v", "falls", "land_s", "land_at")

    def __init__(self, w, place, vel, falls, duck):
        self.w = w
        self.top = np.array([MAXS[0], MAXS[1], TOP_DUCK if duck else TOP], np.float32)
        self.p = np.asarray(place, np.float64).copy()
        self.v = np.asarray(vel, np.float64).copy()
        self.falls = bool(falls)
        if not self.falls:
            self.v[2] = 0.0
        self.t = 0.0
        self.legs = []
        self.land_s, self.land_at = None, None               # (the first landing of a fall)

    def _trace(self, a, b):
        T = self.w.trace(a, b, MINS, self.top)
        return self.w.trace(a, b) if T["startsolid"] else T  # (a box that starts inside a wall: as a point then)

    def _went(self, secs, place):
        """the path has run `secs` more and stands at `place`: the leg before it goes straight there (under gravity while falling)"""
        self.t += secs
        self.p = np.asarray(place, np.float64)

    def _fall(self):
        left = AIR_S
        for _ in range(3):                                   # (a wall met within the step: the rest of it along the wall)
            end = self.p + self.v * left
            end[2] -= 0.5 * GRAVITY * left * left
            T = self._trace(self.p, end)
            went = left * T["fraction"]
            self.legs.append((self.t, self.p, self.v.copy(), True))
            self._went(went, T["endpos"])
            self.v[2] -= GRAVITY * went
            left -= went
            if T["fraction"] >= 1.0:
                return
            n = np.asarray(T["normal"], np.float64)
            if n[2] > STAND_Z:
                self.falls = False
                self.v[2] = 0.0
                if self.land_s is None:
                    self.land_s, self.land_at = self.t, self.p.copy()
                return
            self.v = self.v - min(0.0, float(self.v @ n)) * n
        if left > 1e-6:                                      # (pressed against walls for the rest of the step: the time still runs)
            self.legs.append((self.t, self.p, np.zeros(3), False))
            self._went(left, self.p)

    def _under(self, p, drop):
        """the ground under the box at p no more than `drop` below -> his place on it, or None"""
        T = self.w.trace(p, p - np.array([0.0, 0.0, drop]), MINS, self.top)
        return None if T["startsolid"] or T["fraction"] >= 1.0 or T["normal"][2] <= STAND_Z else T["endpos"]

    def _leg(self, secs, place):
        """a straight leg of the run"""
        v = (np.asarray(place, np.float64) - self.p) / max(secs, 1e-9)
        self.legs.append((self.t, self.p, v, False))
        self._went(secs, place)

    def _run(self):
        speed = math.hypot(self.v[0], self.v[1])
        if speed < 1.0:
            return self._leg(RUN_S, self.p)
        end = self.p + self.v * RUN_S
        T = self._trace(self.p, end)
        if T["fraction"] >= 1.0:                             # a clear step: on the ground at its end (a slope or steps of up to one in one), or
            on = self._under(end, STEP_UP + 2.0)             # by the fine steps
            if on is not None:
                return self._leg(RUN_S, on)
        for _ in range(int(round(RUN_S / FINE_S))):
            self._run_fine()
            if self.falls:
                return

    def _run_fine(self):
        left, p = FINE_S, self.p
        for _ in range(3):
            end = p + self.v * left
            T = self._trace(p, end)
            if T["fraction"] >= 1.0:
                p, left = end, 0.0
                break
            up = self.w.trace(p, p + np.array([0.0, 0.0, STEP_UP]), MINS, self.top)["endpos"]
            over = self.w.trace(up, np.array([end[0], end[1], up[2]]), MINS, self.top)
            on = self._under(over["endpos"], float(up[2] - p[2]) + 0.25) if over["fraction"] > T["fraction"] else None
            if on is not None:
                T, p = over, np.asarray(on, np.float64)
            else:
                p = np.asarray(T["endpos"], np.float64)
            left -= left * T["fraction"]
            if T["fraction"] >= 1.0:
                break
            n = np.array([T["normal"][0], T["normal"][1], 0.0], np.float64)
            size = float(n @ n)
            if size > 1e-6:
                self.v = self.v - min(0.0, float(self.v @ n)) / size * n
        on = self._under(p, STEP_UP)
        if on is None:
            self.falls = True                                # off a ledge
        self._leg(FINE_S, p if on is None else on)

    def at(self, secs):
        """his place `secs` after he was seen"""
        secs = max(secs, 0.0)
        while self.t < secs and self.t < END_S:
            self._fall() if self.falls else self._run()
        if secs >= self.t:                                   # (past the path's end)
            return self.p + np.array([self.v[0], self.v[1], 0.0]) * (secs - self.t)
        j = len(self.legs) - 1
        while self.legs[j][0] > secs:
            j -= 1
        t0, p, v, falls = self.legs[j]
        dt = secs - t0
        out = p + v * dt
        if falls:
            out[2] -= 0.5 * GRAVITY * dt * dt
        return out

    def lands(self):
        """(seconds after he was seen, his place) at the end of a fall; None: not falling, or no landing before the path's end"""
        while self.land_s is None and self.falls and self.t < END_S:
            self._fall()
        return None if self.land_s is None else (self.land_s, self.land_at)


def grenade_turn(to, view_pitch_rad):
    """the view that lands a grenade at `to` [3] (from his eye) on the low arc -> (up-down, radians from his view (down +), seconds of flight to it,
    the discriminant: 0 or more where the arc reaches). The game lofts the view (its z + 0.2) and launches FIRE_MZ along the view itself"""
    speed = float(P_SPEED[GL])
    flat, up = math.hypot(to[0], to[1]), float(to[2])
    pitch, reach, flight_s = 0.0, 0.0, 0.0
    for _ in range(3):                                       # (the muzzle's place along the view, from the view itself)
        d, h = max(flat - MUZZLE[GL] * math.cos(pitch), 1.0), up - MUZZLE[GL] * math.sin(pitch)
        reach = speed ** 4 - GRAVITY * (GRAVITY * d * d + 2.0 * h * speed * speed)
        rise = math.atan2(speed * speed - math.sqrt(max(reach, 0.0)), GRAVITY * d)
        flight_s = d / max(speed * math.cos(rise), 1.0)
        pitch = rise - math.asin(0.2 * math.cos(rise))
    return -pitch - view_pitch_rad, flight_s, reach


def box_middle(duck):
    """the middle of his box above his origin: 4 standing, -4 crouched (the game's MINS, TOP, TOP_DUCK)"""
    return (np.where(duck, TOP_DUCK, TOP) + float(MINS[2])) / 2.0


class GameEnemyAheadPart:
    """where the enemy he sees will be, and where a shot fired now meets him (see the module's note)"""

    def predicts(self, seats):
        """[k] bool: the seats whose PREDICTS_ENEMY_RIGHT is on"""
        return np.asarray(self.seat("PREDICTS_ENEMY_RIGHT"), bool)[np.asarray(seats, np.int64)]

    def _ahead_kept(self, F):
        """this frame's paths and meetings, made as they are asked for: (the frame, {seat: path}, {(seat, weapon, what): meeting})"""
        kept = self.__dict__.get("_ahead")
        if kept is None or kept[0] is not F:
            kept = self._ahead = (F, {}, {})
        return kept

    def enemy_path(self, F, i):
        """(the path of the enemy seat i sees, from where he was seen; how old that place is, seconds; his sight error [3] to add to it)"""
        paths = self._ahead_kept(F)[1]
        if i not in paths:
            age_s, vel_age_s = float(self.sight_delay_frames[i]) * DT, self.vel_frames * DT
            as_seen, vel = self._enemy_as_seen, np.asarray(F.enemy_vel[i], np.float64).copy()
            if as_seen["air"][i]:
                vel[2] += GRAVITY * (age_s - vel_age_s)      # (the speed he had when he was seen: the reading is as old as vel_frames)
            place = np.asarray(F.known[i], np.float64)
            paths[i] = (Path(self.w, place, vel, as_seen["air"][i], as_seen["duck"][i]), age_s,
                        np.asarray(F.known_for_aim[i], np.float64) - place)
        return paths[i]

    def enemy_ahead(self, F, seats, secs, aim=True):
        """[k, 3] the place (origin) of the enemy each of `seats` sees, `secs` from now (a number, or one a seat); aim: with his sight error"""
        out = np.zeros((len(seats), 3))
        for j, (i, t) in enumerate(zip(seats, np.broadcast_to(secs, (len(seats),)))):
            path, age_s, error = self.enemy_path(F, int(i))
            out[j] = path.at(age_s + float(t)) + (error if aim else 0.0)
        return out

    def enemy_lands(self, F, seats):
        """where and when the enemy each of `seats` sees in the air lands: (origin [k, 3], his sight error to add [k, 3], seconds from now [k], 0 or
        more). No landing within the path's END_S: the floor straight under where the path has come to, at its end"""
        at, errors, secs = np.zeros((len(seats), 3)), np.zeros((len(seats), 3)), np.zeros(len(seats))
        for j, i in enumerate(seats):
            path, age_s, errors[j] = self.enemy_path(F, int(i))
            land = path.lands()
            if land is None:
                land = (path.t, self.w.trace(path.p, path.p - np.array([0.0, 0.0, 4096.0]), MINS, path.top)["endpos"])
            at[j], secs[j] = land[1], max(land[0] - age_s, 0.0)
        return at, errors, secs

    def floor_under(self, seats, places):
        """the floor straight under each place (a trace of the seat's own, 1,024 units down) -> (its height [k], found [k] bool)"""
        places = np.asarray(places, np.float32)
        frac = self._sense_rays(np.asarray(seats), places, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        return places[:, 2].astype(np.float64) - frac.astype(np.float64) * 1024.0, frac < 1.0

    def shot_meets(self, F, seats, w, floor=False):
        """where a shot of weapon w (rocket, plasma ball, grenade) fired now by each of `seats` meets the enemy he sees: the middle of his box
        there, or (floor) the floor under him (PF_LIFT above it, for his splash) -> dict(place: his origin then [k, 3], point: the place to aim the shot
        at [k, 3], error [k, 3]: his sight error, to add to both for his aim, flight_s [k]: seconds from now until it is there (3 at most), turn_up
        [k], reaches [k]: the grenade's up-down turn from his view to point + error, radians, and whether its arc gets there, floor_z, floor_found
        [k]: the floor under him then)"""
        kept = self._ahead_kept(F)[2]
        rows = []
        for i in (int(i) for i in seats):
            key = (i, int(w), bool(floor))
            if key not in kept:
                kept[key] = self._one_meets(F, i, int(w), floor)
            rows.append(kept[key])
        return {nm: np.array([r[j] for r in rows]) for j, nm in enumerate(
            ("place", "point", "error", "flight_s", "turn_up", "reaches", "floor_z", "floor_found"))}

    def _one_meets(self, F, i, w, floor):
        path, age_s, error = self.enemy_path(F, i)
        eye = np.asarray(F.eye[i], np.float64)
        middle = np.array([0.0, 0.0, float(box_middle(self._enemy_as_seen["duck"][i]))])
        t, turn_up, reach = DT, 0.0, 0.0
        for _ in range(ROUNDS):                              # the flight's end and the enemy's place then, each from the other, until they agree
            place = path.at(age_s + t)
            if floor:
                z, found = self.floor_under([i], place[None])
                point = np.array([place[0], place[1], (z[0] if found[0] else place[2] + MINS[2]) + PF_LIFT])
            else:
                point = place + middle
            if w == GL:
                turn_up, flight, reach = grenade_turn(point + error - eye, float(F.pitch[i]))
                t2 = max(flight - PRESTEP_S[GL], DT)
            else:
                t2 = float(arrives(w, np.linalg.norm(point - eye)))
            was, t = t, min(t2, END_S)
            if abs(t - was) <= AGREE_S:
                break
        if not floor:
            z, found = self.floor_under([i], place[None])
        return place, point, error, t, turn_up, reach >= 0.0, float(z[0]), bool(found[0])

    def turn_to(self, F, seats, point):
        """degrees from the view of each of `seats` to point [k, 3] (yaw, pitch; + = left, down)"""
        seats = np.asarray(seats, np.int64)
        return self._aim_at(np.asarray(F.eye, np.float64)[seats], np.asarray(point, np.float64), np.asarray(F.yaw, np.float64)[seats],
                            np.asarray(F.pitch, np.float64)[seats])
