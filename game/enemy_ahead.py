"""(ex_3.0_3, DEVIATIONS.md 35) Where the enemy he sees will be: the one computation read by every input that needs the enemy's place at any
moment but the one he was seen at, for a seat whose PREDICTS_ENEMY_RIGHT is on (and by the rockets' row's own columns, game/rocket_row.py,
which have no other). One path a seat a frame, made when first asked for, kept for the frame:

  it starts at   the enemy's place as he sees it (Frame.known), which is sight_delay_frames old this frame, at the enemy's velocity as he reads it
                 (Frame.enemy_vel), which is vel_age_frames old (vel_frames; never newer than the place for a seat whose PREDICTS_ENEMY_RIGHT is on:
                 game_inputs.observe): the fall between the two ages is put back into it (800 units a second, a second);
  it runs        with no key pressed or let go: in the air his box falls along its arc, a wall turns him along it, a ceiling stops his rise,
                 a floor he can stand on ends the fall; on the ground his box runs on at that speed over slopes and up and down steps, along
                 walls, and off a ledge, where it falls again. Jump pads, teleporters and water are not followed;
  it ends        at no time of its own: it is followed as far as it is asked for, END_S at most, from there in a straight line.

Everything of the enemy here is what he sees (CLAUDE.md rule 12): the seen place, the velocity as read, crouched and in the air as seen. His
sight error (Frame.known_for_aim less Frame.known) is added to every place the path gives, so that his aim carries it as before; where a box is
put at such a place (what a rocket along his view meets, the splash spot), the error is kept from pushing it into a wall or a floor (sight_shift).

The floor under him is the one that holds his box (floor_below), 30 units square: over a ledge's edge that is the ledge, not the floor below his
middle; a shot at it is aimed at the point of that surface nearest his middle.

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
LEDGE = np.array(sorted(((x, y) for x in range(-15, 16, 3) for y in range(-15, 16, 3)), key=lambda q: (q[0] * q[0] + q[1] * q[1], q)), np.float64)
#                                                            # units: the points of his box's square a ledge under it is looked for at, nearest his middle first
BURSTS_BY = 30.0                                             # units: a rocket fired at a point has got there when it bursts this near it (84 x (1 - 30 / 120): 63 points)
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


def flown(w, secs):
    """units from his eye a shot of weapon w fired now has flown `secs` from now (arrives, the other way round; a number or an array)"""
    return MUZZLE[w] + (np.asarray(secs, np.float64) + PRESTEP_S[w]) * float(P_SPEED[w])


class Path:
    """one enemy's path from where he was seen (seconds count from that moment). legs: (the second it begins, place, velocity, falling)"""
    __slots__ = ("w", "top", "legs", "t", "p", "v", "falls", "land_s", "land_at", "frames")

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
        self.frames = np.zeros((0, 3))                       # (on_frames: his places already worked out, a frame each)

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

    def on_frames(self, age_s, k):
        """[k + 1, 3] his place age_s + 0, 1 .. k frames after he was seen (one age_s a path: the frame it is asked on): at() of them all"""
        if len(self.frames) <= k:
            secs = np.maximum(age_s + np.arange(k + 1) * DT, 0.0)
            end = self.at(float(secs[-1]))                   # (the path followed as far as asked)
            if not self.legs:
                self.frames = np.tile(end, (k + 1, 1)) + np.array([self.v[0], self.v[1], 0.0]) * (secs - secs[-1])[:, None]
                return self.frames
            t0 = np.array([g[0] for g in self.legs])
            j = np.maximum(np.searchsorted(t0, secs, side="right") - 1, 0)
            dt = secs - t0[j]
            p = np.array([g[1] for g in self.legs])[j] + np.array([g[2] for g in self.legs])[j] * dt[:, None]
            p[:, 2] -= np.where(np.array([g[3] for g in self.legs])[j], 0.5 * GRAVITY * dt * dt, 0.0)
            past = secs >= self.t
            if past.any():
                p[past] = self.p + np.array([self.v[0], self.v[1], 0.0]) * (secs[past] - self.t)[:, None]
            self.frames = p
        return self.frames[:k + 1]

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

    def sees_right(self, seats):
        """[k] bool: the seats whose SEES_ENEMY_RIGHT is on"""
        return np.asarray(self.seat("SEES_ENEMY_RIGHT"), bool)[np.asarray(seats, np.int64)]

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
            start, age_s = self.seen_start(F, i)
            paths[i] = (Path(self.w, *start), age_s, np.asarray(F.known_for_aim[i], np.float64) - start[0])
        return paths[i]

    def seen_start(self, F, i):
        """((where seat i saw the enemy, the speed he had then, in the air, crouched): what a Path starts from, how old that is, seconds)"""
        age_s, vel_age_s = float(self.sight_delay_frames[i]) * DT, float(self.vel_age_frames[i]) * DT
        as_seen, vel = self._enemy_as_seen, np.asarray(F.enemy_vel[i], np.float64).copy()
        if as_seen["air"][i]:
            vel[2] += GRAVITY * (age_s - vel_age_s)          # (the speed he had when he was seen)
        return (np.asarray(F.known[i], np.float64).copy(), vel, bool(as_seen["air"][i]), bool(as_seen["duck"][i])), age_s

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

    def sight_shift(self, F, i):
        """[3] his sight error as a box at the enemy's place carries it: the error (enemy_path's) as far as the box can be moved by it from his place at
        a rocket's meeting without entering a wall or a floor (it slides along what it meets). One a seat a frame"""
        kept = self._ahead_kept(F)[2]
        key = (i, "shift")
        if key not in kept:
            path, age_s, error = self.enemy_path(F, i)
            kept[key] = error if not np.any(error) else self._slid(path, path.at(age_s + float(self.shot_meets(F, [i], RL)["flight_s"][0])), error)
        return kept[key]

    def _slid(self, path, at, move):
        """[3] how far the box of `path` standing at `at` moves when it is moved by `move`, along the walls and floors it meets"""
        p, left = np.asarray(at, np.float64), np.asarray(move, np.float64).copy()
        for _ in range(4):
            T = self.w.trace(p, p + left, MINS, path.top)
            if T["startsolid"]:
                break
            p = p + left * T["fraction"]
            if T["fraction"] >= 1.0:
                break
            n = np.asarray(T["normal"], np.float64)
            p = p + 0.03 * n                                 # (off the surface, as the engine's slide)
            left = left * (1.0 - T["fraction"])
            left = left - min(0.0, float(left @ n)) * n
            if float(left @ left) < 1e-4:
                break
        return p - np.asarray(at, np.float64)

    def floor_below(self, i, path, place):
        """the floor that holds the box of `path` at `place` (1,024 units down at most) -> (its height, found, the point [2] of it nearest his middle).
        Over a ledge: the ledge. Where the box finds none (it starts in a wall; a floor only players stand on): the one under his middle"""
        place = np.asarray(place, np.float64)
        mid_z, mid_found = self.floor_under([i], place[None])
        T = self.w.trace(place + [0.0, 0.0, 0.25], place - [0.0, 0.0, 1024.0], MINS, path.top)
        if T["startsolid"] or T["fraction"] >= 1.0:
            return float(mid_z[0]), bool(mid_found[0]), place[:2]
        n = np.asarray(T["normal"], np.float64)
        z = float(T["endpos"][2]) + float(MINS[2])
        # (the same surface under his middle: level, or lower by what a box's corner holds it up on a slope)
        lower = MAXS[0] * (abs(n[0]) + abs(n[1])) / max(n[2], STAND_Z) + 1.5
        if mid_found[0] and z - float(mid_z[0]) <= lower:
            return float(mid_z[0]), True, place[:2]
        at = np.concatenate([place[:2] + LEDGE, np.full((len(LEDGE), 1), place[2])], 1)
        zs, found = self.floor_under(np.full(len(at), i), at)
        on = np.nonzero(found & (np.abs(z - zs) <= lower))[0]
        return (z, True, place[:2]) if not len(on) else (float(zs[on[0]]), True, at[on[0], :2])

    def floor_under(self, seats, places):
        """the floor straight under each place (a trace of the seat's own, 1,024 units down) -> (its height [k], found [k] bool)"""
        places = np.asarray(places, np.float32)
        frac = self._sense_rays(np.asarray(seats), places, np.array([[0, 0, -1.0]], np.float32), 1024.0, mask=self.sight)[:, 0]
        return places[:, 2].astype(np.float64) - frac.astype(np.float64) * 1024.0, frac < 1.0

    def shot_meets(self, F, seats, w, floor=False):
        """where a shot of weapon w (rocket, plasma ball, grenade) fired now by each of `seats` meets the enemy he sees: the middle of his box
        there, or (floor) the floor that holds him (PF_LIFT above the point of it nearest his middle, for his splash) -> dict(place: his origin then [k, 3], point: the place to aim the shot
        at [k, 3], error [k, 3]: his sight error, to add to both for his aim, flight_s [k]: seconds from now until it is there (3 at most), turn_up
        [k], reaches [k]: the grenade's up-down turn from his view to point + error, radians, and whether its arc gets there, floor_z, floor_found
        [k]: the floor that holds him then)"""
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
                z, found, at = self.floor_below(i, path, place)
                point = np.array([at[0], at[1], (z if found else place[2] + MINS[2]) + PF_LIFT])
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
            z, found, _ = self.floor_below(i, path, place)
        return place, point, error, t, turn_up, reach >= 0.0, z, found

    def rocket_meets_him(self, F, seats, ways, wall_dist):
        """what a rocket fired now by each of `seats` (the enemy noticed in view) along ways [k, 3] from his eye does, its line meeting the world
        wall_dist [k] units on: flown frame by frame as the game flies it, against the enemy's box at the end of each frame on his path, with his sight
        error (sight_shift). It bursts on the box where it enters it before the wall, else at the wall -> dict(direct [k] bool, dist [k] units: from the
        burst to his box then, 0 on him; points [k]: what it deals him, 100 on him, else the game's splash, 0 behind a wall; burst [k, 3])"""
        seats, way, wall = np.asarray(seats, np.int64), np.asarray(ways, np.float64), np.asarray(wall_dist, np.float64)
        n = len(seats)
        eye = np.asarray(F.eye, np.float64)[seats]
        first, stride = float(flown(RL, DT)), RF.RL_SPEED * DT
        last = 1 + np.maximum(np.ceil((wall - first) / stride - 1e-9), 0.0).astype(np.int64)     # (the frame it is at the wall)
        duck = np.asarray(self._enemy_as_seen["duck"], bool)[seats]
        top = np.where(duck, TOP_DUCK, TOP)
        K = int(last.max())
        at = np.zeros((n, K + 1, 3))
        for j, i in enumerate(seats):
            path, age_s, _ = self.enemy_path(F, int(i))
            k = int(last[j])
            at[j, :k + 1] = path.on_frames(age_s, k) + self.sight_shift(F, int(i))
            at[j, k + 1:] = at[j, k]
        ends = first + stride * np.arange(K)                  # [K] how far it has flown at the end of frames 1 .. K
        starts = np.concatenate([[MUZZLE[RL]], ends[:-1]])
        a = eye[:, None, :] + way[:, None, :] * np.minimum(starts[None, :], wall[:, None])[:, :, None]
        b = eye[:, None, :] + way[:, None, :] * np.minimum(ends[None, :], wall[:, None])[:, :, None]
        on = self._seg_box(a, b, at[:, 1:], np.broadcast_to(top[:, None], (n, K))) & (np.arange(1, K + 1)[None, :] <= last[:, None])
        direct, hit = on.any(1), on.argmax(1)
        burst = (eye + way * wall[:, None]).astype(np.float32)
        r = np.arange(n)
        muzzle = (eye + way * MUZZLE[RL]).astype(np.float32)
        if direct.any():
            d_ = np.nonzero(direct)[0]
            burst[d_] = RF.box_entry(a[d_, hit[d_]], b[d_, hit[d_]], at[d_, hit[d_] + 1], top[d_])
        burst = RF.snap_towards(burst, muzzle)
        dist, points, reached = RF.splash_on(self.w, self.sight, burst, at[r, last].astype(np.float32), duck)
        return dict(direct=direct, dist=np.where(direct, 0.0, np.asarray(dist, np.float64)),
                    points=np.where(direct, float(W_DMG[RL]), points * reached), burst=burst)

    def rocket_gets_there(self, seats, eyes, points, within=BURSTS_BY):
        """[k] bool: a rocket fired from eyes [k, 3] at points [k, 3] bursts within `within` units of the point (each seat's own trace, to whatever it
        meets: short of the point, or beyond it)"""
        eyes, to = np.asarray(eyes, np.float64), np.asarray(points, np.float64) - np.asarray(eyes, np.float64)
        dist = np.linalg.norm(to, axis=1) + 1e-6
        way = to / dist[:, None]
        far = np.asarray(self._backstop_frac(np.asarray(seats, np.int64), eyes.astype(np.float32), way.astype(np.float32)), np.float64) * RAIM_FAR
        return np.abs(far - dist) <= within

    def turn_to(self, F, seats, point, eye=None):
        """degrees from the view of each of `seats` to point [k, 3] (yaw, pitch; + = left, down), from his eye this frame (or eye [k, 3])"""
        seats = np.asarray(seats, np.int64)
        return self._aim_at(np.asarray(F.eye, np.float64)[seats] if eye is None else np.asarray(eye, np.float64), np.asarray(point, np.float64), np.asarray(F.yaw, np.float64)[seats],
                            np.asarray(F.pitch, np.float64)[seats])
