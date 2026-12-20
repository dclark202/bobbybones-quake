"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 2, "The splash spot") The spot a rocket fired now is worth most at: the rockets' row's columns S1
to S5 (game/rocket_row.py writes them) and the trigger's fourth rocket fact after the turn. Methods of the game (DuelEnv); the trainer, the
checks and the server read the same ones.

WHERE THE ENEMY CAN BE when the rocket gets there (_spot_places), places with weights, for a seat that owns a loaded rocket launcher:
  seen on the ground   SPLASH_MOVES: he keeps going (his path, game/enemy_ahead.py), stops, turns back, strafes to the left or to the right, jumps.
                       He goes on as he is for SPLASH_HOLD_S from the moment he was seen, then changes to the new speed (RUN, level) within
                       SPLASH_CHANGE_S. Walls stop him, he stands on the floor there (one no more than DROP below; past a ledge he is left level)
  seen in the air      his arc alone
  hidden               (not noticed in view, believed under SPLASH_BELIEF_S ago, the brain has answered in this life) the brain's place for him at that moment,
                       between its place now and its place in half a second (brain_next_in: the seat runner's answer), and five places in a ring around it
                       (SPLASH_SPREAD x the brain's own spread), all six alike: together they lie as far off as the brain is unsure, which is how far off he
                       really is (W-245: 3.0d's end's error over its spread 1.14 in the middle, 2.2 on one of ten; a normal's 1.18 and 2.15); on the floor,
                       stopped by walls. The true place is never read.
Seen places carry his sight error (enemy_ahead.sight_shift), as his aim does. Each place is worked out at three moments around the flight to the middle one;
between them in a straight line.

WHAT A SPOT IS WORTH (spot_worth), points: the average over those places of what the rocket along that line deals him: 100 where it meets his box before a
wall, else the splash of its burst by the game's rule (rocket_flight: the distance to his box, 0 behind a wall), less SPLASH_OWN x his own splash. He is
never exactly at a place: a line meets his box there by the chance that a place off by SPLASH_OFF (sideways, up and down) still lies on it, and where it does
not the rocket flies on to the world behind. (Without it a line through the edge of one exact box counted 100 and the spot told 61 points dealt 42: flown on
recorded play, W-244.) A line whose splash would kill himself is never the spot.

THE SEARCH (splash_spots), one a seat a frame: every SPLASH_EVERY frames (and at once when there is no spot yet) lines in a grid over all the places and 110
units around them, lines to the surfaces by each place (its middle, the floor under it, the walls and the ceiling by the likeliest); then the four most
promising with the 24 lines around each. A spot is chosen by what a rocket aimed at it deals when it leaves up to a few degrees off, as his do: the average over
the lines SPLASH_HAND_DEG around it (_spot_patch), so that it does not lie on a ledge's very edge, where the next line flies past (W-245). The last spot stays
the spot until another is worth SPLASH_STAY more: the number he aims at does not jump between two equal places (nothing of his is held: it is an input). On the
frames between, the last spot (where it was, or moved along with the likeliest place) is traced and valued again, with the lines around it. What he is told the
spot is worth is its own line's worth, as of the spot under his crosshair."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
import rocket_flight as RF  # noqa: E402
from enemy_ahead import arrives, box_middle  # noqa: E402
from inputs_weapon_choice import would_kill  # noqa: E402

MOVES = tuple(float(x) for x in S.SPLASH_MOVES)              # keep going, stop, turn back, strafe left, strafe right, jump
HOLD_S, CHANGE_S = float(S.SPLASH_HOLD_S), float(S.SPLASH_CHANGE_S)
BELIEF_S, SPREAD = float(S.SPLASH_BELIEF_S), float(S.SPLASH_SPREAD)
OFF_SIDE, OFF_UP = (float(x) for x in S.SPLASH_OFF)
OWN, STAY, EVERY = float(S.SPLASH_OWN), float(S.SPLASH_STAY), int(S.SPLASH_EVERY)
RUN, JUMP_UP = 320.0, 270.0                                  # units a second: his run; his jump's upward speed
DROP = 70.0                                                  # units: a floor this far below or nearer is stood on
NPLACE = 6
RING_HID = np.array([[0.0, 0.0]] + [[math.cos(a), math.sin(a)] for a in np.arange(NPLACE - 1) * 2 * math.pi / (NPLACE - 1)])   # a hidden enemy's: the brain's place, five around it
T_STEP = 0.1                                                 # seconds: the moments the places are worked out at, around the middle one
AROUND = 110.0                                               # units: the grid covers this much beyond the places (a splash of 10 points or more)
GRID = (9, 7)                                                # the grid's lines across and up
BETTER = 1.0                                                 # points: of the nine lines around one, another takes its place for this much more
OWN_LEAST = 0.02                                             # of his rockets: a burst less likely than this is not counted against himself
BRAIN_HALF_S = 0.5                                           # seconds: the brain's second place
_U = np.linspace(-1.0, 1.0, GRID[0]), np.linspace(-1.0, 1.0, GRID[1])
GRID_UV = np.stack([x.ravel() for x in np.meshgrid(*_U)], 1)
HAND_DEG = float(S.SPLASH_HAND_DEG)                          # degrees: how far off a line his rocket leaves
PATCH = np.array([[a, b] for a in range(-2, 3) for b in range(-2, 3)], np.float64)           # 25 lines, HAND_DEG apart, around a line ...
INNER = np.nonzero(np.abs(PATCH).max(1) <= 1)[0]             # ... the nine whose own eight neighbours are among them
_D2 = ((PATCH[INNER][:, None, :] - PATCH[None]) ** 2).sum(2)
PATCH_W = np.where(np.abs(PATCH[INNER][:, None, :] - PATCH[None]).max(2) <= 1, np.exp(-0.5 * _D2), 0.0)
PATCH_W /= PATCH_W.sum(1, keepdims=True)                     # [9, 25] the chance his rocket leaves along each of the 25, aiming at each of the nine
KILLS = 100.0                                                # points: what a neighbour line whose splash would kill him counts against a line


_CDF_X = np.linspace(-4.0, 4.0, 257)
_CDF = np.array([0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) for x in _CDF_X])


SURFACES = ("none", "the floor he stands by", "a floor at another height", "a wall", "a ceiling")   # what a rocket burst on (burst_on)
LEDGE = 24.0                                                 # units: a floor this far above or below his feet is at another height


def chance_under(x):
    """the chance that an error of one standard deviation's size lies under x"""
    return np.interp(x, _CDF_X, _CDF)


def way_of(yaw, pitch):
    """[..., 3] the unit directions of these angles, radians (pitch down +)"""
    return np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)], -1)


def angles_of(way):
    return np.arctan2(way[..., 1], way[..., 0]), np.arctan2(-way[..., 2], np.hypot(way[..., 0], way[..., 1]))


def moved(v, tau):
    """[5, T, 2] how far a player who ran at v [2] when he was seen has come tau [T] seconds after: going on, stopped, turned back, strafing left, right"""
    speed = math.hypot(v[0], v[1])
    e = v / speed if speed > 40.0 else np.array([1.0, 0.0])  # (from a stand: any four ways)
    left = np.array([-e[1], e[0]])
    to = np.array([v, 0.0 * v, -RUN * e, RUN * left, -RUN * left])     # the speed each move comes to
    hold = np.minimum(tau, HOLD_S)
    rest = np.maximum(tau - HOLD_S, 0.0)
    turn = np.minimum(rest, CHANGE_S)
    part = turn * turn / (2.0 * CHANGE_S) + (rest - turn)    # (seconds of the new speed's worth: it comes in evenly over CHANGE_S)
    return v[None, None, :] * (hold + rest - part)[None, :, None] + to[:, None, :] * part[None, :, None]


class GameSplashSpotPart:
    """the splash spot (see the module's note)"""

    def splash_forget(self, i):
        """seat i begins a life: it has no spot"""
        K = self.__dict__.get("sp_kept")
        if K is not None:
            K["has"][i] = False

    # ---- where he can be

    def _hidden_place(self, seats, ahead_s):
        """(the brain's place [k, 3] for the enemy of each of `seats` ahead_s [k] seconds from this frame, its spread across [k], units)"""
        x = np.clip((self.bn_age[seats] + ahead_s) / BRAIN_HALF_S, 0.0, 1.0)
        at = self.bn_now[seats] + (self.bn_half[seats] - self.bn_now[seats]) * x[:, None]
        return at, self.bn_sd[seats, 0] + (self.bn_sd[seats, 1] - self.bn_sd[seats, 0]) * x

    def _spot_places(self, F, seats, seen):
        """the places of the enemy of each of `seats` (seen [k] or hidden) -> dict(Q [k, 3, NPLACE, 3], W [k, NPLACE] summing to 1, T [k, 3] seconds from
        now, top [k] his box's top, duck [k])"""
        k = len(seats)
        eye = np.asarray(F.eye, np.float64)[seats]
        Q, W, T = np.zeros((k, 3, NPLACE, 3)), np.zeros((k, NPLACE)), np.zeros((k, 3))
        duck = np.asarray(self._enemy_as_seen["duck"], bool)[seats] & seen
        start = np.zeros((k, 3))                             # (where each place's line from begins: walls stop him on it)
        stop, walk = np.zeros((k, 3, NPLACE), bool), np.zeros((k, 3, NPLACE), bool)    # (a place walls stop him on the way to; one to bring onto the floor)
        for j, i in enumerate(int(i) for i in seats):
            if not seen[j]:
                continue
            path, age_s, _ = self.enemy_path(F, i)
            (p, v, air, _), _ = self.seen_start(F, i)
            t = np.maximum(float(self.shot_meets(F, [i], RL)["flight_s"][0]) + T_STEP * np.array([-1.0, 0.0, 1.0]), DT)
            T[j], start[j] = t, p
            Q[j, :, 0] = [path.at(age_s + x) for x in t]
            if air:
                W[j, 0] = 1.0
                Q[j, :, 1:] = Q[j, :, :1]
                continue
            W[j] = MOVES
            tau = age_s + t
            Q[j, :, 1:5] = p
            Q[j, :, 1:5, :2] += moved(np.asarray(v[:2], np.float64), tau)[1:].transpose(1, 0, 2)
            rest = np.maximum(tau - HOLD_S, 0.0)
            Q[j, :, 5] = p
            Q[j, :, 5, :2] += v[None, :2] * tau[:, None]
            Q[j, :, 5, 2] += JUMP_UP * rest - 0.5 * 800.0 * rest * rest
            walk[j, :, 1:5] = stop[j, :, 1:] = True
        hid = np.nonzero(~seen)[0]
        if len(hid):
            s_ = seats[hid]
            now, _ = self._hidden_place(s_, np.zeros(len(s_)))
            T0 = arrives(RL, np.linalg.norm(now - eye[hid], axis=1))
            T0 = arrives(RL, np.linalg.norm(self._hidden_place(s_, T0)[0] - eye[hid], axis=1))
            T[hid] = np.maximum(T0[:, None] + T_STEP * np.array([-1.0, 0.0, 1.0]), DT)
            for m in range(3):
                at, sd = self._hidden_place(s_, T[hid, m])
                Q[hid, m] = at[:, None, :]
                Q[hid, m, :, :2] += RING_HID[None] * (SPREAD * sd)[:, None, None]
            W[hid] = 1.0
            walk[hid] = stop[hid] = True
            start[hid] = self._out_of_solid(Q[hid, 1, 0])
            Q[hid, :, :, 2] += (start[hid, 2] - Q[hid, 1, 0, 2])[:, None, None]
        self._stop_at_walls(Q, start, stop, walk)
        for j, i in enumerate(int(i) for i in seats):
            if seen[j]:
                Q[j] += self.sight_shift(F, i)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        return dict(Q=Q, W=W, T=T, duck=duck, top=np.where(duck, TOP_DUCK, TOP))

    def _out_of_solid(self, at):
        """[k, 3] the place itself, or raised to the first free height (the brain's place may lie a little under a floor)"""
        at = np.asarray(at, np.float64).copy()
        ups = np.array([0.0, 24.0, 48.0, 72.0])
        pts = at[:, None, :] + np.array([0.0, 0.0, 1.0])[None, None, :] * ups[None, :, None]
        free = (self.w.contents_n(pts.reshape(-1, 3).astype(np.float32)).reshape(len(at), len(ups)) & 1) == 0    # (1: CONTENTS_SOLID)
        at[:, 2] += np.where(free.any(1), ups[free.argmax(1)], 0.0)
        return at

    def _stop_at_walls(self, Q, start, which, walk):
        """the places `which` [k, 3, NPLACE] of Q stopped by the first wall from start [k, 3] (15 units short of it), those of `walk` then put on the floor under
        them (DROP below at most), the others kept above theirs"""
        a, m, b = np.nonzero(which)
        if not len(a):
            return
        p, q = start[a], Q[a, m, b]
        to = q - p
        far = np.linalg.norm(to, axis=1)
        frac = np.asarray(self.w.lines(p.astype(np.float32), q.astype(np.float32), mask=self.sight), np.float64)
        went = np.where(frac < 0.999, np.maximum(frac * far - 15.0, 0.0), far)
        q = p + to * (went / np.maximum(far, 1e-6))[:, None]
        down = np.array([[0.0, 0.0, -1.0]], np.float32)
        drop = np.asarray(self.w.rays((q + np.array([0.0, 0.0, 8.0])).astype(np.float32), down, 1024.0, mask=self.sight), np.float64)[:, 0] * 1024.0 - 8.0
        stand = q[:, 2] - drop - float(MINS[2])
        on = walk[a, m, b]
        q[:, 2] = np.where(on, np.where(drop < DROP, stand, q[:, 2]), np.maximum(q[:, 2], stand))
        Q[a, m, b] = q

    def burst_on(self, at, feet):
        """[k] an index of SURFACES: the surface within 5 units of the burst points at [k, 3], the floor first, then the ceiling, else a wall; feet [k] the
        height of the enemy's feet"""
        ways = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], np.float32)
        at = np.asarray(at, np.float64).reshape(-1, 3)
        fr = np.asarray(self.w.rays(at.astype(np.float32), ways, 5.0, mask=self.sight), np.float64)
        level = np.abs(at[:, 2] - 5.0 * fr[:, 0] - np.asarray(feet, np.float64)) <= LEDGE
        return np.where(fr[:, 0] < 1.0, np.where(level, 1, 2), np.where(fr[:, 1] < 1.0, 4, 3))

    # ---- what a line is worth

    def spot_worth(self, r, ways):
        """rows r [c] of this frame's places (self.sp), ways [c, 3] unit lines from those seats' eyes -> dict(worth [c] points, point [c, 3] on the line, half a unit
        before the world (the burst itself is at a whole unit: aiming at that would be another line), dist [c] units to the world along the line,
        flight_s [c] seconds until it bursts, on him or on the world, averaged as the worth is, kills [c] bool: his own splash would kill him)"""
        P = self.sp
        way = np.asarray(ways, np.float64)
        eye, c = P["eye"][r], len(r)
        dist = np.asarray(self.w.lines(eye.astype(np.float32), (eye + way * RAIM_FAR).astype(np.float32), mask=self.sight), np.float64) * RAIM_FAR   # (a point, as a rocket is: rays_md's is a box of 2 units)
        # a direct hit: the line meets the box of a place, at the moment the rocket is as far as it, before the wall: by its distance beside the box's middle
        # and its heights over the box's ground (OFF)
        q, W = P["direct"][r], P["W"][r]
        flat = np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-6)
        fx, fy = way[:, 0] / flat, way[:, 1] / flat
        to = q - eye[:, None, :]
        along, beside = to[:, :, 0] * fx[:, None] + to[:, :, 1] * fy[:, None], to[:, :, 0] * fy[:, None] - to[:, :, 1] * fx[:, None]
        half = (float(MAXS[0]) * (np.abs(fx) + np.abs(fy)))[:, None]   # (the box's half width across the line)
        slope = (way[:, 2] / flat)[:, None]
        over, rise = slope * along - to[:, :, 2], np.abs(slope) * half     # (the line's height over his origin at his middle; its change to the box's edge)
        near = np.maximum(along - half, 0.0) / flat[:, None]
        direct = (chance_under((half - beside) / OFF_SIDE) - chance_under((-half - beside) / OFF_SIDE)) * (
            chance_under((P["top"][r][:, None] - over + rise) / OFF_UP) - chance_under((float(MINS[2]) - over - rise) / OFF_UP))
        direct = np.where((along > -half) & (near < dist[:, None]) & (W > 0), direct, 0.0)
        # else its burst's splash on each place as it is then
        flight_s = arrives(RL, dist)
        burst = RF.snap_towards(eye + way * dist[:, None], eye + way * 14.0)
        x = np.clip((flight_s - P["T"][r, 1]) / T_STEP, -1.0, 1.0)[:, None, None]
        Q = P["Q"]
        then = Q[r, 1] + np.where(x < 0, (Q[r, 1] - Q[r, 0]) * x, (Q[r, 2] - Q[r, 1]) * x)
        duck = np.repeat(P["duck"][r], NPLACE)
        bursts = np.repeat(burst, NPLACE, 0)
        pts = RF.splash_points(RF.splash_dist(bursts, then.reshape(-1, 3), duck)).reshape(c, NPLACE)
        pts = np.where(W <= 0, 0.0, pts)
        i, j = np.nonzero(pts)
        if len(i):
            pts[i, j] *= RF.splash_open(self.w, self.sight, burst[i], then[i, j].astype(np.float32))
        dealt = (W * (direct * float(W_DMG[RL]) + (1.0 - direct) * pts)).sum(1)
        # his own splash: from the world's burst, and from each place's box the rocket may burst on
        share = W * direct
        own, kills = np.zeros(c), np.zeros(c, bool)
        at = np.concatenate([burst[:, None, :], eye[:, None, :] + way[:, None, :] * near[:, :, None]], 1).astype(np.float32)   # [c, 1 + NPLACE, 3]
        part = np.concatenate([1.0 - share.sum(1, keepdims=True), share], 1)
        i, j = np.nonzero((np.concatenate([dist[:, None], near], 1) < float(P_RADIUS[RL]) + 60.0) & (part > OWN_LEAST))
        if len(i):
            _, p, reached = RF.splash_on(self.w, self.sight, at[i, j], P["pos"][r[i]].astype(np.float32), P["own_duck"][r[i]])
            p = np.where(reached, RF.taken_points(p, True), 0.0)
            np.add.at(own, i, part[i, j] * p)
            kills[i[would_kill(P["hp"][r[i]], P["armor"][r[i]], p, float(ARMOR_ABSORB)) & (p > 0)]] = True
        flight_s = part[:, 0] * flight_s + (share * arrives(RL, near)).sum(1)
        return dict(worth=dealt - OWN * own, point=eye + way * np.maximum(dist - 0.5, 0.0)[:, None], dist=dist, flight_s=flight_s, kills=kills)

    # ---- the search

    def splash_spots(self, F):
        """this frame's spots, one a seat, worked out once: dict of [n] arrays: places (bool: there are places to value a spot by), has (bool: a spot worth more than
        0), point [n, 3], worth (points), flight_s, hidden (bool), middle [n, 3] (the likeliest place then). Also keeps the places for spot_worth (self.sp)"""
        kept = self.__dict__.get("sp_frame")
        if kept is not None and kept[0] is F:
            return kept[1]
        n = self.n
        out = dict(places=np.zeros(n, bool), has=np.zeros(n, bool), point=np.zeros((n, 3)), worth=np.zeros(n), flight_s=np.zeros(n), hidden=np.zeros(n, bool),
                   middle=np.zeros((n, 3)), row=np.full(n, -1, np.int64))
        self.sp_frame = (F, out)
        K = self.__dict__.get("sp_kept")
        if K is None or len(K["has"]) != n:
            K = self.sp_kept = dict(has=np.zeros(n, bool), point=np.zeros((n, 3)), middle=np.zeros((n, 3)), since=np.zeros(n, np.int64))
        alive = np.asarray(self.hp[:n]) > 0
        alone = np.asarray(self.kind)[np.arange(n) // self.G][:n] == MOVE
        want = (np.asarray(self.seat("SIDE_TABLES"), bool)[:n] | self.predicts(np.arange(n))) & alive & ~alone & np.asarray(self.has[:n], bool)[:, RL] & (
            np.asarray(self.ammo[:n])[:, RL] >= 1.0)
        seen = np.asarray(F.visible, bool)[:n]
        known = getattr(self, "bn_known", None)
        hidden = np.zeros(n, bool) if known is None else (~seen & np.asarray(known, bool)[:n] & (
            np.asarray(getattr(self, "v02_bt_now", np.full(n, 99.0)), np.float64)[:n] < BELIEF_S))
        want &= seen | hidden
        K["has"] &= want
        s_ = np.nonzero(want)[0]
        self.sp = None
        if not len(s_):
            return out
        P = self._spot_places(F, s_, seen[s_])
        eye = np.asarray(F.eye, np.float64)[s_]
        # (where he is when a rocket that meets him gets there: each place at its own distance's moment)
        t = arrives(RL, np.linalg.norm(P["Q"][:, 1] - eye[:, None, :], axis=2))
        x = np.clip((t - P["T"][:, 1:2]) / T_STEP, -1.0, 1.0)[:, :, None]
        direct = P["Q"][:, 1] + np.where(x < 0, (P["Q"][:, 1] - P["Q"][:, 0]) * x, (P["Q"][:, 2] - P["Q"][:, 1]) * x)
        self.sp = dict(P, eye=eye, direct=direct, pos=np.asarray(F.pos, np.float64)[s_], own_duck=np.asarray(self.duck[:n], bool)[s_],
                       hp=np.asarray(self.hp[:n], np.float64)[s_], armor=np.asarray(self.armor[:n], np.float64)[s_])
        out["places"][s_], out["hidden"][s_], out["row"][s_] = True, ~seen[s_], np.arange(len(s_))
        middle = direct[:, 0] + np.array([0.0, 0.0, 1.0]) * box_middle(P["duck"])[:, None]
        out["middle"][s_] = middle
        best = self._spot_none(len(s_))
        # the last spot: where it was, or moved along with the likeliest place, whichever is worth more now; and the eight lines around it
        old = np.nonzero(K["has"][s_])[0]
        if len(old):
            o_ = s_[old]
            two = np.stack([K["point"][o_], K["point"][o_] + middle[old] - K["middle"][o_]], 1) - eye[old][:, None, :]
            two /= np.maximum(np.linalg.norm(two, axis=2, keepdims=True), 1e-6)
            V = self.spot_worth(np.repeat(old, 2), two.reshape(-1, 3))
            w = np.where(V["kills"], -np.inf, V["worth"]).reshape(-1, 2)
            self._spot_patch(best, old, two[np.arange(len(old)), w.argmax(1)])
        K["since"][s_] += 1
        full = np.nonzero(~K["has"][s_] | (best["worth"] <= 0.0) | ((K["since"][s_] + s_) % EVERY == 0))[0]
        if len(full):
            self._spot_search(best, full, middle)
        has = best["worth"] > 0.0
        h_ = s_[has]
        out["has"][h_], out["worth"][h_], out["flight_s"][h_] = True, best["worth"][has], best["flight_s"][has]
        out["point"][h_] = best["point"][has]
        K["has"][s_] = has
        K["point"][h_], K["middle"][h_] = best["point"][has], middle[has]
        return out

    @staticmethod
    def _spot_none(k):
        """no spot yet for k rows: steady (the points a rocket aimed at it deals, off by his hand: what spots are chosen by), worth (the line's own), ..."""
        return dict(steady=np.full(k, -np.inf), worth=np.full(k, -np.inf), way=np.zeros((k, 3)), dist=np.zeros(k), point=np.zeros((k, 3)), flight_s=np.zeros(k))

    def _spot_patch(self, best, r, ways):
        """the lines `ways` [c, 3] (unit) of rows r, each with the 24 lines around it: the best of its inner nine by the average over where his rocket leaves
        (PATCH_W), the line itself unless another is BETTER; the best of each row taken into `best` where it is more than what is there"""
        c = len(r)
        yb, pb = angles_of(ways)
        step = math.radians(HAND_DEG)
        turn = np.minimum(step / np.maximum(np.cos(pb), 0.2), 0.5)
        y = yb[:, None] + turn[:, None] * PATCH[None, :, 0]
        p = np.clip(pb[:, None] + step * PATCH[None, :, 1], -1.55, 1.55)
        w25 = way_of(y, p)
        w25[:, len(PATCH) // 2] = ways
        V = self.spot_worth(np.repeat(r, len(PATCH)), w25.reshape(-1, 3))
        worth, kills = V["worth"].reshape(c, -1), V["kills"].reshape(c, -1)
        steady = (worth - KILLS * kills) @ PATCH_W.T         # [c, 9]
        steady = np.where(kills[:, INNER] | (worth[:, INNER] <= 0.0), -np.inf, steady)
        mid = len(INNER) // 2
        pick = np.where(steady.max(1) > steady[:, mid] + BETTER, steady.argmax(1), mid)
        ar = np.arange(c)
        top = steady[ar, pick]
        order = np.lexsort((-top, r))
        first = order[np.unique(r[order], return_index=True)[1]]
        rr = r[first]
        ok = np.isfinite(top[first]) & (top[first] > best["steady"][rr])
        first, rr = first[ok], rr[ok]
        at = first * len(PATCH) + INNER[pick[first]]
        best["steady"][rr], best["way"][rr] = top[first], w25.reshape(-1, 3)[at]
        for nm in ("worth", "dist", "point", "flight_s"):
            best[nm][rr] = V[nm][at]

    def _spot_search(self, best, full, middle):
        """the whole search for the rows `full` (see the module's note); the last spot stays unless what is found is worth STAY more"""
        P, eye, k = self.sp, self.sp["eye"][full], len(full)
        q, W = P["direct"][full], P["W"][full]
        to = q - eye[:, None, :]
        flat = np.maximum(np.hypot(to[:, :, 0], to[:, :, 1]), 1.0)
        mid_yaw = np.arctan2(middle[full, 1] - eye[:, 1], middle[full, 0] - eye[:, 0])
        yaw = (np.arctan2(to[:, :, 1], to[:, :, 0]) - mid_yaw[:, None] + np.pi) % (2 * np.pi) - np.pi
        pitch = np.arctan2(-to[:, :, 2], flat)
        off = W <= 0
        half = np.arctan2(AROUND, np.maximum(flat, AROUND * 0.5))
        lo_y, hi_y = (np.where(off, np.inf, yaw - half)).min(1), (np.where(off, -np.inf, yaw + half)).max(1)
        lo_p, hi_p = (np.where(off, np.inf, pitch - half)).min(1), (np.where(off, -np.inf, pitch + half)).max(1)
        lo_p, hi_p = np.maximum(lo_p, -1.5), np.minimum(hi_p, 1.5)
        y = mid_yaw[:, None] + (lo_y + hi_y)[:, None] / 2 + (hi_y - lo_y)[:, None] / 2 * GRID_UV[None, :, 0]
        p = (lo_p + hi_p)[:, None] / 2 + (hi_p - lo_p)[:, None] / 2 * GRID_UV[None, :, 1]
        ways = way_of(y, p).reshape(-1, 3)
        # the surfaces by the places: each place's middle and the floor under it; the walls and the ceiling by the likeliest
        mids = q + np.array([0.0, 0.0, 1.0]) * box_middle(P["duck"][full])[:, None, None]
        ax = np.array([[math.cos(a), math.sin(a), 0.0] for a in np.arange(8) * math.pi / 4] + [[0.0, 0.0, 1.0]], np.float32)
        m0 = middle[full]
        hit = np.asarray(self.w.rays(m0.astype(np.float32), ax, AROUND + 40.0, mask=self.sight), np.float64) * (AROUND + 40.0)
        walls = m0[:, None, :] + ax[None] * np.maximum(hit - 1.0, 0.0)[:, :, None]
        dn = np.asarray(self.w.rays(mids.reshape(-1, 3).astype(np.float32), np.array([[0.0, 0.0, -1.0]], np.float32), 1024.0, mask=self.sight), np.float64)
        floors = mids - np.array([0.0, 0.0, 1.0]) * (dn.reshape(k, NPLACE)[:, :, None] * 1024.0 - 2.0)
        pts = np.concatenate([mids, floors, walls], 1)
        near = (pts - eye[:, None, :])
        near /= np.maximum(np.linalg.norm(near, axis=2, keepdims=True), 1e-6)
        ng, ns = len(GRID_UV), pts.shape[1]
        lines = np.concatenate([ways.reshape(k, ng, 3), near], 1)
        V = self.spot_worth(np.repeat(full, ng + ns), lines.reshape(-1, 3))
        w = (V["worth"] - KILLS * V["kills"]).reshape(k, ng + ns)
        # the lines looked at closely: the best of all, the best of the grid with its neighbours counted half, the likeliest place's middle, the floor under it
        g = np.pad(w[:, :ng].reshape(k, GRID[1], GRID[0]), ((0, 0), (1, 1), (1, 1)), constant_values=0.0)
        g = (g[:, 1:-1, 1:-1] + 0.5 * (g[:, :-2, 1:-1] + g[:, 2:, 1:-1] + g[:, 1:-1, :-2] + g[:, 1:-1, 2:])).reshape(k, ng)
        pick = np.stack([w.argmax(1), g.argmax(1), np.full(k, ng), np.full(k, ng + NPLACE)], 1)
        new = self._spot_none(len(best["worth"]))
        self._spot_patch(new, np.repeat(full, pick.shape[1]), lines[np.arange(k)[:, None], pick].reshape(-1, 3))
        take = new["steady"][full] > best["steady"][full] + np.where(best["worth"][full] > 0.0, STAY, 0.0)
        t_ = full[take]
        for nm in best:
            best[nm][t_] = new[nm][t_]

    def spot_along(self, seats, yaw_deg, pitch_deg):
        """[k] float32, S5: what the spot a rocket along the views yaw_deg, pitch_deg [k] (degrees) from the eyes of `seats` bursts at is worth / 100, by the same
        average as the splash spot; 0 where there are no places to value it by"""
        out = np.zeros(len(seats), np.float32)
        S_ = self.splash_spots(self._rk_F)
        row = S_["row"][np.asarray(seats, np.int64)]
        g = np.nonzero(row >= 0)[0]
        if len(g):
            yr, pr = np.radians(np.asarray(yaw_deg, np.float64)[g]), np.radians(np.asarray(pitch_deg, np.float64)[g])
            out[g] = np.clip(self.spot_worth(row[g], way_of(yr, pr))["worth"] / 100.0, -1.0, 1.0)
        return out
