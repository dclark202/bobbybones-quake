"""(3.1, W-105; BACKLOG B-14) The trace a seat's senses use: methods of the game (DuelEnv).

Every sense that traces the world reads the seat's own per-player setting SENSE_POINT (game/game_seats.py SEAT_OWN; settings file
[player.senses]; saved with the network, CLAUDE.md rule 10):
  on (the file's value, the student's): a thin line (a point trace, the engine's qsim_lines_m), as the real game's sight
     (BotEntityVisible, the client's crosshair scan: traces with no box);
  off (3.0c's and 3.0d's game; a save made before 3.1, the teacher, plays it: game/settings_30c.py BEFORE_31): the 2-unit box the
     engine's qsim_rays* trace, the call made exactly as before.
A seat with it off computes every number as before to the bit: when no seat of a call has it on, the call is the old one, whole; when
some do, the others' rows go to the old call on their own (each trace of the engine is its own: a row's number does not depend on the
other rows of the call).

Two kinds of site:
  rays (_sense_rays, _sense_rays_each, _sense_rays_md): a ray's fraction of its length; the point trace runs from the same origin to
     the same end (origin + length x direction), with the call's own mask (None: what stops a player, MASK_PLAYERSOLID);
  the item sight's rule (_sense_sees: the item slots, the beliefs' looks, the item rows, the dropped weapon): off, the old rule (the
     box ray toward the thing, up to `reach`, reaching to 24 units short of it); on, the enemy sight's own line test to the thing's
     place (_los: a point trace with the sight mask, fraction >= 0.999), so the two sights agree by construction (W-099 point 3).

Not senses, and not read through here: the wall, floor, ceiling, long and hazard rays around his own body (owner, W-100: "the wall and
floor rays keep their mask"; they keep the box too), the stand-up check, the map's tables (nav, hazards), the server's on-the-ground
test. An instant shot's hit is a rule of the game, the same for every seat: a point (game/game_weapons.py _shot_line)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names: np, PLAYER_MASK)


def point_rays(w, origins, dirs, maxdists, mask):
    """the point traces of rays: origins [n, 3], dirs [n, k, 3] (unit), maxdists a number or [n], mask (None: what stops a player)
    -> [n, k] fractions of each ray's length (1: nothing met), as the engine's box rays give them"""
    origins = np.asarray(origins, np.float32).reshape(-1, 3)
    dirs = np.asarray(dirs, np.float32).reshape(len(origins), -1, 3)
    k = dirs.shape[1]
    md = np.broadcast_to(np.asarray(maxdists, np.float32).reshape(-1), (len(origins),)).astype(np.float32)
    ends = origins[:, None, :] + dirs * md[:, None, None]
    starts = np.repeat(origins[:, None, :], k, 1)
    fr = w.lines(starts.reshape(-1, 3), ends.reshape(-1, 3).astype(np.float32), mask=PLAYER_MASK if mask is None else int(mask))
    return fr.reshape(len(origins), k)


class GameSenseTracePart:
    """the trace each seat's senses use (SENSE_POINT)"""

    def _sense_point(self, seats):
        """per seat of `seats` (one a row of the call), whether its senses trace a point -> bool [len(seats)]"""
        return np.asarray(self.seat("SENSE_POINT"), bool)[np.asarray(seats, np.int64).reshape(-1)]

    def _sense_split(self, seats, box, point, shape, dtype=np.float32):
        """box(rows) / point(rows) -> the rows' results (rows: a bool mask over the call's rows; None: all of them) -> the call's
        results [shape] of dtype: the box's whole, the old call unchanged, when no seat of the call traces a point"""
        pt = self._sense_point(seats)
        if not pt.any():
            return box(None)
        out = np.zeros(shape, dtype)
        bx = ~pt
        if bx.any():
            out[bx] = box(bx)
        out[pt] = point(pt)
        return out

    def _sense_rays_each(self, seats, origins, dirs, maxdist, mask=None):
        """World.rays_each (origins [n, 3], dirs [n, k, 3]) by each row's seat's trace"""
        origins = np.asarray(origins)
        dirs = np.asarray(dirs)

        def box(r):
            return self.w.rays_each(origins if r is None else origins[r], dirs if r is None else dirs[r], maxdist, mask=mask)
        return self._sense_split(seats, box, lambda r: point_rays(self.w, origins[r], dirs[r], maxdist, mask), dirs.shape[:2])

    def _sense_rays(self, seats, origins, dirs, maxdist, mask=None):
        """World.rays (origins [n, 3], the same dirs [k, 3] for every origin) by each row's seat's trace"""
        origins = np.asarray(origins)
        dirs = np.asarray(dirs, np.float32).reshape(-1, 3)

        def box(r):
            return self.w.rays(origins if r is None else origins[r], dirs, maxdist, mask=mask)

        def point(r):
            return point_rays(self.w, origins[r], np.repeat(dirs[None], int(r.sum()), 0), maxdist, mask)
        return self._sense_split(seats, box, point, (len(origins), len(dirs)))

    def _sense_rays_md(self, seats, origins, dirs, maxdists, mask):
        """World.rays_md (one ray an origin, each with its own length) by each row's seat's trace"""
        origins = np.asarray(origins)
        dirs = np.asarray(dirs)
        maxdists = np.asarray(maxdists)

        def box(r):
            return self.w.rays_md(origins if r is None else origins[r], dirs if r is None else dirs[r],
                                  maxdists if r is None else maxdists[r], mask=mask)
        return self._sense_split(seats, box, lambda r: point_rays(self.w, origins[r], dirs[r][:, None, :], maxdists[r], mask)[:, 0],
                                 (len(origins),))

    def _sense_sees(self, seats, eye, target, unit_dir, dist, reach, box_call="each"):
        """the item sight's rule, one row a (seat, thing): seats [m], eye [m, 3], target [m, 3] (the thing's place), unit_dir [m, 3]
        (eye to target), dist [m] (eye to target), reach (the box ray's length; a number) -> bool [m] he sees it.
        Off: the box ray toward it (box_call "each": World.rays_each, "md": World.rays_md, as each site made it), the sight mask, reaching
        to 24 units short of it. On: the enemy sight's line test to its place (_los)."""
        eye, target, unit_dir, dist = np.asarray(eye), np.asarray(target), np.asarray(unit_dir), np.asarray(dist)

        def box(r):
            e_, u_, d_ = (eye, unit_dir, dist) if r is None else (eye[r], unit_dir[r], dist[r])
            if box_call == "md":
                frac = self.w.rays_md(e_, u_, np.full(len(e_), reach, np.float32), mask=self.sight)
            else:
                frac = self.w.rays_each(e_, u_[:, None, :], reach, mask=self.sight)[:, 0]
            return frac * reach >= d_ - 24
        return self._sense_split(seats, box, lambda r: self._los(eye[r], target[r]), (len(eye),), bool)
