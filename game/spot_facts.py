"""(3.1, docs/design/TABLES.md section 7a; WORKLOG W-095) What a spot is like: 24 named facts for every standing point of a map, made
once a map from the route graph and the map's geometry and kept in the data folder. Map knowledge a good player has before the game
starts; the same every game.

The standing points are the route field's points (`ways_between.game_field(game).nodes`: a standing player's origin, his feet 24
units below), the dead ones (lava, slime, unreachable from every spawn) included. The ways are `ways_between.Ways` over that field.

"Sees": a clear line (trace fraction >= 0.999, as the game's own line of sight, game_senses_sight._los) by the sight's own trace and
mask (`game.sight`, the mask of shots and sight) from standing eye height at point a (origin + VIEW_H) to the middle of a standing
player's box at point b (origin + (MINS + MAXS) / 2 in height), the line no longer than SIGHT_FAR and both its ends inside the map's
bounds (the world model's box, World.bounds: the box is convex, so the whole line is then inside it; a line with an end outside
would run outside the map). A point does not see itself. Dead
points see nothing and are seen by nothing. The length of a sight line is from a's eye to b's box middle.

Shares are over the map's live standing points other than the point itself. Distances are in units, ways in seconds, stored raw (not
scaled or clipped: scaling is the input declaration's job); "no way" and "none on this map" are NaN, never a large number.

Every trace is made (no skip by the map's visibility set): a whole map's pairs take seconds.

File: `spot_facts/<map>_<graph key>_<version key>.npz` under settings.DATA (outside git), written through a temp file and os.replace,
its bytes the same on every build (fixed zip times). Holds facts [n, 24] float32, vis [n, ceil(n / 8)] uint8 (row a: the points a
sees, np.packbits order: point b is bit 7 - b % 8 of byte b // 8), the names, the graph key and the version key."""
import io
import os
import zipfile
import zlib

import numpy as np

VERSION = 3                                     # raise when a fact's definition or the file changes: another file
#                                                 (2, W-098: fact 22 is lava, slime and falls, no longer dead points; the clear
#                                                 distances stop at the map's bounds; a sight line with an end outside them is not seen.
#                                                 3, W-098: a fall is a ledge's edge, beside a floor; open air is none)
VERSION_KEY = "{:08x}".format(zlib.crc32("spot_facts version {}".format(VERSION).encode()) & 0xffffffff)
FOLDER = "spot_facts"

SIGHT_FAR = 8192.0                              # a line of sight longer than this is not seen (the hitscan weapons' reach)
LG_REACH = 768.0                                # the lightning gun's reach (facts 6, 7)
OPEN_FAR = 8192.0                               # the clear-distance rays' length (facts 3, 4, 5)
N_BEARINGS = 16                                 # level bearings of the openness rays: 0, 22.5, ... 337.5 degrees from +x
CLEAR = 0.999                                   # a trace this far along its line is clear (game_senses_sight._los)
NEAR_S, REACH_S, FAR_S = 1.0, 2.0, 3.0          # the ways' bounds of facts 12; 13 and 15; 14 (seconds, <=, <=, >)
HAZ_CELL = (16.0, 16.0, 8.0)                    # the hazard scan's cell (x, y, z units): lava, slime or a fall (fact 22)
FALL_G = 800.0                                  # the game's gravity (game/engine/sim_api.c qsim_reset: ps->gravity = 800; settings
#                                                 QL_FLOAT: a fall's speed down grows by exactly 20 a 25 ms frame)
FALL_OUT = 64.0                                 # below the map's lowest bound by more than this a player has fallen out of the map
#                                                 and dies (game/game_rounds.py, rec.fell_out)
MASK_PLAYER = 1 | 0x10000 | 0x2000000           # MASK_PLAYERSOLID (bg_public.h): solid, player clip, bodies: what stops a player

# name: what it holds, unit and range. In order: the column of facts.
FACTS = (
    ("height", "its height's rank among the map's live standing points: (live points lower than it) / (live points lower than the "
               "highest), 0 at the lowest height, 1 at the highest; ties share a rank; a dead point above or below them all reads 1 or 0 "
               "[share, 0 to 1]"),
    ("height over what it sees", "its height less the mean height of the points it sees (origins) [units, any sign]; NaN where it sees "
                                 "nothing"),
    ("openness mean", "the mean clear distance of 16 level rays from its eye (bearings 0, 22.5, ... 337.5 degrees from the map's +x), "
                      "by the sight's point trace and mask; a ray that meets nothing ends where it leaves the map's bounds (the world "
                      "model's box), so each is at most the way to that box's side [units, 0 up]"),
    ("openness shortest", "the shortest of those 16 clear distances [units, 0 up]"),
    ("ceiling", "the clear distance straight up from its eye, by the sight's trace and mask, ending at the map's top bound where it "
                "meets nothing [units, 0 up]"),
    ("sees within lightning reach", "the share of the other live standing points it sees with a sight line of at most 768 units "
                                    "[share, 0 to 1]"),
    ("sees beyond lightning reach", "the share of the other live standing points it sees with a sight line longer than 768 units "
                                    "(and at most 8,192) [share, 0 to 1]"),
    ("longest line of sight", "the length of its longest sight line to a point it sees (eye to box middle) [units, 0 to 8,192]; NaN "
                              "where it sees nothing"),
    ("sees the mega", "1 when a clear line by the sight's trace runs from its eye to the place of a mega health of the map (the item's "
                      "place as the game holds it, dropped to the floor; any of them where there are more), at most 8,192 long, both "
                      "ends inside the map's bounds, else 0 [flag]; NaN on a "
                      "map without one"),
    ("sees the red armor", "the same for a red armor [flag]; NaN on a map without one"),
    ("sees the yellow armors", "the share of the map's yellow armors whose place it sees that way [share, 0 to 1]; NaN on a map "
                               "without one"),
    ("cover", "over the live points within 1 s of way from it (itself excluded): the mean of (points it sees that the neighbour does "
              "not see) / (points it sees) [share, 0 to 1]; NaN where it sees nothing or has no such neighbour"),
    ("ground in reach", "the number of live standing points within 2 s of way from it, itself excluded [count]"),
    ("ways off", "the number of different first steps (Ways.step) among its shortest ways to the live points more than 3 s of way "
                 "away [count]"),
    ("pad or teleporter in reach", "1 when a step of a shortest way from it to a live point within 2 s of way is a jump pad's or a "
                                   "teleporter's (the route field's own marks: RouteField._enter), else 0 [flag]"),
    ("way to the mega", "the seconds of way from it to the standing point of the mega's place (the nearest mega where there are more) "
                        "[seconds]; NaN where there is no way or no mega"),
    ("way to the red armor", "the same for the red armor [seconds]; NaN where no way or none"),
    ("way to the nearest yellow armor", "the same for the nearest yellow armor [seconds]; NaN where no way or none"),
    ("way to the nearest rocket launcher", "the same for the nearest rocket launcher's pad [seconds]; NaN where no way or none"),
    ("way to the nearest railgun", "the same for the nearest railgun's pad [seconds]; NaN where no way or none"),
    ("way to the nearest lightning gun", "the same for the nearest lightning gun's pad [seconds]; NaN where no way or none"),
    ("hazard", "the straight distance from it (a standing player's origin) to the middle of the nearest 16 x 16 x 8-unit cell of "
               "the map's bounds that hurts or kills: its middle is in lava or slime; or it is a fall, a ledge's edge: a cell a player "
               "can be in (joined through open space to a live standing point: playable()), where a standing player's box with its "
               "origin at the middle is clear of what stops a player and, let fall straight down from rest, drops more than 256 units "
               "before it lands (the shortest drop the game's fall damage hurts: fall_drop()) or does not land above 64 units below the "
               "map's lowest bound (falling out of the map, a death), and beside which (one of its four level face neighbours) a "
               "standing player's box is clear and rests on a floor (a drop of at most 22 units, the game's step height, lands it): a "
               "place he can step off a floor into a drop that hurts or leaves the map. Open air with no floor beside it is no fall; dead "
               "standing points as such do not count [units, 0 up]; NaN on a map with no such cell"),
    ("way to a spawn", "the seconds of way from it to the standing point of the nearest spawn point [seconds]; NaN where there is no "
                       "way"),
    ("seen from", "the share of the other live standing points that see it [share, 0 to 1]"),
)
NAMES = tuple(name for name, _ in FACTS)
N_FACTS = len(NAMES)
assert N_FACTS == 24
COL = {name: k for k, name in enumerate(NAMES)}
TRAVEL = ("MH", "RA", "YA", "RL", "RG", "LG")   # facts 16 to 21: the item labels (game_base3_instr.ITEM_DEFS' slot labels)
# the facts whose meaningful end is the smaller one: a zone's best is its minimum (the quickest way); every other fact's best is its maximum
BEST_MIN = frozenset(("way to the mega", "way to the red armor", "way to the nearest yellow armor", "way to the nearest rocket launcher",
                      "way to the nearest railgun", "way to the nearest lightning gun", "way to a spawn"))


class MapWorld:
    """what the facts read of a map besides its route field: the engine's world (traces, contents, bounds), the sight's mask, the
    items' places and slot labels, the spawn points, the map's BSP tree (pvs.Vis: which leaf, which cluster)"""

    def __init__(self, w, sight, item_pos, item_labels, spawns, pvs):
        self.w = w
        self.sight = sight
        self.item_pos = np.asarray(item_pos, np.float32).reshape(-1, 3)
        self.item_labels = list(item_labels)
        self.spawns = np.asarray(spawns, np.float32).reshape(-1, 3)
        self.pvs = pvs


def world_of(game):
    """the map's world as a game has it: its engine world (`w`), the sight's mask (`sight`), the items' places (`item_pos`, dropped to
    the floor) and slot labels (`item_def[k][4]`: MH, RA, YA, RL, RG, LG, ...), its spawn points (`spawns`), its BSP tree (`pvs`)"""
    return MapWorld(game.w, game.sight, game.item_pos, [d[4] for d in game.item_def], game.spawns, game.pvs)


def inside(world, points):
    """each point inside the map's bounds (the world model's box, World.bounds; its faces included) -> bool [n]"""
    lo, hi = world.w.bounds()
    p = np.asarray(points, np.float64).reshape(-1, 3)
    return np.all((p >= np.asarray(lo, np.float64)) & (p <= np.asarray(hi, np.float64)), axis=1)


def to_bounds(world, starts, dirs):
    """the distance along each ray (starts [n, 3], unit dirs [k, 3]) to where it leaves the map's bounds -> [n, k] (0 for a start
    outside them)"""
    lo, hi = (np.asarray(b, np.float64) for b in world.w.bounds())
    s = np.asarray(starts, np.float64).reshape(-1, 3)
    d = np.asarray(dirs, np.float64).reshape(-1, 3)
    t = np.full((len(s), len(d)), np.inf)
    for k in range(3):
        dk = d[:, k][None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            tk = np.where(dk > 0, (hi[k] - s[:, k:k + 1]) / dk, np.where(dk < 0, (lo[k] - s[:, k:k + 1]) / dk, np.inf))
        t = np.minimum(t, tk)
    return np.where(inside(world, s)[:, None], np.maximum(t, 0.0), 0.0)


def eye_and_middle(nodes):
    """a standing player's eye (origin + VIEW_H) and the middle of his box (origin + (MINS + MAXS) / 2) at each standing point"""
    from game_base1_const import VIEW_H
    from game_base1_aim import MINS, MAXS
    nodes = np.asarray(nodes, np.float32)
    eye = nodes + np.array([0.0, 0.0, VIEW_H], np.float32)
    mid = nodes + np.array([0.0, 0.0, (float(MINS[2]) + float(MAXS[2])) / 2.0], np.float32)
    return eye, mid


def visibility(field, world):
    """which point sees which -> bool [n, n] (row a: the points a sees): every pair's line traced by the sight's trace"""
    n = len(field.nodes)
    dead = np.asarray(field.dead, bool)
    eye, mid = eye_and_middle(field.nodes)
    vis = np.zeros((n, n), bool)
    live = np.nonzero(~dead)[0]
    eye_in, mid_in = inside(world, eye), inside(world, mid)
    for a in live:
        b = live[live != a]
        far = np.linalg.norm(mid[b] - eye[a], axis=1) > SIGHT_FAR
        fr = world.w.lines(np.repeat(eye[a][None], len(b), 0), mid[b], mask=world.sight)
        vis[a, b] = (fr >= CLEAR) & ~far & eye_in[a] & mid_in[b]
    return vis


def _clear_rays(world, eye, dirs, far):
    """clear distance from each eye along each of the directions [k, 3] -> [n, k] units: point traces with the sight's mask (World.lines,
    as the sight's own line, game_senses_sight._los), each cut where the ray leaves the map's bounds (a ray that meets nothing has left
    the map through a gap: no sky or wall stopped it). A ray that ends on the sky reads its distance to the sky as it is: every map's
    sky shader is solid (contents 1), so the trace stops there. Not World.rays: those trace a 2-unit box, which stops short of a point
    trace by about a unit and at gaps a point passes"""
    eye = np.asarray(eye, np.float32)
    dirs = np.asarray(dirs, np.float32)
    out = np.zeros((len(eye), len(dirs)), np.float64)
    for j, d in enumerate(dirs):
        out[:, j] = world.w.lines(eye, eye + np.float32(far) * d[None, :], mask=world.sight).astype(np.float64) * far
    return np.minimum(out, to_bounds(world, eye, dirs))


def bearings():
    ang = np.radians(np.arange(N_BEARINGS) * (360.0 / N_BEARINGS))
    return np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 1).astype(np.float32)


def fall_drop():
    """the longest straight drop from rest that the game's fall damage does not hurt (units): 256.
    The rule (game/game_pay.py, the fall damage): on the frame he lands, the speed down of the frame before, squared x 0.0001, above
    FALL_MED (40) costs 5 health. From rest his speed down after frame j is j x FALL_G x DT (20 x j, QL_FLOAT) and he has fallen
    FALL_G x DT^2 / 2 x j^2 (each frame moves at the mean of its two speeds, bg_pmove.c PM_SlideMove's gravity): 0.25 j^2. The speed
    before the landing frame is then (k x 20) for the first k with (k x 20)^2 x 0.0001 > FALL_MED (k = 32, 640 units a second) only
    if he is still falling after k frames: a drop of more than 0.25 k^2 = 256 units. (Ducked, the rule doubles the number: the
    standing drop is taken. tests/tables checks it against the engine's own falls)"""
    from game_base1_const import FALL_MED, DT
    step = FALL_G * DT
    k = 1
    while (k * step) ** 2 * 0.0001 <= FALL_MED:
        k += 1
    return FALL_G * DT * DT / 2.0 * k * k


def clusters(world, points):
    """the visibility cluster of each point's BSP leaf (-1: outside the map, in the void or in a wall) -> [n] int64: the engine's own
    descent of the tree (game/engine/q3/cm_test.c CM_PointLeafnum_r) in its own float arithmetic, done for all points at once: an
    axial plane (normal exactly +x, +y or +z, cm_load's PlaneTypeForNormal) reads p[axis] - dist, any other the float dot product
    less dist; below 0 the back child. (In float64, as pvs.Vis.leaves, 557 of toxicity's 4.6 million open cell middles found
    another leaf than the engine's CM_LeafCluster)"""
    V = world.pvs
    p = np.asarray(points, np.float32).reshape(-1, 3)
    pn = V.pn.astype(np.float32)
    pd = V.pd.astype(np.float32)
    ptype = np.where(pn[:, 0] == 1.0, 0, np.where(pn[:, 1] == 1.0, 1, np.where(pn[:, 2] == 1.0, 2, 3)))
    node = np.zeros(len(p), np.int64)
    todo = np.arange(len(p))
    rows = np.arange(len(p))
    while len(todo):
        nd = node[todo]
        pk = V.nplane[nd]
        n_ = pn[pk]
        pt = p[todo]
        t = ptype[pk]
        dot = (n_[:, 0] * pt[:, 0] + n_[:, 1] * pt[:, 1]) + n_[:, 2] * pt[:, 2]
        axial = pt[rows[:len(todo)], np.minimum(t, 2)]
        d = np.where(t < 3, axial - pd[pk], dot - pd[pk])
        node[todo] = np.where(d < 0, V.nchild[nd, 1], V.nchild[nd, 0])
        todo = todo[node[todo] >= 0]
    return V.lcluster[-1 - node]


def grid(world):
    """the hazard scan's cells over the map's bounds: (middles [nx * ny * nz, 3] float32 in x-major order, (nx, ny, nz), lo)"""
    lo, hi = world.w.bounds()
    axes = [np.arange(float(lo[k]) + HAZ_CELL[k] / 2.0, float(hi[k]), HAZ_CELL[k], dtype=np.float64) for k in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32), tuple(len(a) for a in axes), np.asarray(lo, np.float64)


def components(n, a, b):
    """the connected parts of the graph of n nodes with the undirected links (a[i], b[i]) -> [n] int64: each node's part, named by
    its smallest node. Plain numpy (the pinned interpreter's scipy.sparse does not load): every link hooks the larger of its two
    ends' roots under the smaller, then every node is pointed to its root, until no link joins two roots"""
    parent = np.arange(n, dtype=np.int64)
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    while True:
        pa, pb = parent[a], parent[b]
        differ = pa != pb
        if not differ.any():
            return parent
        np.minimum.at(parent, np.maximum(pa, pb)[differ], np.minimum(pa, pb)[differ])
        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt


def playable(world, seeds, mids=None, shape=None):
    """the cells of the grid a player can be in -> bool [cells]: the cells joined to a cell holding a seed (the live standing points'
    origins) through open cells, an open cell one whose middle is clear of what stops a player (MASK_PLAYERSOLID) and inside the map
    (its BSP leaf has a cluster), two face neighbours joined when the point trace between their middles is clear both ways (the
    engine's trace is not always the same both ways: 18 of 60,000 neighbour pairs on toxicity)"""
    if mids is None:
        mids, shape, _ = grid(world)
    lo = np.asarray(world.w.bounds()[0], np.float64)
    n = len(mids)
    open_ = (world.w.contents_n(mids) & MASK_PLAYER) == 0
    oi = np.nonzero(open_)[0]
    open_[oi] = clusters(world, mids[oi]) >= 0
    idx = np.arange(n).reshape(shape)
    rows, cols = [oi[:0]], [oi[:0]]
    for ax in range(3):
        a = np.take(idx, np.arange(shape[ax] - 1), axis=ax).ravel()
        b = np.take(idx, np.arange(1, shape[ax]), axis=ax).ravel()
        both = open_[a] & open_[b]
        a, b = a[both], b[both]
        for s in range(0, len(a), 1 << 20):
            pa, pb = mids[a[s:s + (1 << 20)]], mids[b[s:s + (1 << 20)]]
            clear = (world.w.lines(pa, pb, mask=MASK_PLAYER) >= 1.0) & (world.w.lines(pb, pa, mask=MASK_PLAYER) >= 1.0)
            rows.append(a[s:s + (1 << 20)][clear])
            cols.append(b[s:s + (1 << 20)][clear])
    lab = components(n, np.concatenate(rows), np.concatenate(cols))
    s = np.floor((np.asarray(seeds, np.float64).reshape(-1, 3) - lo) / np.asarray(HAZ_CELL)).astype(np.int64)
    ok = np.all((s >= 0) & (s < np.asarray(shape)), axis=1)
    si = np.ravel_multi_index(tuple(s[ok].T), shape)
    si = si[open_[si]]
    return open_ & np.isin(lab, np.unique(lab[si]))


def drops(world, mids, cells):
    """how far a standing player's box with its origin at each of these cells' middles falls straight down from rest before it lands
    -> [len(mids)] float64: NaN for a cell not asked or whose box is not clear of what stops a player, inf where it reaches FALL_OUT
    below the map's lowest bound without landing (one box trace a cell, MASK_PLAYERSOLID)"""
    from game_base1_aim import MINS, MAXS
    mins, maxs = np.asarray(MINS, np.float32), np.asarray(MAXS, np.float32)
    bottom = float(world.w.bounds()[0][2]) - FALL_OUT
    out = np.full(len(mids), np.nan)
    for c in cells:
        p = mids[c]
        tr = world.w.trace(p, np.array([p[0], p[1], bottom], np.float32), mins, maxs, mask=MASK_PLAYER)
        if tr["startsolid"] or tr["allsolid"]:
            continue
        out[c] = np.inf if tr["fraction"] >= 1.0 else float(p[2]) - float(tr["endpos"][2])
    return out


def beside(flag, shape):
    """the cells with a flagged level face neighbour (x +- 1 or y +- 1, the same z) -> bool [cells]"""
    f = np.asarray(flag, bool).reshape(shape)
    out = np.zeros(shape, bool)
    out[1:] |= f[:-1]
    out[:-1] |= f[1:]
    out[:, 1:] |= f[:, :-1]
    out[:, :-1] |= f[:, 1:]
    return out.ravel()


def hazard_cells(world, seeds, kinds=False):
    """the middles of the cells of the map's bounds that hurt or kill (fact 22) -> [k, 3] float32 (kinds=True: also [k] int8, 0 lava or
    slime, 1 a fall the fall damage hurts, 2 a fall out of the map). seeds: the live standing points' origins (playable()).
    Lava or slime: the middle's contents. A fall: a ledge's edge, a place he can step off a floor into a drop that hurts or leaves the
    map: a playable cell (playable()) where a standing player's box with its origin at the middle is clear of what stops a player and,
    let fall straight down, drops more than fall_drop() before it lands, or reaches FALL_OUT below the map's lowest bound without
    landing; and one of its four level face neighbours is a floor cell: playable, its box clear and landed by a drop of at most
    qsim.QL_STEP (the game's step height, 22 units). Open air with no floor beside it is no fall. One box trace a playable cell
    (drops()): a point trace from the box's bottom is no stand-in (on toxicity a point trace from three such bottoms stops 3 to 27
    units down on a slope the box falls through)"""
    from game_base2_pay import C_LAVA, C_SLIME
    from qsim import QL_STEP as STEP              # the game's step height, 22 (qsim.py; set_params2 in game_setup_arena.py)
    mids, shape, lo = grid(world)
    h = fall_drop()
    lava = (world.w.contents_n(mids) & (C_LAVA | C_SLIME)) != 0
    drop = drops(world, mids, np.nonzero(playable(world, seeds, mids, shape) & ~lava)[0])
    edge = beside(drop <= STEP, shape)
    kind = np.full(len(mids), -1, np.int8)
    kind[lava] = 0
    kind[(drop > h) & np.isfinite(drop) & edge] = 1
    kind[np.isinf(drop) & edge] = 2
    keep = kind >= 0
    return (mids[keep], kind[keep]) if kinds else mids[keep]


def _nearest(points, targets):
    """the straight distance from each point to the nearest target [n] (inf: no target)"""
    out = np.full(len(points), np.inf, np.float64)
    if not len(targets):
        return out
    p64, t64 = np.asarray(points, np.float64), np.asarray(targets, np.float64)
    for s in range(0, len(t64), 4096):
        d = np.linalg.norm(p64[:, None, :] - t64[None, s:s + 4096, :], axis=2)
        out = np.minimum(out, d.min(1))
    return out


def item_points(field, world, label):
    """the standing points of the items with this slot label (the route field's own nearest point, as its goals are found)"""
    idx = [k for k, lab in enumerate(world.item_labels) if lab == label]
    if not idx:
        return np.zeros(0, np.int64)
    return np.asarray(field.locate(world.item_pos[idx].astype(np.float32)), np.int64).reshape(-1)


def build(field, world, ways):
    """the 24 facts of every standing point and which point sees which -> (facts [n, 24] float32, vis [n, ceil(n / 8)] uint8 packed).
    ways: the field's ways_between.Ways (ways_between.Ways(field, map_name)); required"""
    import ways_between as WB
    n = len(field.nodes)
    nodes = np.asarray(field.nodes, np.float32)
    dead = np.asarray(field.dead, bool)
    live = ~dead
    n_live = int(live.sum())
    others = np.where(live, n_live - 1, n_live).astype(np.float64)      # the other live points of each point
    if ways is None:
        raise ValueError("build needs the field's Ways (ways_between.Ways(field, map_name))")
    T = ways.T                                                            # T[b, a]: seconds from a to b
    step = ways.step
    reach = (T < WB.NO_WAY / 2)
    eye, mid = eye_and_middle(nodes)
    F = np.full((n, N_FACTS), np.nan, np.float64)

    # 1. height
    z = nodes[:, 2].astype(np.float64)
    zl = np.sort(z[live])
    lower = np.searchsorted(zl, z, side="left").astype(np.float64)
    F[:, 0] = np.minimum(lower / max(1.0, float(np.searchsorted(zl, zl[-1], side="left"))), 1.0)   # (a dead point above them all: 1)

    # which point sees which
    vis = visibility(field, world)
    dist = np.linalg.norm(mid[None, :, :].astype(np.float64) - eye[:, None, :].astype(np.float64), axis=2)    # [a, b] sight line
    n_seen = vis.sum(1).astype(np.float64)
    has = n_seen > 0
    # 2. height over what it sees
    F[has, 1] = z[has] - (vis[has].astype(np.float64) @ z) / n_seen[has]
    # 3, 4, 5. openness, ceiling
    lv = _clear_rays(world, eye, bearings(), OPEN_FAR)
    F[:, 2], F[:, 3] = lv.mean(1), lv.min(1)
    F[:, 4] = _clear_rays(world, eye, np.array([[0.0, 0.0, 1.0]], np.float32), OPEN_FAR)[:, 0]
    # 6, 7. what it sees, within and beyond the lightning's reach
    near = dist <= LG_REACH
    F[:, 5] = (vis & near).sum(1) / np.maximum(others, 1.0)
    F[:, 6] = (vis & ~near).sum(1) / np.maximum(others, 1.0)
    # 8. longest line of sight
    F[has, 7] = np.where(vis, dist, -1.0).max(1)[has]
    # 9, 10, 11. sees the big items
    for col, label, share in ((8, "MH", False), (9, "RA", False), (10, "YA", True)):
        idx = [k for k, lab in enumerate(world.item_labels) if lab == label]
        if not idx:
            continue
        seen = np.zeros((n, len(idx)), bool)
        eye_in = inside(world, eye)
        for j, k in enumerate(idx):
            target = np.repeat(world.item_pos[k][None], n, 0)
            fr = world.w.lines(eye, target, mask=world.sight)
            seen[:, j] = (fr >= CLEAR) & (np.linalg.norm(target - eye, axis=1) <= SIGHT_FAR) & live & eye_in & inside(world, target)
        F[:, col] = seen.mean(1) if share else seen.any(1)
    # 12. cover
    vf = vis.astype(np.float32)
    both = (vf @ vf.T).astype(np.float64)                                 # [p, q]: points both see
    nb = live[:, None] & live[None, :] & (T.T <= NEAR_S) & ~np.eye(n, dtype=bool)    # [p, q]: q within 1 s of way from p
    for p in np.nonzero(has & nb.any(1))[0]:
        q = np.nonzero(nb[p])[0]
        F[p, 11] = float(np.mean((n_seen[p] - both[p, q]) / n_seen[p]))
    # 13. ground in reach
    in_reach = live[:, None] & (T <= REACH_S) & ~np.eye(n, dtype=bool)    # [b, a]: b within 2 s of way from a
    F[:, 12] = in_reach.sum(0)
    # 14. ways off
    far_ = live[:, None] & reach & (T > FAR_S)                            # [b, a]
    for a in range(n):
        F[a, 13] = len(np.unique(step[far_[:, a], a]))
    # 15. a jump pad or teleporter on a way within 2 s: does the way from a to b take one, for every pair (pointer doubling)
    cols = np.arange(n)
    ptr = np.where(step >= 0, step.astype(np.int64), cols[None, :])       # ptr[b, u]: the point after u toward b (u itself at the end)
    takes = np.zeros((n, n), bool)
    for (u, s) in field._enter:
        takes[:, u] |= step[:, u] == s
    rows = cols[:, None]
    for _ in range(64):
        takes = takes | takes[rows, ptr]
        nxt = ptr[rows, ptr]
        if np.array_equal(nxt, ptr):
            break
        ptr = nxt
    else:
        raise RuntimeError("a way longer than 2^64 steps")
    F[:, 14] = (takes & in_reach).any(0)
    # 16 to 21. travel
    for col, label in zip(range(15, 21), TRAVEL):
        pts = item_points(field, world, label)
        if not len(pts):
            continue
        t = T[pts].astype(np.float64)                                     # [items, a]
        t[t >= WB.NO_WAY / 2] = np.inf
        best = t.min(0)
        F[:, col] = np.where(np.isfinite(best), best, np.nan)
    # 22. hazard: lava, slime and falls (dead standing points as such do not count)
    hz = _nearest(nodes, hazard_cells(world, nodes[live]))
    F[:, 21] = np.where(np.isfinite(hz), hz, np.nan)
    # 23. spawn
    sp = np.asarray(field.locate(world.spawns.astype(np.float32)), np.int64).reshape(-1)
    t = T[sp].astype(np.float64)
    t[t >= WB.NO_WAY / 2] = np.inf
    best = t.min(0) if len(sp) else np.full(n, np.inf)
    F[:, 22] = np.where(np.isfinite(best), best, np.nan)
    # 24. seen from
    F[:, 23] = vis.sum(0) / np.maximum(others, 1.0)
    return F.astype(np.float32), np.packbits(vis, axis=1)


def file_bytes(facts, vis, key):
    """the file's bytes: an npz (np.load reads it) whose zip entries carry a fixed time, so one build is one set of bytes"""
    arrays = dict(facts=np.ascontiguousarray(facts, np.float32), vis=np.ascontiguousarray(vis, np.uint8), key=np.array(key),
                  version=np.array(VERSION_KEY), names=np.array(NAMES))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("facts", "vis", "key", "version", "names"):
            one = io.BytesIO()
            np.lib.format.write_array(one, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0                           # (zipfile writes 3 on Linux: the files are the same bytes on both)
            info.external_attr = 0o600 << 16
            zf.writestr(info, one.getvalue())
    return buf.getvalue()


class SpotFacts:
    """the spot facts of one map (made, or read from the data folder). field: the route field the ways are taken on
    (ways_between.game_field(game)); world: MapWorld (world_of(game)), needed only to make the file"""

    def __init__(self, field, world, map_name, folder=None, make=True, ways=None):
        import settings
        import ways_between as WB
        self.field = field
        self.map_name = map_name
        self.key = WB.graph_key(field)
        self.folder = folder or os.path.join(settings.DATA, FOLDER)
        self.path = os.path.join(self.folder, "{}_{}_{}.npz".format(map_name, self.key, VERSION_KEY))
        self.names = NAMES
        self.made = False
        self.n = len(field.nodes)
        if os.path.exists(self.path):
            with np.load(self.path, allow_pickle=False) as z:
                assert str(z["key"]) == self.key and str(z["version"]) == VERSION_KEY
                assert tuple(str(s) for s in z["names"]) == NAMES
                self.facts, self.vis = z["facts"], z["vis"]
        elif make:
            if world is None:
                raise ValueError("making the spot facts needs the map's world (world_of(game))")
            self.facts, self.vis = build(field, world, ways if ways is not None else WB.Ways(field, map_name))
            self.made = True
            os.makedirs(self.folder, exist_ok=True)
            tmp = "{}.{}.tmp.npz".format(self.path[:-4], os.getpid())
            with open(tmp, "wb") as f:
                f.write(file_bytes(self.facts, self.vis, self.key))
            os.replace(tmp, self.path)
        else:
            raise FileNotFoundError(self.path)
        assert self.facts.shape == (self.n, N_FACTS) and self.vis.shape == (self.n, (self.n + 7) // 8)

    @classmethod
    def of_game(cls, game, map_name, folder=None, make=True):
        """the facts of the field a network's seat takes its ways from (ways_between.game_field)"""
        import ways_between as WB
        return cls(WB.game_field(game), world_of(game), map_name, folder=folder, make=make)

    def sees(self, a, b):
        """point a sees point b (arrays broadcast)"""
        a, b = np.broadcast_arrays(np.asarray(a, np.int64), np.asarray(b, np.int64))
        return ((self.vis[a, b >> 3] >> (7 - (b & 7))) & 1).astype(bool)

    def column(self, name):
        return self.facts[:, COL[name]]

    def zone(self, zones):
        """per zone of the map (zonemap.Zones: node_zone, a zone a standing point), over the zone's live points -> dict(mean [k, 24],
        best [k, 24]): best is the maximum, the minimum for the facts in BEST_MIN (the ways' seconds: the quickest); NaNs are left out,
        NaN where a zone has no live point or no value"""
        nz = np.asarray(zones.node_zone, np.int64)
        assert len(nz) == self.n, "the zones file's points ({}) are not the route field's ({})".format(len(nz), self.n)
        live = ~np.asarray(self.field.dead, bool)
        mean = np.full((zones.k, N_FACTS), np.nan, np.float32)
        best = np.full((zones.k, N_FACTS), np.nan, np.float32)
        lo = np.array([name in BEST_MIN for name in NAMES])
        for k in range(zones.k):
            rows = self.facts[(nz == k) & live].astype(np.float64)
            for c in range(N_FACTS):
                v = rows[:, c][~np.isnan(rows[:, c])]
                if len(v):
                    mean[k, c] = v.mean()
                    best[k, c] = v.min() if lo[c] else v.max()
        return dict(mean=mean, best=best)
