"""(3.1, docs/design/TABLES.md section 7; WORKLOG W-104) A map's places: groups of standing points drawn from the map knowledge (the
spot facts' visibility, game/spot_facts.py, and the ways between points, game/ways_between.py), in place of the old zone files
(game/zonemap.py, sim/zones/<map>.json, which stay for the frozen teacher). A place is a group of standing points, mostly on one level, that see
each other and lie a short way apart, joined on foot: a room or half a big room, a ledge, a landing, a corridor, a doorway. Inside a
place he can be seen from most of it; between two places there is cover or a change of level. The new network reads one row a place
(16 to 64 a map; owner 12-09: "a cap of 64 per map ... let the clustering decide largely what the regions should look like. Generally
verticality should probably not be merged").

The rule, one for every map (draw()):
1. Affinity of two live standing points a, b: how much they see each other, both ways counted ((sees(a, b) + sees(b, a)) / 2), times
   how near they are by way, exp(-(w / WAY_S)^2), w the way both ways halved ((seconds a -> b + seconds b -> a) / 2; a pair with no way
   in one direction has affinity 0), times how near they are in height, exp(-(dz / LEVEL_Z)^2), dz the difference of their standing
   heights. Height is a natural separator (a floor is cover for the ground below), so two levels rarely end in one place; they still
   may where they see each other fully and lie close by way. There is no hard limit on a place's height span.
2. Every live point starts as its own group. Two groups that touch on foot (a link of the on-foot graph between their members) are
   joined, the pair with the highest mean affinity over their cross pairs first, until no touching pair's mean affinity reaches
   MERGE_AT (average linkage, joins only along the on-foot graph: each group stays connected on foot). A ramp or a stair is
   continuous: its points' affinity falls with the rise between them, so a long one is cut into bands where the mean affinity of the
   two halves falls under MERGE_AT (where the cut falls is decided by the affinities: the joins that come first win).
3. A group of fewer than MIN_POINTS standing points (mostly single points on one-way spots, whose both-ways affinity is near zero with
   every group) joins the touching group whose nearest member is nearest by the shorter way and by height: the highest
   exp(-(w / WAY_S)^2) * exp(-(dz / LEVEL_Z)^2), w the shorter of the two one-way seconds between a point of the small group and a member
   of the touching group, taken at the pair where it is least, dz the height difference of that pair (ties: the lower group). A one-way
   spot belongs with the floor it is beside. Sight is not used in this step. Smallest group first, until none is left.
4. While a map has more than MAX_PLACES places, the smallest place (ties: the lower) joins the touching place with which its mean
   affinity (step 1) is highest (ties: the lower). Of the ten maps only furiousheights needs it: 67 places, 3 joins (the test
   reports the joins).
5. Places are numbered by their lowest standing point.
The number of places follows from the rule's parameters; it is not set per map. Owner 12-09: the finer grain ("I think finer looks
better honestly"; WAY_S 0.7 s against 0.9 s) and a floor of 4 points ("4"), so small ledges stand alone.

The on-foot graph: the route field's links (`radj`) less the teleporters (the walking map's "tele" links), the jump pads' links (the
route field's `_enter`) and the pros' jumps (`_jl`, the field with open jumps): his own walking, jumping and dropping. Taken both ways
(a drop off a ledge makes the ledge and the floor neighbours). On the ten maps it joins every live point into one part. "Neighbours"
are the places with an on-foot link between their members.

Per place: its members; its centre (the member with the least total seconds of way to the other members; a member with no way to some
member counts after every member that has one; ties: the lowest point); its neighbours and, for every pair of places, the share of the
point pairs across the two that see each other (both ways counted; on the diagonal: the share of a place's own ordered pairs that see
each other); the mean and the best of each spot fact over its live members (SpotFacts.zone's rule: best is the maximum, the minimum for
the ways' seconds).

File: `places/<map>_<graph key>_<spot facts' version key>_<this module's version key>.npz` under settings.DATA (outside git), written
through a temp file and os.replace, its bytes the same on every build (fixed zip times). The version key covers VERSION and every
parameter's value: another parameter, another file."""
import io
import json
import os
import types
import zipfile
import zlib

import numpy as np

VERSION = 4                                     # raise when the rule or the file changes (2: the affinity falls with height, two
#                                                 settings, the small groups' floor at MIN_POINTS points; 3: a small group joins by the
#                                                 shorter one-way way and height, not by sight; no dead ends; 4: the owner's choice, one
#                                                 setting (the finer grain), MIN_POINTS 4, the cap of MAX_PLACES as a rule step)
JUMP_VELOCITY = 275.0                           # the game's jump speed (game/qsim.py QL_PARAMS, set by game_setup_arena.py)
GRAVITY = 800.0                                 # the game's gravity (spot_facts.FALL_G)
JUMP_RISE = JUMP_VELOCITY ** 2 / (2.0 * GRAVITY)    # 47.27 units, one jump's rise (the test reports the places spanning more)
LEVEL_Z = JUMP_RISE                             # the height scale of the affinity: two points one jump's rise apart keep e^-1 (0.37) of
#                                                 it, two jumps' rise 0.02. Wrong if the pictures show one flat floor with small steps cut
#                                                 into places, or many places holding two levels (the test lists every place spanning
#                                                 more than a jump's rise, with its within-place sight share)
MIN_POINTS = 4                                  # a group of fewer standing points than this is too small to be a row and joins the
#                                                 touching group nearest by the shorter way and height. Wrong if the pictures show places
#                                                 of 6 to 10 points that are not a position of their own (a doorway, a ledge, a landing),
#                                                 or a real position swallowed
WAY_S = 0.7                                     # the nearness scale of the affinity (seconds of way, both ways halved). Wrong if a big
#                                                 map's count passes 64, or a room's places are cut where nothing (cover, a level, a door)
#                                                 divides them. Scanned on the ten maps: 1.0 s gave 18 to 46 places, 0.9 19 to 51, 0.8 21
#                                                 to 54, 0.7 22 to 62 (with MIN_POINTS 6)
MERGE_AT = 0.25                                 # the least mean affinity at which two touching groups are joined. Wrong if a map's
#                                                 same-place sight share falls under about 0.9, or groups that plainly are one room stay
#                                                 apart (0.3 adds 2 to 8 places a map)
MIN_PLACES, MAX_PLACES = 16, 64                 # the bounds a map's count must fall in (the test); MAX_PLACES is also step 4's cap
FOLDER = "places"


def version_key():
    text = "places version {} {!r} {!r} {!r} {!r} {!r}".format(VERSION, LEVEL_Z, MIN_POINTS, WAY_S, MERGE_AT, MAX_PLACES)
    return "{:08x}".format(zlib.crc32(text.encode()) & 0xffffffff)


def foot_links(field):
    """the on-foot graph's links between live points -> (a [m], b [m]) int64, each pair once with a < b: the route field's links less
    the teleporters, the jump pads' links and the pros' jumps, taken both ways"""
    with open(field.nav_path, encoding="utf-8") as f:
        tele = set((int(e[0]), int(e[1])) for e in json.load(f)["edges"] if e[3] == "tele")
    off = tele | set(field._enter.keys()) | set((getattr(field, "_jl", None) or {}).keys())
    dead = np.asarray(field.dead, bool)
    pairs = set()
    for u, links in enumerate(field.radj):
        for e in links:
            v = int(e[0])
            if (v, u) in off or v == u or dead[u] or dead[v]:
                continue
            pairs.add((min(u, v), max(u, v)))
    p = np.array(sorted(pairs), np.int64).reshape(-1, 2)
    return p[:, 0], p[:, 1]


def unpack(spot_facts):
    """which point sees which, unpacked -> bool [n, n] (row a: the points a sees)"""
    return np.unpackbits(spot_facts.vis, axis=1, count=spot_facts.n).astype(bool)


def affinity(V, t, way_s, z):
    """the affinity of every pair of live points (step 1 of the rule) -> float64 [m, m], 0 on the diagonal. V: bool [m, m] sight
    between the live points; t: [m, m] seconds of way (t[b, a]: a -> b; NO_WAY where none); z: [m] standing heights"""
    import ways_between as WB
    t = np.asarray(t, np.float64).copy()
    t[t >= WB.NO_WAY / 2] = np.inf
    w = 0.5 * (t + t.T)
    Vf = V.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.asarray(z, np.float64)
        A = 0.5 * (Vf + Vf.T) * np.exp(-(w / way_s) ** 2) * np.exp(-((z[:, None] - z[None, :]) / LEVEL_Z) ** 2)
    A[~np.isfinite(A)] = 0.0
    np.fill_diagonal(A, 0.0)
    return A


def _merge(W, touch, merge_at):
    """step 2: average linkage on W along the touching pairs, until the best mean is under merge_at -> group of each point [n] (named by a member). A row's best (value, first column) is
    kept and refreshed where a join changes it; the pair joined is the first row's best among the highest, the same pair as the first
    highest entry of the whole table in row order"""
    n = len(W)
    S = W.astype(np.float64).copy()
    size = np.ones(n, np.float64)
    adj = touch.copy()
    np.fill_diagonal(adj, False)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    best_v = np.full(n, -np.inf)
    best_c = np.zeros(n, np.int64)

    def row(r):
        return np.where(adj[r] & alive, S[r] / (size[r] * size), -np.inf)

    for r in range(n):
        s = row(r)
        best_c[r] = int(np.argmax(s))
        best_v[r] = s[best_c[r]]
    while True:
        r = int(np.argmax(best_v))
        if not best_v[r] >= merge_at:
            break
        i, j = sorted((r, int(best_c[r])))
        S[i] += S[j]
        S[:, i] += S[:, j]
        S[i, i] = 0.0
        S[j] = 0.0
        S[:, j] = 0.0
        size[i] += size[j]
        adj[i] |= adj[j]
        adj[:, i] |= adj[:, j]
        adj[i, i] = False
        adj[j] = False
        adj[:, j] = False
        alive[j] = False
        best_v[j] = -np.inf
        lab[lab == j] = i
        s = row(i)
        best_c[i] = int(np.argmax(s))
        best_v[i] = s[best_c[i]]
        for q in np.nonzero(alive)[0]:
            if q == i:
                continue
            if best_c[q] == i or best_c[q] == j:
                sq = row(q)
                best_c[q] = int(np.argmax(sq))
                best_v[q] = sq[best_c[q]]
            elif s[q] > best_v[q] or (s[q] == best_v[q] and i < best_c[q]):
                best_v[q], best_c[q] = s[q], i
    return lab


def _number(lab):
    """groups numbered 0, 1, ... by their lowest member"""
    first = {}
    for p, g in enumerate(lab):
        first.setdefault(int(g), len(first))
    return np.array([first[int(g)] for g in lab], np.int64)


def _onehot(lab, k):
    G = np.zeros((len(lab), k), np.int64)
    G[np.arange(len(lab)), lab] = 1
    return G


def pair_shares(lab, V):
    """[k, k]: off the diagonal, the share of the point pairs across two groups that see each other, both ways counted
    ((seen g -> h + seen h -> g) / (2 |g| |h|)); on the diagonal, the share of a group's own ordered pairs (a != b) that see each
    other (NaN for a group of one). Counts by integer sums: exact"""
    k = int(lab.max()) + 1
    G = _onehot(lab, k)
    C = G.T @ V.astype(np.int64) @ G                     # [g, h]: pairs a in g, b in h, a sees b
    size = G.sum(0).astype(np.float64)
    out = (C + C.T).astype(np.float64) / (2.0 * np.outer(size, size))
    with np.errstate(invalid="ignore", divide="ignore"):
        out[np.diag_indices(k)] = np.diag(C).astype(np.float64) / (size * (size - 1.0))
    return out


def touching(lab, a, b):
    """[k, k] bool: the groups with an on-foot link between their members (a, b: links in the groups' point numbering)"""
    k = int(lab.max()) + 1
    out = np.zeros((k, k), bool)
    ga, gb = lab[a], lab[b]
    d = ga != gb
    out[ga[d], gb[d]] = True
    out[gb[d], ga[d]] = True
    return out


def _small(lab, T, z, a, b, way_s):
    """step 3: each group of fewer than MIN_POINTS points joined to the touching group whose nearest member is nearest by the shorter
    one-way way and by height -> group of each point. T: [m, m] seconds of way (T[q, p]: p -> q; NO_WAY where none); z: [m] heights"""
    import ways_between as WB
    lab = _number(lab)
    t = np.asarray(T, np.float64)
    t = np.where(t >= WB.NO_WAY / 2, np.inf, t)
    short = np.minimum(t, t.T)                                   # [p, q]: the shorter of the two one-way seconds
    z = np.asarray(z, np.float64)
    while True:
        k = int(lab.max()) + 1
        size = np.bincount(lab, minlength=k)
        small = [g for g in np.argsort(size, kind="stable") if size[g] < MIN_POINTS]
        if not small:
            return lab
        g = int(small[0])
        nb = np.nonzero(touching(lab, a, b)[g])[0]
        if not len(nb):
            raise RuntimeError("a group of {} points touches no other on foot".format(int(size[g])))
        mem = np.nonzero(lab == g)[0]
        score = []
        for h in nb:
            oth = np.nonzero(lab == h)[0]
            w = short[np.ix_(mem, oth)]
            i_, j_ = np.unravel_index(int(np.argmin(w)), w.shape)
            dz = z[mem[i_]] - z[oth[j_]]
            score.append(np.exp(-(w[i_, j_] / way_s) ** 2) * np.exp(-(dz / LEVEL_Z) ** 2) if np.isfinite(w[i_, j_]) else 0.0)
        best = sorted(range(len(nb)), key=lambda x: (-score[x], nb[x]))[0]
        lab[mem] = nb[best]
        lab = _number(lab)


def _cap(lab, W, a, b, cap):
    """step 4: while there are more than cap groups, the smallest (ties: the lower) joins the touching group of highest mean affinity
    (ties: the lower) -> (group of each point, the number of joins)"""
    lab = _number(lab)
    joins = 0
    while int(lab.max()) + 1 > cap:
        size = np.bincount(lab)
        g = int(np.argsort(size, kind="stable")[0])
        nb = np.nonzero(touching(lab, a, b)[g])[0]
        mem = lab == g
        aff = [W[np.ix_(mem, lab == h)].mean() for h in nb]
        lab[mem] = nb[sorted(range(len(nb)), key=lambda x: (-aff[x], nb[x]))[0]]
        lab = _number(lab)
        joins += 1
    return lab, joins


def draw_live(V, T, z, a, b):
    """the rule over the live points alone -> (group of each [m], the cap's joins). V: bool [m, m] sight; T: [m, m] seconds of way (T[b, a]:
    a -> b); z: [m] standing heights; a, b: the on-foot links in the live points' numbering"""
    W = affinity(V, T, WAY_S, z)
    m = len(z)
    touch = np.zeros((m, m), bool)
    touch[a, b] = True
    touch[b, a] = True
    return _cap(_small(_merge(W, touch, MERGE_AT), T, z, a, b, WAY_S), W, a, b, MAX_PLACES)


def draw(spot_facts, ways, field=None):
    """the place of every standing point by the rule (the module's top) -> int64 [n]: 0 .. k-1 for a live point, -1 for a dead one. spot_facts: spot_facts.SpotFacts of the map; ways: ways_between.Ways of the same field; field: the route field"""
    field = field if field is not None else spot_facts.field
    live = ~np.asarray(field.dead, bool)
    idx = np.nonzero(live)[0]
    pos = np.full(len(live), -1, np.int64)
    pos[idx] = np.arange(len(idx))
    fa, fb = foot_links(field)
    lab, _ = draw_live(unpack(spot_facts)[np.ix_(idx, idx)], ways.T[np.ix_(idx, idx)], np.asarray(field.nodes, np.float64)[idx, 2],
                       pos[fa], pos[fb])
    out = np.full(len(live), -1, np.int64)
    out[idx] = lab
    return out


def describe(of_point, spot_facts, ways, field=None):
    """what a place row is made of, from the places' points -> dict(centre [k], adjacent [k, k] bool, shares [k, k], facts_mean
    [k, 24], facts_best [k, 24])"""
    import ways_between as WB
    field = field if field is not None else spot_facts.field
    of_point = np.asarray(of_point, np.int64)
    live = of_point >= 0
    k = int(of_point.max()) + 1
    idx = np.nonzero(live)[0]
    lab = of_point[idx]
    pos = np.full(len(of_point), -1, np.int64)
    pos[idx] = np.arange(len(idx))
    V = unpack(spot_facts)[np.ix_(idx, idx)]
    fa, fb = foot_links(field)
    adjacent = touching(lab, pos[fa], pos[fb])
    shares = pair_shares(lab, V)
    T = ways.T
    centre = np.zeros(k, np.int64)
    for g in range(k):
        m = np.nonzero(of_point == g)[0]
        t = T[np.ix_(m, m)].astype(np.float64)                     # [b, c]: seconds c -> b
        none = (t >= WB.NO_WAY / 2).sum(0)
        tot = np.where(t >= WB.NO_WAY / 2, 0.0, t).sum(0)
        centre[g] = m[sorted(range(len(m)), key=lambda x: (none[x], tot[x], m[x]))[0]]
    z = spot_facts.zone(types.SimpleNamespace(node_zone=of_point, k=k))
    return dict(centre=centre, adjacent=adjacent, shares=shares, facts_mean=z["mean"], facts_best=z["best"])


ARRAYS = ("of_point", "centre", "adjacent", "shares", "facts_mean", "facts_best")


def file_bytes(d, key, sf_key):
    """the file's bytes: an npz (np.load reads it) whose zip entries carry a fixed time, so one build is one set of bytes"""
    import spot_facts as SF
    arrays = dict(of_point=np.ascontiguousarray(d["of_point"], np.int32), centre=np.ascontiguousarray(d["centre"], np.int32),
                  adjacent=np.ascontiguousarray(d["adjacent"], np.uint8), shares=np.ascontiguousarray(d["shares"], np.float32),
                  facts_mean=np.ascontiguousarray(d["facts_mean"], np.float32),
                  facts_best=np.ascontiguousarray(d["facts_best"], np.float32), key=np.array(key), spot_facts_version=np.array(sf_key),
                  version=np.array(version_key()), names=np.array(SF.NAMES),
                  params=np.array([LEVEL_Z, MIN_POINTS, WAY_S, MERGE_AT, MAX_PLACES], np.float64))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ARRAYS + ("key", "spot_facts_version", "version", "names", "params"):
            one = io.BytesIO()
            np.lib.format.write_array(one, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0                           # (zipfile writes 3 on Linux: the files are the same bytes on both)
            info.external_attr = 0o600 << 16
            zf.writestr(info, one.getvalue())
    return buf.getvalue()


def build(spot_facts, ways, field=None):
    """draw and describe -> the dict of ARRAYS"""
    of_point = draw(spot_facts, ways, field)
    d = describe(of_point, spot_facts, ways, field)
    d["of_point"] = of_point
    return d


class Places:
    """the places of one map (made, or read from the data folder). field: the route field the ways are taken on
    (ways_between.game_field(game)); world: spot_facts.MapWorld (spot_facts.world_of(game)), needed only where the spot facts' file
    must be made too. spot_facts, ways: given to save reading them again"""

    def __init__(self, field, world, map_name, folder=None, make=True, spot_facts=None, ways=None):
        import settings
        import spot_facts as SF
        import ways_between as WB
        self.field = field
        self.map_name = map_name
        self.key = WB.graph_key(field)
        self.version = version_key()
        self.folder = folder or os.path.join(settings.DATA, FOLDER)
        self.path = os.path.join(self.folder, "{}_{}_{}_{}.npz".format(map_name, self.key, SF.VERSION_KEY, self.version))
        self.made = False
        if os.path.exists(self.path):
            with np.load(self.path, allow_pickle=False) as z:
                assert str(z["key"]) == self.key and str(z["version"]) == self.version and str(z["spot_facts_version"]) == SF.VERSION_KEY
                assert tuple(str(s) for s in z["names"]) == SF.NAMES
                d = {name: z[name] for name in ARRAYS}
        elif make:
            if ways is None:
                ways = WB.Ways(field, map_name)
            if spot_facts is None:
                spot_facts = SF.SpotFacts(field, world, map_name, ways=ways)
            d = build(spot_facts, ways, field)
            self.made = True
            os.makedirs(self.folder, exist_ok=True)
            tmp = "{}.{}.tmp.npz".format(self.path[:-4], os.getpid())
            with open(tmp, "wb") as f:
                f.write(file_bytes(d, self.key, SF.VERSION_KEY))
            os.replace(tmp, self.path)
        else:
            raise FileNotFoundError(self.path)
        self.of_point = np.asarray(d["of_point"], np.int64)
        self.n = int(self.of_point.max()) + 1
        self.centre = np.asarray(d["centre"], np.int64)
        self.adjacent = np.asarray(d["adjacent"], bool)
        self.shares = np.asarray(d["shares"], np.float32)
        self.facts_mean = np.asarray(d["facts_mean"], np.float32)
        self.facts_best = np.asarray(d["facts_best"], np.float32)
        self.members = [np.nonzero(self.of_point == g)[0] for g in range(self.n)]
        self.neighbours = [np.nonzero(self.adjacent[g])[0] for g in range(self.n)]
        self.exposed = [self.shares[g, self.neighbours[g]] for g in range(self.n)]     # per neighbour: the share of cross pairs seen
        self.seen_within = np.diag(self.shares).copy()                                   # per place: the share of its own pairs seen
        assert len(self.of_point) == len(field.nodes)
        assert self.centre.shape == (self.n,) and self.facts_mean.shape == (self.n, SF.N_FACTS)

    @classmethod
    def of_game(cls, game, map_name, folder=None, make=True):
        """the places of the field a network's seat takes its ways from (ways_between.game_field)"""
        import spot_facts as SF
        import ways_between as WB
        return cls(WB.game_field(game), SF.world_of(game), map_name, folder=folder, make=make)

    def place_of(self, pos):
        """the place of each position [k, 3] (a player's origin): the place of the route field's nearest standing point (its grid;
        height counts double, dead points never: RouteField.locate, as the game finds the point a place stands for) -> int64 [k]"""
        pt = np.asarray(self.field.locate(np.asarray(pos, np.float32).reshape(-1, 3)), np.int64).reshape(-1)
        return self.of_point[pt]
