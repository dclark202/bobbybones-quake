"""(3.1, W-104) The places (game/places.py, docs/design/TABLES.md 7): each map's places hold what the rule says. Feeds the decision: may
the place rows of the new network be read from game/places.py's files (one row a place, 16 to 64 a map), in place of the old zones, and
with the owner's settings (the finer grain, 4 points the least place, 64 places the most)?

    python -m tests.tables.test_places [--maps a,b] [--jobs 4] [--folder DIR] [--table FILE]

Each map in a process of its own (below-normal priority, no window; one map a process: B-17), its game built from the settings file, its
places made (or read from the data folder's places/), then on every map
- every live standing point is in exactly one place, every dead one in none; the members' lists are a partition of the live points;
- each place is connected on foot, by the test's own breadth-first walk of its own on-foot links (the route field's links less the
  teleporters, the jump pads' and the pros' jumps, both ways);
- 16 <= places <= 64;
- no place under places.MIN_POINTS points; the small groups' joins (step 3) replayed by the test's own loop from the joining's groups
  (its own touching groups, its own shorter one-way seconds by Ways.seconds and heights from the field) give the same places;
- the affinity (sight both ways x nearness by way x nearness in height) recomputed from first principles on 3,000 random live pairs;
- the shares (within a place, and with each neighbour) recomputed from the visibility bits by SpotFacts.sees, pair by pair;
- the centre is a member and has the least total way to the other members (Ways.seconds, the test's own sums);
- the neighbours are symmetric and equal to the test's own reading of the on-foot links;
- the facts' mean and best of each place against a plain loop over its live members;
- place_of(a position) is the place of the route field's nearest standing point (its own positions and moved ones), never a dead point;
  how often a point's own position finds its own place is printed;
- the file read back equals the build; building again gives the file's bytes exactly;
and it prints per map the places' sizes, the same-place share of pairs that see each other (new places and old zones), the largest and
median way within a place, the pairs within a place with no way, the largest height span within a place and every place spanning more
than a jump's rise (its span, size and sight share: there is no hard limit, the height only lowers the affinity), the touching places
whose mean affinity is at or over MERGE_AT after the small groups' joins, the places wider than 2.8 s by the shorter direction, the
members more than two jumps' rise from their place's median height (and whether a walkable slope inside the place joins them to it: a
ramp or a stair), and which place holds the mega, the red armor,
each yellow armor and the rocket, rail and lightning pads."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

BIG = ("MH", "RA", "YA", "RL", "RG", "LG")


def own_foot(F):
    """the test's own on-foot links: {point: set(points)} over live points"""
    import numpy as np
    with open(F.nav_path, encoding="utf-8") as f:
        tele = {(int(e[0]), int(e[1])) for e in json.load(f)["edges"] if e[3] == "tele"}
    jl = getattr(F, "_jl", None) or {}
    dead = np.asarray(F.dead, bool)
    nb = {}
    for u in range(len(F.nodes)):
        for e in F.radj[u]:
            v = int(e[0])
            if v == u or dead[u] or dead[v] or (v, u) in tele or (v, u) in F._enter or (v, u) in jl:
                continue
            nb.setdefault(u, set()).add(v)
            nb.setdefault(v, set()).add(u)
    return nb


def group_stats(groups, n, live, vis_of, T, no_way):
    """same-group ordered pairs seen / all, largest and median one-way way, largest way both ways halved, pairs with no way"""
    import numpy as np
    seen = pairs = none = 0
    ways, sym_max, short_max = [], 0.0, 0.0
    for m in groups:
        m = np.asarray([p for p in m if live[p]], np.int64)
        if len(m) < 2:
            continue
        a, b = np.meshgrid(m, m, indexing="ij")
        off = a != b
        seen += int(vis_of(a[off], b[off]).sum())
        pairs += int(off.sum())
        t = T[np.ix_(m, m)].astype(np.float64)[off]          # (T[b, a]: a -> b; over ordered pairs either way round)
        ok = t < no_way / 2
        none += int((~ok).sum())
        ways.append(t[ok])
        tt = T[np.ix_(m, m)].astype(np.float64)
        sym = 0.5 * (tt + tt.T)
        sym = sym[off & (tt < no_way / 2) & (tt.T < no_way / 2)]
        if len(sym):
            sym_max = max(sym_max, float(sym.max()))
        sh = np.minimum(tt, tt.T)[off]
        sh = sh[sh < no_way / 2]
        if len(sh):
            short_max = max(short_max, float(sh.max()))
    w = np.concatenate(ways) if ways else np.zeros(0)
    return dict(share=seen / max(pairs, 1), pairs=pairs, max_way=float(w.max()) if len(w) else 0.0,
                median_way=float(np.median(w)) if len(w) else 0.0, max_way_both=sym_max, max_way_short=short_max, no_way_pairs=none)


def one_map(name, out, folder):
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    import ways_between as WB
    import spot_facts as SF
    import places as PL
    import zonemap
    g = E.new_game(name, 1, 1)
    F = WB.game_field(g)
    W = WB.Ways(F, name)
    sf = SF.SpotFacts(F, SF.world_of(g), name, ways=W)
    n = len(F.nodes)
    dead = np.asarray(F.dead, bool)
    live = ~dead
    n_live = int(live.sum())
    t0 = time.perf_counter()
    P = PL.Places(F, SF.world_of(g), name, folder=folder, spot_facts=sf, ways=W)
    rep = dict(map=name, points=n, live=n_live, made_now=P.made, seconds=round(time.perf_counter() - t0, 2), file=P.path,
               file_kb=round(os.path.getsize(P.path) / 1e3, 1), places=P.n)
    op = P.of_point
    # partition
    rep["live_in_one"] = bool(np.all((op[live] >= 0) & (op[live] < P.n)))
    rep["dead_in_none"] = bool(np.all(op[dead] == -1))
    allm = np.concatenate(P.members)
    rep["members_partition"] = bool(len(allm) == n_live and len(np.unique(allm)) == n_live and np.all(live[allm]))
    sizes = np.array([len(m) for m in P.members])
    rep["smallest"], rep["largest"] = int(sizes.min()), int(sizes.max())
    rep["sizes"] = sizes.tolist()
    # connected on foot: own breadth-first walk inside each place
    nb = own_foot(F)
    broken = []
    for k, m in enumerate(P.members):
        inside = set(int(p) for p in m)
        start = int(m[0])
        seen = {start}
        q = deque([start])
        while q:
            u = q.popleft()
            for v in nb.get(u, ()):
                if v in inside and v not in seen:
                    seen.add(v)
                    q.append(v)
        if len(seen) != len(inside):
            broken.append(k)
    rep["not_connected"] = broken
    rep["under_min_points"] = [k for k in range(P.n) if sizes[k] < PL.MIN_POINTS]
    # height: each place's span of standing heights, from the field's own points
    z = np.asarray(F.nodes, np.float64)[:, 2]
    spans = [float(z[m].max() - z[m].min()) for m in P.members]
    rep["spans"] = spans
    rep["over_jump"] = [dict(place=k, span=round(spans[k], 1), points=int(sizes[k])) for k in range(P.n) if spans[k] > PL.JUMP_RISE]
    # the affinity recomputed from first principles on 3,000 random live pairs (sight by SpotFacts.sees, way by Ways.seconds, the
    # height from the field's points) against places.affinity
    li_ = np.nonzero(live)[0]
    A_ = PL.affinity(np.unpackbits(sf.vis, axis=1, count=n).astype(bool)[np.ix_(li_, li_)], W.T[np.ix_(li_, li_)],
                     PL.WAY_S, z[li_])
    rng_ = np.random.default_rng(1041)
    aw, aworst = 0, 0.0
    for i_, j_ in zip(rng_.integers(0, len(li_), 3000), rng_.integers(0, len(li_), 3000)):
        pa_, pb_ = int(li_[i_]), int(li_[j_])
        if pa_ == pb_:
            want = 0.0
        else:
            s1, s2 = float(W.seconds(pa_, pb_)), float(W.seconds(pb_, pa_))
            sight = (float(sf.sees(pa_, pb_)) + float(sf.sees(pb_, pa_))) / 2.0
            if s1 >= WB.NO_WAY / 2 or s2 >= WB.NO_WAY / 2:
                want = 0.0
            else:
                way = (s1 + s2) / 2.0
                want = sight * np.exp(-(way / PL.WAY_S) ** 2) * np.exp(-((z[pa_] - z[pb_]) / PL.LEVEL_Z) ** 2)
        got = float(A_[i_, j_])
        if abs(got - want) > 1e-9:
            aw += 1
        aworst = max(aworst, abs(got - want))
    rep["affinity_wrong"], rep["affinity_worst"] = aw, aworst
    # where the joining stopped: touching places' mean affinity (reported: the small groups' joins of step 3 can lift one above)
    pos_ = np.full(n, -1, np.int64)
    pos_[li_] = np.arange(len(li_))
    lab_ = op[li_]
    over_ = []
    adj_ = np.zeros((P.n, P.n), bool)
    for u, vs in nb.items():
        for v in vs:
            adj_[op[u], op[v]] = True
    for k in range(P.n):
        for h in range(k + 1, P.n):
            if adj_[k, h]:
                mk, mh = pos_[P.members[k]], pos_[P.members[h]]
                v = float(A_[np.ix_(mk, mh)].mean())
                if v >= PL.MERGE_AT:
                    over_.append((k, h, round(v, 3)))
    rep["touching_over_merge_at"] = over_
    # step 3 replayed: from the joining's groups (places._merge), the test's own loop joins each group under MIN_POINTS, smallest first
    # (ties: the lower group by its lowest point), to the touching group (own links) whose nearest member by the shorter one-way seconds
    # (Ways.seconds, pair by pair) scores highest by exp(-(w / WAY_S)^2) exp(-(dz / LEVEL_Z)^2)
    import math
    touch_ = np.zeros((len(li_), len(li_)), bool)
    for u, vs in nb.items():
        for v in vs:
            touch_[pos_[u], pos_[v]] = True
    raw = PL._merge(A_, touch_, PL.MERGE_AT)
    groups = {}
    for i_, g_ in enumerate(raw):
        groups.setdefault(int(g_), []).append(int(li_[i_]))
    groups = sorted(groups.values(), key=lambda m: m[0])
    ws_ = PL.WAY_S
    while True:
        small_ = sorted(range(len(groups)), key=lambda x: (len(groups[x]), x))
        if len(groups[small_[0]]) >= PL.MIN_POINTS:
            break
        g_ = small_[0]
        where = {p: x for x, m in enumerate(groups) for p in m}
        cand = sorted({where[v] for p in groups[g_] for v in nb.get(p, ()) if where[v] != g_})
        best = None
        for h_ in cand:
            bw, bdz = math.inf, 0.0
            for p in groups[g_]:
                for q in groups[h_]:
                    s1, s2 = float(W.seconds(p, q)), float(W.seconds(q, p))
                    w_ = min(s1 if s1 < WB.NO_WAY / 2 else math.inf, s2 if s2 < WB.NO_WAY / 2 else math.inf)
                    if w_ < bw:
                        bw, bdz = w_, float(z[p] - z[q])
            sc = math.exp(-(bw / ws_) ** 2) * math.exp(-(bdz / PL.LEVEL_Z) ** 2) if math.isfinite(bw) else 0.0
            if best is None or sc > best[0]:
                best = (sc, h_)
        joined = groups[best[1]] + groups[g_]
        groups = [m for x, m in enumerate(groups) if x not in (g_, best[1])] + [sorted(joined)]
        groups = sorted(groups, key=lambda m: m[0])
    # step 4 replayed: while more than MAX_PLACES groups, the smallest (ties: the lower) joins the touching group of highest mean affinity
    cap_joins = 0
    while len(groups) > PL.MAX_PLACES:
        g_ = sorted(range(len(groups)), key=lambda x: (len(groups[x]), x))[0]
        where = {p: x for x, m in enumerate(groups) for p in m}
        cand = sorted({where[v] for p in groups[g_] for v in nb.get(p, ()) if where[v] != g_})
        aff_ = [float(A_[np.ix_(pos_[groups[g_]], pos_[groups[h_]])].mean()) for h_ in cand]
        h_ = cand[sorted(range(len(cand)), key=lambda x: (-aff_[x], cand[x]))[0]]
        joined = groups[h_] + groups[g_]
        groups = sorted([m for x, m in enumerate(groups) if x not in (g_, h_)] + [sorted(joined)], key=lambda m: m[0])
        cap_joins += 1
    rep["cap_joins"] = cap_joins
    mine = sorted(tuple(m) for m in groups)
    theirs = sorted(tuple(int(p) for p in m) for m in P.members)
    rep["step3_same"] = mine == theirs
    rep["step3_groups"] = [len(mine), len(theirs)]
    # the aims: each place's largest shorter one-way way; members more than two jumps' rise from their place's median height, and
    # whether a walkable slope inside the place joins them to its median level (own links whose ends differ by at most the step height)
    from qsim import QL_STEP
    wide, far = [], []
    for k, m in enumerate(P.members):
        tt = W.T[np.ix_(m, m)].astype(np.float64)
        tt[tt >= WB.NO_WAY / 2] = np.inf
        sh = np.minimum(tt, tt.T)[~np.eye(len(m), dtype=bool)]
        sh = sh[np.isfinite(sh)]
        if len(sh) and sh.max() > 2.8:
            wide.append(dict(place=k, short=round(float(sh.max()), 2), points=len(m)))
        med = float(np.median(z[m]))
        off_ = [int(p) for p in m if abs(z[p] - med) > 2 * PL.JUMP_RISE]
        if off_:
            inside = set(int(p) for p in m)
            start = [int(p) for p in m if abs(z[p] - med) <= PL.JUMP_RISE]
            seen_ = set(start)
            q = deque(start)
            while q:
                u = q.popleft()
                for v in nb.get(u, ()):
                    if v in inside and v not in seen_ and abs(z[u] - z[v]) <= QL_STEP:
                        seen_.add(v)
                        q.append(v)
            far.append(dict(place=k, median=round(med), points=len(m), far=[dict(point=p, z=round(float(z[p])), slope=p in seen_) for p in off_]))
    rep["wide"], rep["far"] = wide, far
    # own adjacency
    own_adj = np.zeros((P.n, P.n), bool)
    for u, vs in nb.items():
        for v in vs:
            if op[u] != op[v]:
                own_adj[op[u], op[v]] = True
    rep["neighbours_symmetric"] = bool(np.array_equal(P.adjacent, P.adjacent.T))
    rep["neighbours_equal_own"] = bool(np.array_equal(P.adjacent, own_adj))
    rep["neighbours_lists_equal"] = all(sorted(P.neighbours[k].tolist()) == sorted(np.nonzero(own_adj[k])[0].tolist()) for k in range(P.n))
    # shares recomputed pair by pair from the visibility bits
    worst, wrong = 0.0, 0
    own_within = np.full(P.n, np.nan)
    for k, m in enumerate(P.members):
        if len(m) > 1:
            a, b = np.meshgrid(m, m, indexing="ij")
            off = a != b
            own_within[k] = sf.sees(a[off], b[off]).sum() / float(off.sum())
        for h in range(P.n):
            if h == k:
                want = own_within[k]
            elif own_adj[k, h]:
                mh = P.members[h]
                a, b = np.meshgrid(m, mh, indexing="ij")
                want = (sf.sees(a, b).sum() + sf.sees(b, a).sum()) / (2.0 * len(m) * len(mh))
            else:
                continue
            got = float(P.shares[k, h])
            if np.isnan(want) != np.isnan(got) or (not np.isnan(want) and abs(got - want) > 1e-6):
                wrong += 1
            elif not np.isnan(want):
                worst = max(worst, abs(got - want))
    rep["shares_wrong"], rep["shares_worst"] = wrong, worst
    ex = [float(P.shares[k, h]) for k in range(P.n) for h in range(k + 1, P.n) if own_adj[k, h]]
    rep["neighbour_exposure"] = dict(pairs=len(ex), mean=float(np.mean(ex)) if ex else None, max=float(np.max(ex)) if ex else None)
    rep["worst_place_within"] = float(np.nanmin(own_within))
    for x in rep["over_jump"]:
        x["seen_within"] = None if np.isnan(own_within[x["place"]]) else round(float(own_within[x["place"]]), 3)
    # centre
    bad_c = []
    for k, m in enumerate(P.members):
        c = int(P.centre[k])
        if c not in set(m.tolist()):
            bad_c.append((k, "not a member"))
            continue
        key = []
        for x in m:
            s = [float(W.seconds(int(x), int(y))) for y in m if y != x]
            key.append((sum(1 for v in s if v >= WB.NO_WAY / 2), sum(v for v in s if v < WB.NO_WAY / 2), int(x)))
        if min(key)[2] != c:
            bad_c.append((k, c, min(key)[2]))
    rep["centre_wrong"] = bad_c
    # facts by a plain loop
    lo = [nm in SF.BEST_MIN for nm in SF.NAMES]
    fw = 0
    for k, m in enumerate(P.members):
        for c in range(SF.N_FACTS):
            v = [float(sf.facts[p, c]) for p in m if not np.isnan(sf.facts[p, c])]
            want_mean = sum(v) / len(v) if v else float("nan")
            want_best = (min(v) if lo[c] else max(v)) if v else float("nan")
            for got, want in ((P.facts_mean[k, c], want_mean), (P.facts_best[k, c], want_best)):
                if np.isnan(want) != np.isnan(got) or (not np.isnan(want) and abs(float(got) - want) > 1e-3 * max(1.0, abs(want))):
                    fw += 1
    rep["facts_wrong"] = fw
    # place_of the standing points themselves
    li = np.nonzero(live)[0]
    rng = np.random.default_rng(104)
    pos = np.concatenate([F.nodes[li], F.nodes[li] + rng.uniform(-24.0, 24.0, (len(li), 3))]).astype(np.float32)
    po = P.place_of(pos)
    near = np.asarray(F.locate(pos), np.int64).reshape(-1)
    rep["place_of_points"] = dict(positions=len(pos), by_locate=int((po == op[near]).sum()), dead_point=int(dead[near].sum()),
                                  points=len(li), own_place=int((po[:len(li)] == op[li]).sum()), own_point=int((near[:len(li)] == li).sum()))
    # read back; built twice
    back = PL.Places(F, None, name, folder=folder, make=False)
    rep["read_back_equal"] = bool(all(np.array_equal(getattr(back, a_), getattr(P, a_), equal_nan=True)
                                      for a_ in ("of_point", "centre", "adjacent", "shares", "facts_mean", "facts_best")))
    t0 = time.perf_counter()
    d2 = PL.build(sf, W, F)
    rep["build_seconds"] = round(time.perf_counter() - t0, 2)
    rep["twice_same_bytes"] = PL.file_bytes(d2, P.key, SF.VERSION_KEY) == open(P.path, "rb").read()
    # numbers: new places against old zones
    vis_of = sf.sees
    rep["new"] = group_stats(P.members, n, live, vis_of, W.T, WB.NO_WAY)
    Z = zonemap.load(name)
    if Z is not None and len(Z.node_zone) == n:
        zg = [np.nonzero((Z.node_zone == z) & live)[0] for z in range(Z.k)]
        zg = [m for m in zg if len(m)]
        rep["old"] = group_stats(zg, n, live, vis_of, W.T, WB.NO_WAY)
        rep["old"]["zones"], rep["old"]["zones_with_live_points"] = int(Z.k), len(zg)
        rep["old"]["live_without_zone"] = int(((Z.node_zone < 0) & live).sum())
    else:
        rep["old"] = None
    # the big items' places
    items = []
    for k, d in enumerate(g.item_def):
        if d[4] in BIG:
            pos = np.asarray(g.item_pos[k], np.float32)[None]
            items.append(dict(label=d[4], name=str(d[0]), pos=[round(float(x)) for x in pos[0]], place=int(P.place_of(pos)[0])))
    rep["items"] = items
    rep["centres"] = [[round(float(x)) for x in F.nodes[c]] for c in P.centre]
    json.dump(rep, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--folder", default="", help="where the files go (default: the data folder's places/)")
    ap.add_argument("--table", default="", help="also write the per-map table (new places against old zones) as markdown here")
    ap.add_argument("--one", nargs=3, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        one_map(a.one[0], a.one[1], a.one[2] or None)
        return
    C.setup()
    import places as PL
    todo = a.maps.split(",")
    tmp = tempfile.mkdtemp(prefix="places_")
    run, reps = [], []
    t_all = time.perf_counter()
    while todo or run:
        while todo and len(run) < min(a.jobs, 4):
            m = todo.pop(0)
            out = os.path.join(tmp, m + ".json")
            p = subprocess.Popen([sys.executable, "-m", "tests.tables.test_places", "--one", m, out, a.folder],
                                 cwd=C.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=C.child_flags())
            run.append((m, out, p, time.perf_counter()))
        time.sleep(1)
        for r in list(run):
            if r[2].poll() is not None:
                run.remove(r)
                err = r[2].stderr.read().decode(errors="replace")
                if os.path.exists(r[1]):
                    rep = json.load(open(r[1]))
                    rep["process_seconds"] = round(time.perf_counter() - r[3], 1)
                    reps.append(rep)
                else:
                    C.check(False, "{}: the map's process failed: {}".format(r[0], err[-1500:]))
    rule = ("WAY_S {} s, MERGE_AT {}, LEVEL_Z {:.2f} units, MIN_POINTS {}, MAX_PLACES {}; version key {}"
            .format(PL.WAY_S, PL.MERGE_AT, PL.LEVEL_Z, PL.MIN_POINTS, PL.MAX_PLACES, PL.version_key()))
    print("all maps' processes: {:.1f} s; {}; reports in {}".format(time.perf_counter() - t_all, rule, tmp))
    print("\nmap             live  places  smallest  largest  shorter way | seen within: new   old (zones) | way within (s): largest  "
          "both ways halved  median  no-way pairs | largest height span  places over a jump's rise | old: largest way  median")
    for r in sorted(reps, key=lambda r: r["map"]):
        nw, od = r["new"], r["old"] or {}
        print("{:15s} {:5d} {:7d} {:9d} {:8d} {:11.2f} | {:17.3f} {:5.3f} ({:2d}) | {:23.2f} {:17.2f} {:7.2f} {:13d} | {:19.0f} {:26d} | {:16.2f} {:7.2f}".format(
            r["map"], r["live"], r["places"], r["smallest"], r["largest"], nw["max_way_short"], nw["share"], od.get("share", float("nan")),
            od.get("zones_with_live_points", 0), nw["max_way"], nw["max_way_both"], nw["median_way"], nw["no_way_pairs"], max(r["spans"]),
            len(r["over_jump"]), od.get("max_way", float("nan")), od.get("median_way", float("nan"))))
    print("\nthe places spanning more than a jump's rise ({:.1f} units): place (span in units, points, within-place sight share)".format(PL.JUMP_RISE))
    for r in sorted(reps, key=lambda r: r["map"]):
        print("{}: {}".format(r["map"], ", ".join("{} ({:.0f}, {}, {})".format(x["place"], x["span"], x["points"], x["seen_within"]) for x in r["over_jump"]) or "none"))
    print("the cap's joins (step 4): " + ", ".join("{} {}".format(r["map"], r["cap_joins"]) for r in sorted(reps, key=lambda r: r["map"])))
    print("\nthe places wider than 2.8 s by the shorter direction: place (largest shorter way s, points)")
    for r in sorted(reps, key=lambda r: r["map"]):
        print("{}: {}".format(r["map"], ", ".join("{} ({}, {})".format(x["place"], x["short"], x["points"]) for x in r["wide"]) or "none"))
    print("\nthe members more than two jumps' rise ({:.1f} units) from their place's median height: place (median, points): point height "
          "and 'slope' where a walkable slope inside the place joins it to the median level (a ramp or a stair), else 'apart'".format(2 * PL.JUMP_RISE))
    for r in sorted(reps, key=lambda r: r["map"]):
        print("{}: {}".format(r["map"], "; ".join("{} ({}, {}): {}".format(x["place"], x["median"], x["points"], ", ".join(
            "{} {}".format(y["z"], "slope" if y["slope"] else "apart") for y in x["far"])) for x in r["far"]) or "none"))
    print("\nthe touching places whose mean affinity is at or over MERGE_AT after the small groups' joins (place, place, mean affinity)")
    for r in sorted(reps, key=lambda r: r["map"]):
        print("{}: {}".format(r["map"], r["touching_over_merge_at"] or "none"))
    print()
    for r in sorted(reps, key=lambda r: r["map"]):
        print("{}: the big items' places: {}".format(r["map"], ", ".join("{} {}".format(x["label"], x["place"]) for x in r["items"])))
    if a.table:
        lines = ["| Map | Places | Smallest, largest (points) | Seen within | Largest way within (s) | Largest way within, both ways halved (s) "
                 "| Largest way within, shorter direction (s) | Median way within (s) | Largest height span (units) | Places over a jump's rise "
                 "| Pairs with no way within | Places wider than 2.8 s (shorter direction) | Places with a member over two jumps from the median "
                 "(apart, not a slope) |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(reps, key=lambda r: r["map"]):
            nw = r["new"]
            lines.append("| {} | {} | {}, {} | {:.3f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.0f} | {} | {} | {} | {} ({}) |".format(
                r["map"], r["places"], r["smallest"], r["largest"], nw["share"], nw["max_way"], nw["max_way_both"], nw["max_way_short"], nw["median_way"],
                max(r["spans"]), len(r["over_jump"]), nw["no_way_pairs"], len(r["wide"]), len(r["far"]),
                sum(1 for x in r["far"] if any(not y["slope"] for y in x["far"]))))
        lines += ["", "The rule: " + rule + ". Places spanning more than a jump's rise ({:.1f} units): place (span, points, within-place sight share):"
                  .format(PL.JUMP_RISE), ""]
        for r in sorted(reps, key=lambda r: r["map"]):
            lines.append("- {}: {}".format(r["map"], ", ".join("{} ({:.0f}, {}, {})".format(x["place"], x["span"], x["points"], x["seen_within"])
                                                              for x in r["over_jump"]) or "none"))
        lines += ["", "Places wider than 2.8 s by the shorter direction: place (largest shorter way in s, points):", ""]
        for r in sorted(reps, key=lambda r: r["map"]):
            lines.append("- {}: {}".format(r["map"], ", ".join("{} ({}, {})".format(x["place"], x["short"], x["points"]) for x in r["wide"]) or "none"))
        lines += ["", "Members more than two jumps' rise from their place's median height: place (median, points): the member's height, 'slope' "
                  "where a walkable slope inside the place joins it to the median level (a ramp or a stair), else 'apart':", ""]
        for r in sorted(reps, key=lambda r: r["map"]):
            lines.append("- {}: {}".format(r["map"], "; ".join("{} ({}, {}): {}".format(x["place"], x["median"], x["points"], ", ".join(
                "{} {}".format(y["z"], "slope" if y["slope"] else "apart") for y in x["far"])) for x in r["far"]) or "none"))
        lines += ["", "Which place holds the big items:", ""]
        for r in sorted(reps, key=lambda r: r["map"]):
            lines.append("- {}: {}".format(r["map"], ", ".join("{} {}".format(x["label"], x["place"]) for x in r["items"])))
        with open(a.table, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print()
    for r in sorted(reps, key=lambda r: r["map"]):
        m = r["map"]
        C.check(r["live_in_one"] and r["dead_in_none"] and r["members_partition"],
                "{}: every live point in exactly one of {} places, every dead point in none; the members partition the {} live points".format(m, r["places"], r["live"]))
        C.check(not r["not_connected"], "{}: every place connected on foot by the test's own walk (not: {})".format(m, r["not_connected"]))
        C.check(PL.MIN_PLACES <= r["places"] <= PL.MAX_PLACES, "{}: {} <= {} places <= {}".format(m, PL.MIN_PLACES, r["places"], PL.MAX_PLACES))
        C.check(not r["under_min_points"], "{}: no place under {} points ({})".format(m, PL.MIN_POINTS, r["under_min_points"]))
        C.check(r["step3_same"], "{}: the small groups' joins (shorter one-way way and height, nearest member) and the cap's joins ({}) replayed by the "
                "test's own loop give the same places ({} own, {} built)".format(m, r["cap_joins"], *r["step3_groups"]))
        C.check(r["affinity_wrong"] == 0, "{}: the affinity (sight both ways x nearness by way x nearness in height) recomputed from first principles "
                "on 3,000 random live pairs: {} wrong, worst {:.1e}".format(m, r["affinity_wrong"], r["affinity_worst"]))
        C.check(r["shares_wrong"] == 0, "{}: the within and neighbour shares recomputed pair by pair from the visibility bits ({} wrong, worst {:.1e})".format(
            m, r["shares_wrong"], r["shares_worst"]))
        C.check(not r["centre_wrong"], "{}: each centre is a member with the least total way to the others ({})".format(m, r["centre_wrong"]))
        C.check(r["neighbours_symmetric"] and r["neighbours_equal_own"] and r["neighbours_lists_equal"],
                "{}: neighbours symmetric and equal to the test's own reading of the on-foot links ({} neighbour pairs)".format(m, r["neighbour_exposure"]["pairs"]))
        C.check(r["facts_wrong"] == 0, "{}: each place's facts' mean and best against a plain loop ({} wrong)".format(m, r["facts_wrong"]))
        x = r["place_of_points"]
        C.check(x["by_locate"] == x["positions"] and x["dead_point"] == 0,
                "{}: place_of(a position) is the place of the route field's nearest standing point (RouteField.locate), never a dead one: {} of {} "
                "positions (the live points' own and moved up to 24 units); a live point's own position finds its own point {} of {} times, its own "
                "place {} of {} (the field's 32-unit grid rule)".format(m, x["by_locate"], x["positions"], x["own_point"], x["points"], x["own_place"], x["points"]))
        C.check(r["read_back_equal"], "{}: the file read back equals the build".format(m))
        C.check(r["twice_same_bytes"], "{}: building again gives the file's bytes exactly ({:.1f} kB, build {:.2f} s)".format(m, r["file_kb"], r["build_seconds"]))
    C.finish()


if __name__ == "__main__":
    main()
