"""(3.1, W-095, W-098) The spot facts (game/spot_facts.py, docs/design/TABLES.md 7a): each of the 24 holds what its name says. Feeds the decision:
may the spot facts be wired into the new network's inputs (the input review with the owner) as described, one test a fact (rule 8)?

    python -m tests.tables.test_spot_facts [--maps a,b] [--check aerowalk,bloodrun,campgrounds] [--jobs 6] [--sample 200]

Each map in a process of its own (below-normal priority, no window): its game built from the settings file, the facts made (or read
from the data folder), then on every map
- the file read back equals what was built; building again gives the file's bytes exactly;
- NaN only in the facts whose definition gives NaN, and "height over what it sees" and "longest line of sight" NaN exactly where the
  point sees nothing; the NaN count of each fact is reported;
- the visibility against single traces: 2,000 random pairs a map, a pair seen in the table is clear by one direct trace (the engine's
  box trace with a point box, not the batch line call the build uses) and a pair not seen is blocked, farther than 8,192 units or has a
  dead end;
- the map's own visibility set (game/pvs.py) as a skip: how many live pairs it rejects, how many of those the table sees, and 5,000 of
  them traced one by one (reported: the build does not use the skip);
- the visibility's asymmetry (pairs seen one way only), reported, not required to be zero;
- "seen from" equals the column sums of the visibility over the other live points;
- SpotFacts.sees reads the packed bits as the unpacked table; SpotFacts.zone gives each zone's mean and best (max, min for the ways'
  seconds) over its live points as a plain loop over the zones file's points does;
- the highest live standing point has height rank 1, the lowest 0;
- a standing point on each mega's pad sees the mega;
- (W-098) the lines that leave the map, counted: the clear-distance rays that meet nothing (now cut at the bounds) and the sight
  lines with an end outside the bounds; against version 1's file where it is in the folder, facts 3, 4, 5 and 22 before and after
  and every other fact and the visibility unchanged;
- (W-098) fall_drop() against the engine's own falls: a player let fall from rest onto standing points from 2 and 6 units under and
  over it is hurt by the game's fall damage rule exactly when over it;
and on the checked maps, fact 22's cells by the test's own scan (its own grid walk, the engine's cluster call, its own
breadth-first walk of the playable cells, one box trace a cell, a fall kept only with a floor cell level beside it) equal to
spot_facts.hazard_cells' cells, and for a sample of live points (and up to 20 dead ones), every fact recomputed from first
principles: rows and
columns of sight by single traces, the rays by single traces, ways by single lookups of the ways table (game/ways_between.py), the
items, spawns and hazards from the game's own lists and the engine's contents. The travel facts are also held against the route
field's own goal rows (its own searches, not the ways table)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

CHECK = ("aerowalk", "bloodrun", "campgrounds")
NAN_OK = {2, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20, 21, 22, 23}     # the facts (1-based) whose definition can give NaN
TOL = {3: 1e-2, 4: 1e-2, 5: 1e-2}                                    # the batch point traces against one point trace (units)
TRAVEL = {16: "MH", 17: "RA", 18: "YA", 19: "RL", 20: "RG", 21: "LG"}


def stats(c):
    import numpy as np
    v = c[~np.isnan(c)]
    return dict(min=float(v.min()) if len(v) else None, median=float(np.median(v)) if len(v) else None,
                max=float(v.max()) if len(v) else None, nan=int(np.isnan(c).sum()))


def one_map(name, out, full, n_sample, folder=None):
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    import ways_between as WB
    import spot_facts as SF
    from game_base1_const import VIEW_H
    from game_base1_aim import MINS, MAXS
    from game_base2_pay import C_LAVA, C_SLIME
    g = E.new_game(name, 1, 1)
    F = WB.game_field(g)
    W = WB.Ways(F, name)
    n = len(F.nodes)
    dead = np.asarray(F.dead, bool)
    live = ~dead
    live_idx = np.nonzero(live)[0]
    rep = dict(map=name, points=n, dead=int(dead.sum()), field="route_o" if F is g.route_o else "route")
    t0 = time.perf_counter()
    sf = SF.SpotFacts.of_game(g, name, folder=folder)
    rep["made_now"], rep["seconds"] = sf.made, round(time.perf_counter() - t0, 2)
    rep["file"], rep["file_kb"] = sf.path, round(os.path.getsize(sf.path) / 1e3, 1)
    facts = sf.facts.astype(np.float64)
    vis = np.unpackbits(sf.vis, axis=1, count=n).astype(bool)
    rep["facts"] = {SF.NAMES[k]: stats(facts[:, k]) for k in range(SF.N_FACTS)}
    rep["nan_live"] = {SF.NAMES[k]: int(np.isnan(facts[live, k]).sum()) for k in range(SF.N_FACTS)}
    # read back; built twice
    back = SF.SpotFacts(F, None, name, folder=folder, make=False)
    rep["read_back_equal"] = bool(np.array_equal(back.facts, sf.facts, equal_nan=True) and np.array_equal(back.vis, sf.vis))
    t0 = time.perf_counter()
    f2, v2 = SF.build(F, SF.world_of(g), W)
    rep["build_seconds"] = round(time.perf_counter() - t0, 2)
    rep["twice_same_bytes"] = SF.file_bytes(f2, v2, sf.key) == open(sf.path, "rb").read()
    # NaN only where the definition gives it
    rep["nan_in_wrong_fact"] = [k + 1 for k in range(SF.N_FACTS) if (k + 1) not in NAN_OK and np.isnan(facts[:, k]).any()]
    sees_none = vis.sum(1) == 0
    rep["nan_2_8_iff_sees_nothing"] = bool(np.array_equal(np.isnan(facts[:, 1]), sees_none) and np.array_equal(np.isnan(facts[:, 7]), sees_none))
    # single traces
    sight = g.sight
    eye = F.nodes.astype(np.float32) + np.array([0, 0, VIEW_H], np.float32)
    mid = F.nodes.astype(np.float32) + np.array([0, 0, (float(MINS[2]) + float(MAXS[2])) / 2.0], np.float32)

    lo_b, hi_b = (np.asarray(v, np.float64) for v in g.w.bounds())

    def within(p):
        """the point inside the map's bounds (the test's own reading of World.bounds)"""
        p = np.asarray(p, np.float64)
        return bool(all(lo_b[k] <= p[k] <= hi_b[k] for k in range(3)))

    def clear(p, q):
        return g.w.trace(p, q, mask=sight)["fraction"] >= 0.999 and within(p) and within(q)

    rng = np.random.default_rng(95)
    a_, b_ = rng.integers(0, n, 2000), rng.integers(0, n, 2000)
    bad = 0
    for a, b in zip(a_, b_):
        want = bool(live[a] and live[b] and a != b and np.linalg.norm(mid[b] - eye[a]) <= 8192.0 and clear(eye[a], mid[b]))
        bad += want != bool(vis[a, b])
    rep["pairs_checked"], rep["pairs_wrong"], rep["pairs_seen"] = 2000, int(bad), int(vis[a_, b_].sum())
    rep["sees_method_equal"] = bool(np.array_equal(sf.sees(a_, b_), vis[a_, b_]))
    # a zone's mean and best over its live points, against a loop over the zones file's points
    import zonemap
    Z = zonemap.load(name)
    if Z is not None and len(Z.node_zone) == n:
        zz = sf.zone(Z)
        worst, wrong = 0.0, 0
        for k in range(Z.k):
            members = [p for p in range(n) if Z.node_zone[p] == k and live[p]]
            for c in range(SF.N_FACTS):
                v = [float(facts[p, c]) for p in members if not np.isnan(facts[p, c])]
                want_mean = sum(v) / len(v) if v else float("nan")
                want_best = (min(v) if SF.NAMES[c] in SF.BEST_MIN else max(v)) if v else float("nan")
                for got, want in ((zz["mean"][k, c], want_mean), (zz["best"][k, c], want_best)):
                    if np.isnan(want) != np.isnan(got) or (not np.isnan(want) and abs(float(got) - want) > 1e-3 * max(1.0, abs(want))):
                        wrong += 1
                    elif not np.isnan(want):
                        worst = max(worst, abs(float(got) - want))
        rep["zones"] = dict(k=int(Z.k), wrong=wrong, worst=worst, cells=int(Z.k * SF.N_FACTS * 2))
    else:
        rep["zones"] = dict(k=0 if Z is None else int(Z.k), missing=True, node_zone=0 if Z is None else len(Z.node_zone))
    # the map's visibility set as a skip
    ce, cm = g.pvs.clusters(eye), g.pvs.clusters(mid)
    pa, pb = np.meshgrid(live_idx, live_idx, indexing="ij")
    pa, pb = pa.ravel(), pb.ravel()
    keep = pa != pb
    pa, pb = pa[keep], pb[keep]
    rej = ~g.pvs.sees(ce[pa], cm[pb])
    rep["pvs_live_pairs"], rep["pvs_rejected"] = int(len(pa)), int(rej.sum())
    rep["pvs_rejected_seen_in_table"] = int(vis[pa[rej], pb[rej]].sum())
    pick = rng.choice(np.nonzero(rej)[0], size=min(5000, int(rej.sum())), replace=False) if rej.any() else []
    rep["pvs_sampled"] = len(pick)
    rep["pvs_sampled_clear"] = int(sum(clear(eye[pa[k]], mid[pb[k]]) and np.linalg.norm(mid[pb[k]] - eye[pa[k]]) <= 8192.0 for k in pick))
    # asymmetry; seen from; height rank's ends; the mega's pad
    rep["seen_pairs"] = int(vis.sum())
    rep["one_way_pairs"] = int(np.triu(vis != vis.T, 1).sum())
    others = np.where(live, live.sum() - 1, live.sum()).astype(np.float64)
    rep["seen_from_worst"] = float(np.abs(facts[:, 23] - vis.sum(0) / others).max())
    z = F.nodes[:, 2]
    rep["rank_highest"] = sorted(set(facts[live_idx[z[live] == z[live].max()], 0].tolist()))
    rep["rank_lowest"] = sorted(set(facts[live_idx[z[live] == z[live].min()], 0].tolist()))
    megas = [k for k, d in enumerate(g.item_def) if d[4] == "MH"]
    rep["mega_pads"] = []
    for k in megas:
        p = int(F.locate(g.item_pos[k][None].astype(np.float32))[0])
        rep["mega_pads"].append(dict(point=p, dead=bool(dead[p]), fact=float(facts[p, 8]), trace=bool(clear(eye[p], g.item_pos[k]))))
    # (W-098) the lines that leave the map: the clear-distance rays that meet nothing (they read 8,192 in version 1), the sight lines
    # with an end outside the bounds
    dirs = [(np.cos(np.radians(k * 22.5)), np.sin(np.radians(k * 22.5)), 0.0) for k in range(16)] + [(0.0, 0.0, 1.0)]
    escaped = np.zeros((n, 17), bool)
    for j, d in enumerate(dirs):
        escaped[:, j] = g.w.lines(eye, eye + 8192.0 * np.array(d, np.float32)[None], mask=sight) >= 1.0
    out_eye = np.array([not within(p) for p in eye])
    out_mid = np.array([not within(p) for p in mid])
    rep["sky"] = dict(rays=int(n * 17), rays_meeting_nothing=int(escaped.sum()), of_live_points=int(escaped[live].sum()),
                      level=int(escaped[:, :16].sum()), up=int(escaped[:, 16].sum()), points_with_one=int(escaped.any(1).sum()),
                      live_points_with_one=int(escaped[live].any(1).sum()), eyes_outside=int(out_eye.sum()), mids_outside=int(out_mid.sum()),
                      live_pairs_with_an_end_outside=int(((out_eye & live)[:, None] & live[None, :]).sum() + (live[:, None] & (out_mid & live)[None, :]).sum()),
                      items_outside=int(sum(not within(p) for p in g.item_pos)))
    # (W-098) against version 1's file, where it is in the folder: the changed facts before and after; every other fact and the
    # visibility the same
    import zlib
    import settings
    old_key = "{:08x}".format(zlib.crc32("spot_facts version 1".encode()) & 0xffffffff)
    old_path = os.path.join(folder or os.path.join(settings.DATA, SF.FOLDER), "{}_{}_{}.npz".format(name, sf.key, old_key))
    if os.path.exists(old_path):
        with np.load(old_path, allow_pickle=False) as z:
            of, ov = z["facts"].astype(np.float64), z["vis"]
        changed = (3, 4, 5, 22)
        rep["v1"] = dict(path=old_path, before={k: stats(of[live, k - 1]) for k in changed}, after={k: stats(facts[live, k - 1]) for k in changed},
                         points_changed={k: int((~((of[:, k - 1] == facts[:, k - 1]) | (np.isnan(of[:, k - 1]) & np.isnan(facts[:, k - 1])))).sum())
                                         for k in changed},
                         others_equal=[k for k in range(1, 25) if k not in changed and not np.array_equal(of[:, k - 1], facts[:, k - 1], equal_nan=True)],
                         vis_bits_changed=int(np.unpackbits(ov ^ sf.vis, axis=1, count=n).sum()))
    else:
        rep["v1"] = dict(path=old_path, missing=True)
    # (W-098) the fall damage's drop against the engine's own falls: a player let fall from rest onto a standing point from just under
    # and just over fall_drop(), the game's rule (game_pay.py: the speed down of the frame before landing, squared x 0.0001, above
    # FALL_MED) applied to the engine's states
    from game_base1_const import FALL_MED
    H = SF.fall_drop()
    rep["fall_drop"] = H
    falls, not_free = [], 0
    for p in rng.permutation(live_idx):
        o = F.nodes[p].astype(np.float32)
        top = o + np.array([0, 0, H + 16.0], np.float32)
        if g.w.trace(o, top, MINS, MAXS)["fraction"] < 1.0:
            continue
        down = g.w.trace(top, o - np.array([0, 0, 4.0], np.float32), MINS, MAXS)
        if abs(float(down["endpos"][2]) - float(o[2])) > 0.5:
            continue
        mine, free = [], True
        for dh in (-6.0, -2.0, 2.0, 6.0):
            g.w.reset(0, o + np.array([0, 0, H + dh], np.float32))
            moves, angles = np.zeros((g.w.n, 3), np.int8), np.zeros((g.w.n, 2), np.float32)
            before = g.w.state()[0].copy()
            for j in range(1, 201):
                g.w.step(moves, angles)
                now = g.w.state()[0].copy()
                if before[6] < 0.5 and now[6] > 0.5:
                    break
                free &= abs(float(now[5]) + 20.0 * j) < 0.01 and abs(float(now[3])) + abs(float(now[4])) < 0.01   # a free fall: 20 a frame
                before = now
            hurt = bool(before[5] < 0 and before[5] ** 2 * 0.0001 > FALL_MED)
            mine.append(dict(point=int(p), over=dh, speed_before=float(before[5]), landed_z=float(now[2] - o[2]), hurt=hurt, want=dh > 0))
        if not free:                                   # (a jump pad or teleporter in the column: not a fall from rest)
            not_free += 1
            continue
        falls += mine
        if len(falls) >= 24:
            break
    rep["falls"], rep["falls_not_free"] = falls, not_free
    if full:
        rep["sample"] = sample_checks(g, F, W, sf, facts, vis, eye, mid, clear, rng, n_sample, C_LAVA | C_SLIME, SF)
    json.dump(rep, open(out, "w"), indent=1)


def sample_checks(g, F, W, sf, facts, vis, eye, mid, clear, rng, n_sample, hazard_mask, SF):
    """every fact recomputed from first principles for a sample of points -> {fact: dict(checked, wrong, worst, example)}"""
    import numpy as np
    from qsim import QL_STEP                     # the game's step height (fact 22: a floor cell beside a fall)
    n = len(F.nodes)
    dead = np.asarray(F.dead, bool)
    live = ~dead
    live_idx, dead_idx = np.nonzero(live)[0], np.nonzero(dead)[0]
    n_live = len(live_idx)
    pts = list(rng.choice(live_idx, size=min(n_sample, n_live), replace=False))
    if len(dead_idx):
        pts += list(rng.choice(dead_idx, size=min(20, len(dead_idx)), replace=False))
    z = F.nodes[:, 2].astype(np.float64)
    T = W.T
    labels = [d[4] for d in g.item_def]
    # the test's own hazard scan (fact 22): the cells of the map's bounds (16 x 16 x 8) whose middle is in lava or slime, and the falls
    hz_cells, hz_kind, hz_info = own_hazard_cells(g, F.nodes[live_idx], hazard_mask, SF.fall_drop(), QL_STEP)
    built, built_kind = SF.hazard_cells(SF.world_of(g), F.nodes[live_idx].astype(np.float32), kinds=True)
    def key(P, K):
        return set(zip([tuple(r) for r in np.round(np.asarray(P, np.float64), 2).tolist()], np.asarray(K).tolist()))
    mine, theirs = key(hz_cells, hz_kind), key(built, built_kind)
    hz_info.update(cells_same=mine == theirs, only_test=len(mine - theirs), only_build=len(theirs - mine))
    spawn_pts = [int(F.locate(s[None].astype(np.float32))[0]) for s in g.spawns]
    bearings = [(np.cos(np.radians(k * 22.5)), np.sin(np.radians(k * 22.5)), 0.0) for k in range(16)]
    res = {k: dict(checked=0, wrong=0, worst=0.0, example=None) for k in range(1, 25)}
    res["travel_vs_route_rows"] = dict(checked=0, wrong=0, worst=0.0, example=None)

    def put(k, got, want, tol=1e-4):
        r = res[k]
        r["checked"] += 1
        if want is None or (isinstance(want, float) and np.isnan(want)):
            ok = np.isnan(got)
            diff = 0.0 if ok else float("inf")
        else:
            diff = abs(float(got) - float(want)) if not np.isnan(got) else float("inf")
            ok = diff <= tol
        r["worst"] = max(r["worst"], diff if np.isfinite(diff) else 1e30)
        if not ok:
            r["wrong"] += 1
            if r["example"] is None:
                r["example"] = [int(p), None if np.isnan(got) else float(got), None if want is None else float(want)]

    zl = z[live]
    top_lower = int(sum(1 for v in zl if v < zl.max()))
    rows = {}
    blo, bhi = (np.asarray(v, np.float64) for v in g.w.bounds())

    def out_at(e, d):
        """how far the ray from e along d runs before it leaves the bounds: the nearest of the six faces' planes ahead of it"""
        e, d = np.asarray(e, np.float64), np.asarray(d, np.float64)
        if np.any(e < blo) or np.any(e > bhi):
            return 0.0
        best = float("inf")
        for k in range(3):
            if d[k] > 1e-12:
                best = min(best, (bhi[k] - e[k]) / d[k])
            elif d[k] < -1e-12:
                best = min(best, (blo[k] - e[k]) / d[k])
        return best

    def row(p):
        if p not in rows:
            rows[p] = [int(q) for q in live_idx if q != p and live[p] and np.linalg.norm(mid[q] - eye[p]) <= 8192.0 and clear(eye[p], mid[q])]
        return rows[p]

    for p in pts:
        p = int(p)
        f = facts[p]
        seen = row(p)
        others = n_live - 1 if live[p] else n_live
        # 1 height
        put(1, f[0], min(1.0, sum(1 for v in zl if v < z[p]) / max(1, top_lower)), 1e-6)
        # 2 height over what it sees
        put(2, f[1], (z[p] - float(np.mean([z[q] for q in seen]))) if seen else None, 1e-2)
        # 3, 4 openness; 5 ceiling
        lv = [min(g.w.trace(eye[p], (eye[p] + 8192.0 * np.array(d, np.float32)).astype(np.float32), mask=g.sight)["fraction"] * 8192.0,
                  out_at(eye[p], d)) for d in bearings]
        put(3, f[2], float(np.mean(lv)), TOL[3])
        put(4, f[3], float(np.min(lv)), TOL[4])
        put(5, f[4], min(g.w.trace(eye[p], (eye[p] + np.array([0, 0, 8192.0], np.float32)).astype(np.float32), mask=g.sight)["fraction"] * 8192.0,
                         out_at(eye[p], (0.0, 0.0, 1.0))), TOL[5])
        # 6, 7 what it sees; 8 longest line
        dist = {q: float(np.linalg.norm(mid[q].astype(np.float64) - eye[p])) for q in seen}
        put(6, f[5], sum(1 for q in seen if dist[q] <= 768.0) / others, 1e-6)
        put(7, f[6], sum(1 for q in seen if dist[q] > 768.0) / others, 1e-6)
        put(8, f[7], max(dist.values()) if seen else None, 1e-2)
        # 9, 10, 11 the big items' places
        for k, lab in ((9, "MH"), (10, "RA"), (11, "YA")):
            idx = [i for i, L in enumerate(labels) if L == lab]
            if not idx:
                put(k, f[k - 1], None)
                continue
            s_ = [bool(live[p]) and np.linalg.norm(g.item_pos[i] - eye[p]) <= 8192.0 and clear(eye[p], g.item_pos[i]) for i in idx]
            put(k, f[k - 1], float(np.mean(s_)) if lab == "YA" else float(any(s_)), 1e-6)
        # 12 cover: the neighbours within 1 s by single lookups of the ways table, what they see by the table's own bits
        nbrs = [int(q) for q in live_idx if q != p and live[p] and float(W.seconds(p, q)) <= 1.0]
        if seen and nbrs:
            sp = set(seen)
            shares = []
            for q in nbrs:
                sq = set(int(b) for b in np.nonzero(sf.sees(q, np.arange(n)))[0])
                shares.append(len(sp - sq) / len(sp))
            put(12, f[11], float(np.mean(shares)), 1e-5)
        else:
            put(12, f[11], None)
        # 13 ground in reach; 14 ways off; 15 a pad or teleporter on a way within 2 s (the way walked step by step)
        put(13, f[12], sum(1 for q in live_idx if q != p and float(W.seconds(p, q)) <= 2.0), 0)
        put(14, f[13], len({int(W.first_step(p, b)) for b in live_idx if 3.0 < float(W.seconds(p, b)) < 1e8}), 0)
        takes = False
        for b in live_idx:
            if b == p or float(W.seconds(p, b)) > 2.0:
                continue
            u = p
            while u != b and not takes:
                s = int(W.first_step(u, b))
                takes = (u, s) in F._enter
                u = s
            if takes:
                break
        put(15, f[14], float(takes), 0)
        # 16 to 21 travel; against the route field's own goal rows too
        for k, lab in TRAVEL.items():
            idx = [i for i, L in enumerate(labels) if L == lab]
            if not idx:
                put(k, f[k - 1], None)
                continue
            t_ = [float(W.seconds(p, int(F.locate(g.item_pos[i][None].astype(np.float32))[0]))) for i in idx]
            t_ = [t for t in t_ if t < 1e8]
            put(k, f[k - 1], min(t_) if t_ else None, 1e-4)
        for gi, glab in enumerate(g.route_goal):
            lab = "YA" if glab == "YA2" else glab
            k = [kk for kk, L in TRAVEL.items() if L == lab]
            if not k:
                continue
            fv, tv = float(facts[p, k[0] - 1]), float(F.T[gi, p])
            r = res["travel_vs_route_rows"]
            r["checked"] += 1
            one = labels.count(lab) == 1
            ok = (np.isnan(fv) and tv >= 1e8) if (one and tv >= 1e8) else (abs(fv - tv) <= 1e-4 if one else (tv >= 1e8 or fv <= tv + 1e-4))
            if not ok:
                r["wrong"] += 1
                r["example"] = r["example"] or [p, gi, fv, tv]
        # 22 hazard: the nearest of the test's own lava, slime and fall cells (dead points do not count)
        put(22, f[21], float(np.linalg.norm(hz_cells - F.nodes[p].astype(np.float64), axis=1).min()) if len(hz_cells) else None, 1e-2)
        # 23 spawn
        t_ = [float(W.seconds(p, s)) for s in spawn_pts]
        t_ = [t for t in t_ if t < 1e8]
        put(23, f[22], min(t_) if t_ else None, 1e-4)
        # 24 seen from: the column by single traces
        col = sum(1 for q in live_idx if q != p and live[p] and np.linalg.norm(mid[p] - eye[q]) <= 8192.0 and clear(eye[q], mid[p]))
        put(24, f[23], col / others, 1e-6)
    out = {str(k): v for k, v in res.items()}
    out["points"] = dict(live=int(sum(1 for p in pts if live[p])), dead=int(sum(1 for p in pts if dead[p])), hazard_cells=len(hz_cells))
    out["hazard"] = hz_info
    return out


def own_hazard_cells(g, live_nodes, hazard_mask, H, step):
    """the test's own scan of fact 22's cells, written apart from spot_facts.hazard_cells: z-slab by z-slab over the grid of 16 x 16 x
    8-unit cells of the bounds; lava or slime by the middle's contents; a cell open when its middle is clear of solid, player clip and
    bodies and its leaf's cluster (the engine's own CM_LeafCluster, World.cluster, one point at a time) is not -1; the playable cells
    by a breadth-first walk from the live standing points' cells over face neighbours whose middles see each other by the player's
    point trace, both ways; a fall where the player's box, let down from the middle by one box trace per cell, drops more than H or
    reaches 64 below the lowest bound, and a level face neighbour (x or y +- 1) is a floor cell, its box landed by a drop of at most
    step -> (cells [k, 3], kinds [k], counts)"""
    import collections
    import numpy as np
    from game_base1_aim import MINS, MAXS
    PLAYER = 1 | 0x10000 | 0x2000000
    lo, hi = (np.asarray(v, np.float64) for v in g.w.bounds())
    xs, ys, zs = (np.arange(lo[k] + s / 2.0, hi[k], s) for k, s in ((0, 16.0), (1, 16.0), (2, 8.0)))
    nx, ny, nz = len(xs), len(ys), len(zs)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cont = np.zeros((nx, ny, nz), np.int64)
    for iz, zc in enumerate(zs):
        P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, zc)], 1).astype(np.float32)
        cont[:, :, iz] = g.w.contents_n(P).reshape(nx, ny)
    mid = lambda i, j, k: np.array([xs[i], ys[j], zs[k]], np.float32)  # noqa: E731
    open_ = (cont & PLAYER) == 0
    for i, j, k in zip(*np.nonzero(open_)):
        if g.w.cluster(mid(i, j, k)) < 0:
            open_[i, j, k] = False
    seen = np.zeros_like(open_)
    todo = collections.deque()
    for o in np.asarray(live_nodes, np.float64):
        i, j, k = (int(np.floor((o[a] - lo[a]) / s)) for a, s in ((0, 16.0), (1, 16.0), (2, 8.0)))
        if 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and open_[i, j, k] and not seen[i, j, k]:
            seen[i, j, k] = True
            todo.append((i, j, k))
    while todo:
        i, j, k = todo.popleft()
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            a, b, c = i + di, j + dj, k + dk
            if 0 <= a < nx and 0 <= b < ny and 0 <= c < nz and open_[a, b, c] and not seen[a, b, c]:
                if (g.w.trace(mid(i, j, k), mid(a, b, c), mask=PLAYER)["fraction"] >= 1.0
                        and g.w.trace(mid(a, b, c), mid(i, j, k), mask=PLAYER)["fraction"] >= 1.0):
                    seen[a, b, c] = True
                    todo.append((a, b, c))
    cells, kinds = [], []
    lava = (cont & hazard_mask) != 0
    for i, j, k in zip(*np.nonzero(lava)):
        cells.append(mid(i, j, k))
        kinds.append(0)
    bottom = lo[2] - 64.0
    falling, floor_ = {}, set()                      # the playable cells' falls (1 hurts, 2 out of the map); the floor cells
    for i, j, k in zip(*np.nonzero(seen & ~lava)):
        p = mid(i, j, k)
        tr = g.w.trace(p, np.array([p[0], p[1], bottom], np.float32), MINS, MAXS, mask=PLAYER)
        if tr["startsolid"] or tr["allsolid"]:
            continue
        dz = float(p[2]) - float(tr["endpos"][2])
        if tr["fraction"] >= 1.0:
            falling[(i, j, k)] = 2
        elif dz > H:
            falling[(i, j, k)] = 1
        elif dz <= step:
            floor_.add((i, j, k))
    for (i, j, k), kind in sorted(falling.items()):      # a fall counts at a ledge's edge: a floor cell beside it, level
        if any((i + di, j + dj, k) in floor_ for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            cells.append(mid(i, j, k))
            kinds.append(kind)
    info = dict(lava_slime=int(lava.sum()), playable=int(seen.sum()), open=int(open_.sum()), fall=kinds.count(1), fall_out=kinds.count(2),
                floor=len(floor_), falls_anywhere=len(falling))
    return np.array(cells, np.float64).reshape(-1, 3), np.array(kinds, np.int8), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(C.MAPS))
    ap.add_argument("--check", default=",".join(CHECK))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--folder", default="", help="where the files go (default: the data folder's spot_facts/)")
    ap.add_argument("--one", nargs=5, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        one_map(a.one[0], a.one[1], a.one[2] == "1", int(a.one[3]), a.one[4] or None)
        return
    C.setup()
    import spot_facts as SF
    check = set(a.check.split(",")) if a.check else set()
    todo = a.maps.split(",")
    tmp = tempfile.mkdtemp(prefix="spot_facts_")
    run, reps = [], []
    t_all = time.perf_counter()
    while todo or run:
        while todo and len(run) < min(a.jobs, 6):
            m = todo.pop(0)
            out = os.path.join(tmp, m + ".json")
            p = subprocess.Popen([sys.executable, "-m", "tests.tables.test_spot_facts", "--one", m, out, "1" if m in check else "0", str(a.sample), a.folder],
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
    print("all maps' processes: {:.1f} s".format(time.perf_counter() - t_all))
    print("map             field    points  dead  made  facts_s  build_s  process_s  file_kB")
    for r in sorted(reps, key=lambda r: r["points"]):
        print("{:15s} {:8s} {:6d} {:5d} {:5s} {:8.2f} {:8.2f} {:10.1f} {:8.1f}".format(r["map"], r["field"], r["points"], r["dead"], str(r["made_now"]),
                                                                            r["seconds"], r["build_seconds"], r["process_seconds"], r["file_kb"]))
    for r in sorted(reps, key=lambda r: r["map"]):
        print("\n{} ({} points, {} dead): fact  min  median  max  NaN (all points)  NaN (live points)".format(r["map"], r["points"], r["dead"]))
        for k, nm in enumerate(SF.NAMES):
            s = r["facts"][nm]
            fmt = lambda v: "-" if v is None else "{:.4g}".format(v)  # noqa: E731
            print("  {:2d} {:36s} {:>10s} {:>10s} {:>10s} {:5d} {:5d}".format(k + 1, nm, fmt(s["min"]), fmt(s["median"]), fmt(s["max"]), s["nan"],
                                                                         r["nan_live"][nm]))
    print()
    for r in sorted(reps, key=lambda r: r["map"]):
        m = r["map"]
        C.check(r["read_back_equal"], "{}: the file read back equals what was built".format(m))
        C.check(r["twice_same_bytes"], "{}: building again gives the file's bytes exactly ({:.1f} kB)".format(m, r["file_kb"]))
        C.check(not r["nan_in_wrong_fact"], "{}: NaN only in the facts whose definition gives NaN (wrong: {})".format(m, r["nan_in_wrong_fact"]))
        C.check(r["nan_2_8_iff_sees_nothing"], "{}: 'height over what it sees' and 'longest line of sight' are NaN exactly where the point sees nothing".format(m))
        C.check(r["pairs_wrong"] == 0, "{}: visibility = one direct trace on {} random pairs ({} seen; {} wrong)".format(m, r["pairs_checked"], r["pairs_seen"], r["pairs_wrong"]))
        C.check(r["sees_method_equal"], "{}: SpotFacts.sees(a, b) reads the packed bits as the unpacked table on the 2,000 pairs".format(m))
        zr = r["zones"]
        C.check(not zr.get("missing") and zr["wrong"] == 0, "{}: SpotFacts.zone: each of {} zones' mean and best of every fact over its live points, "
                "against a loop over the zones file's points ({})".format(m, zr["k"], zr))
        C.check(r["seen_from_worst"] < 1e-6, "{}: 'seen from' = the visibility's column sums / the other live points (worst {:.1e})".format(m, r["seen_from_worst"]))
        C.check(r["rank_highest"] == [1.0] and r["rank_lowest"] == [0.0], "{}: the highest live point's height rank {} and the lowest's {}".format(
            m, r["rank_highest"], r["rank_lowest"]))
        C.check(all(x["fact"] == 1.0 and x["trace"] for x in r["mega_pads"]) and len(r["mega_pads"]) > 0,
                "{}: the standing point on each mega's pad sees the mega ({})".format(m, r["mega_pads"]))
        s = r["sky"]
        print("      {}: lines that leave the map: {} of {} clear-distance rays meet nothing ({} level, {} up; {} of them from live points; "
              "{} points have one, {} live) and now end at the bounds; {} eyes and {} box middles outside the bounds; {} live sight pairs "
              "with an end outside; {} items outside".format(m, s["rays_meeting_nothing"], s["rays"], s["level"], s["up"], s["of_live_points"],
                                                            s["points_with_one"], s["live_points_with_one"], s["eyes_outside"], s["mids_outside"],
                                                            s["live_pairs_with_an_end_outside"], s["items_outside"]))
        v1 = r["v1"]
        if v1.get("missing"):
            print("      {}: version 1's file not in the folder ({})".format(m, v1["path"]))
        else:
            fmt = lambda v: "-" if v is None else "{:.1f}".format(v)  # noqa: E731
            for k in ("3", "4", "5", "22"):
                b, a_ = v1["before"][k], v1["after"][k]
                print("      {}: fact {:>2s} on the live points, version 1 -> {}: min {} -> {}, median {} -> {}, max {} -> {}, NaN {} -> {}; {} points "
                      "changed".format(m, k, SF.VERSION, fmt(b["min"]), fmt(a_["min"]), fmt(b["median"]), fmt(a_["median"]), fmt(b["max"]), fmt(a_["max"]),
                                       b["nan"], a_["nan"], v1["points_changed"][k]))
            C.check(not v1["others_equal"] and v1["vis_bits_changed"] == 0,
                    "{}: every fact but 3, 4, 5 and 22, and the visibility, equal to version 1's file (facts differing: {}; visibility bits "
                    "changed: {})".format(m, v1["others_equal"], v1["vis_bits_changed"]))
        fl = r["falls"]
        C.check(len(fl) >= 8 and all(x["hurt"] == x["want"] and abs(x["landed_z"]) < 1.0 for x in fl),
                "{}: fall_drop() = {} units against the engine's falls from rest onto {} standing points, 2 and 6 units under and over it: "
                "{} of {} as the game's fall damage rule says (speeds before landing {}; {} points left out, their fall not free)".format(
                    m, r["fall_drop"], len(fl) // 4, sum(x["hurt"] == x["want"] and abs(x["landed_z"]) < 1.0 for x in fl), len(fl),
                    sorted(set(round(x["speed_before"], 1) for x in fl)), r["falls_not_free"]))
        print("      {}: asymmetry: {} of {} seen (a, b) pairs; {} pairs seen one way only".format(m, r["seen_pairs"], r["points"] ** 2, r["one_way_pairs"]))
        print("      {}: the map's visibility set rejects {} of {} live pairs; the table sees {} of them; {} sampled and traced one by one: {} clear".format(
            m, r["pvs_rejected"], r["pvs_live_pairs"], r["pvs_rejected_seen_in_table"], r["pvs_sampled"], r["pvs_sampled_clear"]))
        if "sample" in r:
            S = r["sample"]
            pts = S["points"]
            for k in range(1, 25):
                x = S[str(k)]
                C.check(x["wrong"] == 0, "{}: fact {:2d} '{}': recomputed from first principles on {} points ({} live, {} dead): {} wrong, worst difference {:.3g}{}".format(
                    m, k, SF.NAMES[k - 1], x["checked"], pts["live"], pts["dead"], x["wrong"], x["worst"], "" if x["example"] is None else ", e.g. " + str(x["example"])))
            x = S["travel_vs_route_rows"]
            C.check(x["wrong"] == 0, "{}: travel facts against the route field's own goal rows: {} point-goal pairs, {} wrong{}".format(
                m, x["checked"], x["wrong"], "" if x["example"] is None else ", e.g. " + str(x["example"])))
            hz = S["hazard"]
            C.check(hz["cells_same"], "{}: fact 22's cells: the test's own scan finds the same {} cells as spot_facts.hazard_cells ({} lava or "
                    "slime, {} falls the fall damage hurts, {} falls out of the map; {} open cells, {} of them playable; only in the test {}, "
                    "only in the build {})".format(m, pts["hazard_cells"], hz["lava_slime"], hz["fall"], hz["fall_out"], hz["open"], hz["playable"],
                                                   hz["only_test"], hz["only_build"]))
    C.finish()


if __name__ == "__main__":
    main()
