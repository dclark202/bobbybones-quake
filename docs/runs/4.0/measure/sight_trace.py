"""(3.1, WORKLOG W-099, BACKLOG B-14) The game's two kinds of sight trace: World.rays / rays_each / rays_md trace a 2 x 2 x 2 box
(engine sim_api.c qsim_rays*, mins {-1,-1,-1}); World.lines and World.trace (default box) trace a point. Read-and-measure only:
nothing of the game is changed; every "point" answer below is made here, beside the game, by World.lines over the same segment and
mask as the box ray it stands for.

    python sight_trace.py                 the three maps in three hidden children (below-normal priority), then the summary
    python sight_trace.py one <map>       one map (a child's job): writes sight_trace_<map>.json

Per map:
  0. probe self-check: the box ray equals World.trace with mins -1 / maxs 1 and the same mask (bit for bit); the point stand-in
     (World.lines over the same end) equals World.trace with a zero box (bit for bit)
  1. clear distances from every live standing point's eye (origin + VIEW_H): straight up and 16 level bearings, out to 8,192, by
     box and by point, under the sight's mask (SOLID) and the player's (MASK_PLAYERSOLID); the 20 worst standing points for the ceiling
     with each one's cause: the box starting in solid, a corner of the box meeting an edge the centre passes (parallel point traces
     at the box's corners), or another cause
  2. the inputs: 2,000 seat poses (16 seats, 125 rounds: each seat put on a random live standing point, random yaw, pitch -30..30,
     half of them with the rocket launcher in hand, one frame stepped), observe() once with the box rays (the game as it is) and once
     with every box ray answered by its point stand-in, the game's state restored between (checked: a third observe with the box
     equals the first bit for bit). Every ray traced during observe is logged by call site with both answers (units)
  3. the item sight: from 2,000 eye poses (random live standing point) to every item of the map within 1,500 units, the item
     sight's own rule (game_senses_hunt: fraction x 1500 >= distance - 24) by box and by point
    python sight_trace.py boxlonger       4. where the box ray is longer than the point (sight_trace_box_longer.json)
"""
import copy
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.dont_write_bytecode = True
for p_ in (ROOT, os.path.join(ROOT, "game")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

MAPS = ("toxicity", "aerowalk", "bloodrun")
MASK_PLAYERSOLID = 1 | 0x10000 | 0x2000000           # CONTENTS_SOLID | CONTENTS_PLAYERCLIP | CONTENTS_BODY (engine q3/bg_public.h)
FAR = 8192.0
N_POSES = 2000
SEATS_MATCHES = 8                                     # 16 seats
PLAY_FRAMES = 1200                                    # 30 s of play, every seat


def _np():
    import numpy as np
    return np


# ---------------------------------------------------------------- the point stand-ins of the box rays
def point_rays(w, origins, dirs, maxdist, mask=None):
    np = _np()
    o = np.ascontiguousarray(origins, np.float32).reshape(-1, 3)
    d = np.ascontiguousarray(dirs, np.float32).reshape(-1, 3)
    m = MASK_PLAYERSOLID if mask is None else int(mask)
    st = np.repeat(o, len(d), 0)
    en = (o[:, None, :] + np.float32(maxdist) * d[None, :, :]).reshape(-1, 3).astype(np.float32)
    return w.lines(st, en, mask=m).reshape(len(o), len(d))


def point_rays_each(w, origins, dirs, maxdist, mask=None):
    np = _np()
    o = np.ascontiguousarray(origins, np.float32).reshape(-1, 3)
    d = np.ascontiguousarray(dirs, np.float32)
    k = d.shape[1]
    m = MASK_PLAYERSOLID if mask is None else int(mask)
    st = np.repeat(o, k, 0)
    en = (o[:, None, :] + np.float32(maxdist) * d).reshape(-1, 3).astype(np.float32)
    return w.lines(st, en, mask=m).reshape(len(o), k)


def point_rays_md(w, origins, dirs, maxdists, mask=1):
    np = _np()
    o = np.ascontiguousarray(origins, np.float32).reshape(-1, 3)
    d = np.ascontiguousarray(dirs, np.float32).reshape(-1, 3)
    md = np.ascontiguousarray(maxdists, np.float32).reshape(-1)
    m = MASK_PLAYERSOLID if mask is None else int(mask)
    en = (o + md[:, None] * d).astype(np.float32)
    return w.lines(o, en, mask=m)


class Tracer:
    """installs on a World instance: mode "box" (the game's own), "log" (the box answered, both logged by call site), "point" (the
    point stand-in answered)"""

    def __init__(self, w):
        self.w = w
        self.orig = dict(rays=w.rays, rays_each=w.rays_each, rays_md=w.rays_md)
        self.log = {}
        self.mode = "box"
        w.rays = self._rays
        w.rays_each = self._rays_each
        w.rays_md = self._rays_md

    def _site(self):
        f = sys._getframe(3)                         # (_site <- _note <- the wrapper <- the game's caller)
        return "{}:{} {}".format(os.path.basename(f.f_code.co_filename), f.f_lineno, f.f_code.co_name)

    def _note(self, kind, mask, box, pt, maxd):
        np = _np()
        key = (self._site(), kind, "player" if mask is None else ("sight" if int(mask) == 1 else str(mask)))
        b = (np.asarray(box, np.float64) * maxd).reshape(-1)
        p = (np.asarray(pt, np.float64) * maxd).reshape(-1)
        L = self.log.setdefault(key, [[], []])
        L[0].append(b)
        L[1].append(p)

    def _rays(self, origins, dirs, maxdist, mask=None):
        if self.mode == "point":
            return point_rays(self.w, origins, dirs, maxdist, mask)
        box = self.orig["rays"](origins, dirs, maxdist, mask=mask)
        if self.mode == "log":
            self._note("rays", mask, box, point_rays(self.w, origins, dirs, maxdist, mask), float(maxdist))
        return box

    def _rays_each(self, origins, dirs, maxdist, mask=None):
        if self.mode == "point":
            return point_rays_each(self.w, origins, dirs, maxdist, mask)
        box = self.orig["rays_each"](origins, dirs, maxdist, mask=mask)
        if self.mode == "log":
            self._note("rays_each", mask, box, point_rays_each(self.w, origins, dirs, maxdist, mask), float(maxdist))
        return box

    def _rays_md(self, origins, dirs, maxdists, mask=1):
        np = _np()
        if self.mode == "point":
            return point_rays_md(self.w, origins, dirs, maxdists, mask)
        box = self.orig["rays_md"](origins, dirs, maxdists, mask=mask)
        if self.mode == "log":
            self._note("rays_md", mask, box, point_rays_md(self.w, origins, dirs, maxdists, mask),
                       np.asarray(maxdists, np.float64).reshape(-1))
        return box


# ---------------------------------------------------------------- 0. the probe's own check
def self_check(w, eye, rng):
    np = _np()
    lo, hi = np.full(3, -1.0, np.float32), np.full(3, 1.0, np.float32)
    bad_box = bad_pt = 0
    k = min(300, len(eye))
    idx = rng.choice(len(eye), k, replace=False)
    for i in idx:
        d = rng.normal(size=3).astype(np.float32)
        d /= np.float32(np.linalg.norm(d))
        for mask in (None, 1):
            box = float(w.rays(eye[i:i + 1], d[None], 3000.0, mask=mask)[0, 0])
            end = (eye[i] + np.float32(3000.0) * d).astype(np.float32)
            tb = w.trace(eye[i], end, lo, hi, mask=mask)["fraction"]
            tp = w.trace(eye[i], end, mask=mask)["fraction"]
            pt = float(point_rays(w, eye[i:i + 1], d[None], 3000.0, mask)[0, 0])
            bad_box += int(np.float32(tb) != np.float32(box))
            bad_pt += int(np.float32(tp) != np.float32(pt))
    return dict(rays_checked=int(2 * k), box_ray_vs_trace_box_unequal=bad_box, point_standin_vs_trace_point_unequal=bad_pt)


# ---------------------------------------------------------------- 1. clear distances, the worst ceilings explained
def clear_distances(w, eye):
    np = _np()
    ang = np.radians(np.arange(16) * 22.5)
    dirs = np.concatenate([[[0.0, 0.0, 1.0]], np.stack([np.cos(ang), np.sin(ang), np.zeros(16)], 1)]).astype(np.float32)
    out = {}
    for mname, mask in (("sight", 1), ("player", None)):
        box = w.rays(eye, dirs, FAR, mask=mask).astype(np.float64) * FAR
        pt = point_rays(w, eye, dirs, FAR, mask).astype(np.float64) * FAR
        out[mname] = (box, pt)
    return dirs, out


def explain_ceiling(w, e, mask):
    """why the box and the point disagree straight up from eye e: the box's own trace (startsolid, where it stops), and point
    traces parallel to the centre line at the box's four vertical edges and four side middles (offsets of 1 unit)"""
    np = _np()
    lo, hi = np.full(3, -1.0, np.float32), np.full(3, 1.0, np.float32)
    end = (e + np.array([0, 0, FAR], np.float32)).astype(np.float32)
    tb = w.trace(e, end, lo, hi, mask=mask)
    tp = w.trace(e, end, mask=mask)
    offs = [(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)]
    side = []
    for ox, oy in offs:
        s = (e + np.array([ox, oy, 0], np.float32)).astype(np.float32)
        t = w.trace(s, (s + np.array([0, 0, FAR], np.float32)).astype(np.float32), mask=mask)
        side.append(round(float(t["fraction"]) * FAR, 2) if not t["startsolid"] else -1.0)
    # the point with the other mask: is the stop a player-clip brush
    t_other = w.trace(e, end, mask=(MASK_PLAYERSOLID if mask == 1 else 1))
    box_d, pt_d = float(tb["fraction"]) * FAR, float(tp["fraction"]) * FAR
    if bool(tb["startsolid"]):
        cause = "box starts in solid (its 1-unit half-width already touches a brush at the eye)"
    elif side and min(s for s in side if s >= 0) <= box_d + 1.5:
        cause = "a corner or side of the box meets an edge or a gap's rim the centre line passes"
    else:
        cause = "other"
    return dict(box=round(box_d, 2), point=round(pt_d, 2), box_startsolid=bool(tb["startsolid"]),
                box_normal=[round(float(x), 3) for x in tb["normal"]], parallel_points_at_box_edges=side,
                point_other_mask=round(float(t_other["fraction"]) * FAR, 2), cause=cause)


def level_short(box, pt):
    """level rays: box shorter than point by how much where both hit a wall within 8,192 and agree within 16 units (no gap)"""
    np = _np()
    b, p = box[:, 1:].reshape(-1), pt[:, 1:].reshape(-1)
    hit = (p < FAR - 1) & (np.abs(p - b) < 16)
    d = p[hit] - b[hit]
    return dict(n=int(hit.sum()), mean=round(float(d.mean()), 3), median=round(float(np.median(d)), 3),
                p10=round(float(np.percentile(d, 10)), 3), p90=round(float(np.percentile(d, 90)), 3))


def shares(diff):
    np = _np()
    diff = np.asarray(diff, np.float64)
    n = len(diff)
    if not n:
        return dict(n=0)
    return dict(n=int(n), gt1=round(float((diff > 1).mean()), 5), gt8=round(float((diff > 8).mean()), 5),
                gt64=round(float((diff > 64).mean()), 5), point_longer_gt1=None, max=round(float(diff.max()), 2),
                median=round(float(np.median(diff)), 3))


def shares_signed(box, pt):
    np = _np()
    d = np.abs(pt - box)
    s = shares(d)
    if s["n"]:
        s["point_longer_gt1"] = round(float(((pt - box) > 1).mean()), 5)
        s["box_longer_gt1"] = round(float(((box - pt) > 1).mean()), 5)
    return s


# ---------------------------------------------------------------- 2. the inputs, box against point
def snapshot(env):
    keep = {k: v for k, v in vars(env).items() if k != "w"}
    return copy.deepcopy(keep, {id(env.w): env.w})


def restore(env, snap):
    env.__dict__.update(copy.deepcopy(snap, {id(env.w): env.w}))


def inputs_probe(env, field, rng, rounds, report):
    np = _np()
    import inputs_declared as D
    import tests.names.game as NG
    from game_base1_const import RL
    tr = Tracer(env.w)
    names = {g.name: [x.name for x in g.inputs] for g in D.GROUPS}
    live = np.nonzero(~np.asarray(field.dead, bool))[0]
    nodes = np.asarray(field.nodes, np.float32)
    diff_any, diff_big, maxdiff, count = {}, {}, {}, 0
    restore_bad = 0
    for r in range(rounds):
        for i in range(env.n):
            p = nodes[rng.choice(live)]
            env.w.reset(int(i), [float(x) for x in p], [0.0, 0.0, 0.0], float(rng.uniform(-180, 180)))
        env.state = env.w.state()
        env.yaw[:] = env.state[:, 7]
        env.pitch[:] = rng.uniform(-30, 30, env.n)
        NG.still(env)
        env.step(NG.null(env))
        rl = rng.random(env.n) < 0.5
        env.has[rl, RL] = True
        env.weapon[rl] = RL
        snap = snapshot(env)
        tr.mode = "log"
        ob = env.observe()
        restore(env, snap)
        tr.mode = "point"
        op = env.observe()
        restore(env, snap)
        tr.mode = "box"
        ob2 = env.observe()
        restore(env, snap)
        for g in ob:
            if not np.array_equal(ob[g], ob2[g], equal_nan=True):
                restore_bad += 1
        inplay = env.hp > 0
        count += int(inplay.sum())
        for g in ob:
            a, b = np.asarray(ob[g], np.float64)[inplay], np.asarray(op[g], np.float64)[inplay]
            if a.shape != b.shape or a.ndim != 2:
                continue
            d = np.abs(a - b)
            d[np.isnan(d)] = 0.0
            for c in range(d.shape[1]):
                nm = (g, names[g][c] if g in names and c < len(names[g]) else str(c))
                diff_any[nm] = diff_any.get(nm, 0) + int((d[:, c] > 0).sum())
                diff_big[nm] = diff_big.get(nm, 0) + int((d[:, c] > 0.01).sum())
                maxdiff[nm] = max(maxdiff.get(nm, 0.0), float(d[:, c].max()) if len(d) else 0.0)
    report["poses_in_play"] = count
    report["restore_unequal_groups"] = restore_bad
    report["inputs_differing"] = sorted(
        [dict(group=k[0], name=k[1], share_differs=round(v / max(1, count), 5), share_differs_gt_0_01=round(diff_big[k] / max(1, count), 5),
              max_abs=round(maxdiff[k], 4)) for k, v in diff_any.items() if v > 0],
        key=lambda x: -x["share_differs"])
    report["input_columns_checked"] = len(diff_any)
    sites = {}
    allb, allp = [], []
    for (site, kind, mask), (bl, pl) in tr.log.items():
        b, p = np.concatenate(bl), np.concatenate(pl)
        sites["{} | {} | mask {}".format(site, kind, mask)] = shares_signed(b, p)
        allb.append(b)
        allp.append(p)
    report["ray_sites_in_observe"] = sites
    report["rays_in_observe_all"] = shares_signed(np.concatenate(allb), np.concatenate(allp))
    # every box ray of play itself (the rules and the senses step() runs: shots, item sight, stand-up, ...): frames of play with
    # random actions, the box answered (the game as it is), both logged by call site
    import duel_env_ffa as G
    tr.log = {}
    tr.mode = "log"
    dims = G.ACTION_DIMS
    for _ in range(PLAY_FRAMES):
        a = np.stack([rng.integers(0, d_, env.n) for d_ in dims], 1).astype(np.int64)
        a[:, 2] = np.where(rng.random(env.n) < 0.3, a[:, 2], 0)
        env.step(a)
    tr.mode = "box"
    sites = {}
    for (site, kind, mask), (bl, pl) in tr.log.items():
        b, p = np.concatenate(bl), np.concatenate(pl)
        sites["{} | {} | mask {}".format(site, kind, mask)] = shares_signed(b, p)
    report["ray_sites_in_play"] = sites
    report["play_frames"] = PLAY_FRAMES


# ---------------------------------------------------------------- 3. the item sight
def item_probe(env, field, rng, n_poses, report):
    np = _np()
    from game_base1_const import VIEW_H
    w = env.w
    live = np.nonzero(~np.asarray(field.dead, bool))[0]
    nodes = np.asarray(field.nodes, np.float32)
    items = np.asarray(env.item_pos, np.float32)
    SEE = 1500.0
    eyes = (nodes[rng.choice(live, n_poses)] + np.array([0, 0, VIEW_H], np.float32)).astype(np.float32)
    E_, I_ = np.meshgrid(np.arange(n_poses), np.arange(len(items)), indexing="ij")
    E_, I_ = E_.reshape(-1), I_.reshape(-1)
    to = items[I_] - eyes[E_]
    dist = np.linalg.norm(to, axis=1) + 1e-6
    ok = dist < SEE
    E_, I_, to, dist = E_[ok], I_[ok], to[ok], dist[ok]
    d = (to / dist[:, None]).astype(np.float32)
    o = eyes[E_]
    box = w.rays_each(o, d[:, None, :], SEE, mask=1)[:, 0].astype(np.float64)
    pt = point_rays_each(w, o, d[:, None, :], SEE, 1)[:, 0].astype(np.float64)
    sb = box * SEE >= dist - 24
    sp = pt * SEE >= dist - 24
    # the enemy sight's own rule for the same line (point, fraction >= 0.999 to the item's place)
    los = w.lines(o, items[I_], mask=1) >= 0.999
    report["item_sight"] = dict(
        pairs=int(len(dist)), seen_box=int(sb.sum()), seen_point=int(sp.sum()),
        point_sees_box_not=int((sp & ~sb).sum()), box_sees_point_not=int((sb & ~sp).sum()),
        share_disagree=round(float((sb != sp).mean()), 5),
        seen_by_los_rule=int(los.sum()), los_vs_point_rule_disagree=int((los != sp).sum()))
    # in a random view cone (half-angle as the game's fov()[2] of a standing unzoomed seat)
    cone = float(env.fov()[2][0])
    yaw = rng.uniform(-np.pi, np.pi, n_poses)
    pit = np.radians(rng.uniform(-30, 30, n_poses))
    vd = np.stack([np.cos(pit) * np.cos(yaw), np.cos(pit) * np.sin(yaw), -np.sin(pit)], 1)[E_]
    inc = (d * vd).sum(1) > cone
    report["item_sight"]["in_a_random_view"] = dict(pairs=int(inc.sum()), point_sees_box_not=int((sp & ~sb & inc).sum()),
                                                   box_sees_point_not=int((sb & ~sp & inc).sum()),
                                                   share_disagree=round(float((sb != sp)[inc].mean()), 5) if inc.any() else None)
    # examples of a disagreement: distance short of the item
    dis = np.nonzero(sb != sp)[0][:10]
    report["item_sight"]["examples"] = [dict(eye=[round(float(x), 1) for x in o[k]], item=[round(float(x), 1) for x in items[I_[k]]],
                                             dist=round(float(dist[k]), 1), box_reach=round(float(box[k] * SEE), 1),
                                             point_reach=round(float(pt[k] * SEE), 1)) for k in dis]


def one(map_name):
    from tests.d30 import common as C
    C.setup()
    np = _np()
    import duel_env_ffa as E
    import ways_between as WB
    from game_base1_const import VIEW_H
    t0 = time.time()
    env = E.new_game(map_name, SEATS_MATCHES, 1)
    import tests.names.game as NG
    env.step(NG.null(env))
    field = WB.game_field(env)
    live = np.nonzero(~np.asarray(field.dead, bool))[0]
    eye = (np.asarray(field.nodes, np.float32)[live] + np.array([0, 0, VIEW_H], np.float32)).astype(np.float32)
    rng = np.random.default_rng(99)
    rep = dict(map=map_name, live_points=int(len(live)), sight_mask=env.sight)
    rep["self_check"] = self_check(env.w, eye, rng)
    dirs, cd = clear_distances(env.w, eye)
    rep["clear_distances"] = {}
    for mname, (box, pt) in cd.items():
        rep["clear_distances"][mname] = dict(ceiling=shares_signed(box[:, 0], pt[:, 0]),
                                             level=shares_signed(box[:, 1:].reshape(-1), pt[:, 1:].reshape(-1)),
                                             level_box_short_where_both_hit=level_short(box, pt))
    # the worst 20 ceilings, sight mask; and the W-095 pair (156.8 against 685.8) under any mask pairing
    box, pt = cd["sight"]
    worst = np.argsort(-(pt[:, 0] - box[:, 0]))[:20]
    rep["worst_ceilings_sight"] = [dict(point_index=int(live[k]), eye=[round(float(x), 2) for x in eye[k]], **explain_ceiling(env.w, eye[k], 1))
                                   for k in worst]
    boxp, ptp = cd["player"]
    worstp = np.argsort(-np.abs(ptp[:, 0] - boxp[:, 0]))[:20]
    rep["worst_ceilings_player"] = [dict(point_index=int(live[k]), eye=[round(float(x), 2) for x in eye[k]], **explain_ceiling(env.w, eye[k], None))
                                    for k in worstp]
    cand = []
    for a_name, a in (("box sight", box[:, 0]), ("box player", boxp[:, 0])):
        for b_name, b in (("point sight", pt[:, 0]), ("point player", ptp[:, 0])):
            hit = np.nonzero((np.abs(a - 156.8) < 0.6) & (np.abs(b - 685.8) < 0.6))[0]
            for k in hit:
                cand.append(dict(pair=a_name + " / " + b_name, point_index=int(live[k]), box=round(float(a[k]), 2), point=round(float(b[k]), 2)))
    rep["w095_pair_found"] = cand
    # causes over every ceiling that differs by more than 8 units
    causes = {}
    for mname, mask, (bx, px) in (("sight", 1, cd["sight"]), ("player", None, cd["player"])):
        c_ = {}
        for k in np.nonzero(np.abs(px[:, 0] - bx[:, 0]) > 8)[0]:
            c = explain_ceiling(env.w, eye[k], mask)["cause"]
            c_[c] = c_.get(c, 0) + 1
        causes[mname] = c_
    rep["ceiling_causes_gt8"] = causes
    t1 = time.time()
    inputs_probe(env, field, rng, -(-N_POSES // env.n), rep)
    rep["inputs_seconds"] = round(time.time() - t1, 1)
    item_probe(env, field, rng, N_POSES, rep)
    rep["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "sight_trace_{}.json".format(map_name)), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)


def main():
    from tests.d30 import common as C
    C.setup()
    t0 = time.time()
    procs = []
    for m in MAPS:
        lf = open(os.path.join(HERE, "sight_trace_{}.log".format(m)), "w", encoding="utf-8")
        procs.append((m, lf, subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "one", m], stdout=lf, stderr=subprocess.STDOUT,
                                              cwd=ROOT, creationflags=C.child_flags())))
    for m, lf, p in procs:
        p.wait()
        lf.close()
    out = {}
    for m in MAPS:
        fn = os.path.join(HERE, "sight_trace_{}.json".format(m))
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as fh:
                out[m] = json.load(fh)
    with open(os.path.join(HERE, "sight_trace.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("done in {:.0f} s; maps: {}".format(time.time() - t0, list(out)))


# ---------------------------------------------------------------- 4. where the box answers longer than the point
def box_longer(maps):
    """the downward floor rays of the floor and hazard inputs (96 and 224 units out at the origin's height, 1,200 down, the player's
    mask) at 8 random bearings round every live standing point: where the box ray is longer than the point by more than a unit, is
    either trace's start inside a brush (World.trace's startsolid)"""
    from tests.d30 import common as C
    C.setup()
    np = _np()
    import duel_env_ffa as E
    import ways_between as WB
    out = {}
    for mp in maps:
        env = E.new_game(mp, 1, 1)
        f = WB.game_field(env)
        nodes = np.asarray(f.nodes, np.float32)[~np.asarray(f.dead, bool)]
        rng = np.random.default_rng(1)
        ang = rng.uniform(0, 2 * np.pi, (len(nodes), 8))
        r = rng.choice([96.0, 224.0], (len(nodes), 8))
        st = np.concatenate([nodes[:, None, :2] + np.stack([np.cos(ang), np.sin(ang)], 2) * r[..., None],
                             np.repeat(nodes[:, None, 2:3], 8, 1)], 2).reshape(-1, 3).astype(np.float32)
        down = np.array([[0, 0, -1.0]], np.float32)
        b = env.w.rays(st, down, 1200.0)[:, 0] * 1200
        p = point_rays(env.w, st, down, 1200.0)[:, 0] * 1200
        lo, hi = np.full(3, -1, np.float32), np.full(3, 1, np.float32)
        cls = {}
        for k in np.nonzero(b - p > 1)[0]:
            e = (st[k] + np.float32(1200) * down[0]).astype(np.float32)
            tp = env.w.trace(st[k], e, mask=None)
            tb = env.w.trace(st[k], e, lo, hi, mask=None)
            key = "point {} / box {}".format("starts in solid" if tp["startsolid"] else "starts clear",
                                             "starts in solid" if tb["startsolid"] else "starts clear")
            cls[key] = cls.get(key, 0) + 1
        out[mp] = dict(rays=int(len(b)), box_longer_gt1=int((b - p > 1).sum()), point_longer_gt8=int((p - b > 8).sum()), causes=cls)
        print(mp, out[mp], flush=True)
    with open(os.path.join(HERE, "sight_trace_box_longer.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        one(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "boxlonger":
        box_longer(MAPS)
    else:
        main()
