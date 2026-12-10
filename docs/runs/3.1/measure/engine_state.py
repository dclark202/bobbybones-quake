"""W-103 (BACKLOG B-17): the engine's traces change after a number of maps loaded in one process. The reproduction, the proof of
which answer is right against the map's geometry, and the proof of the fix.

    python docs/runs/3.1/measure/engine_state.py [--old data/game/qsim.dll] [--fixed data/game/qsim_fix_b17.dll]
                                                 [--diag <a build of the old source with qsim_diag_cvars>] [--work <folder>]
                                                 [--procs 4] [--big 100000] [--small 20000]

What is traced (the same for every library and every process): per map, segments drawn from a seeded stream of that map's name
(starts uniform in the map's bounds and kept only where the engine names a cluster: inside the playable map; each end the start plus
a uniform direction times 16 to 3000 units). Each segment is traced four ways through game/qsim.py's World, as the game makes it
(World(bsp) then add_solids(), game/game_setup_arena.py _setup_engine): a point with mask SOLID and with the player's mask (lines), the
player's box (-15 -15 -24, 15 15 32) with mask SOLID and with the player's mask (trace: fraction, end, normal, startsolid,
allsolid). Plus the contents and the cluster of every start. The small set (--small segments) is the reproduction's; the big set
(--big segments) the equality proof's.

A child process (hidden, below-normal priority, the library named by QLBOT2_QSIM in its environment only) loads a list of maps in
order and traces after the loads from --trace-from on; every result array is written to the work folder and compared, byte for
byte, with the same map's arrays from a fresh process (one load). Parts:

  A  the old library: toxicity loaded 12 times, traced after every load; again traced from load 5 on only; the ten maps cycled
     twice (20 loads), traced after every load. The first load whose traces differ from a fresh process, per run.
  B  the old library under the diagnostic build (when --diag is given): which slot of the engine's settings table cm_noAreas,
     cm_noCurves and cm_playerCurveClip point at after each load, and their values. The diagnostic build (W-103, kept outside the
     repository) is game/engine as it was before W-103, built with game/engine/build.bat into a scratch folder, with this appended to
     sim_api.c:
         extern cvar_t *cm_noAreas, *cm_playerCurveClip;
         API void qsim_diag_cvars(int *out) {
             out[0] = ncvars;
             out[1] = (int)(cm_noAreas - cvars);         out[2] = cm_noAreas->integer;
             out[3] = (int)(cm_noCurves - cvars);        out[4] = cm_noCurves->integer;
             out[5] = (int)(cm_playerCurveClip - cvars); out[6] = cm_playerCurveClip->integer;
         }
  C  which answer is right: toxicity's point traces (mask SOLID) that differ between a fresh process and the 12-load run's last load,
     against the map's curved surfaces (the BSP's patch surfaces, evaluated as the biquadratic Bezier patches they are, 16 x 16
     quads a 3 x 3 block, mask: the shader's contents). For each such segment: where it first crosses a solid curved surface, where the
     fresh trace stops, where the late trace stops.
  D  the fixed library: the three runs of A, bit-equal to a fresh process at every load.
  E  the fixed library in a fresh process against the old library in a fresh process, the big set on three maps.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
MAPS = ("aerowalk", "battleforged", "bloodrun", "campgrounds", "cure", "furiousheights", "hektik", "lostworld", "sinister", "toxicity")
EQUAL_MAPS = ("toxicity", "furiousheights", "cure")        # (toxicity, where B-17 was found, and the two maps with the most solid
#                                                             curved surfaces among the ten: 548 and 366; part C prints the counts)
SOLID, PLAYERSOLID = 1, 1 | 0x10000 | 0x2000000              # MASK_SOLID, MASK_PLAYERSOLID (game/engine/q3/bg_public.h)
BOX_MINS = np.array([-15, -15, -24], np.float32)
BOX_MAXS = np.array([15, 15, 32], np.float32)
KINDS = ("point_solid", "point_player", "box_solid", "box_player", "contents", "cluster")


def setup_paths():
    for p in (ROOT, os.path.join(ROOT, "game")):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.dont_write_bytecode = True


def bsp_path(name):
    setup_paths()
    import paths
    return os.path.join(paths.REPO, "data", "maps", name + ".bsp")


# ------------------------------------------------------------------ the traces (child)
def segments(w, name, which, count):
    """count segments of map `name`: starts inside the playable map, from a stream seeded by the map's name and the set"""
    rng = np.random.default_rng([zlib.crc32(name.encode()), 1 if which == "big" else 0])
    lo, hi = (np.asarray(v, np.float64) for v in w.bounds())
    starts = []
    have = 0
    while have < count:
        p = rng.uniform(lo, hi, (4 * count, 3)).astype(np.float32)
        keep = np.array([w.cluster(q) >= 0 for q in p])
        starts.append(p[keep])
        have += int(keep.sum())
    a = np.concatenate(starts)[:count]
    d = rng.normal(size=(count, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    b = (a + d * rng.uniform(16.0, 3000.0, (count, 1))).astype(np.float32)
    return a, b


def trace_all(w, a, b):
    out = dict(start=a, end=b)
    out["point_solid"] = w.lines(a, b, mask=SOLID)
    out["point_player"] = w.lines(a, b, mask=PLAYERSOLID)
    for key, mask in (("box_solid", SOLID), ("box_player", PLAYERSOLID)):
        r = np.zeros((len(a), 9), np.float32)
        tr = w.fast["qsim_trace_m"]
        for i in range(len(a)):
            ai, bi, ri = a[i], b[i], r[i]
            tr(ai.ctypes.data, bi.ctypes.data, BOX_MINS.ctypes.data, BOX_MAXS.ctypes.data, mask, ri.ctypes.data)
        out[key] = r
    out["contents"] = w.contents_n(a)
    out["cluster"] = np.array([w.cluster(q) for q in a], np.int32)
    return out


def child(args):
    setup_paths()
    import ctypes
    import qsim
    loads = args.loads.split(",")
    rows = []
    for k, name in enumerate(loads, 1):
        w = qsim.World(bsp_path(name), n=2)
        w.add_solids()
        row = dict(load=k, map=name)
        if hasattr(w.lib, "qsim_diag_cvars"):
            d = (ctypes.c_int * 7)()
            w.lib.qsim_diag_cvars(d)
            row["slots_used"], row["noAreas"], row["noCurves"], row["playerCurveClip"] = d[0], (d[1], d[2]), (d[3], d[4]), (d[5], d[6])
        if k >= args.trace_from:
            a, b = segments(w, name, args.set, args.count)
            out = trace_all(w, a, b)
            f = os.path.join(args.out, "{}_{:02d}_{}.npz".format(args.tag, k, name))
            np.savez(f, **out)
            row["file"] = f
        rows.append(row)
        del w
    print(json.dumps(rows), flush=True)


# ------------------------------------------------------------------ the parent
def run_children(jobs, procs, log):
    """jobs: dicts(tag, lib, loads, trace_from, set, count) -> {tag: rows}; at most `procs` children at once"""
    env0 = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    env0.setdefault("QLBOT2_DATA", os.path.join(ROOT, "data", "game"))
    pending, running, done = list(jobs), [], {}
    while pending or running:
        while pending and len(running) < procs:
            j = pending.pop(0)
            env = dict(env0, QLBOT2_QSIM=j["lib"])
            cmd = [sys.executable, os.path.abspath(__file__), "--child", "--tag", j["tag"], "--loads", ",".join(j["loads"]),
                   "--trace-from", str(j["trace_from"]), "--set", j["set"], "--count", str(j["count"]), "--out", j["out"]]
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 creationflags=(NO_WINDOW | BELOW_NORMAL) if os.name == "nt" else 0)
            running.append((j, p))
        time.sleep(0.5)
        for j, p in list(running):
            if p.poll() is not None:
                so, se = p.communicate()
                if p.returncode != 0:
                    raise RuntimeError("child {} failed:\n{}".format(j["tag"], se[-3000:]))
                done[j["tag"]] = json.loads(so.strip().splitlines()[-1])
                running.remove((j, p))
    return done


def diff_counts(f_ref, f):
    """per kind: how many of the segments' results differ in their bytes"""
    r, x = np.load(f_ref), np.load(f)
    assert r["start"].tobytes() == x["start"].tobytes() and r["end"].tobytes() == x["end"].tobytes()
    out = {}
    for k in KINDS:
        u, v = r[k], x[k]
        if u.ndim == 1:
            out[k] = int((u.view(np.uint8).reshape(len(u), -1) != v.view(np.uint8).reshape(len(v), -1)).any(1).sum())
        else:
            out[k] = int((u.view(np.uint8).reshape(len(u), -1) != v.view(np.uint8).reshape(len(v), -1)).any(1).sum())
    return out


def report_sequence(log, title, rows, fresh):
    log("  " + title)
    first = None
    for row in rows:
        if "file" not in row:
            log("    load {:2d} {:15s} (not traced)".format(row["load"], row["map"]))
            continue
        d = diff_counts(fresh[row["map"]], row["file"])
        bad = sum(d.values())
        if bad and first is None:
            first = row["load"]
        log("    load {:2d} {:15s} {}  {}".format(row["load"], row["map"], "DIFFERENT" if bad else "equal    ",
                                                   " ".join("{}={}".format(k, d[k]) for k in KINDS)))
    log("    first load that differs from a fresh process: {}".format(first if first is not None else "none"))
    return first


# ------------------------------------------------------------------ the map's curved surfaces (part C)
def bsp_patches(path):
    """the BSP's patch surfaces: [(contents, control points (h, w, 3), their normals (h, w, 3))]"""
    with open(path, "rb") as fh:
        data = fh.read()
    ident, version = struct.unpack_from("<4si", data, 0)
    lumps = [struct.unpack_from("<ii", data, 8 + 8 * i) for i in range(17)]
    so, sl = lumps[1]
    shaders = [struct.unpack_from("<64sii", data, so + 72 * i) for i in range(sl // 72)]
    vo, vl = lumps[10]
    verts = np.frombuffer(data[vo:vo + vl], np.uint8).reshape(-1, 44)
    xyz = verts[:, :12].copy().view(np.float32).reshape(-1, 3)
    nrm = verts[:, 28:40].copy().view(np.float32).reshape(-1, 3)        # (the drawn surface's normal: the side it faces)
    fo, fl = lumps[13]
    out = []
    for i in range(fl // 104):
        s = struct.unpack_from("<12i12f2i", data, fo + 104 * i)
        shader, stype, first, nverts, pw, ph = s[0], s[2], s[3], s[4], s[24], s[25]
        if stype != 2:
            continue
        out.append((shaders[shader][2], xyz[first:first + pw * ph].reshape(ph, pw, 3).astype(np.float64),
                    nrm[first:first + pw * ph].reshape(ph, pw, 3).astype(np.float64)))
    return out


def patch_triangles(patches, mask, steps=16):
    """the solid curved surfaces as triangles and the side each faces: each 3 x 3 block of control points a biquadratic Bezier
    patch, steps x steps quads; a triangle's facing is the mean of its corners' normals, interpolated as the points are"""
    t = np.linspace(0.0, 1.0, steps + 1)
    basis = np.stack([(1 - t) ** 2, 2 * t * (1 - t), t ** 2], 1)          # (steps+1, 3)
    tris, faces = [], []
    for contents, cp, cn in patches:
        if not contents & mask:
            continue
        h, w = cp.shape[:2]
        for i in range(0, h - 1, 2):
            for j in range(0, w - 1, 2):
                c = cp[i:i + 3, j:j + 3]                                    # (3, 3, 3)
                g = np.einsum("ua,vb,abk->uvk", basis, basis, c)           # (steps+1, steps+1, 3)
                n = np.einsum("ua,vb,abk->uvk", basis, basis, cn[i:i + 3, j:j + 3])
                p00, p01, p10, p11 = g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]
                n00, n01, n10, n11 = n[:-1, :-1], n[:-1, 1:], n[1:, :-1], n[1:, 1:]
                tris.append(np.stack([p00, p01, p11], -2).reshape(-1, 3, 3))
                tris.append(np.stack([p00, p11, p10], -2).reshape(-1, 3, 3))
                faces.append(((n00 + n01 + n11) / 3).reshape(-1, 3))
                faces.append(((n00 + n11 + n10) / 3).reshape(-1, 3))
    if not tris:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    return np.concatenate(tris), np.concatenate(faces)


def first_crossing(a, b, tris_faces, front=True):
    """per segment, the fraction along a -> b where it first crosses one of the triangles (inf where none): Moller-Trumbore.
    front: only crossings from the side the surface faces (the engine's curved surfaces stop a trace only from the front:
    cm_patch.c CM_TracePointThroughPatchCollide's frontFacing, CM_TraceThroughPatchCollide's "never clip against the back side")"""
    tris, faces = tris_faces
    out = np.full(len(a), np.inf)
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    tlo, thi = tris.min(1), tris.max(1)
    for s in range(len(a)):
        o, d = a[s], b[s] - a[s]
        slo, shi = np.minimum(a[s], b[s]) - 1, np.maximum(a[s], b[s]) + 1
        near = np.all((thi >= slo) & (tlo <= shi), 1)
        if not near.any():
            continue
        V0, E1, E2, FN = v0[near], e1[near], e2[near], faces[near]
        pv = np.cross(d, E2)
        det = np.einsum("ij,ij->i", E1, pv)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - V0
        u = np.einsum("ij,ij->i", tv, pv) * inv
        qv = np.cross(tv, E1)
        v = (qv @ d) * inv
        tt = np.einsum("ij,ij->i", E2, qv) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (tt >= 0) & (tt <= 1)
        if front:
            hit &= FN @ d < 0
        if hit.any():
            out[s] = tt[hit].min()
    return out


def part_c(log, fresh_file, late_file, bsp):
    r, x = np.load(fresh_file), np.load(late_file)
    a, b = r["start"].astype(np.float64), r["end"].astype(np.float64)
    fr, fl = r["point_solid"], x["point_solid"]
    diff = np.nonzero(fr.view(np.uint32) != fl.view(np.uint32))[0]
    length = np.linalg.norm(b - a, axis=1)
    patches = bsp_patches(bsp)
    solid = [p for p in patches if p[0] & SOLID]
    log("  the map's patch surfaces: {} ({} with solid contents)".format(len(patches), len(solid)))
    tris = patch_triangles(patches, SOLID)
    log("  point traces, mask SOLID: {} of {} differ between a fresh process and the late load".format(len(diff), len(fr)))
    if not len(diff):
        return
    longer = int((fl[diff] > fr[diff]).sum())
    shorter = int((fl[diff] < fr[diff]).sum())
    log("    the late trace goes further than the fresh one: {}; stops earlier: {}".format(longer, shorter))
    same = np.nonzero(fr.view(np.uint32) == fl.view(np.uint32))[0]
    pick = np.random.default_rng(7).choice(same, size=min(3000, len(same)), replace=False)
    for front, title in ((True, "crossings from the side the surface faces (the engine's rule)"),
                         (False, "crossings from either side (for comparison)")):
        log("    " + title)
        cross = first_crossing(a[diff], b[diff], tris, front)
        has = np.isfinite(cross)
        log("      the segment crosses a solid curved surface: {} of {}".format(int(has.sum()), len(diff)))
        dz = (fr[diff] - cross) * length[diff]                           # where the fresh trace stops, less the first crossing
        beyond = (fl[diff] - cross) * length[diff]                       # where the late trace stops, less the first crossing
        if has.any():
            q = np.abs(dz[has])
            log("      |fresh stop - first crossing| in units: median {:.2f}, 95th percentile {:.2f}, max {:.2f}; within 16 units "
                "(the engine's patch grid is within 16 units of the curve, cm_patch.h SUBDIVIDE_DISTANCE): {} of {}".format(
                    float(np.median(q)), float(np.percentile(q, 95)), float(q.max()), int((q <= 16).sum()), int(has.sum())))
            log("      late stop past the first crossing by more than 16 units: {} of {} (median {:.1f} units past it)".format(
                int((beyond[has] > 16).sum()), int(has.sum()), float(np.median(beyond[has]))))
        # the contrary check: of the traces equal in both processes that cross a curved surface, how many the fresh trace passes
        c2 = first_crossing(a[pick], b[pick], tris, front)
        h2 = np.isfinite(c2)
        through = int(((fr[pick][h2] - c2[h2]) * length[pick][h2] > 16).sum())
        log("      control, {} traces equal in both: {} cross a solid curved surface; the trace goes more than 16 units past the "
            "crossing in {}".format(len(pick), int(h2.sum()), through))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--loads")
    ap.add_argument("--trace-from", type=int, default=1)
    ap.add_argument("--set", default="small")
    ap.add_argument("--count", type=int)
    ap.add_argument("--out")
    ap.add_argument("--old", default=os.path.join(ROOT, "data", "game", "qsim.dll"))
    ap.add_argument("--fixed", default=os.path.join(ROOT, "data", "game", "qsim_fix_b17.dll"))
    ap.add_argument("--diag")
    ap.add_argument("--work")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--big", type=int, default=100000)
    ap.add_argument("--small", type=int, default=20000)
    ap.add_argument("--log", default=os.path.join(HERE, "engine_state.log"))
    args = ap.parse_args()
    if args.child:
        return child(args)
    if os.name == "nt":
        import ctypes
        k32 = ctypes.WinDLL("kernel32")
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL)
    work = args.work or tempfile.mkdtemp(prefix="engine_state_")
    os.makedirs(work, exist_ok=True)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    log("W-103 engine_state.py  {}".format(time.strftime("%Y-%m-%d %H:%M")))
    def shown(path):                                         # (the log names files in the repository by their place in it, no home folder)
        if not path:
            return None
        rel = os.path.relpath(os.path.abspath(path), ROOT)
        return rel.replace(os.sep, "/") if not rel.startswith("..") else "(outside the repository) " + os.path.basename(path)

    log("old library {}  fixed library {}  diagnostic {}".format(shown(args.old), shown(args.fixed), shown(args.diag)))
    log("segments: small set {} a map, big set {} a map; each traced four ways (point/box x SOLID/player mask) plus contents "
        "and cluster of the start; the result arrays in a work folder {}".format(args.small, args.big, shown(work)))
    tox12 = ["toxicity"] * 12
    cycle = list(MAPS) * 2

    def J(tag, lib, loads, trace_from=1, which="small"):
        return dict(tag=tag, lib=lib, loads=loads, trace_from=trace_from, set=which,
                    count=args.small if which == "small" else args.big, out=work)

    jobs = []
    for lib, L in (("old", args.old), ("fix", args.fixed)):
        jobs += [J("{}_fresh_{}".format(lib, m), L, [m]) for m in MAPS]
        jobs += [J("{}_tox12".format(lib), L, tox12), J("{}_tox12_from5".format(lib), L, tox12, 5), J("{}_cycle".format(lib), L, cycle)]
        jobs += [J("{}_bigfresh_{}".format(lib, m), L, [m], 1, "big") for m in EQUAL_MAPS]
    if args.diag:
        jobs += [J("diag_tox12", args.diag, tox12), J("diag_tox12_from5", args.diag, tox12, 5)]
    res = run_children(jobs, args.procs, log)
    fresh = {lib: {m: res["{}_fresh_{}".format(lib, m)][0]["file"] for m in MAPS} for lib in ("old", "fix")}

    log("")
    log("A. the old library, each load's traces against a fresh process's (counts: segments whose result differs, of {})".format(args.small))
    fa = report_sequence(log, "toxicity loaded 12 times, traced after every load", res["old_tox12"], fresh["old"])
    fb = report_sequence(log, "toxicity loaded 12 times, traced from load 5 on", res["old_tox12_from5"], fresh["old"])
    fc = report_sequence(log, "the ten maps cycled twice, traced after every load", res["old_cycle"], fresh["old"])

    if args.diag:
        log("")
        log("B. the diagnostic build of the old source: the slot of the 16-slot table each map setting points at, (slot, value)")
        for tag in ("diag_tox12", "diag_tox12_from5"):
            log("  " + tag)
            for row in res[tag]:
                log("    load {:2d} slots handed out {:2d}  cm_noAreas {}  cm_noCurves {}  cm_playerCurveClip {}{}".format(
                    row["load"], row["slots_used"], tuple(row["noAreas"]), tuple(row["noCurves"]), tuple(row["playerCurveClip"]),
                    "" if "file" in row else "  (not traced)"))

    log("")
    log("C. which answer is right: toxicity, the fresh process against load 12 of the 12-load run (old library)")
    part_c(log, fresh["old"]["toxicity"], res["old_tox12"][-1]["file"], bsp_path("toxicity"))
    log("  solid curved surfaces a map (to choose the three maps of E):")
    for m in MAPS:
        log("    {:15s} {}".format(m, sum(1 for p in bsp_patches(bsp_path(m)) if p[0] & SOLID)))

    log("")
    log("D. the fixed library, each load's traces against a fresh process's (of the fixed library)")
    ga = report_sequence(log, "toxicity loaded 12 times, traced after every load", res["fix_tox12"], fresh["fix"])
    gb = report_sequence(log, "toxicity loaded 12 times, traced from load 5 on", res["fix_tox12_from5"], fresh["fix"])
    gc = report_sequence(log, "the ten maps cycled twice, traced after every load", res["fix_cycle"], fresh["fix"])

    log("")
    log("E. fresh process: the fixed library against the old library")
    eq_small = {m: diff_counts(fresh["old"][m], fresh["fix"][m]) for m in MAPS}
    log("  small set, ten maps: segments differing in any of the six results: {}".format(
        {m: sum(d.values()) for m, d in eq_small.items()}))
    eq_big = {}
    for m in EQUAL_MAPS:
        d = diff_counts(res["old_bigfresh_" + m][0]["file"], res["fix_bigfresh_" + m][0]["file"])
        eq_big[m] = d
        log("  big set {:12s} {} segments x 4 traces: {}".format(m, args.big, " ".join("{}={}".format(k, d[k]) for k in KINDS)))
    ok = (fa is not None and fb is not None and fc is not None and ga is None and gb is None and gc is None
          and all(sum(d.values()) == 0 for d in eq_small.values()) and all(sum(d.values()) == 0 for d in eq_big.values()))
    log("")
    log("summary: old library first differing load: {} (traced every load), {} (traced from load 5), {} (ten maps cycled); "
        "fixed library: {}, {}, {}; fixed against old in a fresh process: {} differing results".format(
            fa, fb, fc, ga, gb, gc, sum(sum(d.values()) for d in list(eq_small.values()) + list(eq_big.values()))))
    log("verdict: {}  ({:.0f} s)".format("as expected" if ok else "NOT as expected", time.time() - t0))
    with open(args.log, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
