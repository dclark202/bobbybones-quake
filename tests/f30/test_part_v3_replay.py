"""(3.0f, stage S4a; CLAUDE.md rule 20, "new parts at zero = identical"; BUILD.md S4's proof) 3.0d's end converted to a 3.0f-shaped
network (teacher/side30f.py convert_30f: the side part, the version-3 block with the chooser, the reading layers and the click trigger,
every new weight at zero, the click trigger an exact copy; the side tables on) plays as 3.0d's end plays today, through the checks' player
(checks/arena.py, checks/torch_seats.py), apart from the click trigger's forced-off frames (card 3c). Feeds the decision: may stage S6 make
3.0f's start save this way, the start check expecting 3.0d's play but for the forced-off frames?

    python -m tests.f30.test_part_v3_replay [--maps bloodrun,campgrounds] [--frames 2000] [--games 4] [--seed 731] [--work <folder>]
        [--save <a 3.0f-shaped save to play in place of the one converted here>]

3.0d's end is data/runs/start_30e_from_30d/control_30d_end.pt (list 30e, its part version 1); the converted save is written into the work
folder (outside git). Three games a map, each in a process of its own (below normal, no window), each save against itself:
  A   3.0d's end alone, as it plays today;
  B0  the converted save alone, with the forcing off: a test-only stand-in for the draw's readiness (draw30._ready, which asks
      game_weapons.fire_ready) that says "ready" on every frame (it lives here, not in the code: rule 7). Every frame equal to A's: the actions drawn, every input group, the pay, the done flags, each
      side's final scores (the logits after every add, the draw's) and fast memory after the frame, all to the bit;
  L   lockstep: 3.0d's end drives the game (its actions are stepped) and the converted save, forcing on, is stepped on the same frames
      beside it with its own streams seeded alike (its step first, then 3.0d's, whose writes to the game are the last). L's driving game
      equals A's on every frame (the lockstep disturbs nothing); on every frame and seat the converted save's memory equals 3.0d's to the
      bit; its scores equal 3.0d's to the bit except the fire output's two on a forced-off seat-frame (fire_mask False); its actions equal
      3.0d's except the fire on forced-off seat-frames, where 3.0d's drew "fire". The forced-off seat-frames are counted, by weapon, and
      those where the forcing changed the fire."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SAVE_30D = os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt")
WEAPONS = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")


def _digest_mod():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_digest", os.path.join(ROOT, "tests", "replay", "common.py"))
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    return D


def child(mode, save, other, map_name, seed, frames, games, out_path):
    """one game in this tree. mode A or B0: `save` against itself (B0: fire_ready stood in by "always ready"); mode L: `save` (3.0d's end)
    drives, `other` (the converted save) stepped beside it"""
    sys.path.insert(0, os.path.join(ROOT, "game"))
    sys.dont_write_bytecode = True
    D = _digest_mod()
    import numpy as np
    import torch
    from checks.run import lower_priority, build_jobs
    lower_priority()
    gs = os.path.join(ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=map_name, games=2, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="v3replay_job_"))
    job = {k: v for k, v in jobs[0].items() if k != "_out"}
    job["settings"], job["games"] = gs, int(games)
    import checks.torch_seats as TS
    import checks.d30_readouts as R
    from teacher.train import draw30
    out = dict(mode=mode, frames=[], lock=None)
    last_draw = {}
    real_frame = draw30.frame

    def frame_spy(*a, **k):
        o = real_frame(*a, **k)
        last_draw["out"] = o
        return o
    draw30.frame = frame_spy
    if mode == "B0":                                         # (the test-only stand-in for game_weapons.fire_ready: the forcing off)
        draw30._ready = lambda fingers, wpn: np.ones(len(wpn), bool)

    def bits(a):
        a = np.ascontiguousarray(np.asarray(a))
        iv = {np.dtype(np.float32): np.int32, np.dtype(np.float64): np.int64, np.dtype(np.float16): np.int16}.get(a.dtype)
        return a.view(iv) if iv is not None else a

    class Stop(Exception):
        pass
    nets = {}
    lock = dict(seat_frames=0, forced=0, forced_changed=0, forced_by_weapon=[0] * 9, click_frames=0, click_by_weapon=[0] * 9,
                logits_bad=0, logits_bad_forced=0, memory_bad=0, act_bad=0, kind_bad=0)

    class Dig:
        def __init__(self, E_, env, side):
            orig = env.step

            def step(a):
                o, r, d, info = orig(a)
                out["frames"].append(dict(act=D.digest(a), obs={g: D.digest(v) for g, v in o.items()}, pay=D.digest(r), done=D.digest(d),
                                          net=dict(nets)))
                if len(out["frames"]) >= frames:
                    raise Stop()
                return o, r, d, info
            env.step = step

        def frame(self, env, drv, o_, kf):
            nets.clear()
            for i, (_, side, _) in enumerate(drv.sides):
                nets["logits {}".format(i)] = D.digest(bits(drv.last[i]["logits"]))
                nets["memory {}".format(i)] = D.digest(bits(side.h.detach().cpu().numpy()))

        def after(self, env, events):
            pass

        def result(self):
            return {}
    R.Watch = Dig

    if mode == "L":
        RealSeats, RealSide = TS.TorchSeats, TS.TorchSide

        class Lockstep(RealSeats):
            """3.0d's end's driver (this object) with the converted save's beside it (self.b): its frame first, then 3.0d's"""

            def __init__(self, sides, mapname, device="cpu"):
                super().__init__(sides, mapname, device)
                self.b = RealSeats([(s, RealSide(other, p.seed, device=device), sd) for s, p, sd in sides], mapname, device)

            def start(self, env):
                env.set_seat_values(np.arange(env.n), {"SIDE_TABLES": True})   # (the converted save reads them; 3.0d's reads none)
                self.b.start(env)
                super().start(env)

            def frame(self, env, groups, clock=None, done=None, died=None):
                import teacher.btoken as BT
                import teacher.fight22 as F22
                import teacher.head2 as H2
                rec = dict(legs=[], kf=[], pose=[])          # 3.0d's frame first, what it reads of the game recorded
                real = (env.legs_prep, H2.np_kf_end, BT.pose_from_env, F22.reader_fx, env.brain_in)

                def legs_rec():
                    rec["legs"].append(real[0]())
                    return rec["legs"][-1]

                def kf_rec(e_):
                    rec["kf"].append(real[1](e_))
                    return rec["kf"][-1]

                def pose_rec(e_, mp_=None):
                    rec["pose"].append(real[2](e_, mp_))
                    return rec["pose"][-1]
                env.legs_prep, H2.np_kf_end, BT.pose_from_env = legs_rec, kf_rec, pose_rec
                try:
                    a = super().frame(env, groups, clock=clock, done=done, died=died)
                finally:
                    env.legs_prep, H2.np_kf_end, BT.pose_from_env = real[0], real[1], real[2]
                keep = (env.fg_score, env.legs_lg)           # then the converted save's on the same numbers, the game left as 3.0d's
                it = {k: iter(v) for k, v in rec.items()}    # frame left it (nothing it reads is asked of the game again; its writes
                env.legs_prep = lambda: next(it["legs"])     # to the game undone)
                H2.np_kf_end = lambda e_: next(it["kf"])
                BT.pose_from_env = lambda e_, mp_=None: next(it["pose"])
                F22.reader_fx = lambda e_: None
                env.brain_in = lambda ans_: None
                try:
                    self.b.frame(env, groups, clock=None, done=done, died=died)
                finally:
                    env.legs_prep, H2.np_kf_end, BT.pose_from_env, F22.reader_fx, env.brain_in = real
                    env.fg_score, env.legs_lg = keep
                ob = last_draw["out"]
                fm = ob["fire_mask"].cpu().numpy()
                fk = ob["fire_kind"].cpu().numpy()
                wp = np.asarray(ob["wpn"])
                for i, (seats, pol, _) in enumerate(self.sides):
                    la, lb = bits(self.last[i]["logits"]), bits(self.b.last[i]["logits"])
                    aa, ab = self.last[i]["out"], self.b.last[i]["out"]
                    forced = ~fm[seats]
                    ok = ~forced
                    lock["seat_frames"] += len(seats)
                    lock["forced"] += int(forced.sum())
                    for w in range(9):
                        lock["forced_by_weapon"][w] += int((forced & (wp[seats] == w)).sum())
                        lock["click_by_weapon"][w] += int(((fk[seats] == 1) & (wp[seats] == w)).sum())
                    lock["click_frames"] += int((fk[seats] == 1).sum())
                    lock["kind_bad"] += int(((fk[seats] == 1) != np.isin(wp[seats], (0, 1, 4, 5))).sum())
                    lock["logits_bad"] += int((la[ok] != lb[ok]).any(-1).sum())
                    keep = np.r_[0:105, 107:145]
                    lock["logits_bad_forced"] += int((la[forced][:, keep] != lb[forced][:, keep]).any(-1).sum())
                    lock["memory_bad"] += int((bits(pol.h.cpu().numpy()) != bits(self.b.sides[i][1].h.cpu().numpy())).any(-1).sum())
                    cols = np.r_[0:5, 6:aa.shape[1]]
                    lock["act_bad"] += int((aa[ok] != ab[ok]).any(-1).sum() + (aa[forced][:, cols] != ab[forced][:, cols]).any(-1).sum())
                    lock["forced_changed"] += int((aa[forced][:, 5] != ab[forced][:, 5]).sum())
                    lock["act_fire_bad"] = lock.get("act_fire_bad", 0) + int((ab[forced][:, 5] != 0).sum())
                return a
        TS.TorchSeats = Lockstep
    from checks import arena
    try:
        arena.play(job)
    except Stop:
        pass
    out["lock"] = lock if mode == "L" else None
    with open(out_path, "w") as fh:
        json.dump(out, fh)


def compare(A, B, nets=True):
    n = min(len(A["frames"]), len(B["frames"]))
    first = {}
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        keys = [k for k in ("act", "pay", "done") if a[k] != b[k]]
        keys += ["inputs " + g for g in set(a["obs"]) | set(b["obs"]) if a["obs"].get(g) != b["obs"].get(g)]
        if nets:
            keys += [k for k in set(a["net"]) | set(b["net"]) if a["net"].get(k) != b["net"].get(k)]
        for k in keys:
            first.setdefault(k, [t, 0])[1] += 1
    return n, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="bloodrun,campgrounds")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--seed", type=int, default=731)
    ap.add_argument("--work", default=None)
    ap.add_argument("--save", default=None)                  # (S1b) a 3.0f-shaped save to play in place of the one converted here
    ap.add_argument("--child", nargs=8, default=None)
    o = ap.parse_args()
    if o.child:
        mode, save, other, mp, seed, frames, games, out = o.child
        return child(mode, save, other, mp, int(seed), int(frames), int(games), out)
    main_root = C.setup()
    import torch
    from teacher import side30f
    work = o.work or tempfile.mkdtemp(prefix="v3replay_")
    os.makedirs(work, exist_ok=True)
    src = os.path.join(main_root, SAVE_30D)
    conv = os.path.join(work, "start_30f_test.pt")
    ck = torch.load(src, weights_only=False, map_location="cpu")
    if o.save:                                               # (S1b: e.g. a save made before his own facts, tests/f30/test_town.py)
        torch.save(torch.load(o.save, weights_only=False, map_location="cpu"), conv)
    else:
        from teacher.train.make_start_30f import f30_shape   # (S6: a 3.0f network holds the brain's new readouts its seat runner fills from)
        torch.save(f30_shape(ck), conv)
    print("converted {} -> {}".format(src, conv), flush=True)
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    runs = []
    t0 = time.time()
    for mp in o.maps.split(","):
        for mode, save in (("A", src), ("B0", conv), ("L", src)):
            out = os.path.join(work, "v3_{}_{}.json".format(mp, mode))
            runs.append((mp, mode, out, subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--child", mode, save, conv, mp, str(o.seed), str(o.frames), str(o.games), out],
                cwd=ROOT, creationflags=C.child_flags(), stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, env=env_)))
    for r in runs:
        r[3].wait()
    print("games played ({:.0f} s): exits {}; work folder {}".format(time.time() - t0, [r[3].returncode for r in runs], work), flush=True)
    for mp in o.maps.split(","):
        paths = {r[1]: r[2] for r in runs if r[0] == mp}
        if not all(os.path.exists(p) for p in paths.values()):
            C.check(False, "{}: a game did not finish (logs: {})".format(mp, [p + ".log" for p in paths.values()]))
            continue
        A, B0, L = (json.load(open(paths[k])) for k in ("A", "B0", "L"))
        n, first = compare(A, B0)
        C.check(n >= o.frames and not first, "{}: the converted save with the forcing off against 3.0d's end, {} frames of {} matches: every "
                "action, input group, pay, done flag, both sides' final scores and memory to the bit; differences (name: first frame, frames): "
                "{}".format(mp, n, o.games, first or "none"))
        n, first = compare(A, L, nets=True)
        C.check(n >= o.frames and not first, "{}: the lockstep's driving game (3.0d's end) against 3.0d's end alone, {} frames: equal on every "
                "frame (the converted save stepped beside it disturbs nothing); differences: {}".format(mp, n, first or "none"))
        lk = L["lock"]
        C.check(lk["memory_bad"] == 0 and lk["logits_bad"] == 0 and lk["logits_bad_forced"] == 0 and lk["act_bad"] == 0
                and lk["kind_bad"] == 0 and lk.get("act_fire_bad", 0) == 0,
                "{}: lockstep, {} seat-frames: the converted save's memory equal to 3.0d's on every one (bad {}); its 145 scores equal on every "
                "seat-frame not forced off (bad {}), and on the {} forced-off ones every score but the fire output's two (bad {}); its actions "
                "equal but the fire on forced-off seat-frames (bad {}), the fire there never drawn (bad {}); click kind by weapon (bad {})".format(
                    mp, lk["seat_frames"], lk["memory_bad"], lk["logits_bad"], lk["forced"], lk["logits_bad_forced"], lk["act_bad"],
                    lk.get("act_fire_bad", 0), lk["kind_bad"]))
        print("{}: click-weapon seat-frames {} ({}), forced off {} ({} of {} seat-frames, {:.2%}); 3.0d's end drew 'fire' on {} of the forced-off "
              "ones (the frames the forcing changed)".format(
                  mp, lk["click_frames"], dict(zip(WEAPONS, lk["click_by_weapon"])), dict(zip(WEAPONS, lk["forced_by_weapon"])),
                  lk["forced"], lk["seat_frames"], lk["forced"] / max(1, lk["seat_frames"]), lk["forced_changed"]), flush=True)
    C.finish()


if __name__ == "__main__":
    main()
