"""(ex_3.0_2; CLAUDE.md rules 8 and 9) The weapon rows' "where he appears" columns (B1 to B4 on the rail's and the rockets' rows) are
filled the same way by the checks' player (checks/torch_seats.py, which the server shares) and by the trainer (teacher/train/rollout30.py,
worker30.py): each driver hands the game the seat runner's next-appearance answer after the network's step (teacher/seat30f.py
next_answer; the game's brain_next_in), and the game's next frame holds the brain's direction as an error from his view then. Feeds the
decision: may the network read the B columns in training, in the checks and on the server alike?

    python -m tests.ex302.test_bfill_ex302 <tiny run file> [--frames 1500] [--map campgrounds]
                                          (docs/runs/ex_3.0_2/replay_small.toml; its folder made by teacher/train/start30.py)

The brain's next-appearance readout (teacher/ahead.py x30f, "next") of ex_3.0_2's start is the zero layer 3.0g-nc's start made (3.0d's
end never learnt it: its direction is 0, so B1 to B9 are unknown on every frame of the start until the brain's truth loss teaches it). So
that the columns are filled here, both parts put ex_3.0_1's learnt layer (data/exploiters/ex_3.0_1/policy.pt ahead.x30f, the same shape: 3.0d-
rr's 80 updates of it) into the start's network in memory; nothing is written.

1. The checks' player: a game of the run's start (its run file's; the even seats) against 3.0d's end (the odd ones) through TorchSeats, the save's own
   blocks. On every frame: the answer handed to the game equals the even side's seat runner's next_answer() to the bit (the odd side's
   seats: none, unknown: 3.0d's end has no side tables); after the game's step, on every even seat-frame where the B columns are known,
   B1 to B4 on the rail's and the rockets' rows equal the error columns of the handed answer's direction from his view after the step
   (worked out here from the answer, its tick's yaw and the game's yaw and pitch; to 1e-6); they are known only where he is alive, the
   enemy not noticed in his view (as his senses have it on the frame: the observe's Frame.visible, reaction-delayed), the answer known
   and given a direction, and on at least half of those seat-frames (the rest: alone, the side tables' own condition).
2. The trainer: one rollout of the tiny run (its own workers, league and start) on the CPU, the seat runner's answer recorded as the
   rollout hands it to the workers and the tables recorded as the network reads them (seat30f.tables, the workers' arrays): on every
   learner seat-frame where B is known, B1 to B4 equal the error columns of the answer handed on the frame before from his view on this
   frame (the yaw and pitch the rollout reads, float32 tables: to 1e-4).
3. (ex_3.0_3, the places game/splash_spot.py reads for a hidden enemy) In both drivers, on the frames the brain ticked with the enemy in his view: the brain's place
   for the enemy now, in the map's units, lies where the rail's aim error on his row points (within 8 degrees in the middle) and as far off as the row's distance says
   (within 150 units in the middle): the two drivers turn and place the answers alike, from the pose of the tick."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402

B4 = ("where he appears: aim error left-right, coarse", "where he appears: aim error left-right, fine",
      "where he appears: aim error up-down, coarse", "where he appears: aim error up-down, fine")


def want_cols(WR, ans, yaw_now, pitch_now):
    """(the rule, from the answer apart) [n, 4] the error columns of the answer's direction from his view (yaw, pitch degrees)"""
    import numpy as np
    ok, turn, pit, _ = WR.brain_next_errors(ans["d"], ans["yaw_tick"], yaw_now, pitch_now)
    return ok, np.stack([np.clip(turn / 30.0, -1, 1), np.clip(turn / 2.0, -1, 1), np.clip(pit / 15.0, -1, 1), np.clip(pit / 2.0, -1, 1)], 1)


EX301 = os.path.join("data", "exploiters", "ex_3.0_1", "policy.pt")


def learnt_next(net):
    """ex_3.0_1's learnt next-appearance readout (ahead.x30f) put into the network `net` in memory (the start's is the zero layer)"""
    import torch
    ck = torch.load(os.path.join(C.main_checkout(), EX301), weights_only=False, map_location="cpu")
    sd = ck["model"]
    with torch.no_grad():
        for k in ("weight", "bias"):
            p_ = getattr(net.ahead.x30f, k)
            p_.copy_(sd["ahead.x30f." + k].to(p_.device, p_.dtype))


def spy_places(seen):
    """the seat runner's answers recorded from now on, in this process: on each tick's frame, for the seats with the enemy's aim point known on the rail's row,
    (degrees between the brain's place now and that row's aim error, units between its distance and that row's) into the list `seen`"""
    import numpy as np
    import weapon_rows as WR
    from game_base3 import RG
    from teacher import seat30f
    cols = list(WR.COLUMNS)
    j_turn, j_dist, j_known = (cols.index(x) for x in ("aim error left-right, coarse", "the enemy's distance against the reach", "the aim point is known"))
    reach = float(WR.REACH[RG])
    na, tb = seat30f.SeatRunner.next_answer, seat30f.SeatRunner.tables

    def tables(self, A, yaw_now, pitch_now, *args, **kw):
        self.spy_row = (np.array(A["wrows"], np.float64)[:, RG], np.array(yaw_now, np.float64))
        return tb(self, A, yaw_now, pitch_now, *args, **kw)

    def next_answer(self):
        a = na(self)
        if self.ans is not None and self.age == 0:
            row, yaw = self.spy_row
            to = a["now"] - self.pos_tick
            turn = (np.degrees(np.arctan2(to[:, 1], to[:, 0])) - yaw + 180.0) % 360.0 - 180.0
            k = (row[:, j_known] > 0.5) & (np.abs(row[:, j_turn]) < 0.99)
            seen.extend(zip(np.abs(turn - row[:, j_turn] * 30.0)[k], np.abs(np.linalg.norm(to, axis=1) - row[:, j_dist] * reach)[k]))
        return a
    seat30f.SeatRunner.next_answer, seat30f.SeatRunner.tables = next_answer, tables


def places(seen, who):
    import numpy as np
    v = np.array(seen).reshape(-1, 2)
    m = np.median(v, 0) if len(v) else (999.0, 999.0)
    C.check(len(v) >= 20 and m[0] < 8.0 and m[1] < 150.0, "3. {}: the brain's place for an enemy in his view, on {} readings: {:.1f} degrees and {:.0f} units from where his row says "
            "(medians)".format(who, len(v), *m))


def part1(run, mp, frames):
    import numpy as np
    from tests.g30.drive import CheckGame
    import tomllib
    with open(run if os.path.isabs(run) else os.path.join(ROOT, run), "rb") as fh:
        start = os.path.join(C.main_checkout(), *tomllib.load(fh)["run"]["start"].split("/"))   # (the run's own start folder)
    he, op = os.path.join(start, "policy.pt"), os.path.join(start, "control_30d_end.pt")
    G = CheckGame(mp, 4, 13, he, op)
    env = G.env
    import weapon_rows as WR
    from game_base3 import RG, RL
    n = env.n
    he_side = [pol for seats, pol in G.drv.sides if getattr(pol, "f30", False)]
    C.check(len(he_side) == 1, "1. one side of the game is the run's start (the side tables' network)")
    learnt_next(he_side[0].net)
    spied = []
    spy_places(spied)
    he_s = np.arange(0, n, 2)
    handed = {}
    orig = env.brain_next_in

    def hook(ans):
        handed["v"] = {k: np.array(v, copy=True) for k, v in ans.items()} if ans is not None else None
        return orig(ans)
    env.brain_next_in = hook
    wr0 = env._weapon_rows
    seen_f = {}

    def wr_hook(F):                                          # (the enemy noticed in his view as his senses have it this frame: the
        seen_f["v"] = np.array(F.visible, bool, copy=True)   # observe's Frame, reaction-delayed; not the instant truth env.visible)
        return wr0(F)
    env._weapon_rows = wr_hook
    jb = [WR.ADD_IX[nm] for nm in B4]
    res = dict(frames=0, same_runner=0, odd_unknown=0, n=0, bad=0, worst=0.0, want_known=0, known_outside=0)
    for t in range(frames):
        handed["v"] = None
        G.step()
        h = handed["v"]
        if h is None:
            continue
        res["frames"] += 1
        ra = he_side[0].runner.next_answer()
        res["same_runner"] += int(all(np.array_equal(h[k][he_s], ra[k]) for k in ra))
        res["odd_unknown"] += int(not h["known"][1::2].any())
        yaw_now = ((np.asarray(env.yaw[:n], np.float64) + 180.0) % 360.0 - 180.0).astype(np.float32)
        ok, want = want_cols(WR, h, yaw_now, np.asarray(env.pitch[:n]).astype(np.float32))
        kn = env.wrows_known[:n, RG, WR.WIDTH + jb[0]] > 0.5
        alive = np.asarray(env.hp[:n]) > 0
        seen = seen_f["v"][:n]
        should = alive & ~seen & h["known"] & ok
        for s in he_s:
            res["want_known"] += int(should[s])
            res["known_outside"] += int(kn[s] and not should[s])
            if not kn[s]:
                continue
            res["n"] += 1
            for w in (RG, RL):
                d = float(np.abs(env.wrows_add[s, w, jb] - want[s]).max())
                res["worst"] = max(res["worst"], d)
                res["bad"] += int(d > 1e-6)
    C.check(res["frames"] > 0 and res["same_runner"] == res["frames"] and res["odd_unknown"] == res["frames"],
            "1. the checks' player hands the game the even side's seat runner's answer on {} of {} frames (to the bit); the odd side's (3.0d's "
            "end) unknown on {}".format(res["same_runner"], res["frames"], res["odd_unknown"]))
    C.check(res["n"] > 100 and res["bad"] == 0, "1. B1 to B4 on the rail's and the rockets' rows on {} known seat-frames equal the handed "
            "answer's error from his view after the step (largest difference {:.1e})".format(res["n"], res["worst"]))
    C.check(res["known_outside"] == 0 and res["n"] >= 0.5 * res["want_known"],
            "1. known on {} of the {} seat-frames he is alive, the enemy not noticed, the answer known with a direction (the rest: alone, "
            "the side tables' own condition); known outside them on {}".format(res["n"], res["want_known"], res["known_outside"]))
    places(spied, "the checks' player")


def part2(run):
    import numpy as np
    import torch
    import weapon_rows as WR
    from game_base3 import RG, RL
    from teacher.train import rollout30
    from teacher.train.ctx30 import TrainCtx
    from teacher.train.pre_rollout30 import pre_rollout
    from teacher.train.setup_heads30 import setup_heads
    from teacher.train.setup_layout30 import setup_layout
    from teacher.train.setup_league30 import setup_league
    from teacher.train.setup_net30 import setup_net
    ctx = TrainCtx(HERE=os.path.join(ROOT, "teacher", "train"), ROOT=ROOT)
    setup_layout(ctx, run, None)
    setup_net(ctx)
    setup_league(ctx)
    setup_heads(ctx)
    learnt_next(ctx.pol)                                     # (launch copies the learner's weights into ctx.ACT, the rollout's: pre_rollout30)
    learnt_next(ctx.ACT)
    from teacher import seat30f
    rec, spied = dict(ans=[], tab=[]), []
    spy_places(spied)
    na0, tb0 = seat30f.SeatRunner.next_answer, seat30f.SeatRunner.tables   # (the rollout's runner is made inside it: its class's methods
    #                                                                          recorded, in the trainer's process)

    def next_answer(self):
        a = na0(self)
        rec["ans"].append({k: np.array(v, copy=True) for k, v in a.items()})
        return a

    def tables(self, A, yaw_now, pitch_now, *args, **kw):
        if len(rec["tab"]) < len(rec["ans"]) + 1:            # (one a frame: the rollout's step; the bootstrap's own read at the end left out)
            rec["tab"].append(dict(add=np.array(A["wrows_add"], np.float32, copy=True), known=np.array(A["wrows_known"], np.float32, copy=True),
                                   yaw=np.array(yaw_now, np.float64, copy=True), pitch=np.array(pitch_now, np.float64, copy=True)))
        return tb0(self, A, yaw_now, pitch_now, *args, **kw)
    seat30f.SeatRunner.next_answer, seat30f.SeatRunner.tables = next_answer, tables
    try:
        RM = pre_rollout(ctx, 1)
        torch.manual_seed(1)
        with torch.no_grad():
            rollout30.rollout(ctx, ctx.ACT, RM.get("opp_net", ctx.opp), ctx.CARRY, 1, RM["has_snaps"], RM["opp_ns"])
    finally:
        for p in ctx.pipes:
            try:
                p.send(("close", None))
            except OSError:
                pass
        ctx.shm_pool.close()
    jb = [WR.ADD_IX[nm] for nm in B4]
    learner = ~np.asarray(ctx.is_odd, bool) if hasattr(ctx, "is_odd") else (np.arange(ctx.N) % 2 == 0)
    res = dict(n=0, bad=0, worst=0.0, frames=0)
    # the tables of frame t + 1 against the answer handed on frame t (the tables are read before the network's step, the answer after it)
    T = min(len(rec["ans"]), len(rec["tab"]) - 1)
    for t in range(T):
        a, tb = rec["ans"][t], rec["tab"][t + 1]
        ok, want = want_cols(WR, a, tb["yaw"].astype(np.float32), tb["pitch"].astype(np.float32))
        kn = (tb["known"][:, RG, WR.WIDTH + jb[0]] > 0.5) & learner
        res["frames"] += 1
        for s in np.nonzero(kn)[0]:
            res["n"] += 1
            for w in (RG, RL):
                d = float(np.abs(tb["add"][s, w, jb] - want[s]).max())
                res["worst"] = max(res["worst"], d)
                res["bad"] += int(d > 1e-4)
    C.check(res["n"] > 100 and res["bad"] == 0, "2. the trainer: B1 to B4 on {} known learner seat-frames of {} frames equal the answer handed "
            "on the frame before, from his view on the frame (largest difference {:.1e})".format(res["n"], res["frames"], res["worst"]))
    places(spied, "the trainer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--part", default="", help="(one part a process: 1 or 2)")
    a = ap.parse_args()
    C.setup()
    if not a.part:
        import subprocess
        bad = 0
        for p in ("1", "2"):
            bad += subprocess.run([sys.executable, "-m", "tests.ex302.test_bfill_ex302", a.run, "--frames", str(a.frames), "--map", a.map,
                                   "--part", p], cwd=ROOT, creationflags=C.child_flags()).returncode != 0
        sys.exit(1 if bad else 0)
    if a.part == "1":
        part1(a.run, a.map, a.frames)
    else:
        part2(a.run)
    C.finish()


if __name__ == "__main__":
    main()
