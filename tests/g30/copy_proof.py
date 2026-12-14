"""(3.0g G1b item 4; the card's "the copy is exact") The proof that a copy of a match plays out as its source: through the trainer's own
rollout (teacher/train/rollout30.py rollout, rollout_step30.py, the workers of teacher/train/worker30.py), on each map, real match 0 of
each worker is copied into one of its copy slots (matches 1, 2, 3: self-play matches of the same networks and blocks) at moments in
play (every --every frames from frame --first, both seats alive; the slots taken in turn), both sides at once: the game's state
(the worker's "copy": game/match_copy.py) and the rollout's play state (teacher/train/copy30.py copy_rows). The copy then plays freely:
its own draws, which by the match's dice (stage G1a) are its source's numbers. For --len frames after each moment, every frame:

  the game side      every piece of the copy's own state against its source's (game/match_copy.py match_view, digested by
                     tests/replay/common.py: every seat@k, match@k, seatlist, seat-number and special path, the engine's two players)
  the seat side      the actions as played, the pay, the pay of the long horizon, the done flags, his memory after the step, the
                     league's memory, the inputs as the network read them, the value output, the log-chances of the played actions

equal to the bit. A difference is a piece of state the copy missed; it is reported with its frame and paths.

    python -m tests.g30.copy_proof <run file> [--maps ...] [--first 40] [--every 80] [--len 240] [--out <json>]

The run file names a tiny run folder (data/runs/duel_gru_3_0g_tiny_*) made by teacher/train/start30.py from the 3.0f/3.0g start save;
its [settings] give the workers (one a map), matches (8: four self-play, four against the league), steps (the rollout's length)."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--first", type=int, default=40)
    ap.add_argument("--every", type=int, default=80)
    ap.add_argument("--len", type=int, default=240)
    ap.add_argument("--slots", default="1,2,3")
    ap.add_argument("--out", default=None)
    ap.add_argument("--card", action="store_true", help="(3.0g G2) the networks on the graphics card, as the full-size trainer runs them")
    ap.add_argument("--follow", action="store_true", help="(3.0g G2) a copy compared on past its first difference, to its length: the "
                    "frames until its state first differs and until an action first differs")
    a = ap.parse_args()
    if not a.card:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    from teacher.train import copy30, rollout30
    from teacher.train.ctx30 import TrainCtx
    from teacher.train.pre_rollout30 import pre_rollout
    from teacher.train.setup_heads30 import setup_heads
    from teacher.train.setup_layout30 import setup_layout
    from teacher.train.setup_league30 import setup_league
    from teacher.train.setup_net30 import setup_net
    tdir = os.path.join(ROOT, "teacher", "train")
    ctx = TrainCtx(HERE=tdir, ROOT=ROOT)
    setup_layout(ctx, a.run, None)
    setup_net(ctx)
    setup_league(ctx)
    setup_heads(ctx)
    ctx.G30 = None                                           # (3.0g G2: the rollout's own copies off; this proof marks and fills its own slots)
    slots = [int(x) for x in a.slots.split(",")]
    W = len(ctx.pipes)
    for w, p in enumerate(ctx.pipes):
        mask = np.zeros(ctx.w_match[w], bool)
        mask[slots] = True
        p.send(("copy_slots", mask))
        p.recv()
    T = ctx.T
    live = []                                                # [w, slot, t0, frames compared, first difference, first action's]
    res = dict(maps={}, moments=[], first_diff=[])
    for w in range(W):
        res["maps"][ctx.w_map[w]] = dict(moments=0, frames_equal=0, frames=0, diffs=[])
    orig = rollout30.run_net_and_draw_step
    state = dict(slot_turn={w: 0 for w in range(W)}, last=None, t_wall=time.time())

    def rows(w, m):
        return np.arange(ctx.w_off[w] + 2 * m, ctx.w_off[w] + 2 * m + 2)

    def seat_side(rs, t, act):
        """the seat side's numbers of frame t (the draw just made) and of frame t - 1 (booked after its replies)"""
        out = dict(act=act, h=rs.h, h_opp=rs.h_opp, obs=rs.b_obs[:, t], val=rs.b_val[t])
        if t > 0:
            out.update(rew=rs.b_rew[t - 1], rl=rs.b_rl[t - 1], done=rs.b_done[t - 1], logp=rs.b_logp[t - 1])
        return out

    def compare_seats(prev, w, src, dst, booked):
        """prev: seat_side of the frame before (its draw; and the frame before it, booked after its replies: compared when booked)"""
        bad = []
        for k, v in prev.items():
            if k in ("rew", "rl", "done", "logp") and not booked:
                continue
            x, y = v[torch.as_tensor(src)], v[torch.as_tensor(dst)]
            if not torch.equal(x.view(torch.uint8) if x.dtype.is_floating_point else x, y.view(torch.uint8) if y.dtype.is_floating_point else y):
                big = float((x.double() - y.double()).abs().max()) if x.dtype.is_floating_point else None
                bad.append("seat side: " + k + ("" if big is None else " (largest difference {:.2e})".format(big)))
        return bad

    def wrapped(ctx_, rs, net, onet, upd, t, has_snaps, opp_ns):
        # the game side of the copies alive: the views after the last step (before this frame's networks)
        ask = {}
        for c in live:
            ask.setdefault(c[0], set()).update({0, c[1]})
        for w, ms in ask.items():
            ctx.pipes[w].send(("views", sorted(ms)))
        views = {w: ctx.pipes[w].recv() for w in ask}
        for c in list(live):
            w, j, t0, n = c[:4]
            M = res["maps"][ctx.w_map[w]]
            a_, b_ = views[w][0], views[w][j]
            diff = sorted(k for k in set(a_) | set(b_) if a_.get(k) != b_.get(k))
            if state["last"] is not None and t > t0:
                diff += compare_seats(state["last"], w, rows(w, 0), rows(w, j), booked=t - 2 >= t0)
            M["frames"] += 1
            if diff and a.follow:                            # (3.0g G2) followed: the first difference and the first action's, then on
                if c[4] is None:
                    c[4] = (t - t0, diff[:20])
                    res["first_diff"].append(dict(map=ctx.w_map[w], t0=t0, frame=t - t0, paths=diff[:20]))
                if c[5] is None and any(d_.startswith("seat side: act") for d_ in diff):
                    c[5] = t - t0
                if t - t0 >= a.len:
                    res.setdefault("followed", []).append(dict(map=ctx.w_map[w], t0=t0, first=c[4][0], act=c[5]))
                    live.remove(c)
                continue
            if diff:
                M["diffs"].append(dict(t0=t0, frame=t - t0, paths=diff[:20]))
                res["first_diff"].append(dict(map=ctx.w_map[w], t0=t0, frame=t - t0, paths=diff[:20]))
                print("DIFF {} slot {} moment {} frame {}: {}".format(ctx.w_map[w], j, t0, t - t0, diff[:8]), flush=True)
                if os.environ.get("G30_DUMP") and not state.get("dumped"):   # (a probe's: the step's inputs of the frame that differed)
                    torch.save(dict(args=state.get("last_args"), src=rows(w, 0), dst=rows(w, j)), os.environ["G30_DUMP"])
                    state["dumped"] = True
                live.remove(c)
                continue
            if c[4] is None:
                M["frames_equal"] += 1
            c[3] += 1
            if t - t0 >= a.len:
                if a.follow:
                    res.setdefault("followed", []).append(dict(map=ctx.w_map[w], t0=t0, first=None if c[4] is None else c[4][0], act=c[5]))
                live.remove(c)
        # new moments: copy match 0 into the next free slot, both sides, at a moment in play
        if t >= a.first and (t - a.first) % a.every == 0 and t + a.len <= T:
            alive = (rs.FG_["st"][:, 5] > 0).cpu().numpy()
            for w in range(W):
                busy = {c[1] for c in live if c[0] == w}
                free = [s for s in slots if s not in busy]
                if not free or not alive[rows(w, 0)].all():
                    continue
                j = free[state["slot_turn"][w] % len(free)]
                state["slot_turn"][w] += 1
                tc0 = time.perf_counter()
                ctx.pipes[w].send(("copy", [(0, j)]))
                ctx.pipes[w].recv()
                tc1 = time.perf_counter()
                copy30.copy_rows(ctx, rs, rows(w, 0), rows(w, j))
                state.setdefault("t_copy", []).append((tc1 - tc0, time.perf_counter() - tc1))
                live.append([w, j, t, 0, None, None])
                res["maps"][ctx.w_map[w]]["moments"] += 1
                res["moments"].append(dict(map=ctx.w_map[w], slot=j, t0=t))
        cap["done"] = False
        out = orig(ctx_, rs, net, onet, upd, t, has_snaps, opp_ns)
        state["last"] = seat_side(rs, t, out[0])
        state["last_args"] = cap.get("args")
        for k, v in (cap.get("args") or {}).items():         # (his network's inputs this frame, each argument)
            for q, x in (enumerate(v) if isinstance(v, tuple) else [(None, v)]):
                if torch.is_tensor(x) and x.ndim and x.shape[0] == ctx.N:
                    state["last"]["step " + k + ("" if q is None else "[{}]".format(q))] = x
        if t % 200 == 0:
            print("frame {} of {} ({:.0f} s): {} copies alive, moments {}".format(t, T, time.time() - state["t_wall"], len(live),
                                                                                  len(res["moments"])), flush=True)
        return out

    rollout30.run_net_and_draw_step = wrapped
    step0 = ctx.ACT.step
    cap = {}

    def step_seen(x, h, **kw):                               # (what his network's step read this frame, every argument by name)
        if not cap.get("done"):
            cap["args"] = dict(x=x, h=h, **{k: v for k, v in kw.items()})
            cap["done"] = True
        return step0(x, h, **kw)
    ctx.ACT.step = step_seen
    ctx.update = 1
    RM = pre_rollout(ctx, 1)
    try:
        with torch.no_grad():
            rollout30.rollout(ctx, ctx.ACT, RM.get("opp_net", ctx.opp), ctx.CARRY, 1, RM["has_snaps"], RM["opp_ns"])
    finally:
        for p in ctx.pipes:
            try:
                p.send(("close", None))
            except OSError:
                pass
        if getattr(ctx, "shm_pool", None) is not None:
            ctx.shm_pool.close()
    res["summary"] = {mp: "{} moments, {} of {} copy frames equal{}".format(M["moments"], M["frames_equal"], M["frames"],
                                                                         "" if not M["diffs"] else "; first difference: {}".format(M["diffs"][0]))
                      for mp, M in res["maps"].items()}
    tc = np.array(state.get("t_copy") or [(0.0, 0.0)])
    res["copy_ms"] = dict(game_side_round_trip=round(1000 * float(np.median(tc[:, 0])), 2), seat_side=round(1000 * float(np.median(tc[:, 1])), 2),
                          copies=len(tc))
    if a.follow:                                             # (3.0g G2) frames until the state, and an action, first differ
        fo = res.get("followed", [])
        fa = np.array([x["first"] if x["first"] is not None else a.len + 1 for x in fo], float)
        fc = np.array([x["act"] if x["act"] is not None else a.len + 1 for x in fo], float)
        res["follow_summary"] = dict(
            moments=len(fo), state_equal_whole=int((fa > a.len).sum()), action_equal_whole=int((fc > a.len).sum()),
            first_state_diff_frames=dict(median=float(np.median(fa)) if len(fa) else None, p10=float(np.percentile(fa, 10)) if len(fa) else None,
                                         min=float(fa.min()) if len(fa) else None),
            first_action_diff_frames=dict(median=float(np.median(fc)) if len(fc) else None, p10=float(np.percentile(fc, 10)) if len(fc) else None,
                                          min=float(fc.min()) if len(fc) else None),
            note="a value of len + 1 = {}: no difference within the copy's {} frames".format(a.len + 1, a.len))
        print(json.dumps(res["follow_summary"], indent=1))
        firsts = {}
        for d_ in res["first_diff"]:
            for p_ in d_["paths"][:3]:
                firsts[p_] = firsts.get(p_, 0) + 1
        res["first_paths"] = sorted(firsts.items(), key=lambda kv: -kv[1])[:20]
        print("the first differences' paths (count):", res["first_paths"][:12])
    print(json.dumps(res["summary"], indent=1))
    print("a copy's cost (medians): the worker's copy and its reply {} ms, the rollout's rows {} ms ({} copies)".format(
        res["copy_ms"]["game_side_round_trip"], res["copy_ms"]["seat_side"], res["copy_ms"]["copies"]))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
