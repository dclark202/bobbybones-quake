"""Proof 6a, the batch: real frames of the teacher (proof 5a's records, teacher/proof/teacher_record.py --game: every act() call's
inputs and outputs, each side's memory at its start) replayed through the numpy player (teacher/teacher.py, proven equal to the first
repository's own in proof 5a) from the recorded start, and every seat-frame of the first --frames frames written as one row: what the
torch players are given (the normalised inputs, the hands' memory before, the movement network's inputs, the brain's token as the
rollout makes it, the item picker's state, the brain's state, whether the brain ticks, the keep rows, the held draw's flags, the drawn
actions) and what the numpy player made of it (its logits with every add, its values, its state after). The replay is checked against the
record (logits and actions of every replayed frame equal).

    python teacher/proof/torch_batch.py --save <policy_end_30c.pt> --zones <zones folder> --record <game_end_end.npz> --sides 0,1
        --frames 64 --out <batch.npz>"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "game"))              # (teacher/inputs_30c.py reads the game's declared inputs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--sides", default="0,1")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np
    from teacher import btoken
    from teacher.teacher import Teacher
    R = np.load(a.record)
    meta = json.loads(str(R["meta"]))
    rows = {}
    check = dict(logits_max=0.0, act_differ=0, frames=0)

    def put(k, v):
        rows.setdefault(k, []).append(np.asarray(v))
    for si, s in enumerate([int(x) for x in a.sides.split(",")]):
        p = "s{}_".format(s)
        t = Teacher(a.save, meta["seeds"]["ctor"][s], a.zones)
        t.rng = np.random.default_rng(meta["seeds"]["rng"][s])
        h = np.asarray(R[p + "h0"][0], np.float32)
        H, S = t.H, int(t.h2["size"])
        K = int(t.brainP["K"])
        for f in range(a.frames):
            obs, xl, pose, zmap, kf = (np.asarray(R[p + k][f]) for k in ("obs", "xl", "pose", "zmap", "kf"))
            hb = h[:, t.brain_at:]
            bt, _ = t.token_pre(obs, pose, zmap, hb)
            br, _ = btoken.unpack(t.brainP, t.btok, hb)
            hon = (t.hd_on.copy() if t.hd_on is not None else np.zeros(len(obs), bool))
            tick = (br.gv + 1) % K == 0
            h0 = h
            out, h = t.act(obs, h0, None, xl=xl, pose=pose, zmap=zmap, kf=kf)
            check["logits_max"] = max(check["logits_max"], float(np.abs(t.draw_logits() - R[p + "logits"][f]).max()))
            check["act_differ"] += int((out != R[p + "out"][f]).any(1).sum())
            check["frames"] += 1
            vals = t.values(h0, h)
            brA, _ = btoken.unpack(t.brainP, t.btok, h[:, t.brain_at:])
            Bn = len(obs)
            put("side", np.full(Bn, si))
            put("frame", np.full(Bn, f))
            put("seats", np.full(Bn, Bn))
            put("frame0_row", si * a.frames * Bn + np.arange(Bn))
            put("x", t.norm(obs))
            put("h", h0[:, :H])
            put("xl", xl)
            put("bt", bt)
            put("h2s", h0[:, t.h2_at:t.h2_at + S + 1])
            put("b_s", br.s)
            put("b_sum", br.sum)
            put("b_mx", br.mx)
            put("b_cnt", br.cnt)
            put("tick", tick)
            put("kf", np.asarray(kf, np.float32)[:, :-1])
            put("hon", hon.astype(np.float32))
            put("act", out[:, :13])
            put("np_logits", t.last_logits)
            put("np_v", vals["v"])
            put("np_v2", vals["v2"])
            put("np_vh", vals["head"])
            put("np_win", vals["win"])
            put("np_h", h[:, :H])
            put("np_h2_s", h[:, t.h2_at:t.h2_at + S])
            put("np_h2_valid", h[:, t.h2_at + S])
            put("np_b_s", brA.s)
            put("np_b_sum", brA.sum)
            put("np_b_mx", brA.mx)
            put("np_b_cnt", brA.cnt)
            put("np_legs_logits", t.legs_logits(xl))
    B = {k: np.concatenate(v, 0) for k, v in rows.items()}
    n = len(B["x"])
    rs = np.random.default_rng(606)
    act = B["act"].copy()                                    # (a quarter of the rows' key outputs as key sets: KS_CODE + bits, as stored)
    for j, d in zip((0, 1, 2, 5, 6, 7), (3, 3, 3, 2, 10, 2)):
        sel = rs.random(n) < 0.25
        bits = rs.integers(1, (1 << d), n)
        act[sel, j] = 64 + bits[sel]
    sel = rs.random(n) < 0.2                                 # (and the vertical key's jump-only codes 3 and 4 on some rows)
    act[sel, 2] = rs.integers(3, 5, n)[sel]
    B["act"] = act
    B["legs_raw"] = np.stack([rs.integers(-1, 3, n), rs.integers(0, 3, n), rs.integers(0, 2, n), rs.integers(0, 9, n)], 1)
    B["dc"] = (rs.random(n) < 0.7).astype(np.float32)
    B["lo"] = (rs.random(n) < 0.8).astype(np.float32)
    B["u"] = rs.random((n, 13))
    B["replay_check"] = np.asarray(json.dumps(check))
    np.savez(a.out, **B)
    print("rows {} (ticks {}); replay against the record: logits largest difference {}, frames with a differing action {} of {}".format(
        n, int(B["tick"].sum()), check["logits_max"], check["act_differ"], check["frames"]), flush=True)


if __name__ == "__main__":
    main()
