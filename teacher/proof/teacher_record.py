"""Proof 5a, this repository's half: the teacher acts on reference frames and every act() is recorded (its arguments, the outputs, hashes of
the state after), for teacher/proof/ref_replay.py to feed the same to the first repository's own player in a process of its own.

Two kinds of frames:
  --recording <n_<map>.npz>   a reference recording (tests/replay) replayed on this game as tests/replay/play.py does, the teacher acting
                              beside it on every frame (teacher/play.py frame(beside=True): the game is driven by the recording; that the
                              teacher's calls leave the game as the recording is checked on every frame: the 907 inputs equal)
  --game <map>                a fixed-seed game of this repository's game (new_game) the teacher plays on every seat, his side (the even
                              seats) and the other (the odd seats), each a Teacher of its own, as the checks seat two networks

    python teacher/proof/teacher_record.py --save-a <save> --save-b <save> --zones <folder> (--recording <npz> | --game <map> --matches 4
        --seed 100) [--frames N] --out <out.npz>"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

STATE_ATTRS = ("hd_g", "hd_on", "k_r", "fg_lev", "pl_odds", "pl_cnt", "hd_t", "fut", "held_pick", "h2_tick", "fg_last")


def dig(x):
    """a hash of an array or of nested numbers (as compared in the other process: the same function)"""
    import numpy as np
    m = hashlib.blake2b(digest_size=12)

    def f(v):
        if v is None:
            m.update(b"N")
        elif isinstance(v, np.ndarray):
            m.update(b"A" + v.dtype.str.encode() + repr(v.shape).encode() + np.ascontiguousarray(v).tobytes())
        elif isinstance(v, (tuple, list)):
            m.update(b"L%d" % len(v))
            for y in v:
                f(y)
        elif isinstance(v, dict):
            m.update(b"D")
            for k in sorted(v):
                m.update(repr(k).encode())
                f(v[k])
        elif isinstance(v, (bool, np.bool_, int, np.integer, float, np.floating)):
            m.update(repr(np.asarray(v).item()).encode() + np.asarray(v).dtype.str.encode())
        elif isinstance(v, np.random.Generator):
            m.update(repr(v.bit_generator.state).encode())
        else:
            m.update(repr(type(v)).encode())
    f(x)
    return m.hexdigest()


def pol_state(pol):
    """the player's own state beside the memory array: its held numbers and its random streams"""
    return dig([getattr(pol, k, None) for k in STATE_ATTRS] + [pol.rng, pol.krng, pol.hrng, pol.frng])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-a", required=True, help="the even seats' save (his side)")
    ap.add_argument("--save-b", required=True, help="the odd seats' save")
    ap.add_argument("--zones", required=True, help="the maps' zone files' folder")
    ap.add_argument("--recording", default=None)
    ap.add_argument("--game", default=None)
    ap.add_argument("--matches", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--full-every", type=int, default=100, help="frames between two full copies of the memory arrays")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tests.replay.common import pin
    pin()
    import numpy as np
    from teacher.teacher import Teacher
    from teacher.play import SeatsDriver
    t0 = time.perf_counter()
    if a.recording:
        from tests.replay import play as RP
        z = np.load(a.recording)
        meta = json.loads(str(z["meta"]))
        E, env, curriculum = RP.build(meta)
        mp = meta["map"]
        T = int(a.frames or meta["frames"])
        seed = int(meta["seed"])
    else:
        sys.path.insert(0, os.path.join(REPO, "game"))
        import duel_env_ffa as E
        mp = a.game
        env = E.new_game(mp, a.matches, a.seed)
        T = int(a.frames or 3000)
        seed = a.seed
    n = env.n
    ev, od = np.arange(0, n, 2), np.arange(1, n, 2)
    ta, tb = Teacher(a.save_a, 1, a.zones), Teacher(a.save_b, 2, a.zones)
    drv = SeatsDriver([(ev, ta, seed), (od, tb, seed + 1)], mp)
    rec = [dict() for _ in range(2)]
    obs_bad = 0
    if a.recording:
        groups = env.observe()
        for i, (seats, pol, sd) in enumerate(drv.sides):
            pol.rng = np.random.default_rng(sd)
            drv.h[i] = pol.zeros(len(seats))
        act, lgn, fsn, fsn_on, want = z["act"], z["lgn"], z["fsn"], z["fsn_on"], z["want"]
        ans_k = ("bel", "ok", "band", "ztop", "fut")
        ans_v = {k: z[k] for k in ans_k}
        obs_r = z["obs"]
        gate = float(meta["brain_g"])
        rollout = int(meta["rollout"])
        from teacher.inputs_30c import flatten
    else:
        drv.start(env)
        groups, _, _, _ = env.step(np.zeros((n, 13), np.int64))
    for t in range(T):
        hb = [None if h is None else h.copy() for h in drv.h]
        if a.recording:
            if t % rollout == 0:
                curriculum((0.0, 120.0, float(meta["trainer_live"].get("DMG_REWARD", 0.005)), 1.0))
                env.set_brain_g(np.full(env.n, gate, np.float32))
            drv.frame(env, groups, beside=True)
            if fsn_on[t]:
                env.fg_score = np.asarray(fsn[t], np.float32)
            env.brain_in({k: ans_v[k][t] for k in ans_k})
            env.legs_lg = lgn[t]
            groups, _, _, _ = env.step(act[t])
            if want[t]:
                env.fight_feat()
            if not np.array_equal(flatten(groups), obs_r[t]):
                obs_bad += 1
        else:
            a_ = drv.frame(env, groups)
            groups, _, _, _ = env.step(a_)
        for i, (seats, pol, _) in enumerate(drv.sides):
            L = drv.last[i]
            R = rec[i]
            kw = L["kw"]
            vals = pol.values(L["h_before"], L["h_after"])
            items = dict(obs=L["obs"], xl=kw["xl"], pose=kw["pose"], zmap=kw["zmap"], kf=kw["kf"], fx_on=np.array("fx" in kw),
                         out=L["out"], logits=pol.draw_logits(), lsm_tgt=np.asarray(pol.last_target_logits, np.float32),
                         fs=L["fight_scores"], legs_x=L["legs_x"], legs_lg=L["legs_logits"],
                         v=vals["v"], v2=vals["v2"], vh=vals["head"], vw=vals["win"], vl=vals["lever"],
                         bel=L["answer"]["bel"], ok=L["answer"]["ok"], band=L["answer"]["band"], ztop=L["answer"]["ztop"],
                         fut=L["answer"].get("fut", np.zeros((len(seats), 3, 3), np.float32)),
                         h_dig=np.array(dig(L["h_after"])), st_dig=np.array(pol_state(pol)))
            for k, v in items.items():
                R.setdefault(k, []).append(np.asarray(v))
            if t % a.full_every == 0 or t == T - 1:
                R.setdefault("h_full", []).append(np.asarray(L["h_after"]))
                R.setdefault("h_full_t", []).append(t)
            if t == 0:
                R["h0"] = [np.asarray(hb[i])]
        if (t + 1) % 500 == 0:
            print("frame {} ({:.0f} s)".format(t + 1, time.perf_counter() - t0), flush=True)
    out = dict(meta=json.dumps(dict(save_a=a.save_a, save_b=a.save_b, recording=a.recording, game=a.game, map=mp, frames=T, n=int(n),
                                    seeds=dict(ctor=[1, 2], rng=[seed, seed + 1]), matches=a.matches, game_seed=a.seed,
                                    obs_differ_frames=obs_bad)))
    for i in range(2):
        for k, v in rec[i].items():
            out["s{}_{}".format(i, k)] = np.stack(v)
    np.savez_compressed(a.out, **out)
    print("recorded {}: {} frames, {} seats; {} frames whose inputs differ from the recording's; {:.0f} s".format(
        a.out, T, n, obs_bad, time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
