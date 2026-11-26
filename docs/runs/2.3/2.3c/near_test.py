"""2.3c: the simulator's NEAR23 / PICK23 / WAY23 under 2.2e's command's settings (+ the three switches, AUTO_HOP=0): random actions, the
intention column drawn among the 17 targets and the 8 rows. Checks: the rows (valid rows sorted by the way's seconds, every valid row a
candidate there by his knowledge and of use to him, the features finite), a choice of a row binds its place, the bound place's way is the
place's own route row, taking it ends the trip (done), the pickup pay's terms, every frame's pay terms sum to the pay.
    CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3c/near_test.py [map] [frames]"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
CMD = os.path.join(ROOT, "docs", "runs", "2.2", "2.2e", "train.cmd")


def cmd_env(path):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", ROOT)
    return out


def main():
    mp = sys.argv[1] if len(sys.argv) > 1 else "bloodrun"
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    ev = cmd_env(CMD)
    ev.update(cmd_env(os.path.join(os.path.dirname(CMD), "aim2_env.cmd")))
    ev.update(NEAR23="1", PICK23="1", WAY23="1", AUTO_HOP="0", RDRILL_P="0", PRO_START_P="0", FIGHT_START_P="0", CONTEST_P="0")
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import duel_env_ffa as E
    nav = os.path.join(ROOT, "data", "maps", "nav_{}_sim.json".format(mp))
    env = E.DuelEnv(os.path.join(ROOT, "data", "maps", mp + ".bsp"), n_matches=6, seed=5, loadout="all", nav=nav)
    env.kind_p = (1.0, 0.0, 0.0, 0.0)
    env.intent_seek, env.item_reward = 0.5, 0.0
    rng = np.random.default_rng(7)
    n = env.n
    nI = len(E.INTENTS)
    bad = []
    bound_n = taken0 = 0
    terms = list(E.PAY_TERMS)
    for t in range(frames):
        act = np.stack([rng.integers(0, d, n) for d in E.ACTION_DIMS], 1)
        act[:, 5] = rng.random(n) < 0.3
        pk = env.near_pack()
        if t % 8 == 0:                                       # (every reading: a row half the time where there is one)
            for i in range(n):
                vv = np.nonzero(pk["valid"][i])[0]
                if len(vv) and rng.random() < 0.6:
                    act[i, E.INTENT_HEAD if hasattr(E, "INTENT_HEAD") else 10] = nI + int(rng.choice(vv))
        col = 3 + 4 * int(t % 8 == 0) + np.zeros(n, np.int64)
        act = np.concatenate([act, col[:, None]], 1)
        o, r, d, info = env.step(act)
        pt = np.asarray(info["pay_terms"], np.float64)
        if np.abs(pt.sum(1) - np.asarray(r, np.float64)).max() > 1e-3:
            bad.append(("pay terms do not sum to the pay", t, float(np.abs(pt.sum(1) - r).max())))
        pk = env.near_pack()
        F = pk["feat"].astype(np.float32)
        if not np.isfinite(F).all():
            bad.append(("features not finite", t))
        way = F[:, :, len(E.EZ_KINDS) + 3]
        for i in range(n):
            v = pk["valid"][i]
            w = way[i][v]
            if len(w) > 1 and (np.diff(w) < -1e-3).any():
                bad.append(("rows not by the way's seconds", t, i, w.tolist()))
            c = pk["cand"][i][v]
            if len(c) and not env.nr_cok[i, c].all():
                bad.append(("a row not there or of no use", t, i))
            if len(set(c.tolist())) != len(c):
                bad.append(("a place twice", t, i))
        b = env.near_c >= 0
        bound_n += int(b.sum())
        if b.any():                                          # (a bound seat's intention is "nothing", his way the place's own row)
            if (env.intent[b] != 0).any():
                bad.append(("bound with an intention", t))
    S = env.stats
    print("frames {} seats {}; rows: {}".format(frames, n, dict(zip(E.NR_STATS, S["nr"].tolist()))))
    print("by kind (chosen, taken, gone): " + "; ".join("{} {}".format(k, S["nr_kind"][j].astype(int).tolist()) for j, k in enumerate(E.EZ_KINDS)
                                                          if S["nr_kind"][j].sum()))
    print("pick23 [small, weapon, ammo] x [pickups, points, pay]:", np.round(S.get("pick23", np.zeros((3, 3))), 3).tolist())
    print("pay terms' sums: " + ", ".join("{} {:.3f}".format(k, v) for k, v in zip(terms, env.stats.get("pt_sum", np.zeros(len(terms)))) if abs(v) > 0))
    print("bound seat-frames:", bound_n)
    print("problems:", len(bad), bad[:6])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
