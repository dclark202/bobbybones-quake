"""2.3c: what he does while a nearby row is bound (the 0-200 of the timed check). The checks' player (test_suite.Policy, fed as tools/duel_eval.py)
on every seat of a few matches, 2.3c's command's simulator switches (AUTO_HOP=0, NEAR23, PICK23, WAY23, the counters), the save given at the
share given; every frame of every seat: alive, bound to a row (env.near_c), his intention, stuck now (STUCK_LOG's spell, env.st_in), his trip's
way seconds (env.st_best), the way inputs (the intention's 'chosen way' columns). Out: the share of alive frames bound, stuck by state (bound /
an old target / none), how fast the way's seconds fall by state, how his trips end.
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3c/near_trace.py <save> <share> [map] [frames]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)


def main():
    src, share = os.path.abspath(sys.argv[1]), sys.argv[2]
    mp = sys.argv[3] if len(sys.argv) > 3 else "bloodrun"
    frames = int(sys.argv[4]) if len(sys.argv) > 4 else 4800
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import keep21_simtest as ks_
    ev = ks_.cmd_env(os.path.join(HERE, "train.cmd"), os.environ.get("QLBOT_ROOT") or ROOT)
    ev.update(RDRILL_P="0", FIGHT_START_P="0", NET_NEAR_ROWS=share)
    os.environ.update({k_: str(v_) for k_, v_ in ev.items()})
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    sys.path.insert(0, os.path.join(ROOT, "plugins"))
    import importlib
    E = importlib.import_module("duel_env_ffa")
    import test_suite as T
    import head2 as H2
    import btoken as BT
    import near_playtest as NP
    pol = T.Policy(src, seed=0)
    idx = NP.col_idx(pol)
    env = NP.make_env(E, T, pol, mp, 8)
    n, nA = env.n, len(E.ACTION_DIMS)
    import csv
    names = [(r_["group"], r_["input"]) for r_ in csv.DictReader(open(os.path.join(ROOT, "docs", "INPUTS.csv"), encoding="utf-8"))]
    wc = [names.index(("intention", c_)) for c_ in ("chosen way: travel time", "chosen way: next step forward", "chosen way: next step left",
                                                     "chosen item is up")]
    obs = env.observe()
    h = pol.zeros(n)
    st = {k_: dict(frames=0, stuck=0, fall=0.0, fall_n=0, way0=0, wayin=np.zeros(4)) for k_ in ("bound", "target", "none")}
    prev_best = None
    LSE, MX, BD = [], [], []
    prev_state = None
    for t in range(frames):
        kf = H2.np_kf_end(env)
        pz, zz = BT.pose_from_env(env, mp)
        xl = env.legs_prep() if pol.needs_xl else None
        nr_ = env.near_pack(refresh=pol.near_due) if pol.nrW is not None else None
        ac, h = pol.act(np.asarray(obs)[:, idx], h, xl=xl, pose=pz, zmap=zz, kf=kf, **({"nr": nr_} if nr_ is not None else {}))
        act = np.concatenate([ac[:, :nA], ac[:, -1:]], 1)
        tl_ = getattr(pol, "last_target_logits", None)
        if tl_ is not None and t % 40 == 0:
            tl_ = np.asarray(tl_, np.float64)
            m_ = tl_.max(1)
            LSE.append(m_ + np.log(np.exp(tl_ - m_[:, None]).sum(1)))
            MX.append(m_)
            BD.append(np.asarray(env.near_c[:n]) >= 0)
        fs_ = pol.fight_scores()
        if fs_ is not None:
            env.fg_score = np.asarray(fs_, np.float32).copy()
        an_ = pol.brain_answer(h)
        if getattr(E, "BRAIN_READ", False):
            env.brain_in(NP.ans_full(E, n, an_))
        if getattr(E, "LEGS_IN", False) and pol.legsP is not None:
            env.legs_lg = pol.legs_logits(env.legs_prep())
        obs, r_, done, info = env.step(act)
        d = np.asarray(done, bool)
        if d.any():
            pol.clear(h, d)
        alive = np.asarray(env.hp[:n]) > 0
        bound = np.asarray(env.near_c[:n]) >= 0
        it_ = np.asarray(env.intent[:n])
        state = np.where(bound, 0, np.where(it_ > 0, 1, 2))
        best = np.asarray(env.st_best[:n], np.float64).copy()
        O = np.asarray(obs)
        for k_, nm_ in enumerate(("bound", "target", "none")):
            m_ = alive & (state == k_)
            S = st[nm_]
            S["frames"] += int(m_.sum())
            S["stuck"] += int((m_ & np.asarray(env.st_in[:n], bool)).sum())
            S["way0"] += int((m_ & (O[:n, wc[0]] == 0)).sum())
            S["wayin"] += np.abs(O[:n][m_][:, wc]).sum(0) if m_.any() else 0
            if prev_best is not None:
                same_ = m_ & (prev_state == k_) & (best < 1e8) & (prev_best < 1e8) & (np.abs(best - prev_best) < 2.0)
                S["fall"] += float((prev_best - best)[same_].clip(0, None).sum())
                S["fall_n"] += int(same_.sum())
        prev_best, prev_state = best, state
    N_ = env.stats.get("nr")
    print("{} on {} at share {}: {} frames x {} seats".format(os.path.basename(src), mp, share, frames, n))
    tot = sum(S["frames"] for S in st.values())
    for nm_, S in st.items():
        f_ = max(1, S["frames"])
        print("  {:7s} {:5.1%} of alive frames | stuck {:5.1%} | way seconds fall {:.3f} a second (best so far) | travel-time input 0 in {:5.1%} | "
              "mean |way inputs| {}".format(nm_, S["frames"] / max(1, tot), S["stuck"] / f_, S["fall"] / max(1, S["fall_n"]) / E.DT if S["fall_n"] else 0.0,
                                            S["way0"] / f_, np.round(S["wayin"] / f_, 3).tolist()))
    if LSE:
        L_, M_ = np.concatenate(LSE), np.concatenate(MX)
        print("  his 17 target logits as played (pull, lever in them), every 40th frame: log-sum-exp median {:.2f} (10% {:.2f}, 90% {:.2f}); the "
              "largest median {:.2f}; so 8 rows at 0 hold {:.0%} of a fresh draw at the median".format(
                  np.median(L_), np.percentile(L_, 10), np.percentile(L_, 90), np.median(M_), 8.0 / (8.0 + np.exp(np.median(L_)))))
        B_ = np.concatenate(BD)
        for nm_, m_ in (("bound to a row", B_), ("not bound", ~B_)):
            if m_.any():
                print("    {}: {} readings, log-sum-exp median {:.2f} (10% {:.2f}, 90% {:.2f})".format(nm_, int(m_.sum()), np.median(L_[m_]),
                                                                                                 np.percentile(L_[m_], 10), np.percentile(L_[m_], 90)))
    if N_ is not None:
        print("  rows: " + ", ".join("{} {:.0f}".format(k_, v_) for k_, v_ in zip(E.NR_STATS, N_)))


if __name__ == "__main__":
    main()
