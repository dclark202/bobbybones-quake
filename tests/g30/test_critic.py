"""(3.0g G3; CLAUDE.md rules 8 and 11; BUILD.md G3: "It is not saved into what plays and the server never loads it") The critic that sees
the truth (teacher/train/critic30g.py) and the truth it reads (game/critic_truth.py):

 1. Training only: a save the trainer wrote (policy.pt of a G3 small run) holds no weight of it; the run folder keeps it apart
    (critic30g.pt); the one loader of what plays (teacher/torch_policy.load, read by the checks and the server) loads the save and the
    network holds no critic; no module of checks/, server/ or the network's own (teacher/*.py) names it.
 2. Its truth columns hold what their names say on a played game (two maps, 300 frames): the reload and switch clocks, alive, velocity,
    the frag lead, the time left, the items' clocks by kind against the game's own arrays.
 3. It learns: on made-up rows whose returns are a function of the truth, its held-out error falls with its lessons; it starts from zero
    outputs.
 4. (H1) The projectiles in flight and the dropped weapons against the game's own arrays on two maps, 300 frames, rockets in every hand and
    weapons put down by hand: his two nearest to the enemy and the enemy's two nearest to him (alive, place less the target's / 1000,
    velocity / 1000), the two dropped weapons nearest to him (alive, place less his / 1000, which weapon).
 5. (H1) Nothing it reads is a label or from the future: none of the columns it reads of info["aux"] is a hindsight label (ctl_*, fo_*);
    two games played alike for 120 frames and then apart for 120 give the critic the same input rows on every frame up to the split (its
    row of a frame reads that frame's truth only, nothing later), and different ones after it.
 6. (H1) The held-out frames are whole matches (both seats of a match together); its mark passes once the short return's share explained
    after a lesson reaches the level, and stays passed.

    python -m tests.g30.test_critic [--save data/runs/duel_gru_3_0g_tiny_g3a/policy.pt]"""
import argparse
import os
import re
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="data/runs/duel_gru_3_0g_tiny_g3dev2/policy.pt")
    o = ap.parse_args()
    from tests.d30 import common as C
    C.setup()
    import numpy as np
    import torch
    from teacher.train import critic30g as CR
    # 1. training only
    p = o.save if os.path.isabs(o.save) else os.path.join(ROOT, o.save)
    ck = torch.load(p, weights_only=False, map_location="cpu")
    keys = [k for k in ck["model"] if "critic" in k.lower() or "truth" in k.lower()] + [k for k in ck if "critic" in str(k).lower()]
    side = os.path.isfile(os.path.join(os.path.dirname(p), CR.FILE))
    from teacher import torch_policy as TP
    net, _, _ = TP.load(ck, device="cpu")
    has = [n for n, _ in net.named_modules() if "critic" in n.lower()]
    C.check(not keys and side and not has, "1. the save holds no weight of the critic ({}), the run folder keeps it apart ({}), the "
            "loader of what plays loads the save and its network holds none ({})".format(keys, CR.FILE if side else "missing", has))
    bad = []
    for d in ("checks", "server", "teacher"):
        for dp, sub, fs in os.walk(os.path.join(ROOT, d)):
            if os.path.relpath(dp, ROOT).startswith(os.path.join("teacher", "train")) or "__pycache__" in dp:
                continue
            for f in fs:
                if f.endswith(".py") and re.search(r"critic30g|critic_truth", open(os.path.join(dp, f), encoding="utf-8").read()):
                    bad.append(os.path.relpath(os.path.join(dp, f), ROOT))
    C.check(not bad, "1. no module of checks/, server/ or the network's own (teacher/*.py) names the critic or its truth: {}".format(bad))
    # 2. the truth columns
    from teacher.train import game30 as E
    import critic_truth as CT
    c = {k: i for i, k in enumerate(CT.COLUMNS)}
    worst = {}
    for mp in ("bloodrun", "toxicity"):
        env = E.new_game(mp, 2, 7)
        rng = np.random.default_rng(3)
        for f in range(300):
            act = np.zeros((env.n, len(E.ACTION_DIMS) + 1), np.int64)
            for j, k in enumerate(E.ACTION_DIMS):
                act[:, j] = rng.integers(0, k, env.n)
            env.step(act)
            x = CT.critic_truth(env)
            m = np.arange(env.n) // 2
            fr = np.asarray(env.frags_r, np.float32)
            want = dict(fire_cd=env.fire_cd, cool=env.cool, alive=env.hp > 0, respawning=env.rsp_wait > 0, vel_x=env.state[:, 3] / 320.0,
                        lead=(fr - fr[np.arange(env.n) ^ 1]) / 5.0, left=np.asarray(env.wb_left)[m] / 600.0, in_game=np.asarray(env.game)[m] > 0)
            for nm, lab in (("mh", "MH"), ("rl", "RL"), ("lg", "LG")):
                ix = [i for i, d in enumerate(env.item_def) if d[4] == lab]
                if ix:
                    b = np.where(env.item_up[:, ix], 0.0, env.item_t[:, ix]).min(1)
                    want[nm + "_back"] = np.minimum(b[m], 30.0) / 30.0
            for k, v in want.items():
                worst[k] = max(worst.get(k, 0.0), float(np.abs(x[:, c[k]] - np.asarray(v, np.float64)).max()))
    C.check(all(v < 1e-5 for v in worst.values()), "2. the truth's columns against the game's own arrays on two maps, 300 frames: "
            "largest difference {:.1e} ({})".format(max(worst.values()), sorted(worst)))
    # 3. it learns
    import game_base3_instr as G3
    torch.manual_seed(0)
    a = SimpleNamespace(g30_critic_lr=1e-3, g30_critic_share=1.0, g30_critic_batch=512, seed=0)
    K = CR.TruthCritic(tuple(G3.AUX_COLS), CT.COLUMNS, a, torch.device("cpu"))
    T, N = 64, 64
    aux = torch.randn(T + 1, N, len(G3.AUX_COLS)).half()
    tru = torch.randn(T + 1, N, len(CT.COLUMNS)).half()
    ix = {cc: i for i, cc in enumerate(G3.AUX_COLS)}
    y = (aux[:T, :, ix["en_hp"]].float() * 0.5 - tru[:T, :, c["lead"]].float() + 0.3 * tru[:T, :, c["fire_cd"]].float())
    w = torch.ones(T, N)
    z = K.values(aux, tru, torch.arange(5), torch.arange(5))
    out = [K.learn(aux, tru, y, torch.stack([y * 0.1, y * 0.2], -1), w) for _ in range(30)]
    e0, e1 = out[0]["held_before"]["mse"][0], out[-1]["held_after"]["mse"][0]
    C.check(float(z.abs().max()) == 0.0 and e1 < 0.5 * e0, "3. it starts at zero ({}) and learns: held-out error of the short return {:.4f} "
            "before its first lesson, {:.4f} after 30 (share explained {})".format(float(z.abs().max()), e0, e1,
                                                                                  out[-1]["held_after"]["explained"]))
    # 4. the projectiles in flight and the dropped weapons
    worst4, seen = 0.0, dict(my=0, en=0, drop=0)
    for mp in ("bloodrun", "toxicity"):
        env = E.new_game(mp, 2, 11)
        rng = np.random.default_rng(5)
        for f in range(300):
            env.has[:, 0] = True                             # (rockets in every hand: projectiles in flight)
            env.ammo[:, 0] = 50
            act = np.zeros((env.n, len(E.ACTION_DIMS) + 1), np.int64)
            for j, k in enumerate(E.ACTION_DIMS):
                act[:, j] = rng.integers(0, k, env.n)
            act[:, 6] = 1                                    # (the rocket launcher's key)
            env.step(act)
            if f % 50 == 10:                                 # (a weapon put down in each match, where a dead player's would lie)
                for m_ in range(env.drop_w.shape[0]):
                    k_ = int(rng.integers(0, env.drop_w.shape[1]))
                    env.drop_w[m_, k_] = int(rng.integers(0, 9))
                    env.drop_pos[m_, k_] = env.state[2 * m_, :3] + rng.normal(0, 300, 3).astype(np.float32)
                    env.drop_t[m_, k_] = 30.0
            x = CT.critic_truth(env)
            pos = env.state[:, :3]
            for s_ in range(env.n):
                fo_ = s_ ^ 1
                for who, own, tgt in (("my", s_, fo_), ("en", fo_, s_)):
                    al = np.nonzero(env.ra[own])[0]
                    d = [float(np.linalg.norm(env.rp[own, k] - pos[tgt])) for k in al]
                    order = [al[i] for i in np.argsort(d, kind="stable")][:2]
                    for k in range(2):
                        b_ = "{}_proj{}_".format(who, k)
                        if k < len(order):
                            seen[who] += 1
                            w_ = [1.0] + list((env.rp[own, order[k]] - pos[tgt]) / 1000.0) + list(env.rv[own, order[k]] / 1000.0)
                        else:
                            w_ = [0.0] * 7
                        got = [x[s_, c[b_ + p_]] for p_ in CT.PROJ_PARTS]
                        worst4 = max(worst4, float(np.abs(np.asarray(got) - np.asarray(w_)).max()))
                m_ = s_ // 2
                al = np.nonzero(env.drop_w[m_] >= 0)[0]
                d = [float(np.linalg.norm(env.drop_pos[m_, k] - pos[s_])) for k in al]
                order = [al[i] for i in np.argsort(d, kind="stable")][:2]
                for k in range(2):
                    b_ = "drop{}_".format(k)
                    if k < len(order):
                        seen["drop"] += 1
                        wv = int(env.drop_w[m_, order[k]])
                        w_ = [1.0] + list((env.drop_pos[m_, order[k]] - pos[s_]) / 1000.0) + [float(i == wv) for i in range(9)]
                    else:
                        w_ = [0.0] * 13
                    got = [x[s_, c[b_ + p_]] for p_ in CT.DROP_PARTS] + [x[s_, c[b_ + "w_" + w]] for w in CT.W_NAMES]
                    worst4 = max(worst4, float(np.abs(np.asarray(got) - np.asarray(w_)).max()))
    C.check(worst4 < 1e-5 and min(seen.values()) > 100, "4. the projectiles in flight and the dropped weapons against the game's arrays on "
            "two maps, 300 frames: largest difference {:.1e}; seat-frames with one (his, the enemy's, dropped) {}".format(worst4, seen))
    # 5. no label, nothing from the future
    lab = [cc for cc in G3.AUX_COLS if cc.startswith(("ctl_", "fo_"))]
    read = [cc for cc, _ in CR.AUX_OWN + CR.AUX_FOE + CR.ONEHOT]
    C.check(lab and not (set(lab) & set(read)), "5. none of the {} hindsight label columns of info['aux'] ({}) is read by the critic".format(
        len(lab), lab))
    from teacher.train import critic30g as CR_
    K5 = CR_.TruthCritic(tuple(G3.AUX_COLS), CT.COLUMNS, a, torch.device("cpu"))
    rows = []
    for br in (0, 1):
        env = E.new_game("bloodrun", 2, 21)
        rng = np.random.default_rng(9)
        rng2 = np.random.default_rng(100 + br)
        A_, T_ = [], []
        for f in range(240):
            env.has[:, 0] = True
            env.ammo[:, 0] = 50
            r_ = rng if f < 120 else rng2
            act = np.zeros((env.n, len(E.ACTION_DIMS) + 1), np.int64)
            for j, k in enumerate(E.ACTION_DIMS):
                act[:, j] = r_.integers(0, k, env.n)
            info = env.step(act)[3]
            A_.append(np.asarray(info["aux"], np.float32))
            T_.append(CT.critic_truth(env))
        aux_ = torch.from_numpy(np.stack(A_)).half()
        tru_ = torch.from_numpy(np.stack(T_)).half()
        tt = torch.arange(240).repeat_interleave(env.n)
        ss = torch.arange(env.n).repeat(240)
        rows.append(K5._rows(aux_, tru_, tt, ss).reshape(240, env.n, -1))
    same = bool(torch.equal(rows[0][:120], rows[1][:120]))
    after = float((rows[0][121:] - rows[1][121:]).abs().max())
    C.check(same and after > 0, "5. two games alike for 120 frames, then apart: the critic's input rows equal on every frame up to the split "
            "({}), different after it (largest difference {:.3f})".format(same, after))
    # 6. whole matches held out; the mark
    h = CR_.held_out(64)
    C.check(bool((h[0::2] == h[1::2]).all()) and torch.nonzero(h).squeeze(1).tolist() == [0, 1, 32, 33],
            "6. the held-out seats are whole matches: {} of 64 seats, seats {}".format(int(h.sum()), torch.nonzero(h).squeeze(1).tolist()))
    K6 = CR_.TruthCritic(tuple(G3.AUX_COLS), CT.COLUMNS, a, torch.device("cpu"))
    st = [K6.mark(dict(held_after=dict(explained=[e_, 0.0, 0.0])), u_, 0.6) for u_, e_ in ((1, 0.3), (2, 0.59), (3, 0.61), (4, 0.2))]
    C.check(st == [False, False, True, True] and K6.passed_at == 3, "6. the mark at 0.6: explained 0.3, 0.59, 0.61, 0.2 -> passed {} (at "
            "run-update {})".format(st, K6.passed_at))
    C.finish()


if __name__ == "__main__":
    main()
