"""(3.0g G3; CLAUDE.md rules 8 and 11; BUILD.md G3: "It is not saved into what plays and the server never loads it") The critic that sees
the truth (teacher/train/critic30g.py) and the truth it reads (game/critic_truth.py):

 1. Training only: a save the trainer wrote (policy.pt of a G3 small run) holds no weight of it; the run folder keeps it apart
    (critic30g.pt); the one loader of what plays (teacher/torch_policy.load, read by the checks and the server) loads the save and the
    network holds no critic; no module of checks/, server/ or the network's own (teacher/*.py) names it.
 2. Its truth columns hold what their names say on a played game (two maps, 300 frames): the reload and switch clocks, alive, velocity,
    the frag lead, the time left, the items' clocks by kind against the game's own arrays.
 3. It learns: on made-up rows whose returns are a function of the truth, its held-out error falls with its lessons; it starts from zero
    outputs.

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
    C.finish()


if __name__ == "__main__":
    main()
