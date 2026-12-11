"""(3.0e, card 4; CLAUDE.md rule 8) The weapon keys he cannot use are out of his choices: teacher/torch_policy.py wkey_mask, the one function
of the rollout's draw (Policy.step), the learner's recomputation (teacher/train/ppo_prep30.py seq_pass), the checks and the server (both
play Policy.step), each its network's own (WEAPON_KEY_MASK in its saved block; 3.0d's end and older saves unmasked). Feeds the decision:
may 3.0e's learner draw his weapon key through the mask (does it take out exactly the keys of weapons he does not own or has no round
for, and nothing else)?

    python -m tests.e30.test_wkey_mask

1. the fault it removes, in today's game (game/game_keys.py, game/game_hand.py): a seat owning only the machine gun and the gauntlet
   whose weapon key draws the railgun: the draw counts as a press (the weapon keys' hold restarts) and the game then keeps the weapon in
   his hand (the switch to a weapon not owned is thrown away);
2. wkey_usable against the raw truth on 20,000 rows of random ownership and ammunition (0, a round, more), normalised by 3.0d's end's
   own averages and rounded to half precision as the trainer's norm(): every key's "usable" equals owned and (a round or more, or the
   gauntlet) on every row;
3. wkey_mask: the unusable keys' scores at WKEY_OUT, every other score (keep, the usable keys, every other output) unchanged to the bit;
   a million draws from the masked scores never draw a masked key; a rule of None leaves the scores as they are;
4. 3.0d's end's network, one step on 64 rows of a real game (list 30d, its own norm): with its rule set the weapon key's usable scores
   and every other output equal the unmasked step's to the bit, the unusable ones at WKEY_OUT; TP.load sets the rule only for a save
   whose block says WEAPON_KEY_MASK true;
4b. the readout wkey_keep_frame (p(keep) + p(the key of the weapon in hand)) against the same sum by hand;
5. the learner's recomputation applies the same function: seq_pass's source calls TP.wkey_mask on its final scores with the network's rule."""
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SAVE_30D = os.path.join("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")


def norm(o, mean, var):
    import numpy as np
    return np.clip((o - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)


def main():
    main_root = C.setup()
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    from teacher import torch_policy as TP
    from teacher.train import inputs_30d as I30D
    # 1. the fault
    env = E.new_game("toxicity", 1, 5)
    env.observe()
    a = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
    a[:, :3] = 1
    a[:, 3], a[:, 4] = len(E.TURN) // 2, len(E.PITCH) // 2
    for _ in range(8):
        env.step(a)
    s = 0
    env.has[s] = False
    env.has[s, [E.MG, E.G]] = True
    env.weapon[s] = E.MG
    env.wkey_hold[s] = 10
    a[s, 6] = E.RG + 1
    env.step(a)
    C.check(int(env.wkey_hold[s]) == 0 and int(env.weapon[s]) == E.MG,
            "today's game: a draw of the railgun's key while owning only the machine gun restarts the weapon keys' hold (hold now {}) and "
            "the weapon in hand stays the machine gun ({}): a press thrown away".format(int(env.wkey_hold[s]), E.WEAPONS[int(env.weapon[s])]))
    # 2. usable against the truth
    ck = torch.load(os.path.join(main_root, SAVE_30D), weights_only=False, map_location="cpu")
    st = [tuple(x) for x in ck["statement"]]
    rule = TP.wkey_rule(st, ck["obs_mean"], ck["obs_var"])
    rng = np.random.default_rng(3)
    n = 20000
    raw = np.tile(np.asarray(ck["obs_mean"], np.float64), (n, 1))
    has = rng.random((n, 9)) < 0.5
    cap = np.array([25, 25, 150, 150, 25, 25, 150, 150, 1], np.float64)
    rounds = np.where(rng.random((n, 9)) < 0.3, 0, np.where(rng.random((n, 9)) < 0.5, 1, rng.integers(1, 200, (n, 9))))
    for j, w in enumerate(TP.WKEY_WEAPONS):
        raw[:, st.index(("weapons", "owns " + w))] = has[:, j]
        if TP.WKEY_AMMO_MAX[j] is not None:
            raw[:, st.index(("weapons", "ammo: " + w))] = np.where(has[:, j] | (rng.random(n) < 0.3), rounds[:, j], 0) / cap[j]
    x = torch.from_numpy(norm(raw, ck["obs_mean"], ck["obs_var"]))
    got = TP.wkey_usable(x, rule).numpy()
    want = np.zeros((n, 9), bool)
    for j, w in enumerate(TP.WKEY_WEAPONS):
        a_ = raw[:, st.index(("weapons", "ammo: " + w))] * cap[j] if TP.WKEY_AMMO_MAX[j] is not None else np.ones(n)
        want[:, j] = has[:, j] & ((a_ >= 1.0 - 1e-9) if TP.WKEY_AMMO_MAX[j] is not None else True)
    C.check((got == want).all(), "wkey_usable equals owned and loaded on {} rows x 9 keys (wrong: {}; usable {:.0%})".format(
        n, int((got != want).sum()), float(want.mean())))
    # 3. the mask
    lg = torch.randn(n, sum(TP.ACTION_DIMS))
    lm = TP.wkey_mask(lg, x, rule)
    o0, d = TP.HAND_O, TP.HAND_D
    wk, wm = lg[:, o0 + 1:o0 + d], lm[:, o0 + 1:o0 + d]
    okt = torch.from_numpy(got)
    C.check(bool((wm[~okt] == TP.WKEY_OUT).all()) and bool(torch.equal(wm[okt], wk[okt])),
            "wkey_mask: {} unusable keys at {}, the {} usable unchanged".format(int((~okt).sum()), TP.WKEY_OUT, int(okt.sum())))
    keep = torch.cat([lg[:, :o0 + 1], lg[:, o0 + d:]], 1)
    keep_m = torch.cat([lm[:, :o0 + 1], lm[:, o0 + d:]], 1)
    C.check(bool(torch.equal(keep, keep_m)), "wkey_mask: keep and every other output's scores unchanged to the bit")
    C.check(TP.wkey_mask(lg, x, None) is lg, "a rule of None (a network whose WEAPON_KEY_MASK is off): the scores as they are")
    dist = TP.dists(lm)[6]
    draws = torch.stack([dist.sample() for _ in range(50)], 0)         # 50 x 20,000 = a million draws
    bad = 0
    for v in range(1, d):
        bad += int(((draws == v) & ~okt[None, :, v - 1]).sum())
    C.check(bad == 0, "{} draws from the masked scores: a masked key drawn {} times".format(draws.numel(), bad))
    # 4. a real network's step
    env2 = E.new_game("bloodrun", 32, 9)
    g = env2.observe()
    for _ in range(40):
        g, *_ = env2.step(np.stack([np.random.default_rng(k).integers(0, dd, env2.n) for k, dd in enumerate(E.ACTION_DIMS)], 1))
    env2.has[::3] = False
    env2.has[::3, [E.MG, E.G]] = True
    env2.ammo[1::4, E.RL] = 0.0
    g = env2.observe()
    rows = torch.from_numpy(norm(I30D.flatten(g), ck["obs_mean"], ck["obs_var"]))
    net, _, _ = TP.load(ck)
    C.check(net.wkey_rule is None, "TP.load of 3.0d's end (its block lacks WEAPON_KEY_MASK): no mask")
    net.eval()
    with torch.no_grad():
        h0 = torch.zeros(len(rows), TP.H)
        lg0, v0, h_0 = net.step(rows, h0)
        net.wkey_rule = rule
        lg1, v1, h_1 = net.step(rows, h0)
    ok1 = TP.wkey_usable(rows, rule)
    w0, w1 = lg0[:, o0 + 1:o0 + d], lg1[:, o0 + 1:o0 + d]
    C.check(bool(torch.equal(w1[ok1], w0[ok1])) and bool((w1[~ok1] == TP.WKEY_OUT).all()) and int((~ok1).sum()) > 0
            and bool(torch.equal(torch.cat([lg0[:, :o0 + 1], lg0[:, o0 + d:]], 1), torch.cat([lg1[:, :o0 + 1], lg1[:, o0 + d:]], 1)))
            and bool(torch.equal(v0, v1)) and bool(torch.equal(h_0, h_1)),
            "3.0d's end, one step on {} real rows: masked ({} keys) only where unusable; every other score, the value and the memory equal "
            "to the bit".format(len(rows), int((~ok1).sum())))
    ck_m = dict(ck, player=dict(ck["player"], WEAPON_KEY_MASK=True))
    net2, _, _ = TP.load(ck_m)
    C.check(net2.wkey_rule is not None, "TP.load of a save whose block says WEAPON_KEY_MASK true: the mask set")
    # 4b. the readout wkey_keep_frame: p(keep) + p(the key of the weapon in hand), on the real rows (list 30d: no "exists" column, every
    # row the real game)
    held_idx = np.array([[float(np.asarray(I30D.flatten(g))[s_, st.index(("weapons", "holding " + w))]) for w in TP.WKEY_WEAPONS]
                         for s_ in range(len(rows))]).argmax(1)
    p_ = torch.softmax(lg1[:, o0:o0 + d].double(), -1).numpy()
    want_ = p_[:, 0] + p_[np.arange(len(rows)), 1 + held_idx]
    mine_ = torch.ones(len(rows), dtype=torch.bool)
    got_ = TP.wkey_keep_frame(lg1, rows, rule, mine_).numpy()
    C.check(abs(got_[0, 0] - want_.sum()) < 1e-6 and got_[0, 1] == len(rows) and got_[1, 1] == 0,
            "wkey_keep_frame: p(keep) + p(the key in hand) summed over {} seats {:.4f} (by hand {:.4f}), all in the real game".format(
                len(rows), got_[0, 0], want_.sum()))
    # 5. the learner's recomputation
    from teacher.train import ppo_prep30
    src = inspect.getsource(ppo_prep30.seq_pass)
    C.check("TP.wkey_mask(lg_out_, xs_in_, pol.wkey_rule)" in src, "seq_pass recomputes his scores through the same TP.wkey_mask, on the "
            "stored inputs and the network's own rule")
    C.finish()


if __name__ == "__main__":
    main()
