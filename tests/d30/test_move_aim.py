"""(3.0d, CARD B) The movement-and-aim part (teacher/train/move_aim.py). Feeds the decision: may the part be bolted beside 3.0c's
hands (does it start silent, can it learn, does its cost touch only itself, does the learner score what was played)?

    python -m tests.d30.test_move_aim

- its six outputs are the game's first six (forward/back, strafe, jump/crouch, turn 61, pitch 35, fire 2);
- at the start every add is exactly zero for random inputs, and the hands' scores pass through it unchanged to the bit;
- after one gradient step on a made-up loss, each head's add is not zero (it can learn);
- the cost: its gradient reaches the part's weights (each head's) and no other tensor (a stand-in for the hands, whose memory the
  part reads, gets none);
- saving and loading keeps it (weights, shape, adds);
- making it does not draw from the caller's random stream;
- the learner's scores, recomputed from what was stored (the memory, the keys that played, the turn and pitch steps drawn), equal
  the scores drawn from in the frame's order (keys, the keys that will play, aim through the dice with a lean, fire): every stored
  choice's log-probability within 1e-6 (64 seats, 20 frames, the part trained a step so its adds are not zero)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def main():
    C.setup()
    import numpy as np
    import torch
    from teacher.train import move_aim as M
    import game_base3 as B
    import aim_dice as D
    C.check(tuple(B.ACTION_DIMS[:6]) == M.DIMS, "the part's six outputs are the game's first six {}".format(tuple(B.ACTION_DIMS[:6])))
    TURN, PITCH = torch.from_numpy(np.asarray(B.TURN, np.float32)), torch.from_numpy(np.asarray(B.PITCH, np.float32))
    NA = sum(B.ACTION_DIMS)
    OF = np.concatenate([[0], np.cumsum(B.ACTION_DIMS)]).astype(int)
    W0, W1 = int(OF[7]), int(OF[8])                          # the walk output's two scores

    torch.manual_seed(1)
    r0 = torch.rand(3)
    torch.manual_seed(1)
    part = M.MoveAim()
    r1 = torch.rand(3)
    C.check(torch.equal(r0, r1), "making the part draws nothing from the caller's random stream")

    g = torch.Generator().manual_seed(5)
    N = 256
    z = torch.randn(N, 512, generator=g)
    p11 = M.eleven(torch.stack([torch.randint(0, 3, (N,), generator=g), torch.randint(0, 3, (N,), generator=g),
                                torch.randint(0, 3, (N,), generator=g), torch.randint(0, 2, (N,), generator=g)], -1))
    td, pd = TURN[torch.randint(0, 61, (N,), generator=g)], PITCH[torch.randint(0, 35, (N,), generator=g)]
    lg = torch.randn(N, NA, generator=g)
    adds = (part.keys_add(z), part.aim_add(z, p11), part.fire_add(z, p11, td, pd))
    out = part.with_fire(part.with_aim(part.with_keys(lg, z), z, p11), z, p11, td, pd)
    C.check(all(bool((a == 0).all()) for a in adds) and torch.equal(out, lg),
            "at the start every add is exactly 0 ({} random cases) and the scores pass through unchanged to the bit".format(N))

    opt = torch.optim.SGD(part.parameters(), lr=0.1)
    tgt = torch.randint(0, 3, (N,), generator=g)
    sc = part.with_fire(part.with_aim(part.with_keys(lg, z), z, p11), z, p11, td, pd)
    loss = -(torch.log_softmax(sc[:, 0:3], -1).gather(1, tgt[:, None]).mean() + torch.log_softmax(sc[:, 9:70], -1)[:, 40].mean()
             + torch.log_softmax(sc[:, 70:105], -1)[:, 3].mean() + torch.log_softmax(sc[:, 105:107], -1)[:, 1].mean())
    opt.zero_grad()
    loss.backward()
    opt.step()
    sz = part.sizes(z, p11, td, pd)
    C.check(all(s > 0 for s in sz), "after one gradient step on a made-up loss every head's add is not zero (root mean square: keys {:.2e}, aim {:.2e}, fire {:.2e})".format(*sz))

    hands = torch.nn.Linear(32, 512)
    x = torch.randn(N, 32, generator=g)
    zz = torch.tanh(hands(x))
    for p_ in part.parameters():
        p_.grad = None
    cost = part.size_cost(zz, p11, td, pd)
    cost.backward()
    got = {n_: (p_.grad is not None and float(p_.grad.abs().sum()) > 0) for n_, p_ in part.named_parameters()}
    C.check(cost.item() > 0 and all(got.values()) and all(p_.grad is None for p_ in hands.parameters()),
            "the cost ({:.3e}) reaches every weight of the part ({} of {}) and nothing else (the hands' stand-in: no gradient)".format(
                cost.item(), sum(got.values()), len(got)))
    m_ = torch.zeros(N)
    m_[: N // 2] = 1
    cm = part.size_cost(zz, p11, td, pd, mask=m_)
    cm2 = part.size_cost(zz[: N // 2], p11[: N // 2], td[: N // 2], pd[: N // 2])
    C.check(abs(cm.item() - cm2.item()) < 1e-9, "the cost over the frames a mask counts equals the cost over those frames alone")

    import io
    buf = io.BytesIO()
    torch.save(M.save(part), buf)
    buf.seek(0)
    part2 = M.load(torch.load(buf, weights_only=False))
    same = all(torch.equal(a, b) for a, b in zip(part.state_dict().values(), part2.state_dict().values()))
    a1 = part.with_fire(part.with_aim(part.with_keys(lg, z), z, p11), z, p11, td, pd)
    a2 = part2.with_fire(part2.with_aim(part2.with_keys(lg, z), z, p11), z, p11, td, pd)
    C.check(same and torch.equal(a1, a2) and part2.config() == part.config(), "saving and loading keeps the part (weights, shape, scores)")

    # the learner's scores against the played ones
    T, N2 = 20, 64
    lean = D.Lean.fresh(N2, generator=torch.Generator().manual_seed(7))
    gd = torch.Generator().manual_seed(8)
    r = D.keep_share(127.0)
    rec = dict(lg=[], z=[], p11=[], t=[], p=[], keys=[], fin=[])
    for t in range(T):
        lg_t = torch.randn(N2, NA, generator=gd) * 2.0
        z_t = torch.randn(N2, 512, generator=gd)

        def draw_keys(l_):
            return torch.stack([torch.distributions.Categorical(logits=l_[:, a:b]).sample() for a, b in ((0, 3), (3, 6), (6, 9))]
                               + [torch.distributions.Categorical(logits=l_[:, W0:W1]).sample()], -1)

        def keys_played(d4):                                  # (a stand-in for the fingers: some keys held as they were)
            held = torch.rand(d4.shape, generator=gd) < 0.3
            return torch.where(held, torch.ones_like(d4) * (d4 % 2), d4)

        def draw_aim(l_):
            fr = torch.randn(N2, 2, generator=gd, dtype=torch.float64)
            return lean.draw(l_[:, 9:70], l_[:, 70:105], fr, r, reset=torch.zeros(N2, dtype=torch.bool))

        fin, p11_t, ti, pi, k4 = M.play_scores(part, lg_t, z_t, draw_keys, keys_played, draw_aim, TURN, PITCH)[:5]   # (version 1: no weapon, no row)
        for k_, v_ in (("lg", lg_t), ("z", z_t), ("p11", p11_t), ("t", ti), ("p", pi), ("keys", k4), ("fin", fin)):
            rec[k_].append(v_)
    S_ = {k_: torch.stack(v_) for k_, v_ in rec.items()}
    re = M.learn_scores(part, S_["lg"], S_["z"], S_["p11"], S_["t"], S_["p"], TURN, PITCH)

    def lps(l_):
        return torch.stack([torch.log_softmax(l_[..., 0:3], -1).gather(-1, S_["keys"][..., 0:1]).squeeze(-1),
                            torch.log_softmax(l_[..., 3:6], -1).gather(-1, S_["keys"][..., 1:2]).squeeze(-1),
                            torch.log_softmax(l_[..., 6:9], -1).gather(-1, S_["keys"][..., 2:3]).squeeze(-1),
                            torch.log_softmax(l_[..., 9:70], -1).gather(-1, S_["t"][..., None]).squeeze(-1),
                            torch.log_softmax(l_[..., 70:105], -1).gather(-1, S_["p"][..., None]).squeeze(-1),
                            torch.log_softmax(l_[..., 105:107], -1)[..., 1]], -1)
    err = float((lps(re) - lps(S_["fin"])).abs().max())
    C.check(err < 1e-6, "the learner's log-probabilities of the stored keys, turn, pitch and fire equal the played ones ({} seats x {} frames; "
            "largest difference {:.2e}; the scores themselves {:.2e})".format(N2, T, err, float((re - S_["fin"]).abs().max())))
    import itertools
    import keys_will_play as K
    combos = np.array(list(itertools.product(range(3), range(3), range(3), range(2))), np.int64)
    C.check(np.array_equal(M.eleven(torch.from_numpy(combos)).numpy(), K.eleven(combos)) and K.ELEVEN[2] == "forward",
            "the 11 numbers: the part's (torch) and the game's (game/keys_will_play.py) agree on all {} key combinations".format(len(combos)))
    C.finish()


if __name__ == "__main__":
    main()
