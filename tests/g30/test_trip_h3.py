"""(3.0g H3; CLAUDE.md rules 8 and 9; BUILD.md "The second build", H3) The item picker's new facts and the price's and the measure's names do
what they say. Feeds the decision: may 3.0g's start save be made with the pads' inputs and the run train on the mended price and the
gift copies' measure? CPU, under a minute (it reads 3.0d's end, read only).

    python -m tests.g30.test_trip_h3

 1. the item picker's seat numbers by name (fill30f.h2_seat): a layout made now names the seven of 3.0f and the six of the pads (the
    rocket launcher, railgun, lightning gun: "pad believed up", "seconds until its pad is back"), the pads' columns are the game's
    pad_belief as given; a layout made before H3 (its seven names) gets the seven numbers it got before, to the bit; a name the runner
    does not make is refused
 2. the start save made from 3.0d's end now (teacher/train/make_start_30g.py make_his, in memory: nothing written) has the item facts'
    layer 7 + 13 = 20 wide, every weight of it zero, and the item picker's input to its memory is the same to the bit whatever the pads'
    columns hold (so the start plays as before the pads)
 3. the price (fill30f.price_step) is fed and faded only on frames in a fight (alive, the enemy in view): out of a fight it is carried
    unchanged; in a fight one frame is RHO x it + (1 - RHO) x the feed; 0 at a game's start; zero where he owns the weapon loaded
 4. the gift copies' measure (credit30g.gift_gains, TripWorth): only gifts (a main weapon he did not own) count, each its value less the
    real option's; the measure is the kept-share weighted mean of the updates' gifts (g30_trip_keep), nan for a weapon never measured;
    saved and loaded with the run; trip_setup makes none without the critic
 5. the game takes the measure in the price's order (rocket launcher, railgun, lightning gun) into its own (big_got's: rocket launcher,
    lightning gun, railgun), and the worker's message is answered with it (set_trip_worth)
 6. the item picker's layer that reads these facts (head2.xinp) is in no decay or pull of the trainer, and its target layer is not in the
    pull list (setup_net30.F30_PULL_PFX, ppo_epoch30._f30_decays' source)"""
import inspect
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    main_root = C.setup()
    import numpy as np
    import torch
    from teacher import fill30f as F
    from teacher import head2_np as H
    from teacher import head2_torch as HT
    # 1
    n = 5
    rng = np.random.default_rng(1)
    price, short = rng.normal(size=(n, 3)), np.abs(rng.normal(size=n)) * 50
    trk, trk_x = rng.normal(size=(n, 18)), rng.normal(size=(n, 27))
    pad = np.stack([rng.integers(0, 2, n), rng.random(n) * 0.5] * 3, 1).astype(np.float32)
    new = F.h2_seat(price, short, trk, trk_x, pad, H.X30F_SEAT)
    C.check(len(H.X30F_SEAT) == 13 and list(H.PAD_SEAT) == ["{}: {}".format(w, k) for w in ("rocket launcher", "railgun", "lightning gun")
                                                          for k in ("pad believed up", "seconds until its pad is back")],
            "the layout's seat numbers: 7 + the pads' 6 ({})".format(list(H.PAD_SEAT)))
    C.check(np.array_equal(new[:, 7:], pad.astype(np.float16).astype(np.float32)), "the pads' columns are the game's pad_belief as given")
    old = F.h2_seat(price, short, trk, trk_x, pad, H.X30F_SEAT[:7])
    C.check(np.array_equal(old, new[:, :7]) and old.shape == (n, 7), "a layout of 3.0f's seven names gets the seven numbers, to the bit")
    try:
        F.h2_seat(price, short, trk, trk_x, pad, ["no such fact"])
        C.check(False, "an unknown name refused")
    except ValueError:
        C.check(True, "an unknown name refused")
    # 2
    from teacher.train import make_start_30g as MS
    from teacher.train import inputs_30e as I30E
    import settings
    src = os.path.join(main_root, "data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")
    ck_end = torch.load(src, weights_only=False, map_location="cpu")
    pol, _ = MS.make_his(ck_end, I30E.measured_from_declarations(), settings.game())
    L = pol["head2"]
    w = pol["model"]["head2.xinp.weight"]
    C.check(int(L["widths"]["x30f"]) == 20 and list(L["x30f_seat"]) == list(H.X30F_SEAT) and tuple(w.shape)[1] == 20
            and float(w.abs().max()) == 0.0 and float(pol["model"]["head2.xinp.bias"].abs().max()) == 0.0,
            "the start save's item facts' layer: {} wide ({} seat numbers), every weight zero".format(tuple(w.shape)[1], len(L["x30f_seat"])))
    from teacher import policy_check as PC
    net, _, _ = PC.load(pol)
    g = torch.Generator().manual_seed(3)
    width = HT.u_width(L)
    u = torch.randn(8, width, generator=g).half().float()
    u2 = u.clone()
    u2[:, width - 6:] = torch.rand(8, 6, generator=g).half().float() * 3.0
    with torch.no_grad():
        a, b = HT.pre(net.head2, u), HT.pre(net.head2, u2)
    C.check(torch.equal(a, b), "the item picker's input to its memory the same to the bit with the pads' columns changed (the layer at zero)")
    # 3
    st = np.array([[0.5, -0.2, 0.1]])
    est = np.zeros((1, 9))
    est[0, :3] = [1.0, 2.0, 3.0]
    has, ammo = np.zeros((1, 9), bool), np.zeros((1, 9))
    out = F.price_step(st, est, has, ammo, np.array([True]), np.array([False]), np.array([False]))
    C.check(np.array_equal(out, st), "out of a fight (alive, the enemy not in view) the price carried unchanged")
    out = F.price_step(st, est, has, ammo, np.array([False]), np.array([True]), np.array([False]))
    C.check(np.array_equal(out, st), "dead: carried unchanged")
    out = F.price_step(st, est, has, ammo, np.array([True]), np.array([True]), np.array([False]))
    C.check(np.allclose(out, F.RHO * st + (1 - F.RHO) * est[:, :3], rtol=0, atol=1e-15), "in a fight: RHO x it + (1 - RHO) x the feed")
    out = F.price_step(st, est, has, ammo, np.array([True]), np.array([False]), np.array([True]))
    C.check(np.array_equal(out, np.zeros((1, 3))), "0 at a game's start")
    has2, ammo2 = has.copy(), ammo.copy()
    has2[0, 1], ammo2[0, 1] = True, 5.0
    C.check(F.price_input(np.ones((1, 3)), has2, ammo2, np.ones((1, 3), bool))[0, 1] == 0.0
            and F.price_feed(est, has2, ammo2)[0, 1] == 0.0, "zero where he owns the weapon loaded (input and feed)")
    # 4
    from teacher.train import credit30g as CG
    CR = dict(kind=torch.tensor([0, 0, 1]), opt=torch.tensor([[3, 0, 1], [2, 1, -1], [0, 1, -1]]),
              owned=torch.tensor([[True, False, True], [True, False, False], [True, True, False]]),
              Q=torch.tensor([[0.10, 0.40, 0.00], [0.20, 0.05, 0.0], [0.0, 0.9, 0.0]], dtype=torch.float64))
    gg = CG.gift_gains(CR)
    C.check(sorted((w_, round(x, 9)) for w_, x in gg) == [(0, 0.3), (1, -0.15)], "gift_gains: the gifts only, value less the real one's: {}"
            .format(gg))
    T = CG.TripWorth(0.8)
    C.check(all(math.isnan(x) for x in T.measure()), "nothing measured: nan")
    T.feed([(0, 0.3), (0, 0.1)])
    T.feed([(0, -0.2)])
    want = (0.8 * 0.4 - 0.2) / (0.8 * 2 + 1)
    m = T.measure()
    C.check(abs(m[0] - want) < 1e-12 and math.isnan(m[1]) and math.isnan(m[2]), "the measure the kept-share weighted mean: {} ({})"
            .format(m[0], want))
    d = tempfile.mkdtemp(prefix="g30_trip_")
    T.save(d)
    T2 = CG.TripWorth(0.8)
    C.check(T2.load(d) and T2.measure()[0] == m[0], "saved and loaded with the run")
    T.feed(None)
    C.check(abs(T.measure()[0] - want) < 1e-12, "an update with no gift keeps the measure (sums and counts at the same share)")

    class _Ctx:
        a = type("A", (), {"g30_trip_keep": 0.8})()
        out = d
        CRITIC = None
    C.check(CG.trip_setup(_Ctx) is None, "no critic: no measure")
    # 5
    sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))
    import game30 as E
    env = E.new_game("aerowalk", 1, 1)
    got = env.set_trip_worth([0.25, 0.3, float("nan")])
    C.check(got[0] == 0.25 and got[2] == 0.3 and math.isnan(got[1]), "the game's measure in big_got's order (rl, lg, rg): {}".format(got))
    C.check(float(env._big_worth(np.array([0]), 0)[0]) == 0.25 and float(env._big_worth(np.array([2]), 2)[0]) == 0.3
            and float(env._big_worth(np.array([1]), 1)[0]) == 0.16, "W: the measure where larger (capped 0.30), else the pay by order")
    import game_base1_aim as GA
    C.check(GA.BIG_PICK_SEQ == (0.12, 0.16, 0.2) and GA.BIG_TRIP_CAP == 0.3, "the settings file's BIG_PICK_SEQ {} and BIG_TRIP_CAP {}"
            .format(GA.BIG_PICK_SEQ, GA.BIG_TRIP_CAP))
    from teacher.train import worker30 as W
    src_w = inspect.getsource(W.worker)
    C.check('cmd == "trip_worth"' in src_w and "env.set_trip_worth(data)" in src_w, "the worker answers the trainer's measure")
    # 6
    from teacher.train import setup_net30 as SN
    from teacher.train import ppo_epoch30 as PE
    src = inspect.getsource(PE._f30_decays)
    C.check(not any(p.startswith(("head2.target", "head2.xinp")) for p in SN.F30_PULL_PFX + SN.G30_AIM_PULL_PFX + SN.G30_FIRE_PULL_PFX)
            and '"head2.xinp.' not in src.split('"""')[-1], "the item picker's target and item facts' layers in no pull or decay")
    C.finish()


if __name__ == "__main__":
    main()
