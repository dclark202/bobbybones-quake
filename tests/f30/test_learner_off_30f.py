"""(3.0f, stage S5; CLAUDE.md rule 20's "off = identical"; BUILD.md S5's proof, as the brief narrows it) With every new 3.0f weight at zero, the
click trigger a copy and every signal off (the usual pay's shares at 1), the usual PPO term's value and its gradient on 3.0d's own
parameters are the same with the 3.0f parts playing (side30f: the held old weapon rows, the chooser on the weapon key, the version-3 part's
reading layers and click trigger, learn_scores with rd, click_base, ready) as with them not playing (the same weights loaded as a file
without them: f30_on and v3_on False, the version-1/2 path). Feeds the decision: does turning 3.0f's learner on change what 3.0d's
parameters learn from the usual pay at the start (it must not, but for the two changes the card names)?

    python -m tests.f30.test_learner_off_30f

The two changes the card makes, compared as such: (a) (3.0g G3: the hold deleted) the old weapon rows (pi 107:117) learn: with 3.0f their
gradient is not 0; (b) on a click weapon's ready frames the fire scores come from the click trigger, a copy (card 3c): there the old fire rows' and
the old fire head's gradient without 3.0f equals, to float tolerance, the sum of the gradients on them and on their click copies with 3.0f.
Everything else (every other pi row, the keys' and aim's heads and rows, the memory) is compared directly. The scores are made from random
memories, keys, steps and weapons (lightning, the hold trigger; rail, rockets and shotgun ready, the click trigger), with random played
values, advantages and played log-chances, the PPO term at clip 0.2."""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

TOL = 2e-5


def main():
    C.setup()
    import torch
    from teacher import policy_check as PC
    from teacher import side30f as SF
    from teacher import torch_policy as TP
    from teacher.train import move_aim as MA
    from tests.f30.test_brain30f_identical import widen
    path = os.path.join(C.main_checkout(), "data", "runs", "start_30e_from_30d", "control_30d_end.pt")
    ck = SF.convert_30f(widen(torch.load(path, weights_only=False, map_location="cpu")))
    on = PC.net_of(ck)
    PC.load_net(on, ck["model"])
    off = copy.deepcopy(on)
    off.f30_on, off.move_aim.v3_on = False, False
    C.check(on.plays_f30() and not off.plays_f30(), "the same weights: one network plays the 3.0f parts, the other does not")
    torch.manual_seed(11)
    T, n = 6, 8
    z = torch.randn(T, n, 512) * 0.5
    tb = on.side.cfg["tables"]
    R_, E_, S_ = 2 * len(tb["row"]), 2 * len(tb["erow"]), 2 * len(tb["sit"])
    trow, terow, tsit = torch.rand(T, n, 9, R_), torch.rand(T, n, 9, E_), torch.rand(T, n, S_)
    town = torch.rand(T, n, on.side.n_town) if on.side.n_town else None
    efp_r = torch.zeros(T, n, 9, 1)
    wpn = torch.tensor([2, 1, 0, 4, 2, 1, 2, 0])[None].expand(T, n)       # lightning, rail, rockets, shotgun ...
    ih = int(on.side.cfg["in_hand"])
    trow[..., ih] = 0.0
    trow[torch.arange(T)[:, None], torch.arange(n)[None], wpn, ih] = 1.0
    part = on.move_aim
    x_ = torch.zeros(T, n, on.obs_dim if hasattr(on, 'obs_dim') else 1)   # (his inputs: the weapon keys' mask reads them; none here: wkey_rule None)
    row = torch.rand(T, n, len(part.row))
    after = torch.rand(T, n, len(part.after_cols))
    kp = torch.randint(0, 2, (T, n, 4))
    ti, pi_ = torch.randint(0, 61, (T, n)), torch.randint(0, 35, (T, n))
    TT, PT = torch.linspace(-60, 60, 61), torch.linspace(-30, 30, 35)
    ready = torch.ones(T, n, dtype=torch.bool)
    A = torch.stack([torch.randint(0, d, (T, n)) for d in TP.ACTION_DIMS], -1)
    A[..., 3], A[..., 4] = ti, pi_
    adv = torch.randn(T, n)
    old_lp = torch.randn(T, n) * 0.01

    def run(net, f30):
        zz = z.clone().requires_grad_(True)
        lg = net.pi(zz)
        cb = None
        if f30:
            lg, cb = SF.pi_scores(net, lg, zz)
            sf, _ = SF.side_inputs(net, trow, terow, tsit, efp_r, town)
            lg, _, _ = SF.weapon_key(net, lg, zz, trow, terow, efp_r, sf, x_)
            rd = SF.reader_input(sf, trow.gather(2, wpn[..., None, None].expand(T, n, 1, R_)).squeeze(2))
            lg, click, fm = MA.learn_scores(net.move_aim, lg, zz, MA.eleven(kp), ti, pi_, TT, PT, row=row, wpn=wpn, after=after, rd=rd,
                                            click_base=cb, ready=ready)
        else:
            lg = MA.learn_scores(net.move_aim, lg, zz, MA.eleven(kp), ti, pi_, TT, PT, row=row, wpn=wpn, after=after)
        ds = TP.dists(lg)
        lp = sum(d.log_prob(A[..., j]) for j, d in enumerate(ds))
        r = (lp - old_lp).exp()
        pg = -torch.min(r * adv, r.clamp(0.8, 1.2) * adv).mean()
        net.zero_grad()
        pg.backward()
        g = {k_: (p_.grad.clone() if p_.grad is not None else torch.zeros_like(p_)) for k_, p_ in net.named_parameters()}
        return float(pg), g, zz.grad.clone(), lg.detach()
    pg1, g1, gz1, lg1 = run(on, True)
    pg0, g0, gz0, lg0 = run(off, False)
    C.check(abs(pg1 - pg0) < 1e-6 and float((lg1 - lg0).abs().max()) < TOL,
            "the PPO term's value {:.8f} against {:.8f}; the scores within {:.1e}".format(pg1, pg0, float((lg1 - lg0).abs().max())))
    C.check(float((gz1 - gz0).abs().max()) < TOL, "his memory's gradient within {:.1e}".format(float((gz1 - gz0).abs().max())))
    gw1, gw0 = g1["pi.weight"], g0["pi.weight"]
    keep = [i for i in range(gw1.shape[0]) if not (105 <= i < 117)]
    C.check(float((gw1[keep] - gw0[keep]).abs().max()) < TOL and float((g1["pi.bias"][keep] - g0["pi.bias"][keep]).abs().max()) < TOL,
            "every pi row but fire's and the weapon key's: equal ({:.1e})".format(float((gw1[keep] - gw0[keep]).abs().max())))
    C.check(float(gw1[107:117].abs().max()) > 0.0 and float(gw0[107:117].abs().max()) > 0.0,
            "(a) (3.0g G3, the fade and the hold deleted) the old weapon rows learn: their gradient {:.1e} with 3.0f ({:.1e} without)".format(
                float(gw1[107:117].abs().max()), float(gw0[107:117].abs().max())))
    dsum = float((gw1[105:107] + g1["move_aim.v3.click.base_w"] - gw0[105:107]).abs().max())
    C.check(dsum < TOL, "(b) the fire rows: without 3.0f = with 3.0f + the click trigger's copy ({:.1e})".format(dsum))
    pairs = [("move_aim.fire.0.weight", "move_aim.v3.click.fire.0.weight"), ("move_aim.fire.2.weight", "move_aim.v3.click.fire.2.weight"),
             ("move_aim.wrow.fire_in", "move_aim.v3.click.fire_in"), ("move_aim.wrow.fire_w", "move_aim.v3.click.fire_w")]
    dfi = max(float((g1[a_] + g1[b_] - g0[a_]).abs().max()) for a_, b_ in pairs)
    C.check(dfi < TOL, "(b) the fire head and its row weights: without 3.0f = with 3.0f + the click copy's ({:.1e})".format(dfi))
    same = [k_ for k_ in g0 if k_.startswith(("move_aim.keys.", "move_aim.aim.", "move_aim.wrow.aim_"))]
    dk = max(float((g1[k_] - g0[k_]).abs().max()) for k_ in same)
    C.check(dk < TOL, "the keys' and the aim's heads and rows ({} tensors): equal ({:.1e})".format(len(same), dk))
    C.finish()


if __name__ == "__main__":
    main()
