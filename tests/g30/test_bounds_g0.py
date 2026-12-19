"""(3.0g, stage G0; CLAUDE.md rule 8; docs/runs/3.0g/BUILD.md G0 item 2) The two new bounds do what their names say, on 3.0g-nc's start
save (data/runs/start_30gnc_from_30d/policy.pt; until 3.0g-nc 3.0f's start with the deleted fade's buffer taken out), on the CPU, seconds.
Feeds the decision: may a run start with these two bounds?

    python -m tests.g30.test_bounds_g0

1. The side part's own clip (g30_side_clip; teacher/train/ppo_epoch30.py clip_side, main_params): the main parameters clipped together
   hold no side weight; with a side gradient 40 times the limit, clip_side scales the side part's gradient to the limit exactly and
   touches no other gradient, and the main clip's norm is the same with the side gradient as without it (the side part is out of the main
   step limit); with a side gradient under the limit, nothing changes.
2. The aim's pull (g30_aim_pull; ppo_epoch30._f30_decays, setup_net30.G30_AIM_PULL_PFX; corrected in G3): every layer that writes the
   aim's scores moved off its anchor is moved back by exactly lr x g30_aim_pull x (its distance) in one call, every other pulled or decayed
   weight by its own rule (f30_read_pull, f30_weapon_decay on the click trigger's per-weapon layers; the chooser's last layer is left alone, its bound
   being on its output (ex_3.0_3: g30_chooser_pull deleted); H1: g30_fire_pull on the hold trigger's fire add, g30_pi_aim_pull on the policy's turn and pitch rows
   alone, with the aim label running on both outputs) and nothing else; the pulled set is the aim's hidden layer and shared final layer, the row's weight, the nine
   per-weapon final layers and the version-3 aim reading layer, nothing more.
3. The aim pull's readout (teacher/train/metrics_30g.py aim_pull): its distance, start size and their ratio against a hand computation;
   0 at the anchors."""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def _net():
    import torch
    from teacher import policy_check as PC
    path = os.path.join(C.main_checkout(), "data", "runs", "start_30gnc_from_30d", "policy.pt")
    ck = torch.load(path, weights_only=False, map_location="cpu")
    net = PC.net_of(ck)
    PC.load_net(net, ck["model"])
    return net


def part1(net):
    import torch
    from teacher.train import ppo_epoch30 as PE
    from teacher.train import aux_labels30 as AL
    ctx = types.SimpleNamespace(UNI_PFX=("legs_door.", "legs_gate.", "legs_motor."), BRAIN_PFX=AL.BRAIN_PFX)
    names = {id(p_): n_ for n_, p_ in net.named_parameters()}
    main = PE.main_params(net, ctx)
    side_in_main = [names[id(p_)] for p_ in main if names[id(p_)].startswith("side.")]
    C.check(len(main) > 0 and not side_in_main, "1. the main parameters ({} tensors) hold no side weight ({})".format(len(main), side_in_main))
    torch.manual_seed(1)
    for p_ in net.parameters():
        p_.grad = torch.randn_like(p_) * 0.01
    side = [p_ for n_, p_ in net.named_parameters() if n_.startswith("side.")]
    sn = float(torch.norm(torch.stack([g_.grad.norm() for g_ in side])))
    for p_ in side:
        p_.grad.mul_(40.0 * 0.5 / sn)                          # the side part's gradient 40 times the limit 0.5
    keep = {n_: p_.grad.clone() for n_, p_ in net.named_parameters()}
    main_norm_with = float(torch.norm(torch.stack([p_.grad.norm() for p_ in main])))
    before = PE.clip_side(net, 0.5)
    after = float(torch.norm(torch.stack([p_.grad.norm() for p_ in side])))
    other_same = all(torch.equal(p_.grad, keep[n_]) for n_, p_ in net.named_parameters() if not n_.startswith("side."))
    C.check(abs(float(before) - 20.0) < 1e-3 and abs(after - 0.5) < 1e-5 and other_same, "1. a side gradient of norm {:.3f} (40 x the "
            "limit) clipped to {:.6f}; every other gradient unchanged ({})".format(float(before), after, other_same))
    for p_ in side:
        p_.grad.zero_()
    main_norm_without = float(torch.norm(torch.stack([p_.grad.norm() for p_ in main])))
    C.check(main_norm_with == main_norm_without, "1. the main clip's norm the same with the side gradient as without it ({:.6f}, {:.6f})"
            .format(main_norm_with, main_norm_without))
    for p_ in side:
        p_.grad.copy_(keep[[n_ for n_, q_ in net.named_parameters() if q_ is p_][0]] * (0.1 / 40.0))
    small = {id(p_): p_.grad.clone() for p_ in side}
    PE.clip_side(net, 0.5)
    C.check(all(torch.equal(p_.grad, small[id(p_)]) for p_ in side), "1. a side gradient under the limit left as it is")


def part2(net):
    import torch
    from teacher.train import ppo_epoch30 as PE
    from teacher.train import setup_net30 as SN
    names = [n_ for n_, _ in net.named_parameters() if n_.startswith(SN.G30_AIM_PULL_PFX)]
    want = sorted(["move_aim.aim.0.weight", "move_aim.aim.0.bias", "move_aim.aim.2.weight", "move_aim.aim.2.bias", "move_aim.wrow.aim_in",
                   "move_aim.wrow.aim_w", "move_aim.wrow.aim_b", "move_aim.v3.read_aim.weight", "move_aim.v3.read_aim.bias"])
    C.check(sorted(names) == want, "2. the aim's pulled layers are every layer that writes its scores: {}".format(sorted(names)))
    a = types.SimpleNamespace(g30_aim_pull=0.2, f30_read_pull=0.01, f30_readout_decay=0.01, f30_weapon_decay=0.01,
                              g30_fire_pull=0.3, g30_pi_aim_pull=0.4)
    lr = 1e-4
    opt = torch.optim.SGD(list(net.parameters()), lr=lr)
    anchor = {n_: p_.detach().clone() for n_, p_ in net.named_parameters()
              if n_.startswith(SN.F30_PULL_PFX + SN.G30_AIM_PULL_PFX + SN.G30_FIRE_PULL_PFX)}
    pi_anc = {n_: getattr(net.pi, n_.split(".")[1]).detach()[SN.PI_AIM_ROWS].clone() for n_ in ("pi.weight", "pi.bias")}
    anchor.update({SN.G30_PI_ANCHOR[n_]: v_ for n_, v_ in pi_anc.items()})
    ctx = types.SimpleNamespace(a=a, pol=net, opt=opt, F30_ANCHOR=anchor)
    share = torch.zeros(9, dtype=torch.float64)
    share[2] = 1.0                                           # (lightning in his hand on every frame of the rollout)
    u = types.SimpleNamespace(F30_WSHARE=share, AIM_RAN=(True, True))
    torch.manual_seed(2)
    with torch.no_grad():
        for n_, p_ in net.named_parameters():
            if n_ in anchor or n_ in pi_anc:
                p_.add_(torch.randn_like(p_) * 0.05)        # every pulled layer moved off its anchor
    before = {n_: p_.detach().clone() for n_, p_ in net.named_parameters()}
    PE._f30_decays(ctx, u)
    bad = []
    for n_, p_ in net.named_parameters():
        b_ = before[n_]
        if n_.startswith(SN.G30_AIM_PULL_PFX):
            w_ = b_ - lr * 0.2 * (b_ - anchor[n_])
        elif n_.startswith(SN.G30_FIRE_PULL_PFX):           # (H1: the hold trigger's fire add)
            w_ = b_ - lr * 0.3 * (b_ - anchor[n_])
        elif n_ in pi_anc:                                   # (H1: the policy's turn and pitch rows only)
            w_ = b_.clone()
            w_[SN.PI_AIM_ROWS] = b_[SN.PI_AIM_ROWS] - lr * 0.4 * (b_[SN.PI_AIM_ROWS] - pi_anc[n_])
        elif n_.startswith("move_aim.v3.ch_out."):
            w_ = b_                                          # (ex_3.0_3: no pull; tests/ex303/test_network_ex303.py tests its bound and cost)
        elif n_ in anchor:
            w_ = b_ - lr * 0.01 * (b_ - anchor[n_])
        elif n_.startswith(("ahead.x30f.", "belief.shots.")):   # (3.0g H3: head2.xinp no longer decayed)
            w_ = b_ * (1.0 - lr * 0.01)
        elif n_ in ("move_aim.v3.click.fire_w", "move_aim.v3.click.fire_b"):
            f_ = (1.0 - lr * 0.01 * share).to(b_.dtype)
            w_ = b_ * f_.reshape((-1,) + (1,) * (b_.dim() - 1))
        else:
            w_ = b_
        if not torch.allclose(p_.detach(), w_, rtol=0.0, atol=1e-9):
            bad.append(n_)
    moved = [n_ for n_ in names if float((net.get_parameter(n_) - before[n_]).abs().max()) > 0]
    dist0 = float(sum(float(((before[n_] - anchor[n_]) ** 2).sum()) for n_ in names)) ** 0.5
    dist1 = float(sum(float(((net.get_parameter(n_).detach() - anchor[n_]) ** 2).sum()) for n_ in names)) ** 0.5
    C.check(not bad and len(moved) == len(names) and abs(dist1 / dist0 - (1.0 - lr * 0.2)) < 1e-7,
            "2. one call of the decays: the aim layers' distance from their anchors {:.6f} -> {:.6f} (x {:.9f}, 1 - lr x 0.2 = {:.9f}); "
            "every other weight by its own rule ({} differ)".format(dist0, dist1, dist1 / dist0, 1.0 - lr * 0.2, bad[:5]))
    return ctx


def part3(ctx):
    import torch
    from teacher.train import metrics_30g as M
    from teacher.train import setup_net30 as SN
    names = [n_ for n_, _ in ctx.pol.named_parameters() if n_.startswith(SN.G30_AIM_PULL_PFX)]
    r = M.aim_pull(ctx)
    d = sum(float(((ctx.pol.get_parameter(n_).detach().double() - ctx.F30_ANCHOR[n_].double()) ** 2).sum()) for n_ in names) ** 0.5
    s = sum(float((ctx.F30_ANCHOR[n_].double() ** 2).sum()) for n_ in names) ** 0.5
    C.check(r is not None and abs(r["dist"] - d) < 1e-9 and abs(r["start"] - s) < 1e-9 and abs(r["rel"] - d / s) < 1e-12,
            "3. the readout: distance {:.6f}, start size {:.6f}, ratio {:.6f} (by hand {:.6f}, {:.6f})".format(r["dist"], r["start"], r["rel"],
                                                                                                         d, s))
    with torch.no_grad():
        for n_ in names:
            ctx.pol.get_parameter(n_).copy_(ctx.F30_ANCHOR[n_])
    r0 = M.aim_pull(ctx)
    C.check(r0["dist"] == 0.0 and r0["rel"] == 0.0, "3. at the anchors the readout is 0 ({}, {})".format(r0["dist"], r0["rel"]))


def main():
    C.setup()
    import duel_env_ffa  # noqa: F401  (the game's names on the path)
    net = _net()
    part1(net)
    ctx = part2(net)
    part3(ctx)
    C.finish()


if __name__ == "__main__":
    main()
