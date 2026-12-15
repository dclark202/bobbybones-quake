"""(3.0g H1; CLAUDE.md rule 8; BUILD.md "The second build", H1: "the weapon lesson reaches the chooser only and the fire lesson the click
part only") Where the credit term's push lands, on 3.0g's start network (data/runs/start_30g_b_from_30d/policy.pt) with made-up inputs, the
network's own one computation of the scores (teacher/side30f.py weapon_key, chooser_add; teacher/train/move_aim.py with_fire_v3), seconds:

 1. The weapon key: a push on the chooser's add (u.WKCH_, what credit30g.loss moves) reaches the chooser's layers and none of the policy's
    last layer (its weapon key rows are frozen besides: ppo_epoch30.freeze_rows); the same push on the weapon key's whole scores would
    reach the policy's weapon key rows (the route the term no longer takes).
 2. Fire on a click weapon's frame that can fire (every credited click fire moment: teacher/train/moments30g.py): a push on the fire
    output's final scores reaches the click trigger's layers and none of the policy's fire rows, the hold trigger's fire add
    (move_aim.fire, wrow.fire_*) or its reading layer; on a hold weapon's frame the same push reaches the hold trigger (the term takes no
    such frame: credit30g "unrouted").

    python -m tests.g30.test_credit_routes"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    from tests.d30 import common as C
    C.setup()
    import torch
    from teacher import policy_check as PC
    from teacher import side30f as SF
    torch.manual_seed(4)
    ck = torch.load(os.path.join(C.main_checkout(), "data", "runs", "start_30g_b_from_30d", "policy.pt"), weights_only=False, map_location="cpu")
    net = PC.net_of(ck)
    PC.load_net(net, ck["model"])
    ma = net.move_aim
    with torch.no_grad():                                    # (the chooser's last layer starts at zero: give it a size so its push shows)
        ma.v3.ch_out.weight.normal_(0, 0.1)
    c = ma.v3.cfg
    T, n = 3, 4
    z = torch.randn(T, n, 512)

    def grads(loss, groups):
        ps = {k: [p_ for n_, p_ in net.named_parameters() if n_.startswith(v)] for k, v in groups.items()}
        flat = [p_ for v in ps.values() for p_ in v]
        gs = torch.autograd.grad(loss, flat, allow_unused=True)
        out, i = {}, 0
        for k, v in ps.items():
            s = 0.0
            for _ in v:
                g = gs[i]
                i += 1
                s += 0.0 if g is None else float(g.abs().sum())
            out[k] = s
        return out
    # 1. the weapon key
    trow = torch.randn(T, n, 9, int(c["row"]))
    terow = torch.randn(T, n, 9, int(c["erow"]))
    efp = torch.randn(T, n, 9, 2)
    sf = torch.randn(T, n, int(c["side"]))
    lg = net.pi(z)
    sc, cs, held = SF.weapon_key(net, lg, z, trow, terow, efp, sf)
    g = torch.randn(T, n, 10)
    G = dict(chooser="move_aim.v3.ch_", pi_w="pi.weight", pi_b="pi.bias")
    r1 = grads(-(SF.chooser_add(cs, held) * g).sum(), G)
    lg = net.pi(z)
    sc, cs, held = SF.weapon_key(net, lg, z, trow, terow, efp, sf)
    r1b = grads(-(sc[..., SF.HAND_O:SF.HAND_O + SF.HAND_D] * g).sum(), G)
    C.check(r1["chooser"] > 0 and r1["pi_w"] == 0.0 and r1["pi_b"] == 0.0 and r1b["pi_w"] > 0,
            "1. the weapon key's push on the chooser's add: the chooser {:.3f}, the policy's last layer {:.1e} / {:.1e} (on the whole scores "
            "it would reach it: {:.3f})".format(r1["chooser"], r1["pi_w"], r1["pi_b"], r1b["pi_w"]))
    # 2. fire
    p11 = torch.randn(T, n, 11)
    td, pd = torch.randn(T, n), torch.randn(T, n)
    row = torch.randn(T, n, len(ma.row))
    after = torch.randn(T, n, len(ma.after_cols))
    rd = torch.randn(T, n, ma.v3.read_aim.weight.shape[1])
    ready = torch.ones(T, n, dtype=torch.bool)
    G2 = dict(click="move_aim.v3.click.", pi_w="pi.weight", pi_b="pi.bias", hold_fire="move_aim.fire.", hold_row="move_aim.wrow.fire_",
              hold_read="move_aim.v3.read_hold.")
    res = {}
    for nm, w in (("click", 0), ("hold", 2)):                # (the rocket launcher: a click weapon; the lightning gun: a hold weapon)
        lg = net.pi(z)
        cb = SF.click_base(ma, z, lg, net.pi)
        wpn = torch.full((T, n), w, dtype=torch.long)
        out, click, fmask = ma.with_fire_v3(lg, z, p11, td, pd, row, wpn, after, rd, cb, ready)
        res[nm] = (grads(-(out[..., ma.off[5]:ma.off[5] + 2] * torch.randn(T, n, 2)).sum(), G2), bool(click.all()), bool(fmask.all()))
    rc, rh = res["click"][0], res["hold"][0]
    C.check(res["click"][1] and res["click"][2] and rc["click"] > 0 and all(rc[k] == 0.0 for k in ("pi_w", "pi_b", "hold_fire", "hold_row",
                                                                                                     "hold_read"))
            and (rh["pi_w"] > 0 or rh["hold_fire"] > 0) and rh["click"] == 0.0,
            "2. fire on a click weapon's frame that can fire: the click trigger {:.3f}; the policy's fire rows {:.1e}, the hold trigger "
            "{:.1e}, its row layers {:.1e}, its reading layer {:.1e} (on a hold weapon's frame: the policy {:.3f}, the hold trigger {:.3f}, "
            "the click {:.1e})".format(rc["click"], rc["pi_w"] + rc["pi_b"], rc["hold_fire"], rc["hold_row"], rc["hold_read"], rh["pi_w"],
                                       rh["hold_fire"], rh["click"]))
    C.finish()


if __name__ == "__main__":
    main()
