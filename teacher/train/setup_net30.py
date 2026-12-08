"""The trainer's start, second part (setup_net): the network (its layouts must be the save's), its optimizer and named
groups, the turn's opening it plays at (the legs' other settings are neutral in every save: save30.check_config), the resume from policy.pt and opt.pt. Writes ctx."""
import os
import warnings

import numpy as np
import torch

from teacher import control as control_
from teacher import head2 as head2_
from teacher import torch_policy as TP
from teacher.train import ctx30
from teacher.train.ctx30 import require


def _make_load_net(ctx):
    base_load = TP.load_net

    def load_net(net, sd):
        if head2_.has_plan(getattr(net, "head2", None)) and "head2.plan.l3.weight" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                if k_.startswith("plan.") or k_ in ("pull_g", "pull_h"):
                    sd["head2." + k_] = torch.zeros_like(v_) if (k_.startswith("plan.l3.") or k_ in ("pull_g", "pull_h")) else v_
        if getattr(getattr(net, "head2", None), "trk", None) is not None and "head2.trk.l3.weight" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                if k_.startswith(("trk.", "dsc.", "vw.")) or k_ == "out_src":
                    last_ = k_.startswith("trk.l3.") or (k_.startswith("dsc.") and ".l3." in k_) or k_.startswith("vw.l2.") or k_ == "out_src"
                    sd["head2." + k_] = torch.zeros_like(v_) if last_ else v_
        if getattr(net, "head2", None) is not None and "head2.gate" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                sd["head2." + k_] = torch.zeros_like(v_) if k_.startswith(("plan_in.", "target.", "gate")) else v_
        for has_, key_, pfx_ in ((head2_.has_cmb, "head2.op_v.weight", ("ok_", "op_", "cmb_g", "padd")),
                                 (head2_.has_fire, "head2.fsc.weight", ("fsc.", "fadd"))):
            if has_(getattr(net, "head2", None)) and key_ not in sd:
                sd = dict(sd)
                for k_, v_ in net.head2.state_dict().items():
                    if k_.startswith(pfx_):
                        sd["head2." + k_] = torch.zeros_like(v_)
        if head2_.has_weapon(getattr(net, "head2", None)) and "head2.wsc.weight" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                if k_.startswith(("winp.", "wsc.", "wadd")):
                    sd["head2." + k_] = torch.zeros_like(v_)
        if getattr(net, "legs", None) is not None and "legs.0.weight" not in sd:
            sd = dict(sd)
            sd.update({k_: torch.from_numpy(np.asarray(v_)) for k_, v_ in ctx.LEGS_SD.items()})
        if getattr(net, "legs", None) is not None and "legs.0.weight" in sd and sd["legs.0.weight"].shape[1] < ctx.LEGS_D:
            sd = dict(sd)
            w_ = sd["legs.0.weight"]
            sd["legs.0.weight"] = torch.cat([w_, w_.new_zeros(w_.shape[0], ctx.LEGS_D - w_.shape[1])], 1)
        h2n_ = getattr(net, "head2", None)
        if h2n_ is not None and getattr(h2n_, "out", None) is None and any(str(k_).startswith("head2.out.") for k_ in sd):
            sd = {k_: v_ for k_, v_ in sd.items() if not (str(k_).startswith(("head2.out.", "head2.dsc.", "head2.vw."))
                                                         or k_ in ("head2.out_g", "head2.out_pick", "head2.out_src"))}
        base_load(net, sd)
        if getattr(net, "head2", None) is not None:
            net.h2_open = bool(
                (float(net.head2.gate) > 0 and any(float(p_.abs().sum()) > 0 for n_, p_ in net.head2.named_parameters()
                                                   if n_.startswith(("plan_in.", "target."))))
                or ((float(net.head2.mix) > 0 or float(net.head2.add) > 0)
                    and any(float(p_.abs().sum()) > 0 for n_, p_ in net.head2.named_parameters() if n_.startswith("target.")))
                or (head2_.has_weapon(net.head2) and float(net.head2.wadd) > 0
                    and any(float(p_.abs().sum()) > 0 for n_, p_ in net.head2.named_parameters() if n_.startswith("wsc.")))
            )

    return load_net


def group_lr(ctx, name):
    return ctx.opt.param_groups[ctx.LEGS_GROUP + 1 + ctx.GROUP_NAMES.index(name)]["lr"]


def _setup_opt_groups(ctx):
    a, pol, opt = ctx.a, ctx.pol, ctx.opt
    ctx.TRK_GROUP, ctx.TRZ_GROUP, ctx.V41_GROUP = [False], [False], [False]
    ctx.H2_GROUP, ctx.WPN_GROUP, ctx.MA_GROUP = [False], [False], [False]
    ctx.N_V41 = int(ctx.BTOK) + int(ctx.AH)
    require(not head2_.has_cmb(pol.head2) and not head2_.has_fire(pol.head2),
            "the save's head has the combat order or the fire push: 3.0c's network has neither")
    ctx.WPN = ctx.H2 and head2_.has_weapon(pol.head2)

    def trk_group():
        if ctx.TRK and not ctx.TRK_GROUP[0]:
            opt.add_param_group({"params": list(pol.track.parameters()), "lr": a.lr * a.track_lr_scale, "lr_scale": a.track_lr_scale})
            ctx.GROUP_NAMES.append("trk")
            if ctx.BEL:
                opt.add_param_group({"params": list(pol.belief.parameters()), "lr": a.lr * ctx.BEL_LR, "lr_scale": ctx.BEL_LR})
                ctx.GROUP_NAMES.append("bel")
            ctx.TRK_GROUP[0] = True

    def trz_group():
        if ctx.TRZ and not ctx.TRZ_GROUP[0]:
            opt.add_param_group({"params": list(pol.trackz.parameters()), "lr": a.lr * ctx.TRZ_LR, "lr_scale": ctx.TRZ_LR})
            ctx.GROUP_NAMES.append("trz")
            ctx.TRZ_GROUP[0] = True

    def v41_group():
        if ctx.N_V41 and not ctx.V41_GROUP[0]:
            if ctx.BTOK:
                opt.add_param_group({"params": [p_ for n_, p_ in pol.named_parameters() if n_.startswith("attn.btok_")],
                                     "lr": a.lr * a.btoken_lr_scale, "lr_scale": a.btoken_lr_scale})
                ctx.GROUP_NAMES.append("btok")
            if ctx.AH:
                opt.add_param_group({"params": list(pol.ahead.parameters()), "lr": a.lr * ctx.AH_LR, "lr_scale": ctx.AH_LR})
                ctx.GROUP_NAMES.append("ahead")
            ctx.V41_GROUP[0] = True

    def h2_group():
        if ctx.H2 and not ctx.H2_GROUP[0]:
            opt.add_param_group({"params": [p_ for n_, p_ in pol.head2.named_parameters()
                                            if not n_.startswith(("keep.", "keepq.", "winp.", "wsc.", "ok_", "op_", "fsc.", "ins_",
                                                                  "plan.", "slow.", "out.", "trk.", "dsc.", "vw."))],
                                 "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            ctx.GROUP_NAMES.append("h2")
            ctx.H2_GROUP[0] = True

    def wpn_group():
        if ctx.WPN and not ctx.WPN_GROUP[0]:
            opt.add_param_group({"params": list(pol.head2.winp.parameters()) + list(pol.head2.wsc.parameters()),
                                 "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            ctx.GROUP_NAMES.append("wpn")
            ctx.WPN_GROUP[0] = True

    def ma_group():
        if ctx.MA_ON and not ctx.MA_GROUP[0]:
            opt.add_param_group({"params": list(pol.move_aim.parameters()), "lr": a.lr, "lr_scale": 1.0})
            ctx.GROUP_NAMES.append("move_aim")
            ctx.MA_GROUP[0] = True

    ctx.trk_group, ctx.trz_group, ctx.v41_group, ctx.h2_group = trk_group, trz_group, v41_group, h2_group
    ctx.wpn_group, ctx.ma_group = wpn_group, ma_group


def _resume_checkpoint(ctx):
    a, pol, opt, dev, out = ctx.a, ctx.pol, ctx.opt, ctx.dev, ctx.out
    ck = torch.load(os.path.join(out, "policy.pt"), weights_only=False, map_location=dev)
    ctx.load_net(pol, ck["model"])
    assert "turn_mid30" in ck
    ctx.TURN_MID_G[0] = min(1.0, max(0.0, float(dict(ck["turn_mid30"]).get("g", 0.0))))
    pol.turn_mid_g = ctx.TURN_MID_G[0]                       # (the legs' other dials are neutral in the save: save30.check_config)
    if min(1.0, max(0.0, float(a.turn_mid_g))) != ctx.TURN_MID_G[0]:
        raise SystemExit("REFUSED: the save {} holds turn_mid30.g {} and the settings file {} names turn_mid_g {}".format(
            os.path.join(out, "policy.pt"), ctx.TURN_MID_G[0], a.path, a.turn_mid_g))
    ctx.obs_mean, ctx.obs_var, ctx.obs_count = ck["obs_mean"], ck["obs_var"], ck["obs_count"]
    require(float(ctx.obs_count) >= ctx30.OBS_FREEZE, "NOT STARTED: the save's input statistics count {:.4g} frames, under {:.4g}: this "
            "trainer holds them frozen (it no longer measures them)".format(float(ctx.obs_count), ctx30.OBS_FREEZE))
    ctx.elapsed0 = ck.get("minutes", 0.0)
    ctx.RDR_OPT_CK = ck.get("rdr_opt")                      # (the rail drill's vector never plays or learns: no drill runs; its weights
    #                                                          and its optimiser's state are kept in the saves as they are, W-073)
    op_ = os.path.join(out, "opt.pt")
    if os.path.exists(op_):
        os_ = torch.load(op_, weights_only=False, map_location=dev)
        os_.pop("via_opt", None)
        names_ = os_.pop("names", None) if isinstance(os_, dict) else None
        if names_ is not None:
            fn_ = dict(trk=ctx.trk_group, bel=ctx.trk_group, trz=ctx.trz_group, btok=ctx.v41_group, ahead=ctx.v41_group,
                       h2=ctx.h2_group, wpn=ctx.wpn_group, move_aim=ctx.ma_group)
            require(set(names_) <= set(fn_), "opt.pt holds optimizer groups of parts this trainer has not: {}".format(sorted(set(names_) - set(fn_))))
            for nm_ in names_:
                fn_[nm_]()
            require(ctx.GROUP_NAMES == list(names_), "the optimizer's groups {} are not the save's {}".format(ctx.GROUP_NAMES, list(names_)))
        sc_ = [g_.get("lr_scale", 1.0) for g_ in opt.param_groups]
        for g_, s_ in zip(opt.param_groups, os_["param_groups"]):
            for p_, i_ in zip(g_["params"], s_["params"]):
                m_ = os_["state"].get(i_)
                if m_ is not None and tuple(m_["exp_avg"].shape) != tuple(p_.shape):
                    raise ValueError("a saved moment of shape {} for a parameter of shape {}".format(tuple(m_["exp_avg"].shape), tuple(p_.shape)))
        opt.load_state_dict(os_)
        for g_, c_ in zip(opt.param_groups, sc_):
            g_["lr_scale"], g_["lr"] = c_, a.lr * c_
        n_st_ = 0
        for st_ in opt.state.values():
            if torch.is_tensor(st_.get("step")) and a.learn_nosync and st_["step"].device.type != "cpu":
                st_["step"] = st_["step"].cpu()
                n_st_ += 1
        print("optimizer: its state loaded from opt.pt (--learn-nosync: {} step counts moved to the host)".format(n_st_), flush=True)


def setup_net(ctx):
    """Build Policy, optimizer, named groups, and resume policy.pt / opt.pt."""
    a, dev = ctx.a, ctx.dev
    ctx.UGM = TP.ugm_for(dev)
    ctx.load_net = _make_load_net(ctx)
    for k_ in ("ATT", "TRK_L", "BEL_L", "TRZ_L", "AH_L", "CTL_L", "H2L", "RF_L", "UNI"):   # the trainer's layouts are the network's
        t_ = getattr(TP, k_)                                 # (the save's; its legs_unify holds three dials torch_policy plays at 0 only)
        if k_ == "UNI":
            require(all(float(t_.get(d_) or 0.0) == 0.0 for d_ in ("pos_yaw", "soft_floor", "unmap_fade")),
                    "the save's legs_unify dials pos_yaw, soft_floor, unmap_fade are not all 0: {}".format(
                        {d_: t_.get(d_) for d_ in ("pos_yaw", "soft_floor", "unmap_fade")}))
            t_ = {d_: v_ for d_, v_ in t_.items() if d_ not in ("pos_yaw", "soft_floor", "unmap_fade")}
        require(TP._eq(getattr(ctx, k_), t_), "the trainer's {} is not the network's (teacher.torch_policy)".format(k_))
    require(tuple(ctx.AUX_NEW) == tuple(TP.AUX_NEW) and ctx.H == TP.H and tuple(ctx.ACTION_DIMS) == tuple(TP.ACTION_DIMS)
            and ctx.LEGS_D == TP.LEGS_D,
            "the game's or the save's shapes are not the network's: aux questions {} / {}, memory {} / {}, outputs {} / {}, movement "
            "inputs {} / {}".format(tuple(ctx.AUX_NEW), tuple(TP.AUX_NEW), ctx.H, TP.H, tuple(ctx.ACTION_DIMS), tuple(TP.ACTION_DIMS),
                                    ctx.LEGS_D, TP.LEGS_D))
    pol = TP.Policy()
    if ctx.MA_ON:
        TP.add_move_aim(pol, ctx.MA_CK[0])
    elif ctx.MA_CK[1]:
        raise SystemExit("NOT STARTED: the start save has the movement-and-aim part and the settings say move_aim false")
    pol.hold_targets = ctx.HOLD_T
    pol = pol.to(dev)
    with torch.no_grad():
        for k_, v_ in ctx.LEGS_SD.items():
            pol.state_dict()[k_].copy_(torch.from_numpy(np.asarray(v_)))
    pol.legs.requires_grad_(True)
    torch.backends.cudnn.allow_tf32 = False
    warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")
    with torch.no_grad():
        pol.pi.bias[sum(ctx.ACTION_DIMS[:6])] += 3.0
    ctx.pol = pol
    ctx.opt = torch.optim.Adam([
        p_ for n_, p_ in pol.named_parameters()
        if not n_.startswith("legs.")
        and not n_.startswith(ctx.UNI_PFX) and not n_.startswith(ctx.BRAIN_PFX)
        and not n_.startswith("attn.btok_") and not (ctx.H2 and n_.startswith("head2."))
        and n_ != "rdr_emb" and not n_.startswith("vr.")
        and not n_.startswith(("near.", "via.", "vpi.", "vpw.", "h2vw.", "h2vc.", "vwm."))
        and not n_.startswith(TP.MOVE_AIM_PFX)
    ], lr=a.lr, eps=1e-5)
    ctx.RDR_OPT_CK = None
    ctx.opt.add_param_group({"params": [p_ for n_, p_ in pol.named_parameters() if n_.startswith(ctx.UNI_PFX)],
                             "lr": a.lr * a.legs_door_lr_scale, "lr_scale": a.legs_door_lr_scale})
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    ctx.opt.add_param_group({"params": list(pol.legs.parameters()), "lr": a.lr * a.legs_learn, "lr_scale": a.legs_learn})
    ctx.LEGS_GROUP = len(ctx.opt.param_groups) - 1
    ctx.GROUP_NAMES = []
    _setup_opt_groups(ctx)
    ctx.TURN_MID_G = [min(1.0, max(0.0, float(a.turn_mid_g)))]
    pol.turn_mid_g = ctx.TURN_MID_G[0]
    _resume_checkpoint(ctx)
    ctx.trk_group()
    ctx.trz_group()
    ctx.v41_group()
    ctx.h2_group()
    ctx.wpn_group()
    ctx.ma_group()
    ctx.DICE_IN_FORCE = [float(a.aim_dice_memory_ms)]
    ctx.CTL_OPT = ({n_: torch.optim.Adam(pol.control[n_].parameters(), lr=a.control_lr) for n_ in control_.names(ctx.CTL_L)}
                   if ctx.CTL_ON else None)

