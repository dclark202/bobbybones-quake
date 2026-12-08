"""Policy construction, named optimizer groups, checkpoint resume (including rdr_opt), and dial checks."""
import os
import warnings

import numpy as np
import torch

from teacher import control as control_
from teacher import head2 as head2_
from teacher import torch_policy as TP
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
        if ctx.UNI_ON:
            add_ = {}
            if getattr(net, "legs_door", None) is not None and "legs_door.weight" not in sd:
                add_.update({"legs_door." + k_: torch.zeros_like(v_) for k_, v_ in net.legs_door.state_dict().items()})
            add_.update({k_: torch.zeros_like(v_) for k_, v_ in net.state_dict().items()
                         if k_.startswith(("legs_gate.", "legs_motor.", "legs_res_a.", "legs_res.")) and k_ not in sd})
            if add_:
                sd = dict(sd, **add_)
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


def fixed_dials(ctx, where, **d):
    bad_ = {k_: v_ for k_, v_ in d.items() if float(v_) != float(ctx.FIXED_DIALS[k_])}
    if bad_:
        raise SystemExit("{}: dials at values 3.0c's network (teacher.torch_policy) does not play: {} (it plays {})".format(
            where, bad_, {k_: ctx.FIXED_DIALS[k_] for k_ in bad_}))


def learner_dials(ctx, where):
    a = ctx.a
    fixed_dials(ctx, where, legs_g=ctx.LEGS_G_[0], door_g=ctx.DOOR_G_[0], legs_yaw_g=ctx.LEGS_YAW_G[0],
                legs_yaw_gate=ctx.LEGS_YAW_GATE_G[0], legs_look_fade=ctx.LEGS_LOOK_FADE_G[0], legs_smooth_m=ctx.LEGS_SMOOTH_M[0],
                mid_bias_level=ctx.MID_BIAS_LEVEL_G[0], unmap_fade=ctx.UNMAP_FADE_G[0], legs_pos_yaw=ctx.LEGS_POS_YAW_G[0],
                legs_soft_floor=ctx.LEGS_SOFT_FLOOR_G[0], sfade=a.sfade, clean_fade=a.clean_fade, w24=ctx.W24_GV[0])


def _setup_opt_groups(ctx):
    a, pol, opt = ctx.a, ctx.pol, ctx.opt
    ctx.TRK_GROUP, ctx.TRZ_GROUP, ctx.V41_GROUP = [False], [False], [False]
    ctx.H2_GROUP, ctx.KEEP_GROUP, ctx.KQ_GROUP = [False], [False], [False]
    ctx.CMB_GROUP, ctx.INS_GROUP, ctx.WPN_GROUP, ctx.MA_GROUP = [False], [False], [False], [False]
    ctx.N_V41 = int(ctx.BTOK) + int(ctx.AH)
    ctx.KEEP, ctx.KQ, ctx.INSL = False, False, False
    ctx.CMB = ctx.H2 and head2_.has_cmb(pol.head2)
    ctx.FIRE = ctx.H2 and head2_.has_fire(pol.head2)
    ctx.WPN = ctx.H2 and head2_.has_weapon(pol.head2)
    ctx.FCR = ctx.H2 and head2_.has_fire(pol.head2) and a.head2_fpg >= 0
    ctx.WCR = ctx.H2 and a.head2_wpg >= 0
    assert not ctx.WPN or ctx.WCR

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

    def keep_group():
        if ctx.KEEP and not ctx.KEEP_GROUP[0]:
            opt.add_param_group({"params": list(pol.head2.keep.parameters()), "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            ctx.GROUP_NAMES.append("keep")
            ctx.KEEP_GROUP[0] = True

    def keepq_group():
        if ctx.KQ and not ctx.KQ_GROUP[0]:
            opt.add_param_group({"params": list(pol.head2.keepq.parameters()), "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            ctx.GROUP_NAMES.append("keepq")
            ctx.KQ_GROUP[0] = True

    def cmb_group():
        if (ctx.CMB or ctx.FIRE) and not ctx.CMB_GROUP[0]:
            ps_ = ([p_ for n_, p_ in pol.head2.named_parameters() if n_.startswith(("ok_", "op_"))] if ctx.CMB else []) + \
                  (list(pol.head2.fsc.parameters()) if ctx.FIRE else [])
            opt.add_param_group({"params": ps_, "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            ctx.GROUP_NAMES.append("cmb")
            ctx.CMB_GROUP[0] = True

    def ins_group():
        if ctx.INSL and not ctx.INS_GROUP[0]:
            opt.add_param_group({"params": head2_.ins_params(pol.head2), "lr": a.lr * a.head2_lr_scale, "lr_scale": a.head2_lr_scale})
            ctx.GROUP_NAMES.append("ins")
            ctx.INS_GROUP[0] = True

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
    ctx.keep_group, ctx.keepq_group, ctx.cmb_group, ctx.ins_group = keep_group, keepq_group, cmb_group, ins_group
    ctx.wpn_group, ctx.ma_group = wpn_group, ma_group


def _resume_checkpoint(ctx):
    a, pol, opt, dev, out = ctx.a, ctx.pol, ctx.opt, ctx.dev, ctx.out
    ctx.obs_mean, ctx.obs_var, ctx.obs_count = np.zeros(ctx.OBS_DIM), np.ones(ctx.OBS_DIM), 1e-4
    ctx.elapsed0 = 0.0
    if not os.path.exists(os.path.join(out, "policy.pt")):
        return
    ck = torch.load(os.path.join(out, "policy.pt"), weights_only=False, map_location=dev)
    ctx.load_net(pol, ck["model"])
    assert "turn_mid30" in ck
    ctx.TURN_MID_G[0] = min(1.0, max(0.0, float(dict(ck["turn_mid30"]).get("g", 0.0))))
    SAVE_DIALS = [("turn_mid_g", "turn_mid30.g", ctx.TURN_MID_G[0])]
    pol.turn_mid_g = ctx.TURN_MID_G[0]
    dial_map = (
        ("legs_smooth_m", "legs_smooth_m", ctx.LEGS_SMOOTH_M, "legs_smooth_m"),
        ("dead_tok_fade", "dead_tok_fade", ctx.DEAD_TOK_FADE_G, None),
        ("mid_bias_level", "mid_bias_level", ctx.MID_BIAS_LEVEL_G, "mid_bias_level"),
        ("unmap_fade", "unmap_fade", ctx.UNMAP_FADE_G, "unmap_fade"),
        ("legs_pos_yaw", "legs_pos_yaw", ctx.LEGS_POS_YAW_G, "legs_pos_yaw"),
        ("legs_soft_floor", "legs_soft_floor", ctx.LEGS_SOFT_FLOOR_G, "legs_soft_floor"),
        ("legs_yaw", "legs_yaw_g", ctx.LEGS_YAW_G, "legs_yaw_g"),
        ("legs_yaw_gate", "legs_yaw_gate", ctx.LEGS_YAW_GATE_G, "legs_yaw_gate"),
        ("legs_look_fade", "legs_look_fade", ctx.LEGS_LOOK_FADE_G, "legs_look_fade"),
    )
    for n_, k_, cell_, attr_ in dial_map:
        if k_ in ck:
            cell_[0] = min(1.0, max(0.0, float(ck[k_])))
            if attr_ is not None:
                setattr(pol, attr_, cell_[0])
            SAVE_DIALS.append((n_, k_, cell_[0]))
    bad_ = [(n_, v_, getattr(a, n_)) for n_, k_, v_ in SAVE_DIALS if min(1.0, max(0.0, float(getattr(a, n_)))) != v_]
    if bad_:
        raise SystemExit("REFUSED: the save {} holds dials the settings file {} names with other values: {}".format(
            os.path.join(out, "policy.pt"), a.path, ", ".join("{} save {} file {}".format(*b_) for b_ in bad_)))
    ctx.obs_mean, ctx.obs_var, ctx.obs_count = ck["obs_mean"], ck["obs_var"], ck["obs_count"]
    ctx.elapsed0 = ck.get("minutes", 0.0)
    if ctx.RDR_OPT is not None and ck.get("rdr_opt") is not None:
        ctx.RDR_OPT.load_state_dict(ck["rdr_opt"])
        print("rail drill: the drill vector's Adam loaded from policy.pt (|vector| {:.4g})".format(float(pol.rdr_emb.norm())), flush=True)
    if ctx.W24_OPT is not None and ck.get("w24_opt") is not None:
        ctx.W24_OPT.load_state_dict(ck["w24_opt"])
    op_ = os.path.join(out, "opt.pt")
    if os.path.exists(op_):
        os_ = torch.load(op_, weights_only=False, map_location=dev)
        os_.pop("via_opt", None)
        names_ = os_.pop("names", None) if isinstance(os_, dict) else None
        if names_ is not None:
            fn_ = dict(trk=ctx.trk_group, bel=ctx.trk_group, trz=ctx.trz_group, btok=ctx.v41_group, ahead=ctx.v41_group,
                       h2=ctx.h2_group, keep=ctx.keep_group, wpn=ctx.wpn_group, cmb=ctx.cmb_group, ins=ctx.ins_group,
                       keepq=ctx.keepq_group, move_aim=ctx.ma_group)
            for nm_ in names_:
                fn_[nm_]()
            assert ctx.GROUP_NAMES == list(names_), "the optimizer's groups {} are not the save's {}".format(ctx.GROUP_NAMES, list(names_))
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
    if ctx.UNI_GUIDE or ctx.UNI_GATE:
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
        if not n_.startswith("legs.") and not (ctx.HEADL and n_.startswith("head."))
        and not (ctx.UNI_ON and n_.startswith(ctx.UNI_PFX)) and not n_.startswith(ctx.BRAIN_PFX)
        and not n_.startswith("attn.btok_") and not (ctx.H2 and n_.startswith("head2."))
        and n_ != "rdr_emb" and not n_.startswith("vr.")
        and not n_.startswith(("near.", "via.", "vpi.", "vpw.", "h2vw.", "h2vc.", "w24_emb.", "w24_mot.", "vwm."))
        and not n_.startswith(TP.MOVE_AIM_PFX)
    ], lr=a.lr, eps=1e-5)
    ctx.VR_OPT = ctx.NR_OPT = ctx.VIA_OPT = ctx.VP_OPT = None
    ctx.W24_OPT = torch.optim.Adam(list((pol.w24_mot if ctx.W24_MOTOR else pol.w24_emb).parameters()), lr=a.lr, eps=1e-5) if ctx.W24_ON else None
    ctx.RDR_OPT = torch.optim.Adam([pol.rdr_emb], lr=a.lr, eps=1e-5)
    if ctx.UNI_ON:
        ctx.opt.add_param_group({"params": [p_ for n_, p_ in pol.named_parameters() if n_.startswith(ctx.UNI_PFX)],
                                 "lr": a.lr * a.legs_door_lr_scale, "lr_scale": a.legs_door_lr_scale})
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    ctx.opt.add_param_group({"params": list(pol.legs.parameters()), "lr": a.lr * a.legs_learn, "lr_scale": a.legs_learn})
    ctx.LEGS_GROUP = len(ctx.opt.param_groups) - 1
    ctx.GROUP_NAMES = []
    _setup_opt_groups(ctx)
    ctx.LEGS_YAW_G = [min(1.0, max(0.0, float(a.legs_yaw)))]
    ctx.LEGS_YAW_GATE_G = [min(1.0, max(0.0, float(a.legs_yaw_gate)))]
    ctx.LEGS_LOOK_FADE_G = [min(1.0, max(0.0, float(a.legs_look_fade)))]
    ctx.TURN_MID_G = [min(1.0, max(0.0, float(a.turn_mid_g)))]
    ctx.LEGS_SMOOTH_M = [min(1.0, max(0.0, float(a.legs_smooth_m)))]
    ctx.DEAD_TOK_FADE_G = [min(1.0, max(0.0, float(a.dead_tok_fade)))]
    ctx.MID_BIAS_LEVEL_G = [min(1.0, max(0.0, float(a.mid_bias_level)))]
    ctx.UNMAP_FADE_G = [min(1.0, max(0.0, float(a.unmap_fade)))]
    ctx.LEGS_POS_YAW_G = [min(1.0, max(0.0, float(a.legs_pos_yaw)))]
    ctx.LEGS_SOFT_FLOOR_G = [min(1.0, max(0.0, float(a.legs_soft_floor)))]
    ctx.LEGS_G_, ctx.DOOR_G_ = [1.0], [1.0]
    ctx.FIXED_DIALS = dict(legs_g=1.0, door_g=1.0, legs_yaw_g=1.0, legs_yaw_gate=0.0, legs_look_fade=0.0,
                           legs_smooth_m=TP.LEGS_SMOOTH_M, mid_bias_level=0.0, unmap_fade=0.0, legs_pos_yaw=0.0,
                           legs_soft_floor=0.0, sfade=0.0, clean_fade=0.0, w24=0.0)
    learner_dials(ctx, "the start")
    assert not a.meld_ref
    pol.turn_mid_g = ctx.TURN_MID_G[0]
    _resume_checkpoint(ctx)
    ctx.trk_group()
    ctx.trz_group()
    ctx.v41_group()
    ctx.h2_group()
    ctx.keep_group()
    ctx.wpn_group()
    ctx.cmb_group()
    ctx.ins_group()
    ctx.keepq_group()
    ctx.ma_group()
    ctx.DICE_IN_FORCE = [float(a.aim_dice_memory_ms)]
    ctx.ORDER = None
    ctx.ORDER_SAVE = {}
    ctx.CTL_OPT = ({n_: torch.optim.Adam(pol.control[n_].parameters(), lr=a.control_lr) for n_ in control_.names(ctx.CTL_L)}
                   if ctx.CTL_ON else None)
    ctx.ORD_REF = None
    ctx.ORDKL_ACC = torch.zeros(6, dtype=torch.float64, device=dev)
