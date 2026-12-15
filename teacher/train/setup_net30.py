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
        """a league file (or the save) into net: the parts the league's older anchors lack made as a network without them plays
        (their last layers at zero): the slow plan (anchors b11, b12d, v060_end), the tracker (13b to 21d), the whole item picker
        (b11, b12d, v060_end), its weapon part (13b and those three); 22a90's outlook and desc parts left out"""
        if head2_.has_plan(getattr(net, "head2", None)) and "head2.plan.l3.weight" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                if k_.startswith("plan.") or k_ in ("pull_g", "pull_h"):
                    sd["head2." + k_] = torch.zeros_like(v_) if (k_.startswith("plan.l3.") or k_ in ("pull_g", "pull_h")) else v_
        if getattr(getattr(net, "head2", None), "trk", None) is not None and "head2.trk.l3.weight" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                if k_.startswith("trk."):
                    sd["head2." + k_] = torch.zeros_like(v_) if k_.startswith("trk.l3.") else v_
        if getattr(net, "head2", None) is not None and "head2.gate" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                sd["head2." + k_] = torch.zeros_like(v_) if k_.startswith(("plan_in.", "target.", "gate")) else v_
        if head2_.has_weapon(getattr(net, "head2", None)) and "head2.wsc.weight" not in sd:
            sd = dict(sd)
            for k_, v_ in net.head2.state_dict().items():
                if k_.startswith(("winp.", "wsc.", "wadd")):
                    sd["head2." + k_] = torch.zeros_like(v_)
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


# (3.0f, stage S5; PRINCIPLES 6, card 3f) every tensor 3.0f adds learns in an optimizer group of its own, added after the groups a 3.0d or
# 3.0e opt.pt holds (so that file loads as it is and every new tensor starts with zero moments): the side part ("side."), the movement-and-
# aim part's version-3 block ("move_aim.v3."), the brain's new readout layers and inputs ("ahead.x30f.", "belief.shots."), the item picker's
# item facts' layer ("head2.xinp."). Each name, its prefix and its rate's scale:
F30_GROUPS = (("f30_side", ("side.",), "lr"), ("f30_v3", ("move_aim.v3.",), "lr"), ("f30_ahead", ("ahead.x30f.",), "track_lr_scale"),
              ("f30_shots", ("belief.shots.",), "belief_lr_scale"), ("f30_h2x", ("head2.xinp.",), "head2_lr_scale"))
F30_PFX = tuple(p_ for _, ps_, _ in F30_GROUPS for p_ in ps_)


def _not_f30(pfx_full, named):
    """the parameters of `named` ((full name, p)) outside 3.0f's own groups"""
    return [p_ for n_, p_ in named if not n_.startswith(F30_PFX)]


def _setup_opt_groups(ctx):
    a, pol, opt = ctx.a, ctx.pol, ctx.opt
    ctx.TRK_GROUP, ctx.TRZ_GROUP, ctx.V41_GROUP = [False], [False], [False]
    ctx.H2_GROUP, ctx.WPN_GROUP, ctx.MA_GROUP = [False], [False], [False]
    ctx.N_V41 = int(ctx.BTOK) + int(ctx.AH)
    ctx.WPN = ctx.H2 and head2_.has_weapon(pol.head2)

    def trk_group():
        if ctx.TRK and not ctx.TRK_GROUP[0]:
            opt.add_param_group({"params": list(pol.track.parameters()), "lr": a.lr * a.track_lr_scale, "lr_scale": a.track_lr_scale})
            ctx.GROUP_NAMES.append("trk")
            if ctx.BEL:
                opt.add_param_group({"params": _not_f30(None, [("belief." + n_, p_) for n_, p_ in pol.belief.named_parameters()]),
                                     "lr": a.lr * ctx.BEL_LR, "lr_scale": ctx.BEL_LR})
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
                opt.add_param_group({"params": _not_f30(None, [("ahead." + n_, p_) for n_, p_ in pol.ahead.named_parameters()]),
                                     "lr": a.lr * ctx.AH_LR, "lr_scale": ctx.AH_LR})
                ctx.GROUP_NAMES.append("ahead")
            ctx.V41_GROUP[0] = True

    def h2_group():
        if ctx.H2 and not ctx.H2_GROUP[0]:
            opt.add_param_group({"params": [p_ for n_, p_ in pol.head2.named_parameters()
                                            if not n_.startswith(("winp.", "wsc.", "plan.", "trk.", "xinp."))],   # (their own groups or Adams)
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
            opt.add_param_group({"params": _not_f30(None, [("move_aim." + n_, p_) for n_, p_ in pol.move_aim.named_parameters()]),
                                 "lr": a.lr, "lr_scale": 1.0})
            ctx.GROUP_NAMES.append("move_aim")
            ctx.MA_GROUP[0] = True

    def f30_group(name):                                     # (3.0f, stage S5) one of F30_GROUPS, where the network holds its tensors
        def add():
            if name in ctx.GROUP_NAMES:
                return
            pfx_, sc_ = next((ps_, sc_) for n_, ps_, sc_ in F30_GROUPS if n_ == name)
            ps = [p_ for n_, p_ in pol.named_parameters() if n_.startswith(pfx_)]
            if not ps:
                return
            scale = 1.0 if sc_ == "lr" else float(getattr(a, sc_))
            opt.add_param_group({"params": ps, "lr": a.lr * scale, "lr_scale": scale})
            ctx.GROUP_NAMES.append(name)
        return add

    ctx.trk_group, ctx.trz_group, ctx.v41_group, ctx.h2_group = trk_group, trz_group, v41_group, h2_group
    ctx.wpn_group, ctx.ma_group = wpn_group, ma_group
    ctx.f30_groups = {n_: f30_group(n_) for n_, _, _ in F30_GROUPS}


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
    ctx.F30_ANCHOR_CK = ck.get("f30_anchor")                # (3.0f, stage S5: where the pulled parts started, as the save holds it)
    ctx.RDR_OPT_CK = ck.get("rdr_opt")                      # (the rail drill's vector never plays or learns: no drill runs; its weights
    #                                                          and its optimiser's state are kept in the saves as they are, W-073)
    op_ = os.path.join(out, "opt.pt")
    if os.path.exists(op_):
        os_ = torch.load(op_, weights_only=False, map_location=dev)
        os_.pop("via_opt", None)
        names_ = os_.pop("names", None) if isinstance(os_, dict) else None
        if names_ is not None:
            fn_ = dict(trk=ctx.trk_group, bel=ctx.trk_group, trz=ctx.trz_group, btok=ctx.v41_group, ahead=ctx.v41_group,
                       h2=ctx.h2_group, wpn=ctx.wpn_group, move_aim=ctx.ma_group, **ctx.f30_groups)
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


def _f30_start(ctx):
    """(3.0f, stage S5; BUILD.md ANSWERS 5, card 3f) the old weapon rows held: their Adam first moments zeroed (with no gradient reaching
    them they then never move); the anchors of the pulls toward where each part started: the file's own (saved "f30_anchor") where it holds
    them, else the weights as loaded (the run's start)"""
    pol, opt = ctx.pol, ctx.opt
    from teacher import side30f as SF_
    st_ = opt.state.get(pol.pi.weight)
    with torch.no_grad():
        for p_ in (pol.pi.weight, pol.pi.bias):
            m_ = opt.state.get(p_, {}).get("exp_avg")
            if m_ is not None:
                m_[SF_.HAND_O:SF_.HAND_O + SF_.HAND_D].zero_()
    del st_
    anc = getattr(ctx, "F30_ANCHOR_CK", None) or {}
    ctx.F30_ANCHOR = {}
    for n_, p_ in pol.named_parameters():
        if n_.startswith(F30_PULL_PFX + G30_AIM_PULL_PFX + G30_FIRE_PULL_PFX):
            a_ = anc.get(n_)
            ctx.F30_ANCHOR[n_] = (a_.to(p_.device, p_.dtype).clone() if a_ is not None and tuple(a_.shape) == tuple(p_.shape)
                                  else p_.detach().clone())
    for n_, p_ in (("pi.weight", pol.pi.weight), ("pi.bias", pol.pi.bias)):   # (3.0g H1) the policy's turn and pitch rows' start (their
        for k_, rows_ in ((G30_PI_ANCHOR[n_], PI_AIM_ROWS), (G30_WKEY_ANCHOR[n_], WKEY_ROWS)):   # pull) and its frozen weapon key rows'
            r_ = p_.detach()[rows_]                          # (the readout of their distance from the start: 0)
            a_ = anc.get(k_)
            ctx.F30_ANCHOR[k_] = (a_.to(p_.device, p_.dtype).clone() if a_ is not None and tuple(a_.shape) == tuple(r_.shape)
                                  else r_.clone())


# (3.0f, stage S5; card 3f, BUILD.md ANSWERS 3) the parts a signal reached that pay a pull toward where they started (decoupled, after each
# step: p -= lr x f30_read_pull x (p - its start)): the side part's reading layers, his own facts' layer, its add to his memory and the
# every-frame part; the four reading layers of the version-3 block; the item picker's target layer (3.0f's weapon price reached it; 3.0g
# deleted that term and kept the pull: the usual pay trains the layer). (3.0g G0: the dodge's three, the keys head, the movement part's gate
# and motor layers, pulled only on updates whose rollout had the dodge's label, left with the label)
F30_PULL_PFX = ("side.rows.", "side.erows.", "side.sit.", "side.town.", "side.mem.", "side.efp_z.", "side.efp_w.", "side.efp_out.",
                "move_aim.v3.read_keys.", "move_aim.v3.read_aim.", "move_aim.v3.read_hold.", "move_aim.v3.read_click.", "head2.target.")
# (3.0g, stage G0, corrected in G3 (BUILD.md, the changes after Gemini's review); docs/runs/3.0g/CARD.md section 4, PRINCIPLES 6.3) every
# layer that writes the aim's scores, shared and per-weapon, pulled toward where it started (p -= lr x g30_aim_pull x (p - its start), after
# each step): its hidden layer and shared final layer, its hidden layer's weight on the weapon row, the nine per-weapon final layers, the
# version-3 aim reading layer. Their anchors are kept with the others (F30_ANCHOR, the save's "f30_anchor")
G30_AIM_PULL_PFX = ("move_aim.aim.", "move_aim.wrow.aim_in", "move_aim.wrow.aim_w", "move_aim.wrow.aim_b", "move_aim.v3.read_aim.")
# (3.0g H1; BUILD.md "The second build", H1: the hold trigger's fire add, move_aim.fire and the per-weapon fire layers, pulled toward where
# they started: p -= lr x g30_fire_pull x (p - its start), after each step, every step)
G30_FIRE_PULL_PFX = ("move_aim.fire.", "move_aim.wrow.fire_in", "move_aim.wrow.fire_w", "move_aim.wrow.fire_b")
# (3.0g H1) the policy's last layer's turn and pitch rows (outputs 3 and 4: rows 9 .. 104) pulled toward where they started at
# g30_pi_aim_pull, every step; their start kept in F30_ANCHOR under these names (not a parameter's name: no other rule reads them). The
# weapon key rows (HAND_O .. HAND_O + HAND_D) are frozen (ppo_epoch30.freeze_rows); their start is kept for the readout of their distance
PI_AIM_ROWS = slice(9, 105)
WKEY_ROWS = slice(107, 117)
G30_PI_ANCHOR = {"pi.weight": "g30.pi_aim.weight", "pi.bias": "g30.pi_aim.bias"}
G30_WKEY_ANCHOR = {"pi.weight": "g30.pi_wkey.weight", "pi.bias": "g30.pi_wkey.bias"}
# (3.0g G3; BUILD.md, the owner's answers: "the chooser's add carries a pull toward zero") the chooser's last layer, the one that writes its
# scores onto the weapon key (it starts at zero): p -= lr x g30_chooser_pull x p after each step
G30_CHOOSER_PFX = ("move_aim.v3.ch_out.",)


def setup_net(ctx):
    """Build Policy, optimizer, named groups, and resume policy.pt / opt.pt."""
    a, dev = ctx.a, ctx.dev
    ctx.load_net = _make_load_net(ctx)
    for k_ in ("ATT", "TRK_L", "BEL_L", "TRZ_L", "AH_L", "CTL_L", "H2L", "RF_L", "UNI"):   # the trainer's layouts are the network's
        t_ = ctx.NET_LAYOUTS[k_]                             # (the save's; its legs_unify holds three dials torch_policy plays at 0 only)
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
    pol = TP.Policy(ctx.NET_LAYOUTS)                         # (3.0f, F-04: the network holds its own layouts)
    from teacher import policy_check as PC_
    pol.parts = tuple(pol.parts) + PC_.parts_30f(pol)        # (3.0f S4b: the brain's and the item picker's 3.0f parts its layouts hold, as net_of)
    ctx.UGM = TP.ugm_for(pol, dev)
    if ctx.MA_ON:
        TP.add_move_aim(pol, ctx.MA_CK[0])
    elif ctx.MA_CK[1]:
        raise SystemExit("NOT STARTED: the start save has the movement-and-aim part and the settings say move_aim false")
    pol.hold_targets = ctx.HOLD_T
    pol.absent_on = ctx.ABSENT_ON                            # (3.0e, change 19) his own ABSENT_TARGET_MASK: the settings file's, written into his saves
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
        and n_ != "rdr_emb" and not n_.startswith(TP.MOVE_AIM_PFX) and not n_.startswith(F30_PFX)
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
    ctx.WKEY_RULE = TP.wkey_rule(ctx.E_.STATEMENT, ctx.obs_mean, ctx.obs_var)   # (3.0e, card 4) the weapon keys' mask on the rollout's norm
    pol.wkey_rule = ctx.WKEY_RULE if ctx.WKEY_MASK else None  # (his own WEAPON_KEY_MASK: the settings file's, written into his saves)
    ctx.trk_group()
    ctx.trz_group()
    ctx.v41_group()
    ctx.h2_group()
    ctx.wpn_group()
    ctx.ma_group()
    for f_ in ctx.f30_groups.values():                       # (3.0f, stage S5: the new tensors' groups, zero moments where opt.pt had none)
        f_()
    ctx.F30 = bool(pol.plays_f30())
    if ctx.F30:
        _f30_start(ctx)
    ctx.DICE_IN_FORCE = [float(a.aim_dice_memory_ms)]
    ctx.CTL_OPT = ({n_: torch.optim.Adam(pol.control[n_].parameters(), lr=a.control_lr) for n_ in control_.names(ctx.CTL_L)}
                   if ctx.CTL_ON else None)

