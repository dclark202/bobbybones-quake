"""The update's learning: three epochs of PPO over player minibatches (run_ppo_epochs), each minibatch's loss (the
hands' PPO, values and entropy; ppo_loss30's terms), its gradients clipped by part and its optimizer steps with the decoupled decays
(_clip_and_step). Reads ctx and u; writes the network, the optimizers and u's accumulators."""
import torch
import torch.nn as nn

from teacher import side30f as SF_
from teacher import torch_policy as TP
from teacher.train import cf_loss30f as CF_
from teacher.train import ctx30
from teacher.train.ppo_loss30 import aux_loss, belief_track_loss, head2_and_teachers_loss
from teacher.train.ppo_prep30 import f30_masks, seq_pass
from teacher.train.setup_net30 import G30_AIM_PULL_PFX, G30_FIRE_PULL_PFX, G30_PI_ANCHOR, PI_AIM_ROWS
from teacher.train.setup_layout30 import head_masks


def main_params(pol, ctx):
    """the main parameters, clipped together at CLIP_MAIN (his memory, encoder, attention, pi, ...): every parameter but the movement-and-
    aim part's, the aux heads', the legs door's, the legs', the brain's and (3.0g G0) the side part's, each clipped on its own"""
    return [p_ for n_, p_ in pol.named_parameters()
            if not n_.startswith(TP.MOVE_AIM_PFX) and not n_.startswith("aux.")
            and not n_.startswith(ctx.UNI_PFX) and not n_.startswith("legs.")
            and not n_.startswith(ctx.BRAIN_PFX) and not n_.startswith(SF_.SIDE_PFX)]


def clip_side(pol, limit):
    """(3.0g G0; docs/runs/3.0g/CARD.md section 4) the side part's gradient (its weights "side.*": the reading layers, his own facts' layer,
    its add to his memory, the every-frame part) clipped on its own to norm `limit` -> its norm before the clip (None: no side part)"""
    ps = [p_ for n_, p_ in pol.named_parameters() if n_.startswith(SF_.SIDE_PFX)]
    if not ps:
        return None
    return nn.utils.clip_grad_norm_(ps, float(limit))


def _clip_and_step(ctx, u):
    """Clip per-component gradients cleanly, restore head2 grads, step the optimizers."""
    pol = ctx.pol
    H2GR_ = None
    if ctx.H2:
        if ctx.H2FZ is not None:
            ctx.H2FZ.drop_grads()
        _h2_clip_ps = list(pol.head2.parameters())
        u.h2_acc[7] += nn.utils.clip_grad_norm_(_h2_clip_ps, 0.5).detach().double()
        u.h2_acc[8] += 1.0
        H2GR_ = [p_.grad for p_ in pol.head2.parameters()]
        for p_ in pol.head2.parameters():
            p_.grad = None
    if not ctx.LEGS_SAID:
        ctx.LEGS_SAID.append(sum(int(p_.grad is not None and bool(p_.grad.abs().sum() > 0)) for p_ in pol.legs.parameters()))
        print("legs inside: the first backward reached {} of the branch's {} tensors (learning: all)".format(
            ctx.LEGS_SAID[0], len(list(pol.legs.parameters()))), flush=True)
    u.ll_acc[6] += ctx30.FV_(nn.utils.clip_grad_norm_(pol.legs.parameters(), 0.5))
    u.ll_acc[7] += 1.0
    nn.utils.clip_grad_norm_([p_ for n_, p_ in pol.named_parameters() if n_.startswith(ctx.UNI_PFX)], 0.5)
    if ctx.TRK:
        nn.utils.clip_grad_norm_(pol.track.parameters(), 0.5)
    if ctx.BEL:
        nn.utils.clip_grad_norm_(pol.belief.parameters(), 0.5)
    if ctx.TRZ:
        nn.utils.clip_grad_norm_(pol.trackz.parameters(), 0.5)
    if ctx.AH:
        nn.utils.clip_grad_norm_(pol.ahead.parameters(), 0.5)
    if ctx.MA_ON:
        u.MA_ACC[5] += nn.utils.clip_grad_norm_(pol.move_aim.parameters(), 0.5).double()
        u.MA_ACC[6] += 1.0
    side_ = clip_side(pol, float(ctx.a.g30_side_clip))     # (3.0g G0) the side part clipped on its own, out of the main step limit
    if side_ is not None:
        u.CLIP_SIDE_ = side_                                 # (its norm before the clip: the readout)
    u.CLIP_MAIN_ = nn.utils.clip_grad_norm_(main_params(pol, ctx), CLIP_MAIN)   # (its norm before the clip: 3.0f's readout of whether it binds)
    nn.utils.clip_grad_norm_(pol.aux.parameters(), 0.5)
    if H2GR_ is not None:
        for p_, g_ in zip(pol.head2.parameters(), H2GR_):
            p_.grad = g_
    ctx.opt.step()                                           # (3.0e, cards 5 and 16: no decoupled decay of his target rows, the item
    #                                                          picker's target scores or the weapon key's rows; h2_l2 decays the fight lever's
    #                                                          net, aux_fight30, and the slow plan, metrics30)


# ---- (3.0f, stage S5; 3.0g G0) the aim signal's pieces, the decays after the step
def _rows(ctx, u, chunk, hidden=False):
    """the aim label's judged rows (cfa) for the seats of `chunk`: t, i (their place in the chunk), their grids, errors, weapons, (ex_3.0_2)
    kinds and lags; hidden: (ex_3.0_3) the rockets' rows at a hidden enemy, a signal of their own; else every other row"""
    R_ = u.F30L.get("cfa_rows")
    if R_ is None:
        return None
    pos = torch.full((ctx.N,), -1, dtype=torch.long)
    pos[ctx30.hchunk(ctx, chunk)] = torch.arange(len(chunk))
    i_ = pos[R_["seat"]]
    k_ = torch.nonzero((i_ >= 0) & ((R_["kind"] == CF_._rocket_consts()[1]) == bool(hidden)), as_tuple=True)[0]
    if len(k_) == 0:
        return None
    dev = ctx.dev
    out = dict(t=R_["t"][k_].to(dev), i=i_[k_].to(dev), et=R_["err_turn"][k_].to(dev).float(), ep=R_["err_pitch"][k_].to(dev).float())
    nt_, np_ = out["et"].shape[-1], out["ep"].shape[-1]
    out["hits"] = CF_.unpack_bits(R_["hits"][k_].to(dev), nt_ * np_).reshape(-1, nt_, np_)
    out["weapon"] = R_["weapon"][k_].to(dev)
    out["kind"] = R_["kind"][k_].to(dev).long()             # (ex_3.0_2) the row's kind (cf_aim: today's rule, the rail's flick, the pre-aim)
    out["lag"] = R_["lag"][k_].to(dev).long()               # ... and its shot frame's lag (2: a shot now, the every-frame part's lesson)
    sp_all = torch.isin(R_["weapon"].long(), torch.as_tensor(CF_.SPREAD_W))   # (3.0g G2) the spread weapons' rows: the share that hits
    if bool(sp_all.any()):
        at_ = torch.cumsum(sp_all.long(), 0) - 1             # (each spread row's place among R_["hitp"]'s rows)
        sk_ = sp_all[k_]
        if bool(sk_.any()):
            hp_ = R_["hitp"][at_[k_][sk_]].to(dev).float().div(255.0).reshape(-1, nt_, np_)
            out["hits"][sk_.to(dev)] = hp_.to(out["hits"].dtype)
    rk_all = torch.isin(R_["kind"].long(), torch.as_tensor(CF_._rocket_consts()[:2]))   # (ex_3.0_3) the rocket launcher's rows: the points each cell's rocket deals
    if bool(rk_all.any()):
        at_ = (torch.cumsum(rk_all.long(), 0) - 1)[k_][rk_all[k_]]   # (each rocket row's place among R_["dealt"]'s rows)
        if len(at_):
            out["rocket"] = dict(dealt=R_["dealt"][at_].to(dev).reshape(-1, nt_, np_), own=R_["own"][at_].to(dev).reshape(-1, nt_, np_),
                                 dw=R_["rk_dw"][at_].to(dev), tw=R_["rk_tw"][at_].to(dev))
    return out


def _click_rows(ctx, u, chunk, hidden=False):
    """(3.0g-nc) the click label's labelled rows (cf_loss30f.click_rows, u.CLICK_ROWS) for the seats of `chunk`: t, i (their place in the
    chunk), vf, vh; hidden: (ex_3.0_3) the rockets' rows at a hidden enemy; else every other row"""
    R_ = getattr(u, "CLICK_ROWS", None)
    if R_ is None:
        return None
    pos = torch.full((ctx.N,), -1, dtype=torch.long)
    pos[ctx30.hchunk(ctx, chunk)] = torch.arange(len(chunk))
    i_ = pos[R_["seat"]]
    k_ = torch.nonzero((i_ >= 0) & (R_["hid"] == bool(hidden)), as_tuple=True)[0]
    if len(k_) == 0:
        return None
    dev = ctx.dev
    return dict(t=R_["t"][k_].to(dev), i=i_[k_].to(dev), vf=R_["vf"][k_].to(dev), vh=R_["vh"][k_].to(dev))


def f30_pieces(ctx, u, chunk, ds, A, hm, wgt, wsum, a_lp, lg=None):
    """the aim signal's inputs on this minibatch (cf_loss30f.signal_loss): the turn's and the pitch's odds, the played values' ratios
    against the proximal pass, the judged rows of these seats, the aim's add recomputed from his memory UNDER the gradient (owner 12-13:
    the signal trains his memory, its encoder, attention and GRU, and the side part's add to it; the bounding is measured on the scores),
    the every-frame part's answers (its lesson); (3.0g-nc) the click label's: the fire output's odds and ratio, its labelled rows of these
    seats, the fire output's two scores as the learner recomputed them under the gradient (lg: seq_pass's scores; on a labelled frame they are
    the click trigger's own, move_aim.with_fire_v3)"""
    pol, f3 = ctx.pol, u.F3X[0]
    P = {j: ds[j].probs for j in (CF_.TURN_J, CF_.PITCH_J, CF_.FIRE_J)}
    r = {j: (ds[j].log_prob(A[..., j]).detach() - u.LPJ_PX[:, chunk, j]).clamp(max=30.0).exp() for j in P}
    hs_d = f3["hs"]                                          # (his memory, under the gradient: owner 12-13)
    aim_d = pol.move_aim.aim_add(hs_d, f3["p11"], f3["row"], f3["wpn"], f3["rd"])
    hm1 = {j: (torch.ones_like(wgt) if hm[j] is None else hm[j]) for j in P}
    adds = dict(aim=aim_d)
    if lg is not None:
        o5 = sum(ctx.ACTION_DIMS[:CF_.FIRE_J])
        adds["click"] = lg[..., o5:o5 + ctx.ACTION_DIMS[CF_.FIRE_J]]
    return dict(P=P, r=r, A=A, hm1=hm1, wgt=wgt, wsum=wsum, a_lp=a_lp, rows=dict(aim=_rows(ctx, u, chunk), click=_click_rows(ctx, u, chunk),
                          **(dict(aim_hidden=_rows(ctx, u, chunk, True), click_hidden=_click_rows(ctx, u, chunk, True)) if ctx.a.lesson_hidden_rockets else {})),
                adds=adds, efp=f3["efp"])


CLIP_MAIN = 0.5                                              # the global clip of the main parameters' gradient (his memory, encoder, attention, pi)


def _f30_memory_push(ctx, pg, sig):
    """(owner 12-13) the gradient norm on his memory's parameters (the GRU, the encoder, the attention: one number each) from the usual
    pay's PPO term alone and from the aim signal, on this minibatch: two extra backward passes through its graph"""
    pol = ctx.pol
    parts = dict(gru=list(pol.gru.parameters()), enc=list(pol.enc.parameters()), attn=[p_ for n_, p_ in pol.attn.named_parameters()
                                                                                        if not n_.startswith("btok_")])
    out = {}
    for nm, x_ in (("usual", pg), ("signals", sig)):
        out[nm] = {}
        for k_, ps_ in parts.items():
            g_ = torch.autograd.grad(x_, ps_, retain_graph=True, allow_unused=True) if x_.requires_grad else [None] * len(ps_)
            out[nm][k_] = float(sum(float((gg_.double() ** 2).sum()) for gg_ in g_ if gg_ is not None)) ** 0.5   # (on the host: a number)
    out["ratio"] = {k_: (round(out["signals"][k_] / out["usual"][k_], 4) if out["usual"][k_] > 0 else None) for k_ in parts}
    return out


def _aim_budget(ctx, u, chunk, ds, A, hm, iw):
    """(3.0g G3; H1, BUILD.md "The second build" and the design session's decision of W-199: the budget on a window of the update's
    minibatches, not one minibatch) the aim label's budget: (stop turn, stop pitch) for this minibatch. Each minibatch measures the output's
    move within the update on its frames (the mean fall of its log-chance of the played values against the played weights, under the
    importance and frame weights, as the per-output move readout kl_heads). The weighted mean of the last g30_aim_budget_window minibatches'
    measures (each weighted by its frames' summed weight) is the budget's test: once that many have run in the update, past
    g30_aim_budget_turn / _pitch, the label stops on that output for the rest of the update. A mean since the update's start would read
    low: the first minibatches of an update have barely moved"""
    a = ctx.a
    W = int(a.g30_aim_budget_window)
    with torch.no_grad():
        for k, (j, b) in enumerate(((CF_.TURN_J, float(a.g30_aim_budget_turn)), (CF_.PITCH_J, float(a.g30_aim_budget_pitch)))):
            if u.AIM_STOP[k] is not None:
                continue
            w_ = iw * (1.0 if hm[j] is None else hm[j])
            ws = float(w_.sum())
            if ws <= 0.0:
                continue
            kl = float(((u.LPJ_PX[:, chunk, j] - ds[j].log_prob(A[..., j])) * w_).sum() / ws)
            u.AIM_WIN[k].append((kl * ws, ws))
            del u.AIM_WIN[k][:-W]
            u.AIM_MB_MAX[k] = max(u.AIM_MB_MAX[k], kl)
            if len(u.AIM_WIN[k]) < W:
                continue
            mean = sum(x for x, _ in u.AIM_WIN[k]) / sum(y for _, y in u.AIM_WIN[k])
            u.AIM_MOVE[k] = mean
            u.AIM_WMAX[k] = max(u.AIM_WMAX[k], mean)
            if mean > b:
                u.AIM_STOP[k] = u.MB_I
    return (u.AIM_STOP[0] is not None, u.AIM_STOP[1] is not None)


def _memory_cap(ctx, u, pg, sig, hs, cap, acc="G30_MEM"):
    """(3.0g G3; H1) a label's push on his memory (its gradient on his memory hs) at most `cap` (g30_mem_cap) x the usual pay's (pg's
    gradient on hs): above it, an added term scales that label's gradient into his memory down to the cap (its gradient on the parts it
    reaches after his memory is untouched). Each label capped on its own (the aim label's readout u.G30_MEM, 3.0g-nc's click label's
    u.G30_MEM_CLICK, ex_3.0_3's hidden enemy's two u.G30_MEM_HID[name]: acc): its push before the cap, after it, the usual's, minibatches capped, minibatches -> the added term (0: not
    capped)"""
    if not (torch.is_tensor(sig) and sig.requires_grad):
        return 0.0
    gs = torch.autograd.grad(sig, hs, retain_graph=True, allow_unused=True)[0]
    if gs is None:
        return 0.0
    gu = torch.autograd.grad(pg, hs, retain_graph=True, allow_unused=True)[0]
    ns, nu = float(gs.norm()), (float(gu.norm()) if gu is not None else 0.0)
    c = min(1.0, float(cap) * nu / ns) if ns > 0 else 1.0
    add_ = torch.tensor([ns, ns * c, nu, float(c < 1.0), 1.0], dtype=torch.float64)
    if acc in getattr(u, "G30_MEM_HID", {}):
        u.G30_MEM_HID[acc] += add_
    else:
        setattr(u, acc, getattr(u, acc) + add_)
    if c >= 1.0:
        return 0.0
    return (hs * ((c - 1.0) * gs).detach()).sum()


def _aim_pull_rows(n_, p_, ran):
    """(3.0g H1: the aim pull runs only while the aim label runs on that output) which of an aim layer's weights the pull moves this step:
    None (none), True (all) or a mask the shape of p_. The final layers' rows split by output (the shared one's rows 0 .. 60 turn, 61 .. 95
    pitch; the per-weapon ones' second axis the same): a row is pulled where the label ran on its output; the hidden layers (they serve
    both) where it ran on either. ran: (turn, pitch)"""
    if not (ran[0] or ran[1]):
        return None
    if ran[0] and ran[1]:
        return True
    nt = CF_.N_TURN
    if n_ in ("move_aim.aim.2.weight", "move_aim.aim.2.bias"):
        m = torch.zeros(p_.shape[0], dtype=torch.bool, device=p_.device)
        m[:nt] = bool(ran[0])
        m[nt:] = bool(ran[1])
        return m.reshape((-1,) + (1,) * (p_.dim() - 1)).expand_as(p_)
    if n_ in ("move_aim.wrow.aim_w", "move_aim.wrow.aim_b"):
        m = torch.zeros(p_.shape[1], dtype=torch.bool, device=p_.device)
        m[:nt] = bool(ran[0])
        m[nt:] = bool(ran[1])
        return m.reshape((1, -1) + (1,) * (p_.dim() - 2)).expand_as(p_)
    return True


def _f30_decays(ctx, u):
    """(card 3f; PRINCIPLES 6.3) after the optimizer's step, decoupled, at each group's rate: (3.0g G0, H1) the aim's layers pulled toward where they started (g30_aim_pull: setup_net30.G30_AIM_PULL_PFX) on the
    steps the aim label pushed on their output only (_aim_pull_rows, u.AIM_RAN); (H1) the hold trigger's fire add (g30_fire_pull:
    G30_FIRE_PULL_PFX) and the policy's turn and pitch rows (g30_pi_aim_pull: PI_AIM_ROWS) toward where they started, every step; the pull
    toward where each other part started (f30_read_pull: setup_net30.F30_PULL_PFX); the click trigger's per-weapon layers by
    f30_weapon_decay x the share of his frames that weapon was in his hand this rollout; the brain's new readout layers plain
    (f30_readout_decay; 3.0g H3: not the item picker's item facts' layer)"""
    a, pol = ctx.a, ctx.pol
    lr_ = {id(p_): g_["lr"] for g_ in ctx.opt.param_groups for p_ in g_["params"]}
    with torch.no_grad():
        for n_, p_ in pol.named_parameters():
            lr = lr_.get(id(p_))
            if lr is None:
                continue
            if n_.startswith(G30_AIM_PULL_PFX):           # (H1: only where the aim label ran this step, by output)
                m_ = _aim_pull_rows(n_, p_, u.AIM_RAN)
                if m_ is True:
                    p_.sub_(lr * float(a.g30_aim_pull) * (p_ - ctx.F30_ANCHOR[n_]))
                elif m_ is not None:
                    p_.sub_(lr * float(a.g30_aim_pull) * (p_ - ctx.F30_ANCHOR[n_]) * m_.to(p_.dtype))
            elif n_.startswith(G30_FIRE_PULL_PFX):          # (H1) the hold trigger's fire add pulled toward where it started
                p_.sub_(lr * float(a.g30_fire_pull) * (p_ - ctx.F30_ANCHOR[n_]))
            elif n_ == "pi.weight" or n_ == "pi.bias":      # (H1) the policy's turn and pitch rows pulled toward where they started
                r_ = p_[PI_AIM_ROWS]
                r_.sub_(lr * float(a.g30_pi_aim_pull) * (r_ - ctx.F30_ANCHOR[G30_PI_ANCHOR[n_]]))
            elif n_ in ctx.F30_ANCHOR:
                p_.sub_(lr * float(a.f30_read_pull) * (p_ - ctx.F30_ANCHOR[n_]))
            elif n_.startswith(("ahead.x30f.", "belief.shots.")):   # (3.0g H3: the item picker's item facts' layer, head2.xinp, not
                p_.mul_(1.0 - lr * float(a.f30_readout_decay))   # decayed: it reads the pads)
        sh_ = u.F30_WSHARE
        for n_ in ("v3.click.fire_w", "v3.click.fire_b"):   # (3.0g G3: the aim's in the pull; H1: the hold trigger's in its pull)
            p_ = pol.move_aim.get_parameter(n_)
            lr = lr_.get(id(p_))
            if lr is None:
                continue
            f_ = (1.0 - lr * float(a.f30_weapon_decay) * sh_).to(p_.dtype)
            p_.mul_(f_.reshape((-1,) + (1,) * (p_.dim() - 1)))


def rocket_fire_entropy(u, chunk, ds, A, hme):
    """(ex_3.0_3, card section 3: "his trigger is kept from becoming certain") [T, n] the entropy of the fire output on the frames his
    rocket is ready (the rockets in his hand, the game's own test, the click trigger asked) and his fire choice is live; 0 on every other"""
    rk_ = (u.B_WPN[:, chunk] == 0) & (u.F30R["kind"][:, chunk] == 1) & u.F30R["ready"][:, chunk].bool() & (A[..., CF_.FIRE_J] < TP.KS_CODE)
    e_ = ds[CF_.FIRE_J].entropy()
    return e_ * rk_.to(e_.dtype) * (1.0 if hme[CF_.FIRE_J] is None else hme[CF_.FIRE_J])


def run_ppo_epochs(ctx, u):
    """Execute 3 PPO epochs over player minibatches for update `u`."""
    a, pol, dev = ctx.a, ctx.pol, ctx.dev
    u.en = torch.zeros((), device=dev)
    F30 = u.F30R is not None and pol.plays_f30()
    if F30:
        import time as time_
        u.F30L = u.F30R["lab"]
        u.F30_PUSH = CF_.Pushes()
        u.F30_EFP = dict(hit_bce=0.0, hit_n=0.0)
        u.F30_SECS = 0.0
        u.F30_MEM, u.F30_CLIP = None, [0.0, 0.0, 0.0]
        u.G30_SIDE_CLIP = [0.0, 0.0, 0.0]                    # (3.0g G0) the side part's own clip: its norm before, minibatches it bound, minibatches
        wp_ = u.B_WPN.long()
        mw_ = (u.b_w > 0)
        u.F30_WSHARE = torch.stack([((wp_ == w_) & mw_).sum() for w_ in range(9)]).double().to(dev) / mw_.sum().clamp(min=1).double()
        if u.F30L is None:
            raise ValueError("a 3.0f rollout came without its labels (the workers' games make none: AIM_LABEL off?)")
        if getattr(ctx, "F30_LEVEL", None) is None:          # (3.0g G3) the aim label's multiplier: the run folder's if saved
            ctx.F30_LEVEL = CF_.Level(dict(aim=a.f30_level, click=a.f30_level, aim_hidden=a.lesson_hidden_level, click_hidden=a.lesson_hidden_level), a.f30_scale_max,
                                      dict(aim=a.f30_level_min_frames, click=a.f30_click_level_min_frames, aim_hidden=a.f30_click_level_min_frames,
                                           click_hidden=a.f30_click_level_min_frames))   # (the hidden rows are few: the click label's floor)
            ru_ = ctx.F30_LEVEL.load(ctx.out)
            if ru_ is not None:
                print("3.0g level: the aim label's multiplier loaded from {} (saved after run-update {})".format(
                    CF_.Level.FILE, ru_), flush=True)
        u.AIM_STOP, u.AIM_MOVE, u.MB_I = [None, None], [0.0, 0.0], 0   # (3.0g G3) the budget: the minibatch each output stopped at
        u.AIM_WIN, u.AIM_WMAX, u.AIM_MB_MAX = [[], []], [0.0, 0.0], [0.0, 0.0]   # (H1: the window's measures; the largest windowed mean;
        #                                                                          the largest one minibatch read)
        u.AIM_RAN, u.AIM_RAN_N = (False, False), [0, 0]      # (H1: the aim label ran this step, by output; the steps it ran)
        u.G30_MEM = torch.zeros(5, dtype=torch.float64)      # (H1: the aim label's push: before, after, the usual's, capped, all)
        u.G30_MEM_CLICK = torch.zeros(5, dtype=torch.float64)   # (3.0g-nc: the click label's, its own cap)
        u.G30_MEM_HID = {k_: torch.zeros(5, dtype=torch.float64) for k_ in ("aim_hidden", "click_hidden")}   # (ex_3.0_3: the hidden enemy's signals', each its own cap)
        u.CLICK_ROWS, u.CLICK_RD = CF_.click_rows(ctx, u)   # (3.0g-nc) the click label's labelled rows and its readouts' sums
    for epoch in range(3):
        u.HO_[2] = (epoch == 0)
        perm = torch.randperm(ctx.N, device=dev)
        perm_h = perm.cpu().chunk(u.n_mb)
        for k_mb, chunk in enumerate(perm.chunk(u.n_mb)):
            ctx.CHK_[:] = [perm_h[k_mb], chunk]
            lg, v, hs_all, v2_all = seq_pass(ctx, u, chunk, u.h0[chunk])
            ds = TP.dists(lg)
            A, lv, dc = u.b_act[:, chunk], u.b_live[:, chunk], u.b_dec[:, chunk]
            hm = f30_masks(u, chunk, head_masks(ctx, dc, lv, u.b_lo[:, chunk], A))
            lpj = [dd.log_prob(A[..., j]) * (1.0 if hm[j] is None else hm[j]) for j, dd in enumerate(ds)]
            lp = sum(lpj)
            if u.H2ADD:
                c_ = min(1.0, max(0.0, ctx.H2_PG_[0] * a.h2_pg))
                lt_ = ds[ctx.I_HEAD].log_prob(A[..., ctx.I_HEAD]) * (1.0 if hm[ctx.I_HEAD] is None else hm[ctx.I_HEAD])
                lp = lp - c_ * (lt_ - lt_.detach())
            hme = head_masks(ctx, dc, lv, u.b_lo[:, chunk], A, ent=True)
            ent = sum(w_ * dd.entropy() * (1.0 if hme[j] is None else hme[j]) for j, (w_, dd) in enumerate(zip(ctx.ent_heads, ds)))
            if F30 and float(a.rocket_fire_ent) > 0.0:       # (ex_3.0_3) the fire output's, on the frames the rocket in his hand can fire
                ent = ent + float(a.rocket_fire_ent) * rocket_fire_entropy(u, chunk, ds, A, hme)
            wgt = u.b_w[:, chunk]
            lgl_ = TP.legs_fwd(pol, ctx30.legs_x_of(ctx, u.b_lx, chunk))
            lpl_, dsl_, msl_ = TP.legs_lp(lgl_, u.b_lr[:, chunk], dc, u.b_lo[:, chunk])
            lp = lp + lpl_
            enl_ = sum(d_.entropy() * m_ for d_, m_ in zip(dsl_, msl_))
            with torch.no_grad():
                if epoch == 0:
                    u.ll_acc[0] += ctx30.FV_(wgt.sum())
                    u.ll_acc[1] += ctx30.FV_((msl_[3] * wgt).sum())
                    u.ll_acc[5] += ctx30.FV_((enl_ * wgt).sum())
                if u.ll_first[0]:
                    u.ll_acc[4] = ctx30.FV_(((lpl_ - u.b_llp[:, chunk]).abs() * (wgt > 0)).max())
                    u.ll_first[0] = False
                if epoch == 2:
                    u.ll_acc[2] += ctx30.FV_(((u.b_llp[:, chunk] - lpl_) * wgt).sum() / wgt.sum().clamp(min=1.0))
                    u.ll_acc[3] += 1.0
            if u.ug_first[0] is None:
                with torch.no_grad():
                    u.ug_first[0] = ctx30.FV_(((lp - u.LP_PX[:, chunk]).abs() * (wgt > 0)).max())
            wsum = wgt.sum().clamp(min=1.0)
            if not bool(u.WP_H[:, ctx30.hchunk(ctx, chunk)].any()):   # (no frame of his in these players: nothing to learn)
                continue
            ad = u.adv[:, chunk]
            adv_sd = ad.reshape(-1).index_select(0, ctx30.up_(ctx, u.WP_H[:, ctx30.hchunk(ctx, chunk)].reshape(-1).nonzero().squeeze(1))).std() + 1e-8
            ad = (ad - (ad * wgt).sum() / wsum) / adv_sd
            ratio = (lp - u.LP_PX[:, chunk]).exp()
            isw = u.ISW[:, chunk]
            if epoch == 2:
                with torch.no_grad():
                    iw_ = isw * wgt
                    iws_ = iw_.sum().clamp(min=1e-6)
                    u.kl_sum += ctx30.FV_(((u.LP_PX[:, chunk] - lp) * iw_).sum() / iws_)
                    u.cf_sum += ctx30.FV_((((ratio - 1.0).abs() > ctx.clip).float() * iw_).sum() / iws_)
                    u.kl_n += 1
                    u.OVK_[0] += ctx30.FV_(((u.b_logp[:, chunk] - lp) * wgt).sum() / wsum)
                    if u.old_h is not None:
                        for j, dd in enumerate(ds):
                            mk_ = 1.0 if hm[j] is None else hm[j]
                            u.klh[j] += ctx30.FV_(((u.old_h[:, chunk, j] - dd.log_prob(A[..., j])) * mk_ * iw_).sum() / iws_)
            pg = -(isw * torch.min(ratio * ad, ratio.clamp(1 - ctx.clip, 1 + ctx.clip) * ad) * wgt).sum() / wsum
            vl = (0.5 * (v - u.ret[:, chunk]).pow(2) * wgt).sum() / wsum
            vl = vl + (0.5 * (v2_all - u.ret2[:, chunk]).pow(2).sum(-1) * wgt).sum() / wsum
            u.en = (ent * wgt).sum() / wsum
            loss = pg + 0.5 * vl - ctx.ent_coef * u.en
            if epoch == 2:
                u.loss_acc += torch.stack([pg.detach(), vl.detach(), u.en.detach(), torch.ones((), device=dev)]).double()
            loss = loss + head2_and_teachers_loss(ctx, u, chunk, hs_all, ds, hm, lv, A, wgt, wsum, epoch)
            loss = loss + aux_loss(ctx, u, chunk, hs_all, wgt, epoch)
            loss = belief_track_loss(ctx, u, chunk, wgt, loss, epoch)
            if F30:                                          # (3.0f, stage S5) the counterfactual signals and the every-frame part's lesson
                t3_ = time_.perf_counter()
                a_lp = torch.autograd.grad(pg, lp, retain_graph=True)[0].detach()
                stop_ = _aim_budget(ctx, u, chunk, ds, A, hm, isw * wgt)
                X3 = f30_pieces(ctx, u, chunk, ds, A, hm, wgt, wsum, a_lp, lg=lg)
                sa_ = CF_.signal_loss(a, ctx, X3, u.F30_PUSH, ctx.F30_LEVEL, stop=stop_)
                u.AIM_RAN = u.F30_PUSH.ran
                if epoch == 0 and u.F30_MEM is None:         # (owner 12-13) one minibatch an update: the memory's gradient from each side
                    u.F30_MEM = _f30_memory_push(ctx, pg, sa_)
                loss = loss + sa_ + _memory_cap(ctx, u, pg, sa_, hs_all, a.g30_mem_cap)
                sc_ = CF_.click_loss(a, ctx, X3, u.F30_PUSH, ctx.F30_LEVEL, u.CLICK_RD if epoch == 0 else None)   # (3.0g-nc) the click label
                loss = loss + sc_ + _memory_cap(ctx, u, pg, sc_, hs_all, a.g30_mem_cap, acc="G30_MEM_CLICK")
                if a.lesson_hidden_rockets:                  # (ex_3.0_3) the rockets at a hidden enemy: the same two terms, levelled and capped apart
                    sh_ = CF_.signal_loss(a, ctx, X3, u.F30_PUSH, ctx.F30_LEVEL, stop=stop_, name="aim_hidden")
                    u.AIM_RAN = tuple(x_ or y_ for x_, y_ in zip(u.AIM_RAN, u.F30_PUSH.ran))
                    loss = loss + sh_ + _memory_cap(ctx, u, pg, sh_, hs_all, a.g30_mem_cap, acc="aim_hidden")
                    sh_ = CF_.click_loss(a, ctx, X3, u.F30_PUSH, ctx.F30_LEVEL, name="click_hidden")
                    loss = loss + sh_ + _memory_cap(ctx, u, pg, sh_, hs_all, a.g30_mem_cap, acc="click_hidden")
                le_, eo_ = CF_.efp_lesson(a, X3)
                loss = loss + le_
                if epoch == 0:
                    for k_ in ("hit_bce", "hit_n"):
                        u.F30_EFP[k_] += float(eo_[k_])
                    if getattr(u, "F30_SIZE", None) is not None:   # (G-11 1: the size cost's push on the aim's scores)
                        ac_, m_ = u.F30_SIZE["aim_centred"], u.F30_SIZE["mask"]
                        u.F30_PUSH.aim_grad["size"] += float((2.0 * float(a.f30_aim_cost) * ac_ * m_[..., None]).norm() / m_.sum().clamp(min=1.0))
                u.F30_SECS += time_.perf_counter() - t3_
            ctx.opt.zero_grad()
            loss.backward()
            _clip_and_step(ctx, u)
            u.MB_I += 1
            if F30:
                _f30_decays(ctx, u)
                u.AIM_RAN_N[0] += int(u.AIM_RAN[0])
                u.AIM_RAN_N[1] += int(u.AIM_RAN[1])
                u.F30_CLIP[0] += float(u.CLIP_MAIN_)
                u.F30_CLIP[1] += float(u.CLIP_MAIN_ > CLIP_MAIN)
                u.F30_CLIP[2] += 1.0
                u.G30_SIDE_CLIP[0] += float(u.CLIP_SIDE_)
                u.G30_SIDE_CLIP[1] += float(u.CLIP_SIDE_ > float(a.g30_side_clip))
                u.G30_SIDE_CLIP[2] += 1.0
    if F30:                                                  # (the multiplier kept with the run: a resume continues it)
        u.F30_LEVEL_END = ctx.F30_LEVEL.end_update()
        ctx.F30_LEVEL.save(ctx.out, ctx.RU0 + u.update)
