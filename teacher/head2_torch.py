"""PyTorch modules and sequence helpers for the strategy head (teacher/head2.py)."""
if __package__:
    from .head2_np import CLIP, GOAL_AGE, GOAL_X, PARTS, x30f_width
else:
    from head2_np import CLIP, GOAL_AGE, GOAL_X, PARTS, x30f_width

# ---- the torch part (proof 6a), copied from the first repository's sim/head2.py at 47f2017: goal_u (197-206), slowplan_layout (239-243), u_width (422-423), u0_width (426-428), make_module (482-634), feats (637-663), has_weapon (666-668), pre (671-686), outs (689-693), value (696-698), control_t (707-722), State (775-864), seq (867-925), add_bias (1097-1101), mix_in (1104-1115). Cut W-073 (in no save 3.0d plays; a layout holding one is refused): the fight odds, shadow win value, instruction and read-back inputs (fight_t, the slow halves' sb_at), the combat order and the fire push (State's order and fire parts, has_cmb, has_fire), control_t's "none" and "both" readouts, _offs (no caller)
import math


def goal_u(L, kf, on):
    """(2.1c) the part "goal" [B, n_target + GOAL_X] from the simulator's keep_feat rows kf [B, >= 3] (column 0 the target's age in
    seconds, column 2 the target) and on [B] (the trip is on the held draw); torch"""
    import torch
    n = int(L["n_target"])
    out = torch.zeros(kf.shape[0], n + GOAL_X, device=kf.device)
    out.scatter_(1, kf[:, 2].long().clamp(0, n - 1)[:, None], 1.0)
    out[:, n] = kf[:, 0].float().clamp(0.0, GOAL_AGE[0]) / GOAL_AGE[1]
    out[:, n + 1] = on.float()
    return out


def slowplan_layout(L):
    """(2.1d) sim/slowplan.py's layout of the head's plan"""
    from teacher import slowplan as slowplan_
    P = L["slowplan"]
    return slowplan_.layout(head=int(L["size"]), n_target=int(L["n_target"]), hid=int(P["hid"]), horizons=tuple(P["horizons"]), every=int(P["every"]))


def u_width(L):
    return int(sum(int(L["widths"].get(p, 0)) for p in PARTS))


def u0_width(L):
    """(1.5a) u's width before the weapon part's inputs: what inp reads ((3.0f S4b) and before the item facts)"""
    return u_width(L) - int(L["widths"].get("wobs", 0)) - x30f_width(L)


def make_module(L, seed=4044):
    """the part: inp, gru (GRUCell), plan_out, plan_in (zeros), target (zeros), v; the buffer gate (0). From a random stream
    of its own (the global stream after it is the one without)"""
    import torch
    import torch.nn as nn

    class Head2(nn.Module):
        def __init__(self):
            super().__init__()
            S = int(L["size"])
            self.inp = nn.Linear(u0_width(L), int(L["inp"]))
            self.gru = nn.GRUCell(int(L["inp"]), S)
            self.plan_out = nn.Linear(S, int(L["plan"]))
            self.plan_in = nn.Linear(int(L["plan"]), int(L["enc"]))
            self.target = nn.Linear(S, int(L["n_target"]))
            self.v = nn.Linear(S + int(L["widths"]["hands"]), 1)
            self.register_buffer("gate", torch.zeros(()))
            self.register_buffer("held_g", torch.zeros(()))  # (2.1c) the share of his trips on the held draw (0: the lock rule; a file without it: 0)
            self.register_buffer("mix", torch.zeros(()))     # (b1.4a) his target choice moved from the hands' to the head's
            self.register_buffer("add", torch.zeros(()))     # (1.3b) the head's own scores added to the hands'
            for l_ in (self.plan_in, self.target, self.v):
                nn.init.zeros_(l_.weight)
                nn.init.zeros_(l_.bias)
            tmax = int(L.get("chrono", 0))
            if tmax > 1:                                     # the update gate starts near 1 for long time scales (in ticks)
                with torch.no_grad():
                    lo_ = float(L.get("chrono_lo", 0) or 0)
                    if lo_ > 0:                              # (1.3b) evenly in log from lo_ to tmax ticks
                        tau = torch.exp(math.log(lo_) + torch.rand(S) * (math.log(tmax) - math.log(lo_)))
                    else:
                        tau = 1.0 + torch.rand(S) * (tmax - 1.0)
                    self.gru.bias_ih[S:2 * S] = torch.log((tau - 1.0).clamp(min=1e-3))
                    self.gru.bias_hh[S:2 * S] = 0.0
            if L.get("weapon"):                              # (1.5a) the weapon part: zeros here (after the draws above: their stream as before)
                self.winp = nn.Linear(int(L["widths"]["wobs"]), int(L["inp"]))
                self.wsc = nn.Linear(S, int(L["weapon"]))
                for l_ in (self.winp, self.wsc):
                    nn.init.zeros_(l_.weight)
                    nn.init.zeros_(l_.bias)
                self.register_buffer("wadd", torch.zeros(()))
            if x30f_width(L):                                # (3.0f S4b) the item facts' layer, at zero (no draw: the stream as before)
                with torch.random.fork_rng(devices=[]):
                    self.xinp = nn.Linear(x30f_width(L), int(L["inp"]))
                nn.init.zeros_(self.xinp.weight)
                nn.init.zeros_(self.xinp.bias)
            if L.get("slowplan"):                            # (2.1d, the pull) the slow plan inside the head: sim/slowplan.py's module (its
                from teacher import slowplan as slowplan_                 # own random stream: every older layer's draw as before; its last layer at zero),
                self.plan = slowplan_.make_module(slowplan_layout(L))    # the pull's strength and its horizon (an index)
                self.register_buffer("pull_g", torch.zeros(()))
                self.register_buffer("pull_h", torch.zeros(()))
            if L.get("trk22"):                               # (2.2a) the tracker, the desc outlooks, the second value (each its own random stream:
                from teacher import tracker as tracker_                   # every older layer's draw as before; their last layers at zero) and which outlook's
                self.trk = tracker_.make_module(L["trk22"])  # term plays (out_src: 0 the built one). (2.2b: the tracker alone, its pass odds in

        def _load_from_state_dict(self, state_dict, prefix, *args, **kw):
            if L.get("slowplan"):                            # (2.1d) no pull in the file: strength 0, the first horizon
                for k_ in ("pull_g", "pull_h"):
                    if prefix + k_ not in state_dict:
                        state_dict[prefix + k_] = torch.zeros(())
            if prefix + "mix" not in state_dict:             # (a save from before b1.4a: no mix, 0)
                state_dict[prefix + "mix"] = torch.zeros(())
            if prefix + "add" not in state_dict:             # (a save from before 1.3b: no add, 0)
                state_dict[prefix + "add"] = torch.zeros(())
            if prefix + "held_g" not in state_dict:          # (2.1c) no held-draw share in the file: 0 (the lock rule)
                state_dict[prefix + "held_g"] = torch.zeros(())
            if L.get("weapon") and prefix + "wadd" not in state_dict:     # (1.5a) no add in the file: 0
                state_dict[prefix + "wadd"] = torch.zeros(())
            super()._load_from_state_dict(state_dict, prefix, *args, **kw)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return Head2()


def feats(L, brain=None, trk=None, trz=None, ahead=None, ctrl=None, obs=None, hands=None, goal=None, x30f=None):
    """u [B, u_width] (float32 holding half-precision numbers) from the parts (a part None or off: zeros). obs: his
    normalised inputs [B, all inputs] (the columns are taken here). A layout with a part not in PARTS (the fight odds, the shadow
    win value, the instruction, the slow halves' read-back: cut W-073, no save 3.0d plays has one) is refused. (3.0f S4b) x30f: the
    seat's numbers of the item facts [B, len(x30f_seat)] (teacher/fill30f.py h2_seat), after the route columns taken from obs here"""
    import torch
    odd_ = [p for p, w in L["widths"].items() if int(w) and p not in PARTS]
    if odd_:
        raise ValueError("the item picker's layout has inputs 3.0c's network does not read: {}".format(odd_))
    if x30f_width(L) and obs is not None and x30f is not None:
        o_ = obs.float()[:, torch.as_tensor(L["x30f_cols"], dtype=torch.long, device=obs.device)]
        x30f = torch.cat([o_, x30f.float().to(o_.device)], 1)
    elif x30f_width(L) and x30f is not None:
        raise ValueError("the item facts need his inputs (obs) for their route columns")
    src = dict(brain=brain, trk=trk, trz=trz, ahead=ahead, ctrl=ctrl, obs=obs, hands=hands, wobs=obs, goal=goal, x30f=x30f)
    ref = next(v for v in src.values() if v is not None)
    B = ref.shape[0]
    cols = []
    for p in PARTS:
        w = int(L["widths"].get(p, 0))
        if w == 0:
            continue
        v = src[p]
        if v is None or not L["on"].get(p, 1):
            cols.append(torch.zeros(B, w, device=ref.device))
            continue
        v = v.float()
        if p in ("obs", "wobs"):                             # (1.5a: wobs, the weapon part's columns of the same inputs)
            v = v[:, torch.as_tensor(L[p + "_cols"], dtype=torch.long, device=v.device)]
        if v.shape[1] != w:                                  # (ctrl: the readout's first columns, zeros past its end)
            v = v[:, :w] if v.shape[1] > w else torch.cat([v, v.new_zeros(B, w - v.shape[1])], 1)
        if p in ("trk", "trz", "ahead", "ctrl", "goal"):
            v = v.clamp(-CLIP, CLIP)
        cols.append(v)
    return torch.cat(cols, 1).half().float()


def has_weapon(mod):
    """(1.5a) the module has the weapon part"""
    return mod is not None and hasattr(mod, "wsc")


def has_x30f(mod):
    """(3.0f S4b) the module has the item facts' layer"""
    return mod is not None and hasattr(mod, "xinp")


def pre(mod, u):
    """the GRU's input from u: tanh(inp(u)); (1.5a) with the weapon part tanh(inp(u before wobs) + winp(wobs)); (3.0f S4b) with the
    item facts (u's last columns) xinp(x30f) added inside the tanh (at zero: the same numbers, to the bit)"""
    import torch
    if not has_x30f(mod):
        if not has_weapon(mod):
            return torch.tanh(mod.inp(u))
        n0 = int(mod.inp.in_features)
        return torch.tanh(mod.inp(u[..., :n0].contiguous()) + mod.winp(u[..., n0:].contiguous()))
    nx = int(mod.xinp.in_features)
    n0 = int(mod.inp.in_features)
    ux = u[..., u.shape[-1] - nx:].contiguous()
    if not has_weapon(mod):
        z = mod.inp(u[..., :n0].contiguous())
    else:
        z = mod.inp(u[..., :n0].contiguous()) + mod.winp(u[..., n0:u.shape[-1] - nx].contiguous())
    return torch.tanh(z + mod.xinp(ux))


def outs(mod, s):
    """(plan, bias) of a state s [..., size]: the plan tanh(plan_out(s)), the bias with the gate applied (the plan's is applied
    where the hands read it: gate x plan_in(plan))"""
    import torch
    return torch.tanh(mod.plan_out(s)), mod.gate * mod.target(s)


def value(mod, s, h):
    import torch
    return mod.v(torch.cat([s, h], -1)).squeeze(-1)


def control_t(net, s_brain, src="belief"):
    """(the ctrl slot) the "in control" readout "belief" (on the brain's state; the layout's ctrl_src, the only one 3.0c's network
    reads: "none" and "both" were cut W-073 and are refused) of the network's ModuleDict `control` -> [B, 4] its chances minus 0.5,
    a number (no_grad, detached)"""
    import torch
    if src != "belief":
        raise ValueError("the item picker reads the control readout {!r}: 3.0c's network reads 'belief' only".format(src))
    with torch.no_grad():
        return (torch.sigmoid(net.control["belief"](s_brain.detach().float().half().float()).float()) - 0.5).detach()


class State:
    """the head's live state for n seats (the trainer's rollout): s, valid (outputs held: no reset since the last tick), the
    held plan and bias"""

    def __init__(self, n, L, dev):
        import torch
        self.L = L
        self.s = torch.zeros(n, int(L["size"]), device=dev)
        self.valid = torch.zeros(n, device=dev)
        self.plan = torch.zeros(n, int(L["plan"]), device=dev)
        self.bias = torch.zeros(n, int(L["n_target"]), device=dev)
        self.raw = torch.zeros(n, int(L["n_target"]), device=dev)     # (b1.4a) its own target choice, held as the bias is
        self.wraw = torch.zeros(n, int(L["weapon"]), device=dev) if L.get("weapon") else None   # (1.5a) its weapon scores, held so
        if L.get("cmb") or L.get("fire"):                    # (the combat order and the fire push: cut W-073, in no save 3.0d plays)
            raise ValueError("the item picker's layout has the combat order or the fire push: 3.0c's network has neither")

    def refresh(self, mod):
        """before a rollout: the held outputs made again from the state with the weights and gate it is played at (the
        learning step makes the first segment's the same way)"""
        import torch
        with torch.no_grad():
            p, b = outs(mod, self.s)
            self.plan, self.bias = p * self.valid[:, None], b * self.valid[:, None]
            self.raw = mod.target(self.s) * self.valid[:, None]
            if self.wraw is not None and has_weapon(mod):
                self.wraw = mod.wsc(self.s) * self.valid[:, None]

    def adds(self, mod):
        """(what the hands' fast GRU input gets, what the intention's logits get, the mix k [n, 1], the head's own choice, the
        add [n, 1], (1.5a) what the weapon key's logits get [n, weapon] or None) on this frame"""
        return (mod.gate * mod.plan_in(self.plan) * self.valid[:, None], self.bias, mod.mix * self.valid[:, None], self.raw,
                mod.add * self.valid[:, None],
                mod.wadd * self.valid[:, None] * self.wraw if (self.wraw is not None and has_weapon(mod)) else None)

    def tick(self, mod, u):
        import torch
        self.s = mod.gru(pre(mod, u), self.s)
        self.valid = torch.ones_like(self.valid)
        self.plan, self.bias = outs(mod, self.s)
        self.raw = mod.target(self.s)
        if self.wraw is not None and has_weapon(mod):
            self.wraw = mod.wsc(self.s)

    def reset(self, d):
        k = 1.0 - d
        self.s = self.s * k[:, None]
        self.valid = self.valid * k
        self.plan = self.plan * k[:, None]
        self.bias = self.bias * k[:, None]
        self.raw = self.raw * k[:, None]
        if self.wraw is not None:
            self.wraw = self.wraw * k[:, None]

    def snap(self):
        return self.s.clone(), self.valid.clone()


def seq(mod, L, U, dn, s0, v0, plan_grad=0.0, gru_fn=None, fast=False, restart=None):
    """the learning step over a rollout's whole sequences, the same numbers as the rollout's State frame by frame:
      U   [J, B, u]  the ticks' inputs as stored (J = T / every; tick j on frame j every + every - 1)
      dn  [T, B]     1 - done (a reset after that frame)
      s0, v0         the state and its valid flag at the rollout's start (State.snap(), after the reset of the frame before)
    -> dict gin [T, B, enc] (into the fast GRU's input), bias [T, B, n_target], s_held [T, B, size] (the state each frame's
    outputs read; zeros after a reset), alive [T, B], s [J, B, size], plan [J + 1, B, plan] (the held plans: the rollout's
    own first), raw [T, B, n_target] (b1.4a: its own target choice), k [T, B, 1] (the mix where it has a state), a [T, B, 1]
    (1.3b: the add where it has a state), w [T, B, weapon] (1.5a: wadd x its weapon scores where it has a state; None without).
      restart  (3.0g G3) None, or (t [k], b [k], s [k, size], valid [k]): player b's state restarted on frame t (a copy's start, after a
            reset on the frame before) from the state and valid flag its source held there (State's rows, before that frame's tick): the
            frames t .. the segment's tick read it (alive: valid, then no reset since t), and the segment's tick starts from it"""
    import torch
    T, B = dn.shape
    K = int(L["every"])
    assert T % K == 0, (T, K)
    J = T // K
    if restart is not None and len(restart[0]) == 0:
        restart = None
    if restart is not None and fast:
        raise ValueError("the item picker's restarts at a copy's start are made by the frame-by-frame path (fast=False)")
    if restart is not None:
        rt_ = [int(x) for x in restart[0].tolist()]
        rb_ = [int(x) for x in restart[1].tolist()]
        rS_ = restart[2].to(s0.device, s0.dtype)
        rV_ = restart[3].to(v0.device, v0.dtype)
        by_j = {}                                            # (3.0g G4: two copies started on one seat inside one segment, the
        last_ = {}                                           # first ended before the second: the segment's tick starts from the
        for r_, (t_, b_) in enumerate(zip(rt_, rb_)):        # later one's state alone; on the card index_copy with a repeated row
            k_ = (t_ // K, b_)                               # kept either, the learner's item picker then differing from the played)
            if k_ not in last_ or t_ > rt_[last_[k_]]:
                last_[k_] = r_
        for (j_, _b), r_ in last_.items():
            by_j.setdefault(j_, []).append(r_)
    if fast:
        upre = pre(mod, U)                                       # [J, B, size] in one batched GEMM
        G = torch.cat([torch.ones_like(v0)[None], dn[:-1]], 0).view(J, K, B)
        keep = G.prod(1)                                         # [J, B]: no reset since the last tick
        if gru_fn is not None:
            done_j = torch.cat([1.0 - keep[1:], torch.zeros_like(keep[:1])], 0)
            s_seq = gru_fn(mod.gru, upre, s0 * keep[0][:, None], done_j)
            St = torch.cat([s0[None].to(s_seq.dtype), s_seq], 0)
        else:
            s = s0
            S_l = [s0]
            for j in range(J):
                s = mod.gru(upre[j], s * keep[j][:, None])
                S_l.append(s)
            St = torch.stack(S_l)
        P, Bi = outs(mod, St)
        alive = torch.cat([v0[None], dn[:-1]], 0).view(J, K, B).cumprod(1).reshape(T, B)
    else:
        s = s0
        S_l = [s0]
        for j in range(J):
            f0 = j * K
            keep = dn[max(f0 - 1, 0):f0 + K - 1].prod(0)       # no reset since the last tick (the rollout's start: s0 is after it)
            s_in = s * keep[:, None]
            if restart is not None and j in by_j:            # (3.0g G3) a copy's start inside this segment: its stored state, kept
                rr_ = by_j[j]                                # since (no reset from its frame to the tick's)
                bi_ = torch.as_tensor([rb_[r_] for r_ in rr_], device=s0.device)
                kp_ = torch.stack([dn[rt_[r_]:f0 + K - 1, rb_[r_]].prod() if rt_[r_] < f0 + K - 1 else dn.new_ones(())
                                   for r_ in rr_])
                s_in = s_in.index_copy(0, bi_, rS_[rr_] * kp_[:, None].to(s_in.dtype))
            s = mod.gru(pre(mod, U[j]), s_in)
            S_l.append(s)
        St = torch.stack(S_l)                                    # [J + 1, B, size]: the state each segment's frames read
        P, Bi = outs(mod, St)
        al = []
        for j in range(J):
            f0 = j * K
            g = torch.cat([(v0 if j == 0 else dn[f0 - 1])[None], dn[f0:f0 + K - 1]], 0)
            al.append(torch.cumprod(g, 0))
        alive = torch.cat(al, 0)                                 # [T, B]
    idx = torch.arange(T, device=dn.device) // K
    if restart is not None:                                  # (3.0g G3) the frames from a copy's start to its segment's tick read the
        fr_, bb_, rr2_ = [], [], []                          # stored state: alive = its valid flag, then no reset since
        for r_, (t_, b_) in enumerate(zip(rt_, rb_)):
            f1_ = (t_ // K) * K + K
            f1_ = min([f1_] + [t2_ for t2_, b2_ in zip(rt_, rb_) if b2_ == b_ and t_ < t2_ < f1_])   # (G4: up to a later restart
            fr_ += list(range(t_, f1_))                                                            # of the seat, which has its frames)
            bb_ += [b_] * (f1_ - t_)
            rr2_ += [r_] * (f1_ - t_)
            g_ = torch.cat([rV_[r_:r_ + 1].to(dn.dtype), dn[t_:f1_ - 1, b_]], 0)
            alive = alive.clone() if r_ == 0 else alive
            alive[t_:f1_, b_] = torch.cumprod(g_, 0).to(alive.dtype)
        fr_t = torch.as_tensor(fr_, device=dn.device)
        bb_t = torch.as_tensor(bb_, device=dn.device)
        rr_t = torch.as_tensor(rr2_, device=dn.device)
        Pr_, Br_ = outs(mod, rS_)
    am = alive[..., None]
    if restart is not None:
        def _at(full, part):                                 # per-frame [T, B, ...] with the restarted frames' rows from part [k, ...]
            out_ = full.clone()
            out_[fr_t, bb_t] = part[rr_t].to(out_.dtype)
            return out_
        Pf = _at(P[idx], Pr_) * am
        Sh = _at(St[idx], rS_) * am
        Bi_f = _at(Bi[idx], Br_) * am
    else:
        Pf = P[idx] * am
    if plan_grad != 1.0:                                     # (the gradient into the head through the plan, times plan_grad)
        Pf = Pf.detach() + plan_grad * (Pf - Pf.detach()) if plan_grad > 0 else Pf.detach()
    gin = mod.gate * mod.plan_in(Pf) * am
    if restart is None:
        Sh = St[idx] * am
        Bi_f = Bi[idx] * am
    return dict(gin=gin, bias=Bi_f, s_held=Sh, alive=alive, s=St[1:], plan=P, raw=mod.target(Sh) * am, k=mod.mix * am,
                a=mod.add * am, w=(mod.wadd * am * mod.wsc(Sh)) if has_weapon(mod) else None)


def add_bias(lg, bias, i0):
    """his logits with the bias added to the intention's (its choices begin at i0)"""
    import torch
    n = bias.shape[-1]
    return torch.cat([lg[..., :i0], lg[..., i0:i0 + n] + bias, lg[..., i0 + n:]], -1)


def mix_in(lg, g2, i0):
    """(b1.4a) his logits with the head's part on the intention's: (1 - k) x the hands' + k x its own choice + the bias.
    g2: (gin, bias) as before b1.4a, (gin, bias, k, raw), or (1.3b) (gin, bias, k, raw, add): (1 - k) x the hands' + (k + add)
    x its own + the bias. k and add 0 everywhere: add_bias's numbers (1 x a = a, a + 0 = a; no check of k here: that would
    wait on the card every frame)"""
    import torch
    if len(g2) < 4:
        return add_bias(lg, g2[1], i0)
    n = g2[1].shape[-1]
    k = g2[2]
    kr = k if len(g2) < 5 or g2[4] is None else k + g2[4]
    return torch.cat([lg[..., :i0], (1.0 - k) * lg[..., i0:i0 + n] + kr * g2[3] + g2[1], lg[..., i0 + n:]], -1)


