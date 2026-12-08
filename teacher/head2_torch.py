"""PyTorch modules and sequence helpers for the strategy head (teacher/head2.py)."""
if __package__:
    from .head2_np import (
        CLIP, CMB_NEW, CMB_NK, CMB_T, CMB_W, GOAL_AGE, GOAL_X, PARTS, ctrl_src,
    )
else:
    from head2_np import (
        CLIP, CMB_NEW, CMB_NK, CMB_T, CMB_W, GOAL_AGE, GOAL_X, PARTS, ctrl_src,
    )

# ---- the torch part (proof 6a), copied from the first repository's sim/head2.py at 47f2017: goal_u (197-206), slowplan_layout (239-243), _offs (473-478), u_width (422-423), u0_width (426-428), make_module (482-634), feats (637-663), has_weapon (666-668), pre (671-686), outs (689-693), value (696-698), control_t (707-722), fight_t (725-739), State (775-864), seq (867-925), has_fire (1006-1008), has_cmb (1001-1003), add_bias (1097-1101), mix_in (1104-1115)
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


def _offs(L):
    o, out = 0, {}
    for p in PARTS:
        out[p] = (o, o + int(L["widths"].get(p, 0)))
        o += int(L["widths"].get(p, 0))
    return out


def u_width(L):
    return int(sum(int(L["widths"].get(p, 0)) for p in PARTS))


def u0_width(L):
    """(1.5a) u's width before the weapon part's inputs: what inp reads"""
    return u_width(L) - int(L["widths"].get("wobs", 0))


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


def feats(L, brain=None, trk=None, trz=None, ahead=None, ctrl=None, obs=None, hands=None, fight=None, ins=None, wv=None, goal=None, slowback=None):
    """u [B, u_width] (float32 holding half-precision numbers) from the parts (a part None or off: zeros). obs: his
    normalised inputs [B, all inputs] (the columns are taken here). (2.1) ins: the instruction he is on (ins_u; before wobs: what
    inp reads; a layout without the part: 0 wide)"""
    import torch
    src = dict(brain=brain, trk=trk, trz=trz, ahead=ahead, ctrl=ctrl, obs=obs, hands=hands, wobs=obs, fight=fight, ins=ins, wv=wv, goal=goal,
               slowback=slowback)                            # (2.1e: the read-back, slow_back x the picked half's state; None: zeros)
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
        if p in ("trk", "trz", "ahead", "ctrl", "fight", "ins", "wv", "goal"):
            v = v.clamp(-CLIP, CLIP)
        cols.append(v)
    return torch.cat(cols, 1).half().float()


def has_weapon(mod):
    """(1.5a) the module has the weapon part"""
    return mod is not None and hasattr(mod, "wsc")


def pre(mod, u):
    """the GRU's input from u: tanh(inp(u)); (1.5a) with the weapon part tanh(inp(u before wobs) + winp(wobs))"""
    import torch
    sb = getattr(mod, "sb_at", None)
    if sb is not None:                                       # (2.1e) the read-back's columns as a term of their own: the other columns' product is
        F_ = torch.nn.functional                             # the sum it was before the widening, and the read-back's term is exactly 0 at back 0
        a_, b_ = sb                                          # or with its weights at zero: the head answers to the bit as before
        W_ = mod.inp.weight
        z_ = F_.linear(u[..., :a_].contiguous(), W_[:, :a_].contiguous(), mod.inp.bias) + F_.linear(u[..., a_:b_].contiguous(), W_[:, a_:b_].contiguous())
        if has_weapon(mod):
            z_ = z_ + mod.winp(u[..., int(mod.inp.in_features):].contiguous())
        return torch.tanh(z_)
    if not has_weapon(mod):
        return torch.tanh(mod.inp(u))
    n0 = int(mod.inp.in_features)
    return torch.tanh(mod.inp(u[..., :n0].contiguous()) + mod.winp(u[..., n0:].contiguous()))


def outs(mod, s):
    """(plan, bias) of a state s [..., size]: the plan tanh(plan_out(s)), the bias with the gate applied (the plan's is applied
    where the hands read it: gate x plan_in(plan))"""
    import torch
    return torch.tanh(mod.plan_out(s)), mod.gate * mod.target(s)


def value(mod, s, h):
    import torch
    return mod.v(torch.cat([s, h], -1)).squeeze(-1)


def control_t(net, s_brain, hands=None, src="none"):
    """(the ctrl slot) the "in control" readout src ("belief": on the brain's state; "both": on the brain's state and the
    hands' memory) of the network's ModuleDict `control` -> [B, 4] its chances minus 0.5, a number (no_grad, detached);
    None (zeros in the slot) for "none" or a network without that readout"""
    import torch
    if src in (None, "none"):
        return None
    c = getattr(net, "control", None)
    if c is None or not hasattr(c, "keys") or src not in c.keys():
        return None
    with torch.no_grad():
        x = s_brain.detach().float()
        if src == "both":
            m = int(c[src][0].in_features) - x.shape[1]
            x = torch.cat([x, hands.detach()[:, :m].float()], 1)
        return (torch.sigmoid(c[src](x.half().float()).float()) - 0.5).detach()


def fight_t(net, s_brain, hands, L=None):
    """(1.7b, the part fight) the network's fight odds readout (sim/fightodds.py; a ModuleDict `fight`, "both": the brain's state and the
    hands' memory) -> [B, 2] its chances minus 0.5, a number (no_grad, detached); None (zeros in the part) for a layout without the
    part or a network without the readout"""
    import torch
    if L is not None and not int(L["widths"].get("fight", 0)):
        return None
    f = getattr(net, "fight", None)
    if f is None or not hasattr(f, "keys") or "both" not in f.keys():
        return None
    with torch.no_grad():
        x = s_brain.detach().float()
        m = int(f["both"][0].in_features) - x.shape[1]
        x = torch.cat([x, hands.detach()[:, :m].float()], 1)
        return (torch.sigmoid(f["both"](x.half().float()).float()) - 0.5).detach()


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
        cm_ = L.get("cmb")                                  # (1.7) the order's held numbers: the kind's logits, the new candidates'
        self.okl = torch.zeros(n, CMB_NK, device=dev) if cm_ else None    # scores (invalid: -inf), the targets' and the ways' adds
        self.ops = torch.zeros(n, CMB_NEW, device=dev) if cm_ else None
        self.tadd = torch.zeros(n, CMB_T, device=dev) if cm_ else None
        self.yadd = torch.zeros(n, CMB_W, device=dev) if cm_ else None
        self.fraw = torch.zeros(n, 2, device=dev) if L.get("fire") else None      # (1.7) its fire scores, held so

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
            if self.fraw is not None and has_fire(mod):
                self.fraw = mod.fsc(self.s) * self.valid[:, None]

    def adds(self, mod):
        """(what the hands' fast GRU input gets, what the intention's logits get, the mix k [n, 1], the head's own choice, the
        add [n, 1], (1.5a) what the weapon key's logits get [n, weapon] or None, (1.7) what the fire key's logits get [n, 2] or None)
        on this frame"""
        return (mod.gate * mod.plan_in(self.plan) * self.valid[:, None], self.bias, mod.mix * self.valid[:, None], self.raw,
                mod.add * self.valid[:, None],
                mod.wadd * self.valid[:, None] * self.wraw if (self.wraw is not None and has_weapon(mod)) else None,
                mod.fadd * self.valid[:, None] * self.fraw if (self.fraw is not None and has_fire(mod)) else None,
                mod.padd * self.tadd if (self.tadd is not None and has_cmb(mod)) else None,
                mod.padd * self.yadd if (self.yadd is not None and has_cmb(mod)) else None)

    def tick(self, mod, u):
        import torch
        self.s = mod.gru(pre(mod, u), self.s)
        self.valid = torch.ones_like(self.valid)
        self.plan, self.bias = outs(mod, self.s)
        self.raw = mod.target(self.s)
        if self.wraw is not None and has_weapon(mod):
            self.wraw = mod.wsc(self.s)
        if self.fraw is not None and has_fire(mod):
            self.fraw = mod.fsc(self.s)

    def reset(self, d):
        k = 1.0 - d
        self.s = self.s * k[:, None]
        self.valid = self.valid * k
        self.plan = self.plan * k[:, None]
        self.bias = self.bias * k[:, None]
        self.raw = self.raw * k[:, None]
        if self.wraw is not None:
            self.wraw = self.wraw * k[:, None]
        if self.tadd is not None:                            # (1.7: a reset clears the order's adds; its kind and scores wait for the next reading)
            self.tadd = self.tadd * k[:, None]
            self.yadd = self.yadd * k[:, None]
        if self.fraw is not None:
            self.fraw = self.fraw * k[:, None]

    def snap(self):
        return self.s.clone(), self.valid.clone()


def seq(mod, L, U, dn, s0, v0, plan_grad=0.0, gru_fn=None, fast=False):
    """the learning step over a rollout's whole sequences, the same numbers as the rollout's State frame by frame:
      U   [J, B, u]  the ticks' inputs as stored (J = T / every; tick j on frame j every + every - 1)
      dn  [T, B]     1 - done (a reset after that frame)
      s0, v0         the state and its valid flag at the rollout's start (State.snap(), after the reset of the frame before)
    -> dict gin [T, B, enc] (into the fast GRU's input), bias [T, B, n_target], s_held [T, B, size] (the state each frame's
    outputs read; zeros after a reset), alive [T, B], s [J, B, size], plan [J + 1, B, plan] (the held plans: the rollout's
    own first), raw [T, B, n_target] (b1.4a: its own target choice), k [T, B, 1] (the mix where it has a state), a [T, B, 1]
    (1.3b: the add where it has a state), w [T, B, weapon] (1.5a: wadd x its weapon scores where it has a state; None without),
    f [T, B, 2] (1.7: fadd x its fire scores on the state as a number). (1.7) The order's numbers per frame come from
    order_seq() with the stored candidates."""
    import torch
    T, B = dn.shape
    K = int(L["every"])
    assert T % K == 0, (T, K)
    J = T // K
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
            s = mod.gru(pre(mod, U[j]), s * keep[:, None])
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
    am = alive[..., None]
    Pf = P[idx] * am
    if plan_grad != 1.0:                                     # (the gradient into the head through the plan, times plan_grad)
        Pf = Pf.detach() + plan_grad * (Pf - Pf.detach()) if plan_grad > 0 else Pf.detach()
    gin = mod.gate * mod.plan_in(Pf) * am
    Sh = St[idx] * am
    return dict(gin=gin, bias=Bi[idx] * am, s_held=Sh, alive=alive, s=St[1:], plan=P, raw=mod.target(Sh) * am, k=mod.mix * am,
                a=mod.add * am, w=(mod.wadd * am * mod.wsc(Sh)) if has_weapon(mod) else None,
                f=(mod.fadd * am * mod.fsc(Sh.detach())) if has_fire(mod) else None)


def has_fire(mod):
    """(1.7) the module has the fire push"""
    return mod is not None and hasattr(mod, "fsc")


def has_cmb(mod):
    """(1.7) the module has the combat order"""
    return mod is not None and hasattr(mod, "op_v")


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


