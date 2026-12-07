"""v0.4.3: the strategy head (docs/v0.4.3/RUN_v0.4.3.md, "The strategy head"; the trainer's --head2). A small slow GRU
beside his hands that ticks with the brain (every 8 frames, 0.2 s), reads what the brain knows and what he has, and acts by
a plan into the hands' memory and a bias on the intention head's choice. Not sim/head.py (v0.4's earlier candidate, ~7 M
weights, a store read by attention, its inputs under the gradient); this one is ~0.65 M and reads only numbers.

What it reads (one vector u at each tick, all numbers: no gradient reaches anything it reads)
  brain  the brain's memory after its tick (sim/belief.py: 256)
  trk    the brain's readout of the enemy now (sim/track.py: 27; raw outputs, clipped to +-10)
  trz    the readout's second part (sim/track_z.py: 28: the zones, speed, direction)
  ahead  the readout of what comes next (sim/ahead.py: where he will be in 1/2/4 s, what he goes for, when he appears, the
         item race)
  ctrl   the slot for the "in control" readouts (B-280; sim/control.py, layout version 2: a ModuleDict `control` of readouts
         "belief" on the brain's state and "both" on the brain's state and the hands' memory). The layout's "ctrl_src" picks
         one ("belief" or "both"; the trainer's --head2-ctrl-src) or none ("none", the default: zeros, as before). What it
         reads: the readout's four chances minus 0.5 (sigmoid(logits) - 0.5: 0 for a readout whose last layer is at zero),
         its input rounded to half precision as the readouts learn it; worked out under no_grad: a number to the head, no
         gradient from the head reaches the readouts, the brain or the hands through it (the head's learning step re-reads
         the stored u in any case)
  obs    his own normalised inputs that say his stack, his item timers, score and clock (the columns of docs/INPUTS.csv named
         by OBS_SEL, kept in the layout as indices: health, armor, weapons owned and ammunition, the mega and red armor's
         place and sight, the clock and score, the round's time left, the seconds since he took each item, his intention)
  hands  the hands' fast memory after the tick's frame (512)
  Each part can be left out by the layout's "on" (zeros in its place); the vector is rounded to half precision before use,
  in the trainer (which stores it so) and in numpy alike.

What it is
  p = tanh(inp(u)); s = GRUCell(p, s) (size 256; the update gate started slow: "chrono" ticks, as sim/slowmem.py)
  plan = tanh(plan_out(s))  [64]                 bias = gate * target(s)  [the intention's choices]
  held from the frame after the tick to the next tick; zeros after a reset (the hands' own done flag: a game's or round's start
  or end; a death only in movement and jump runs, never in a game; corrected 2026-12-05) until
  the next tick. The hands' fast GRU reads x + gate * plan_in(plan) (x: the encoder and attention part's output); the bias is
  added to the intention head's logits. plan_in and target start at exactly zero: a network given the head answers
  exactly as it did. The gate (a buffer in the state dict, "head2.gate"; live in the trainer) scales both outputs: 0 is the
  network without the head whatever its weights.
  v = value(cat[s, hands' memory of the frame]) -> 1: the head's own two-minute value of all his pay (gamma 0.9998).
  The mix (b1.4a; a buffer, "head2.mix", 0 by default and for a save without it; live in the trainer): his target choice
  moves from the hands' to the head's own. With k = mix x valid (0 from a reset to the head's next tick: the hands' then),
  the intention's logits are (1 - k) x the hands' + k x target(s), the gate's bias added after. mix 0 is the network
  without it whatever its weights; mix 1 is the head's choice alone (when it has a state).
  The add (1.3b; a buffer, "head2.add", 0 by default and for a save without it): the head's own scores added to the hands'
  where it has a state: (1 - k) x the hands' + (k + add) x target(s) + the gate's bias. With target at zero (a new head) a
  network given add 1 answers exactly as it did; one set of logits, learnt by one lesson (the trainer's --head2-add).
  "chrono_lo" (1.3b, a new head): the update gate's time scales drawn evenly in log from chrono_lo to chrono ticks (absent:
  evenly from 1 to chrono, as before), so part of its memory can follow a fight.

How it learns (the trainer; the routing of its gradient)
  (1) its value: v against the returns of his whole pay at gamma = layout "gamma" (0.9998, about two minutes), on every
      learner frame; the gradient reaches v, the GRU and inp (the hands' memory it reads is a number).
  (2) its bias: a clipped policy-gradient term of its own on the intention head, on the frames the intention was read,
      with the head's own advantage (GAE at gamma 0.9998 from v) and the hands' logits held fixed; in the hands' loss the
      bias is a number (the hands' advantage never moves the head through it, the head's never moves the hands).
  (3) its plan: plan_in is a layer of the hands and learns from their loss; the gradient that would go on into the head
      through the plan is cut (times --head2-plan-grad, 0 by default): the plan is the head's state as the head's own
      lessons shape it, and the hands learn to read it.
  The head's sequence is re-run in the learning step from the stored u of the rollout's ticks and the state at its start
  (truncated there: 48 ticks, 9.6 s, of backpropagation through time; its state itself is carried across rollouts).

The keep choice (1.4c; 1.7a: the layout's "keep" 2, KEEP_F 7; 1.4c's "keep" 1 with three numbers is retired, never run): at
each keep reading of his target (five a second: the frame after the head's tick), keep it or re-decide (the simulator's keep
column, sim/duel_env.py). z = keep(cat[s, hands' memory (a number), f]) -> 1, the logit of re-deciding; f = keep_x(): his
target's age out of contact and arrival (s / 10, at most 2), contact (0 or 1), the held target's log-probability under the
present scores (clipped to -10, / 5; a number), arrived out of contact (0 or 1), the seconds since the arrival out of contact
(/ 10, at most 2), a sound heard and a hit taken with the enemy out of view (each exp(-seconds / KEEP_RECENT): 1 just now).
Its start (tools/keep_init.py): the lock made soft, the weights on s, the hands' memory and the last three numbers zero.
keep_g (a buffer, 0 for a save without it): the share of his seconds it decides (the coin at each lock-rule reading; the rest:
the lock rule). Learnt in the head's own term with the target (the trainer).

The weapon part (1.5a; the layout's "weapon", absent before; tools/weapon_init.py): the head informs his weapon choice. wsc(s)
-> one score per choice of the weapon key (no press and the nine weapons), held from tick to tick as the target's scores; wadd
(a buffer, 0 for a save without it) times it is added to the hands' weapon-key logits where the head has a state (the trainer,
the checks): one set of weapon-key scores, as the target's since 1.3b. Its own inputs: the part "wobs" at the end of u (the
columns of W_OBS: the weapon in his hand and whether he can fire, the enemy's weapon in view and since his last death, the hums
heard, the enemy in view and his last known place), read by a layer of their own, winp, added to inp's: tanh(inp(u before
wobs) + winp(wobs)). winp and wsc start at exactly zero: a network given the part answers exactly as it did.

The combat order (1.7, docs/runs/1.7/README.md and BUILD.md; the layout's "cmb", absent before; tools/order_init.py): a kind, then
a candidate by a pointer, then the way. At each keep reading (the frame after its tick) the head reads every candidate's numbers
(the simulator's order_feat: CMB_ROWS rows of CMB_F) and the situation's (ctx). The kind (CMB_KINDS: the target as chosen by the
hands and the head, cut off, spam, break off): ok_s(s) + ok_c(ctx), a kind with no valid candidate shut. The candidate: one scorer
for every candidate (AlphaStar's pointer), g(s, x) = op_v(tanh(op_s(s) + op_x(x))), softmax over the kind's valid candidates. The
same scorer on the 17 targets' rows and the three ways' rows: padd x those scores added to the head's target scores and to the
way's (S5: the hands' rows stay; the head's part). All held to the next keep reading. cmb_g (a buffer): the share of his readings
the order is asked at; padd (a buffer): the adds' share. Learnt in the head's own term with the target and the keep choice. At the
start ok_s, op_s and op_v are zero (the pointer's scores 0, the kind by its context's layer alone); tools/order_init.py fits ok_c,
op_x and op_v to the pros (BUILD.md part 9).
The fire push (1.7; the layout's "fire"): fsc(s) -> 2 scores held so, fadd (a buffer) x them added to the fire key's logits where the
head has a state; learnt by the hands' term on the head's state as a number (s detached). Both start at exactly zero effect.

Numpy only at the top level (the game server imports this file); torch inside the torch functions.

Copied for the teacher (qlbot2 teacher/); trimmed: every torch function, the layouts' making, the keep choice, the order, the instructions, the outlook, the slow halves, desc, np_clear and
np_due; in np_open the weapon, pointer and fire parts and the gate's own test (the add decides for both saves); in np_mix_in the no-mix
return; np_wv_params, np_wv, np_wadd, np_fadd, np_fight keep only their 'part absent' return; in mlp_of the Linear and absent forms; in
np_ctrl the 'none' return and the hands' columns (the readout reads the brain only); in np_feats the zero-filled and resized parts; in
np_tick the read-back's columns (no slowback part) and the plain inp form (the weapon part winp is in both)."""

import numpy as np
PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "fight", "wv", "obs", "hands", "ins", "goal", "slowback", "wobs")   # (1.5a) wobs: the weapon part's inputs (a layout without: 0 wide);
KEEP_FEAT = 7                                                # (1.7a) the simulator's keep_feat() columns (duel_env.KEEP_FEAT)
KSIG = 5                                                     # (2.1, KEEP_SIG) the target's change signals after keep_feat's seven (duel_env.KSIG)
CLIP = 10.0

GOAL_X = 2                                                   # (2.1c) the part "goal" after its one-hot: the target's age, on the held draw
GOAL_AGE = (20.0, 2.0)                                       # ... the age cut at 20 s and counted in twos of seconds (0 .. 10): measured on 2.0e's


def has_goal(L):
    return bool(L is not None and int(L["widths"].get("goal", 0)) > 0)


def np_goal_u(L, kf, on):
    """goal_u() in numpy"""
    n = int(L["n_target"])
    kf = np.asarray(kf, np.float32)
    out = np.zeros((len(kf), n + GOAL_X), np.float32)
    out[np.arange(len(kf)), np.clip(kf[:, 2].astype(np.int64), 0, n - 1)] = 1.0
    out[:, n] = np.clip(kf[:, 0], 0.0, GOAL_AGE[0]) / GOAL_AGE[1]
    out[:, n + 1] = np.asarray(on, np.float32)
    return out


def has_slowplan(L):
    """(2.1d) the layout has the slow plan inside the head"""
    return bool(L is not None and L.get("slowplan"))


def np_plan_params(W):
    """(2.1d) the plan's arrays (l1, l2, l3: weight, bias) from the head's weights (params_np), None without them"""
    ks = ("plan.l1.weight", "plan.l1.bias", "plan.l2.weight", "plan.l2.bias", "plan.l3.weight", "plan.l3.bias")
    return tuple(np.asarray(W[k_], np.float32) for k_ in ks)


def np_plan_odds(PW, L, hs):
    """(2.1d) plan_odds() in numpy: PW from np_plan_params, hs [B, np_state_width] (the state's first `size` columns) -> [B, horizons,
    n_target] float32"""
    S = int(L["size"])
    s = np.asarray(hs, np.float32)[:, :S]
    h = np.maximum(s @ PW[0].T + PW[1], 0.0)
    h = np.maximum(h @ PW[2].T + PW[3], 0.0)
    z = (h @ PW[4].T + PW[5]).astype(np.float64).reshape(len(s), len(L["slowplan"]["horizons"]), int(L["n_target"]))
    z = np.exp(z - z.max(-1, keepdims=True))
    return (z / z.sum(-1, keepdims=True)).astype(np.float32)


def np_pull(odds_h, g, floor):
    """(2.1d) pull_vec() in numpy: [B, n_target], rounded to half precision"""
    return (np.float32(g) * np.log(np.maximum(np.asarray(odds_h, np.float32), np.float32(floor)))).astype(np.float16).astype(np.float32)


def has_slowhalf(L):
    """(2.1e) the layout has the slow halves inside the head"""
    return bool(L is not None and L.get("slowhalf"))


def has_outlook(L):
    """(2.1f) the layout has the outlook inside the head"""
    return bool(L is not None and L.get("outlook"))


def has_parts22(L):
    return bool(L is not None and L.get("trk22") and L.get("desc22"))


def np_kf_end(env):
    """(2.1c) the simulator's keep_feat() rows with one more column: his target ended (reached and not an arrival, gone, a spawn):
    what the held draw's players read (test_suite.Policy.act, plugins/netpass.py)"""
    n = env.n
    te = (env.intent_done[:n] & ~env.intent_arr[:n]) | env.intent_gone[:n] | env.intent_new[:n]
    return np.concatenate([env.keep_feat(), te.astype(np.float32)[:, None]], 1)


def ctrl_src(L):
    """the ctrl slot's source ("none" for a layout made before it was wired)"""
    return str(L.get("ctrl_src", "none") or "none")


def np_wv_params(ck, L):
    """(1.9a, the part wv, numpy) the shadow win value's arrays from a checkpoint's top-level "win_value", None for a layout without
    the part or a file without it"""
    if not int(L["widths"].get("wv", 0)) or not ck.get("win_value"):
        return None


def np_wv(P, s_brain, hands):
    """(1.9a) wv_t() in numpy: P from np_wv_params (None: None)"""
    if P is None:
        return None


# ------------------------------------------------------------------------------------------------------------------ numpy
def params_np(sd, prefix="head2."):
    out = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = np.asarray(v.cpu().numpy() if hasattr(v, "cpu") else v, np.float32)
    return out


def np_state_width(L):
    """per seat: [s (size) | valid]"""
    return int(L["size"]) + 1


def np_open(W):
    """the head acts (its gate above 0 and plan_in or target not all zero; or, b1.4a, its mix above 0 and target not all zero)"""
    tg_ = np.abs(W["target.weight"]).sum() + np.abs(W["target.bias"]).sum()
    if (float(np.asarray(W.get("mix", 0.0))) > 0 or float(np.asarray(W.get("add", 0.0))) > 0) and tg_ > 0:
        return True


def np_mix_in(W, L, hs, lg):
    """(b1.4a) the intention's logits lg [B, n_target] (the hands', before the gate's bias is added) with the mix: (1 - k) x
    the hands' + k x its own choice, k = mix where it has a state (hs [B, np_state_width]); (1.3b) + add x its own where it
    has a state. Unchanged with mix and add 0"""
    m = float(np.asarray(W.get("mix", 0.0)))
    ad = float(np.asarray(W.get("add", 0.0)))
    S = int(L["size"])
    s, ok = hs[:, :S], hs[:, S:S + 1]
    k = np.float32(m) * ok
    raw = s @ W["target.weight"].T + W["target.bias"]
    return ((1.0 - k) * lg + (k + np.float32(ad) * ok) * raw).astype(np.float32)


def np_wadd_on(W):
    """(1.5a) the arrays have the weapon part, its add above 0 and its scores not all zero"""
    return ("wsc.weight" in W and float(np.asarray(W.get("wadd", 0.0))) > 0
            and float(np.abs(W["wsc.weight"]).sum() + np.abs(W["wsc.bias"]).sum()) > 0)


def np_wadd(W, L, hs):
    """(1.5a) what the weapon key's logits get [B, weapon] from the state hs [B, np_state_width]: wadd x its scores where it has a
    state; None without the part or at wadd 0"""
    if "wsc.weight" not in W or not float(np.asarray(W.get("wadd", 0.0))) > 0:
        return None


def np_fadd(W, L, hs):
    """(1.7) what the fire key's logits get [B, 2] from the state hs: fadd x its fire scores where it has a state; None without the
    part or at fadd 0"""
    if "fsc.weight" not in W or not float(np.asarray(W.get("fadd", 0.0))) > 0:
        return None


def np_adds(W, L, hs):
    """(the fast GRU input's addition [B, enc], the intention's bias [B, n_target]) from the state hs [B, np_state_width]"""
    S = int(L["size"])
    s, ok = hs[:, :S], hs[:, S:S + 1]
    g = np.float32(W.get("gate", 0.0))
    plan = np.tanh(s @ W["plan_out.weight"].T + W["plan_out.bias"]) * ok
    gin = g * (plan @ W["plan_in.weight"].T + W["plan_in.bias"]) * ok
    bias = g * (s @ W["target.weight"].T + W["target.bias"]) * ok
    return gin.astype(np.float32), bias.astype(np.float32)


def np_mlp(P, x):
    """Linear (2 arrays) or Linear-ReLU-Linear (4)"""
    return np.maximum(x @ P[0].T + P[1], 0.0) @ P[2].T + P[3]


def mlp_of(sd, name):
    """a readout's arrays from a state dict: name.0/name.2 (Sequential) or name.weight (Linear); None if absent"""
    g = lambda k: np.asarray(sd[k].cpu().numpy() if hasattr(sd[k], "cpu") else sd[k], np.float32)
    if name + ".0.weight" in sd:
        return tuple(g("{}.{}.{}".format(name, i, w)) for i in (0, 2) for w in ("weight", "bias"))


def np_ctrl_params(sd, L):
    """(the ctrl slot, numpy) the arrays of the readout the layout names (Linear-ReLU-Linear), None for "none" or absent"""
    src = ctrl_src(L)
    return mlp_of(sd, "control." + src)


def np_ctrl(P, s_brain, hands=None):
    """control_t() in numpy: P from np_ctrl_params (None: None); hands: the hands' memory after the frame (for "both")"""
    x = np.asarray(s_brain, np.float32)
    m = int(P[0].shape[1]) - x.shape[1]
    x = x.astype(np.float16).astype(np.float32)
    return (1.0 / (1.0 + np.exp(-np_mlp(P, x))) - 0.5).astype(np.float32)


def np_fight_params(sd, L):
    """(1.7b, the part fight, numpy) the fight odds readout's arrays (sim/fightodds.py's "fight.both"), None for a layout without the
    part or a network without the readout"""
    if not int(L["widths"].get("fight", 0)):
        return None


def np_fight(P, s_brain, hands):
    """(1.7b) fight_t() in numpy: P from np_fight_params (None: None)"""
    if P is None:
        return None


def np_feats(L, brain=None, trk=None, trz=None, ahead=None, ctrl=None, obs=None, hands=None, fight=None, ins=None, wv=None, goal=None, slowback=None):
    """feats() in numpy"""
    src = dict(brain=brain, trk=trk, trz=trz, ahead=ahead, ctrl=ctrl, obs=obs, hands=hands, wobs=obs, fight=fight, ins=ins, wv=wv, goal=goal,
               slowback=slowback)
    B = len(next(v for v in src.values() if v is not None))
    cols = []
    for p in PARTS:
        w = int(L["widths"].get(p, 0))
        if w == 0:
            continue
        v = src[p]
        v = np.asarray(v, np.float32)
        if p in ("obs", "wobs"):                             # (1.5a: wobs, the weapon part's columns of the same inputs)
            v = v[:, np.asarray(L[p + "_cols"], np.int64)]
        if p in ("trk", "trz", "ahead", "ctrl", "fight", "ins", "wv", "goal"):
            v = np.clip(v, -CLIP, CLIP)
        cols.append(v)
    return np.concatenate(cols, 1).astype(np.float16).astype(np.float32)


def np_tick(W, L, u, hs):
    """a tick for these rows: u [m, u_width], hs [m, np_state_width] -> the state after"""
    S = int(L["size"])
    s = hs[:, :S]
    n0 = int(W["inp.weight"].shape[1])                      # (1.5a) with the weapon part: inp on u before wobs, winp on wobs
    if "winp.weight" in W and u.shape[1] > n0:
        p = np.tanh(np.ascontiguousarray(u[:, :n0]) @ W["inp.weight"].T + W["inp.bias"] +
                    (np.ascontiguousarray(u[:, n0:]) @ W["winp.weight"].T + W["winp.bias"]))
    gi = p @ W["gru.weight_ih"].T + W["gru.bias_ih"]
    gh = s @ W["gru.weight_hh"].T + W["gru.bias_hh"]
    r = 1.0 / (1.0 + np.exp(-(gi[:, :S] + gh[:, :S])))
    z = 1.0 / (1.0 + np.exp(-(gi[:, S:2 * S] + gh[:, S:2 * S])))
    n = np.tanh(gi[:, 2 * S:] + r * gh[:, 2 * S:])
    out = np.empty_like(hs)
    out[:, :S] = (1 - z) * n + z * s
    out[:, S] = 1.0
    return out.astype(np.float32)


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


# ---- The trainer's part (W-045, the trainer of 3.0c carried): copied from the first repository's sim/head2.py at 3.0c (47f2017), the
# definitions teacher/train/trainer30.py executes for 3.0c's network (measured: the two-update proof's coverage) that the teacher's copy
# above did not carry, with the names they read. Copied, not changed.


KEEP_F = 7


KEEPQ_F = 2 + KSIG


CMB_KINDS = ("target", "cut", "spam", "out")


CMB_NK = len(CMB_KINDS)

CMB_NEW, CMB_T, CMB_W = 19, 17, 3


CMB_ROWS = CMB_T + CMB_NEW + CMB_W

CMB_F, CMB_NCTX, CMB_HID = 34, 14, 64


def has_plan(mod):
    """(2.1d) the module has the slow plan inside (head2.plan.*, the buffers pull_g and pull_h)"""
    return mod is not None and hasattr(mod, "pull_g") and hasattr(mod, "plan")


def plan_odds(mod, s):
    """(2.1d) the plan's odds [B, horizons, n_target] from the head's state s [B, size] (no gradient)"""
    import torch
    with torch.no_grad():
        return torch.softmax(mod.plan(s.detach().float()), -1)


def pull_vec(odds_h, g, floor):
    """(2.1d) the pull on the target's logits [B, n_target]: g x log(max(odds of the pull's horizon, floor)), rounded to half precision (the
    trainer keeps it so a frame and adds it again in the learner to the bit; the checks' player and the plugin round it the same way). g: a
    number or [B, 1]"""
    import torch
    return (g * torch.log(odds_h.float().clamp(min=float(floor)))).half().float()


def n_weights(L):
    U, I, S, P, E, N, Hh = u0_width(L), L["inp"], L["size"], L["plan"], L["enc"], L["n_target"], L["widths"]["hands"]
    Wo, Nw = int(L["widths"].get("wobs", 0)), int(L.get("weapon", 0) or 0)
    return (U * I + I) + 3 * S * (I + S) + 6 * S + (S * P + P) + (P * E + E) + (S * N + N) + (S + Hh + 1) + \
        ((S + Hh + KEEP_F + 1) if L.get("keep") else 0) + ((KEEPQ_F + 1) if L.get("keepq") else 0) + ((Wo * I + I) + (S * Nw + Nw) if Nw else 0) + \
        ((S * CMB_NK + CMB_NCTX * CMB_NK + CMB_NK + S * CMB_HID + CMB_F * CMB_HID + 2 * CMB_HID + 1) if L.get("cmb") else 0) + \
        ((S * 2 + 2) if L.get("fire") else 0) + \
        ((lambda I_: 2 * (S + int(I_["xf"]) + 2) * int(I_["hid"]) + (int(I_["a"]) + 1) * int(I_["hid"]) + int(I_["hid"]) + 1
          + (int(I_["hid"]) + 1) * int(I_["nw"]) + ((int(I_["hid"]) + 1) if I_.get("quiet") else 0))(L["ins"]) if L.get("ins") else 0) + \
        ((lambda Hs_, In_, Out_: len(L["slowhalf"]["clocks"]) * ((In_ + 1) * Hs_ + 6 * Hs_ * Hs_ + 6 * Hs_ + (Hs_ + 1) * Hs_ + (Hs_ + 1) * Out_))(
            int(L["slowhalf"]["hid"]), S + int(L["widths"]["goal"]), len(L["slowhalf"]["horizons"]) * N) if L.get("slowhalf") else 0) + \
        ((lambda Ho_, Oo_: (S + 1) * Ho_ + (Ho_ + 1) * Ho_ + (Ho_ + 1) * Oo_)(int(L["outlook"]["hid"]), (len(L["outlook"]["kinds"])
          + len(L["outlook"].get("facts") or ())) * (N + 1)) if L.get("outlook") else 0) +         ((lambda T_: (int(T_["width"]) + 1) * int(T_["hid"]) + (int(T_["hid"]) + 1) * int(T_["hid"]) + (int(T_["hid"]) + 1) * len(T_["outs"]))(L["trk22"])
         if L.get("trk22") else 0) +         ((lambda D_: len(D_["sibs"]) * ((S + len(D_["sit"]) + 1) * int(D_["hid"]) + len(D_["tgt"]) * int(D_["hid"]) + (int(D_["hid"]) + 1) * int(D_["hid"])
                                        + (int(D_["hid"]) + 1) * (len(D_["kinds"]) + len(D_["facts"]))))(L["desc22"]) if L.get("desc22") else 0) +         (((S + 1) * int(L["vw"]["hid"]) + int(L["vw"]["hid"]) + 1) if L.get("vw") else 0)


def describe(L):
    return ("strategy head (v0.4.3): GRU {} a tick every {} frames ({:.2f} s) on {} numbers ({}), plan {} into the hands' "
            "input, a bias on {} intentions, its value at gamma {} ({:.0f} s); {:,} weights").format(
        L["size"], L["every"], L["every"] * 0.025, u_width(L),
        " + ".join("{} {}{}".format(p, L["widths"].get(p, 0), "" if L["on"].get(p, 1) else " (off)") for p in PARTS if L["widths"].get(p, 0)),
        L["plan"], L["n_target"], L["gamma"], 0.025 / max(1e-9, 1.0 - L["gamma"]), n_weights(L)) + \
        ("; its weapon part: {} scores added to the weapon key's, its {} inputs read by winp".format(L["weapon"], L["widths"].get("wobs", 0))
         if L.get("weapon") else "") + \
        ("; the combat order: {} kinds ({}), a pointer of {} over {} candidates of {} numbers".format(
            CMB_NK, ", ".join(CMB_KINDS), CMB_HID, CMB_ROWS, CMB_F) if L.get("cmb") else "") + \
        ("; the fire push: 2 scores added to the fire key's" if L.get("fire") else "") +         ("; the keep choice (1.7a's) and its quiet layer on the stay value and {} change signals (2.1)".format(KSIG) if L.get("keepq") else
         ("; the keep choice (1.7a's)" if L.get("keep") else "")) + \
        ("; the slow plan inside (2.1d): {} -> {} -> {} -> {} horizons {} x {} targets, refreshed every {} keep readings, the pull's floor {}".format(
            L["size"], L["slowplan"]["hid"], L["slowplan"]["hid"], len(L["slowplan"]["horizons"]), L["slowplan"]["horizons"], L["n_target"],
            L["slowplan"]["every"], L["slowplan"]["floor"]) if has_slowplan(L) else "") + \
        ("; the slow halves inside (2.1e): {} of {} (head state + goal -> {} -> GRU {} -> {} -> horizons {} x {}), clocks {} head ticks, the "
         "read-back {} columns".format(len(L["slowhalf"]["clocks"]), L["slowhalf"]["hid"], L["slowhalf"]["hid"], L["slowhalf"]["hid"],
                                       L["slowhalf"]["hid"], L["slowhalf"]["horizons"], L["n_target"], L["slowhalf"]["clocks"],
                                       L["widths"].get("slowback", 0)) if has_slowhalf(L) else "") + \
        ("; the outlook inside (2.1f): {} -> {} -> {} -> kinds {} x ({} targets + goal-blind)".format(
            L["size"], L["outlook"]["hid"], L["outlook"]["hid"], L["outlook"]["kinds"], L["n_target"]) if has_outlook(L) else "") +         ("; its facts {}".format(L["outlook"]["facts"]) if (has_outlook(L) and L["outlook"].get("facts")) else "") +         ("; (2.2a) the tracker {} -> {} -> {} -> {} outputs; the desc outlooks {} ({} situation + {} per target numbers -> {}); the second "
         "value {} -> 1".format(L["trk22"]["width"], L["trk22"]["hid"], L["trk22"]["hid"], len(L["trk22"]["outs"]), L["desc22"]["sibs"],
                                len(L["desc22"]["sit"]), len(L["desc22"]["tgt"]), L["desc22"]["hid"], L["vw"]["hid"]) if has_parts22(L) else "")


def wv_t(mod, s_brain, hands, L=None):
    """(1.9a, the part wv) his shadow win value (sim/win_value.py's module beside the network: the brain's state and the hands' memory,
    at half precision) -> [B, 1] (no_grad, detached); None (zeros in the part) for a layout without the part or no module"""
    import torch
    if mod is None or (L is not None and not int(L["widths"].get("wv", 0))):
        return None
    with torch.no_grad():
        x = s_brain.detach().float()
        m = int(mod[0].in_features) - x.shape[1]
        x = torch.cat([x, hands.detach()[:, :m].float()], 1)
        return mod(x.half().float()).float().detach()


FAST_GAE = False


_GAE_JIT = None


def _get_gae_jit():
    global _GAE_JIT
    if _GAE_JIT is None:
        import torch

        @torch.jit.script
        def _gae_scan(rew: torch.Tensor, val: torch.Tensor, done: torch.Tensor, gamma: float, lam: float):
            T = rew.shape[0]
            adv = torch.zeros_like(rew)
            last = torch.zeros_like(rew[0])
            gl = gamma * lam
            for t in range(T - 1, -1, -1):
                nt = 1.0 - done[t]
                dl = rew[t] + gamma * val[t + 1] * nt - val[t]
                last = dl + gl * nt * last
                adv[t] = last
            return adv, adv + val[:T]

        _GAE_JIT = _gae_scan
    return _GAE_JIT


def gae(rew, val, done, gamma, lam, fast=False):
    """the head's advantages and returns: rew, done [T, B], val [T + 1, B]"""
    if fast or FAST_GAE:
        return _get_gae_jit()(rew, val, done, float(gamma), float(lam))
    import torch
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(rew[0])
    for t in reversed(range(T)):
        nt = 1.0 - done[t]
        dl = rew[t] + gamma * val[t + 1] * nt - val[t]
        last = dl + gamma * lam * nt * last
        adv[t] = last
    return adv, adv + val[:T]


CTRL_SRCS = ("none", "belief", "both")                     # (the ctrl slot's source: sim/control.py's readouts by name)
