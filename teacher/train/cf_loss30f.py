"""(3.0f, stage S5; docs/runs/3.0f/CARD.md 2a to 2d, 2f, 2i, 3a, 3d; BUILD.md ANSWERS 1 to 4) The learning signals of the counterfactual
labels, one term each, and the every-frame part's own lesson. Read by teacher/train/ppo_epoch30.py on every minibatch of a 3.0f network.

EACH SIGNAL is an all-action term: the expected label under his own odds of the output it trains, E = sum_k p_k v_k (v the label's value of
each of the output's values, worked out from the simulator's truth: game/cf_*.py, docs/runs/3.0f/LABELS_BUILT.md), raised. Its gradient on
the output's scores is analytic: dE/dz_k = p_k (v_k - E). The term is written as a surrogate, -sum_k (c g_k) z_k with g held fixed, so its
gradient on the scores is exactly the signal's. The scores z are the trained parts recomputed from his memory UNDER THE GRADIENT (owner
12-13, in place of BUILD.md ANSWERS 3's stop at the memory): the chooser, the triggers, the movement-and-aim part's heads and their rows, the
side part's reading layers and its add to his memory, and through his memory its GRU, encoder and attention; the item picker's target layer
on its own state, its GRU and its item facts' layer (head2.xinp); for the dodge the movement part's gate and motor layer (the movement
network itself read detached). The old weapon rows stay held. The bounding below is measured on the scores, so his memory receives each
signal already levelled and capped.

THE LEVEL (owner 12-13, "option A"): each signal is scaled automatically so its push starts level with the usual pay's push on the same
scores, in place of a hand-set weight a signal: s = f30_level x U / max(S, 1e-30), U and S running averages (decay f30_level_decay a
minibatch, both from 0) of the usual pay's push and the signal's own (gated, unscaled) push over the minibatches with at least f30_level_min_frames of
its frames; s at most f30_scale_max; a minibatch with fewer frames is left unscaled (s = 1) and counted. s carries no gradient. The running
averages are kept on ctx (Level) and saved in the run folder (f30_level.json) after every update, so a resume continues them.

THE BOUNDING RULE (card 2i; ANSWERS 1, 2, 4), the same for every signal, after the level:
  1. the gate: on a frame where the output's own chance ratio of the played value against the played (proximal) odds is already past
     1 + clip and the signal raises the played value's score (g_a > 0), or past 1 - clip and the signal lowers it (g_a < 0), the signal's
     gradient on that frame is zero (the trainer's clip, ctx.clip);
  2. the cap: over the minibatch, the norm of the signal's gradient on the scores of the outputs it trains is at most `f30_cap` (3) times
     the norm of the usual pay's whole PPO term on the same scores (its gradient there, analytic: dpg/dlp x mask x (onehot - p); every
     share at 1); above it the signal is scaled down to the cap. The cost: one autograd.grad of the PPO term on its summed log-chance a
     minibatch, and the analytic gradients (no backward pass of its own);
  3. its decays and size costs: ppo_loss30.f30_costs and ppo_epoch30._f30_decays;
  4. its readouts: its push before and after the level's scale, the scale (mean), the usual pay's push on the same scores, the share of
     minibatches the cap scaled it down and the share left unscaled (too few frames), and the alarm (scaled down by the cap in more than
     f30_alarm_capped of the minibatches, or its push after the level under f30_alarm_low of the usual's).

THE SIGNALS (their frames; v; the scale):
  weapon   (2a, 3a) frames with the label finished (cfw_ok) and the weapon finger free; the weapon key's ten values: "press nothing" and the
           held weapon's key score what the weapon in his hand would deal, every other owned weapon's key what it would deal, a key of a
           weapon he does not own what the held one would (pressing it keeps the weapon); damage points / f30_cf_weapon_unit (25)
  fire     (2b) frames with the fire-or-hold label finished (cff_ok) whose fire output counts (fire_mask: a click weapon ready by the game's
           test; a beam with the finger free, the label's own rule); v = (hold, fire) for the weapon in his hand; / f30_cf_fire_unit
  aim      (2c) the judged frames (cfa rows); turn and pitch: each bin's chance its settled shot hits under his own odds of the other axis
           (held fixed), or "closer is better" where nothing hits (cf_aim.cf_aim_scores, here in torch: aim_scores)
  freelook (2d) the labelled frames without the enemy in a clear line (cfl rows): each bin's score the bell exp(-a^2 / (2 x bell^2)) of
           its settled angle a to the direction of the enemy's next appearance, under his odds of the other axis (so two doorways give two
           peaks, not the wall between); x the label's weight exp(-t / 0.5 s); the turn only where the label judged it
           (not airborne over 330 units a second), the pitch always
  price    (2f) his target readings (the item picker's frames) with a pad's label ready (cfp_ok: reachable before the enemy took it, the
           arrival inside the rollout); the rocket launcher, railgun and lightning gun targets only (3, 4, 5): the truth-side price of the
           missing weapon / f30_cf_price_unit (5); its surrogate on those three scores only
  dodge    (2e) the threat frames with the label finished (cfd_ok) on which his hand read the body keys: the 27 combinations of the
           three body-key outputs' values (forward or back x strafe x jump or crouch, combination c = 9 x fwd + 3 x strafe + vertical); v_c =
           - cfd[c] (the label: each combination's damage taken over the next four frames plus 0.9 x his own splash, less the played
           combination's, in units of 25), the expected value under his joint odds (the product of the three outputs' odds) over the
           combinations the label marks playable (renormalised over them: a combination not playable counts for nothing), its gradient on
           each output's score k the playable combinations' P(c) (v_c - E) with that value, over their total chance. It
           reaches the movement-and-aim part's keys head and its reading layer and the old movement part's gate and motor layer (their
           body-key rows), his memory and the movement network read detached. Present only where the game makes the label (its arrays in
           env.cf_take's result: "cfd", "cfd_mask", "cfd_ok")

THE EVERY-FRAME PART'S LESSON (3d): its worth answer [n, 9, 0] against cfw / 100 (squared error, every weapon, frames cfw_ok), its hit answer
of the held weapon against "a shot now would hit", taken from the aim label's grid at the cell he played (judged frames), binary cross
entropy. Its inputs are detached (side30f.SidePart.efp): its gradient stays in the part (his memory gets none from it). x f30_efp_w. It is
not a signal on his play and is not levelled."""
import json
import os

import torch
import torch.nn.functional as F

SIGNALS = ("weapon", "fire", "aim", "freelook", "price", "dodge")
BODY_J = (0, 1, 2)                                           # forward or back, strafe, jump or crouch: three values each
TURN_J, PITCH_J, FIRE_J, WEAPON_J = 3, 4, 5, 6
PRICE_TARGETS = (3, 4, 5)                                    # the rocket launcher, railgun, lightning gun targets (the game's INTENTS)
NW = 9


def _cf_aim_consts():
    import cf_common  # noqa: F401  (game/ on the path, as the trainer has it; cf_common first: it brings in its parts)
    import cf_aim
    return float(cf_aim.CLOSER), float(cf_aim.CLOSER_DEG), int(cf_aim.NT), int(cf_aim.NP)


# ---------------------------------------------------------------------------------------------------------------- the pieces
def unpack_bits(p, n):
    """numpy's packbits (big-endian) undone in torch: p uint8 [..., B] -> float32 [..., n]"""
    sh = torch.arange(7, -1, -1, device=p.device, dtype=torch.uint8)
    b = (p.unsqueeze(-1) >> sh) & 1
    return b.reshape(tuple(p.shape[:-1]) + (-1,))[..., :n].float()


def ev_grad(P, v):
    """the expected value E = sum_k P_k v_k [...] and its gradient on the scores g = P (v - E) [..., K]"""
    E = (P * v).sum(-1, keepdim=True)
    return P * (v - E), E.squeeze(-1)


def aim_scores(hits, et, ep, qt, qp):
    """game/cf_aim.py cf_aim_scores in torch: hits [k, 61, 35] (0/1), et [k, 61], ep [k, 35] the settled errors (degrees), qt [k, 61], qp
    [k, 35] his odds -> (turn [k, 61], pitch [k, 35]): a bin's hit chance under the other axis's odds; where no cell hits, - CLOSER x
    min(the error with the other axis's best / CLOSER_DEG, 1)"""
    closer, cdeg, _, _ = _cf_aim_consts()
    st = torch.einsum("kij,kj->ki", hits, qp)
    sp = torch.einsum("kij,ki->kj", hits, qt)
    et, ep = et.abs(), ep.abs()
    none = hits.flatten(1).amax(1) == 0
    ct = -closer * (torch.hypot(et, ep.min(1, keepdim=True).values) / cdeg).clamp(max=1.0)
    cp = -closer * (torch.hypot(ep, et.min(1, keepdim=True).values) / cdeg).clamp(max=1.0)
    return torch.where(none[:, None], ct, st), torch.where(none[:, None], cp, sp)


def freelook_scores(et, ep, qt, qp, bell):
    """2d: each turn bin's expected bell score under his pitch odds, each pitch bin's under his turn odds; the bell exp(-a^2 / (2 bell^2))
    of a pair's settled angle a = |(turn error, pitch error)| to the direction of the appearance (degrees) -> (turn [k, 61], pitch [k, 35])"""
    g = torch.exp(-(et[:, :, None] ** 2 + ep[:, None, :] ** 2) / (2.0 * float(bell) ** 2))
    return torch.einsum("kij,kj->ki", g, qp), torch.einsum("kij,ki->kj", g, qt)


def weapon_values(cfw, held, owned):
    """2a on the weapon key's ten values: cfw [..., 9] (damage points), held [...] the weapon in his hand, owned [..., 9] bool -> [..., 10]:
    "press nothing" the held weapon's, each key its weapon's where owned, the held weapon's where not (pressing it keeps the weapon)"""
    vh = cfw.gather(-1, held.long().clamp(0, NW - 1).unsqueeze(-1))
    vk = torch.where(owned, cfw, vh.expand_as(cfw))
    return torch.cat([vh, vk], -1)


def played_set(act, K):
    """[..., K] 0/1: the values a stored action counts as played: a plain value; the vertical key's 3 ("not jump": none or crouch) and 4
    (not read: every value); a key set's code (torch_policy.KS_CODE + bits: those values)"""
    av = act.long()
    ks = 64
    k = torch.arange(K, device=av.device)
    plain = (av[..., None] == k).float()
    notjump = torch.tensor([1.0, 0.0, 1.0][:K], device=av.device).expand(av.shape + (K,)) if K == 3 else plain
    every = torch.ones(av.shape + (K,), device=av.device)
    bits = (((av - ks).clamp(min=0)[..., None] >> k) & 1).float()
    out = torch.where((av >= ks)[..., None], bits, plain)
    if K == 3:
        out = torch.where((av == 3)[..., None], notjump, out)
        out = torch.where((av == 4)[..., None], every, out)
    return out


def gate(g_a, r, clip):
    """ANSWERS 1: True where the signal may push this frame: not where the played value's ratio r is past 1 + clip and the signal raises
    it (g_a > 0), nor past 1 - clip and the signal lowers it (g_a < 0)"""
    return ~(((g_a > 0) & (r > 1.0 + clip)) | ((g_a < 0) & (r < 1.0 - clip)))


def usual_grad(a_lp, P, act, mask):
    """the usual pay's PPO term's gradient on an output's scores: dpg/dlp [T, n] x its mask x (d log P(played) / d scores): onehot - P for
    a plain value, P on the played set / P(set) - P for a set (played_set)"""
    m = played_set(act, P.shape[-1]).to(P.dtype)
    ps = (m * P).sum(-1, keepdim=True).clamp(min=1e-30)
    return (a_lp * mask)[..., None] * (m * P / ps - P)


def cap_scale(g_sig, g_usual, cap):
    """ANSWERS 2: (scale, signal norm, usual norm, capped): the signal scaled to at most cap x the usual pay's norm on the same scores"""
    ns, nu = g_sig.norm(), g_usual.norm()
    capped = bool(ns > cap * nu)
    return (cap * nu / ns.clamp(min=1e-30) if capped else torch.ones((), device=ns.device)), float(ns), float(nu), capped


class Level:
    """the level's running averages a signal (see the module's note): U (the usual pay's push), S (the signal's own push, gated and
    unscaled), n (the minibatches they hold). Kept on ctx; saved in the run folder after every update (save), read at the first use (load)"""
    FILE = "f30_level.json"

    def __init__(self, level, decay, scale_max, min_frames):
        self.level, self.decay, self.smax, self.minf = float(level), float(decay), float(scale_max), float(min_frames)
        self.st = {k: dict(U=0.0, S=0.0, n=0) for k in SIGNALS}

    def scale(self, name, ns, nu, frames):
        """(s, scaled): s from the running averages after this minibatch's pushes; 1 (not scaled) under the frames' floor or before any
        minibatch counted"""
        e = self.st[name]
        if frames < self.minf or not (ns > 0.0):
            return 1.0, False
        e["U"] = self.decay * e["U"] + (1.0 - self.decay) * float(nu)   # (from 0: their ratio weighs the first minibatches alike, as a
        e["S"] = self.decay * e["S"] + (1.0 - self.decay) * float(ns)   # plain mean, instead of holding the first one's numbers)
        e["n"] += 1
        return min(self.level * e["U"] / max(e["S"], 1e-30), self.smax), True

    def save(self, folder, run_update):
        p = os.path.join(folder, self.FILE)
        with open(p + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(dict(run_update=int(run_update), level=self.level, decay=self.decay, state=self.st), fh, indent=1)
        os.replace(p + ".tmp", p)

    def load(self, folder):
        """the saved running averages, if the run folder holds them -> the run-update they were saved after (None: none)"""
        p = os.path.join(folder, self.FILE)
        if not os.path.isfile(p):
            return None
        d = json.load(open(p, encoding="utf-8"))
        for k, v in d["state"].items():
            if k in self.st:
                self.st[k] = dict(U=float(v["U"]), S=float(v["S"]), n=int(v["n"]))
        return d.get("run_update")


class Pushes:
    """the readouts of the level and the bounding rule a update: per signal, its push before and after the level (before the cap), the
    usual pay's push on the same scores, the scale, the minibatches seen, capped and left unscaled, the frames it taught on"""

    def __init__(self):
        self.d = {k: dict(signal=0.0, levelled=0.0, usual=0.0, scale=0.0, n=0, capped=0, unscaled=0, frames=0.0, gated=0.0) for k in SIGNALS}
        self.aim_grad = dict(c2c=0.0, freelook=0.0, ppo=0.0, size=0.0, n=0)

    def add(self, k, ns, nl, nu, s, scaled, capped, frames, gated):
        e = self.d[k]
        e["signal"] += ns
        e["levelled"] += nl
        e["usual"] += nu
        e["scale"] += s
        e["n"] += 1
        e["capped"] += int(capped)
        e["unscaled"] += int(not scaled)
        e["frames"] += float(frames)
        e["gated"] += float(gated)

    def record(self, capped_alarm, low_alarm):
        out = {}
        for k, e in self.d.items():
            n = max(e["n"], 1)
            s, sl, u_ = e["signal"] / n, e["levelled"] / n, e["usual"] / n
            cs = e["capped"] / n if e["n"] else None
            out[k] = dict(signal=round(s, 8), levelled=round(sl, 8), usual=round(u_, 8), ratio=round(sl / u_, 4) if u_ > 0 else None,
                          scale=round(e["scale"] / n, 4), capped_share=None if cs is None else round(cs, 4),
                          unscaled_share=round(e["unscaled"] / n, 4) if e["n"] else None,
                          frames=round(e["frames"] / n, 1), gated_share=round(e["gated"] / max(e["frames"], 1.0), 4),
                          alarm=bool(e["n"] and ((cs or 0.0) > capped_alarm or sl < low_alarm * u_)))
        n = max(self.aim_grad["n"], 1)
        aim = {k: round(v / n, 8) for k, v in self.aim_grad.items() if k != "n"}
        return out, aim


# ---------------------------------------------------------------------------------------------------------------- the terms
def _bound(acc, lev, name, gg, gu, frames, gated, cap):
    """the level and the cap on a signal's gated gradient on its scores gg (zero off its frames), against the usual pay's gu on the same
    scores and frames -> the gradient to apply (no gradient through its scale)"""
    gg, gu = gg.detach(), gu.detach()
    ns, nu = float(gg.norm()), float(gu.norm())
    s, scaled = lev.scale(name, ns, nu, frames)
    gl = gg * s
    c, _, _, capped = cap_scale(gl, gu, cap)
    acc.add(name, ns, ns * s, nu, s, scaled, capped, frames, gated)
    return gl * c


def _term(acc, lev, name, g, P_played_g, r, clip, mask, g_usual, cap, z_add):
    """one signal's surrogate on its scores: g [.., K] the signal's gradient of E on the scores (already times its unit and frame weight,
    zero off its frames); P_played_g [..] g at the played value (the gate's direction); r [..] the played value's ratio; mask [..] its
    frames; g_usual [.., K] the usual pay's gradient on the same scores; z_add [.., K] the scores' trained part, from memory detached"""
    ok = gate(P_played_g, r, clip) & (mask > 0)
    gg = g * ok[..., None].to(g.dtype)
    m = (mask > 0)
    out = _bound(acc, lev, name, gg, g_usual * m[..., None].to(g.dtype), float(m.sum()), float((m & ~ok).sum()), cap)
    return -(out * z_add).sum()


def signal_loss(a, ctx, X, acc, lev):
    """every signal's term on one minibatch (see the module's note). X: the minibatch's pieces (ppo_epoch30._f30_pieces): lg, P (the
    outputs' odds), A, hm (masks), wgt, wsum, a_lp (dpg/dlp), r (the played values' ratios by output), labels (lab), the adds from memory
    detached (adds); lev the level's running averages (Level) -> the summed surrogate loss"""
    clip, cap = float(ctx.clip), float(a.f30_cap)
    wn = X["wgt"] / X["wsum"]
    L = X["lab"]
    total = X["wgt"].new_zeros(())
    # ---- weapon (2a, 3a)
    Pw = X["P"][WEAPON_J]
    v = weapon_values(L["cfw"], X["held_ix"], X["owned"]) / float(a.f30_cf_weapon_unit)
    mw = L["cfw_ok"].float() * X["wfree"].float() * (X["wgt"] > 0).float() * X["hm1"][WEAPON_J]
    gw, _ = ev_grad(Pw, v)
    gw = gw * (wn * mw)[..., None]
    Aw = X["A"][..., WEAPON_J].long().clamp(0, Pw.shape[-1] - 1)
    total = total + _term(acc, lev, "weapon", gw, gw.gather(-1, Aw[..., None]).squeeze(-1), X["r"][WEAPON_J], clip, mw,
                          usual_grad(X["a_lp"], Pw, Aw, X["hm1"][WEAPON_J]), cap, X["adds"]["weapon"])
    # ---- fire or hold (2b)
    Pf = X["P"][FIRE_J]
    mf = L["cff_ok"].float() * X["fire_mask"].float() * (X["wgt"] > 0).float() * X["hm1"][FIRE_J]
    gf, _ = ev_grad(Pf, L["cff"] / float(a.f30_cf_fire_unit))
    gf = gf * (wn * mf)[..., None]
    Af = X["A"][..., FIRE_J].long().clamp(0, 1)
    total = total + _term(acc, lev, "fire", gf, gf.gather(-1, Af[..., None]).squeeze(-1), X["r"][FIRE_J], clip, mf,
                          usual_grad(X["a_lp"], Pf, Af, X["hm1"][FIRE_J]), cap, X["adds"]["fire"])
    # ---- aim (2c) and freelook (2d): on their rows; turn and pitch together under one cap each
    for name in ("aim", "freelook"):
        rows = X["rows"][name]
        if rows is None:
            acc.add(name, 0.0, 0.0, 0.0, 1.0, False, False, 0.0, 0.0)
            continue
        t_, i_ = rows["t"], rows["i"]
        Pt, Pp = X["P"][TURN_J][t_, i_], X["P"][PITCH_J][t_, i_]
        qt, qp = Pt.detach(), Pp.detach()
        if name == "aim":
            st, sp = aim_scores(rows["hits"], rows["et"], rows["ep"], qt, qp)
            wr = wn[t_, i_]
            jt = torch.ones_like(wr)
        else:
            st, sp = freelook_scores(rows["et"], rows["ep"], qt, qp, float(a.f30_freelook_bell))
            wr = rows["w"] * wn[t_, i_]
            jt = rows["turn"].float()
        gt, _ = ev_grad(Pt, st)
        gp, _ = ev_grad(Pp, sp)
        G = torch.zeros_like(X["P"][TURN_J][..., :1]).expand(-1, -1, Pt.shape[-1] + Pp.shape[-1]).clone()
        G[t_, i_] = torch.cat([gt * (wr * jt)[:, None], gp * wr[:, None]], -1)
        mk = torch.zeros_like(X["wgt"])
        mk[t_, i_] = 1.0
        mk = mk * (X["wgt"] > 0).float() * X["hm1"][TURN_J]
        Pa = torch.cat([X["P"][TURN_J], X["P"][PITCH_J]], -1)
        At, Ap = X["A"][..., TURN_J].long(), X["A"][..., PITCH_J].long()
        # the gate, output by output (turn and pitch each against its own ratio)
        okt = gate(G[..., :Pt.shape[-1]].gather(-1, At[..., None]).squeeze(-1), X["r"][TURN_J], clip)
        okp = gate(G[..., Pt.shape[-1]:].gather(-1, Ap[..., None]).squeeze(-1), X["r"][PITCH_J], clip)
        gg = torch.cat([G[..., :Pt.shape[-1]] * okt[..., None], G[..., Pt.shape[-1]:] * okp[..., None]], -1)
        gg = gg * (mk > 0)[..., None].to(gg.dtype)
        gu = torch.cat([usual_grad(X["a_lp"], X["P"][TURN_J], At, X["hm1"][TURN_J]),
                        usual_grad(X["a_lp"], X["P"][PITCH_J], Ap, X["hm1"][PITCH_J])], -1) * (mk > 0)[..., None]
        out = _bound(acc, lev, name, gg, gu, float((mk > 0).sum()), float(((mk > 0) & ~(okt & okp)).sum()), cap)
        acc.aim_grad["c2c" if name == "aim" else "freelook"] += float(out.norm())
        if name == "aim":
            acc.aim_grad["ppo"] += float(torch.cat([usual_grad(X["a_lp"], X["P"][TURN_J], At, X["hm1"][TURN_J]),
                                                    usual_grad(X["a_lp"], X["P"][PITCH_J], Ap, X["hm1"][PITCH_J])], -1).norm())
            acc.aim_grad["n"] += 1
        total = total - (out * X["adds"]["aim"]).sum()
        del Pa
    # ---- the weapon price (2f), on the item picker's rocket, rail and lightning targets
    H = X.get("h2")
    if H is not None and L.get("cfp") is not None:
        k3 = list(PRICE_TARGETS)
        Ph = torch.softmax(H["lmx"].detach().float(), -1)
        okp = L["cfp_ok"].float()
        v = torch.zeros_like(Ph)
        v[..., k3] = L["cfp"] * okp / float(a.f30_cf_price_unit)
        mp = H["m2"] * (okp.sum(-1) > 0).float()
        E = (Ph * v).sum(-1, keepdim=True)
        gp_ = (Ph * (v - E))[..., k3] * okp * (mp / H["ms2"])[..., None]
        Ah = X["A"][..., ctx.I_HEAD].long()
        in3 = torch.zeros_like(Ah, dtype=torch.bool)
        ga_ = torch.zeros_like(mp)
        for j_, k_ in enumerate(k3):
            hit_ = Ah == k_
            in3 = in3 | hit_
            ga_ = torch.where(hit_, gp_[..., j_], ga_)
        ok = gate(ga_, H["r2"].detach(), clip) & (mp > 0)
        gg = gp_ * ok[..., None]
        gu = H["g_usual"][..., k3] * (mp > 0)[..., None]
        out = _bound(acc, lev, "price", gg, gu, float((mp > 0).sum()), float(((mp > 0) & ~ok).sum()), cap)
        total = total - (out * H["z_add"][..., k3]).sum()
    else:
        acc.add("price", 0.0, 0.0, 0.0, 1.0, False, False, 0.0, 0.0)
    # ---- the dodge (2e), on the three body-key outputs together
    if L.get("cfd") is not None and X["adds"].get("body") is not None:
        total = total + dodge_term(a, X, acc, lev, clip, cap, wn)
    return total


def dodge_term(a, X, acc, lev, clip, cap, wn):
    """the dodge's surrogate (see the module's note): the joint odds of the three body-key outputs, the label's 27 values"""
    L = X["lab"]
    P0, P1, P2 = (X["P"][j] for j in BODY_J)
    J = P0[..., :, None, None] * P1[..., None, :, None] * P2[..., None, None, :]          # [T, n, 3, 3, 3]
    play = L["cfd_mask"].float().reshape(J.shape)
    Jp = J * play                                            # (the expected label over the playable combinations, under his odds given
    Zp = Jp.sum((-1, -2, -3)).clamp(min=1e-30)               # that one of them plays: a combination not playable counts for nothing)
    v = -L["cfd"].reshape(J.shape)
    E = (Jp * v).sum((-1, -2, -3)) / Zp
    md = L["cfd_ok"].float() * (X["wgt"] > 0).float() * X["hm1"][BODY_J[0]]
    w = (wn * md / Zp)[..., None]
    D = Jp * (v - E[..., None, None, None])
    g0, g1, g2 = D.sum((-1, -2)) * w, D.sum((-1, -3)) * w, D.sum((-2, -3)) * w
    gs = (g0, g1, g2)
    oks = []
    for j, g in zip(BODY_J, gs):
        ps = played_set(X["A"][..., j], 3)
        oks.append(gate((g * ps).sum(-1), X["r"][j], clip))
    ok = oks[0] & oks[1] & oks[2] & (md > 0)
    gg = torch.cat(gs, -1) * ok[..., None].to(g0.dtype)
    gu = torch.cat([usual_grad(X["a_lp"], X["P"][j], X["A"][..., j], X["hm1"][j]) for j in BODY_J], -1) * (md > 0)[..., None].to(g0.dtype)
    out = _bound(acc, lev, "dodge", gg, gu, float((md > 0).sum()), float(((md > 0) & ~ok).sum()), cap)
    return -(out * X["adds"]["body"]).sum()


def efp_lesson(a, X):
    """3d: the every-frame part's own lesson (see the module's note) -> (loss, readouts: per weapon the summed absolute error in damage
    points and frames, the rank agreement's sum and frames, the hit's summed BCE and frames)"""
    L = X["lab"]
    efp = X["efp"]                                            # [T, n, 9, 2] with its gradient (inputs detached)
    mw = L["cfw_ok"].float() * (X["wgt"] > 0).float()
    e = efp[..., 0] - L["cfw"] / 100.0
    lw = ((e ** 2).mean(-1) * mw).sum() / mw.sum().clamp(min=1.0)
    out = dict(err=(e.detach().abs() * 100.0 * mw[..., None]).sum((0, 1)), n=mw.sum().detach())
    with torch.no_grad():                                     # the rank order against the truth: Spearman over the nine, frame by frame
        m = mw > 0
        if bool(m.any()):
            a_ = efp[..., 0].detach()[m].argsort(-1).argsort(-1).float()
            b_ = L["cfw"][m].argsort(-1).argsort(-1).float()
            a_, b_ = a_ - a_.mean(-1, keepdim=True), b_ - b_.mean(-1, keepdim=True)
            rho = (a_ * b_).sum(-1) / (a_.norm(dim=-1) * b_.norm(dim=-1)).clamp(min=1e-9)
            out["rank"], out["rank_n"] = rho.sum(), torch.tensor(float(m.sum()), device=rho.device)
        else:
            out["rank"], out["rank_n"] = torch.zeros((), device=efp.device), torch.zeros((), device=efp.device)
    lh = efp.new_zeros(())
    rows = X["rows"]["aim"]
    if rows is not None and len(rows["t"]):
        t_, i_ = rows["t"], rows["i"]
        At, Ap = X["A"][t_, i_, TURN_J].long(), X["A"][t_, i_, PITCH_J].long()
        y = rows["hits"][torch.arange(len(t_), device=At.device), At, Ap]
        w_ = rows["weapon"].long().clamp(0, NW - 1)
        o = efp[t_, i_, w_, 1]
        wr = (X["wgt"][t_, i_] > 0).float()
        bce = F.binary_cross_entropy_with_logits(o, y, reduction="none")
        lh = (bce * wr).sum() / wr.sum().clamp(min=1.0)
        out["hit_bce"], out["hit_n"] = (bce.detach() * wr).sum(), wr.sum()
    else:
        out["hit_bce"], out["hit_n"] = efp.new_zeros(()), efp.new_zeros(())
    return float(a.f30_efp_w) * (lw + lh), out
