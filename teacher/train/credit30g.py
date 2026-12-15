"""(3.0g G3; docs/runs/3.0g/CARD.md section 2; BUILD.md "Changes after Gemini's review", the bullet "G3, the credit term", which is built
here where it and the card's formula differ) The credit term of a moment's played options, and the every-frame part's worth lesson from them.

THE OPTIONS' VALUES (prep: values). Each credited moment (teacher/train/copies30g.py end_rollout) holds its played options: the real
match's own first (whatever it played: the machine gun too), then each copy's given option. Each option's value is the pay collected over
its frames plus, at its end, the critic that sees the truth's value (teacher/train/critic30g.py), discounted as the trainer discounts:
Q = pay1 + disc1 x V(end) for the usual pay, and the same of the long pay with the long value's two outputs; an option's value adds the long
value's share as the usual advantage does (long_c x (long - short), ppo_prep30._gae's long_c of this update). A round's end inside an
option stops its pay there and takes no value after it.

THE TERM (loss, on each minibatch, at the real match's frame of each credited moment whose seat is in the minibatch; 3.0g H1, BUILD.md
"The second build": the run review's part 3 with the owner's decisions of W-198). The output concerned (the weapon key, fire, strafe) and
its live options: the played options he owned (the real match's own always; on the weapon key "press nothing" and "press the held weapon's
key" are one option, both keep the weapon in hand, their chances summed). A weapon he did not own before the copy (a gift) takes no part
(it still feeds the worth lesson below and the critic). With Q_k each live option's value:
    each value of live option k has its score moved by A_k = Q_k - mean of Q over the live options (centred: no common move of the
    played options against the unplayed ones), / the usual advantage's spread in the minibatch / its learnt frames (one frame's weight)
the advantage itself, not times its chance (the natural-gradient form; g30_credit_form "advantage", the run's). g30_credit_form "chance"
(G3's form, kept as a setting on the owner's word, W-194): each value i's push is his chance p_i times its option's A_k. The values of no
live option do not move. No multiplier.
Bounded (PRINCIPLES 6), each option on its own:
  the gate (g30_credit_gate, 0.2 as the PPO clip): option k's push is zero where its chance now against its chance at the played weights
    (the proximal pass) is past 1 + gate and the term raises it, or under 1 - gate and the term lowers it (both ways, each option its own
    ratio);
  the floor (g30_credit_floor, 0.01): a losing option's push (A_k < 0) is scaled by min(1, its chance at the played weights / the floor),
    so a key already rare is not pushed further down for ever;
  the cap: the term's push on the output's scores is at most g30_credit_cap (3) times the usual pay's gradient on the same output's scores
    over the minibatch's frames;
  where it lands: the weapon key's lesson moves the chooser's add alone (u.WKCH_: the policy's old weapon key rows are frozen, the owner's
    decision W-198, ppo_epoch30.freeze_rows); the fire lesson the click trigger's scores alone (on a click weapon's frame that can fire
    the fire output's scores are the click trigger's: move_aim.with_fire_v3; a moment on a frame where they are not takes no part and is
    counted, "unrouted"); its push on his memory is capped apart from the aim label's (g30_mem_cap_credit, ppo_epoch30._memory_cap).
It waits for the critic: nothing until the critic that sees the truth has passed its mark (u.CR_ON; critic30g, g30_critic_mark).
Counted in the readouts by kind and by option (Acc).

THE EVERY-FRAME PART'S WORTH LESSON (efp_lesson). At a credited weapon moment, for each main weapon played (owned or a gift): its value less
the best value among the options he owned (the real match's included), squared error against the every-frame part's worth answer of that
weapon on the real match's frame, x f30_efp_w. Like the term, only once the critic has passed its mark (3.0g H1). Nothing on other frames; the other six weapons' worth answers have no lesson and are read as
not known (teacher/side30f.py efp_read, SidePart.fill)."""
import torch

KIND_OUT = (6, 5, 1)                                         # (copies30g.KINDS' outputs: the weapon key, fire, strafe)
KINDS = ("weapon", "fire", "strafe")
FORMS = ("advantage", "chance")                              # (g30_credit_form: the advantage itself, the run's; G3's chance times it)
MAIN_W = (0, 1, 2)                                           # the rocket launcher, the railgun, the lightning gun (the game's order)


def option_keys(kind, opt, held):
    """the output's values option `opt` plays: the weapon key: weapon w is its key w + 1, and with w in his hand also "press nothing" (0);
    fire, strafe: the option's own value"""
    if kind == 0:
        return [0, opt + 1] if opt == held else [opt + 1]
    return [opt]


def records(u):
    """(prep, before the proximal pass) u.CR: the credited moments as the learner reads them, or None: t, seat, kind [m]; keys [m, MAX_OPT, 2]
    (the output's values of each option, -1 none), live [m, MAX_OPT] (the option takes part in the term), owned, opt, the options' ends
    (te, se: frame and seat) and pay parts; their values Q are q_values' once the critic and the advantages' long_c are known"""
    G = getattr(u, "G30", None) or {}
    rec = G.get("rec")
    if rec is None:
        return None
    m, K = rec["opt"].shape
    kind = rec["kind"].long()
    live = (rec["opt"] >= 0) & rec["owned"]                      # (H1: a weapon he did not own before the copy, a gift, takes no part)
    keys = torch.full((m, K, 2), -1, dtype=torch.long)
    for i in range(m):
        for k in range(K):
            if int(rec["opt"][i, k]) < 0:
                continue
            kk = option_keys(int(kind[i]), int(rec["opt"][i, k]), int(rec["held"][i]))
            keys[i, k, :len(kk)] = torch.as_tensor(kk)
    return dict(t=rec["t"].long(), seat=rec["seat"].long(), kind=kind, keys=keys, live=live, owned=rec["owned"], opt=rec["opt"].long(),
                te=rec["t"].long()[:, None] + rec["length"].long(), se=rec["oseat"].long(), pay1=rec["pay1"], pay2=rec["pay2"],
                disc1=rec["disc1"], disc2=rec["disc2"], pprox=torch.zeros(m, K, dtype=torch.float64), Q=None, Qs=None)


def q_values(ctx, u):
    """(prep, after the advantages) each option's value: its pay plus the critic's value at its end, discounted (see the module's note);
    the long share added with this update's long_c"""
    CR = getattr(u, "CR", None)
    C = getattr(ctx, "CRITIC", None)
    if CR is None or C is None:
        return
    m, K = CR["opt"].shape
    ok = (CR["opt"].reshape(-1) >= 0)
    V = torch.zeros(m * K, 3, dtype=torch.float64)
    if bool(ok.any()):
        V[ok] = C.values(u.b_aux, u.b_truth, CR["te"].reshape(-1)[ok], CR["se"].reshape(-1)[ok]).double().cpu()
    V = V.view(m, K, 3)
    Q1 = CR["pay1"] + CR["disc1"] * V[..., 0]
    Q2 = CR["pay2"] + CR["disc2"] * V[..., 1:]
    CR["Q"] = Q1 + float(u.long_c) * (Q2[..., 1] - Q2[..., 0])
    CR["Qs"] = torch.cat([Q1[..., None], Q2], -1)
    CR["V"] = V


def option_chance(P, keys):
    """P [m, n_values] chances, keys [m, K, 2] (-1 none) -> [m, K] each option's summed chance"""
    g = P.gather(-1, keys.clamp(min=0).reshape(len(keys), -1)).reshape(keys.shape)
    return (g * (keys >= 0).to(g.dtype)).sum(-1)


def _rows_in(ctx, CR, chunk):
    """the credited moments whose seat is in `chunk`: (their indices, their place in the chunk)"""
    from teacher.train import ctx30
    ch = ctx30.hchunk(ctx, chunk)
    pos = torch.full((ctx.N,), -1, dtype=torch.long)
    pos[ch] = torch.arange(len(ch))
    b = pos[CR["seat"]]
    k = torch.nonzero(b >= 0, as_tuple=True)[0]
    return k, b[k]


def capture_prox(ctx, u, chunk, lg):
    """(the proximal pass, at the played weights) each credited moment's options' chances on the real match's frame: the gate's reference"""
    CR = getattr(u, "CR", None)
    if CR is None:
        return
    from teacher.train.draw30 import OFFS
    k, b = _rows_in(ctx, CR, chunk)
    if not len(k):
        return
    with torch.no_grad():
        for kd in range(3):
            sel = torch.nonzero(CR["kind"][k] == kd, as_tuple=True)[0]
            if not len(sel):
                continue
            j = KIND_OUT[kd]
            ii, bb = k[sel], b[sel]
            P = torch.softmax(lg[CR["t"][ii].to(lg.device), bb.to(lg.device), OFFS[j]:OFFS[j + 1]].double(), -1).cpu()
            CR["pprox"][ii] = option_chance(P, CR["keys"][ii])


def loss(ctx, u, chunk, lg, a_lp, hm, adv_sd, wsum, acc, epoch=None):
    """the credit term on one minibatch (see the module's note): lg [T, n, all] the scores (with their gradient), a_lp [T, n] dpg / dlp of
    the usual term (its gradient on each frame's joint log-chance), hm the head masks, adv_sd the spread of the usual advantage in the
    minibatch, wsum its learnt frames; acc the update's readouts (Acc); epoch (2: each live option's chance ratios are kept for the readout)
    -> the surrogate loss, whose gradient on each live option's values' scores is - A_k (gated, floored, capped) / adv_sd / wsum: on the
    weapon key through the chooser's add alone (u.WKCH_), on fire through the click trigger's scores alone (the moment's frames where the
    click trigger plays: u.F3X's click and fmask), on strafe on its scores. Nothing until the critic has passed its mark (u.CR_ON)"""
    from teacher.train.draw30 import OFFS
    CR = getattr(u, "CR", None)
    total = lg.new_zeros(())
    if CR is None or not getattr(u, "CR_ON", False):
        return total
    k, b = _rows_in(ctx, CR, chunk)
    if not len(k):
        return total
    clip, cap, floor = float(ctx.a.g30_credit_gate), float(ctx.a.g30_credit_cap), float(ctx.a.g30_credit_floor)
    form = str(ctx.a.g30_credit_form)
    if form not in FORMS:
        raise ValueError("g30_credit_form {!r}: one of {}".format(form, FORMS))
    dev = lg.device
    wch = (getattr(u, "WKCH_", None) or [None])[0]           # (the chooser's add on the weapon key's scores: the weapon lesson moves it alone)
    f3 = getattr(u, "F3X", [None])[0]
    for kd in range(3):
        sel = torch.nonzero(CR["kind"][k] == kd, as_tuple=True)[0]
        if not len(sel):
            continue
        j = KIND_OUT[kd]
        ii, bb = k[sel], b[sel]
        tt = CR["t"][ii]
        z = lg[tt.to(dev), bb.to(dev), OFFS[j]:OFFS[j + 1]]
        if kd == 0:
            if wch is None:
                raise ValueError("the weapon key's credit term moves the chooser's add (u.WKCH_), which this network does not have")
            zm = wch[tt.to(dev), bb.to(dev)]
            route = torch.ones(len(ii), dtype=torch.bool, device=dev)
        elif kd == 1:
            if f3 is None or f3.get("click") is None:
                raise ValueError("the fire credit term moves the click trigger's scores, which this network does not have")
            zm = z
            route = (f3["click"][tt.to(dev), bb.to(dev)] & f3["fmask"][tt.to(dev), bb.to(dev)]).bool()
        else:
            zm = z
            route = torch.ones(len(ii), dtype=torch.bool, device=dev)
        with torch.no_grad():
            P = torch.softmax(z.detach().double(), -1)
            keys = CR["keys"][ii].to(dev)
            live = CR["live"][ii].to(dev) & route[:, None]
            Pk = option_chance(P, keys)
            Q = CR["Q"][ii].to(dev)
            n_live = live.sum(-1)
            two = n_live >= 2
            lv = live.double()
            Qm = (Q * lv).sum(-1) / n_live.clamp(min=1).double()           # (centred over the live options: their plain mean)
            A = (Q - Qm[:, None]) * lv / float(adv_sd)
            A = torch.where(two[:, None], A, torch.zeros_like(A))
            px = CR["pprox"][ii].to(dev)
            rk = Pk / px.clamp(min=1e-300)                                  # (each option's own chance ratio: its gate)
            gated = live & two[:, None] & (((A > 0) & (rk > 1.0 + clip)) | ((A < 0) & (rk < 1.0 - clip)))
            fl = torch.where(A < 0, (px / floor).clamp(max=1.0), torch.ones_like(px))   # (a losing option fades below the floor)
            floored = live & two[:, None] & (A < 0) & (px < floor)
            A = A * (~gated).double() * fl
            g = torch.zeros(len(ii), z.shape[-1], dtype=torch.float64, device=dev)   # (each live option's values move by its A_k)
            kk = keys.clamp(min=0)
            g.scatter_add_(1, kk.reshape(len(ii), -1), (A[..., None] * (keys >= 0).double()).reshape(len(ii), -1))
            if form == "chance":                             # (G3's form: each value's push times his chance of it)
                g = g * P
            g = g / float(wsum)
            mk = 1.0 if hm[j] is None else hm[j]
            gu = (a_lp * mk)[..., None] * (torch.nn.functional.one_hot(u.b_act[:, chunk, j].long().clamp(0, z.shape[-1] - 1), z.shape[-1])
                                           .to(a_lp.dtype) - torch.softmax(lg[..., OFFS[j]:OFFS[j + 1]].detach().float(), -1))
            ns, nu = float(g.norm()), float(gu.norm())
            c = min(1.0, cap * nu / ns) if ns > 0 else 1.0
            lo = live & two[:, None]
        acc.add(KINDS[kd], n=int(len(ii)), live=int((lo & ~gated).any(-1).sum()), gated=gated, floored=floored, opts=lo,
                opt_id=CR["opt"][ii].to(dev), push=ns, usual=nu, capped=int(c < 1.0), applied=ns * c, unrouted=int((~route).sum()),
                ratios=((rk[lo], CR["opt"][ii].to(dev).long()[lo]) if epoch == 2 else None))
        total = total - (zm * (g * c).to(zm.dtype)).sum()
    return total


class Acc:
    """the credit term's readouts of an update, by kind: moments, those whose term pushed (an option not gated), its push on the output's
    scores before the cap and after, the usual pay's push on the same output, minibatches capped; (3.0g H1) by option (the weapon played,
    fire's two, strafe's three): the live options counted, those the gate stopped and those the floor faded (a losing option under
    g30_credit_floor of chance); the moments of a kind whose output the term cannot reach there (fire on a frame the click trigger does not
    play: none expected); each live option's chance now over its chance at the played weights at the last epoch's pass, by option"""

    def __init__(self):
        self.d = {k: dict(n=0, live=0, push=0.0, usual=0.0, capped=0, applied=0.0, mb=0, unrouted=0, opts={}, ratios={}) for k in KINDS}

    def add(self, k, n, live, gated, floored, opts, opt_id, push, usual, capped, applied, unrouted=0, ratios=None):
        e = self.d[k]
        e["n"] += n
        e["live"] += live
        e["push"] += push
        e["usual"] += usual
        e["capped"] += capped
        e["applied"] += applied
        e["unrouted"] += unrouted
        e["mb"] += 1
        oid = opt_id.long()
        for o in torch.unique(oid[opts]).tolist():
            m = opts & (oid == o)
            c = e["opts"].setdefault(int(o), [0, 0, 0])
            c[0] += int(m.sum())
            c[1] += int((gated & m).sum())
            c[2] += int((floored & m).sum())
        if ratios is not None:
            r, o_ = ratios
            for o in torch.unique(o_).tolist():
                e["ratios"].setdefault(int(o), []).extend(r[o_ == o].double().cpu().tolist())

    def record(self):
        out = {}
        for k, e in self.d.items():
            mb = max(e["mb"], 1)
            nl = sum(c[0] for c in e["opts"].values())
            ng = sum(c[1] for c in e["opts"].values())
            nf = sum(c[2] for c in e["opts"].values())
            rm = {}
            for o, x in sorted(e["ratios"].items()):
                r = torch.as_tensor(x, dtype=torch.float64)
                rm[_opt_name(k, o)] = dict(n=len(r), mean=round(float(r.mean()), 5), p10=round(float(torch.quantile(r, 0.1)), 5),
                                           p90=round(float(torch.quantile(r, 0.9)), 5))
            out[k] = dict(moments=e["n"], pushed=e["live"], push=round(e["push"] / mb, 8),
                          applied=round(e["applied"] / mb, 8), usual=round(e["usual"] / mb, 8),
                          push_ratio=(round(e["push"] / e["usual"], 4) if e["usual"] > 0 else None),
                          ratio=(round(e["applied"] / e["usual"], 4) if e["usual"] > 0 else None),
                          capped_share=(round(e["capped"] / e["mb"], 4) if e["mb"] else None),
                          options=nl, gated_share=(round(ng / nl, 4) if nl else None), floored_share=(round(nf / nl, 4) if nl else None),
                          by_option={_opt_name(k, o): dict(n=c[0], gated_share=round(c[1] / c[0], 4), floored_share=round(c[2] / c[0], 4))
                                     for o, c in sorted(e["opts"].items()) if c[0]},
                          unrouted=e["unrouted"], real_moved=(rm or None))
        return out


def _opt_name(kind, o):
    """an option's readout name: the weapon's (weapon key), "fire" / "no_fire", the strafe key's value"""
    if kind == "weapon":
        return ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")[int(o)]
    if kind == "fire":
        return ("does_not_fire", "fire")[int(o)]
    return "strafe_" + str(int(o))


def worth_targets(CR):
    """the every-frame part's worth lesson's rows: (moment index [r], weapon [r], target [r]) at the credited weapon moments: each main weapon
    played (owned or a gift), its value less the best value among the options he owned"""
    if CR is None:
        return None
    rows = []
    for i in torch.nonzero(CR["kind"] == 0, as_tuple=True)[0].tolist():
        opt, Q, own = CR["opt"][i], CR["Q"][i], CR["owned"][i]
        ok = (opt >= 0) & own
        if not bool(ok.any()):
            continue
        best = float(Q[ok].max())
        for k in range(len(opt)):
            w = int(opt[k])
            if w in MAIN_W:
                rows.append((i, w, float(Q[k]) - best))
    if not rows:
        return None
    return (torch.as_tensor([r[0] for r in rows]), torch.as_tensor([r[1] for r in rows]),
            torch.as_tensor([r[2] for r in rows], dtype=torch.float64))


def efp_lesson(ctx, u, chunk, efp, a):
    """the worth lesson on one minibatch: efp [T, n, 9, 2] the every-frame part's answers with their gradient -> (loss, its summed squared
    error, rows)"""
    WT = getattr(u, "CR_WT", None)
    z = efp.new_zeros(())
    if WT is None:
        return z, 0.0, 0
    CR = u.CR
    k, b = _rows_in(ctx, CR, chunk)
    if not len(k):
        return z, 0.0, 0
    pos = torch.full((len(CR["t"]),), -1, dtype=torch.long)
    pos[k] = b
    mi, w, y = WT
    bb = pos[mi]
    keep = bb >= 0
    if not bool(keep.any()):
        return z, 0.0, 0
    mi, w, y, bb = mi[keep], w[keep], y[keep], bb[keep]
    dev = efp.device
    o = efp[CR["t"][mi].to(dev), bb.to(dev), w.to(dev), 0]
    se = (o - y.to(dev, o.dtype)) ** 2
    return float(a.f30_efp_w) * se.mean(), float(se.detach().sum()), int(len(se))
