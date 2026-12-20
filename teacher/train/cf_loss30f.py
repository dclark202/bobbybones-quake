"""(3.0f, stage S5; docs/runs/3.0f/CARD.md 2c, 2i, 3d; BUILD.md ANSWERS 1 to 4; 3.0g, stage G0: the aim label alone) The learning signal
of the aim label of the instant weapons, and the every-frame part's own lesson. Read by teacher/train/ppo_epoch30.py on every minibatch of
a 3.0f-shaped network.

3.0g deleted the weapon, fire, freelook, price and dodge signals (docs/runs/3.0g/CARD.md, "Dropped from 3.0f"); the aim's term is kept as
built, its new bounds (the multiplier that may only fall, the budget on turn and pitch, the cap on his memory) are stage G3's.

THE SIGNAL is an all-action term: the expected label under his own odds of the output it trains, E = sum_k p_k v_k (v the label's value of
each of the output's values, worked out from the simulator's truth: game/cf_aim.py), raised. Its gradient on the output's scores is
analytic: dE/dz_k = p_k (v_k - E). The term is written as a surrogate, -sum_k (c g_k) z_k with g held fixed, so its gradient on the scores
is exactly the signal's. The scores z are the trained parts recomputed from his memory UNDER THE GRADIENT (owner 12-13, in place of
BUILD.md ANSWERS 3's stop at the memory): the movement-and-aim part's aim head and its rows, the side part's reading layers and its add to
his memory, and through his memory its GRU, encoder and attention. The bounding below is measured on the scores, so his memory receives the
signal already levelled and capped.

  aim      (2c) the judged frames (cfa rows: the instant weapons; ex_3.0_2: not the lightning gun; the rail's flick to its ready frame;
           the pre-aim of the rail and the rockets out of sight); turn and pitch: each bin's chance its settled shot hits under his own
           odds of the other axis (held fixed), or "closer is better" where nothing hits (cf_aim.cf_aim_scores, here in torch: aim_scores;
           ex_3.0_2: the flick's and the pre-aim's rows on the smooth curve - CLOSER x log(1 + error / CURVE_DEG));
           (ex_3.0_3, docs/exploiters/ex_3.0_3.md section 3) the rocket launcher's rows: each cell the worth, in his pay's units, of the
           rocket flown along it on the recorded game, and where it deals the enemy nothing the smooth curve as well (rocket_scores)

THE LEVEL (3.0g G3; the card, section 4): the multiplier is measured over a whole update after one warm update and may only fall (Level):
level with the usual pay's push on turn and pitch (f30_level x U / S, U and S the update's sums of the two pushes); s carries no gradient.
Where the label has stopped on one output (the budget) the usual pay's push U is counted on the other output alone (3.0g H1: the
"one-axis fault", U of both outputs against S of one).
THE BUDGET (the card, section 4; 3.0g H1): once turn or pitch has moved within an update (its log-chance's mean fall against the played
weights, the weighted mean over the update's last g30_aim_budget_window minibatches' measures) past g30_aim_budget_turn / _pitch (twice 3.0d's 90th-percentile
move a update: docs/runs/3.0g/measure/numbers.md), the label stops on that output for the rest of the update (stop); the usual pay carries
on (ppo_epoch30). The pull of the aim's layers toward their start runs only on the steps the label pushed on their output (ran).
THE CAP ON HIS MEMORY (the card, section 4; 3.0g H1): the label's push on his memory at most g30_mem_cap (half) the usual pay's
(ppo_epoch30._memory_cap).

THE BOUNDING RULE (card 2i; ANSWERS 1, 2, 4), after the level:
  1. the gate: on a frame where the output's own chance ratio of the played value against the played (proximal) odds is already past
     1 + clip and the signal raises the played value's score (g_a > 0), or past 1 - clip and the signal lowers it (g_a < 0), the signal's
     gradient on that frame is zero (the trainer's clip, ctx.clip);
  2. the cap: over the minibatch, the norm of the signal's gradient on the scores of the outputs it trains is at most `f30_cap` (3) times
     the norm of the usual pay's whole PPO term on the same scores (its gradient there, analytic: dpg/dlp x mask x (onehot - p); every
     share at 1); above it the signal is scaled down to the cap;
  3. its size costs and decays: ppo_loss30.f30_size_cost, ppo_epoch30._f30_decays and (3.0g) the pull of the aim's shared layers toward
     where they started (ppo_epoch30.g30_aim_pull);
  4. its readouts: its push before and after the level's scale, the scale (mean), the usual pay's push on the same scores, the share of
     minibatches the cap scaled it down and the share left unscaled (too few frames), and the alarm (scaled down by the cap in more than
     f30_alarm_capped of the minibatches, or its push after the level under f30_alarm_low of the usual's).

THE CLICK LABEL (3.0g-nc; docs/runs/3.0g-nc/CARD.md "The click label"; the owner 2026-12-15, W-216) on the click trigger's fire output, the
same all-action form: on a labelled frame (click_rows: a frame of a rail or a shotgun in his hand his click trigger was asked on, his fire
choice live, and he did not fire; ex_3.0_2: a shot now would hit, or his view within 4 degrees of the enemy; game/cf_click.py) fire is
worth v_fire (his pay's weight on the weapon's damage DMG_W x the damage the shot would have dealt / 100) and hold v_hold (DMG_W x the
damage his own next shot of that weapon within one reload really dealt, 0 where none came, less his pay's weight on damage taken (0.9) x
the damage the enemy dealt him while he waited, / 100; ex_3.0_2 in place of 3.0g-nc's discount gamma ** the frames until it left); E = p_hold v_hold + p_fire v_fire under his odds of the two values, dE/dz_k = p_k (v_k - E) on the
click trigger's two scores (written as the surrogate with g held fixed; the scores recomputed under the gradient: the click trigger's base
and add, its reading layer and his memory). Its own level (Level, "click": its push matched to the usual pay's on the fire output's scores
on its frames, f30_level, only falling; its own minibatch floor f30_click_level_min_frames), the gate and the cap (f30_cap) as the aim's, no budget; its push on his memory capped at
g30_mem_cap x the usual pay's apart from the aim label's (ppo_epoch30._memory_cap with its own readout).
(ex_3.0_3) THE ROCKET LAUNCHER'S ROWS of the same label (rocket_wait_rows; game/cf_rocket.py RocketWaits): fire is worth the judged rocket
along his real view on this frame, not firing the next rocket he really fired within one reload (32 frames), what that very one dealt when it
burst, less the rocket time lost while he waited; 0 where none came; the damage he took meanwhile is not charged.

(ex_3.0_3) ROCKETS AT A HIDDEN ENEMY (lesson_hidden_rockets; game/cf_rocket.py): both labels' rows on frames with no clear line to him are signals of their
own, "aim_hidden" and "click_hidden": the same terms, each levelled apart (lesson_hidden_level in place of f30_level), gated, capped and held to its own cap
on his memory, so the many frames in view do not drown them nor the other way round; the aim's budget stops both aim signals.

THE EVERY-FRAME PART'S LESSON (3d): its hit answer of the held weapon against "a shot now would hit", taken from the aim label's grid at the
cell he played (judged frames), binary cross entropy. Its inputs are detached (side30f.SidePart.efp): its gradient stays in the part (his
memory gets none from it). x f30_efp_w. It is not a signal on his play and is not levelled. (3.0g G3's worth answer, taught from the
copies, deleted with them in 3.0g-nc: the hit answer is its one output.)"""
import json
import os

import torch
import torch.nn.functional as F

SIGNALS = ("aim", "click", "aim_hidden", "click_hidden")
TURN_J, PITCH_J = 3, 4
FIRE_J = 5                                                   # (3.0g-nc, the click label) the fire output: value 0 "do not fire", 1 "fire"
HOLD_V, FIRE_V = 0, 1                                        # (move_aim.FIRE_ON: the value the triggers add to)
CLICK_LABEL_W = (1, 4)                                       # (3.0g-nc) game/cf_click.py CLICK_LABEL_W: the rail, the shotgun (checked below)
N_TURN = 61                                                  # (the turn output's values; the aim's 96 scores: turn's 61, then pitch's 35)
NW = 9
SPREAD_W = (3, 4, 7)                                         # (3.0g G2) game/cf_aim.py SPREAD_W: the machine guns, the shotgun (checked below)


def _spread_checked():
    import cf_common  # noqa: F401
    import cf_aim
    if tuple(cf_aim.SPREAD_W) != SPREAD_W:
        raise ValueError("the aim label's spread weapons are not the learner's: {} / {}".format(cf_aim.SPREAD_W, SPREAD_W))
    return True


def _click_checked():
    import cf_common  # noqa: F401
    import cf_click
    from teacher.train import move_aim
    if tuple(int(w) for w in cf_click.CLICK_LABEL_W) != CLICK_LABEL_W or int(move_aim.FIRE_ON) != FIRE_V:
        raise ValueError("the click label's weapons or fire value are not the learner's: {} / {}, {} / {}".format(
            cf_click.CLICK_LABEL_W, CLICK_LABEL_W, move_aim.FIRE_ON, FIRE_V))
    return True


def _cf_aim_consts():
    import cf_common  # noqa: F401  (game/ on the path, as the trainer has it; cf_common first: it brings in its parts)
    import cf_aim
    _spread_checked()
    return float(cf_aim.CLOSER), float(cf_aim.CLOSER_DEG), int(cf_aim.NT), int(cf_aim.NP)


def _curve_consts():
    """(ex_3.0_2) the smooth curve's scale and the kinds: cf_aim.CURVE_DEG, KIND_USUAL, KIND_PRE"""
    import cf_common  # noqa: F401
    import cf_aim
    return float(cf_aim.CURVE_DEG), int(cf_aim.KIND_USUAL), int(cf_aim.KIND_PRE)


def _rocket_consts():
    """(ex_3.0_3) the rocket's rows' two kinds and the flag of a cell whose own splash kills him: cf_aim.KIND_ROCKET, KIND_ROCKET_HID, cf_rocket.KILL"""
    import cf_common  # noqa: F401
    import cf_aim
    import cf_rocket
    return int(cf_aim.KIND_ROCKET), int(cf_aim.KIND_ROCKET_HID), int(cf_rocket.KILL)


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


ROCKET_CHUNK = 2048                                          # (rows of 61 x 35 cells worked out at once: the card's memory)
NEAREST_CHUNK = 256                                          # (the same for nearest_error's 61 x 61 x 35 a row)


def nearest_error(et, ep, good):
    """game/cf_aim.py nearest_error in torch: [k, 61, 35] degrees from each cell to the nearest `good` cell of its row (1e6 in a row with none)"""
    far, out = 1e12, []
    for i in range(0, len(et), NEAREST_CHUNK):
        a, b, g = et[i:i + NEAREST_CHUNK], ep[i:i + NEAREST_CHUNK], good[i:i + NEAREST_CHUNK]
        dp2 = (b[:, :, None] - b[:, None, :]) ** 2
        along = torch.where(g[:, :, None, :], dp2[:, None, :, :], torch.full((), far, dtype=b.dtype, device=b.device)).amin(3)
        dt = (a[:, :, None] - a[:, None, :]).abs()
        dt2 = torch.minimum(dt, 360.0 - dt) ** 2
        out.append((dt2[:, :, :, None] + along[:, None, :, :]).amin(2).clamp(max=far).sqrt())
    return torch.cat(out)


def rocket_scores(R, et, ep, qt, qp, hidden=None):
    """(ex_3.0_3) the rocket launcher's rows of cf_aim.cf_aim_scores in torch: R dict(dealt, own [k, 61, 35] uint8 the points each cell's
    rocket deals the enemy and himself (own + cf_rocket.KILL where those kill him), dw, tw [k] his pay's weights on them), et, ep the
    errors, qt, qp his odds, hidden [k] bool (None: none) the rows at a hidden enemy -> (turn [k, 61], pitch [k, 35]): a cell is worth (dw x dealt - tw x own) / 100, less 1 where his own splash
    kills him, and where it deals nothing the smooth curve - CLOSER x log(1 + error / CURVE_DEG) as well (a hidden enemy's row: the error to the nearest
    cell that hurts him without killing himself); a bin its cells under the other axis's odds"""
    closer, _, _, _ = _cf_aim_consts()
    curve_deg, _, _ = _curve_consts()
    _, _, kill = _rocket_consts()
    dt = qt.dtype
    ts, ps = [], []
    for i in range(0, len(et), ROCKET_CHUNK):
        s = slice(i, i + ROCKET_CHUNK)
        own, dealt = R["own"][s], R["dealt"][s].to(dt)
        err = torch.hypot(et[s].to(dt)[:, :, None], ep[s].to(dt)[:, None, :])
        if hidden is not None and bool(hidden[s].any()):
            h = hidden[s]
            err[h] = nearest_error(et[s][h].to(dt), ep[s][h].to(dt), (dealt[h] > 0) & (own[h] < kill))
        miss = -closer * torch.log1p(err / curve_deg)
        w = (R["dw"][s].to(dt)[:, None, None] * dealt - R["tw"][s].to(dt)[:, None, None] * (own & (kill - 1)).to(dt)) / 100.0
        w = w - (own >= kill).to(dt) + torch.where(dealt > 0, torch.zeros_like(miss), miss)
        ts.append(torch.einsum("kij,kj->ki", w, qp[s]))
        ps.append(torch.einsum("kij,ki->kj", w, qt[s]))
    return torch.cat(ts), torch.cat(ps)


def aim_scores(hits, et, ep, qt, qp, kind=None, rocket=None):
    """game/cf_aim.py cf_aim_scores in torch: hits [k, 61, 35] (0/1), et [k, 61], ep [k, 35] the settled errors (degrees), qt [k, 61], qp
    [k, 35] his odds, (ex_3.0_2) kind [k] the rows' kinds (None: today's rule on every row) -> (turn [k, 61], pitch [k, 35]): a bin's hit
    chance under the other axis's odds; where no cell hits, - CLOSER x min(the error with the other axis's best / CLOSER_DEG, 1); a row of
    the rail's flick or the pre-aim where no cell hits: each cell - CLOSER x log(1 + its error / CURVE_DEG), a bin its cells under the other
    axis's odds; (ex_3.0_3) rocket: the rocket launcher's rows' points (rocket_scores), in the rows' order"""
    closer, cdeg, _, _ = _cf_aim_consts()
    st = torch.einsum("kij,kj->ki", hits, qp)
    sp = torch.einsum("kij,ki->kj", hits, qt)
    et_, ep_ = et, ep                                        # (signed: the settled views' places against each other, nearest_error)
    et, ep = et.abs(), ep.abs()
    none = hits.flatten(1).amax(1) == 0
    ct = -closer * (torch.hypot(et, ep.min(1, keepdim=True).values) / cdeg).clamp(max=1.0)
    cp = -closer * (torch.hypot(ep, et.min(1, keepdim=True).values) / cdeg).clamp(max=1.0)
    if kind is not None:
        curve_deg, k_usual, _ = _curve_consts()
        rk = (kind == _rocket_consts()[0]) | (kind == _rocket_consts()[1])
        cv = (kind != k_usual) & ~rk
        if bool(cv.any()):
            cell = -closer * torch.log1p(torch.hypot(et[:, :, None], ep[:, None, :]) / curve_deg)
            ct = torch.where(cv[:, None], torch.einsum("kij,kj->ki", cell, qp.to(cell.dtype)).to(ct.dtype), ct)
            cp = torch.where(cv[:, None], torch.einsum("kij,ki->kj", cell, qt.to(cell.dtype)).to(cp.dtype), cp)
    out_t, out_p = torch.where(none[:, None], ct, st), torch.where(none[:, None], cp, sp)
    if kind is not None and bool(rk.any()):
        rt, rp = rocket_scores(rocket, et_[rk], ep_[rk], qt[rk], qp[rk], hidden=kind[rk] == _rocket_consts()[1])
        out_t[rk], out_p[rk] = rt.to(out_t.dtype), rp.to(out_p.dtype)
    return out_t, out_p


def gate(g_a, r, clip):
    """ANSWERS 1: True where the signal may push this frame: not where the played value's ratio r is past 1 + clip and the signal raises
    it (g_a > 0), nor past 1 - clip and the signal lowers it (g_a < 0)"""
    return ~(((g_a > 0) & (r > 1.0 + clip)) | ((g_a < 0) & (r < 1.0 - clip)))


def usual_grad(a_lp, P, act, mask):
    """the usual pay's PPO term's gradient on an output's scores: dpg/dlp [T, n] x its mask x (d log P(played) / d scores) = onehot - P
    (turn and pitch: one plain value played)"""
    m = torch.nn.functional.one_hot(act.long().clamp(0, P.shape[-1] - 1), P.shape[-1]).to(P.dtype)
    return (a_lp * mask)[..., None] * (m - P)


def cap_scale(g_sig, g_usual, cap):
    """ANSWERS 2: (scale, signal norm, usual norm, capped): the signal scaled to at most cap x the usual pay's norm on the same scores"""
    ns, nu = g_sig.norm(), g_usual.norm()
    capped = bool(ns > cap * nu)
    return (cap * nu / ns.clamp(min=1e-30) if capped else torch.ones((), device=ns.device)), float(ns), float(nu), capped


class Level:
    """(3.0g G3; CARD.md section 4: "Its multiplier may only fall. Measured over a whole update after one warm update") the aim label's
    multiplier: U and S the update's sums of the usual pay's push and the label's own (gated, unscaled) push on the same scores over the
    minibatches with at least min_frames of its frames. The first update is the warm one: its minibatches take level x U / S of the update
    so far (at most scale_max). At each update's end (end_update) its whole-update measure m = level x U / S sets the multiplier of the
    updates after: the warm update's m, then the smaller of it and each later update's (it may only fall). A minibatch with fewer frames is
    left unscaled (1) and counted. Kept on ctx, saved in the run folder (f30_level.json) after every update, so a resume continues it.
    level: one for every signal, or {signal: its own} (ex_3.0_3: the hidden enemy's, lesson_hidden_level); min_frames: one floor for every signal, or
    {signal: floor} (3.0g-nc: the click label's own, f30_click_level_min_frames)"""
    FILE = "f30_level.json"

    def __init__(self, level, scale_max, min_frames):
        self.level = {k: float(level[k] if isinstance(level, dict) else level) for k in SIGNALS}
        self.smax = float(scale_max)
        self.minf = ({k: float(min_frames[k]) for k in SIGNALS} if isinstance(min_frames, dict)
                     else {k: float(min_frames) for k in SIGNALS})
        self.st = {k: dict(s=None, U=0.0, S=0.0, n=0, updates=0, measured=None) for k in SIGNALS}

    def scale(self, name, ns, nu, frames):
        """(s, scaled): this minibatch's multiplier (see the class's note); 1, not scaled, under the frames' floor or with no push"""
        e = self.st[name]
        if frames < self.minf[name] or not (ns > 0.0):
            return 1.0, False
        e["U"] += float(nu)
        e["S"] += float(ns)
        e["n"] += 1
        if e["s"] is None:                                   # (the warm update: the update so far)
            return min(self.level[name] * e["U"] / max(e["S"], 1e-30), self.smax), True
        return e["s"], True

    def end_update(self):
        """the update's whole measure sets the multiplier of the next (the warm one's, then only falling) -> {name: (measured, in force)}"""
        out = {}
        for k, e in self.st.items():
            m = min(self.level[k] * e["U"] / max(e["S"], 1e-30), self.smax) if e["n"] else None
            if m is not None:
                e["s"] = m if e["s"] is None else min(e["s"], m)
            e["measured"] = m
            e["updates"] += 1
            e["U"], e["S"], e["n"] = 0.0, 0.0, 0
            out[k] = (m, e["s"])
        return out

    def save(self, folder, run_update):
        p = os.path.join(folder, self.FILE)
        with open(p + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(dict(run_update=int(run_update), level=self.level, state=self.st), fh, indent=1)
        os.replace(p + ".tmp", p)

    def load(self, folder):
        """the saved multiplier, if the run folder holds it -> the run-update it was saved after (None: none)"""
        p = os.path.join(folder, self.FILE)
        if not os.path.isfile(p):
            return None
        d = json.load(open(p, encoding="utf-8"))
        for k, v in d["state"].items():
            if k in self.st and "updates" in v:
                self.st[k].update(s=v["s"], updates=int(v["updates"]), measured=v.get("measured"))
        return d.get("run_update")


class Pushes:
    """the readouts of the level and the bounding rule a update: per signal, its push before and after the level (before the cap), the
    usual pay's push on the same scores, the scale, the minibatches seen, capped and left unscaled, the frames it taught on"""

    def __init__(self):
        self.d = {k: dict(signal=0.0, levelled=0.0, usual=0.0, scale=0.0, n=0, capped=0, unscaled=0, frames=0.0, gated=0.0) for k in SIGNALS}
        self.aim_grad = dict(c2c=0.0, ppo=0.0, size=0.0, n=0)
        self.ran = (False, False)                            # (3.0g H1) the last minibatch: the label pushed on turn, on pitch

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


def signal_loss(a, ctx, X, acc, lev, stop=(False, False), name="aim"):
    """the aim's term on one minibatch (see the module's note): the judged rows of signal `name` ("aim"; (ex_3.0_3) "aim_hidden": the rockets at a hidden
    enemy, rows of their own, X["rows"][name]). X: the minibatch's pieces (ppo_epoch30.f30_pieces): P (the turn's and the
    pitch's odds), A, hm1 (masks), wgt, wsum, a_lp (dpg/dlp), r (the played values' ratios), the judged rows (rows["aim"]), the aim's add
    recomputed from his memory (adds["aim"]); lev the level's running averages (Level) -> the surrogate loss"""
    clip, cap = float(ctx.clip), float(a.f30_cap)
    wn = X["wgt"] / X["wsum"]
    total = X["wgt"].new_zeros(())
    rows = X["rows"].get(name)
    if rows is None:
        acc.add(name, 0.0, 0.0, 0.0, 1.0, False, False, 0.0, 0.0)
        acc.ran = (False, False)
        return total
    t_, i_ = rows["t"], rows["i"]
    Pt, Pp = X["P"][TURN_J][t_, i_], X["P"][PITCH_J][t_, i_]
    qt, qp = Pt.detach(), Pp.detach()
    st, sp = aim_scores(rows["hits"], rows["et"], rows["ep"], qt, qp, rows.get("kind"), rows.get("rocket"))
    wr = wn[t_, i_]
    gt, _ = ev_grad(Pt, st)
    gp, _ = ev_grad(Pp, sp)
    G = torch.zeros_like(X["P"][TURN_J][..., :1]).expand(-1, -1, Pt.shape[-1] + Pp.shape[-1]).clone()
    G[t_, i_] = torch.cat([gt * wr[:, None], gp * wr[:, None]], -1)
    mk = torch.zeros_like(X["wgt"])
    mk[t_, i_] = 1.0
    mk = mk * (X["wgt"] > 0).float() * X["hm1"][TURN_J]
    At, Ap = X["A"][..., TURN_J].long(), X["A"][..., PITCH_J].long()
    # the gate, output by output (turn and pitch each against its own ratio)
    okt = gate(G[..., :Pt.shape[-1]].gather(-1, At[..., None]).squeeze(-1), X["r"][TURN_J], clip)
    okp = gate(G[..., Pt.shape[-1]:].gather(-1, Ap[..., None]).squeeze(-1), X["r"][PITCH_J], clip)
    gg = torch.cat([G[..., :Pt.shape[-1]] * (okt[..., None] & (not stop[0])), G[..., Pt.shape[-1]:] * (okp[..., None] & (not stop[1]))], -1)
    gg = gg * (mk > 0)[..., None].to(gg.dtype)
    gu_all = torch.cat([usual_grad(X["a_lp"], X["P"][TURN_J], At, X["hm1"][TURN_J]),
                        usual_grad(X["a_lp"], X["P"][PITCH_J], Ap, X["hm1"][PITCH_J])], -1)
    nt = Pt.shape[-1]                                        # (3.0g H1: the usual pay's push counted on the outputs still running only,
    run = torch.cat([torch.full((nt,), not stop[0], device=gu_all.device),   # so U and S of the level are the same outputs' when one
                     torch.full((Pp.shape[-1],), not stop[1], device=gu_all.device)]).to(gu_all.dtype)   # has stopped)
    gu = gu_all * (mk > 0)[..., None] * run
    out = _bound(acc, lev, name, gg, gu, float((mk > 0).sum()), float(((mk > 0) & ~(okt & okp)).sum()), cap)
    acc.ran = (bool(float(out[..., :nt].norm()) > 0.0), bool(float(out[..., nt:].norm()) > 0.0))
    if name == "aim":
        acc.aim_grad["c2c"] += float(out.norm())
        acc.aim_grad["ppo"] += float(gu_all.norm())
        acc.aim_grad["n"] += 1
    return total - (out * X["adds"]["aim"]).sum()


def efp_lesson(a, X):
    """3d: the every-frame part's own lesson (see the module's note): its hit answer -> (loss, readouts: the hit's summed BCE and frames).
    (ex_3.0_3; not the rows at a hidden enemy: those are only the frames where some rocket would hurt him) A rocket's row teaches 1 where the rocket along his played view damages the enemy and 0 where it does not, never its worth"""
    efp = X["efp"]                                            # [T, n, 9, 1] with its gradient (inputs detached)
    out = {}
    lh = efp.new_zeros(())
    rows = X["rows"]["aim"]
    if rows is not None and "kind" in rows:                  # (ex_3.0_2) "a shot now would hit": the rows whose shot leaves at t + 2, not the
        _, _, k_pre = _curve_consts()                        # pre-aim's (no shot) nor a flick's later shot
        now_ = (rows["kind"] != k_pre) & (rows["lag"] == 2)
        rows = {k_: (v_[now_] if torch.is_tensor(v_) and v_.shape[:1] == now_.shape else v_) for k_, v_ in rows.items()}
    if rows is not None and len(rows["t"]):
        t_, i_ = rows["t"], rows["i"]
        At, Ap = X["A"][t_, i_, TURN_J].long(), X["A"][t_, i_, PITCH_J].long()
        y = rows["hits"][torch.arange(len(t_), device=At.device), At, Ap]
        w_ = rows["weapon"].long().clamp(0, NW - 1)
        o = efp[t_, i_, w_, 0]
        wr = (X["wgt"][t_, i_] > 0).float()
        bce = F.binary_cross_entropy_with_logits(o, y, reduction="none")
        lh = (bce * wr).sum() / wr.sum().clamp(min=1.0)
        out["hit_bce"], out["hit_n"] = (bce.detach() * wr).sum(), wr.sum()
    else:
        out["hit_bce"], out["hit_n"] = efp.new_zeros(()), efp.new_zeros(())
    return float(a.f30_efp_w) * lh, out


# ---------------------------------------------------------------------------------------------------------------- the click label
DT_S = 0.025                                                 # (a frame, seconds: the shots-a-minute readout)


def click_rows(ctx, u):
    """the update's rows of the click label: the instant weapons' (instant_click_rows) and (ex_3.0_3) the rocket launcher's
    (rocket_wait_rows), one lesson of the fire output -> (rows: t, seat, vf, vh, weapon, hid (a rocket's row at a hidden enemy), None where none; readouts,
    the rockets' under "rl")"""
    rows, rd = instant_click_rows(ctx, u)
    rr, rd["rl"] = rocket_wait_rows(ctx, u)
    if rows is not None:
        rows["hid"] = torch.zeros(len(rows["t"]), dtype=torch.bool)
    if rows is not None and rr is not None:
        rows = {k: torch.cat([rows[k], rr[k]]) for k in rows}
    return (rr if rows is None else rows), rd


def _asked(u, t_, s_, w_):
    """of the frames t_ of the seats s_: (the click trigger was asked with the weapons w_ in his hand, his fire choice was live, the fire
    value played, his learner seat's frame), as the rollout stored them"""
    from teacher import torch_policy as TP
    F3 = u.F30R
    ready = F3["ready"].cpu().bool()[t_, s_]
    kind = F3["kind"].cpu()[t_, s_] == 1
    wpn = u.B_WPN.cpu()[t_, s_].long() if getattr(u, "B_WPN", None) is not None else torch.full_like(w_, -1)
    act = u.b_act.cpu()[t_, s_, FIRE_J].long()
    return ready & kind & (wpn == w_), act < TP.KS_CODE, act, u.b_w.cpu()[t_, s_] > 0


def rocket_worth(R, pfx, dw, tw):
    """(ex_3.0_3) a rocket's worth in his pay's units: (dw x the points dealt - tw x his own splash) / 100, less 1 where that kills him;
    R's columns pfx + dealt, own, kill"""
    return (dw * R[pfx + "dealt"].double() - tw * R[pfx + "own"].double()) / 100.0 - R[pfx + "kill"].double()


def _belief_s():
    import cf_common  # noqa: F401
    import cf_rocket
    return float(cf_rocket.BELIEF_S)


NEAR_UNITS = 500.0                                           # (game/cf_rocket.py NEAR_UNITS, checked in rocket_wait_rows)


def rocket_time(S, mine, hidden=False):
    """(ex_3.0_3, card section 3, "less the rocket time lost") measured on the rollout's own rockets S (rocket_shots; mine: his learner
    seats'): the average worth of those he fired in view (clear line) within 500 units, and the share of those after which his rocket came
    ready again with the enemy still in view within 500 units -> dict(shots, worth, again, a_reload: their product, what a reload's wait
    costs; 0 with no such rocket). hidden: the same of those he fired at a hidden enemy (no clear line, believed under 2.5 s ago, within 500 units),
    after which the enemy was still in view or hidden and believed there; never under 0 (a time that is worth less than nothing is not a gain of waiting)"""
    out = dict(shots=0, worth=0.0, again=0.0, a_reload=0.0)
    if S is None:
        return out
    near = mine & (S["dist"] <= NEAR_UNITS) & (((S["view"] < 0.5) & (S["belief_s"] < _belief_s())) if hidden else (S["view"] > 0.5))
    done, told = near & S["burst"].bool(), near & S["again_done"].bool()
    if bool(done.any()) and bool(told.any()):
        w = float(rocket_worth(S, "", S["dw"].double(), S["tw"].double())[done].mean())
        g = float(S["again_hid" if hidden else "again"].bool()[told].double().mean())
        out.update(shots=int(done.sum()), worth=w, again=g, a_reload=max(w * g, 0.0) if hidden else w * g)
    return out


def rocket_wait_rows(ctx, u):
    """(ex_3.0_3, card section 3) the fire-now-or-wait lesson's rocket rows, from the game's frames (u.F30L["wait_rows"], game/cf_rocket.py
    RocketWaits: his rocket could fire, the enemy within 500 units with a clear line, and a rocket now would damage him or the view is
    within 15 degrees of the meeting point, the floor under it or the landing point) and what the learner stored of them -> (rows as
    click_rows', readouts). A row is taught where his click trigger was asked with the rockets in hand, his fire choice was live, he did not
    fire and its window has closed (a rollout's end leaves it unfinished: not taught). vf the judged rocket along his real view; vh the next
    rocket he really fired within the reload, what it dealt, less frames waited / 32 of rocket_time's a_reload; 0 where none came (W-245). The rows at a hidden enemy
    (hid; game/cf_rocket.py, "A HIDDEN ENEMY") the same, with rocket_time's of his rockets at a hidden enemy; their readouts apart, under "hidden"
    (wasted: the rows where a rocket now would have dealt him nothing)"""
    import cf_common  # noqa: F401
    import cf_rocket
    if float(cf_rocket.NEAR_UNITS) != NEAR_UNITS:
        raise ValueError("the rocket lessons' distance is not the learner's: {} / {}".format(cf_rocket.NEAR_UNITS, NEAR_UNITS))
    L = u.F30L or {}
    R, S = L.get("wait_rows"), L.get("rocket_shots")
    mine_s = (u.b_w.cpu()[S["t"].long(), S["seat"].long()] > 0) if S is not None else None
    lost = {h: rocket_time(S, mine_s, hidden=h) for h in (False, True)}
    rd = dict(cand=0, fired=0, rows=0, time=lost[False], hidden=dict(cand=0, fired=0, rows=0, time=lost[True]))
    if R is None:
        return None, rd
    t_, s_ = R["t"].long(), R["seat"].long()
    hid = R["hid"].bool()
    asked, live, act, mine = _asked(u, t_, s_, torch.zeros_like(t_))   # (0: the rocket launcher)
    fired, came, ok = R["fired"].bool(), R["came"].bool(), R["ok"].bool()
    dw, tw = R["dw"].double(), R["tw"].double()
    vf = rocket_worth(R, "now_", dw, tw)
    then = rocket_worth(R, "then_", dw, tw)
    reload_ = torch.where(hid, lost[True]["a_reload"], lost[False]["a_reload"]).double()
    # (the time lost only where a rocket came, k frames later than one now: with none within the reload his rocket is ready at its end either way)
    vh = torch.where(came, then - R["k"].double() / float(cf_rocket.WAIT_FRAMES) * reload_, torch.zeros_like(then))
    base = mine & asked & live
    open_ = base & (act == HOLD_V) & ~fired
    lab = open_ & ok
    p = None
    lp = getattr(u, "LPJ_PX", None)                          # his chance to fire, at the played weights (the log-chance of what was played)
    if lp is not None:
        p = lp[..., FIRE_J].float().cpu()[t_, s_].exp().double()
        p = torch.where(act == HOLD_V, 1.0 - p, p)
    for of, g in ((~hid, rd), (hid, rd["hidden"])):          # (the readouts: the frames in view; those of a hidden enemy)
        m = base & (act < 2) & of
        if p is not None:
            g.update(p_fire=float(p[m].mean()) if bool(m.any()) else None,
                     p_fire_over_99=float((p[m] > 0.99).double().mean()) if bool(m.any()) else None)
        f_, l_ = mine & fired & ok & of, lab & of
        g.update(cand=int((mine & ~fired & of).sum()), fired=int((mine & fired & of).sum()), not_fired=int((open_ & of).sum()),
                 cut=int((open_ & ~ok & of).sum()), locked=int((mine & asked & ~live & of).sum()), rows=int(l_.sum()))
        if bool(f_.any()):                                   # (the judged rocket on the frames he fired, against what that rocket dealt)
            g["honest"] = dict(n=int(f_.sum()), judged=float(vf[f_].mean()), real=float(then[f_].mean()),
                               judged_dealt=float(R["now_dealt"][f_].double().mean()), real_dealt=float(R["then_dealt"][f_].double().mean()))
        if bool(l_.any()):
            now, wait = vf[l_], vh[l_]
            g.update(v_fire=float(now.mean()), v_wait=float(wait.mean()), wait_better=float((wait > now).double().mean()),
                     fire_better=float((wait < now).double().mean()), none_came=float((~came[l_]).double().mean()), frames_waited=float(R["k"][l_].double().mean()))
            waste = l_ & (R["now_dealt"] <= 0)               # (a rocket now would have dealt him nothing)
            if bool(waste.any()):
                g["wasted"] = dict(rows=int(waste.sum()), v_fire=float(vf[waste].mean()), v_wait=float(vh[waste].mean()))
    if not bool(lab.any()):
        return None, rd
    return dict(t=t_[lab], seat=s_[lab], vf=vf[lab].float(), vh=vh[lab].float(), weapon=torch.zeros(int(lab.sum()), dtype=torch.long), hid=hid[lab]), rd


def instant_click_rows(ctx, u):
    """(3.0g-nc) the update's click-label rows from the rollout's click frames (u.F30L["click_rows"], game/cf_click.py) and what the learner
    stored of the same frames -> (rows, readouts). A frame is labelled where all hold: his learner seat (the frame's weight > 0); the click
    trigger was asked on it (the stored fire kind 1 and ready, the click trigger's own test as played) with the weapon the game labels in his
    hand (the stored weapon that played); his fire choice live and "do not fire" (the stored fire value plain 0: a locked fire finger's
    frame, stored as a key set, is no choice and is left out); he did not fire (the game's own record); its window finished (ok: the shot
    came, or the window closed; a frame whose window the rollout's end cut is not labelled). rows: t, seat, vf (v_fire: dw x fire / 100),
    vh (v_hold: (dw x hold - tw x taken) / 100; ex_3.0_2, in place of 3.0g-nc's hold x gamma ** k), weapon (cpu tensors, None where none);
    readouts: dict of sums (click_readouts reads them)"""
    _click_checked()
    R = (u.F30L or {}).get("click_rows")
    rd = dict(n_cand=0, p_fire=0.0, p_n=0.0, w={})
    if R is None:
        return None, rd
    t_, s_ = R["t"].long(), R["seat"].long()
    w_ = R["weapon"].long()
    asked, live, act, mine = _asked(u, t_, s_, w_)
    fired, ok = R["fired"].bool(), R["ok"].bool()
    lab = mine & asked & live & (act == HOLD_V) & ~fired & ok
    k_ = R["k"].long()
    dw, tw = R["dw"].double(), R["tw"].double()               # (ex_3.0_2: his pay's units, game/cf_click.py's note)
    vf = dw * R["fire"].double() / 100.0
    vh = (torch.where(k_ >= 0, dw * R["hold"].double(), torch.zeros_like(vf)) - tw * R["taken"].double()) / 100.0
    rd = dict(n_cand=int(len(t_)), not_asked=int((mine & ~fired & ~asked).sum()), locked=int((mine & asked & ~live & ~fired).sum()),
              cut=int((mine & asked & live & (act == HOLD_V) & ~fired & ~ok).sum()),
              fired_n=int(fired.sum()), fired_max_err=(float((R["fire"][fired] - R["real"][fired]).abs().max()) if bool(fired.any()) else None),
              fired_hits=int((fired & (R["real"] > 0)).sum()), p_fire=0.0, p_n=0.0, w={})
    for nm, w in (("rg", 1), ("sg", 4)):
        m = lab & (w_ == w)
        n = int(m.sum())
        e = dict(frames=n)
        if n:
            a_, b_ = vf[m], vh[m]
            e.update(v_fire=float(a_.mean()), v_hold=float(b_.mean()), fire_better=float((a_ > b_).double().mean()),
                     hold_better=float((a_ < b_).double().mean()), equal=float((a_ == b_).double().mean()))
        rf = mine & asked & (w_ == w) & (R["fire"] > 0)       # (ready, v_fire > 0: his shots a minute there)
        nf = int(rf.sum())
        e["ready_hit_frames"] = nf
        e["shots_a_minute_ready_hit"] = (float((rf & fired).sum()) / (nf * DT_S / 60.0)) if nf else None
        e["fired_share_ready_hit"] = (float((rf & fired).sum()) / nf) if nf else None   # (ex_3.0_2) the share of those frames he fired on
        rd["w"][nm] = e
    if not bool(lab.any()):
        return None, rd
    rows = dict(t=t_[lab], seat=s_[lab], vf=vf[lab].float(), vh=vh[lab].float(), weapon=w_[lab])
    return rows, rd


def click_loss(a, ctx, X, acc, lev, rd=None, name="click"):
    """(3.0g-nc) the click label's term on one minibatch (see the module's note). X: the minibatch's pieces (ppo_epoch30.f30_pieces): P
    (the fire output's odds, P[FIRE_J]), A, hm1, wgt, wsum, a_lp, r, the labelled rows of these seats (rows["click"]: t, i, vf, vh), the fire
    output's scores recomputed under the gradient (adds["click"]); name: the signal, its rows X["rows"][name] ((ex_3.0_3) "click_hidden": the rockets' rows at
    a hidden enemy); rd: the readout's sums (his p_fire on the rows; None: not counted)
    -> the surrogate loss"""
    clip, cap = float(ctx.clip), float(a.f30_cap)
    total = X["wgt"].new_zeros(())
    rows = X["rows"].get(name)
    if rows is None:
        acc.add(name, 0.0, 0.0, 0.0, 1.0, False, False, 0.0, 0.0)
        return total
    wn = X["wgt"] / X["wsum"]
    t_, i_ = rows["t"], rows["i"]
    P = X["P"][FIRE_J]
    Pr = P[t_, i_].detach()
    v = torch.stack([rows["vh"], rows["vf"]], -1).to(Pr.dtype)    # (value 0: do not fire, 1: fire)
    g, _ = ev_grad(Pr, v)
    G = torch.zeros_like(P)
    G[t_, i_] = g * wn[t_, i_][:, None]
    mk = torch.zeros_like(X["wgt"])
    mk[t_, i_] = 1.0
    mk = mk * (X["wgt"] > 0).float() * X["hm1"][FIRE_J]
    Af = X["A"][..., FIRE_J].long().clamp(0, P.shape[-1] - 1)
    okf = gate(G.gather(-1, Af[..., None]).squeeze(-1), X["r"][FIRE_J], clip)
    on = (mk > 0)
    gg = G * (okf & on)[..., None].to(G.dtype)
    gu = usual_grad(X["a_lp"], P.detach(), Af, X["hm1"][FIRE_J]) * on[..., None].to(G.dtype)
    out = _bound(acc, lev, name, gg, gu, float(on.sum()), float((on & ~okf).sum()), cap)
    if rd is not None:
        rd["p_fire"] += float(Pr[:, FIRE_V].sum())
        rd["p_n"] += float(len(t_))
    return total - (out * X["adds"]["click"]).sum()
