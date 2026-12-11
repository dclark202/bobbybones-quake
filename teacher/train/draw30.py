"""(3.0d, DETAILS 2 steps 2 to 5 and 1; W-059 stage 2c) The frame's draw: one body of code for the trainer's rollout and the checks (CLAUDE.md
rule 9). Specified by the rollout's own lines at 8c7fb26 (teacher/train/trainer30.py 4648-4722), in their order:

  1. each network's part adds to the three keys' scores, read from its memory (move_aim.with_keys); every output of each network drawn
     from its scores, one draw each in the outputs' order (torch's Categorical, as the rollout's d.sample()), each network in turn;
     each seat plays its own network's draws
  2. the keys that will play (game/keys_will_play.py: the game's own finger rule on the fingers' state before the frame), asked only for
     the seats a network with the part plays (only those read them; a seat of a network without the part, e.g. a 3.0c-era league file
     or control with its own KEY_EVERY, is not asked); (3.0e, card 18) with a version-2 part in the frame, also the weapon that will be
     in each seat's hand (keys_will_play weapon=True: the weapon key drawn in step 1 after its own hold, by the game's own rule) and that
     weapon's row of the seats' weapon rows (game/weapon_rows.py, the game's wrows), rounded to half precision (the precision the
     trainer stores it in, as its inputs)
  3. each network's part adds to the turn's and the pitch's scores, reading its memory and those keys (move_aim.with_aim; version 2: and
     the weapon and its row)
  4. turn and pitch through the dice with a memory (game/aim_dice.py): every seat's two leans moved one frame, each by its own network's
     keep share, fresh where the seat starts a new life or round; the steps picked from the final odds where the leans fall
  5. with a part in the frame: each part adds to the fire score, reading its memory, the keys that will play and the steps just drawn
     (version 2: and the weapon, its row, and the trigger's facts after the turn: how far his view will have moved when a shot leaves,
     by the game's own hand code without its noise on a copy of his hand's state (game_hand.shot_view_change on a HandState of the
     fingers' source: the game itself, or the trainer's copy of the workers'), taken off the weapon's aim point (game/weapon_rows.py
     after_turn on the game's waim), rounded to half precision; W-128) (move_aim.with_fire); fire drawn from its final odds by the
     exact coupling with the draw of step 1 (fire_couple)
  6. every output's log-probability under its network's final scores, of that network's own draws (on a seat it plays: what was played);
     only the trainer reads them: a caller that reads none (checks/torch_seats.py, the checks' and the server's one player) passes
     log_probs=False and step 6 is not computed (each group's .ds and .lps None; its .own its draws with its played rows as played, as with
     step 6; every other number the same, the random streams included)

A network is a Group: its scores [n, all outputs] (every add of today in: the hands, the movement network, the item picker, the turn's
opening, the zoom and holding-place masks, the pull and the lever), the memory its outputs read [n, 512], its part (or None: no adds), the
frame's seats its rows are, which of them it plays, and its dice keep share (aim_dice.keep_share of its own AIM_DICE_MEMORY_MS). The
rollout's two networks are both evaluated on every seat (his and the league file's; each plays its own seats); a check's two sides each
on their own seats. A part in the frame (any group's) runs steps 2 and 5 for every seat; a network without one adds nothing (the rollout's
league file without a part carries a part at zero: the same numbers).

The same random numbers: the output draws come from torch's global stream (sample_gen None: exactly the rollout's d.sample()) or from a
generator of the caller's; the leans' fresh numbers and fire's coupling from dice_gen, in that order (N bell-curve numbers by two, then N
uniforms when a part is in the frame), as the rollout's DGEN."""
import numpy as np
import torch

from runtime.fast_dist import FastCat
from teacher import torch_policy as TP
from teacher.train import move_aim as MA

ACTION_DIMS = TP.ACTION_DIMS
OFFS = tuple(int(x) for x in np.concatenate([[0], np.cumsum(ACTION_DIMS)]))
TURN_SL, PITCH_SL, FIRE_SL = slice(OFFS[3], OFFS[4]), slice(OFFS[4], OFFS[5]), slice(OFFS[5], OFFS[6])


def _game_modules():
    import aim_dice as AD                                    # (game/ on the path, as the trainer and the checks have it)
    import keys_will_play as KWP
    return AD, KWP


def after_turn_facts(fingers, aims, wpn, turn_i, pitch_i, pad_key):
    """(W-128) the trigger's facts after the turn [N, len(AFTER)] float32 (rounded to half precision, as stored): the game's own hand code
    without its noise on a copy of the hands' state (game_hand.HandState of `fingers`), the turn and pitch bins drawn, the lift key drawn;
    then weapon_rows.after_turn on the aim point's raw numbers of the weapon that will be in his hand"""
    import game_hand as GH
    import weapon_rows as WR
    dyaw, dpitch = GH.shot_view_change(GH.HandState(fingers), turn_i, pitch_i, np.asarray(pad_key) == 1)
    a = np.asarray(aims)[np.arange(len(wpn)), np.asarray(wpn, np.int64)]
    return WR.after_turn(a, dyaw, dpitch).astype(np.float16).astype(np.float32)


def _row_names_checked(part):
    """(3.0e) a version-2 part plays only on the weapon row it was made for: its columns by name are the game's (rule: a network that plays
    maps its inputs by name)"""
    import weapon_rows as WR
    if tuple(part.after_cols) != tuple(WR.AFTER_COLUMNS):
        raise ValueError("the part's facts after the turn are not the game's: {} / {}".format(part.after_cols, WR.AFTER_COLUMNS))
    if tuple(part.row) != tuple(WR.COLUMNS):
        raise ValueError("the part's weapon row is not the game's: the part's columns {} / the game's {}: first different {}".format(
            len(part.row), len(WR.COLUMNS), next(((a, b) for a, b in zip(part.row, WR.COLUMNS) if a != b), None)))


class Group:
    """one network's rows in the frame (see the module's note). rows: LongTensor [n] of the frame's seats; plays: BoolTensor [n], the rows
    whose draws are played (every seat of the frame is played by exactly one group)"""

    def __init__(self, logits, z, part, rows, plays, keep_share):
        self.logits, self.z, self.part = logits, z, part
        self.rows, self.plays, self.r = rows, plays, float(keep_share)
        self.act = self.own = self.ds = self.lps = None


def fire_couple(f0, p0, p1, u):
    """(3.0d, B3) fire drawn from its final odds p1 given the draw f0 made from its odds before the part's add p0 (the maximal coupling:
    f0 is kept wherever it can be; where the odds rose a "hold" becomes "fire" with chance (p1 - p0) / (1 - p0), where they fell a "fire"
    becomes "hold" with chance (p0 - p1) / p0; u a uniform per seat). An exact draw from p1; f0 itself wherever p1 equals p0"""
    up_ = (f0 == 0) & (p1 > p0) & (u < (p1 - p0) / (1.0 - p0).clamp(min=1e-300))
    dn_ = (f0 == 1) & (p1 < p0) & (u < (p0 - p1) / p0.clamp(min=1e-300))
    return torch.where(up_, torch.ones_like(f0), torch.where(dn_, torch.zeros_like(f0), f0))


def sample(d, gen=None):
    """one draw from a distribution: d.sample() (torch's global stream) when gen is None, else the same draw (torch.multinomial with
    replacement, one sample, as Categorical.sample makes it) from the generator gen"""
    if isinstance(d, FastCat):
        return d.sample(gen)
    if gen is None:
        return d.sample()
    K = d.probs.shape[-1]
    return torch.multinomial(d.probs.reshape(-1, K), 1, True, generator=gen).T.reshape(d.batch_shape)


def _place(N, groups, part_of, like):
    """[N, ...] from each group's rows that it plays (part_of(g): that group's [n, ...])"""
    out = None
    for g in groups:
        v = part_of(g)
        if out is None:
            out = torch.empty((N,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) if like is None else like.clone()
        out[g.rows[g.plays]] = v[g.plays]
    return out


def frame(groups, fingers, who, lean, reset, dice_gen, turn_table, pitch_table, sample_gen=None, log_probs=True, rows=None, aims=None):
    """one frame's draw for N seats (N = len(who)). groups: [Group] in the order their outputs are drawn (the rollout: his network, then
    the league file's). fingers: the game's finger state before the frame (the game itself, or the trainer's Fingers of the workers').
    who: [N] bool numpy, the seats his networks play (the game's script == 0). lean: [N, 2] float64, every seat's turn and pitch lean
    before this frame; reset: [N] bool, the lean starts fresh (a new life or round). turn_table, pitch_table: the steps in degrees a
    frame (the game's TURN, PITCH) as tensors on the scores' device. log_probs: step 6 computed (the trainer's; False for a caller that
    reads no log-probability, see the module's note). rows: (3.0e, card 18) every seat's nine weapon rows, numpy [N, 9, width] (the
    game's wrows; read only with a version-2 part in the frame, which needs them); aims: (W-128) every seat's aim points' raw numbers,
    numpy [N, 9, len(weapon_rows.AIM_RAW)] (the game's waim; with a version-2 part); fingers then also carries the hands' state
    (game_hand.HandState reads it).
    -> dict(act [N, 13] the outputs as played, keys [N, 4] int64 numpy the keys that will play on the seats a network with the part plays (None without a part in the frame),
            wpn [N] int64 numpy the weapon that will be in each seat's hand, row [N, width] float32 tensor its row as read, after
            [N, len(AFTER)] float32 tensor the trigger's facts after the turn as read (all None without a version-2 part in the frame),
            lean [N, 2] after this frame, groups (each with .logits its final scores, .ds their distributions, .own its draws with its
            played rows as played, .lps [13 x n] their log-probabilities; .ds and .lps None when log_probs is False))"""
    AD, KWP = _game_modules()
    N = len(who)
    dev = groups[0].logits.device
    for g in groups:                                         # 1. the part's add to the keys; every output drawn, network by network
        if g.part is not None:
            g.logits = g.part.with_keys(g.logits, g.z)
        ds = TP.dists(g.logits)
        g.act = torch.stack([sample(d, sample_gen) for d in ds], -1)
        g.own = g.act.clone()
    act = _place(N, groups, lambda g: g.act, None)
    any_part = any(g.part is not None for g in groups)
    any_v2 = any(g.part is not None and int(getattr(g.part, "version", 1)) == 2 for g in groups)
    kp = p11 = wpn = row = wpn_t = after = None
    if any_part:                                             # 2. the keys that will play; 3. the part's add to turn and pitch
        with_part = np.zeros(N, bool)                        # (the seats a network with the part plays: only they are asked)
        for g in groups:
            if g.part is not None:
                with_part[g.rows[g.plays].cpu().numpy()] = True
        who_p = np.asarray(who, bool) & with_part
        if any_v2:                                           # (3.0e, card 18) the weapon that will be in his hand, and its row
            for g in groups:
                if g.part is not None and int(getattr(g.part, "version", 1)) == 2:
                    _row_names_checked(g.part)
            if rows is None or aims is None:
                raise ValueError("a version-2 movement-and-aim part reads the weapon rows and the aim points: the frame was given none")
            kp, wpn = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_p, weapon=True)
            row_np = np.asarray(rows)[np.arange(N), wpn].astype(np.float16).astype(np.float32)
            row = torch.from_numpy(np.ascontiguousarray(row_np)).to(dev)
            wpn_t = torch.from_numpy(np.asarray(wpn, np.int64)).to(dev)
        else:
            kp = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_p)
        p11 = MA.eleven(torch.from_numpy(kp)).to(dev)
        for g in groups:
            if g.part is not None:
                sel = (lambda v: v) if (g.rows.numel() == N and _all(g.rows)) else (lambda v, r_=g.rows: None if v is None else v[r_])
                g.logits = g.part.with_aim(g.logits, g.z, sel(p11), sel(row), sel(wpn_t))
    lga = _place(N, groups, lambda g: g.logits, None)
    fresh = torch.randn((N, 2), generator=dice_gen, dtype=torch.float64).to(dev)   # 4. the leans, then turn and pitch through the dice
    rs = reset[:, None].expand(-1, 2)
    zn = None
    for g in groups:
        zg = AD.lean_step(lean, fresh, g.r, rs)
        zn = zg if zn is None else torch.where(_mask(N, g, dev)[:, None], zg, zn)
    t_i = AD.draw(lga[:, TURN_SL], zn[:, 0])
    p_i = AD.draw(lga[:, PITCH_SL], zn[:, 1])
    act = act.clone()
    act[:, 3], act[:, 4] = t_i, p_i
    if any_part:                                             # 5. the part's add to fire; fire from its final odds by the coupling
        pf0 = torch.softmax(lga[:, FIRE_SL].double(), -1)[:, 1]
        td, pd = turn_table[t_i], pitch_table[p_i]
        if any_v2:                                           # (W-128) the trigger's facts after this frame's turn
            after = torch.from_numpy(after_turn_facts(fingers, aims, wpn, t_i.cpu().numpy(), p_i.cpu().numpy(),
                                                      act[:, 9].cpu().numpy())).to(dev)
        for g in groups:
            if g.part is not None:
                sel = (lambda v: v) if (g.rows.numel() == N and _all(g.rows)) else (lambda v, r_=g.rows: None if v is None else v[r_])
                g.logits = g.part.with_fire(g.logits, g.z, sel(p11), sel(td), sel(pd), sel(row), sel(wpn_t), sel(after))
        lgf = _place(N, groups, lambda g: g.logits, None)
        pf1 = torch.softmax(lgf[:, FIRE_SL].double(), -1)[:, 1]
        act[:, 5] = fire_couple(act[:, 5], pf0, pf1, torch.rand(N, generator=dice_gen, dtype=torch.float64).to(dev))
    for g in groups:                                         # 6. the log-probabilities of each network's own draws under its final odds
        played = act[g.rows]
        g.own = torch.where(g.plays[:, None], played, g.own)
        if log_probs:
            g.ds = TP.dists(g.logits)
            g.lps = [d.log_prob(g.own[:, i]) for i, d in enumerate(g.ds)]
        else:
            g.ds = g.lps = None
    return dict(act=act, keys=kp, lean=zn, groups=groups, wpn=wpn, row=row, after=after)


def _all(rows):
    """rows is 0, 1, ..., n - 1 (the rollout's groups: every seat, in order)"""
    return bool((rows == torch.arange(rows.numel(), device=rows.device)).all())


def _mask(N, g, dev):
    m = torch.zeros(N, dtype=torch.bool, device=dev)
    m[g.rows[g.plays]] = True
    return m
