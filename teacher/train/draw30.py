"""(3.0d, DETAILS 2 steps 2 to 5 and 1; W-059 stage 2c) The frame's draw: one body of code for the trainer's rollout and the checks (CLAUDE.md
rule 9). Specified by the rollout's own lines at 8c7fb26 (teacher/train/trainer30.py 4648-4722), in their order:

  1. each network's part adds to the three keys' scores, read from its memory (move_aim.with_keys); every output of each network drawn
     from its scores: the option with the largest log-chance plus a Gumbel number of the seat's dice (3.0g G1a: keyed to the seat's
     match, its frame, the output and the option; an exact draw of the output's odds, and a small change of the odds rarely changes
     it), each network in turn; each seat plays its own network's draws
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
  (3.0f, card 3b and 3c) with a network whose version-3 block plays (its part's v3_on, the side part's answers left by its step in
     Group.f30): after step 2's weapon, the three body keys re-scored with the keys' reading layer on [the side features, the full table
     row of that weapon] (move_aim.with_keys(base, z, rd)) and redrawn from the first draw by the coupling (side30f.couple: the first draw
     kept wherever the new odds allow, one uniform a seat and key of the seat's dice), then the keys that will play asked again where a key changed; steps 3 and 5 with the
     reading layers; in step 5 the click trigger's scores on a click weapon and the fire forced off on a click weapon's frame that cannot
     fire (game/game_weapons.py fire_ready, on the fingers' state and the weapon that will be in his hand), by move_aim.with_fire_v3; then
     fire by the same coupling as today. With every new weight at zero no score, no draw and no number of the streams of 3.0d's play
     changes, apart from the forced-off frames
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

The random numbers (3.0g G1a): every number of the frame's draw is the seat's dice (game/dice.py SeatDice: a pure function of the seat's
match's key, the match's frame count, the draw's site, the seat's side and the index): the outputs' Gumbel numbers (site DRAW_SITES[i],
an index an option), the body keys' coupling (BODY_SITE, three a seat), the leans' fresh bell-curve numbers (LEAN_SITE, two a seat), fire's
coupling (FIRE_SITE); the held draw of his target (held(), HELD_SITES) the same way. No stream: a seat draws the same numbers whatever the
other seats of the frame are, and a copy of a match draws its source's (the trainer, the checks and the server alike)."""
import numpy as np
import torch

from teacher import side30f as SF
from teacher import torch_policy as TP
from teacher.train import move_aim as MA

ACTION_DIMS = TP.ACTION_DIMS
DRAW_SITES = tuple("seat draw: output {}".format(i) for i in range(len(ACTION_DIMS)))   # (3.0g G1a: the seats' dice, by site)
BODY_SITE, LEAN_SITE, FIRE_SITE = "seat draw: the body keys' coupling", "seat draw: the aim leans", "seat draw: fire's coupling"
HELD_SITES = ("seat draw: the held target's Gumbel numbers", "seat draw: the held draw on")
OFFS = tuple(int(x) for x in np.concatenate([[0], np.cumsum(ACTION_DIMS)]))
TURN_SL, PITCH_SL, FIRE_SL = slice(OFFS[3], OFFS[4]), slice(OFFS[4], OFFS[5]), slice(OFFS[5], OFFS[6])


def _game_modules():
    import aim_dice as AD                                    # (game/ on the path, as the trainer and the checks have it)
    import keys_will_play as KWP
    return AD, KWP


def _ready(fingers, wpn):
    """(3.0f, card 3c) a fire on this frame would leave, by the game's own rule (game/game_weapons.py fire_ready), read at call time"""
    import game_weapons as GW
    return np.asarray(GW.fire_ready(fingers, wpn), bool)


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

    def __init__(self, logits, z, part, rows, plays, keep_share, f30=None):
        self.logits, self.z, self.part = logits, z, part
        self.rows, self.plays, self.r = rows, plays, float(keep_share)
        self.f30 = f30                                       # (3.0f) what the network's step left (Policy.f30) where its side part plays
        self.act = self.own = self.ds = self.lps = self.base = None

    @property
    def plays_v3(self):
        """(3.0f) this network's version-3 block plays"""
        p = self.part
        if p is None or int(getattr(p, "version", 1)) != 3 or not getattr(p, "v3_on", False):
            return False
        if self.f30 is None:
            raise ValueError("a network whose version-3 block plays was given to the draw without what its step left (Group f30)")
        return True


KIND_OUT = dict(weapon=6, fire=5, strafe=1)                 # (3.0g G2) the output each kind of moment gives on a copy's first frame
MAIN_W = (2, 1, 0)                                           # (3.0g G2) the main weapons in the options' order: lightning, rail, rockets
#                                                              (game/game_base1_const.py LG, RG, RL); the only weapons ever given


class Given:
    """(3.0g G2; docs/runs/3.0g/CARD.md section 1) the given choices of one frame: on each row of `rows` (a copy's seat on the copy's first
    frame) one output is the option given in place of his draw; every other output of the row is drawn as usual, the later ones with that
    choice known (the order: the weapon key, the body keys, turn and pitch, fire). The option is worked out in the frame from what the real
    match's seat `src` (the same seat of the copy's source match, whose state and dice the copy has) plays on the same frame: the options
    of the kind less the real match's own, the copy's `rank` among them (rank -1: the real match's own option, the name test's copy).

      kind      [n] "weapon", "fire" or "strafe"
      options   weapon: (G3) the main weapon each copy was given when it landed (fixed, by row: lightning, rail, rockets of those he owns
                or the map has; one he did not own already in his hands, as its pad gives it); the copy whose weapon the real match plays
                (the weapon that will be in his hand, by the game's own rule keys_will_play weapon=True) is a spare, left as drawn, as is a
                copy given none (-1); fire: 1 fire, 0 does not fire, the one the real match did not play (the fire finger as the game plays
                it); strafe: 0 left, 1 none, 2 right, the two the real match did not play
      the given value  weapon w: the weapon key w + 1 (w in his hand: 0, press nothing); fire, strafe: the option itself

    After the frame: option [n] (-1 a spare), valid [n] (the game plays the given option: the weapon in his hand is it, the strafe key
    played is it, the fire finger plays it and, to fire, the weapon fires this frame (fire_ready)), real [n] the real match's option"""

    def __init__(self, rows, src, kind, rank):
        self.rows = np.asarray(rows, np.int64)
        self.src = np.asarray(src, np.int64)
        self.kind = np.asarray(kind, object)
        self.rank = np.asarray(rank, np.int64)
        n = len(self.rows)
        self.option = np.full(n, -1, np.int64)
        self.real = np.full(n, -1, np.int64)
        self.valid = np.ones(n, bool)
        self.fixed = {}                                      # (G3) {row: the main weapon its copy was given when it landed, -1 none}

    def of(self, k):
        return np.nonzero(self.kind == k)[0]

    @staticmethod
    def options(k, real):
        """the options of kind k the copies are given, the real match's own option `real` left out, in order"""
        if k == "weapon":
            return [w for w in MAIN_W if w != real]
        if k == "fire":
            return [1 - real]
        return [v for v in (0, 1, 2) if v != real]

    def assign(self, k, real_of_src):
        """the options of kind k's rows from the real match's own (real_of_src [N] numpy, by seat): weapon, the weapon fixed at the landing
        (a spare where the real match plays it); fire, strafe, by the row's rank among the options the real match leaves; rank -1: the real
        match's own option (the name test's copy)"""
        for i in self.of(k):
            row = int(self.rows[i])
            r = int(real_of_src[self.src[i]])
            self.real[i] = r
            rk = int(self.rank[i])
            if rk < 0:
                o = r
            elif k == "weapon":
                o = int(self.fixed.get(row, -1))
                o = -1 if o == r else o
            else:
                opts = self.options(k, r)
                o = opts[rk] if rk < len(opts) else -1
            self.option[i] = o

    def put(self, act, k, in_hand=None):
        """the given values of kind k into act [N, 13] (a torch tensor, in place)"""
        j = KIND_OUT[k]
        for i in self.of(k):
            o = int(self.option[i])
            if o < 0:
                continue
            v = o if k != "weapon" else (0 if in_hand is not None and int(in_hand[self.rows[i]]) == o else o + 1)
            act[int(self.rows[i]), j] = v


class Keep:
    """(3.0g H2; docs/runs/3.0g/CARD.md section 2; BUILD.md "The second build", H2) the weapon copies' seats whose given weapon is kept on
    this frame: on each row of `rows` (a weapon copy's seat, from the frame after its given frame until its release: teacher/train/
    copies30g.py) his weapon key, where it would take the weapon `w` out of his hand by the game's own rule (game/keys_will_play.py
    weapon=True), is replaced by the key that keeps it (press nothing while it is in his hand, else its own key); where his own draw keeps
    it, his draw stands (the game plays the same either way). Every other output is his own, drawn as usual with the weapon known. Only
    the trainer's rollout makes one, for copy slots' seats (copies30g.Copies.keep_rows); the checks and the server never pass one.

    After the frame: replaced [n] (his own draw would have left the weapon), held [n] (the weapon that will be in his hand is w)"""

    def __init__(self, rows, w):
        self.rows = np.asarray(rows, np.int64)
        self.w = np.asarray(w, np.int64)
        self.replaced = np.zeros(len(self.rows), bool)
        self.held = np.ones(len(self.rows), bool)

    def put(self, act, wpn0, in_hand):
        """the keeping key into act [N, 13] (a torch tensor, in place) where his drawn key would leave w (wpn0 [N]: the weapon his draw puts
        in his hand by the game's rule; in_hand [N]: the weapon in his hand before the frame)"""
        for i in range(len(self.rows)):
            r, w = int(self.rows[i]), int(self.w[i])
            if int(wpn0[r]) == w:
                continue
            self.replaced[i] = True
            act[r, KIND_OUT["weapon"]] = 0 if int(in_hand[r]) == w else w + 1


def fire_couple(f0, p0, p1, u):
    """(3.0d, B3) fire drawn from its final odds p1 given the draw f0 made from its odds before the part's add p0 (the maximal coupling:
    f0 is kept wherever it can be; where the odds rose a "hold" becomes "fire" with chance (p1 - p0) / (1 - p0), where they fell a "fire"
    becomes "hold" with chance (p0 - p1) / p0; u a uniform per seat). An exact draw from p1; f0 itself wherever p1 equals p0"""
    up_ = (f0 == 0) & (p1 > p0) & (u < (p1 - p0) / (1.0 - p0).clamp(min=1e-300))
    dn_ = (f0 == 1) & (p1 < p0) & (u < (p0 - p1) / p0.clamp(min=1e-300))
    return torch.where(up_, torch.ones_like(f0), torch.where(dn_, torch.zeros_like(f0), f0))


def draw_outputs(logits, dice):
    """(3.0g G1a) every output of rows' scores drawn [n, 13]: output i's option with the largest log-chance (its softmax, in float64) plus
    the seat's Gumbel number of site DRAW_SITES[i] and that option (dice: game/dice.py SeatDice of the rows). An exact draw of each
    output's odds (the Gumbel-max rule); an option with no odds is never drawn"""
    out = []
    for i in range(len(ACTION_DIMS)):
        sl = logits[:, OFFS[i]:OFFS[i + 1]]
        g = dice.gumbel(DRAW_SITES[i], sl.shape[1]).to(sl.device)
        out.append((torch.log_softmax(sl.double(), -1) + g).argmax(-1))
    return torch.stack(out, -1)


def held(dice, k):
    """(3.0g G1a) the held draw of his target's numbers for every seat of dice: (k Gumbel numbers [n, k], a uniform [n] for whether the
    draw is held), of the seat's dice at its frame (the rollout and the checks' player read the rows that renew this frame)"""
    return dice.gumbel(HELD_SITES[0], k), dice.uniform(HELD_SITES[1])


def _place(N, groups, part_of, like):
    """[N, ...] from each group's rows that it plays (part_of(g): that group's [n, ...])"""
    out = None
    for g in groups:
        v = part_of(g)
        if out is None:
            out = torch.empty((N,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) if like is None else like.clone()
        out[g.rows[g.plays]] = v[g.plays]
    return out


def frame(groups, fingers, who, lean, reset, dice, turn_table, pitch_table, log_probs=True, rows=None, aims=None, trow=None, given=None,
          keep=None):
    """one frame's draw for N seats (N = len(who)). groups: [Group] in the order their outputs are drawn (the rollout: his network, then
    the league file's). fingers: the game's finger state before the frame (the game itself, or the trainer's Fingers of the workers').
    who: [N] bool numpy, the seats his networks play (the game's script == 0). lean: [N, 2] float64, every seat's turn and pitch lean
    before this frame; reset: [N] bool, the lean starts fresh (a new life or round). dice: (3.0g G1a) the frame's seats' dice (game/dice.py
    SeatDice [N], on the scores' device): every random number of the draw. turn_table, pitch_table: the steps in degrees a
    frame (the game's TURN, PITCH) as tensors on the scores' device. log_probs: step 6 computed (the trainer's; False for a caller that
    reads no log-probability, see the module's note). rows: (3.0e, card 18) every seat's nine weapon rows, numpy [N, 9, width] (the
    game's wrows; read only with a version-2 part in the frame, which needs them); aims: (W-128) every seat's aim points' raw numbers,
    numpy [N, 9, len(weapon_rows.AIM_RAW)] (the game's waim; with a version-2 part); fingers then also carries the hands' state
    (game_hand.HandState reads it). trow: (3.0f) every seat's full table rows [N, 9, 72] (teacher/side30f.py pack, as the networks read
    them), needed where a version-3 block plays; fingers
    then also carries cool, fire_cd and ammo (game_weapons.fire_ready reads them).
    -> dict(act [N, 13] the outputs as played, keys [N, 4] int64 numpy the keys that will play on the seats a network with the part plays (None without a part in the frame),
            wpn [N] int64 numpy the weapon that will be in each seat's hand, row [N, width] float32 tensor its row as read, after
            [N, len(AFTER)] float32 tensor the trigger's facts after the turn as read (all None without a version-2 part in the frame),
            lean [N, 2] after this frame, (3.0f, with a version-3 block in the frame; else None) keys0 [N, 3] the body keys as first drawn,
            row_full [N, 72] the full table row of the weapon that will be in his hand as read, ready [N] bool numpy (fire_ready),
            fire_kind [N] int8 (1 a click weapon on a seat a version-3 block plays, else 0), fire_mask [N] bool (False where the fire was
            forced off: the learner leaves that frame's fire out), groups (each with .logits its final scores, .ds their distributions, .own its draws with its
            played rows as played, .lps [13 x n] their log-probabilities; .ds and .lps None when log_probs is False), given (3.0g G2:
            the Given passed in, its options, validity and the real match's options worked out; None without one))
    given: (3.0g G2) a Given (the copies' first frames: one output each replaced by its option, see Given), or None (the checks', the
    server's and every frame without a copy's start): needs a version-2 or -3 part in the frame (the weapon that will be in his hand).
    keep: (3.0g H2) a Keep (the weapon copies' seats whose given weapon is kept this frame, see Keep), or None (the checks', the server's,
    and every frame without one); needs a version-2 or -3 part in the frame"""
    AD, KWP = _game_modules()
    N = len(who)
    dev = groups[0].logits.device
    for g in groups:                                         # 1. the part's add to the keys; every output drawn, network by network
        if g.part is not None:
            g.base = g.logits                                # (3.0f: the scores before the keys' add, re-scored in 3b)
            g.logits = g.part.with_keys(g.logits, g.z)
        g.act = draw_outputs(g.logits, dice.rows(g.rows))
        g.own = g.act.clone()
    act = _place(N, groups, lambda g: g.act, None)
    any_part = any(g.part is not None for g in groups)
    any_v2 = any(g.part is not None and g.part.reads_row for g in groups)   # (3.0e: a part that reads the weapon row: version 2 or 3)
    if given is not None and len(given.rows):
        if not any_v2:
            raise ValueError("a given choice needs a version-2 or -3 part in the frame (the weapon that will be in his hand)")
        with_part0 = np.zeros(N, bool)
        for g in groups:
            if g.part is not None:
                with_part0[g.rows[g.plays].cpu().numpy()] = True
        if len(given.of("weapon")):                          # (3.0g G2) the weapon key: the real match's weapon, then the copies' given keys
            _, wpn0 = KWP.keys_will_play(fingers, act.cpu().numpy(), who=np.asarray(who, bool) & with_part0, weapon=True)
            given.assign("weapon", wpn0)
            act = act.clone()
            given.put(act, "weapon", in_hand=np.asarray(fingers.weapon))
    if keep is not None and len(keep.rows):                  # (3.0g H2) the weapon copies' kept weapon: his key replaced where it would leave
        if not any_v2:
            raise ValueError("a kept weapon needs a version-2 or -3 part in the frame (the weapon that will be in his hand)")
        with_part_k = np.zeros(N, bool)
        for g in groups:
            if g.part is not None:
                with_part_k[g.rows[g.plays].cpu().numpy()] = True
        _, wpn_k = KWP.keys_will_play(fingers, act.cpu().numpy(), who=np.asarray(who, bool) & with_part_k, weapon=True)
        act = act.clone()
        keep.put(act, wpn_k, np.asarray(fingers.weapon))
    v3s = [g for g in groups if g.plays_v3]
    kp = p11 = wpn = row = wpn_t = after = None
    keys0 = row_full = ready = fire_kind = fire_mask = None
    rd_of = {}
    if any_part:                                             # 2. the keys that will play; 3. the part's add to turn and pitch
        with_part = np.zeros(N, bool)                        # (the seats a network with the part plays: only they are asked)
        for g in groups:
            if g.part is not None:
                with_part[g.rows[g.plays].cpu().numpy()] = True
        who_p = np.asarray(who, bool) & with_part
        if any_v2:                                           # (3.0e, card 18) the weapon that will be in his hand, and its row
            for g in groups:
                if g.part is not None and g.part.reads_row:
                    _row_names_checked(g.part)
            if rows is None or aims is None:
                raise ValueError("a version-2 movement-and-aim part reads the weapon rows and the aim points: the frame was given none")
            kp, wpn = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_p, weapon=True)
            if keep is not None and len(keep.rows):          # (3.0g H2) the kept weapon is the one that will be in his hand
                keep.held = np.asarray(wpn)[keep.rows] == keep.w
            row_np = np.asarray(rows)[np.arange(N), wpn].astype(np.float16).astype(np.float32)
            row = torch.from_numpy(np.ascontiguousarray(row_np)).to(dev)
            wpn_t = torch.from_numpy(np.asarray(wpn, np.int64)).to(dev)
            if v3s:                                          # (3.0f, card 3b) the body keys re-scored with the weapon known, redrawn
                if trow is None:
                    raise ValueError("a version-3 block reads the full table rows: the frame was given none")
                trow_t = torch.as_tensor(np.asarray(trow, np.float32)).to(dev)
                row_full = trow_t[torch.arange(N, device=dev), wpn_t]
                ub = dice.uniform(BODY_SITE, 3).to(dev)
                keys0 = act[:, :3].clone()
                act = act.clone()
                for g in v3s:
                    sel = (lambda v: v) if (g.rows.numel() == N and _all(g.rows)) else (lambda v, r_=g.rows: None if v is None else v[r_])
                    rd = SF.reader_input(g.f30["sf"], sel(row_full))
                    rd_of[id(g)] = rd
                    first = g.logits
                    g.logits = g.part.with_keys(g.base, g.z, rd)
                    ga = g.act.clone()
                    for j in range(3):
                        sl = slice(OFFS[j], OFFS[j + 1])
                        p0 = torch.softmax(first[:, sl].double(), -1)
                        p1 = torch.softmax(g.logits[:, sl].double(), -1)
                        ga[:, j] = SF.couple(g.act[:, j], p0, p1, sel(ub)[:, j]).to(ga.dtype)
                    g.act, g.own = ga, ga.clone()
                    pr = g.rows[g.plays]
                    act[pr, :3] = ga[g.plays][:, :3]
                if bool((act[:, :3] != keys0).any()):        # (a key moved: the keys that will play asked again; the weapon is the same)
                    kp = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_p)
                ready = _ready(fingers, wpn)
        else:
            kp = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_p)
        if given is not None and len(given.of("strafe")):     # (3.0g G2) the strafe key: the real match's as played, the copies' given
            given.assign("strafe", kp[:, 1])
            act = act.clone()
            given.put(act, "strafe")
            kp = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_p)
        p11 = MA.eleven(torch.from_numpy(kp)).to(dev)
        for g in groups:
            if g.part is not None:
                sel = (lambda v: v) if (g.rows.numel() == N and _all(g.rows)) else (lambda v, r_=g.rows: None if v is None else v[r_])
                g.logits = g.part.with_aim(g.logits, g.z, sel(p11), sel(row), sel(wpn_t), rd_of.get(id(g)))
    lga = _place(N, groups, lambda g: g.logits, None)
    fresh = dice.normal(LEAN_SITE, 2).to(dev)                # 4. the leans, then turn and pitch through the dice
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
        if v3s:
            ready_t = torch.from_numpy(ready).to(dev)
            fire_kind = torch.zeros(N, dtype=torch.int8, device=dev)
            fire_mask = torch.ones(N, dtype=torch.bool, device=dev)
        for g in groups:
            if g.part is not None:
                sel = (lambda v: v) if (g.rows.numel() == N and _all(g.rows)) else (lambda v, r_=g.rows: None if v is None else v[r_])
                if id(g) in rd_of:                           # (3.0f, card 3c) the hold or the click trigger; forced off where it cannot fire
                    g.logits, kd, fm = g.part.with_fire_v3(g.logits, g.z, sel(p11), sel(td), sel(pd), sel(row), sel(wpn_t), sel(after),
                                                           rd_of[id(g)], g.f30["click_base"], sel(ready_t))
                    pr = g.rows[g.plays]
                    fire_kind[pr] = kd[g.plays].to(torch.int8)
                    fire_mask[pr] = fm[g.plays]
                else:
                    g.logits = g.part.with_fire(g.logits, g.z, sel(p11), sel(td), sel(pd), sel(row), sel(wpn_t), sel(after))
        lgf = _place(N, groups, lambda g: g.logits, None)
        pf1 = torch.softmax(lgf[:, FIRE_SL].double(), -1)[:, 1]
        act[:, 5] = fire_couple(act[:, 5], pf0, pf1, dice.uniform(FIRE_SITE).to(dev))
    if given is not None and len(given.rows):                # (3.0g G2) fire: the real match's as the finger plays it, the copies' given;
        who_g = np.asarray(who, bool) & with_part0           # then every given row checked against the game's own rules
        if len(given.of("fire")):
            _, fire0 = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_g, fire=True)
            given.assign("fire", fire0)
            given.put(act, "fire")
        kp_g, wpn_g, fire_g = KWP.keys_will_play(fingers, act.cpu().numpy(), who=who_g, weapon=True, fire=True)
        ready_g = _ready(fingers, wpn_g)
        for i in range(len(given.rows)):
            r, o, k = int(given.rows[i]), int(given.option[i]), given.kind[i]
            if o < 0:
                continue
            if k == "weapon":
                given.valid[i] = int(wpn_g[r]) == o
            elif k == "strafe":
                given.valid[i] = int(kp_g[r, 1]) == o
            else:
                given.valid[i] = int(fire_g[r]) == o and (o == 0 or bool(ready_g[r]))
    for g in groups:                                         # 6. the log-probabilities of each network's own draws under its final odds
        played = act[g.rows]
        g.own = torch.where(g.plays[:, None], played, g.own)
        if log_probs:
            g.ds = TP.dists(g.logits)
            g.lps = [d.log_prob(g.own[:, i]) for i, d in enumerate(g.ds)]
        else:
            g.ds = g.lps = None
    return dict(act=act, keys=kp, lean=zn, groups=groups, wpn=wpn, row=row, after=after, keys0=keys0, row_full=row_full, ready=ready,
                fire_kind=fire_kind, fire_mask=fire_mask, given=given, keep=keep)


def _all(rows):
    """rows is 0, 1, ..., n - 1 (the rollout's groups: every seat, in order)"""
    return bool((rows == torch.arange(rows.numel(), device=rows.device)).all())


def _mask(N, g, dev):
    m = torch.zeros(N, dtype=torch.bool, device=dev)
    m[g.rows[g.plays]] = True
    return m
