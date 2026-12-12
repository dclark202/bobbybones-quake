"""(3.0d, CARD B, DETAILS 2; decided by the owner 12-07, W-058) The movement-and-aim part: bolted beside the hands of 3.0c's network,
always present, adding to the hands' scores, gone at the meld. It never replaces a choice: it adds to scores and the draw is his.

Three heads, each one hidden layer (tanh, as the network's own layers), the last layer of each at zero at the start (so at update 0
he plays exactly as 3.0c's end), the layer before it as torch makes any layer:
- keys: reads the hands' memory z (512); adds to the scores of forward/back (3), strafe (3) and jump/crouch (3). Hidden 64.
- aim:  reads z and the keys that will play this frame (11 numbers: game/keys_will_play.py ELEVEN); adds to the turn's 61 and the
        pitch's 35 scores. Hidden 64.
- fire: reads z, the 11 numbers and the turn and pitch steps just drawn, each as degrees / 10 and tanh(degrees / 5); adds to the
        score of "fire" (the fire output's second value). Hidden 32.
A cost on its size: the mean squared size of what each head adds, summed over the heads, times a weight (0.01, the item picker's
add's weight). The cost reads z detached: it pulls the part's adds toward zero and moves nothing else.

Version 2 (3.0e, card 18, decided 12-11, W-124, W-125): the aim and the trigger know the weapon that will be in his hand this frame
(game/keys_will_play.py, weapon=True) and read its weapon row (game/weapon_rows.py: the row's columns by name, ROW in the part's config):
- the aim's and the fire's hidden layers read [what they read in version 1, the row]: their weight on the row (wrow.aim_in, wrow.fire_in)
  starts at zero;
- the aim and the fire each have nine more final layers, one a weapon (wrow.aim_w, wrow.aim_b; wrow.fire_w, wrow.fire_b), each reading
  [the hidden layer, the row] (a straight path from the row to the scores), weights and biases zero at the start; on a frame the one of
  the weapon that will be in his hand is added to the shared final layer's add;
- (W-128) the fire also reads, beside the row, the trigger's facts after this frame's turn (game/weapon_rows.py AFTER: the error to the
  aim point less the view's move by the time a shot leaves, as his hand makes it without its noise, and "on the point after the turn";
  their names in the part's config, AFTER): its hidden layer and its per-weapon layers read [the row, those], the aim's never (it is
  rolled before the turn);
- the size cost is charged on the keys', the shared aim's and the shared fire's adds only, never on the per-weapon layers' (the review's
  F-05: rail reloads 59 frames of 60, and a cost on every frame would pull its trigger back to lightning's habit).
Every version-2 weight starts at zero, so a version-2 part made from a version-1 one adds, on every frame, exactly what that one adds. A
version-1 part reads no row and no weapon (a row given to it is not read): 3.0d's end, the control and every league file keep it.

Version 3 (3.0f, the review's F-04; stage S3 built its gate and loader only): version 2's shape (reads_row: the row, the facts after the
turn, the per-weapon layers, exactly as version 2) and its own "v3" block: a config entry "v3" (its names) and a module part.v3 whose
weights' names start with V3_PFX. Both empty until stage S4 adds its parts; teacher/policy_check.py zeroes the block where a version-1
or -2 file is loaded into a version-3 network (zero_move_aim_v3).

The order inside a frame (the draw) and the learner's recomputation of the same scores from what was stored are `play_scores` and
`learn_scores` below: the learner's scores are the played ones when it is given the same z, the keys that played, the weapon that played
and its row, and the steps drawn."""
import torch
from torch import nn

MEMORY = 512
DIMS = (3, 3, 3, 61, 35, 2)                                  # forward/back, strafe, jump/crouch, turn, pitch, fire: the hands' first six outputs
N_PLAYED = 11
N_STEP = 4                                                   # turn and pitch, each as degrees / 10 and tanh(degrees / 5)
FIRE_ON = 1                                                  # the fire output's value the fire head adds to ("fire")
WEIGHT = 0.01
SEED = 3004                                                  # the hidden layers' own stream (made without a draw from the caller's)
N_WEAPONS = 9                                                # the game's weapons, in its order (RL, RG, LG, MG, SG, GL, PG, HMG, G)
ROW_PFX = "wrow."                                            # (version 2) the part's own names of its weapon-row weights
VERSIONS = (1, 2, 3)                                         # (3.0f) the part's versions; 3: version 2's shape and its own "v3" block
V3_PFX = "v3."                                               # (version 3) the part's own names of its v3 block's weights (stage S4's)


def _head(n_in, hid, n_out):
    h = nn.Sequential(nn.Linear(n_in, hid), nn.Tanh(), nn.Linear(hid, n_out))
    nn.init.zeros_(h[2].weight)
    nn.init.zeros_(h[2].bias)
    return h


class RowPart(nn.Module):
    """(version 2) the weapon row's weights, every one zero at the start: the hidden layers' weight on the row, and the per-weapon final
    layers of the aim and the fire, each reading [its hidden layer, the row]"""

    def __init__(self, width, hidden_aim, hidden_fire, n_aim, n_fire=1, n_weapons=N_WEAPONS, after=0):
        super().__init__()
        self.width, self.after = int(width), int(after)
        self.aim_in = nn.Parameter(torch.zeros(hidden_aim, self.width))
        self.fire_in = nn.Parameter(torch.zeros(hidden_fire, self.width + self.after))
        self.aim_w = nn.Parameter(torch.zeros(n_weapons, n_aim, hidden_aim + self.width))
        self.aim_b = nn.Parameter(torch.zeros(n_weapons, n_aim))
        self.fire_w = nn.Parameter(torch.zeros(n_weapons, n_fire, hidden_fire + self.width + self.after))
        self.fire_b = nn.Parameter(torch.zeros(n_weapons, n_fire))


def _per_weapon(w, b, x, wpn):
    """the per-weapon final layer of the weapon wpn [...] on x [..., K]: w [9, O, K], b [9, O] -> [..., O] (all nine worked out, the
    one played taken: the others' weights get no gradient)"""
    nw, o, k = w.shape
    y = (x @ w.reshape(nw * o, k).T).reshape(x.shape[:-1] + (nw, o))
    idx = wpn.long().reshape(wpn.shape + (1, 1)).expand(wpn.shape + (1, o))
    return y.gather(-2, idx).squeeze(-2) + b[wpn.long()]


class MoveAim(nn.Module):
    """the part: keys, aim and fire heads; version 2 with the weapon row (see the module's note)"""

    def __init__(self, memory=MEMORY, hidden=(64, 64, 32), dims=DIMS, seed=SEED, version=1, row=None, after=None, v3=None):
        super().__init__()
        self.memory, self.hidden, self.dims = int(memory), tuple(int(h) for h in hidden), tuple(int(d) for d in dims)
        self.version = int(version)
        if self.version not in VERSIONS:
            raise ValueError("the movement-and-aim part has versions {}, not {}".format(", ".join(map(str, VERSIONS)), version))
        self.row = tuple(str(x) for x in row) if self.reads_row else ()
        self.after_cols = tuple(str(x) for x in after) if (self.reads_row and after) else ()
        if self.version == 3 and v3 is None:
            raise ValueError("a version-3 part's config carries its own v3 block (its names; empty until stage S4 fills it)")
        self.v3_cfg = dict(v3) if self.version == 3 else None   # (3.0f) version 3's own names, as its config carries them
        if self.reads_row and not (self.row and self.after_cols):
            raise ValueError("a version-2 part reads a weapon row and the trigger's facts after the turn: their columns by name "
                             "(game/weapon_rows.py COLUMNS, AFTER_COLUMNS)")
        with torch.random.fork_rng(devices=[]):              # (the caller's random stream after it is the one without the part)
            torch.manual_seed(int(seed))
            self.keys = _head(self.memory, self.hidden[0], sum(self.dims[:3]))
            self.aim = _head(self.memory + N_PLAYED, self.hidden[1], self.dims[3] + self.dims[4])
            self.fire = _head(self.memory + N_PLAYED + N_STEP, self.hidden[2], 1)
        self.wrow = (RowPart(len(self.row), self.hidden[1], self.hidden[2], self.dims[3] + self.dims[4], after=len(self.after_cols))
                     if self.reads_row else None)
        self.v3 = nn.Module() if self.version == 3 else None   # (3.0f) version 3's own weights (V3_PFX): none until stage S4 adds them
        off = [0]
        for d in self.dims:
            off.append(off[-1] + d)
        self.off = tuple(off)                                # where each of the six outputs' scores begin in the hands' scores

    @property
    def reads_row(self):
        """(3.0e; 3.0f) the part reads the weapon row and the trigger's facts after the turn: version 2, and version 3 (version 2's shape)"""
        return self.version >= 2

    def config(self):
        c = dict(memory=self.memory, hidden=list(self.hidden), dims=list(self.dims))
        if self.reads_row:
            c.update(version=self.version, row=list(self.row), after=list(self.after_cols))
        if self.version == 3:
            c.update(v3=dict(self.v3_cfg))
        return c

    def _row(self, z, row):
        if row is None:
            raise ValueError("a version-2 part reads the weapon row of the weapon that will be in his hand: none given")
        return row.to(z.dtype)

    def _fire_in(self, z, row, after):
        """the fire's own reading beside the hidden layer: [the row, the facts after the turn]"""
        if after is None:
            raise ValueError("a version-2 part's fire reads the trigger's facts after the turn: none given")
        return torch.cat([self._row(z, row), after.to(z.dtype)], -1)

    # ---------------------------------------------------------------- what each head adds
    def keys_add(self, z):
        """[..., 9]: added to forward/back, strafe, jump/crouch"""
        return self.keys(z)

    def _aim_hidden(self, z, played11, row=None):
        pre = self.aim[0](torch.cat([z, played11.to(z.dtype)], -1))
        if self.reads_row:
            pre = pre + self._row(z, row) @ self.wrow.aim_in.T
        return self.aim[1](pre)

    def _fire_hidden(self, z, played11, turn_deg, pitch_deg, row=None, after=None):
        st = step_numbers(turn_deg, pitch_deg).to(z.dtype)
        pre = self.fire[0](torch.cat([z, played11.to(z.dtype), st], -1))
        if self.reads_row:
            pre = pre + self._fire_in(z, row, after) @ self.wrow.fire_in.T
        return self.fire[1](pre)

    def aim_shared(self, z, played11, row=None):
        """[..., 96]: the aim's shared final layer's add (version 1: the whole add)"""
        return self.aim[2](self._aim_hidden(z, played11, row))

    def fire_shared(self, z, played11, turn_deg, pitch_deg, row=None, after=None):
        """[..., 1]: the fire's shared final layer's add (version 1: the whole add)"""
        return self.fire[2](self._fire_hidden(z, played11, turn_deg, pitch_deg, row, after))

    def aim_weapon(self, z, played11, row, wpn):
        """(version 2) [..., 96]: the per-weapon final layer's add of the weapon wpn [...] that will be in his hand"""
        h = self._aim_hidden(z, played11, row)
        return _per_weapon(self.wrow.aim_w, self.wrow.aim_b, torch.cat([h, self._row(z, row)], -1), wpn)

    def fire_weapon(self, z, played11, turn_deg, pitch_deg, row, wpn, after=None):
        """(version 2) [..., 1]: the per-weapon final layer's add of the weapon wpn"""
        h = self._fire_hidden(z, played11, turn_deg, pitch_deg, row, after)
        return _per_weapon(self.wrow.fire_w, self.wrow.fire_b, torch.cat([h, self._fire_in(z, row, after)], -1), wpn)

    def aim_add(self, z, played11, row=None, wpn=None):
        """[..., 96]: added to turn (61) and pitch (35): the shared final layer's add and (version 2) the weapon's own"""
        if self.version == 1:
            return self.aim_shared(z, played11)
        if wpn is None:
            raise ValueError("a version-2 part adds the weapon's own layer: the weapon that will be in his hand is not given")
        h = self._aim_hidden(z, played11, row)
        return self.aim[2](h) + _per_weapon(self.wrow.aim_w, self.wrow.aim_b, torch.cat([h, self._row(z, row)], -1), wpn)

    def fire_add(self, z, played11, turn_deg, pitch_deg, row=None, wpn=None, after=None):
        """[..., 1]: added to the fire score: the shared final layer's add and (version 2) the weapon's own"""
        if self.version == 1:
            return self.fire_shared(z, played11, turn_deg, pitch_deg)
        if wpn is None:
            raise ValueError("a version-2 part adds the weapon's own layer: the weapon that will be in his hand is not given")
        h = self._fire_hidden(z, played11, turn_deg, pitch_deg, row, after)
        return self.fire[2](h) + _per_weapon(self.wrow.fire_w, self.wrow.fire_b, torch.cat([h, self._fire_in(z, row, after)], -1), wpn)

    # ---------------------------------------------------------------- placed on the hands' scores
    def with_keys(self, lg, z):
        ad = self.keys_add(z).to(lg.dtype)
        return torch.cat([lg[..., :self.off[3]] + ad, lg[..., self.off[3]:]], -1)

    def with_aim(self, lg, z, played11, row=None, wpn=None):
        ad = self.aim_add(z, played11, row, wpn).to(lg.dtype)
        return torch.cat([lg[..., :self.off[3]], lg[..., self.off[3]:self.off[5]] + ad, lg[..., self.off[5]:]], -1)

    def with_fire(self, lg, z, played11, turn_deg, pitch_deg, row=None, wpn=None, after=None):
        ad = self.fire_add(z, played11, turn_deg, pitch_deg, row, wpn, after).to(lg.dtype)
        i = self.off[5] + FIRE_ON
        return torch.cat([lg[..., :i], lg[..., i:i + 1] + ad, lg[..., i + 1:]], -1)

    # ---------------------------------------------------------------- the cost on its size
    def size_cost(self, z, played11, turn_deg, pitch_deg, weight=WEIGHT, mask=None, row=None, after=None):
        """weight x (mean of the keys' add squared + the shared aim's + the shared fire's), each the mean over its numbers and the frames
        (mask: the frames counted, [...]); z detached, so the cost moves the part's weights and nothing else. (version 2) The per-weapon
        final layers' adds are not charged: they are not in the cost's graph (their gradient from it is 0); the row reaches the cost
        through the shared hidden layers only"""
        z = z.detach()
        rw = None if row is None else row.detach()
        af = None if after is None else after.detach()
        adds = (self.keys_add(z), self.aim_shared(z, played11.detach(), rw),
                self.fire_shared(z, played11.detach(), turn_deg.detach(), pitch_deg.detach(), rw, af))
        if mask is None:
            return weight * sum((ad * ad).mean() for ad in adds)
        m = mask.to(z.dtype)[..., None]
        den = m.sum().clamp(min=1.0)
        return weight * sum(((ad * ad) * m).sum() / (den * ad.shape[-1]) for ad in adds)

    def sizes(self, z, played11, turn_deg, pitch_deg, row=None, wpn=None, after=None):
        """(a readout) the root mean square of each head's add: keys, aim, fire (the whole adds); version 2 also the per-weapon layers'
        adds of the aim and the fire"""
        with torch.no_grad():
            adds = [self.keys_add(z), self.aim_add(z, played11, row, wpn), self.fire_add(z, played11, turn_deg, pitch_deg, row, wpn, after)]
            if self.reads_row:
                adds += [self.aim_weapon(z, played11, row, wpn), self.fire_weapon(z, played11, turn_deg, pitch_deg, row, wpn, after)]
            return [float((ad.float() ** 2).mean().sqrt()) for ad in adds]


def step_numbers(turn_deg, pitch_deg):
    """the drawn turn and pitch steps as the fire head reads them: [..., 4] = turn / 10, tanh(turn / 5), pitch / 10, tanh(pitch / 5)"""
    t, p = turn_deg.float(), pitch_deg.float()
    return torch.stack([t / 10.0, torch.tanh(t / 5.0), p / 10.0, torch.tanh(p / 5.0)], -1)


def eleven(played):
    """the keys that will play [..., 4] (forward/back, strafe, jump/crouch, walk; the outputs' values) as the 11 numbers [..., 11]"""
    p = played.long()
    return torch.cat([nn.functional.one_hot(p[..., 0], 3), nn.functional.one_hot(p[..., 1], 3), nn.functional.one_hot(p[..., 2], 3),
                      nn.functional.one_hot(p[..., 3], 2)], -1).float()


# -------------------------------------------------------------------- the order inside a frame, and the learner's
def play_scores(part, lg, z, draw_keys, keys_played, draw_aim, turn_table, pitch_table, rows=None, after_of=None):
    """the draw's order for one frame (the rollout). lg [N, all outputs] the hands' scores after every add of today (out_);
    z [N, 512] the memory the scores were read from. The callers' functions:
      draw_keys(lg)            -> the drawn forward/back, strafe, jump/crouch and walk [N, 4] (each a roll of its own, as today), and
                                  (version 2) the drawn weapon key [N]: (drawn4, key)
      keys_played(drawn4[, key]) -> the keys that will play [N, 4] (game/keys_will_play.py, on the seats' finger state); (version 2)
                                  and the weapon that will be in his hand [N]: (keys4, wpn)
      draw_aim(lg)             -> the turn and pitch steps [N], [N] (game/aim_dice.py: the lean)
    rows (version 2): every seat's nine weapon rows [N, 9, width] (game/weapon_rows.py); after_of(t_i, p_i, wpn) -> the trigger's facts
    after the turn [N, len(AFTER)] (version 2: game/weapon_rows.py after_turn on game_hand.shot_view_change).
    Returns (the final scores every output is drawn from and scored with, the 11 numbers, turn step, pitch step, the drawn keys, the
    weapon that played [N] or None, its row [N, width] or None, the facts after the turn or None)."""
    lg = part.with_keys(lg, z)
    wpn = row = None
    if part.reads_row:
        drawn4, key = draw_keys(lg)
        kp, wpn = keys_played(drawn4, key)
        wpn = torch.as_tensor(wpn, dtype=torch.long, device=z.device)
        row = rows[torch.arange(len(wpn), device=rows.device), wpn.to(rows.device)].to(z.device)
    else:
        drawn4 = draw_keys(lg)
        kp = keys_played(drawn4)
    p11 = eleven(kp).to(z.device)
    lg = part.with_aim(lg, z, p11, row, wpn)
    t_i, p_i = draw_aim(lg)
    after = after_of(t_i, p_i, wpn).to(z.device) if part.reads_row else None
    lg = part.with_fire(lg, z, p11, turn_table[t_i], pitch_table[p_i], row, wpn, after)
    return lg, p11, t_i, p_i, drawn4, wpn, row, after


def learn_scores(part, lg, z, p11, turn_i, pitch_i, turn_table, pitch_table, row=None, wpn=None, after=None):
    """the learner's scores from what was stored (the 11 numbers of the keys that played, the turn and pitch steps; version 2 the weapon
    that played [T, N], its row [T, N, width] and the trigger's facts after the turn [T, N, len(AFTER)]): the same three adds in the same
    order on the hands' recomputed scores lg [T, N, all] read from z [T, N, 512]"""
    lg = part.with_keys(lg, z)
    lg = part.with_aim(lg, z, p11, row, wpn)
    return part.with_fire(lg, z, p11, turn_table[turn_i.long()], pitch_table[pitch_i.long()], row, wpn, after)


def save(part):
    """what a save holds of the part: its shape (version 2: and the row's columns by name) and weights"""
    return dict(config=part.config(), state=part.state_dict())


def load(d):
    part = make(d["config"])
    part.load_state_dict(d["state"])
    return part


def make(cfg):
    """a part of the shape a save's config names (version 1 when it names none; version 3 with its own "v3" block)"""
    c = dict(cfg or {})
    return MoveAim(memory=c.get("memory", MEMORY), hidden=c.get("hidden", (64, 64, 32)), dims=c.get("dims", DIMS),
                   version=int(c.get("version", 1)), row=c.get("row"), after=c.get("after"), v3=c.get("v3"))
