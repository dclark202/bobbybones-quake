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

The order inside a frame (the draw) and the learner's recomputation of the same scores from what was stored are `play_scores` and
`learn_scores` below: the learner's scores are the played ones when it is given the same z, the keys that played and the steps
drawn."""
import torch
from torch import nn

MEMORY = 512
DIMS = (3, 3, 3, 61, 35, 2)                                  # forward/back, strafe, jump/crouch, turn, pitch, fire: the hands' first six outputs
N_PLAYED = 11
N_STEP = 4                                                   # turn and pitch, each as degrees / 10 and tanh(degrees / 5)
FIRE_ON = 1                                                  # the fire output's value the fire head adds to ("fire")
WEIGHT = 0.01
SEED = 3004                                                  # the hidden layers' own stream (made without a draw from the caller's)


def _head(n_in, hid, n_out):
    h = nn.Sequential(nn.Linear(n_in, hid), nn.Tanh(), nn.Linear(hid, n_out))
    nn.init.zeros_(h[2].weight)
    nn.init.zeros_(h[2].bias)
    return h


class MoveAim(nn.Module):
    """the part: keys, aim and fire heads (see the module's note)"""

    def __init__(self, memory=MEMORY, hidden=(64, 64, 32), dims=DIMS, seed=SEED):
        super().__init__()
        self.memory, self.hidden, self.dims = int(memory), tuple(int(h) for h in hidden), tuple(int(d) for d in dims)
        with torch.random.fork_rng(devices=[]):              # (the caller's random stream after it is the one without the part)
            torch.manual_seed(int(seed))
            self.keys = _head(self.memory, self.hidden[0], sum(self.dims[:3]))
            self.aim = _head(self.memory + N_PLAYED, self.hidden[1], self.dims[3] + self.dims[4])
            self.fire = _head(self.memory + N_PLAYED + N_STEP, self.hidden[2], 1)
        off = [0]
        for d in self.dims:
            off.append(off[-1] + d)
        self.off = tuple(off)                                # where each of the six outputs' scores begin in the hands' scores

    def config(self):
        return dict(memory=self.memory, hidden=list(self.hidden), dims=list(self.dims))

    # ---------------------------------------------------------------- what each head adds
    def keys_add(self, z):
        """[..., 9]: added to forward/back, strafe, jump/crouch"""
        return self.keys(z)

    def aim_add(self, z, played11):
        """[..., 96]: added to turn (61) and pitch (35)"""
        return self.aim(torch.cat([z, played11.to(z.dtype)], -1))

    def fire_add(self, z, played11, turn_deg, pitch_deg):
        """[..., 1]: added to the fire score"""
        st = step_numbers(turn_deg, pitch_deg).to(z.dtype)
        return self.fire(torch.cat([z, played11.to(z.dtype), st], -1))

    # ---------------------------------------------------------------- placed on the hands' scores
    def with_keys(self, lg, z):
        ad = self.keys_add(z).to(lg.dtype)
        return torch.cat([lg[..., :self.off[3]] + ad, lg[..., self.off[3]:]], -1)

    def with_aim(self, lg, z, played11):
        ad = self.aim_add(z, played11).to(lg.dtype)
        return torch.cat([lg[..., :self.off[3]], lg[..., self.off[3]:self.off[5]] + ad, lg[..., self.off[5]:]], -1)

    def with_fire(self, lg, z, played11, turn_deg, pitch_deg):
        ad = self.fire_add(z, played11, turn_deg, pitch_deg).to(lg.dtype)
        i = self.off[5] + FIRE_ON
        return torch.cat([lg[..., :i], lg[..., i:i + 1] + ad, lg[..., i + 1:]], -1)

    # ---------------------------------------------------------------- the cost on its size
    def size_cost(self, z, played11, turn_deg, pitch_deg, weight=WEIGHT, mask=None):
        """weight x (mean of the keys' add squared + the aim's + fire's), each the mean over its numbers and the frames (mask: the
        frames counted, [...]); z detached, so the cost moves the part's weights and nothing else"""
        z = z.detach()
        adds = (self.keys_add(z), self.aim_add(z, played11.detach()), self.fire_add(z, played11.detach(), turn_deg.detach(), pitch_deg.detach()))
        if mask is None:
            return weight * sum((ad * ad).mean() for ad in adds)
        m = mask.to(z.dtype)[..., None]
        den = m.sum().clamp(min=1.0)
        return weight * sum(((ad * ad) * m).sum() / (den * ad.shape[-1]) for ad in adds)

    def sizes(self, z, played11, turn_deg, pitch_deg):
        """(a readout) the root mean square of each head's add: keys, aim, fire"""
        with torch.no_grad():
            adds = (self.keys_add(z), self.aim_add(z, played11), self.fire_add(z, played11, turn_deg, pitch_deg))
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
def play_scores(part, lg, z, draw_keys, keys_played, draw_aim, turn_table, pitch_table):
    """the draw's order for one frame (the rollout). lg [N, all outputs] the hands' scores after every add of today (out_);
    z [N, 512] the memory the scores were read from. The callers' functions:
      draw_keys(lg)            -> the drawn forward/back, strafe, jump/crouch and walk [N, 4] (each a roll of its own, as today)
      keys_played(drawn4)      -> the keys that will play [N, 4] (game/keys_will_play.py, on the seats' finger state)
      draw_aim(lg)             -> the turn and pitch steps [N], [N] (game/aim_dice.py: the lean)
    Returns (the final scores every output is drawn from and scored with, the 11 numbers, turn step, pitch step, the drawn keys)."""
    lg = part.with_keys(lg, z)
    drawn4 = draw_keys(lg)
    p11 = eleven(keys_played(drawn4)).to(z.device)
    lg = part.with_aim(lg, z, p11)
    t_i, p_i = draw_aim(lg)
    lg = part.with_fire(lg, z, p11, turn_table[t_i], pitch_table[p_i])
    return lg, p11, t_i, p_i, drawn4


def learn_scores(part, lg, z, p11, turn_i, pitch_i, turn_table, pitch_table):
    """the learner's scores from what was stored (the 11 numbers of the keys that played, the turn and pitch steps): the same three
    adds in the same order on the hands' recomputed scores lg [T, N, all] read from z [T, N, 512]"""
    lg = part.with_keys(lg, z)
    lg = part.with_aim(lg, z, p11)
    return part.with_fire(lg, z, p11, turn_table[turn_i.long()], pitch_table[pitch_i.long()])


def save(part):
    """what a save holds of the part: its shape and weights"""
    return dict(config=part.config(), state=part.state_dict())


def load(d):
    part = MoveAim(memory=d["config"]["memory"], hidden=d["config"]["hidden"], dims=d["config"]["dims"])
    part.load_state_dict(d["state"])
    return part

