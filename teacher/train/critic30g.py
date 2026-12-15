"""(3.0g G3; CLAUDE.md rule 11: "A critic that sees the whole truth exists only in training"; BUILD.md, "The owner's answers": "A critic that
sees the truth values a copy at its end"; the owner 12-13: "this would be 'the critic' or something like it") The critic that sees the
truth, of the trainer alone.

WHAT IT READS, for a seat on a frame: the simulator's truth of both seats of the match, by name: the truth columns of info["aux"] of his
own row and of his enemy's (AUX_OWN, AUX_FOE: places and the line between them, the enemy's stack, weapons, ammo and the weapon in his
hand as game/brain_truth_30f.py ships them, the same of his own read from the enemy's row, sight and aim either way, the races to the
mega and the red armour, the map), and game/critic_truth.py's rows of both seats (reload and switch clocks, alive, velocities, the frag
lead and the time left of the win judge, the items' clocks by kind). No belief of his, no label known only in hindsight (ctl_*, fo_*).
Each column scaled by hand (SCALE) and clipped to +-10.

WHAT IT LEARNS: the same returns as his value outputs, on the same frames (every learnt frame, real and copy, but a copy's given frame):
the usual pay's short return (his value v's target, ppo_prep30's ret) and the long value's two (v2's, ret2). Mean squared error, its own
optimiser (Adam), after the advantages of each update, on a share g30_critic_share of the update's learnt frames, minibatches of
g30_critic_batch; (3.0g H1) the matches whose number is a multiple of HOLD (both their seats: a duel's two returns mirror each other) are
never trained on: its error is read on their frames (held out).

ITS MARK (3.0g H1; BUILD.md "The second build", H1): it values nothing until it has passed its mark: the share of the short return's
variance it explains on the held-out matches after an update's lesson at least g30_critic_mark (0.60). Until then the copies' cuts are
valued by his own value outputs (ppo_prep30._g30_boot) and the credit terms and the worth lesson are not taught (ppo_prep30._g30_after_gae);
once passed it stays passed for the run (kept in critic30g.pt with the run-update it passed at).

WHAT READS IT: once past its mark, the value at each copy's end and at the real option's end of every credited moment (the options'
values, in place of his value output: credit30g), and the value at a copy's last frame's next frame in the advantages (ppo_prep30._gae: the
copy's end is a cut valued by this critic). It starts from zero outputs (its last layer zero).

It lives on ctx (ctx.CRITIC) and in the run folder (critic30g.pt, with its optimiser: a resume continues it); never in policy.pt, so
nothing that plays (the checks, the server, the league) ever loads it."""
import os

import torch
import torch.nn as nn

FILE = "critic30g.pt"
HOLD = 16                                                    # the matches (seat // 2) whose number is a multiple of this are held out
_W = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")
AUX_OWN = (("en_fwd", 1e-3), ("en_left", 1e-3), ("en_up", 1e-3), ("en_alive", 1.0), ("en_in_view", 1.0), ("mega_s", 1 / 30.0),
           ("red_s", 1 / 30.0), ("x", 1e-3), ("y", 1e-3), ("z", 1e-3), ("pitch", 1 / 90.0), ("eye_h", 1 / 64.0),
           ("en_vfwd", 1 / 320.0), ("en_vleft", 1 / 320.0), ("en_spd8", 1 / 320.0),
           ("race_me_mh", 1 / 30.0), ("race_en_mh", 1 / 30.0), ("race_me_ra", 1 / 30.0), ("race_en_ra", 1 / 30.0)) + tuple(
    ("en_has_" + w, 1.0) for w in _W) + tuple(("en_ammo_" + w, 1 / 100.0) for w in _W) + (
    ("en_hp", 1 / 100.0), ("en_armor", 1 / 100.0), ("me_lethal", 1 / 100.0), ("en_lethal", 1 / 100.0), ("en_shoot_me", 1.0),
    ("en_aims_me", 1.0), ("en_los", 1.0))
AUX_FOE = (("en_in_view", 1.0), ("x", 1e-3), ("y", 1e-3), ("z", 1e-3), ("en_vfwd", 1 / 320.0), ("en_vleft", 1 / 320.0),
           ("en_spd8", 1 / 320.0)) + tuple(("en_has_" + w, 1.0) for w in _W) + tuple(("en_ammo_" + w, 1 / 100.0) for w in _W) + (
    ("en_hp", 1 / 100.0), ("en_armor", 1 / 100.0), ("en_shoot_me", 1.0), ("en_aims_me", 1.0))
ONEHOT = (("en_weapon", 9), ("zone_map", 12))                # (his row's en_weapon: the enemy's weapon in hand; the enemy row's: his)
OUT = 3                                                      # the short return, the long value's two


def held_out(N):
    """bool [N]: the seats of the held-out matches (match = seat // 2; both seats of a match together)"""
    return ((torch.arange(N) // 2) % HOLD) == 0


class Critic(nn.Module):
    def __init__(self, n_in, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, OUT))
        nn.init.zeros_(self.net[-1].weight)                  # (zero outputs at the start)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class TruthCritic:
    """the critic, its optimiser and its readers (see the module's note)"""

    def __init__(self, aux_cols, truth_cols, a, dev):
        ix = {c: i for i, c in enumerate(aux_cols)}
        miss = [c for c, _ in AUX_OWN + AUX_FOE if c not in ix] + [c for c, _ in ONEHOT if c not in ix]
        if miss:
            raise ValueError("the critic reads truth columns the game's info['aux'] does not make: {}".format(miss))
        self.own = torch.as_tensor([ix[c] for c, _ in AUX_OWN], dtype=torch.long)
        self.own_s = torch.as_tensor([s for _, s in AUX_OWN], dtype=torch.float32)
        self.foe = torch.as_tensor([ix[c] for c, _ in AUX_FOE], dtype=torch.long)
        self.foe_s = torch.as_tensor([s for _, s in AUX_FOE], dtype=torch.float32)
        self.hot = [(ix[c], k) for c, k in ONEHOT]
        self.n_truth = len(truth_cols)
        self.n_in = len(AUX_OWN) + len(AUX_FOE) + 2 * sum(k for _, k in ONEHOT) + 2 * self.n_truth
        self.dev = dev
        self.mod = Critic(self.n_in).to(dev)
        self.opt = torch.optim.Adam(self.mod.parameters(), lr=float(a.g30_critic_lr))
        self.share, self.batch = float(a.g30_critic_share), int(a.g30_critic_batch)
        self.gen = torch.Generator().manual_seed(int(a.seed) + 50311)   # (its own: no stream of play or of the learner is drawn)
        self.updates = 0
        self.passed_at = None                                # (H1) the run-update its mark was passed at (None: not yet)

    # ---- its values
    def values(self, aux, truth, t, seat):
        """the critic's values [k, 3] (no gradient) at frames t [k] of seats seat [k] (aux [T + 1, N, A], truth [T + 1, N, E] on the host)"""
        if len(t) == 0:
            return torch.zeros(0, OUT, device=self.dev)
        t, seat = torch.as_tensor(t).long().cpu(), torch.as_tensor(seat).long().cpu()
        x = self._rows(aux, truth, t, seat)
        with torch.no_grad():
            return self.mod(x).float()

    def _rows(self, aux, truth, t, seat):
        a_s, a_f = aux[t, seat].float(), aux[t, seat ^ 1].float()
        tr_s, tr_f = truth[t, seat].float(), truth[t, seat ^ 1].float()
        parts = [a_s[:, self.own] * self.own_s, a_f[:, self.foe] * self.foe_s]
        for (c, k) in self.hot:
            for a_ in (a_s, a_f):
                v = a_[:, c].round().long()
                parts.append(torch.nn.functional.one_hot(v.clamp(0, k - 1), k).float() * ((v >= 0) & (v < k)).float()[:, None])
        parts += [tr_s, tr_f]
        return torch.cat(parts, -1).clamp(-10.0, 10.0).to(self.dev)

    # ---- its lesson
    def learn(self, aux, truth, ret, ret2, w):
        """one update's lesson: aux [T + 1, N, A], truth [T + 1, N, E] (host), ret [T, N], ret2 [T, N, 2], w [T, N] the frames it learns (1)
        -> readouts: frames trained, the loss before and after on the held-out seats' frames (mean squared error by output and the share of
        the returns' variance explained), on the trained frames, its minibatches"""
        T, N = ret.shape
        w = (w.detach().cpu() > 0)
        held = held_out(N)
        tr = w & ~held[None, :]
        ho = w & held[None, :]
        y = torch.cat([ret.detach().cpu()[..., None], ret2.detach().cpu()], -1).float()
        out = dict(held_before=self._err(aux, truth, y, ho))
        idx = torch.nonzero(tr.reshape(-1), as_tuple=True)[0]
        k = int(round(self.share * len(idx)))
        if k > 0:
            pick = idx[torch.randperm(len(idx), generator=self.gen)[:k]]
            loss_s, n_mb = 0.0, 0
            for c0 in range(0, k, self.batch):
                fl = pick[c0:c0 + self.batch]
                t_, s_ = fl // N, fl % N
                x = self._rows(aux, truth, t_, s_)
                yy = y[t_, s_].to(self.dev)
                loss = ((self.mod(x) - yy) ** 2).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                loss_s += float(loss)
                n_mb += 1
            out["train_loss"] = round(loss_s / max(n_mb, 1), 6)
            out["minibatches"] = n_mb
        out["frames"] = k
        out["held_after"] = self._err(aux, truth, y, ho)
        self.updates += 1
        return out

    def _err(self, aux, truth, y, m, most=200000):
        """mean squared error by output and the share of variance explained, on the frames m (at most `most` of them, the first)"""
        idx = torch.nonzero(m.reshape(-1), as_tuple=True)[0][:most]
        if not len(idx):
            return None
        N = m.shape[1]
        t_, s_ = idx // N, idx % N
        with torch.no_grad():
            p = torch.cat([self.mod(self._rows(aux, truth, t_[c:c + 65536], s_[c:c + 65536])).cpu()
                           for c in range(0, len(idx), 65536)])
        yy = y[t_, s_]
        mse = ((p - yy) ** 2).mean(0)
        var = yy.var(0).clamp(min=1e-12)
        return dict(frames=int(len(idx)), mse=[round(float(x), 6) for x in mse], explained=[round(float(1.0 - a / b), 4)
                                                                                           for a, b in zip(mse, var)])

    # ---- its mark (3.0g H1)
    def passed(self):
        return self.passed_at is not None

    def mark(self, rec, run_update, level):
        """after an update's lesson (rec: learn's readouts): passed once the short return's share explained on the held-out matches after
        the lesson is at least `level`; once passed, kept"""
        ha = (rec or {}).get("held_after")
        if self.passed_at is None and ha is not None and ha["explained"][0] >= float(level):
            self.passed_at = int(run_update)
        return self.passed()

    # ---- kept with the run (never in policy.pt)
    def save(self, folder):
        p = os.path.join(folder, FILE)
        torch.save(dict(model=self.mod.state_dict(), opt=self.opt.state_dict(), updates=self.updates, n_in=self.n_in,
                        passed_at=self.passed_at), p + ".tmp")
        os.replace(p + ".tmp", p)

    def load(self, folder):
        p = os.path.join(folder, FILE)
        if not os.path.isfile(p):
            return False
        d = torch.load(p, map_location=self.dev, weights_only=False)
        if int(d["n_in"]) != self.n_in:
            raise ValueError("the run folder's critic reads {} numbers, this one {}".format(d["n_in"], self.n_in))
        self.mod.load_state_dict(d["model"])
        self.opt.load_state_dict(d["opt"])
        self.updates = int(d["updates"])
        self.passed_at = d["passed_at"]
        return True


def setup(ctx):
    """ctx.CRITIC: the critic where copies play (ctx.G30), loaded from the run folder if saved there; None otherwise"""
    ctx.CRITIC = None
    if getattr(ctx, "G30", None) is None:
        return None
    import critic_truth as CT                                # (game/ on the path: the trainer imports game30 first)
    C = TruthCritic(tuple(ctx.E_.AUX_COLS), CT.COLUMNS, ctx.a, ctx.dev)
    if C.load(ctx.out):
        print("3.0g critic: loaded from {} ({} updates)".format(os.path.join(ctx.out, FILE), C.updates), flush=True)
    else:
        print("3.0g critic: new ({} inputs, zero outputs)".format(C.n_in), flush=True)
    ctx.CRITIC = C
    return C
