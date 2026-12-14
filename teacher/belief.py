"""(qlbot2 teacher/) Copied from the first repository's sim/belief.py at 47f2017 (3.0c's code) for the torch network of 3.0c (teacher/torch_policy.py; proof 6a), as it was but for two cuts (W-073): the brain fade (v0.6.1b, a "fade" entry in the layout; no save 3.0d plays holds one with g above 0, teacher/train/save30.py check_config refuses it) and tick_frames (no caller). Its own notes follow."""
"""v0.4.0 stage A: his belief of the enemy in a memory of its own (the owner, 2026-10-22: "these two need to be separate
networks"). A small network beside the policy that tracks the enemy; v0.3.11's readout (sim/track.py) reads its state in
place of the policy's memory. Nothing of the policy reads it yet: the policy answers exactly as without it.

What it is (the trainer's --belief H, --belief-every K)
  inp   Linear(the policy's normalised inputs -> H) + tanh, frame by frame. It reads the same flat normalised input vector the
        policy's encoder reads (the trainer's norm(obs): (obs - mean) / sd clipped to +-10, before the encoder and the
        attention part; at half precision where the trainer stores its inputs so, --obs-half), with its own weights: nothing of
        the policy (encoder, attention part, GRU) is shared or reached by its gradient.
  gru   GRUCell(2H -> H), stepped once every K frames (a tick: frame t of a rollout with (t + 1) % K == 0; K = 8 is 0.2 s, the
        clock of the strategy head to come). At a tick it reads the summary of the frames since the last tick:
        concat(mean of inp's outputs, max of inp's outputs). The max keeps a single frame's event (a sound, a glimpse): a
        one-frame spike reaches the tick's input at full size, not divided by K.
  Between ticks the state is held. A reset (the trainer's `done`, the same flag that clears the policy's memory: a game's or
  a round's start or end; a death only in movement and jump runs, never in a game: corrected 2026-12-05) clears the state and the frames gathered since the last tick, after the frame it comes on: the next tick sums only
  the frames after the reset (always at least one: the tick's own frame).

Its state is carried as the policy's memory is: stepped online in the rollout (State, one call a frame for every seat at
once), kept at each rollout's start (the rollouts are whole ticks long, so a rollout starts with nothing gathered), and run
again over the whole rollout in the learning step (seq) from that kept state, under the gradient.

Numpy-free at the top level: torch is imported inside the functions (simulator workers must not import torch).
"""
VERSION = 1
SPIKE_FLOOR = -2.0                # the running max's start: below anything tanh gives (a tick always has at least one frame)


def layout(obs_dim, hid=256, every=8):
    """the checkpoint's "belief" entry"""
    return dict(version=VERSION, obs_dim=int(obs_dim), hid=int(hid), every=int(every), summary="mean+max", reads="obs_norm")


# (3.0f S4b; BUILD.md ANSWERS 15, Gemini's remainder of F-08) THE SHOT COUNT: the enemy's shots he perceived, by weapon, counted over each
# tick's frames (the game's fr_shot [seats, 9], game/fair_records.py: a shot seen or heard, as old as his reaction time), divided by
# SHOTS_PER, read by a layer of its own (shots: Linear(9 -> 2 hid), at zero) whose output is added to the tick's summary (the GRU's input).
# The mean and max of 8 frames keep that a shot came, not how many: rapid lightning (20 a second) and machine-gun fire (10) need the count
# for the ammo belief. At zero weights the summary gets exactly zero added: the brain answers as without it, to the bit. A layout holds it
# by its entry "shots" (the count's width, 9); a save without it has none.
SHOTS_W = 9
SHOTS_PER = 4.0                                              # (a tick's 8 frames hold at most 4 lightning shots: the count / 4)


def layout30f(L):
    """a belief layout with the shot count (its "shots" entry)"""
    return dict(L, shots=SHOTS_W, shots_per=SHOTS_PER)


def describe(L):
    return "belief (v0.4.0 A): its own memory of {} beside the policy's; reads the {} normalised inputs ({} -> {}, tanh), a tick every {} " \
           "frames ({:.2f} s) on the mean and max of the frames since the last ({} -> GRU {})".format(
               L["hid"], L["obs_dim"], L["obs_dim"], L["hid"], L["every"], L["every"] * 0.025, 2 * L["hid"], L["hid"])


def make_module(L, seed=4040):
    """the part: inp (Linear obs_dim -> hid), gru (GRUCell 2 hid -> hid), PyTorch's own start; made from a random stream of
    its own (the global stream after it is the one without)"""
    import torch
    import torch.nn as nn

    class Belief(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(int(L["obs_dim"]), int(L["hid"]))
            self.gru = nn.GRUCell(2 * int(L["hid"]), int(L["hid"]))
            if L.get("shots"):                               # (3.0f S4b) the shot count's layer, at zero (made after the draws above)
                self.shots = nn.Linear(int(L["shots"]), 2 * int(L["hid"]))
                zero_shots(self)
                self.shots_per = float(L.get("shots_per", SHOTS_PER))

        def enc(self, x):
            x = x[..., :self.inp.in_features]                # (b1.2c) the brain reads the inputs it was made with; later ones are the hands'
            return torch.tanh(self.inp(x))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return Belief()


def zero_shots(mod):
    """(3.0f S4b) the shot count's layer at zero (what a file without it loads as)"""
    import torch
    with torch.no_grad():
        mod.shots.weight.zero_()
        mod.shots.bias.zero_()


def has_shots(mod):
    return hasattr(mod, "shots")


def _need_shots(mod, shots):
    if has_shots(mod) and shots is None:
        raise ValueError("the brain reads the enemy's shots by weapon (its layout's 'shots'): the game's fr_shot must be given")


class State:
    """the live state of n seats (the trainer's rollout): s the belief, and the frames gathered since the last tick"""

    def __init__(self, n, L, dev):
        import torch
        H = int(L["hid"])
        self.K = int(L["every"])
        self.s = torch.zeros(n, H, device=dev)
        self.sum = torch.zeros(n, H, device=dev)
        self.mx = torch.full((n, H), SPIKE_FLOOR, device=dev)
        self.cnt = torch.zeros(n, device=dev)
        self.shc = torch.zeros(n, SHOTS_W, device=dev)          # (3.0f S4b) the enemy's shots perceived since the last tick, by weapon

    def frame(self, mod, x, tick, shots=None):
        """one frame for every seat: x [n, obs_dim] the normalised inputs the policy read; tick: step the GRU (after this
        frame is gathered); (3.0f S4b) shots [n, 9] the game's fr_shot of this frame (needed where the brain has the shot count).
        -> True if it ticked"""
        import torch
        _need_shots(mod, shots)
        u = mod.enc(x)
        self.sum = self.sum + u
        self.mx = torch.maximum(self.mx, u)
        self.cnt = self.cnt + 1.0
        if shots is not None and has_shots(mod):
            self.shc = self.shc + torch.as_tensor(shots, dtype=torch.float32, device=self.shc.device)
        if tick:
            e = torch.cat([self.sum / self.cnt[:, None], self.mx], 1)
            if has_shots(mod):
                e = e + mod.shots(self.shc / mod.shots_per)
            self.s = mod.gru(e, self.s)
            self.sum = torch.zeros_like(self.sum)
            self.mx = torch.full_like(self.mx, SPIKE_FLOOR)
            self.cnt = torch.zeros_like(self.cnt)
            self.shc = torch.zeros_like(self.shc)
        return tick

    def reset(self, d):
        """after a frame: d [n] 1 where the policy's memory is cleared (done)"""
        import torch
        k = 1.0 - d
        self.s = self.s * k[:, None]
        self.sum = self.sum * k[:, None]
        self.cnt = self.cnt * k
        self.shc = self.shc * k[:, None]
        self.mx = torch.where(d[:, None] > 0.5, torch.full_like(self.mx, SPIKE_FLOOR), self.mx)


def shot_counts(shots, done, K):
    """(3.0f S4b) the ticks' shot counts over a rollout: shots [T, B, 9] the game's fr_shot, done [T, B] -> [T/K, B, 9]: the frames that
    count toward a tick as summaries() counts them (after the last reset before it), summed"""
    import torch
    T, B, _ = shots.shape
    W = T // K
    d = (done.detach() > 0.5).float().view(W, K, B)
    dk = torch.cat([d[:, :K - 1], torch.zeros_like(d[:, :1])], 1)
    c = torch.flip(torch.cumsum(torch.flip(dk, [1]), 1), [1])
    ok = (c < 0.5).float()[..., None]
    return (shots.float().view(W, K, B, -1) * ok).sum(1)


def _part_of(restart, u, K):
    """(3.0g G3) the restarts' stored part-gathered ticks as summaries() adds them: (window [k], b [k], sum, mx, cnt) or None"""
    if restart is None or not len(restart["t"]):
        return None
    dev = u.device
    return ((restart["t"].long() // K).to(dev), restart["b"].long().to(dev), restart["sum"].to(dev, u.dtype),
            restart["mx"].to(dev, u.dtype), restart["cnt"].to(dev, u.dtype))


def summaries(u, done, K, part=None):
    """the ticks' inputs over a rollout: u [T, B, H] inp's outputs, done [T, B] -> (inputs [T/K, B, 2H], reset [T/K, B]):
    a frame counts toward its tick (the window's last frame) if no reset comes between it and the tick (a reset on the tick's
    own frame comes after the tick); reset[k] = 1 where the state is cleared between tick k - 1 and tick k (a reset on a frame
    from tick k - 1's on, before tick k's; for k = 0 from the rollout's first frame: the frame before is the rollout before's,
    whose reset the kept state has had)"""
    import torch
    T, B, H = u.shape
    assert T % K == 0, "a rollout of {} frames is not whole ticks of {}".format(T, K)
    W = T // K
    d = (done.detach() > 0.5).float().view(W, K, B)
    # c[j] = resets on frames j .. K-2 of the window (frame K-1 is the tick's own): a frame counts if c[j] == 0
    dk = torch.cat([d[:, :K - 1], torch.zeros_like(d[:, :1])], 1)
    c = torch.flip(torch.cumsum(torch.flip(dk, [1]), 1), [1])
    ok = (c < 0.5)                                                  # [W, K, B]
    uw = u.view(W, K, B, H)
    okf = ok.float()[..., None]
    if part is None:
        mean = (uw * okf).sum(1) / okf.sum(1)
        mx = torch.where(ok[..., None], uw, torch.full_like(uw, SPIKE_FLOOR)).max(1).values
    else:                                                           # (3.0g G3) a copy's start: its source's part-gathered tick added
        k_, b_, ps_, pm_, pc_ = part
        tot = (uw * okf).sum(1)
        cnt = okf.sum(1)
        mx = torch.where(ok[..., None], uw, torch.full_like(uw, SPIKE_FLOOR)).max(1).values
        tot = tot.index_put((k_, b_), ps_, accumulate=True)
        cnt = cnt.index_put((k_, b_), pc_[:, None], accumulate=True)
        mx = mx.index_put((k_, b_), torch.maximum(mx[k_, b_], pm_))
        mean = tot / cnt
    rst = tick_resets(done, K)[0]
    return torch.cat([mean, mx], -1), rst


def tick_resets(done, K):
    """done [T, B] (on any device) -> (rst [T/K, B]: 1 where the state is cleared before tick k, a reset on frames kK - 1 ..
    kK + K - 2; dn [T/K, B]: the same as the trainer's gru_seq reads its done flags, dn[k] = rst[k + 1], the last 0)"""
    import torch
    T, B = done.shape
    W = T // K
    dp = torch.cat([torch.zeros_like(done[:1]), done[:-1]], 0).detach()     # dp[t] = done[t - 1]
    rst = (dp.reshape(W, K, B) > 0.5).any(1).float()
    return rst, torch.cat([rst[1:], torch.zeros_like(rst[:1])], 0)


def seq(mod, x, done, s0, K, gru_fn=None, shots=None, restart=None):
    """the belief over a rollout's whole sequences, under the gradient: x [T, B, obs_dim] the normalised inputs, done [T, B],
    s0 [B, H] the state kept at the rollout's start -> the state after each tick [T/K, B, H] (the same numbers as State
    frame by frame). gru_fn: the trainer's gru_seq (the library's GRU, cut at the resets), else a loop over the ticks.
    (3.0f S4b) shots [T, B, 9]: the game's fr_shot of each frame (needed where the brain has the shot count). A rollout starts on a
    tick's first frame, so nothing is counted from the rollout before.
    restart (3.0g G3): None, or dict(t [k], b [k], s, sum, mx, cnt, shc [k, ...]): player b's state restarted on frame t (a copy's start,
    after a reset on the frame before) from the State rows its source held there (the belief and the part-gathered tick): that window's
    tick reads the stored part with the frames from t on (sum and count added, the largest of the two, the shots added) and starts from
    the stored belief. Needs gru_fn taking restart= (the trainer's gru_seq)"""
    import torch
    _need_shots(mod, shots)
    u = mod.enc(x)
    inp, rst = summaries(u, done, K, part=_part_of(restart, u, K))
    sc = shot_counts(shots, done, K) if has_shots(mod) else None
    if sc is not None and restart is not None and len(restart["t"]):
        sc = sc.clone()
        k_, b_ = (restart["t"].long() // K).to(sc.device), restart["b"].long().to(sc.device)
        sc[k_, b_] = sc[k_, b_] + restart["shc"].to(sc.device, sc.dtype)
    if sc is not None:
        inp = inp + mod.shots(sc / mod.shots_per)
    W = inp.shape[0]
    h0 = s0 * (1.0 - rst[0])[:, None]
    rs_tick = None
    if restart is not None and len(restart["t"]):
        if gru_fn is None:
            raise ValueError("the brain's restarts at a copy's start need the trainer's gru_seq (gru_fn)")
        rs_tick = ((restart["t"].long() // K), restart["b"].long(), restart["s"])
    if gru_fn is not None:                                          # gru_seq: h_k = cell(e_k, h_{k-1} * (1 - dn_{k-1})), dn_k = rst_{k+1}
        dn = torch.cat([rst[1:], torch.zeros_like(rst[:1])], 0)
        if rs_tick is not None:
            return gru_fn(mod.gru, inp.contiguous(), h0.contiguous(), dn, restart=rs_tick)
        return gru_fn(mod.gru, inp.contiguous(), h0.contiguous(), dn)
    import torch
    out, s = [], h0
    for k in range(W):
        if k > 0:
            s = s * (1.0 - rst[k])[:, None]
        s = mod.gru(inp[k], s)
        out.append(s)
    return torch.stack(out)


