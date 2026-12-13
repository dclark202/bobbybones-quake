"""2.2a (docs/runs/2.2/DESIGN.md "Three jobs, three learners"; the owner, 2026-11-16 evening: "the tracker is basically a build on to the brain"):
THE TRACKER. What is true now, and how things will go as he is playing. Plain feed-forward readouts on the brain, no memory of its own (the
brain's memory already holds what happened), its own Adam, no pay, nothing of the policy reads it: only the "desc" outlooks read its outputs,
as numbers (sim/desc22.py). Inside the strategy head (head2.trk.*) so every reader of a network file has it.

What it reads (numbers only, never a gradient back): the brain's state (256, as played: a stored number) and the columns of his own state that
the head reads (head2's obs_cols: his health, armor, weapons, ammunition, item timers, clock and score) and the counters below, by NAME from the
network's input list (each an input he already has, as perceived; none new). NOT the hands' memory. The inputs are rounded to half precision at
their one source (inp()/np_inp()): played and learnt alike.

Its outputs (OUTS, in this order; logits for the binary ones, the stack quantiles in hundreds of points):
  ctl_two ctl_one ctl_mh ctl_ra  "in control": sim/control.py's four chances, the same labels (CONTROL_TRUTH, 90 s late)
  fo_win fo_lose                 a fight now: he (the enemy) dies first / I die first (sim/fightodds.py's labels: FIGHT_TRUTH=1, 5 s late)
  idie5 idie10 hedie5 hedie10    I die within 5 / 10 s; he dies within 5 / 10 s (hindsight, from the rollout; a round's end cuts the window)
  con2 con5                      contact (the enemy in view) within 2 / 5 s (cut also by his own death)
  enh_q10 enh_q50 enh_q90        the enemy's health now: the 0.1, 0.5, 0.9 quantiles (pinball loss against the truth at that moment)
  ena_q10 ena_q50 ena_q90        ... and his armor
The yardstick of the stack: the simulator's rule-made estimate (EN_STACK's es_h, es_a, which make the "believed stack" inputs) against the
same truth. The existing readouts ("control" belief and both) keep learning beside it.

Scored BEFORE it learns from a row (prequential): Brier skill against the best constant and AUC for the binary outputs; pinball loss, the
middle's error, the rule's error, the share of truths inside low..high, the range's width by seconds since he last saw the enemy. All
moments, and split by in control / out of control by the TRUTH of "in control" (its next-two-spawns label above / below a half), which
arrives 90 s after the row: the split of a near row's scores is counted when its control label comes in (a queue of scored rows).

Numpy at the top level (the game server imports this file); torch inside the torch functions.

Copied for the teacher (qlbot2 teacher/). Cut W-073 (no caller here; the trainer and the checks read the torch tracker): the numpy
trunk and readouts (np_inp, np_params, np_trunk, np_pass_params, np_readable) and the unread constants FO, NEAR_B, WIN_F, EXTRA,
PASS_TARGETS, PASS_HID."""

import numpy as np
NB = 12                                                       # the binary outputs: the first twelve


# ---- the torch part (proof 6a), copied from the first repository's sim/tracker.py at 47f2017: make_module (88-126)


def make_module(L):
    """Linear -> ReLU -> Linear -> ReLU -> the outputs; its last layer at zero (every chance 0.5, every quantile 0), from a random stream of
    its own (the global one untouched)"""
    import torch
    import torch.nn as nn
    assert int(L.get("version", 0)) == VERSION, "tracker: layout version {} expected".format(VERSION)

    class Tracker(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                self.l1 = nn.Linear(int(L["width"]), int(L["hid"]))
                self.l2 = nn.Linear(int(L["hid"]), int(L["hid"]))
                self.l3 = nn.Linear(int(L["hid"]), len(OUTS))
            with torch.no_grad():
                self.l3.weight.zero_()
                self.l3.bias.zero_()
            if L.get("x30f"):                                # (3.0f S4b) the new readouts: a last layer of their own on the trunk, at zero
                with torch.random.fork_rng(devices=[]):
                    self.x30f = nn.Linear(int(L["hid"]), len(OUTS30F))
                zero_x30f(self)
            if L.get("pass"):                                # (2.2a) THE PASS ODDS: one scorer for every place (the trunk's state + the place's numbers ->
                P_ = L["pass"]                               # 3 logits), from a random stream of its own, its last layer at zero with the measured
                with torch.random.fork_rng(devices=[]):      # base rates as its bias
                    torch.manual_seed(SEED + 5)
                    self.p1 = nn.Linear(int(L["hid"]) + int(P_["n_in"]), int(P_["hid"]))
                    self.p2 = nn.Linear(int(P_["hid"]), len(P_["horiz"]))
                with torch.no_grad():
                    self.p2.weight.zero_()
                    self.p2.bias.copy_(torch.tensor([math.log(p_ / (1.0 - p_)) for p_ in P_["prior"]]))

        def trunk(self, x):
            return torch.relu(self.l2(torch.relu(self.l1(x.float()))))

        def forward(self, x):
            return self.l3(self.trunk(x))

        def both(self, x):
            """(3.0f S4b) the 18 outputs as forward() makes them and the new readouts' (x30f) from the same trunk"""
            h = self.trunk(x)
            return self.l3(h), self.x30f(h)

        def pass_logits(self, h, g):
            """h [B, hid] the trunk's state, g [B, R, n_in] the places' numbers -> [B, R, 3] logits"""
            hh = h[:, None, :].expand(-1, g.shape[1], -1)
            return self.p2(torch.relu(self.p1(torch.cat([hh, g.float()], -1))))
    return Tracker()

# (the torch part's constants, copied from sim/tracker.py lines 32-60 at 47f2017; NB as above)
VERSION = 1
SEED = 2201
OUTS = ("ctl_two", "ctl_one", "ctl_mh", "ctl_ra", "fo_win", "fo_lose", "idie5", "idie10", "hedie5", "hedie10", "con2", "con5",
        "enh_q10", "enh_q50", "enh_q90", "ena_q10", "ena_q50", "ena_q90")
QS = (0.1, 0.5, 0.9)
CTL = slice(0, 4)
ENH = slice(12, 15)
ENA = slice(15, 18)
# the counters he has, by name (group | input), beside the head's own columns: what he saw and heard of the enemy, what he dealt him since
# his last respawn, the items he saw or heard him take, how long ago the enemy last died as he knows it, his own respawn
PASS_HORIZ = (1.0, 2.0, 4.0)                                  # (2.2a, the owner's go of 11-16: the odds the enemy passes each target's place)
PASS_FR = tuple(int(round(h_ / 0.025)) for h_ in PASS_HORIZ)
PASS_R_XY, PASS_R_Z = 192.0, 128.0                            # ("passes": sim/passodds.py's rule, within this across and up or down)
SEEN_BINS = (1.0, 3.0, 10.0)                                  # (the range's width by seconds since he last saw or heard the enemy)
O22 = ("hp", "armor", "es_h", "es_a", "seen_t", "reach", "win_b", "win_it")   # (the simulators' per-seat numbers after each step: sim/train_duel_rnn.py)

import math                                                  # noqa: E402 (make_module's pass-odds prior)


# ---- The trainer's part (W-045, the trainer of 3.0c carried): copied from the first repository's sim/tracker.py at 3.0c (47f2017), the
# definitions teacher/train/trainer30.py executes for 3.0c's network (measured: the two-update proof's coverage) that the teacher's copy
# above did not carry, with the names they read. Copied, not changed.


def inp(L, brain, obs):
    """the tracker's input [B, width] (torch): the brain's state and his normalised inputs' columns, rounded to half precision (its one source)"""
    import torch
    c_ = torch.as_tensor(L["obs_cols"], dtype=torch.long, device=obs.device)
    return torch.cat([brain.float(), obs.float()[:, c_]], 1).half().float()


def readable(o):
    """the outputs as numbers (torch): the twelve chances (sigmoid), the six quantiles as they are -> [B, 18]"""
    import torch
    return torch.cat([torch.sigmoid(o[:, :NB].float()), o[:, NB:].float()], 1)


def pass_labels_rows(ew, dn, ev, on, rows_t, rows_i, pts, T, chunk=4096):
    """(2.2a) sim/passodds.py's labels for rows: the enemy's place on the map every frame ew [T + 1, N, 3], dn [T, N] his round's resets, ev
    [T + 1, N] a frag or fragged, on [T + 1, N] his truth there; rows (rows_t, rows_i) with the places pts [R, P, 3] -> (y [R, P, 3]: the enemy
    within PASS_R_XY across and PASS_R_Z up or down of the place at the reading's frame or within 1, 2, 4 s; m [R, 3]: the questions that count:
    his truth at the reading and over the window, no reset, frag or fragged in it, the window inside the rollout)"""
    import torch
    dev = ew.device
    cd = torch.cat([torch.zeros_like(dn[:1].float()), torch.cumsum((dn > 0.5).float(), 0)], 0)
    ce = torch.cat([torch.zeros_like(ev[:1].float()), torch.cumsum((ev > 0.5).float(), 0)], 0)
    oncum = torch.cat([torch.zeros_like(on[:1].float()), torch.cumsum((~on).float(), 0)], 0)
    R, Pn = pts.shape[0], pts.shape[1]
    y = torch.zeros(R, Pn, len(PASS_FR), device=dev)
    m = torch.zeros(R, len(PASS_FR), device=dev)
    W = max(PASS_FR)
    off = torch.arange(W + 1, device=dev)
    for c0 in range(0, R, chunk):
        t_, i_, p_ = rows_t[c0:c0 + chunk].long(), rows_i[c0:c0 + chunk].long(), pts[c0:c0 + chunk].float()
        ff = (t_[:, None] + off[None]).clamp(max=T)                          # [r, W + 1] frames t .. t + W
        e_ = ew[ff, i_[:, None]]                                             # [r, W + 1, 3]
        hit = ((torch.linalg.norm(e_[:, :, None, :2] - p_[:, None, :, :2], dim=-1) < PASS_R_XY)
               & ((e_[:, :, None, 2] - p_[:, None, :, 2]).abs() < PASS_R_Z))  # [r, W + 1, P]
        for h_, d_ in enumerate(PASS_FR):
            y[c0:c0 + chunk, :, h_] = hit[:, :d_ + 1].any(1).float()
            t2 = (t_ + d_).clamp(max=T)
            clean = ((cd[t2, i_] - cd[t_, i_]) < 0.5) & ((ce[(t2 + 1).clamp(max=T + 1), i_] - ce[t_ + 1, i_]) < 0.5) & \
                ((oncum[(t2 + 1).clamp(max=T + 1), i_] - oncum[t_, i_]) < 0.5)
            m[c0:c0 + chunk, h_] = (clean & on[t_, i_] & (t_ + d_ <= T)).float()
    return y, m


def enemy_world(aux, C):
    """the enemy's place on the map every frame [T + 1, N, 3] from the simulator's truth (his place, facing, the enemy relative): passodds'"""
    import torch
    aux = aux.float()
    yaw = torch.deg2rad(aux[..., C["yaw"]])
    me = aux[..., [C["x"], C["y"], C["z"]]]
    rel = aux[..., [C["en_fwd"], C["en_left"], C["en_up"]]]
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([me[..., 0] + c * rel[..., 0] - s * rel[..., 1], me[..., 1] + s * rel[..., 0] + c * rel[..., 1], me[..., 2] + rel[..., 2]], -1)


class PassAcc:
    """(2.2a) the pass odds' scores before the lesson: per horizon and split (all; the enemy in view / out of view; in control / out by his
    own readout), the Brier against the best constant and the AUC"""

    SPLITS = ("all", "in_view", "out_view", "in_ctl", "out_ctl")

    def __init__(self):
        self.d = {s_: [dict(P=[], Y=[]) for _ in PASS_HORIZ] for s_ in self.SPLITS}

    def add(self, split, P, Y, cap=400000):
        P, Y = np.asarray(P, np.float32), np.asarray(Y, np.float32)
        for h_ in range(len(PASS_HORIZ)):
            if sum(len(x_) for x_ in self.d[split][h_]["P"]) < cap:
                self.d[split][h_]["P"].append(P[:, h_])
                self.d[split][h_]["Y"].append(Y[:, h_])

    def add_h(self, split, h_, P, Y, cap=400000):
        """one horizon's scores: at most `cap` a split and horizon (the arrays and the AUC's sort stay bounded)"""
        have_ = sum(len(x_) for x_ in self.d[split][h_]["P"])
        if have_ >= cap:
            return
        k_ = cap - have_
        self.d[split][h_]["P"].append(np.asarray(P, np.float32)[:k_])
        self.d[split][h_]["Y"].append(np.asarray(Y, np.float32)[:k_])

    def record(self):
        from teacher.control import auc as auc_
        out = {}
        for s_ in self.SPLITS:
            r_ = {}
            for h_, hz_ in enumerate(PASS_HORIZ):
                P_ = np.concatenate(self.d[s_][h_]["P"]) if self.d[s_][h_]["P"] else np.zeros(0)
                Y_ = np.concatenate(self.d[s_][h_]["Y"]) if self.d[s_][h_]["Y"] else np.zeros(0)
                if len(Y_) < 2:
                    r_["{:g}s".format(hz_)] = dict(n=int(len(Y_)))
                    continue
                br_ = float(((P_ - Y_) ** 2).mean())
                bc_ = float(Y_.var())
                au_ = auc_(P_, Y_)
                r_["{:g}s".format(hz_)] = dict(n=int(len(Y_)), rate=round(float(Y_.mean()), 4), brier=round(br_, 5), brier_const=round(bc_, 5),
                                               skill=round(1.0 - br_ / bc_, 4) if bc_ > 0 else None, auc=None if math.isnan(au_) else round(float(au_), 4))
            out[s_] = r_
        return out


class History:
    """per global frame and seat, what the near labels are made of (on the host, a ring of frames): his death in the step of that frame, the
    enemy's, the enemy in view after it, a round's end without his death, the fight label the aux row of that frame carries (fo_win, fo_lose:
    -1 unknown; the label of frame g - fight_d), the in-control label it carries (ctl_lab: of frame g - ctl_d)"""

    def __init__(self, n, frames):
        import torch
        self.n, self.F = int(n), int(frames)
        self.ev = torch.zeros(self.F, self.n, dtype=torch.uint8)       # bits: 1 his death, 2 the enemy's, 4 contact, 8 a round's end
        self.fo = torch.full((self.F, self.n, 2), -1, dtype=torch.int8)
        self.ctl = torch.full((self.F, self.n), -1.0, dtype=torch.float16)
        self.g = torch.full((self.F,), -1, dtype=torch.long)

    def nbytes(self):
        return self.ev.numel() + self.fo.numel() + 2 * self.ctl.numel()

    def put(self, g, ev, fo, ctl):
        k = int(g) % self.F
        self.ev[k], self.fo[k], self.ctl[k], self.g[k] = ev, fo, ctl, int(g)

    def has(self, g0, g1):
        import torch
        gg = torch.arange(int(g0), int(g1))
        return bool((self.g[gg % self.F] == gg).all())


def near_labels(hist, q, win_f, fight_d):
    """the near labels of the rows at global frame q [all seats] -> (Y [n, 12] float32, M [n, 12] bool) for outputs 4..11 (the first four,
    in control, are the ctl rows' own); M False where unknown. The windows start at the step of frame q (the state was read before it)"""
    import torch
    F, n = hist.F, hist.n
    W = max(win_f.values())
    gg = torch.arange(int(q), int(q) + W)
    ev = hist.ev[gg % F].long()                                      # [W, n]
    big = W + 10

    def first(bit):
        m = (ev & bit) > 0
        idx = torch.where(m, torch.arange(W)[:, None].expand(W, n), torch.full((W, n), big))
        return idx.min(0).values

    d_me, d_en, d_con, d_end = first(1), first(2), first(4), first(8)
    Y = torch.zeros(n, NB)
    M = torch.zeros(n, NB, dtype=torch.bool)
    for nm_, j_ in (("idie5", 6), ("idie10", 7)):
        Y[:, j_] = ((d_me < win_f[nm_]) & (d_me <= d_end)).float()
        M[:, j_] = True
    for nm_, j_ in (("hedie5", 8), ("hedie10", 9)):
        Y[:, j_] = ((d_en < win_f[nm_]) & (d_en <= d_end)).float()
        M[:, j_] = True
    cut_ = torch.minimum(d_end, d_me)
    for nm_, j_ in (("con2", 10), ("con5", 11)):
        Y[:, j_] = ((d_con < win_f[nm_]) & (d_con <= cut_)).float()
        M[:, j_] = True
    kf_ = (int(q) + int(fight_d)) % F
    if int(hist.g[kf_]) == int(q) + int(fight_d):
        fo_ = hist.fo[kf_].float()
        Y[:, 4:6] = fo_.clamp(min=0.0)
        M[:, 4:6] = fo_ >= 0
    return Y, M


def pinball(pred, y, qs=QS):
    """the mean pinball loss of quantiles pred [B, 3] against y [B] (torch)"""
    import torch
    q = torch.as_tensor(qs, dtype=pred.dtype, device=pred.device)[None]
    e = y[:, None] - pred
    return torch.maximum(q * e, (q - 1.0) * e)


def loss(o, Y, M):
    """the lesson of a batch: o [B, 18] the outputs, Y [B, 18] the labels (the stacks in hundreds), M [B, 18] which are known. The mean BCE of
    the known chances plus the mean pinball of the known quantiles"""
    import torch
    F_ = torch.nn.functional
    Mb = M[:, :NB].float()
    lb = (F_.binary_cross_entropy_with_logits(o[:, :NB].float(), Y[:, :NB].float(), reduction="none") * Mb).sum() / Mb.sum().clamp(min=1.0)
    lq = None
    for sl_ in (ENH, ENA):
        m_ = M[:, sl_][:, 0]
        if bool(m_.any()):
            t_ = pinball(o[m_][:, sl_].float(), Y[m_][:, sl_.start].float()).mean()
            lq = t_ if lq is None else lq + t_
    return lb if lq is None else lb + lq


def learn(mod, opt, X, Y, M, lr, dev, gen, mb=8192, epochs=1, clip=1.0, Y30=None, M30=None):
    """one pass of the lesson (the scores are taken before, by score()). X [B, width] float16 (host), Y [B, 18], M [B, 18]; (3.0f S4b) with
    Y30, M30 [B, len(OUTS30F)] (now30f and near30f merged) the new readouts' lesson added on the same rows (loss30f, weight 1)"""
    import torch
    if X is None or not len(X) or lr <= 0:
        return None
    for g_ in opt.param_groups:
        g_["lr"] = float(lr)
    B = len(X)
    l_out = None
    with torch.enable_grad():
        for _ in range(int(epochs)):
            pm = torch.randperm(B, generator=gen)
            for b in range(0, B, int(mb)):
                i_ = pm[b:b + int(mb)]
                if Y30 is None:
                    l_ = loss(mod(X[i_].to(dev).float()), Y[i_].to(dev), M[i_].to(dev))
                else:
                    o_, ox_ = mod.both(X[i_].to(dev).float())
                    l_ = loss(o_, Y[i_].to(dev), M[i_].to(dev)) + loss30f(ox_, Y30[i_].to(dev), M30[i_].to(dev))
                opt.zero_grad(set_to_none=True)
                l_.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), float(clip))
                opt.step()
                l_out = float(l_)
    return l_out


def predict(mod, X, dev, mb=16384):
    import torch
    with torch.no_grad():
        return torch.cat([readable(mod(X[b:b + mb].to(dev).float())).cpu() for b in range(0, len(X), mb)]) if len(X) else None


class Acc:
    """an update's sums: per binary output and split (all, in, out): the frames, the sum of p and y, the squared error, the labels' sum of
    squares (for the best constant's Brier), and the scores for the AUC; per quantile set: pinball, |middle - truth|, |rule - truth|, inside,
    width by seconds since seen"""

    SPLITS = ("all", "in", "out")

    def __init__(self):
        self.b = {s_: dict(n=np.zeros(NB), sy=np.zeros(NB), syy=np.zeros(NB), sq=np.zeros(NB), P=[[] for _ in range(NB)],
                           Y=[[] for _ in range(NB)]) for s_ in self.SPLITS}
        self.q = {s_: {k_: dict(n=0, pin=0.0, mid=0.0, rule=0.0, inside=0.0, below=0.0, above=0.0, cross=0.0,
                                wid=np.zeros(len(SEEN_BINS) + 1), wn=np.zeros(len(SEEN_BINS) + 1)) for k_ in ("health", "armor")}
                  for s_ in self.SPLITS}

    def add_b(self, split, P, Y, M, cap=200000):
        P, Y, M = np.asarray(P, np.float64), np.asarray(Y, np.float64), np.asarray(M, bool)
        d = self.b[split]
        for j in range(NB):
            m = M[:, j]
            if not m.any():
                continue
            p_, y_ = P[m, j], Y[m, j]
            d["n"][j] += len(y_)
            d["sy"][j] += y_.sum()
            d["syy"][j] += (y_ ** 2).sum()
            d["sq"][j] += ((p_ - y_) ** 2).sum()
            if sum(len(x_) for x_ in d["P"][j]) < cap:
                d["P"][j].append(p_.astype(np.float32))
                d["Y"][j].append(y_.astype(np.float32))

    def add_q(self, split, which, pred, y, rule, seen):
        """pred [B, 3] the quantiles (hundreds), y [B] the truth, rule [B] the rule's estimate, seen [B] seconds since he last saw him"""
        pred, y, rule, seen = (np.asarray(v_, np.float64) for v_ in (pred, y, rule, seen))
        if not len(y):
            return
        d = self.q[split][which]
        q = np.asarray(QS)[None]
        e = y[:, None] - pred
        d["n"] += len(y)
        d["pin"] += np.maximum(q * e, (q - 1.0) * e).sum()
        d["mid"] += np.abs(pred[:, 1] - y).sum()
        d["rule"] += np.abs(rule - y).sum()
        lo_, hi_ = np.minimum(pred[:, 0], pred[:, 2]), np.maximum(pred[:, 0], pred[:, 2])
        d["inside"] += ((y >= lo_) & (y <= hi_)).sum()
        d["below"] += (y < lo_).sum()
        d["above"] += (y > hi_).sum()
        d["cross"] += ((pred[:, 0] > pred[:, 1]) | (pred[:, 1] > pred[:, 2])).sum()
        b_ = np.searchsorted(np.asarray(SEEN_BINS), seen, side="right")
        np.add.at(d["wid"], b_, hi_ - lo_)
        np.add.at(d["wn"], b_, 1.0)

    def record(self):
        from teacher.control import auc as auc_
        out = {}
        for s_ in self.SPLITS:
            d = self.b[s_]
            r = {}
            for j in range(NB):
                n_ = float(d["n"][j])
                if n_ < 2:
                    r[OUTS[j]] = dict(n=int(n_))
                    continue
                ybar = d["sy"][j] / n_
                bc = d["syy"][j] / n_ - ybar ** 2
                br = d["sq"][j] / n_
                P_ = np.concatenate(d["P"][j]) if d["P"][j] else np.zeros(0)
                Y_ = np.concatenate(d["Y"][j]) if d["Y"][j] else np.zeros(0)
                au = auc_(P_, Y_) if len(P_) else float("nan")
                r[OUTS[j]] = dict(n=int(n_), rate=round(float(ybar), 4), brier=round(float(br), 5), brier_const=round(float(bc), 5),
                                  skill=(round(float(1.0 - br / bc), 4) if bc > 0 else None), auc=(None if math.isnan(au) else round(float(au), 4)))
            for k_ in ("health", "armor"):
                q_ = self.q[s_][k_]
                n_ = max(1, q_["n"])
                r["stack_" + k_] = dict(n=int(q_["n"]), pinball=round(q_["pin"] / n_ / 3.0, 5), mid_err=round(100.0 * q_["mid"] / n_, 2),
                                        rule_err=round(100.0 * q_["rule"] / n_, 2), inside=round(q_["inside"] / n_, 4),
                                        below=round(q_["below"] / n_, 4), above=round(q_["above"] / n_, 4), crossed=round(q_["cross"] / n_, 4),
                                        width_by_seen={"<{}s".format(SEEN_BINS[0]) if i_ == 0 else (">{}s".format(SEEN_BINS[-1]) if i_ == len(SEEN_BINS)
                                                       else "{}-{}s".format(SEEN_BINS[i_ - 1], SEEN_BINS[i_])):
                                                       (round(100.0 * q_["wid"][i_] / q_["wn"][i_], 1) if q_["wn"][i_] > 0 else None)
                                                       for i_ in range(len(SEEN_BINS) + 1)})
            out[s_] = r
        return out


# ---- (3.0f S4b; the card's section 4, BUILD.md ANSWERS 14) the tracker's new readouts, beside the health and armor quantiles and who dies
# first: a last layer of their own (head2.trk.x30f) on the same trunk, at zero, so the 18 outputs are made as before to the bit and every
# reader of them (the fight lever's "trk", readable()) reads 18. A layout holds them by its entry "x30f" (layout30f). Their truth is the
# simulator's (game/brain_truth_30f.py: info["aux"]'s columns AUX_30F and the old ones it names); now30f() makes the labels of the moment,
# near30f() those of the next FIGHT_W frames from a ring of the frames (History30f), as near_labels() does for the old ones.
#   has_<w>      the enemy owns weapon w (9; logits)
#   ammo_<w>     his ammo for it / a full load (AMMO_MAX; 9; asked where he owns it, the gauntlet never)
#   ens_q10 .. ens_q90   his total stack (health + armor) now: the 0.1, 0.5, 0.9 quantiles, hundreds (pinball, as enh and ena)
#   shoot_me     he is shooting at me (brain_truth_30f en_shoot_me: a shot within 0.5 s while he aimed at me, or his damage reached me)
#   aims_me      he has me in view and is turned within 15 degrees of the line to my body (en_aims_me), asked while I cannot see him
#   dealt5 taken5   the damage I deal him and the damage I take within FIGHT_W frames (5 s) after a contact, hundreds; asked on frames of
#                contact (the enemy in view, or damage either way in the step); the window cut by a death of either or a round's end
#   margin       the fight's margin within the same 5 s: at the first death of either, the winner's lethal stack left (+: mine; a trade 0);
#                with no death, my lethal stack less his at the window's end; hundreds; a round's end inside the window: not asked
#   low_ammo     the enemy is out of ammo, or nearly, for the weapon in his hand: under max(2, a second of its fire) shots (LOW_SHOTS)
OUTS30F = tuple("has_" + w_ for w_ in ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")) + \
    tuple("ammo_" + w_ for w_ in ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")) + \
    ("ens_q10", "ens_q50", "ens_q90", "shoot_me", "aims_me", "dealt5", "taken5", "margin", "low_ammo")
X_HAS, X_AMMO, X_ENS = slice(0, 9), slice(9, 18), slice(18, 21)
X_SHOOT, X_AIMS, X_DEALT, X_TAKEN, X_MARGIN, X_LOW = 21, 22, 23, 24, 25, 26
X_LOGIT = tuple(range(0, 9)) + (X_SHOOT, X_AIMS, X_LOW)       # the chances (logits); the rest are numbers
AMMO_MAX = (25.0, 25.0, 150.0, 150.0, 25.0, 25.0, 150.0, 150.0, 1.0)     # (the game's AMMO_MAX, game/game_base1_aim.py; a test holds them equal)
W_REFIRE = (0.8, 1.5, 0.05, 0.1, 1.0, 0.8, 0.1, 0.075, 0.4)    # (the game's W_REFIRE, game/game_base1_const.py; a test holds them equal)
GAUNTLET = 8
LOW_SHOTS = tuple(max(2.0, math.ceil(1.0 / r_)) for r_ in W_REFIRE)   # "nearly out": fewer shots than this (a second of fire, at least 2)
FIGHT_W = 200                                                 # 5 s (the tracker's fight_d, FIGHT_H)
STACK_U = 100.0                                               # the numbers in hundreds
NOW30F = ("en_has_rl", "en_has_rg", "en_has_lg", "en_has_mg", "en_has_sg", "en_has_gl", "en_has_pg", "en_has_hmg", "en_has_g",
          "en_ammo_rl", "en_ammo_rg", "en_ammo_lg", "en_ammo_mg", "en_ammo_sg", "en_ammo_gl", "en_ammo_pg", "en_ammo_hmg", "en_ammo_g",
          "en_hp", "en_armor", "en_weapon", "en_in_view", "en_shoot_me", "en_aims_me", "trk_on")
HIST30F = ("dmg_dealt", "dmg_taken", "me_lethal", "en_lethal", "died", "en_died", "en_in_view")


def layout30f(L):
    """a tracker layout with the new readouts (its "x30f" entry); 3.0d's own entries unchanged"""
    return dict(L, x30f=dict(outs=list(OUTS30F), window=FIGHT_W, now_cols=list(NOW30F), hist_cols=list(HIST30F)))


def zero_x30f(mod):
    """the new readouts' last layer at zero: every chance 0.5, every number 0 (what a file without it loads as)"""
    import torch
    with torch.no_grad():
        mod.x30f.weight.zero_()
        mod.x30f.bias.zero_()


def now30f(A, IX):
    """the labels of the moment from a frame's aux rows A [n, C] (numpy) by the names IX -> (Y [n, len(OUTS30F)] float32, M bool): the bag,
    the ammo, the total stack, shooting at me, aims at me, out of ammo; the window's outputs (dealt5, taken5, margin) unasked here.
    Asked only where trk_on (a duel's game, both alive and in play)"""
    A = np.asarray(A, np.float64)
    n = len(A)
    Y = np.zeros((n, len(OUTS30F)), np.float32)
    M = np.zeros((n, len(OUTS30F)), bool)
    on = A[:, IX["trk_on"]] > 0.5
    has = np.stack([A[:, IX[c_]] for c_ in NOW30F[0:9]], 1) > 0.5
    ammo = np.stack([A[:, IX[c_]] for c_ in NOW30F[9:18]], 1)
    Y[:, X_HAS] = has
    M[:, X_HAS] = on[:, None]
    Y[:, X_AMMO] = np.clip(ammo / np.asarray(AMMO_MAX)[None], 0.0, 2.0)
    M[:, X_AMMO] = on[:, None] & has
    M[:, X_AMMO.start + GAUNTLET] = False
    Y[:, X_ENS] = ((A[:, IX["en_hp"]] + np.maximum(A[:, IX["en_armor"]], 0.0)) / STACK_U)[:, None]
    M[:, X_ENS] = on[:, None]
    Y[:, X_SHOOT] = A[:, IX["en_shoot_me"]] > 0.5
    M[:, X_SHOOT] = on
    Y[:, X_AIMS] = A[:, IX["en_aims_me"]] > 0.5
    M[:, X_AIMS] = on & (A[:, IX["en_in_view"]] < 0.5)
    w = np.clip(np.round(A[:, IX["en_weapon"]]).astype(np.int64), 0, 8)
    Y[:, X_LOW] = ammo[np.arange(n), w] < np.asarray(LOW_SHOTS)[w]
    M[:, X_LOW] = on & (w != GAUNTLET)
    return Y, M


class History30f:
    """per global frame and seat, what the window's labels are made of (a ring of frames, as History): the damage dealt and taken in the
    step of that frame, both lethal stacks after it, the deaths of either in it, a contact, a round's end in it (done without his death:
    the trainer's done)"""

    def __init__(self, n, frames):
        import torch
        self.n, self.F = int(n), int(frames)
        self.dmg = torch.zeros(self.F, self.n, 2, dtype=torch.float16)       # dealt, taken
        self.leth = torch.zeros(self.F, self.n, 2, dtype=torch.float16)      # mine, his
        self.ev = torch.zeros(self.F, self.n, dtype=torch.uint8)            # bits: 1 his death, 2 the enemy's, 4 contact, 8 a round's end
        self.g = torch.full((self.F,), -1, dtype=torch.long)

    def nbytes(self):
        return 2 * self.dmg.numel() + 2 * self.leth.numel() + self.ev.numel()

    def put(self, g, A, IX, done):
        """frame g's aux rows A [n, C] (torch or numpy) and its done flags [n]"""
        import torch
        A = torch.as_tensor(np.asarray(A, np.float32)) if not torch.is_tensor(A) else A.float().cpu()
        dn = torch.as_tensor(np.asarray(done, bool)) if not torch.is_tensor(done) else (done.cpu() > 0.5)
        k = int(g) % self.F
        dealt, taken = A[:, IX["dmg_dealt"]], A[:, IX["dmg_taken"]]
        self.dmg[k] = torch.stack([dealt, taken], -1).half()
        self.leth[k] = torch.stack([A[:, IX["me_lethal"]], A[:, IX["en_lethal"]]], -1).half()
        me_d, en_d = A[:, IX["died"]] > 0.5, A[:, IX["en_died"]] > 0.5
        con = (A[:, IX["en_in_view"]] > 0.5) | (dealt > 0) | (taken > 0)
        self.ev[k] = me_d.to(torch.uint8) | (en_d.to(torch.uint8) << 1) | (con.to(torch.uint8) << 2) | ((dn & ~me_d).to(torch.uint8) << 3)
        self.g[k] = int(g)

    def has(self, g0, g1):
        import torch
        gg = torch.arange(int(g0), int(g1))
        return bool((self.g[gg % self.F] == gg).all())


def near30f(hist, q, W=FIGHT_W):
    """the window's labels of the rows at global frame q [all seats] -> (Y [n, len(OUTS30F)] float32, M bool): dealt5, taken5, margin (see
    OUTS30F), asked on a contact at q; the frames q + 1 .. q + W must be in the ring (hist.has(q, q + W + 1)). The damage is summed over the
    steps q + 1 .. the first death of either (its step counted) or W frames on; a round's end before a death leaves the margin unasked and
    the damage counted to it"""
    import torch
    F, n = hist.F, hist.n
    gg = torch.arange(int(q) + 1, int(q) + W + 1)
    ev = hist.ev[gg % F].long()                                      # [W, n]
    dmg = hist.dmg[gg % F].float()
    leth = hist.leth[gg % F].float()
    big = W + 10
    ar = torch.arange(W)[:, None].expand(W, n)

    def first(bit):
        return torch.where((ev & bit) > 0, ar, torch.full((W, n), big)).min(0).values
    d_me, d_en, d_end = first(1), first(2), first(8)
    d_any = torch.minimum(d_me, d_en)
    cut = torch.minimum(d_any, d_end)                                # the last step counted (big: none)
    upto = (ar <= cut[None, :]).float()
    Y = torch.zeros(n, len(OUTS30F))
    M = torch.zeros(n, len(OUTS30F), dtype=torch.bool)
    con = (hist.ev[int(q) % F].long() & 4) > 0
    Y[:, X_DEALT] = (dmg[..., 0] * upto).sum(0) / STACK_U
    Y[:, X_TAKEN] = (dmg[..., 1] * upto).sum(0) / STACK_U
    M[:, X_DEALT] = con
    M[:, X_TAKEN] = con
    rows = torch.arange(n)
    at = d_any.clamp(max=W - 1)
    me_dies, en_dies = d_me <= d_en, d_en <= d_me
    died = d_any < big
    won = died & en_dies & ~me_dies
    lost = died & me_dies & ~en_dies
    mine, his = leth[at, rows, 0], leth[at, rows, 1]
    last = leth[W - 1]
    mg = torch.where(won, mine, torch.where(lost, -his, torch.where(died, torch.zeros_like(mine), last[:, 0] - last[:, 1])))
    Y[:, X_MARGIN] = mg / STACK_U
    M[:, X_MARGIN] = con & ((died & (d_any <= d_end)) | (~died & (d_end >= big)))
    return Y, M


def loss30f(o, Y, M):
    """the new readouts' lesson of a batch: o [B, len(OUTS30F)], Y, M as now30f() and near30f() give them (the two merged). The mean BCE of
    the known chances, the mean squared error of the known numbers (ammo, dealt5, taken5, margin), the mean pinball of the stack's quantiles"""
    import torch
    F_ = torch.nn.functional
    o, Y, Mf = o.float(), Y.float(), M.float()
    lg = list(X_LOGIT)
    nb = Mf[:, lg]
    lb = (F_.binary_cross_entropy_with_logits(o[:, lg], Y[:, lg], reduction="none") * nb).sum() / nb.sum().clamp(min=1.0)
    rg = list(range(X_AMMO.start, X_AMMO.stop)) + [X_DEALT, X_TAKEN, X_MARGIN]
    nr = Mf[:, rg]
    lr = (((o[:, rg] - Y[:, rg]) ** 2) * nr).sum() / nr.sum().clamp(min=1.0)
    m_ = M[:, X_ENS.start]
    lq = pinball(o[m_][:, X_ENS], Y[m_][:, X_ENS.start]).mean() if bool(m_.any()) else o.new_zeros(())
    return lb + lr + lq


def readable30f(o):
    """the new readouts as numbers [B, len(OUTS30F)]: the chances (sigmoid), the numbers as they are (ammo a share, the rest hundreds)"""
    import torch
    r = o.float().clone()
    lg = list(X_LOGIT)
    r[:, lg] = torch.sigmoid(r[:, lg])
    return r
