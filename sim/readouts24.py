"""2.4a (docs/runs/2.4/2.4a/CARD.md; the trainer's --readouts24): silent strategic readouts for 2.5's engagement & map-control design.

Reads detached [belief (256), head2 (256), perceived self/counter obs_cols (87)] kept every `every` brain ticks in a host Ring across
rollouts alongside a compact per-frame History ring (horizon 400 frames = 10.0 s, so 2 s, 5 s, 8 s and 10 s windows never suffer
rollout-end right-censoring). Taught by its own Adam (gradient clipped at 1.0); zero gradient reaches belief, head2, or the policy,
and nothing in play reads its outputs.

Outputs (OUTS; first NB = 6 binary logits, last 3 continuous regressions):
  0 fight_win_8s   binary: on all alive game ticks with contact or combat within 8 s (including unseen pre-fight approach ticks!),
                   enemy dies first within 8 s
  1 fight_die_8s   binary: same ticks, he dies first within 8 s
  2 danger_2s      binary: all alive game ticks, takes >= 50 damage or dies within 2 s
  3 danger_5s      binary: all alive game ticks, takes >= 50 damage or dies within 5 s
  4 race_mh_10s    binary: alive game ticks where Mega Health is taken within 10 s, 1 = he takes it, 0 = enemy takes it
  5 race_ra_10s    binary: alive game ticks where Red Armor is taken within 10 s, 1 = he takes it, 0 = enemy takes it
  6 net_dmg_2s     continuous: (dmg_dealt - dmg_taken) / 100 clamped [-2, 2] over 2 s (sightline / peek edge)
  7 net_dmg_5s     continuous: (dmg_dealt - dmg_taken) / 100 clamped [-3, 3] over 5 s
  8 win_it_8s      continuous: 10 x realized JUDGE_ITEMS win-pay change summed over 8 s

Scored BEFORE learning (prequential): Brier skill against best constant, AUC, and 10-bin calibration for binary readouts (overall +
unseen split for fight_win_8s / fight_die_8s / danger_5s); MSE skill (R^2) for continuous readouts.
Numpy at the top level (game server / export safe); torch inside functions.
"""
import math

import numpy as np

VERSION = 1
SEED = 2401
OUTS = ("fight_win_8s", "fight_die_8s", "danger_2s", "danger_5s", "race_mh_10s", "race_ra_10s",
        "net_dmg_2s", "net_dmg_5s", "win_it_8s")
NB = 6
HORIZON = 400          # 10.0 s at 40 Hz (covers 80 = 2s, 200 = 5s, 320 = 8s, 400 = 10s)
W2, W5, W8, W10 = 80, 200, 320, 400
WIN_IT_SCALE = 10.0
AUX_NEED = ("trk_on", "en_alive", "en_in_view", "dmg_dealt", "dmg_taken", "frag", "fragged", "died", "mega_take", "red_take")


def layout(obs_cols, obs_names=(), bel=256, head=256, hid=128, every=2, tick=8):
    oc = [int(c) for c in obs_cols]
    width = int(bel) + int(head) + len(oc)
    return dict(version=VERSION, bel=int(bel), head=int(head), obs_cols=oc, obs_names=list(obs_names),
                width=width, hid=int(hid), d=len(OUTS), nb=NB, outs=list(OUTS),
                every=int(every), tick=int(tick), horizon=HORIZON, win_it_scale=WIN_IT_SCALE)


def make_module(L):
    import torch
    import torch.nn as nn
    assert int(L.get("version", 0)) == VERSION, "readouts24: layout version {} expected".format(VERSION)

    class Readouts24(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                self.l1 = nn.Linear(int(L["width"]), int(L["hid"]))
                self.l2 = nn.Linear(int(L["hid"]), int(L["hid"]))
                self.l3 = nn.Linear(int(L["hid"]), int(L["d"]))
                nn.init.zeros_(self.l3.weight)
                nn.init.zeros_(self.l3.bias)

        def forward(self, x):
            x = x.float()
            return self.l3(torch.relu(self.l2(torch.relu(self.l1(x)))))

    return Readouts24()


def inp(L, bel, head, x):
    """detached [N, width] float16 on CPU/device: [bel, head, x[:, obs_cols], en_in_view_col_stays_in_obs_cols]"""
    import torch
    cols = torch.as_tensor(L["obs_cols"], dtype=torch.long, device=x.device)
    return torch.cat([bel.detach().half(), head.detach().half(), x.detach().index_select(-1, cols).half()], -1)


def np_params(W, prefix=""):
    ks = ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
    if not all(prefix + k in W for k in ks):
        return None
    return tuple(np.asarray(W[prefix + k], np.float32) for k in ks)


def np_inp(L, bel, head, x):
    cols = np.asarray(L["obs_cols"], np.int64)
    return np.concatenate([np.asarray(bel, np.float16), np.asarray(head, np.float16), np.asarray(x, np.float16)[:, cols]], -1)


def np_forward(PW, x):
    x = np.asarray(x, np.float16).astype(np.float32)
    h1 = np.maximum(x @ PW[0].T + PW[1], 0.0)
    h2 = np.maximum(h1 @ PW[2].T + PW[3], 0.0)
    o = (h2 @ PW[4].T + PW[5]).astype(np.float32)
    return np.concatenate([1.0 / (1.0 + np.exp(-np.clip(o[:, :NB], -30.0, 30.0))), o[:, NB:]], 1).astype(np.float32)


class History:
    """Host circular buffer of frame truths [F, N] so every kept tick in rollout u-1 gets its complete 10 s future at rollout u."""

    def __init__(self, n, frames):
        import torch
        self.n, self.F = int(n), int(frames)
        # ev bits: 1=died_or_fragged, 2=frag, 4=contact_or_dmg, 8=round_end_no_death, 16=alive_game, 32=in_view, 64=mh_me, 128=mh_en
        self.ev = torch.zeros(self.F, self.n, dtype=torch.uint8)
        # ev2 bits: 1=ra_me, 2=ra_en
        self.ev2 = torch.zeros(self.F, self.n, dtype=torch.uint8)
        self.dmg = torch.zeros(self.F, self.n, 2, dtype=torch.float16)   # [dealt, taken] in step t
        self.wit = torch.zeros(self.F, self.n, dtype=torch.float16)      # win_it pay in step t

    def nbytes(self):
        return int(self.ev.numel() + self.ev2.numel() + self.dmg.numel() * 2 + self.wit.numel() * 2)

    def push_rollout(self, g0, aux, done, rpw=None, rdx=None, learner_mask=None, ix=None):
        """aux [T+1, N, C] float16/float32 on CPU, done [T, N], rpw [T, N] or None, rdx [T, N] bool (drill/race) or None."""
        import torch
        T = int(done.shape[0])
        S = aux[:T].float()
        E = aux[1:T + 1].float()
        dn = done.detach().cpu().float() > 0.5
        alive = (S[..., ix["trk_on"]] > 0.5) & (S[..., ix["en_alive"]] > 0.5)
        if rdx is not None:
            alive = alive & (~rdx.detach().cpu().bool())
        if learner_mask is not None:
            alive = alive & learner_mask.detach().cpu().bool()[None, :]
        vis = S[..., ix["en_in_view"]] > 0.5
        vis_after = E[..., ix["en_in_view"]] > 0.5
        dealt = E[..., ix["dmg_dealt"]].clamp(min=0.0)
        taken = E[..., ix["dmg_taken"]].clamp(min=0.0)
        frag = E[..., ix["frag"]] > 0.5
        died = (E[..., ix["died"]] > 0.5) | (E[..., ix["fragged"]] > 0.5)
        contact = vis | vis_after | (dealt > 0.0) | (taken > 0.0) | frag | died
        end_no_death = dn & (~died)
        mh = E[..., ix["mega_take"]].round().long()
        ra = E[..., ix["red_take"]].round().long()
        ev = (died.to(torch.uint8)
              | (frag.to(torch.uint8) << 1)
              | (contact.to(torch.uint8) << 2)
              | (end_no_death.to(torch.uint8) << 3)
              | (alive.to(torch.uint8) << 4)
              | (vis.to(torch.uint8) << 5)
              | ((mh == 1).to(torch.uint8) << 6)
              | ((mh == 2).to(torch.uint8) << 7))
        ev2 = ((ra == 1).to(torch.uint8) | ((ra == 2).to(torch.uint8) << 1))
        wit = (rpw.detach().cpu().float() * WIN_IT_SCALE).clamp(-5.0, 5.0).half() if rpw is not None else torch.zeros(T, self.n, dtype=torch.float16)
        dmg = torch.stack([dealt, taken], -1).half()
        rows = (int(g0) + torch.arange(T, dtype=torch.long)) % self.F
        self.ev[rows] = ev
        self.ev2[rows] = ev2
        self.dmg[rows] = dmg
        self.wit[rows] = wit


def batch(ring, hist, g_end, T):
    """Extract matured kept rows in [g_end - HORIZON - T, g_end - HORIZON) whose full 400-frame future is now in `hist`."""
    import torch
    g_lo = max(0, int(g_end) - HORIZON - int(T))
    g_hi = int(g_end) - HORIZON
    if g_hi <= g_lo:
        return None
    xs, ys, ms, vs = [], [], [], []
    off = torch.arange(HORIZON, dtype=torch.long)     # [400]
    BIG = HORIZON + 10

    def first_pos(flag):                              # flag [W, N] bool -> [N] first offset in 0..W-1, else BIG
        idx = torch.where(flag, off[:flag.shape[0], None].expand_as(flag), torch.full_like(flag, BIG, dtype=torch.long))
        return idx.amin(0)

    for g in range(g_lo, g_hi):
        s_ = ring.get(g)
        if s_ is None:
            continue
        r0 = g % hist.F
        ev0 = hist.ev[r0]
        alive0 = (ev0 & 16) != 0
        if not bool(alive0.any()):
            continue
        vis0 = (ev0 & 32) != 0
        rr = (g + off) % hist.F
        ev = hist.ev[rr]                              # [400, N]
        ev2 = hist.ev2[rr]                            # [400, N]
        dmg = hist.dmg[rr].float()                    # [400, N, 2]
        wit = hist.wit[rr].float()                    # [400, N]

        died = (ev & 1) != 0
        frag = (ev & 2) != 0
        contact = (ev & 4) != 0
        rnd_end = (ev & 8) != 0                       # round ended without death (timeout / limit)

        t_die = first_pos(died)
        t_frg = first_pos(frag)
        t_con = first_pos(contact)
        t_end = first_pos(rnd_end)                    # cuts hindsight cleanly

        N = hist.n
        y = torch.zeros(N, len(OUTS), dtype=torch.float32)
        m = torch.zeros(N, len(OUTS), dtype=torch.bool)

        # 0, 1: fight_win_8s & fight_die_8s on ALL alive ticks where contact/combat occurs within 8 s before round end
        has_con8 = (t_con < W8) & (t_con < t_end)
        # valid if 8s window completes before non-death round end, OR fight resolved (frag/die) before round end within 8s
        resolved8 = ((t_frg < W8) | (t_die < W8)) & (torch.minimum(t_frg, t_die) < t_end)
        m_f8 = alive0 & has_con8 & ((t_end >= W8) | resolved8)
        win8 = (t_frg < W8) & (t_frg <= t_die) & (t_frg < t_end)
        die8 = (t_die < W8) & (t_die < t_frg) & (t_die < t_end)
        y[:, 0], y[:, 1] = win8.float(), die8.float()
        m[:, 0], m[:, 1] = m_f8, m_f8

        # 2, 3: danger_2s & danger_5s (takes >= 50 dmg or dies within 2s / 5s, cut at round end or own death)
        step_idx = off[:, None]
        in_life2 = (step_idx < W2) & (step_idx <= t_die[None, :]) & (step_idx < t_end[None, :])
        in_life5 = (step_idx < W5) & (step_idx <= t_die[None, :]) & (step_idx < t_end[None, :])
        taken2 = (dmg[:, :, 1] * in_life2.float()).sum(0)
        taken5 = (dmg[:, :, 1] * in_life5.float()).sum(0)
        bad2 = ((t_die < W2) & (t_die < t_end)) | (taken2 >= 50.0)
        bad5 = ((t_die < W5) & (t_die < t_end)) | (taken5 >= 50.0)
        y[:, 2], m[:, 2] = bad2.float(), alive0 & ((t_end >= W2) | bad2)
        y[:, 3], m[:, 3] = bad5.float(), alive0 & ((t_end >= W5) | bad5)

        # 4, 5: race_mh_10s & race_ra_10s (who takes next MH / RA within 10s before round end)
        t_mh_me, t_mh_en = first_pos((ev & 64) != 0), first_pos((ev & 128) != 0)
        t_mh = torch.minimum(t_mh_me, t_mh_en)
        m[:, 4] = alive0 & (t_mh < W10) & (t_mh < t_end)
        y[:, 4] = (t_mh_me <= t_mh_en).float()

        t_ra_me, t_ra_en = first_pos((ev2 & 1) != 0), first_pos((ev2 & 2) != 0)
        t_ra = torch.minimum(t_ra_me, t_ra_en)
        m[:, 5] = alive0 & (t_ra < W10) & (t_ra < t_end)
        y[:, 5] = (t_ra_me <= t_ra_en).float()

        # 6, 7: net_dmg_2s & net_dmg_5s (sightline / engagement damage edge over 2s / 5s, cut at death)
        dealt2 = (dmg[:, :, 0] * in_life2.float()).sum(0)
        dealt5 = (dmg[:, :, 0] * in_life5.float()).sum(0)
        y[:, 6] = ((dealt2 - taken2) / 100.0).clamp(-2.0, 2.0)
        m[:, 6] = alive0 & (t_end >= W2)
        y[:, 7] = ((dealt5 - taken5) / 100.0).clamp(-3.0, 3.0)
        m[:, 7] = alive0 & (t_end >= W5)

        # 8: win_it_8s (10 x realized JUDGE_ITEMS win-pay sum over 8s, cut at non-death round end; includes frag/death win jump!)
        in_game8 = (step_idx < W8) & (step_idx < t_end[None, :])
        y[:, 8] = (wit * in_game8.float()).sum(0).clamp(-5.0, 5.0)
        m[:, 8] = alive0 & (t_end >= W8)

        keep = m.any(1)
        if bool(keep.any()):
            xs.append(s_[keep].clone())
            ys.append(y[keep])
            ms.append(m[keep])
            vs.append(vis0[keep])
    if not xs:
        return None
    return dict(X=torch.cat(xs, 0), Y=torch.cat(ys, 0), M=torch.cat(ms, 0), vis=torch.cat(vs, 0))


def _r(x, k=4):
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else round(x, k)


def _cal10(p, y):
    b = np.minimum((p * 10.0).astype(np.int64), 9)
    return [[int((b == k).sum()), _r(p[b == k].mean(), 3) if (b == k).any() else None,
             _r(y[b == k].mean(), 3) if (b == k).any() else None] for k in range(10)]


def learn(mod, opt, L, B, lr, dev, gen, mb=8192, epochs=1, ring_gb=None, hist_gb=None):
    """Score prequentially BEFORE updating, then run one pass of Adam on `mod` only -> compact record dict."""
    import torch
    import torch.nn.functional as F
    from control import auc as auc_
    if B is None or not len(B["X"]):
        return dict(rows=0, lr=_r(lr, 6), ring_gb=_r(ring_gb, 3) if ring_gb is not None else None)
    X, Y, M, vis = B["X"], B["Y"], B["M"], B["vis"].numpy().astype(bool)
    N = len(X)
    D = int(L["d"])
    O = torch.empty(N, D, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, N, mb):
            O[i:i + mb] = mod(X[i:i + mb].to(dev)).float().cpu()
    P_bin = torch.sigmoid(O[:, :NB]).numpy().astype(np.float64)
    P_reg = O[:, NB:].numpy().astype(np.float64)
    Y_np = Y.numpy().astype(np.float64)
    M_np = M.numpy().astype(bool)

    by_out = {}
    for j, nm in enumerate(OUTS[:NB]):
        mj = M_np[:, j]
        n_ = int(mj.sum())
        if n_ < 2:
            by_out[nm] = dict(n=n_)
            continue
        p_, y_ = P_bin[mj, j], Y_np[mj, j]
        br = float(((p_ - y_) ** 2).mean())
        bc = float(y_.var())
        au = auc_(p_.astype(np.float32), y_.astype(np.float32))
        d_ = dict(n=n_, base=_r(y_.mean()), brier=_r(br, 5), skill=_r(1.0 - br / bc) if bc > 1e-9 else None,
                  auc=_r(au))
        if nm in ("fight_win_8s", "fight_die_8s", "danger_5s"):
            d_["tenths"] = _cal10(p_, y_)
            mu = mj & (~vis)
            if int(mu.sum()) >= 2:
                pu, yu = P_bin[mu, j], Y_np[mu, j]
                bru, bcu = float(((pu - yu) ** 2).mean()), float(yu.var())
                auu = auc_(pu.astype(np.float32), yu.astype(np.float32))
                d_["unseen"] = dict(n=int(mu.sum()), base=_r(yu.mean()), brier=_r(bru, 5),
                                    skill=_r(1.0 - bru / bcu) if bcu > 1e-9 else None, auc=_r(auu))
        by_out[nm] = d_

    for k, nm in enumerate(OUTS[NB:]):
        j = NB + k
        mj = M_np[:, j]
        n_ = int(mj.sum())
        if n_ < 2:
            by_out[nm] = dict(n=n_)
            continue
        p_, y_ = P_reg[mj, k], Y_np[mj, j]
        mse = float(((p_ - y_) ** 2).mean())
        vc = float(y_.var())
        d_ = dict(n=n_, mean=_r(y_.mean(), 5), sd=_r(math.sqrt(max(vc, 0.0)), 4), mse=_r(mse, 5),
                  skill=_r(1.0 - mse / vc) if vc > 1e-9 else None)
        if nm == "net_dmg_2s":
            mv = mj & vis
            if int(mv.sum()) >= 2:
                pv, yv = P_reg[mv, k], Y_np[mv, j]
                msev, vcv = float(((pv - yv) ** 2).mean()), float(yv.var())
                d_["in_view"] = dict(n=int(mv.sum()), mean=_r(yv.mean(), 5), mse=_r(msev, 5),
                                     skill=_r(1.0 - msev / vcv) if vcv > 1e-9 else None)
        by_out[nm] = d_

    loss_last = None
    if lr > 0:
        for g_ in opt.param_groups:
            g_["lr"] = float(lr)
        for _ in range(int(epochs)):
            pm = torch.randperm(N, generator=gen)
            for i in range(0, N, mb):
                idx = pm[i:i + mb]
                xb, yb, mb_ = X[idx].to(dev), Y[idx].to(dev), M[idx].to(dev).float()
                if float(mb_.sum()) == 0.0:
                    continue
                ob = mod(xb)
                lb = F.binary_cross_entropy_with_logits(ob[:, :NB], yb[:, :NB], reduction="none") * mb_[:, :NB]
                lr_ = F.smooth_l1_loss(ob[:, NB:], yb[:, NB:], beta=0.2, reduction="none") * mb_[:, NB:]
                # Normalize each column by its active count in the minibatch so rare item-race labels learn at full rate
                c_bin = mb_[:, :NB].sum(0).clamp(min=1.0)
                c_reg = mb_[:, NB:].sum(0).clamp(min=1.0)
                loss = (lb.sum(0) / c_bin).mean() + (lr_.sum(0) / c_reg).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                loss_last = float(loss.detach())
        for p_ in mod.parameters():
            p_.grad = None

    return dict(rows=N, lr=_r(lr, 6), loss=_r(loss_last, 5) if loss_last is not None else None,
                l3=_r(float(mod.l3.weight.norm()), 5),
                ring_gb=_r(ring_gb, 3) if ring_gb is not None else None,
                hist_gb=_r(hist_gb, 3) if hist_gb is not None else None,
                outs=by_out)
