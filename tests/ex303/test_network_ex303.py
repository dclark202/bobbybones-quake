"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md sections 2 to 5; CLAUDE.md rule 8) The network's and the learner's new parts do what their names say.
Feeds the decision: may ex_3.0_3 train with them?

    python -m tests.ex303.test_network_ex303 [--frames 60]

1. Reach. ex_3.0_3's start plays 3.0d's end (Campgrounds, 4 matches, the rocket launcher in his seats' hands), its weights at zero given
   small random values in memory (readers that are not zero). On the frames played, the learner's own recomputation of his scores with one
   input changed at a time, value and known flag: every one of the 18 rocket columns (the splash spot's five among them) moves his aim's scores and the click trigger's fire score;
   every one of the trigger's four rocket facts after the turn moves the click trigger's fire score and leaves the aim's as they are.
2. The facts after the turn in training: the workers asked for their own seats (worker30.Fingers.rocket_after) give what each game gives.
3. The chooser's bound: whatever the scores (up to 50), two pickable weapons' adds are at most 3 apart, their order kept, a shift of every
   score changes nothing; a network without the bound (ex_3.0_2's end) adds its scores as they are; the size cost is 0.01 x the mean square
   of the centred scores over the weapons he can pick.
4. The aim lesson's scores in the learner (cf_loss30f.aim_scores) equal the game side's (cf_aim.cf_aim_scores) on mixed rows, rocket rows
   with both players' points among them, to 1e-5; more than one chunk of rocket rows gives the same as one.
5. The brain's hit lesson (cf_loss30f.efp_lesson) on rocket rows is taught 1 where the cell he played deals the enemy something and 0 where not,
   whatever the points or his pay's weights; a shot that leaves later teaches nothing.
6. The rocket time lost (cf_loss30f.rocket_time): the mean worth of his own rockets fired in view within 500 units that burst x the share after
   which it came ready again with the enemy there; 0 with none; another seat's, far and unseen ones left out.
7. The trigger's entropy bonus (ppo_epoch30.rocket_fire_entropy): the fire output's entropy on frames with the rockets in hand, ready, the click
   trigger asked and the fire choice live; 0 on every other; its gradient there pulls a certain trigger back toward even."""
import argparse
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_ex303_from_30d")


def reach(main_root, frames):
    import numpy as np
    import torch
    from tests.g30.drive import CheckGame
    G = CheckGame("campgrounds", 4, 17, os.path.join(main_root, START, "policy.pt"), os.path.join(main_root, START, "control_30d_end.pt"))
    from teacher import side30f as SF
    from teacher.train import draw30
    from teacher.train import move_aim as MA
    import weapon_rows as WR
    env, E = G.env, G.E
    he_s, side = next((s, p) for s, p in G.drv.sides if getattr(p, "f30", False))
    net, part = side.net, side.net.move_aim
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():                                    # (every weight of the side part and the movement-and-aim part at zero: small values)
        for nm, p in net.named_parameters():
            if nm.startswith(("side.", "move_aim.")) and "start_" not in nm:
                z = p == 0
                p[z] = (0.03 * torch.randn(p.shape, generator=gen))[z]
    cap, keep, real = {}, [], draw30.frame

    def spy(*a, **k):
        o = real(*a, **k)
        cap["o"] = o
        return o
    draw30.frame = spy
    for _ in range(frames):
        env.has[0::2, E.RL] = True
        env.ammo[0::2, E.RL] = E.AMMO_MAX[E.RL]
        env.weapon[0::2] = E.RL
        G.step()
        keep.append(cap["o"])
    draw30.frame = real
    names = list(net.side.cfg["tables"]["row"])
    n_col = len(names)
    tested, aim_min, fire_min = 0, {}, {}
    aft_aim, aft_fire = {}, {}
    for o in keep:
        g = next(x for x in o["groups"] if x.f30 is not None)
        s = np.asarray(he_s)
        w = torch.from_numpy(np.asarray(o["wpn"])[s])
        rl = w == 0
        if not bool(rl.any()):
            continue
        z, base, f30 = g.z, g.base, g.f30
        p11 = MA.eleven(torch.from_numpy(np.asarray(o["keys"])[s]))
        ti, pi_ = o["act"][s, 3], o["act"][s, 4]
        row, aft, full = o["row"][s], o["after"][s], o["row_full"][s]

        def scores(full_, aft_):
            with torch.no_grad():
                lg, _, _ = MA.learn_scores(part, base, z, p11, ti, pi_, G.drv.TT, G.drv.PT, row=row, wpn=w, after=aft_,
                                           rd=SF.reader_input(f30["sf"], full_), click_base=f30["click_base"], ready=torch.ones(len(s), dtype=torch.bool))
            nt = len(G.drv.TT)
            return lg[rl][:, 9:9 + nt + len(G.drv.PT)], lg[rl][:, 106] - lg[rl][:, 105]
        a0, f0 = scores(full, aft)
        tested += int(rl.sum())
        for nm in WR.EX303_COLS:
            j = names.index(nm)
            x = full.clone()
            x[:, j], x[:, n_col + j] = x[:, j] + 0.5, 1.0
            a1, f1 = scores(x, aft)
            aim_min[nm] = min(aim_min.get(nm, 9.0), float((a1 - a0).abs().amax(-1).min()))
            fire_min.setdefault(nm, []).extend((f1 - f0).abs().tolist())
        for nm in WR.AFTER_ROCKET:
            j = part.after_cols.index(nm)
            x = aft.clone()
            x[:, j] += 0.5
            a1, f1 = scores(full, x)
            aft_aim[nm] = max(aft_aim.get(nm, 0.0), float((a1 - a0).abs().max()))
            aft_fire[nm] = min(aft_fire.get(nm, 9.0), float((f1 - f0).abs().min()))
    C.check(tested >= 100 and len(aim_min) == 18 and min(aim_min.values()) > 0, "1. each of the 18 rocket columns moves his aim's scores on every one of {} "
            "seat-frames with the rockets in hand (smallest: {:.1e}, {})".format(tested, min(aim_min.values()), min(aim_min, key=aim_min.get)))
    on = {nm: float(np.mean(np.asarray(v) > 0)) for nm, v in fire_min.items()}     # (a float32 difference of one small random weight's path may round to 0)
    C.check(min(on.values()) >= 0.98, "1. each of them moves the click trigger's fire score (on {:.1%} of the seat-frames at least, {})".format(
        min(on.values()), min(on, key=on.get)))
    C.check(len(aft_fire) == 4 and min(aft_fire.values()) > 0 and max(aft_aim.values()) == 0, "1. each of the four rocket facts after the turn moves the click "
            "trigger's fire score (smallest {:.1e}) and not the aim, which comes before it".format(min(aft_fire.values())))
    return G


def asked_workers(G):
    import numpy as np
    import worker30 as W
    env = G.env
    n = env.n

    class Pipe:
        def send(self, m):
            assert m[0] == "rocket_after"
            self.out = env.rocket_after(*m[1])

        def recv(self):
            return self.out
    F = W.Fingers([W.fingers_of(env)] * 3, [Pipe(), Pipe(), Pipe()], [0, n, 2 * n, 3 * n])
    rng = np.random.default_rng(1)
    s = np.array([1, 3, 4, n + 0, n + 5, 2 * n + 2])
    dy, dp = rng.uniform(-20, 20, len(s)), rng.uniform(-10, 10, len(s))
    got = F.rocket_after(s, dy, dp)
    want = np.concatenate([env.rocket_after(np.array([x % n]), dy[i:i + 1], dp[i:i + 1]) for i, x in enumerate(s)])
    only = F.rocket_after(s[3:5], dy[3:5], dp[3:5])
    C.check(np.array_equal(got, want) and np.array_equal(only, want[3:5]) and np.abs(want).sum() > 0,
            "2. the facts after the turn asked of three workers for {} seats equal each game's own answers".format(len(s)))


def chooser(main_root):
    import torch
    from teacher import side30f as SF
    g = torch.Generator().manual_seed(4)
    cs = torch.randn(4000, 9, generator=g) * torch.logspace(-2, 1.2, 4000)[:, None]
    us = torch.rand(4000, 9, generator=g) < 0.6
    us[:, 3] = True
    b = SF.CHOOSER_BOUND
    out = SF.chooser_bounded(cs, us, b)
    o2 = out.masked_fill(~us, -99).amax(-1) - out.masked_fill(~us, 99).amin(-1)
    same = (cs.masked_fill(~us, -999).argmax(-1) == out.double().masked_fill(~us, -999).argmax(-1)).float().mean()
    shift = float((SF.chooser_bounded(cs.double() + 7.0, us, b) - SF.chooser_bounded(cs.double(), us, b)).abs().max())
    C.check(b == 1.5 and float(o2.max()) <= 3.0 and float(o2.max()) > 2.9 and float(same) > 0.97 and shift < 1e-9,
            "3. the chooser's adds: the widest gap between two weapons he can pick {:.3f} (the scores up to {:.0f}); the top weapon kept on {:.1%} (the others "
            "tie at the bound); a shift of every score changes them by {:.1e}".format(float(o2.max()), float(cs.abs().max()), float(same), shift))
    from checks.torch_seats import TorchSide
    old = TorchSide(os.path.join(main_root, "data", "exploiters", "ex_3.0_2", "policy.pt")).net
    new = TorchSide(os.path.join(main_root, START, "policy.pt")).net
    C.check(old.move_aim.v3.bound is None and new.move_aim.v3.bound == 1.5, "3. ex_3.0_2's end plays without the bound ({}), ex_3.0_3's start with it ({})".format(
        old.move_aim.v3.bound, new.move_aim.v3.bound))
    c = SF.chooser_centred(cs, us)
    i = 7
    w = us[i]
    want = cs[i] - cs[i][w].mean()
    C.check(float((c[i] - want).abs().max()) < 1e-5, "3. centred over the weapons he can pick")


def size_cost(main_root):
    """the size cost's chooser part, on a made-up minibatch"""
    import torch
    from teacher import side30f as SF
    from teacher import policy_check as PC
    from teacher.train import ppo_loss30 as PL
    ck = torch.load(os.path.join(main_root, START, "policy.pt"), weights_only=False, map_location="cpu")
    net = PC.net_of(ck)
    PC.load_net(net, ck["model"])
    part, n = net.move_aim, 6
    T, cfg = 2, net.side.cfg
    z = torch.randn(T, n, 512)
    R_ = 2 * len(cfg["tables"]["row"])
    trow, terow = torch.rand(T, n, 9, R_), torch.zeros(T, n, 9, 2 * len(cfg["tables"]["erow"]))
    sf = torch.rand(T, n, SF.n_parts(cfg) * int(cfg["widths"]["read"]))
    efp = torch.zeros(T, n, 9, 1)
    wpn = torch.zeros(T, n, dtype=torch.long)
    rd = SF.reader_input(sf, trow[:, :, 0])
    x_in = torch.zeros(T, n, net.enc[0].weight.shape[1]) if hasattr(net, "enc") else torch.zeros(T, n, 1)
    net.wkey_rule = None
    f3 = dict(rd=rd, wpn=wpn, trow=trow, terow=terow, efp_r=efp, sf=sf, x_in=x_in, click=torch.zeros(T, n, dtype=torch.bool), fmask=torch.ones(T, n))
    row, after = torch.rand(T, n, len(part.row)), torch.rand(T, n, len(part.after_cols))
    costs = []
    with torch.no_grad():
        part.v3.ch_out.weight.copy_(torch.randn_like(part.v3.ch_out.weight) * 0.3)
        cs = part.v3.chooser(z, trow, terow, efp, sf)
    want = float((SF.chooser_centred(cs, torch.ones(T, n, 9, dtype=torch.bool)) ** 2).mean())
    for w in (0.0, 0.01):
        a = SimpleNamespace(move_aim_cost=0.01, f30_aim_cost=0.0, chooser_cost=w, f30_click_pull=0.0)
        u = SimpleNamespace(F3X=[f3])
        cost = PL.f30_size_cost(SimpleNamespace(a=a, pol=net), u, z, torch.zeros(T, n, 11), torch.zeros(T, n), torch.zeros(T, n), torch.ones(T, n), row, after)
        costs.append(float(cost))
    C.check(want > 0 and abs(costs[1] - costs[0] - 0.01 * want) < 1e-6, "3. the size cost of the chooser {:.6f}: 0.01 x the mean square of its centred scores "
            "{:.6f}".format(costs[1] - costs[0], want))


def lesson_scores():
    import numpy as np
    import torch
    import cf_common  # noqa: F401
    import cf_aim as CA
    from teacher.train import cf_loss30f as CF
    rng = np.random.default_rng(6)
    k = 40
    kind = np.array([CA.KIND_USUAL, CA.KIND_FLICK, CA.KIND_PRE, CA.KIND_ROCKET, CA.KIND_ROCKET] * (k // 5), np.uint8)
    cells = CA.NT * CA.NP
    hits = (rng.random((k, cells)) < 0.1) & (rng.random(k) < 0.6)[:, None]
    rk = kind == CA.KIND_ROCKET
    dealt = (rng.integers(1, 101, (k, cells)) * hits).astype(np.uint8)[rk]
    own = np.where(rng.random((k, cells)) < 0.2, rng.integers(1, 85, (k, cells)), 0)
    own = (own + CA.KILL * ((own > 0) & (rng.random((k, cells)) < 0.3)) if hasattr(CA, "KILL") else own + 128 * ((own > 0) & (rng.random((k, cells)) < 0.3)))
    own = own.astype(np.uint8)[rk]
    et, ep = rng.uniform(-60, 60, (k, CA.NT)), rng.uniform(-40, 40, (k, CA.NP))
    qt, qp = rng.dirichlet(np.ones(CA.NT), k), rng.dirichlet(np.ones(CA.NP), k)
    dw, tw = np.full(k, 1.5), np.full(k, 0.9)
    e = dict(seats=np.arange(k), weapon=np.where(rk, 0, 1), hits=np.packbits(hits, axis=1), err_turn=et, err_pitch=ep, kind=kind, dw=dw, tw=tw,
             dealt=dealt, own=own)
    st, sp = CA.cf_aim_scores(e, qt, qp)
    t = lambda x: torch.as_tensor(np.asarray(x))             # noqa: E731
    R = dict(dealt=t(dealt).reshape(-1, CA.NT, CA.NP), own=t(own).reshape(-1, CA.NT, CA.NP), dw=t(dw[rk]).float(), tw=t(tw[rk]).float())
    args = (t(hits).float().reshape(k, CA.NT, CA.NP), t(et).float(), t(ep).float(), t(qt).float(), t(qp).float())
    out = {}
    keep = CF.ROCKET_CHUNK
    for ch in (keep, 3):
        CF.ROCKET_CHUNK = ch
        out[ch] = CF.aim_scores(*args, kind=t(kind), rocket=R)
    CF.ROCKET_CHUNK = keep
    d = max(float(np.abs(out[keep][0].double().numpy() - st).max()), float(np.abs(out[keep][1].double().numpy() - sp).max()))
    d2 = max(float((out[keep][i] - out[3][i]).abs().max()) for i in (0, 1))
    C.check(d < 1e-5 and d2 < 1e-6 and int(rk.sum()) == 16, "4. the learner's aim scores on {} mixed rows ({} rocket rows) against the game side's: largest "
            "difference {:.1e}; worked out 3 rows at a time {:.1e}".format(k, int(rk.sum()), d, d2))


def hit_lesson():
    import torch
    from torch.nn import functional as F
    from teacher.train import cf_loss30f as CF
    import cf_aim as CA
    T, n, k = 3, 4, 6
    A = torch.zeros(T, n, 13, dtype=torch.long)
    t_, i_ = torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([0, 1, 2, 3, 0, 1])
    A[t_, i_, 3], A[t_, i_, 4] = torch.arange(k), torch.arange(k) * 2
    hits = torch.zeros(k, CA.NT, CA.NP)
    hits[0, 0, 0] = hits[3, 3, 6] = hits[4, 4, 8] = 1.0      # (the cells he played on rows 0, 3 and 4: something dealt)
    hits[1, 5, 5] = 1.0                                      # (another cell's: not his)
    lag = torch.tensor([2, 2, 2, 2, 3, 2])
    efp = torch.randn(T, n, 9, 1)
    rows = dict(t=t_, i=i_, hits=hits, weapon=torch.zeros(k, dtype=torch.long), kind=torch.full((k,), CA.KIND_ROCKET), lag=lag,
                rocket=dict(dealt=torch.full((k, CA.NT, CA.NP), 77, dtype=torch.uint8)))
    X = dict(efp=efp, rows=dict(aim=rows), A=A, wgt=torch.ones(T, n))
    loss, out = CF.efp_lesson(SimpleNamespace(f30_efp_w=1.0), X)
    q = torch.tensor([0, 1, 2, 3, 5])                        # (row 4 leaves a frame later)
    y = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0])
    want = F.binary_cross_entropy_with_logits(efp[t_[q], i_[q], 0, 0], y)
    C.check(abs(float(loss) - float(want)) < 1e-6 and float(out["hit_n"]) == 5, "5. the brain's hit lesson on rocket rows: taught {} on the cells he played, the "
            "later shot left out (loss {:.6f}, worked out here {:.6f})".format(y.int().tolist(), float(loss), float(want)))


def time_lost():
    import torch
    from teacher.train import cf_loss30f as CF
    S = dict(view=[1, 1, 0, 1, 1, 1], dist=[100, 400, 100, 600, 300, 200], burst=[1, 1, 1, 1, 0, 1], again=[1, 0, 1, 1, 0, 1], again_done=[1, 1, 1, 1, 0, 1],
             dealt=[100, 0, 50, 80, 0, 40], own=[0, 20, 0, 0, 0, 0], kill=[0, 1, 0, 0, 0, 0], dw=[1.5] * 6, tw=[0.9] * 6)
    S = {k: torch.tensor(v, dtype=torch.float32) for k, v in S.items()}
    mine = torch.tensor([1, 1, 1, 1, 1, 0]).bool()
    r = CF.rocket_time(S, mine)
    want = (1.5 + (-0.18 - 1.0)) / 2
    none = CF.rocket_time(None, None)
    C.check(r["shots"] == 2 and abs(r["worth"] - want) < 1e-6 and r["again"] == 0.5 and abs(r["a_reload"] - want / 2) < 1e-6 and none["a_reload"] == 0,
            "6. the rocket time lost: {} of his rockets in view and near, mean worth {:.3f}, ready again with the enemy there {:.0%}: a reload costs {:.3f}; "
            "with none, 0".format(r["shots"], r["worth"], r["again"], r["a_reload"]))


def entropy():
    import torch
    from teacher.train import cf_loss30f as CF
    from teacher.train.ppo_epoch30 import rocket_fire_entropy
    T, N = 4, 3
    lg = torch.full((T, N, 2), 0.0)
    lg[..., 1] = 3.0
    lg.requires_grad_(True)
    ds = [None] * 13
    ds[CF.FIRE_J] = torch.distributions.Categorical(logits=lg)
    A = torch.zeros(T, N, 13, dtype=torch.long)
    wpn, kind, ready = torch.zeros(T, N, dtype=torch.long), torch.ones(T, N), torch.ones(T, N)
    wpn[0, 0], kind[1, 0], ready[2, 0] = 1, 0, 0
    from teacher import torch_policy as TP
    A[3, 0, CF.FIRE_J] = TP.KS_CODE
    u = SimpleNamespace(B_WPN=wpn, F30R=dict(kind=kind, ready=ready))
    e = rocket_fire_entropy(u, torch.arange(N), ds, A, [None] * 13)
    full = float(ds[CF.FIRE_J].entropy()[0, 1])
    e.sum().backward()
    C.check(bool((e[:, 0] == 0).all()) and bool(((e[:, 1:] - full).abs() < 1e-6).all()) and float(lg.grad[0, 1, 1]) < 0 and float(lg.grad[0, 0].abs().sum()) == 0,
            "7. the trigger's entropy: {:.3f} on ready rocket frames, 0 with another weapon, the trigger not asked, not ready or the finger locked; raising it "
            "lowers a 95% chance to fire".format(full))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    o = ap.parse_args()
    main_root = C.setup()
    G = reach(main_root, o.frames)
    asked_workers(G)
    chooser(main_root)
    size_cost(main_root)
    lesson_scores()
    hit_lesson()
    time_lost()
    entropy()
    C.finish()


if __name__ == "__main__":
    main()
