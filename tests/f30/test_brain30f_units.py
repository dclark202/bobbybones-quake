"""(3.0f S4b; CLAUDE.md rule 8) The names of stage S4b that need no game to test, each against what it says (seconds):

    python -m tests.f30.test_brain30f_units

1. fill (teacher/fill30f.py) writes exactly its named placeholders of the situation block and the enemy's rows (by the game's names), value
   and known flag, and nothing else; every placeholder is either filled here or one of the every-frame part's 18 (stage S4a's); the values:
   "he has me in view while I cannot see him" 0 while I see him; the next appearance's turn and pitch from the tick's facing to the view
   now; the margin and damage in their units; who he is going for from the readout's own odds.
2. The price accumulator: its feed is how much more a weapon he lacks would deal than his best usable one; it fades by exp(-0.025 / 60) a
   frame alive, to exp(-1) of itself after a minute alive with no enemy in view; it is carried through a death unchanged; 0 at a game's
   start; the input is 0 for a weapon he has with ammo and for a weapon the map lacks. The stack short: max(0, - margin) at a lost fight.
3. The rail target's floor (teacher/head2_train.py target_floor): at a price of 0 the pull equals the plain floor's to the bit (a number and
   a [B, 1] floor); above 0, 0.05 on the railgun target only.
4. The constants copied from the game: the rail target is INTENTS' "RG", the enemy, mega and red armor targets; the tracker's AMMO_MAX and
   W_REFIRE; the lethal stack (game/brain_truth_30f.py lethal_np) against would_kill by brute force on a grid of stacks.
5. The tracker's labels of the moment (now30f): "out of ammo or nearly" by its threshold, "in view and turned toward me" asked only unseen,
   ammo asked only where he owns the weapon.
6. The brain's shot count: belief.seq's counts (shot_counts) equal State's frame by frame across a reset.
7. The item picker's and the lever's item facts find the route travel times by name in the save's input list."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def t_fill():
    import enemy_rows as ER
    import situation as SI
    from teacher import ahead as ahead_
    from teacher import fill30f as F
    from teacher import tracker as tracker_
    n = 4
    rng = np.random.default_rng(3)
    sit, sk = np.full((n, SI.WIDTH), 7.0, np.float32), np.full((n, SI.WIDTH), 7.0, np.float32)
    er, ek = np.full((n, 9, ER.WIDTH), 7.0, np.float32), np.full((n, 9, ER.WIDTH), 7.0, np.float32)
    L = ahead_.layout(17, race=True)
    ans = dict(ahead=rng.normal(size=(n, L["d"])), ahead_x=rng.normal(size=(n, ahead_.X30F_D)), ah_L=L,
               trk=rng.random((n, 18)), trk_x=rng.random((n, len(tracker_.OUTS30F))))
    ans["ahead_x"][0, 5:8] = (0.0, 2.0, 0.0)                 # straight to his left at the tick
    ans["ahead_x"][1, 5:8] = (1.0, 0.0, -1.0)                # ahead and 45 degrees down
    known = np.array([True, True, True, False])
    seen = np.array([False, False, True, False])
    yaw_tick = np.array([10.0, 30.0, 0.0, 0.0])
    yaw_now = np.array([10.0, 30.0, 0.0, 0.0])
    pitch_now = np.array([0.0, 10.0, 0.0, 0.0])
    F.fill(sit, sk, er, ek, ans, known, seen, yaw_now, pitch_now, yaw_tick)
    fj = [SI.IX[nm] for nm in F.SIT_FILLED]
    other = [j for j in range(SI.WIDTH) if j not in fj]
    C.check(bool((sit[:, other] == 7.0).all() and (sk[:, other] == 7.0).all()),
            "1. fill: the situation block's {} other columns untouched".format(len(other)))
    C.check(bool((sk[:3][:, fj] == 1.0).all() and (sk[3][fj] == 0.0).all() and (sit[3][fj] == 0.0).all()),
            "1. fill: its {} columns known where the brain answered, 0 and unknown elsewhere".format(len(fj)))
    ej = [ER.IX[nm] for nm in F.ER_FILLED]
    eo = [j for j in range(ER.WIDTH) if j not in ej]
    C.check(bool((er[..., eo] == 7.0).all() and (ek[..., eo] == 7.0).all() and (ek[:3][..., ej] == 1.0).all()),
            "1. fill: the enemy's rows: only 'in his possession' and 'his ammo for it' written, every weapon's row")
    efp = [nm for nm in SI.PLACEHOLDERS if nm.startswith(("the brain: the worth of", "the brain: a shot now would hit"))]
    C.check(set(SI.PLACEHOLDERS) == set(F.SIT_FILLED) | set(efp) and len(efp) == 18 and len(F.SIT_FILLED) == 17,
            "1. fill: the block's 35 placeholders are its 17 and the every-frame part's 18 (left for S4a)")
    ix = SI.IX
    C.check(abs(sit[0, ix["the brain: where he next appears, turn"]] - 0.5) < 1e-6
            and abs(sit[1, ix["the brain: where he next appears, pitch"]] - (45.0 - 10.0) / 90.0) < 1e-6,
            "1. fill: the next appearance's turn (straight left: +90 degrees, 0.5) and pitch (45 down seen from 10 down: 35 / 90)")
    C.check(sit[2, ix["the brain: he has me in view while I cannot see him"]] == 0.0
            and abs(sit[0, ix["the brain: he has me in view while I cannot see him"]] - ans["trk_x"][0, tracker_.X_AIMS]) < 1e-6,
            "1. fill: 'he has me in view while I cannot see him' is 0 while I see him, the tracker's chance otherwise")
    z = ans["ahead"][:, 15:32]
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    C.check(np.allclose(sit[:3, ix["the brain: he is coming for me"]], p[:3, 8], atol=1e-6)
            and np.allclose(sit[:3, ix["the brain: the fight's margin"]], np.clip(ans["trk_x"][:3, tracker_.X_MARGIN] / 2.0, -4, 4), atol=1e-6)
            and np.allclose(er[:3, :, ER.IX[F.ER_FILLED[0]]], ans["trk_x"][:3, :9], atol=1e-6),
            "1. fill: 'coming for me' the readout's odds of the target 'the enemy'; the margin / 200; the bag the tracker's chances")


def t_price():
    from teacher import fill30f as F
    n = 3
    has = np.zeros((n, 9), bool)
    has[:, 3] = has[:, 8] = True                             # the machine gun and the gauntlet
    ammo = np.zeros((n, 9))
    ammo[:, 3] = 100
    has[1, 1], ammo[1, 1] = True, 5                          # seat 1 has the rail loaded
    has[2, 2], ammo[2, 2] = True, 0                          # seat 2 owns the lightning gun with no ammo
    est = np.zeros((n, 9))
    est[:, 3] = 10.0
    est[:, 1] = 40.0
    est[:, 2] = 25.0
    est[:, 0] = 5.0
    feed = F.price_feed(est, has, ammo)
    C.check(np.allclose(feed[0], [0.0, 30.0, 15.0]) and np.allclose(feed[1], [0.0, 0.0, 0.0]) and np.allclose(feed[2], [0.0, 30.0, 15.0]),
            "2. the price's feed: what a lacking weapon would deal over the best usable (rail 40 - mg 10 = 30, lightning 15; seat 1's "
            "best usable is its rail: nothing; an empty lightning gun is lacked): {}".format(feed.tolist()))
    st = np.zeros((n, 3))
    al, iv, gs = np.ones(n, bool), np.ones(n, bool), np.zeros(n, bool)
    st = F.price_step(st, est, has, ammo, al, iv, gs)
    C.check(np.allclose(st[0], (1 - F.RHO) * feed[0]), "2. one frame in view: (1 - rho) x the feed, rho = exp(-0.025 / 60)")
    s0 = st.copy()
    for _ in range(2400):
        st = F.price_step(st, est, has, ammo, al, ~iv, gs)
    C.check(np.allclose(st, s0 * np.exp(-1.0), rtol=1e-9), "2. a minute alive with no enemy in view: exp(-1) of itself ({:.6f})".format(
        float(st[0, 1] / s0[0, 1])))
    s1 = st.copy()
    for _ in range(400):
        st = F.price_step(st, est, has, ammo, ~al, iv, gs)
    C.check(np.array_equal(st, s1), "2. dead for 10 s (in view or not): carried unchanged")
    st = F.price_step(st, est, has, ammo, al, ~iv, np.array([True, False, False]))
    C.check(bool((st[0] == 0).all()) and bool((st[2] > 0).any()), "2. a game's start sets it to 0 (that seat only)")
    pin = F.price_input(np.ones((n, 3)), has, ammo, np.array([[True, True, True], [True, True, True], [True, False, True]]))
    C.check(np.array_equal(pin, np.array([[1, 1, 1], [1, 0, 1], [1, 0, 1]], float)),
            "2. the input: 0 for a weapon he has with ammo (seat 1's rail), 0 where the map lacks it (seat 2's rail), the state else")
    sh = F.short_step(np.zeros(n), np.array([True, False, True]), np.array([-50.0, -50.0, 30.0]), al, gs)
    C.check(np.allclose(sh, [(1 - F.RHO) * 50.0, 0.0, 0.0]), "2. the stack short: max(0, - the predicted margin) at a lost fight's close")


def t_floor():
    import torch
    from teacher import head2_train as HT
    g = torch.Generator().manual_seed(5)
    odds = torch.softmax(torch.randn(64, 17, generator=g) * 4.0, -1)
    odds[:10, 4] = 1e-5                                      # the plan never picks the rail there
    zero = torch.zeros(64)
    a = HT.pull_vec(odds, 2.0, 0.01)
    b = HT.pull_vec(odds, 2.0, HT.target_floor(0.01, zero))
    fl = torch.full((64, 1), 0.01)
    c = HT.pull_vec(odds, torch.full((64, 1), 2.0), fl)
    d = HT.pull_vec(odds, torch.full((64, 1), 2.0), HT.target_floor(fl, zero))
    C.check(torch.equal(a, b) and torch.equal(c, d), "3. the rail floor at a price of 0: the pull equal to the bit to the plain floor's "
            "(a number and a [B, 1] floor)")
    pr = torch.zeros(64)
    pr[:5] = 1.0
    e = HT.pull_vec(odds, 2.0, HT.target_floor(0.01, pr))
    rows, other = slice(0, 5), [j for j in range(17) if j != 4]
    want = (2.0 * torch.log(torch.clamp(odds[rows, 4], min=0.05))).half().float()
    C.check(torch.equal(e[rows, 4], want) and torch.equal(e[:, other], a[:, other]) and torch.equal(e[5:], a[5:])
            and float(e[0, 4]) > float(a[0, 4]),
            "3. above 0: the rail target's pull at the floor 0.05 ({:.2f} in place of {:.2f}) on those seats only, every other target "
            "unchanged".format(float(e[0, 4]), float(a[0, 4])))


def t_constants():
    import duel_env_ffa as E
    import brain_truth_30f as BT
    from inputs_weapon_choice import would_kill
    from teacher import fill30f as F
    from teacher import head2_train as HT
    from teacher import tracker as tracker_
    C.check(E.INTENTS.index("RG") == HT.RG_TARGET and E.INTENTS.index("EN") == F.EN_TARGET and E.INTENTS.index("MH") == F.MH_TARGET
            and E.INTENTS.index("RA") == F.RA_TARGET, "4. the targets' numbers are the game's INTENTS'")
    C.check(tuple(float(x) for x in E.AMMO_MAX) == tracker_.AMMO_MAX and np.allclose(E.W_REFIRE, tracker_.W_REFIRE),
            "4. the tracker's AMMO_MAX and W_REFIRE are the game's")
    hp = np.concatenate([np.arange(1, 260, 3.0), [0.5, 17.47, 99.9]])
    ar = np.concatenate([np.arange(0, 260, 3.0)[:len(hp) - 3], [0.0, 150.0, 33.3]])
    got = BT.lethal_np(hp, ar, E.ARMOR_ABSORB)
    bad = 0
    for h, a, L in zip(hp, ar, got):
        ok = bool(would_kill(np.array([h]), np.array([a]), np.array([L]), E.ARMOR_ABSORB)[0]) and not bool(
            would_kill(np.array([h]), np.array([a]), np.array([L - 1.0]), E.ARMOR_ABSORB)[0])
        bad += int(not ok)
    C.check(bad == 0, "4. lethal_np is the least whole damage that kills by would_kill on {} of {} stacks".format(len(hp) - bad, len(hp)))


def t_now():
    from teacher import tracker as tracker_
    IX = {c: i for i, c in enumerate(tracker_.NOW30F)}
    A = np.zeros((4, len(tracker_.NOW30F)))
    A[:, IX["trk_on"]] = 1
    A[:, IX["en_weapon"]] = 2                                # the lightning gun in his hand
    A[:, IX["en_has_lg"]] = 1
    A[:, IX["en_ammo_lg"]] = [19, 20, 150, 0]
    A[2, IX["en_weapon"]] = 1
    A[2, IX["en_ammo_rg"]] = 1
    A[:, IX["en_in_view"]] = [1, 0, 0, 0]
    A[:, IX["en_hp"]], A[:, IX["en_armor"]] = 100, 50
    Y, M = tracker_.now30f(A, IX)
    C.check(list(Y[:, tracker_.X_LOW]) == [1.0, 0.0, 1.0, 1.0],
            "5. 'out of ammo or nearly': lightning at 19 cells yes, 20 no; a rail with 1 slug yes; lightning at 0 yes")
    C.check(list(M[:, tracker_.X_AIMS]) == [False, True, True, True] and bool(M[:, tracker_.X_AMMO.start + 2].all())
            and not bool(M[:, tracker_.X_AMMO.start + 0].any()) and abs(Y[0, tracker_.X_ENS.start] - 1.5) < 1e-6,
            "5. 'in view and turned toward me' asked only while he cannot see the enemy; ammo asked where owned; the stack in hundreds")


def t_shots():
    import torch
    from teacher import belief as belief_
    L = belief_.layout30f(belief_.layout(12, hid=16, every=8))
    mod = belief_.make_module(L)
    with torch.no_grad():
        mod.shots.weight.copy_(torch.randn(mod.shots.weight.shape) * 0.3)
    T, B = 32, 3
    g = torch.Generator().manual_seed(1)
    x = torch.randn(T, B, 12, generator=g)
    sh = (torch.rand(T, B, 9, generator=g) < 0.2).float()
    done = torch.zeros(T, B)
    done[11, 1] = 1.0
    done[20, 0] = 1.0
    S = belief_.State(B, L, "cpu")
    out = []
    with torch.no_grad():
        for t in range(T):
            S.frame(mod, x[t], (t + 1) % 8 == 0, shots=sh[t])
            if (t + 1) % 8 == 0:
                out.append(S.s.clone())
            S.reset(done[t])
        q = belief_.seq(mod, x, done, torch.zeros(B, 16), 8, shots=sh)
    C.check(torch.allclose(torch.stack(out), q, atol=1e-6),
            "6. the shot count: the learner's belief.seq equals the rollout's State frame by frame across resets (max diff {:.2e})".format(
                float((torch.stack(out) - q).abs().max())))
    try:
        belief_.seq(mod, x, done, torch.zeros(B, 16), 8)
        refused = False
    except ValueError:
        refused = True
    C.check(refused, "6. a brain with the shot count refuses to run without the game's fr_shot")


def t_names():
    import torch
    from teacher import fightnet as fightnet_
    from teacher import head2_np as h2np
    main = C.main_checkout()
    ck = torch.load(os.path.join(main, "data", "runs", "start_30e_from_30d", "control_30d_end.pt"), weights_only=False, map_location="cpu")
    L = h2np.layout30f(ck["head2"], ck["input_names"])
    FL = fightnet_.layout30f(ck["fight22"]["layout"], ck["input_names"])
    names = [tuple(x) for x in ck["input_names"]]
    C.check([names[i] for i in L["x30f_cols"]] == [tuple(x) for x in h2np.X30F_OBS] and FL["x30f"]["obs_cols"] == L["x30f_cols"]
            and L["widths"]["x30f"] == 14 and FL["x30f"]["width"] == 44,
            "7. the item facts' route columns found by name ({}); the item picker's part 14 wide, the lever's 44".format(L["x30f_cols"]))


def t_losses():
    import torch
    from teacher import ahead as ahead_
    from teacher import tracker as tracker_
    g = torch.Generator().manual_seed(9)
    # the tracker: a module with the new readouts learns its labels from its trunk, the 18 old outputs untouched by the new layer's start
    L = tracker_.layout30f(dict(version=1, width=40, hid=32))
    mod = tracker_.make_module(L)
    X = torch.randn(512, 40, generator=g)
    Y = torch.zeros(512, len(tracker_.OUTS30F))
    Y[:, :9] = (X[:, :9] > 0).float()
    Y[:, tracker_.X_MARGIN] = X[:, 10]
    Y[:, tracker_.X_ENS] = (X[:, 11:12] + 2.0)
    M = torch.ones(512, len(tracker_.OUTS30F), dtype=torch.bool)
    o0 = mod(X).detach().clone()
    l0 = float(tracker_.loss30f(mod.both(X)[1], Y, M))
    opt = torch.optim.Adam(mod.parameters(), lr=3e-3)
    Y18, M18 = torch.zeros(512, 18), torch.zeros(512, 18, dtype=torch.bool)
    for _ in range(30):
        tracker_.learn(mod, opt, X.half(), Y18, M18, 3e-3, "cpu", g, mb=128, Y30=Y, M30=M)
    l1 = float(tracker_.loss30f(mod.both(X)[1], Y, M))
    L0 = {k: v for k, v in L.items() if k != "x30f"}
    C.check(l1 < 0.8 * l0 and torch.equal(o0, tracker_.make_module(L0)(X)),
            "8. the tracker's new readouts learn their labels through its trunk (loss {:.3f} -> {:.3f}); before learning its 18 outputs "
            "are those of a tracker without them".format(l0, l1))
    # the readout ahead: its new outputs learn the half-second place and the next appearance
    La = ahead_.layout30f(ahead_.layout(17, hid=32, inp=24, race=True))
    m = ahead_.make_module(24, La)
    x = torch.randn(64, 3, 24, generator=g)
    f05 = torch.randn(64, 3, 3, generator=g) * 0.3
    nd = torch.nn.functional.normalize(torch.randn(64, 3, 3, generator=g), dim=-1)
    y = (f05, torch.ones(64, 3), nd, torch.ones(64, 3), (torch.rand(64, 3, generator=g) < 0.5).float(), torch.ones(64, 3))
    l0, _, _ = ahead_.loss30f(m.x30f_out(x), La, y, ahead_.X30F_W, torch.ones(64, 3))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(200):
        l_, _, _ = ahead_.loss30f(m.x30f_out(x), La, y, ahead_.X30F_W, torch.ones(64, 3))
        opt.zero_grad()
        l_.backward()
        opt.step()
    C.check(float(l_) < float(l0) and torch.isfinite(l0), "8. the readout ahead's new outputs learn (loss {:.3f} -> {:.3f})".format(
        float(l0), float(l_)))


def main():
    C.setup()
    import duel_env_ffa  # noqa: F401  (the game's names on the path)
    t_fill()
    t_price()
    t_floor()
    t_constants()
    t_now()
    t_shots()
    t_names()
    t_losses()
    C.finish()


if __name__ == "__main__":
    main()
