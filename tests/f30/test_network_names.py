"""(3.0f, stage S4a; CLAUDE.md rules 8 and 20; BUILD.md S4's name tests) Each new part of 3.0f's network does what its name says: the side
part, the every-frame part, the weapon chooser, the old weapon scores' share and hold, the order of a frame (the body keys redrawn by the
coupling), the two triggers (the click trigger a copy to the bit, the forced-off frames), the game's readiness test, the loading of
older files, and the learner's recomputation. Feeds the decision: may stage S5 train these parts and stage S6 make 3.0f's start from
3.0d's end with them?

    python -m tests.f30.test_network_names [--frames 2000] [--map campgrounds]

Real frames: 3.0d's end (data/runs/start_30e_from_30d/control_30d_end.pt) converted (teacher/side30f.py convert_30f) plays a game of 4
matches against itself through the checks' player (checks/torch_seats.py), the side tables on, the counterfactual labels off; every frame
of the draw is read (draw30.frame's output and its groups).
 1. The click trigger equals 3.0d's fire to the bit: on every frame, every seat, for each click weapon (rockets, rail, shotgun, grenades)
    as the weapon in his hand: its two scores (side30f.click_base and move_aim.click_add) against 3.0d's end's (pi's fire rows and its
    version-1 part's fire add, on the same memory, keys and steps).
 2. A forced-off frame (a click weapon in his hand, fire_ready false) never fires and its fire output's log-chance is 0 exactly.
 3. The learner's recomputation (move_aim.learn_scores, version 3) from what the frame stored gives the played scores to the bit; the side
    features and the click trigger's base scores recomputed from the stored tables and the every-frame part's answers as read equal the
    played ones to the bit.
 4. fire_ready: on a game with the fire held down on every seat, a shot leaves on exactly the seat-frames fire_ready said (the game's own
    trigger, trig_shoots); the trainer's copy of the fingers' state (teacher/train/worker30.py fingers_of, Fingers) answers the same.
Made-up and single-frame checks:
 5. The side part's add to his memory is exactly zero at the start and nonzero once one weight is set; it then moves his memory.
 6. The every-frame part's gradient reaches none of his memory, the brain's token or any other part; its answers as read carry none back.
 7. The chooser: its score for the weapon in his hand lands on "press nothing" and on that weapon's key alike; a raised score for the rail
    raises the rail key's odds and leaves the other keys' odds among themselves unchanged; a key he cannot use stays "never" with the
    chooser's scores in; (3.0g G3) the weapon key's scores are the old ones plus the chooser's add (its held weapon's on "press nothing").
 8. (3.0g G3, the fade deleted) The old weapon scores learn: the weapon key's scores' gradient reaches pi's rows 107:117 and his memory.
 9. The coupling (side30f.couple): equal odds keep the first draw on every one of 100,000; unequal odds give an exact draw from the new
    odds (100,000 draws within 4.5 standard errors of each value's chance) and keep the first draw as often as the maximal coupling allows.
10. Loading: 3.0d's end loaded into the 3.0f network's shape plays as itself (f30_on false; its scores and memory on a frame equal to the
    control's to the bit); a 3.0f file is refused by a network without the side part; tables of other names are refused by name."""
import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from teacher.seat30f import died_of  # noqa: E402  (3.0f S6: the step before's deaths for the one seat runner)

SAVE_30D = os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt")


def bits(t):
    import torch
    a = t.detach().cpu().contiguous()
    iv = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16}.get(a.dtype)
    return a.view(iv) if iv is not None else a


def same(a, b):
    import torch
    return a.shape == b.shape and bool(torch.equal(bits(a), bits(b)))


def _tables_on(env):
    """the side tables on for every seat; the counterfactual labels (stage S2's, not read here) off where the game has the name"""
    import numpy as np
    vals = {"SIDE_TABLES": True}
    if "AIM_LABEL" in env.SEAT_AIM:
        vals["AIM_LABEL"] = False
    env.set_seat_values(np.arange(env.n), vals)


def real_frames(main_root, conv_path, mp, frames):
    """3.0d's end converted, against itself through the checks' player: every frame's draw checked (1, 2, 3)"""
    import numpy as np
    import torch
    import duel_env_ffa as E
    import checks.torch_seats as TS
    from teacher import side30f as SF
    from teacher import torch_policy as TP
    from teacher.train import draw30
    from teacher.train import move_aim as MA
    ck = torch.load(os.path.join(main_root, SAVE_30D), weights_only=False, map_location="cpu")
    part1 = MA.load(dict(config=ck["move_aim"], state={k[9:]: v for k, v in ck["model"].items() if k.startswith("move_aim.")}))
    env = E.new_game(mp, 4, 501)
    n = env.n
    _tables_on(env)
    side = TS.TorchSide(conv_path)
    drv = TS.TorchSeats([(np.arange(n), side)], mp)
    cap = {}
    real = draw30.frame

    def spy(*a, **k):
        o = real(*a, **k)
        cap["out"] = o
        return o
    draw30.frame = spy
    net, part = side.net, side.net.move_aim
    drv.start(env)
    groups, _, done, info_ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    st = dict(frames=0, seat_frames=0, click_bad=[0] * 4, click_n=[0] * 4, forced=0, forced_fire=0, forced_lp_bad=0, learn_bad=0,
              sf_bad=0, cb_bad=0, efp_bad=0, mask_rows=0)
    TT, PT = drv.TT, drv.PT
    for t in range(frames):
        a = drv.frame(env, groups, done=done, died=died_of(info_))
        o = cap["out"]
        g = o["groups"][0]
        z, base, f30 = g.z, g.base, g.f30
        kp = torch.from_numpy(np.asarray(o["keys"]))
        p11 = MA.eleven(kp)
        ti, pi_ = o["act"][:, 3], o["act"][:, 4]
        td, pd = TT[ti], PT[pi_]
        with torch.no_grad():
            pk = SF.pack(env, net.side.cfg["tables"], x=side.norm(drv.last[0]["obs"]), x_names=side.input_names)   # (S1b: with his own facts)
            trow = torch.from_numpy(pk[0])
            # 1. the click trigger against 3.0d's fire, each click weapon in his hand
            for ci, w in enumerate(SF.CLICK):
                wv = np.full(n, w, np.int64)
                wt = torch.from_numpy(wv)
                row = torch.from_numpy(np.asarray(env.wrows)[:, w].astype(np.float16).astype(np.float32))
                after = torch.from_numpy(draw30.after_turn_facts(env, env.waim, wv, ti.numpy(), pi_.numpy(), o["act"][:, 9].numpy()))
                rd = SF.reader_input(f30["sf"], trow[:, w])
                new, kind, fm = part.with_fire_v3(base, z, p11, td, pd, row, wt, after, rd, f30["click_base"], torch.ones(n, dtype=torch.bool))
                old = part1.with_fire(base, z, p11, td, pd)
                st["click_n"][ci] += n
                st["click_bad"][ci] += int((bits(new[:, 105:107]) != bits(old[:, 105:107])).any(-1).sum())
            # 2. the forced-off frames
            fm = o["fire_mask"]
            forced = ~fm
            st["forced"] += int(forced.sum())
            st["forced_fire"] += int((o["act"][forced, 5] != 0).sum())
            lp = TP.dists(g.logits)[5].log_prob(torch.zeros(n, dtype=torch.long))
            st["forced_lp_bad"] += int((bits(lp[forced]) != 0).sum())
            # 3. the learner's recomputation from what was stored
            ready = torch.from_numpy(o["ready"])
            rd = SF.reader_input(f30["sf"], o["row_full"])
            lg_l, kind_l, fm_l = MA.learn_scores(part, base, z, p11, ti, pi_, TT, PT, row=o["row"], wpn=torch.from_numpy(np.asarray(o["wpn"])),
                                                 after=o["after"], rd=rd, click_base=f30["click_base"], ready=ready)
            st["learn_bad"] += int((bits(lg_l) != bits(g.logits)).any(-1).sum()) + int((fm_l != fm).sum())
            tr, te, ts, tw = (torch.from_numpy(x) for x in side.last_side)   # (S6: the tables as played: the seat runner's, the brain's
            #                                                    placeholders filled; the learner stores these)
            sf2, _ = SF.side_inputs(net, tr, te, ts, f30["efp_r"], tw)
            st["sf_bad"] += int((bits(sf2) != bits(f30["sf"])).any(-1).sum())
            lg_pi = net.pi(z)
            st["cb_bad"] += int((bits(SF.click_base(part, z, lg_pi, net.pi)) != bits(f30["click_base"])).any(-1).sum())
        st["frames"] += 1
        st["seat_frames"] += n
        groups, _, done, info_ = env.step(a)
    draw30.frame = real
    return st


def name_checks(main_root, conv_path, mp):
    import numpy as np
    import torch
    import duel_env_ffa as E
    import checks.torch_seats as TS
    from teacher import policy_check as PC
    from teacher import side30f as SF
    from teacher import torch_policy as TP
    from teacher.train import draw30
    ck = torch.load(os.path.join(main_root, SAVE_30D), weights_only=False, map_location="cpu")
    ck3 = torch.load(conv_path, weights_only=False, map_location="cpu")
    env = E.new_game(mp, 2, 502)
    n = env.n
    _tables_on(env)
    side = TS.TorchSide(conv_path)
    side0 = TS.TorchSide(os.path.join(main_root, SAVE_30D))
    drv = TS.TorchSeats([(np.arange(n), side)], mp)
    drv.start(env)
    groups, _, done, info_ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    rng = np.random.default_rng(5)
    for _ in range(120):                                      # (a game under way: weapons picked up, the enemy met)
        a = drv.frame(env, groups, done=done, died=died_of(info_))
        groups, _, done, info_ = env.step(a)
    net = side.net
    x = torch.from_numpy(side.norm(side.statement.flatten(groups)))
    pose, zmap = TS.btoken.pose_from_env(env, mp)
    bt = torch.from_numpy(side.TOK.features(np.asarray(pose, np.float32), np.asarray(zmap))).float()
    xl = torch.from_numpy(np.asarray(env.legs_prep(), np.float32))
    with torch.no_grad():
        g2 = tuple(None if t is None else t.detach() for t in side.H2S.adds(net.head2))
    ab = torch.from_numpy(np.asarray(env.tabsent, bool))
    h0 = side.h.clone()
    pk = tuple(torch.from_numpy(v) for v in SF.pack(env, net.side.cfg["tables"], x=x.numpy(), x_names=side.input_names))   # (S1b: four)
    with torch.no_grad():
        lg_a, _, h_a = net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
        f30 = dict(net.f30)
    # 5. the side part's add
    sf = f30["sf"]
    add0 = net.side.mem(sf)
    C.check(bool((add0 == 0).all()) and float(sf.abs().sum()) > 0, "the side part's add to his memory is exactly zero at the start "
            "(the side features nonzero: sum |sf| {:.3f})".format(float(sf.abs().sum())))
    with torch.no_grad():
        w0 = net.side.mem.weight[0, 0].item()
        net.side.mem.weight[0, 0] = 0.05
        add1 = net.side.mem(sf)
        _, _, h_b = net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
        net.side.mem.weight[0, 0] = w0
    C.check(float(add1.abs().sum()) > 0 and not same(h_a, h_b), "one weight of the add set (0.05): the add is nonzero ({:.4f}) and his memory "
            "after the frame moves (largest change {:.2e})".format(float(add1.abs().sum()), float((h_a - h_b).abs().max())))
    # 6. the every-frame part's gradient
    hp = h0.clone().requires_grad_(True)
    btg = bt.clone().requires_grad_(True)
    net.zero_grad(set_to_none=True)
    efp = net.side.efp(hp, btg, *pk[:3])
    efp.sum().backward()
    own = [net.side.efp_out.weight, net.side.efp_out.bias]  # (its hidden layers' grads are 0 behind its last layer at zero)
    others = [nm for nm, p in net.named_parameters() if p.grad is not None and not nm.startswith("side.efp_") and float(p.grad.abs().sum()) > 0]
    C.check(hp.grad is None and btg.grad is None and all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in own) and not others,
            "the every-frame part's gradient: to its own layers only (his memory's grad {}, the token's {}, other parts reached {})".format(
                hp.grad, btg.grad, others[:4]))
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        net.side.efp_out.weight.fill_(0.01)                   # (answers nonzero: their reading carries no gradient back)
    lg_e, _, _ = net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
    lg_e.sum().backward()
    gr = [float(p.grad.abs().sum()) if p.grad is not None else 0.0 for nm, p in net.named_parameters() if nm.startswith("side.efp_")]
    C.check(max(gr) == 0.0, "the network's scores carry no gradient back into the every-frame part through its answers as read (largest {})".format(
        max(gr)))
    with torch.no_grad():
        net.side.efp_out.weight.zero_()
    net.zero_grad(set_to_none=True)
    # 7. the chooser on the weapon key
    held = f30["held"]
    lg_ = torch.randn(n, 145, dtype=torch.float32)
    cs = torch.zeros(n, 9)
    cs[:, :] = torch.arange(9, dtype=torch.float32) * 0.1 + 0.05
    out = SF.weapon_scores(lg_, cs, held)
    hw = held.argmax(-1)
    ar = torch.arange(n)
    ok_hold = bool(torch.equal(out[:, 107], lg_[:, 107] + cs[ar, hw])) and bool(torch.equal(out[ar, 108 + hw], lg_[ar, 108 + hw] + cs[ar, hw]))
    ok_rest = (bool(torch.equal(out[:, 108:117], lg_[:, 108:117] + cs)) and bool(torch.equal(out[:, :107], lg_[:, :107]))
               and bool(torch.equal(out[:, 117:], lg_[:, 117:])))
    C.check(bool((held.sum(-1) == 1).all()) and ok_hold and ok_rest, "the chooser's score of the weapon in his hand on 'press nothing' and on "
            "that weapon's key alike, each other weapon's on its own key, nothing elsewhere ({} seats, the weapons in hand {})".format(
                n, hw.tolist()))
    cs2 = torch.zeros(n, 9)
    cs2[:, 1] = 1.5
    p0 = torch.softmax(lg_[:, 107:117], -1)
    p1 = torch.softmax(SF.weapon_scores(lg_, cs2, held)[:, 107:117], -1)
    not_rail = [j for j in range(10) if j != 2]
    r0 = p0[:, not_rail] / p0[:, not_rail].sum(-1, keepdim=True)
    r1 = p1[:, not_rail] / p1[:, not_rail].sum(-1, keepdim=True)
    rail_held = held[:, 1] > 0
    C.check(bool((p1[~rail_held, 2] > p0[~rail_held, 2]).all()) and float((r0 - r1)[~rail_held].abs().max()) < 1e-6,
            "a raised chooser score for the rail (1.5): the rail key's odds up on every seat not holding it, the other keys' odds among "
            "themselves unchanged (largest change {:.1e})".format(float((r0 - r1)[~rail_held].abs().max())))
    with torch.no_grad():
        net.wkey_rule = TP.wkey_rule(ck3["statement"], ck3["obs_mean"], ck3["obs_var"])
        net.move_aim.v3.ch_out.weight.normal_(0.0, 2.0, generator=torch.Generator().manual_seed(3))   # (ex_3.0_3: centred, then bounded)
        lg_m, _, _ = net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
        usable = TP.wkey_usable(x, net.wkey_rule)
        masked = lg_m[:, 108:117][~usable]
        net.wkey_rule = None
        lg_01, _, _ = net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
        cs_now = net.f30["chooser"]
        net.move_aim.v3.ch_out.weight.zero_()
        lg_00, _, _ = net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
    C.check(int((~usable).sum()) > 0 and bool((masked == TP.WKEY_OUT).all()), "with the weapon keys' mask on and the chooser's scores in "
            "(its last layer random: adds from {:.2f} to {:.2f}), every key he cannot use is 'never' ({} such keys on this frame)".format(float(cs_now.min()), float(cs_now.max()), int((~usable).sum())))
    want = lg_00[:, 107:117] + torch.cat([(cs_now * held).sum(-1, keepdim=True), cs_now], -1)
    err7 = float((lg_01[:, 107:117] - want).abs().max())
    C.check(err7 < 1e-5 and float(cs_now.max() - cs_now.min()) > 0.5, "(3.0g G3) the weapon key's scores are the old ones plus the chooser's add (its held weapon's on 'press nothing'): "
            "largest difference {:.1e}".format(err7))
    # 8. (3.0g G3) the old weapon scores learn
    net.zero_grad(set_to_none=True)
    hq = h0.clone()
    lg_h, _, hh = net.step(x, hq, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
    lg_h[:, 107:117].sum().backward()
    gw = net.pi.weight.grad
    C.check(gw is not None and float(gw[107:117].abs().sum()) > 0.0 and float(net.pi.bias.grad[107:117].abs().sum()) > 0.0,
            "the old weapon scores learn: the weapon key's scores' gradient reaches pi's rows 107:117 (|grad| {:.3e})".format(
                float(gw[107:117].abs().sum()) if gw is not None else 0.0))
    C.check(net.gru.weight_hh.grad is not None and float(net.gru.weight_hh.grad.abs().sum()) > 0,
            "his memory gets the gradient through the weapon key's scores (|grad| of the memory's weights {:.3e})".format(
                float(net.gru.weight_hh.grad.abs().sum()) if net.gru.weight_hh.grad is not None else 0.0))
    net.zero_grad(set_to_none=True)
    # 10. loading
    net3 = PC.net_of(ck3)
    PC.load_net(net3, ck["model"])
    with torch.no_grad():
        lg_d, _, h_d = side0.net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab)
        lg_3, _, h_3 = net3.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab)
    C.check(net3.f30_on is False and net3.move_aim.v3_on is False and same(lg_d, lg_3) and same(h_d, h_3),
            "3.0d's end loaded into the 3.0f network's shape plays as itself: f30_on {}, its scores and memory on the frame equal to the "
            "control's to the bit".format(net3.f30_on))
    net1 = PC.net_of(ck)
    try:
        PC.load_net(net1, ck3["model"])
        refused = False
    except (ValueError, AssertionError):
        refused = True
    C.check(refused, "a 3.0f file is refused by a network without the side part and the version-3 block")
    bad = dict(net.side.cfg["tables"])
    bad["sit"] = list(bad["sit"])
    bad["sit"][3] = "something else"
    try:
        SF.pack(env, bad)
        refused = False
    except ValueError:
        refused = True
    C.check(refused, "tables whose columns are not the network's by name are refused (side30f.pack)")
    # 11. the body keys re-scored and redrawn in a frame (the keys' reading layer's bias set): the keys that will play asked again
    import keys_will_play as KWP
    from teacher.train import move_aim as MA
    cap = {}
    real = draw30.frame

    def spy(*a_, **k_):
        cap["out"] = real(*a_, **k_)
        return cap["out"]
    draw30.frame = spy
    moved = kept = bad_keys = bad_lg = 0
    with torch.no_grad():                                    # (the keys' head's last layer made 200 times larger for the test: 3.0d's keys
        k2 = net.move_aim.keys[2].weight.clone()             # add is about 0.02, too small for the reading layer to move a draw often)
        net.move_aim.keys[2].weight.mul_(200.0)
        net.move_aim.v3.read_keys.bias.copy_(torch.randn(net.move_aim.v3.read_keys.bias.shape, generator=torch.Generator().manual_seed(3)) * 2)
    for _ in range(40):
        acts = drv.frame(env, groups, done=done, died=died_of(info_))
        o_ = cap["out"]
        g_ = o_["groups"][0]
        k0, k1 = o_["keys0"], o_["act"][:, :3]
        moved += int((k0 != k1).any(-1).sum())
        kept += int((k0 == k1).all(-1).sum())
        want = KWP.keys_will_play(env, o_["act"].numpy(), who=np.asarray(env.script) == 0)
        bad_keys += int((np.asarray(o_["keys"]) != want).any(-1).sum())
        with torch.no_grad():
            rd = SF.reader_input(g_.f30["sf"], o_["row_full"])
            ks = net.move_aim.with_keys(g_.base, g_.z, rd)
        bad_lg += int((bits(ks[:, :9]) != bits(g_.logits[:, :9])).any(-1).sum())
        groups, _, done, info_ = env.step(acts)
    draw30.frame = real
    with torch.no_grad():
        net.move_aim.v3.read_keys.bias.zero_()
        net.move_aim.keys[2].weight.copy_(k2)
    C.check(moved > 0 and bad_keys == 0 and bad_lg == 0, "the body keys re-scored by the keys' reading layer (its bias set; the keys head's last layer x200) on 40 frames: "
            "redrawn on {} seat-frames, the first draw kept on {}; the keys that will play as the game's rule gives them for the redrawn keys "
            "(differ on {}); the body keys' final scores are the re-scored ones (differ on {})".format(moved, kept, bad_keys, bad_lg))
    return env


def coupling_checks():
    import torch
    from teacher import side30f as SF
    g = torch.Generator().manual_seed(9)
    N = 100000
    p0 = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64).expand(N, 3)
    x0 = torch.multinomial(p0, 1, True, generator=g).squeeze(-1)
    u = torch.rand(N, generator=g, dtype=torch.float64)
    same_ = SF.couple(x0, p0, p0.clone(), u)
    C.check(bool(torch.equal(same_, x0)), "the coupling with equal odds keeps the first draw on every one of {:,}".format(N))
    p1 = torch.tensor([0.6, 0.1, 0.3], dtype=torch.float64).expand(N, 3)
    x1 = SF.couple(x0, p0, p1, u)
    freq = torch.bincount(x1, minlength=3).double() / N
    se = (p1[0] * (1 - p1[0]) / N).sqrt()
    z = ((freq - p1[0]) / se).abs().max()
    kept = float((x1 == x0).double().mean())
    C.check(float(z) < 4.5 and abs(kept - float(torch.minimum(p0[0], p1[0]).sum())) < 0.01,
            "the coupling with other odds (0.2 0.5 0.3 -> 0.6 0.1 0.3): {:,} draws at {} (within {:.2f} standard errors of the new odds); the "
            "first draw kept on {:.4f} (the maximal coupling's {:.4f})".format(N, [round(float(f), 4) for f in freq], float(z), kept,
                                                                                float(torch.minimum(p0[0], p1[0]).sum())))


def ready_checks(mp, frames):
    """4. fire_ready against the game's own trigger, on real frames with the fire held down"""
    import numpy as np
    import duel_env_ffa as E
    import game_weapons as GW
    import keys_will_play as KWP
    from teacher.train.worker30 import Fingers, fingers_of
    env = E.new_game(mp, 4, 503)
    n = env.n
    _tables_on(env)
    rng = np.random.default_rng(7)
    env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    tot = dict(sf=0, ready=0, shots=0, bad=0, copy_bad=0)
    for t in range(frames):
        a = np.stack([rng.integers(0, d, n) for d in E.ACTION_DIMS], 1)
        a[:, 5] = 1
        a[:, 6] = np.where(rng.random(n) < 0.05, a[:, 6], 0)
        a[:, 8] = 0
        _, wpn = KWP.keys_will_play(env, a, weapon=True)
        ready = GW.fire_ready(env, wpn)
        rc = GW.fire_ready(Fingers([fingers_of(env)]), wpn)
        held_down = np.asarray(env.fire_last, bool).copy() if getattr(env, "fire_last", None) is not None else np.zeros(n, bool)
        env.step(a)
        on = held_down & (np.asarray(env.script) == 0)        # (the fire already down before the frame: it is down on it, the finger free or not)
        shots = np.asarray(env.trig_shoots, bool)
        tot["sf"] += int(on.sum())
        tot["ready"] += int((ready & on).sum())
        tot["shots"] += int((shots & on).sum())
        tot["bad"] += int(((ready != shots) & on).sum())
        tot["copy_bad"] += int((rc != ready).sum())
    C.check(tot["bad"] == 0 and tot["shots"] > 0 and tot["copy_bad"] == 0,
            "fire_ready on {} seat-frames with the fire held down: {} said ready, {} shots left by the game's own trigger, {} differ; the "
            "trainer's copy of the fingers' state differs on {}".format(tot["sf"], tot["ready"], tot["shots"], tot["bad"], tot["copy_bad"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--map", default="campgrounds")
    o = ap.parse_args()
    main_root = C.setup()
    import torch
    from teacher import side30f as SF
    torch.set_num_threads(1)
    work = tempfile.mkdtemp(prefix="v3names_")
    conv = os.path.join(work, "start_30f_test.pt")
    from teacher.train.make_start_30gnc import f30_shape  # (S6: a 3.0f network holds the brain's new readouts its seat runner fills from)
    torch.save(f30_shape(torch.load(os.path.join(main_root, SAVE_30D), weights_only=False, map_location="cpu")), conv)
    import settings
    settings.use(settings.DEFAULT)
    coupling_checks()
    ready_checks(o.map, 600)
    name_checks(main_root, conv, o.map)
    st = real_frames(main_root, conv, o.map, o.frames)
    C.check(all(b == 0 for b in st["click_bad"]) and all(c >= 2000 for c in st["click_n"]),
            "the click trigger against 3.0d's end's fire on {} real frames ({} seat-frames), each click weapon in his hand (rockets, rail, "
            "shotgun, grenades: {} seat-frames each): the two scores differ on {}".format(st["frames"], st["seat_frames"], st["click_n"],
                                                                                         st["click_bad"]))
    C.check(st["forced"] > 0 and st["forced_fire"] == 0 and st["forced_lp_bad"] == 0,
            "{} forced-off seat-frames: fired on {}; the fire output's log-chance of 'hold' not exactly 0 on {}".format(
                st["forced"], st["forced_fire"], st["forced_lp_bad"]))
    C.check(st["learn_bad"] == 0 and st["sf_bad"] == 0 and st["cb_bad"] == 0,
            "the learner's recomputation on {} seat-frames: the scores (move_aim.learn_scores) differ from the played on {}, the side features "
            "recomputed from the stored tables on {}, the click trigger's base scores on {}".format(st["seat_frames"], st["learn_bad"],
                                                                                                st["sf_bad"], st["cb_bad"]))
    C.finish()


if __name__ == "__main__":
    main()
