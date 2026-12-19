"""(3.0e, card 18; CLAUDE.md rule 8) The movement-and-aim part's version 2 (teacher/train/move_aim.py) and its plumbing, each against what
its name says. Feeds the decision: may 3.0e train with the aim and the trigger reading the weapon that will be in his hand, its row and
(W-128) the trigger's facts after the turn?

    python -m tests.e30.test_part_v2 [--frames 48] [--backup data/runs/start_30e_from_30d_backup/<the W-126 copy of before the change>]

1. His start save (data/runs/start_30e_from_30d/policy.pt): its part is version 2, its row and after-turn columns by name the game's
   (game/weapon_rows.py COLUMNS, AFTER_COLUMNS), every weapon-row weight zero; every other weight equal to the start save before the change
   (the backup); its adds equal the version-1 part's to the bit on 4,096 random cases (any row, any weapon). The control loaded into a
   network with a version-2 part plays its own version-1 adds to the bit (load_net zeroes the row weights); a version-2 file into a
   version-1 network is refused.
2. opt.pt: the group "move_aim" holds the part's 18 weights in its parameters' order, the twelve version-1 ones with the backup's moments
   to the bit, the six new ones at zero moments and step 0.
3. With the new weights set at random (not zero) on a real game (Campgrounds, 4 matches) through draw30.frame: a seat owning both, its
   weapon keys free: the rocket key and the railgun key drawn give different turn, pitch and fire scores; the railgun key held by the
   weapon keys' own hold (100 ms) gives the scores of "none" to the bit; the order of the random draws is kept (every other output
   equal, the dice's numbers equal).
4. The size cost's gradient on the per-weapon layers is exactly zero (and not on the hidden layers' row weights).
5. A real small rollout: his start save with the new weights at random plays a game against the control through the checks' player
   (checks/torch_seats.py's pre, draw30.frame with its log-probabilities), every frame stored as the trainer stores it (the keys, the
   weapon that played, its row and the facts after the turn in half precision); the learner's recomputation (move_aim.learn_scores on
   the stored numbers) gives every output's log-probability of what was played equal to the played one (the largest difference)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_30e_from_30d")


def randomise(part, seed=5, scale=0.3):
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in part.wrow.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)


def part1(main_root, backup):
    import torch
    import weapon_rows as WR
    from teacher import torch_policy as TP
    from teacher.train import move_aim as MA
    ck = torch.load(os.path.join(main_root, START, "policy.pt"), weights_only=False, map_location="cpu")
    old = torch.load(os.path.join(backup, "policy.pt"), weights_only=False, map_location="cpu")
    cfg = ck["move_aim"]
    row_keys = [k for k in ck["model"] if k.startswith("move_aim." + MA.ROW_PFX)]
    same = [k for k in old["model"] if not torch.equal(old["model"][k], ck["model"][k])]
    C.check(cfg.get("version") == 2 and tuple(cfg["row"]) == WR.COLUMNS and tuple(cfg["after"]) == WR.AFTER_COLUMNS[:WR.N_AFTER_AIM]
            and len(row_keys) == 6 and all(float(ck["model"][k].abs().max()) == 0.0 for k in row_keys) and not same
            and set(ck["model"]) - set(old["model"]) == set(row_keys),
            "1a. his start save: part version {}, the row's {} and the after-turn's {} columns the game's (but the rocket's own, ex_3.0_3's), {} row weights all zero; the "
            "weights that differ from before the change: {}".format(cfg.get("version"), len(cfg["row"]), len(cfg["after"]), len(row_keys), same))
    net2, _, _ = TP.load(ck)
    p2 = net2.move_aim
    p1 = MA.make(old["move_aim"])                            # (the start save before the change: its version-1 part, by its own weights)
    p1.load_state_dict({k[len("move_aim."):]: v for k, v in old["model"].items() if k.startswith("move_aim.")})
    g = torch.Generator().manual_seed(11)
    N = 4096
    z = torch.randn(N, 512, generator=g)
    p11 = MA.eleven(torch.stack([torch.randint(0, 3, (N,), generator=g), torch.randint(0, 3, (N,), generator=g),
                                 torch.randint(0, 3, (N,), generator=g), torch.randint(0, 2, (N,), generator=g)], -1))
    td, pd = torch.randn(N, generator=g) * 5, torch.randn(N, generator=g) * 3
    row = torch.randn(N, WR.WIDTH, generator=g)
    aft = torch.randn(N, len(cfg["after"]), generator=g)
    wpn = torch.randint(0, 9, (N,), generator=g)
    with torch.no_grad():
        eq = (torch.equal(p2.keys_add(z), p1.keys_add(z)) and torch.equal(p2.aim_add(z, p11, row, wpn), p1.aim_add(z, p11))
              and torch.equal(p2.fire_add(z, p11, td, pd, row, wpn, aft), p1.fire_add(z, p11, td, pd)))
    C.check(eq, "1b. the version-2 part with its row weights at zero adds what the version-1 part adds, to the bit ({} random cases, any "
            "row and weapon)".format(N))
    ctl = torch.load(os.path.join(main_root, START, "control_30d_end.pt"), weights_only=False, map_location="cpu")
    netc, _, _ = TP.load(ctl)
    netx, _, _ = TP.load(ck)
    randomise(netx.move_aim)
    TP.load_net(netx, ctl["model"])
    with torch.no_grad():
        eqc = (torch.equal(netx.move_aim.aim_add(z, p11, row, wpn), netc.move_aim.aim_add(z, p11))
               and torch.equal(netx.move_aim.fire_add(z, p11, td, pd, row, wpn, aft), netc.move_aim.fire_add(z, p11, td, pd)))
    refused = False
    try:
        TP.load_net(netc, ck["model"])
    except ValueError:
        refused = True
    C.check(eqc and refused and netc.move_aim.version == 1,
            "1c. the control (version 1) loaded into a network whose part is version 2 with row weights at random adds its own version-1 "
            "adds to the bit: {}; a version-2 file into a version-1 network refused: {}".format(eqc, refused))
    return ck


def part2(main_root, backup, ck):
    import torch
    from teacher.train import move_aim as MA
    o = torch.load(os.path.join(main_root, START, "opt.pt"), weights_only=False, map_location="cpu")
    ob = torch.load(os.path.join(backup, "opt.pt"), weights_only=False, map_location="cpu")
    gi = 3 + list(o["names"]).index("move_aim")
    ids, idb = o["param_groups"][gi]["params"], ob["param_groups"][gi]["params"]
    part = MA.make(ck["move_aim"])
    shapes = [tuple(p.shape) for p in part.parameters()]
    ok_shape = [tuple(o["state"][i]["exp_avg"].shape) for i in ids] == shapes
    ok_old = all(torch.equal(o["state"][i][m], ob["state"][j][m]) for i, j in zip(ids[:12], idb) for m in ("exp_avg", "exp_avg_sq", "step"))
    ok_new = all(float(o["state"][i]["exp_avg"].abs().max()) == 0 and float(o["state"][i]["exp_avg_sq"].abs().max()) == 0
                 and float(o["state"][i]["step"]) == 0.0 for i in ids[12:])
    C.check(len(ids) == 18 and ok_shape and ok_old and ok_new and len(idb) == 12,
            "2. opt.pt's group move_aim: {} weights in the part's order (shapes match: {}), the twelve old ones' moments as before: {}, "
            "the six new at zero moments and step 0: {}".format(len(ids), ok_shape, ok_old, ok_new))


def part3(E, ck):
    import numpy as np
    import torch
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    net, _, _ = TP.load(ck)
    part = net.move_aim
    randomise(part)
    env = E.new_game("campgrounds", 4, 7)
    env.observe()
    a0 = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
    a0[:, :3] = (1, 1, 0)
    a0[:, 3], a0[:, 4] = len(E.TURN) // 2, len(E.PITCH) // 2
    for _ in range(6):
        env.step(a0)
    n = env.n
    env.has[:] = True
    env.ammo[:] = E.AMMO_MAX
    env.weapon[:] = E.LG
    env.wkey_hold[:] = 10
    env.observe()
    NA = sum(TP.ACTION_DIMS)
    g0 = torch.Generator().manual_seed(3)
    base = torch.randn(n, NA, generator=g0)
    z = torch.randn(n, 512, generator=g0)
    W0 = sum(TP.ACTION_DIMS[:6])
    TT = torch.tensor(np.asarray(E.TURN, np.float32))
    PT = torch.tensor(np.asarray(E.PITCH, np.float32))

    def run(key, hold):
        env.wkey_hold[:] = hold
        lg = base.clone()
        lg[:, W0:W0 + 10] = -1e9
        lg[:, W0 + key] = 0.0
        grp = [D.Group(lg, z.clone(), part, torch.arange(n), torch.ones(n, dtype=torch.bool), 0.5)]
        out = D.frame(grp, env, np.ones(n, bool), torch.zeros(n, 2, dtype=torch.float64), torch.ones(n, dtype=torch.bool),
                      __import__("dice").SeatDice.made(n, 9), TT, PT, log_probs=True,
                      rows=env.wrows, aims=env.waim)
        return out, out["groups"][0].logits
    o_rl, l_rl = run(1 + E.RL, 10)
    o_rg, l_rg = run(1 + E.RG, 10)
    o_held, l_held = run(1 + E.RG, 0)
    o_none, l_none = run(0, 10)
    s = 0
    t0, t1, f0 = sum(TP.ACTION_DIMS[:3]), sum(TP.ACTION_DIMS[:5]), sum(TP.ACTION_DIMS[:5])
    diff_aim = float((l_rl[s, t0:t1] - l_rg[s, t0:t1]).abs().max())
    diff_fire = float((l_rl[s, f0:f0 + 2] - l_rg[s, f0:f0 + 2]).abs().max())
    C.check(o_rl["wpn"][s] == E.RL and o_rg["wpn"][s] == E.RG and diff_aim > 1e-3 and diff_fire > 1e-4,
            "3a. the new weights at random, a seat owning both, its weapon keys free: the rocket key and the railgun key give different "
            "turn and pitch scores (largest difference {:.4f}) and fire scores ({:.4f})".format(diff_aim, diff_fire))
    held_eq = torch.equal(l_held[:, :W0], l_none[:, :W0]) and np.array_equal(o_held["wpn"], o_none["wpn"])
    other = [j for j in range(len(TP.ACTION_DIMS)) if j != 6]
    draws_eq = all(torch.equal(o_rl["act"][:, j], o_rg["act"][:, j]) or j in (3, 4, 5) for j in other) and torch.equal(o_rl["lean"], o_rg["lean"])
    C.check(held_eq and o_held["wpn"][s] == E.LG and draws_eq,
            "3b. the railgun key held by the weapon keys' own hold: the weapon {} (the lightning gun kept) and the movement, aim and fire "
            "scores equal those of no key to the bit: {}; every draw but turn, pitch and fire equal between the rocket and the railgun "
            "keys, the dice's leans equal: {}".format(E.WEAPONS[o_held["wpn"][s]], held_eq, draws_eq))
    return part


def part4(part):
    import torch
    import weapon_rows as WR
    from teacher.train import move_aim as MA
    g = torch.Generator().manual_seed(21)
    N = 512
    z = torch.randn(N, 512, generator=g)
    p11 = MA.eleven(torch.stack([torch.randint(0, 3, (N,), generator=g)] * 3 + [torch.randint(0, 2, (N,), generator=g)], -1))
    td, pd = torch.randn(N, generator=g), torch.randn(N, generator=g)
    row, aft = torch.randn(N, WR.WIDTH, generator=g), torch.randn(N, len(part.after_cols), generator=g)
    part.zero_grad()
    cost = part.size_cost(z, p11, td, pd, row=row, after=aft)
    cost.backward()
    w = part.wrow
    zero = all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in (w.aim_w, w.aim_b, w.fire_w, w.fire_b))
    live = all(p.grad is not None and float(p.grad.abs().max()) > 0 for p in (w.aim_in, w.fire_in))
    C.check(zero and live, "4. the size cost ({:.4g}): its gradient on the per-weapon layers (aim_w, aim_b, fire_w, fire_b) exactly 0: {}; on "
            "the hidden layers' row weights not 0: {}".format(float(cost), zero, live))


def part5(E, main_root, frames):
    import numpy as np
    import torch
    from checks.torch_seats import TorchSide
    from teacher import btoken, head2 as head2_
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    from teacher.train import move_aim as MA
    he = TorchSide(os.path.join(main_root, START, "policy.pt"))
    op = TorchSide(os.path.join(main_root, START, "control_30d_end.pt"))
    randomise(he.part, seed=31)
    env = E.new_game("campgrounds", 4, 13)
    n = env.n
    sides = [(np.arange(0, n, 2), he), (np.arange(1, n, 2), op)]
    for seats, s in sides:
        s.start(len(seats))
    groups, _, done, _ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    TT = torch.tensor(np.asarray(E.TURN, np.float32))
    PT = torch.tensor(np.asarray(E.PITCH, np.float32))
    lean = torch.zeros(n, 2, dtype=torch.float64)
    from dice import SeatDice
    rec = dict(lg=[], z=[], act=[], kp=[], wpn=[], row=[], after=[], fin=[], lps=[])
    for t in range(frames):
        kf_ = head2_.np_kf_end(env)
        xl = env.legs_prep()
        pz, zz = btoken.pose_from_env(env, "campgrounds")
        grp = []
        for seats, s in sides:
            lg, zl = s.pre(s.statement.flatten(groups)[seats], xl[seats], pz[seats], zz[seats], kf_[seats], env.tabsent[seats],
                                   dice=__import__("dice").SeatDice.of(env.seat_dice()).rows(torch.from_numpy(seats)))
            if s is he:
                rec["lg"].append(lg.clone())
                rec["z"].append(zl.clone())
            grp.append(D.Group(lg, zl, s.part, torch.from_numpy(seats), torch.ones(len(seats), dtype=torch.bool), s.r))
        reset = torch.from_numpy(np.asarray(env.hp[:n]) <= 0) | (t == 0)
        with torch.no_grad():
            out = D.frame(grp, env, np.asarray(env.script)[:n] == 0, lean, reset, SeatDice.of(env.seat_dice()), TT, PT, log_probs=True,
                          rows=env.wrows, aims=env.waim)
        lean = out["lean"]
        g0 = out["groups"][0]
        hs = sides[0][0]
        rec["act"].append(g0.own.clone())
        rec["kp"].append(torch.from_numpy(out["keys"][hs]).to(torch.int8))
        rec["wpn"].append(torch.from_numpy(out["wpn"][hs]).to(torch.int8))
        rec["row"].append(out["row"][torch.from_numpy(hs)].half())
        rec["after"].append(out["after"][torch.from_numpy(hs)][:, :len(he.part.after_cols)].half())   # (its own: the game's first five, as 1a)
        rec["fin"].append(g0.logits.clone())
        rec["lps"].append(torch.stack(g0.lps, -1))
        a = np.zeros((n, len(E.ACTION_DIMS) + 1), np.int64)
        for i, (seats, s) in enumerate(sides):
            a[seats] = s.post(out["act"][out["groups"][i].rows])
        groups, _, done, _ = env.step(a)
    S = {k: torch.stack(v) for k, v in rec.items()}
    with torch.no_grad():
        re = MA.learn_scores(he.part, S["lg"], S["z"], MA.eleven(S["kp"]).float(), S["act"][..., 3], S["act"][..., 4], TT, PT,
                             row=S["row"].float(), wpn=S["wpn"].long(), after=S["after"].float())
        lp_re = torch.stack([d.log_prob(S["act"][..., j]) for j, d in enumerate(TP.dists(re))], -1)
        one = torch.stack([MA.learn_scores(he.part, S["lg"][t], S["z"][t], MA.eleven(S["kp"][t]).float(), S["act"][t, :, 3],
                                           S["act"][t, :, 4], TT, PT, row=S["row"][t].float(), wpn=S["wpn"][t].long(),
                                           after=S["after"][t].float()) for t in range(frames)])
    err = float((lp_re - S["lps"]).abs().max())
    err_sc = float((re - S["fin"]).abs().max())
    err_one = float((one - S["fin"]).abs().max())
    seen = int((S["after"][..., 4] > 0.5).sum())
    C.check(err_one == 0.0 and err < 1e-5,
            "5. a real small rollout ({} frames x {} of his seats, his part's new weights at random): the learner's recomputation from the "
            "stored numbers, frame by frame, gives the played scores to the bit (largest difference {:.3g}); all frames at once (the "
            "learner's [T, seats] shape) every played output's log-probability within {:.3g} of the played one (the scores {:.3g}: float32 "
            "sums in another order); frames with the crosshair on the point after the turn {}; weapons that played {}".format(
                frames, len(sides[0][0]), err_one, err, err_sc, seen, sorted(set(S["wpn"].flatten().tolist()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--backup", default=os.path.join("data", "runs", "start_30e_from_30d_backup", "20261211_165326"))
    o = ap.parse_args()
    main_root = C.setup()
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    backup = os.path.join(main_root, o.backup) if not os.path.isabs(o.backup) else o.backup
    ck = part1(main_root, backup)
    part2(main_root, backup, ck)
    part = part3(E, ck)
    part4(part)
    part5(E, main_root, o.frames)
    C.finish()


if __name__ == "__main__":
    main()
