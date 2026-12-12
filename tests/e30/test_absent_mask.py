"""(3.0e, change 19; CLAUDE.md rule 8) ABSENT_TARGET_MASK: a target that leads nowhere for him for the whole round is never drawn. The
game's one answer (game/game_targets_route.py target_absent, the condition _trip_goal reads), made by observe() beside his inputs
(tabsent), and the one mask of his target scores (teacher/torch_policy.py target_mask / absent_mask) in the rollout's draw (Policy.step),
the learner's recomputation (teacher/train/ppo_prep30.py seq_pass), the item picker's own term (teacher/train/ppo_loss30.py), the checks'
player and the server's (checks/torch_seats.py TorchSide.pre, TracedStep), each its network's own (ABSENT_TARGET_MASK in its saved block;
3.0d's end, the control and the league's older files unmasked). Feeds the decision: may 3.0e restart with his targets masked (does the
mask take out exactly the targets that lead nowhere for the whole round, and nothing else)?

    python -m tests.e30.test_absent_mask [--frames 3000]

1. the game's answer against the truth made apart from it, on every frame of --frames on Lost World (no railgun), Campgrounds (no second
   yellow armor) and Toxicity (every item), each with match 0 played as a round without lightning and plasma, a seat of match 1 with
   LG_PG_IN_GAME false and the other matches the real game, later rounds drawn with or without the two at 0.5, random actions: for every seat and target, absent equals "no item of the
   kind exists for him" (the map's items by kind, as the route goals are made, less the items lgpg_absent takes from him) or "a holding
   place past the map's"; observe()'s tabsent is target_absent; every 50th frame _trip_goal from where each seat stands gives -1 for
   exactly the absent item and holding-place targets; a target whose item is taken (every item of the kind gone) is not absent; his
   inputs: "nearest railgun: exists" and "nearest lightning gun: exists" are 1 - absent on every frame, while the second yellow armor
   (and the mega, the red armor, the rocket launcher, the first yellow armor, the holding places) has no such input (its travel time,
   0 where it is absent, is printed beside its value where it is not): his inputs do not carry the answer for every target, so it is
   shipped beside them;
2. the mask on the network: TP.load sets absent_on from the block (his start save true; the control, 3.0d's end false); on real frames
   (the checks' player, his start save against the control, Lost World without lightning and plasma, Campgrounds): every absent target's
   score out of Policy.step exactly ABSENT_OUT, every other score equal to the unmasked step's to the bit; a network whose mask is off
   gives the same scores with or without the array, to the bit; a network whose mask is on refuses a frame without the array;
3. the draws: a million of the frame's draw (draw30.frame) and a million of the held draw's Gumbel pick, from the checks' player's final
   scores (after the pull and the lever) of the frame and seat where the lightning gun target had its largest chance unmasked: the
   absent targets 0 times;
4. the server's trace (TracedStep, the array an argument): its logits equal the eager step's to the bit with the absent targets at
   ABSENT_OUT; the array is in the trace's key;
5. the learner and the item picker's term: seq_pass's source masks its final scores by TP.absent_mask on pol.absent_of(the stored
   array); ppo_loss30's head term by TP.target_mask(lmx_, pol.hold_targets, the same array); target_mask on random scores: the holding
   places (hold false) and the absent targets at "never", every other score to the bit."""
import argparse
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_30e_from_30d")
SAVE_30D = os.path.join("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")
MAPS = ("lostworld", "campgrounds", "toxicity")


def kind_truth(env, E):
    """[seats, len(INTENTS)] bool made apart from target_absent: the item kinds with no item for the seat (the map's items labelled as
    _setup_routes labels them, the second yellow armor the map's second; less the items lgpg_absent takes from him) and the holding
    places past the map's"""
    import numpy as np
    n, I = env.n, E.INTENTS
    labels, ya = [], 0
    for spec in env.item_def:
        lab = spec[4] if spec[4] in E.ROUTE_ITEMS else (E.WEAPONS[int(spec[1])].upper() if spec[0] == "wp" else None)
        if lab == "YA":
            ya += 1
            lab = "YA" if ya == 1 else ("YA2" if ya == 2 else None)
        labels.append(lab)
    gone = env.lgpg_absent()                                 # [seats, items]
    out = np.zeros((n, len(I)), bool)
    for k, lab in enumerate(I):
        if lab in E.ROUTE_ITEMS:
            mine = np.array([lb == lab for lb in labels], bool)
            out[:, k] = (mine[None, :] & ~gone).sum(1) == 0
        elif k >= E.HOLD_INTENT:
            out[:, k] = (k - E.HOLD_INTENT) >= len(env.hold_pos)
    return out


def part1(E, frames, rng):
    import numpy as np
    I = E.INTENTS
    cols = {nm: k for k, (g, nm) in enumerate(E.STATEMENT)}
    c_rg, c_lg, c_ya2 = cols["nearest railgun: exists"], cols["nearest lightning gun: exists"], cols["second yellow armor: travel time"]
    item_t = [k for k in range(1, len(I)) if I[k] in E.ROUTE_ITEMS]
    hold_t = [k for k in range(E.HOLD_INTENT, len(I))]
    ya2 = dict(zero_absent=0, absent=0, zero_present=0, present=0)
    for mp in MAPS:
        env = E.new_game(mp, 4, 11)
        env.no_lgpg_p = 0.5                                  # (the rounds that follow: drawn with or without the two, as in 3.0e's run)
        G = 2
        env.lgpg_round[:] = False
        env.lgpg_round[0] = True                             # (match 0: a round without lightning and plasma)
        env.set_seat_block(np.array([2]), dict(LG_PG_IN_GAME=False))   # (match 1's first seat: his LG_PG_IN_GAME off)
        env.lgpg_strip(np.arange(env.n))
        groups = env.observe()
        bad = dict(truth=0, observe=0, trip=0, rg_input=0, lg_input=0)
        n_tr, n_taken, n_taken_absent = 0, 0, 0
        seen_absent = np.zeros(len(I), np.int64)
        for t in range(frames):
            a = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1).astype(np.int64)
            groups, _, _, _ = env.step(a)
            tab = env.target_absent()
            truth = kind_truth(env, E)
            bad["truth"] += int((tab != truth).sum())
            bad["observe"] += int((np.asarray(env.tabsent) != tab).sum())
            seen_absent += tab.sum(0)
            x = E.flatten(groups)
            bad["rg_input"] += int(((x[:, c_rg] > 0.5) == tab[:, I.index("RG")]).sum())
            bad["lg_input"] += int(((x[:, c_lg] > 0.5) == tab[:, I.index("LG")]).sum())
            ab_ya2 = tab[:, I.index("YA2")]
            z_ = x[:, c_ya2] < 0.05
            ya2["absent"] += int(ab_ya2.sum())
            ya2["present"] += int((~ab_ya2).sum())
            ya2["zero_absent"] += int((z_ & ab_ya2).sum())
            ya2["zero_present"] += int((z_ & ~ab_ya2).sum())
            up = np.repeat(env.item_up, G, 0)[:env.n] if env.item_up.ndim == 2 else None
            if up is not None:                               # (a kind whose every item is taken for a seat is not absent for it)
                for k in item_t:
                    lab = I[k]
                    mine = [i for i in range(env.nI) if env.route_item and i in env.route_item and env.route_goal[env.route_item.index(i)] == lab]
                    if not mine:
                        continue
                    taken = ~up[:, mine].any(1) & ~truth[:, k]
                    n_taken += int(taken.sum())
                    n_taken_absent += int((taken & tab[:, k]).sum())
            if t % 50 == 0:
                node = env.route.locate(env.state[:env.n, :3])
                for k in item_t + hold_t:
                    gi = env._trip_goal(np.full(env.n, k, np.int64), node, who=np.arange(env.n))
                    bad["trip"] += int(((gi < 0) != tab[:, k]).sum())
                    n_tr += env.n
        names = [I[k] for k in range(len(I)) if seen_absent[k]]
        C.check(all(v == 0 for v in bad.values()),
                "{}: {} frames x {} seats: target_absent against the truth made apart, observe()'s tabsent, _trip_goal's -1 ({} seat-targets "
                "read), the railgun's and the lightning gun's 'exists' inputs: differences {}; targets absent somewhere: {}".format(
                    mp, frames, env.n, n_tr, bad, names))
        C.check(n_taken_absent == 0, "{}: a kind with every item taken is not absent: {} seat-frames with every item of a present kind "
                                     "taken, {} of them absent".format(mp, n_taken, n_taken_absent))
        C.check(bool(seen_absent[I.index("LG")] > 0), "{}: the lightning gun target absent where it does not exist for him on {} of {} "
                                                      "seat-frames".format(mp, int(seen_absent[I.index("LG")]), frames * env.n))
        if mp == "lostworld":
            C.check(bool(seen_absent[I.index("RG")] == frames * env.n),
                    "Lost World: the railgun target absent on every seat-frame ({})".format(int(seen_absent[I.index("RG")])))
        C.check(int(seen_absent[0]) == 0 and int(seen_absent[E.EN_INTENT]) == 0,
                "{}: 'none' and 'the enemy' never absent".format(mp))
    print("(the second yellow armor has no 'exists' input; its travel time reads under 0.05 on {} of {} seat-frames where it is absent "
          "and on {} of {} where it is not: his inputs do not carry the answer for it, so the game's answer is shipped)".format(
              ya2["zero_absent"], ya2["absent"], ya2["zero_present"], ya2["present"]), flush=True)


def part2to4(E, main_root, frames):
    import numpy as np
    import torch
    from teacher import torch_policy as TP
    from teacher import head2 as head2_
    from teacher import btoken
    from teacher.train import draw30 as D
    from checks import torch_seats as TS
    I = E.INTENTS
    nt, t0 = TP.N_TARGET, TP.HD_I0
    pol_path = os.path.join(main_root, START, "policy.pt")
    ctl_path = os.path.join(main_root, START, "control_30d_end.pt")
    he = TS.TorchSide(pol_path, 1)
    op = TS.TorchSide(ctl_path, 2)
    C.check(he.net.absent_on is True and op.net.absent_on is False,
            "TP.load: his start save's network masks ({}, its block's ABSENT_TARGET_MASK {}), the control's does not ({})".format(
                he.net.absent_on, he.settings["absent_target_mask"], op.net.absent_on))
    ck30d = torch.load(os.path.join(main_root, SAVE_30D), weights_only=False, map_location="cpu")   # (list 30d: TP.load reads its player
    C.check(TP.player_settings(ck30d)["absent_target_mask"] is False and "ABSENT_TARGET_MASK" not in (ck30d.get("player") or {}),   # block so)
            "3.0d's end (its block lacks the name): the network's own settings say no mask")
    best = dict(p=-1.0)
    stats = dict(rows=0, absent=0, out_bad=0, keep_bad=0, off_bad=0, p_max=0.0)
    for mp, lgpg in (("lostworld", True), ("campgrounds", False)):
        env = E.new_game(mp, 2, 5)
        env.no_lgpg_p = 1.0 if lgpg else 0.0                 # (every round drawn without the two on Lost World here, with them on Campgrounds)
        n = env.n
        sides = [(np.arange(0, n, 2), he), (np.arange(1, n, 2), op)]
        for seats, s in sides:
            s.start(len(seats))
        groups, _, _, _ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
        C.check(bool(env.lgpg_round.all()) == lgpg, "{}: every round {} lightning and plasma".format(mp, "without" if lgpg else "with"))
        TT = torch.tensor(np.asarray(E.TURN, np.float32))
        PT = torch.tensor(np.asarray(E.PITCH, np.float32))
        lean = torch.zeros(n, 2, dtype=torch.float64)
        dgen, sgen = torch.Generator().manual_seed(4), torch.Generator().manual_seed(5)
        real_step = he.net.step
        cap = {}

        def step(x, h, **kw):
            out = real_step(x, h, **kw)
            he.net.absent_on = False                         # (the same frame unmasked, for the comparison)
            try:
                un = real_step(x, h, **kw)
                ab = kw.get("absent")
                un2 = real_step(x, h, **dict(kw, absent=None))
            finally:
                he.net.absent_on = True
            cap.update(lg=out[0].detach().clone(), un=un[0].detach().clone(), un2=un2[0].detach().clone(), ab=ab.clone())
            he.net.zl, he.net.legs_add = out[2], he.net.legs_add
            return out
        for t in range(frames):
            kf_ = head2_.np_kf_end(env)
            xl = env.legs_prep()
            pz, zz = btoken.pose_from_env(env, mp)
            grp = []
            for seats, s in sides:
                if s is he:
                    he.net.step = step
                try:
                    lg, zl = s.pre(s.statement.flatten(groups)[seats], xl[seats], pz[seats], zz[seats], kf_[seats], env.tabsent[seats])
                finally:
                    if s is he:
                        del he.net.step
                if s is he:
                    ab = cap["ab"]
                    msk = torch.zeros_like(cap["lg"], dtype=torch.bool)
                    msk[:, t0:t0 + nt] = ab
                    stats["rows"] += len(seats)
                    stats["absent"] += int(ab.sum())
                    stats["out_bad"] += int((cap["lg"][msk] != TP.ABSENT_OUT).sum())
                    stats["keep_bad"] += int((cap["lg"][~msk] != cap["un"][~msk]).sum())
                    stats["off_bad"] += int((cap["un"] != cap["un2"]).sum())
                    p = torch.softmax(lg[:, t0:t0 + nt].double(), -1)
                    stats["p_max"] = max(stats["p_max"], float(p[ab].max()) if bool(ab.any()) else 0.0)
                    pu = torch.softmax(cap["un"][:, t0:t0 + nt].double(), -1)
                    j = I.index("LG")
                    if bool(ab[:, j].any()):
                        r = int(torch.argmax(torch.where(ab[:, j], pu[:, j], torch.full_like(pu[:, j], -1.0))))
                        if float(pu[r, j]) > best["p"]:
                            best.update(p=float(pu[r, j]), row=lg[r].clone(), ab=ab[r].clone(), map=mp, t=t)
                grp.append(D.Group(lg, zl, s.part, torch.from_numpy(seats), torch.ones(len(seats), dtype=torch.bool), s.r))
            reset = torch.from_numpy(np.asarray(env.hp[:n]) <= 0) | (t == 0)
            with torch.no_grad():
                out = D.frame(grp, env, np.asarray(env.script)[:n] == 0, lean, reset, dgen, TT, PT, sample_gen=sgen, log_probs=False,
                              rows=env.wrows, aims=env.waim)
            lean = out["lean"]
            a = np.zeros((n, len(E.ACTION_DIMS) + 1), np.int64)
            for i, (seats, s) in enumerate(sides):
                a[seats] = s.post(out["act"][out["groups"][i].rows])
            groups, _, _, _ = env.step(a)
    C.check(stats["absent"] > 0 and stats["out_bad"] == 0 and stats["keep_bad"] == 0,
            "Policy.step on {} of his seat-frames (Lost World without lightning and plasma, Campgrounds): {} absent seat-targets, {} not at "
            "ABSENT_OUT; every other score the unmasked step's to the bit ({} differ)".format(
                stats["rows"], stats["absent"], stats["out_bad"], stats["keep_bad"]))
    C.check(stats["off_bad"] == 0, "a network whose mask is off: the scores with the array and without it equal to the bit ({} differ)".format(
        stats["off_bad"]))
    C.check(stats["p_max"] == 0.0, "the checks' player's final scores (after the pull and the lever): an absent target's largest chance "
                                   "{!r}".format(stats["p_max"]))
    try:
        he.net.step(torch.zeros(2, TP.OBS_DIM if False else len(he.statement.names)), torch.zeros(2, TP.H))
        C.check(False, "a network whose mask is on refuses a frame without the array")
    except ValueError:
        C.check(True, "a network whose mask is on refuses a frame without the array")
    # 3. the draws
    N, K = 200_000, 5
    one = best["row"][None].expand(N, -1).clone()
    abs_idx = torch.nonzero(best["ab"]).squeeze(1).numpy()
    hits = drawn = 0
    for k in range(K):
        grp = D.Group(one, torch.zeros(N, TP.H), None, torch.arange(N), torch.ones(N, dtype=torch.bool), 0.0)
        out = D.frame([grp], None, np.ones(N, bool), torch.zeros((N, 2), dtype=torch.float64), torch.ones(N, dtype=torch.bool),
                      torch.Generator().manual_seed(10 + k), torch.zeros(61), torch.zeros(35), sample_gen=torch.Generator().manual_seed(20 + k))
        tg = out["act"][:, TP.I_HEAD].numpy()
        hits += int(np.isin(tg, abs_idx).sum())
        drawn += N
    li = one[:, t0:t0 + nt].float()
    held = 0
    for k in range(K):
        gn = -torch.log(-torch.log(torch.rand(N, nt, generator=torch.Generator().manual_seed(30 + k)).clamp(1e-12, 1.0 - 1e-7)))
        held += int(np.isin((torch.log_softmax(li, -1) + gn).argmax(-1).numpy(), abs_idx).sum())
    C.check(hits == 0 and held == 0,
            "{} frame draws and {} held-draw picks from the row where the lightning gun target's unmasked chance was largest ({:.4f}, {}, "
            "frame {}; absent there: {}): absent targets drawn {} and {} times".format(
                drawn, K * N, best["p"], best["map"], best["t"], [I[j] for j in abs_idx], hits, held))
    # 4. the server's trace
    env = E.new_game("lostworld", 1, 7)
    env.no_lgpg_p = 1.0
    env.lgpg_round[:] = True
    env.lgpg_strip(np.arange(env.n))
    groups = env.observe()
    seats = np.array([0])
    he.start(1)
    tr = TS.TracedStep(he.net, check_frames=3, say=lambda m: None)
    x = torch.from_numpy(he.norm(he.statement.flatten(groups)[seats]))
    xl = torch.from_numpy(np.asarray(env.legs_prep()[seats], np.float32))
    pz, zz = btoken.pose_from_env(env, "lostworld")
    he.TOK.see(he.statement.flatten(groups)[seats])
    bt = torch.from_numpy(he.TOK.features(np.asarray(pz[seats], np.float32), np.asarray(zz[seats]))).float()
    ab = torch.from_numpy(np.asarray(env.tabsent[seats], bool))
    h = torch.zeros(1, TP.H)
    eq, at_out = True, True
    with torch.inference_mode():
        for _ in range(6):
            lg_t, h2 = tr(x, h, xl, bt, he.H2S.adds(he.net.head2), ab)
            lg_e = he.net.step(x, h, xl=xl, bt=bt, g2=he.H2S.adds(he.net.head2), value=False, absent=ab)[0]
            eq = eq and TS._bits_equal(lg_t, lg_e)
            at_out = at_out and bool((lg_t[:, t0:t0 + nt][ab] == TP.ABSENT_OUT).all())
            h = h2
    key = tr.key(x, h, xl, bt, he.H2S.adds(he.net.head2), ab)[0]
    C.check(tr.state == "on" and eq and at_out and bool(ab.any()) and key[6] is True,
            "the server's trace (state {}): its logits the eager step's to the bit, the absent targets ({}) at ABSENT_OUT; the mask's "
            "switch in its key".format(tr.state, [I[j] for j in np.nonzero(ab[0].numpy())[0]]))


def part5():
    import torch
    from teacher import torch_policy as TP
    from teacher.train import ppo_prep30, ppo_loss30
    src = inspect.getsource(ppo_prep30.seq_pass)
    C.check("TP.absent_mask(lg_out_, ab_)" in src and "pol.absent_of(ctx30.hsel(ctx, u.B_TABS, 1, chunk)" in src
            and 'u.HO2_[0]["absent"] = ab_' in src,
            "seq_pass masks his final scores by TP.absent_mask on pol.absent_of(the stored array, the minibatch's seats), and hands the same "
            "array to the item picker's term")
    src = inspect.getsource(ppo_loss30.head2_and_teachers_loss)
    C.check('lmx_ = TP.target_mask(lmx_, pol.hold_targets, ho2_.get("absent"))' in src,
            "the item picker's own term masks its target scores by TP.target_mask (the holding places and the absent targets)")
    g = torch.Generator().manual_seed(3)
    lt = torch.randn(4096, TP.N_TARGET, generator=g) * 3.0
    ab = torch.rand(4096, TP.N_TARGET, generator=g) < 0.2
    out = TP.target_mask(lt, False, ab)
    hold = torch.zeros(TP.N_TARGET, dtype=torch.bool)
    hold[TP.HOLD_I0:TP.HOLD_I0 + TP.HOLD_N] = True
    keep = ~ab & ~hold[None, :]
    C.check(bool((out[hold[None, :].expand_as(out)] == TP.HOLD_OUT).all()) and bool((out[ab & ~hold[None, :]] == TP.ABSENT_OUT).all())
            and torch.equal(out[keep], lt[keep]) and torch.equal(TP.target_mask(lt, True, None), lt),
            "target_mask on 4,096 rows: the holding places at HOLD_OUT (hold false), the absent at ABSENT_OUT, every other score to the bit; "
            "hold true and no array: the scores as they are")
    lg = torch.randn(64, sum(TP.ACTION_DIMS), generator=g)
    ab = torch.rand(64, TP.N_TARGET, generator=g) < 0.3
    m = TP.absent_mask(lg, ab)
    rest = torch.ones(lg.shape[1], dtype=torch.bool)
    rest[TP.HD_I0:TP.HD_I0 + TP.N_TARGET] = False
    C.check(torch.equal(m[:, rest], lg[:, rest]) and bool((m[:, TP.HD_I0:TP.HD_I0 + TP.N_TARGET][ab] == TP.ABSENT_OUT).all())
            and TP.absent_mask(lg, None) is lg,
            "absent_mask: only the target scores of the absent at ABSENT_OUT; no array: the scores as they are")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--net-frames", type=int, default=300)
    o = ap.parse_args()
    main_root = C.setup()
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "game"))
    sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))
    import game30 as E
    part1(E, o.frames, np.random.default_rng(5))
    part2to4(E, main_root, o.net_frames)
    part5()
    C.finish()


if __name__ == "__main__":
    main()
