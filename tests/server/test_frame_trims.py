"""(W-230, the public server's W-S07 trims carried onto the seats' dice; CLAUDE.md rule 8) The brain's frame trims each do what their names
say and change no number he computes. Feeds the decision: may the server (and the checks, and training where it runs them) play through
them? Every comparison is to the bit, against the code before the trims (its formulas and loops kept here as the reference).

    python -m tests.server.test_frame_trims [--save data/runs/duel_gru_3_0d/policy.pt] [--save-rg data/exploiters/ex_3.0_2/policy_u260.pt]

  the dice             game/dice.py: hash_np (its constants made once, an int64 array viewed as uint64) equal to the old hash_np on
                       int64 (negative too), uint64 and other integer inputs of broadcast shapes; normal_np (one hash for both lanes)
                       equal to the old one (two hashes) on scalar, [N] and [N, K] indices; SeatDice's uniform, normal and gumbel on the
                       CPU (numpy's hash, handed to torch) and on the torch path (as another device takes it) each equal to the old
                       uniform_t, normal_t and gumbel_t formulas; gumbels (one hash for every output of the draw) equal to gumbel() of
                       each site; the numpy views made again when the seats' tensors are other objects
  the dice's counts    game/game_dice.py _dice_occ: owners once (the usual case, cnt[owners] += 1) and owners twice (in their order)
                       give the counts and the counters of the old rule (np.unique, the loop, np.add.at) over 2,000 calls
  the unread group     teacher/train/draw30.py: a Group with draws_read False (the server's person's seat, server/seat.py NullSide) is not
                       drawn, its actions 0; over 400 frames of the server's shape (his row with the movement-and-aim part, the person's
                       row of scores of zero and of random scores) his actions, keys that will play, leans, final scores and own draws
                       equal to the bit to the frame with the person's row drawn (the seats' dice: no stream to move)
  the legs' logits     checks/torch_seats.py legs_read: true only where a seat's switch to his legs is asked (column LEGS_HEAD is 1) or on
                       (env.legs); on 3.0d's server frames (NO_SWITCH) the second legs_prep() and the movement network's logits are not
                       worked out and his legs never on; a seat's legs on: they are
  no fight options     checks/torch_seats.py frame(): the game's fight_feat() is never asked (the lever reads none of it), on frames that
                       include keep readings
  one flatten          checks/torch_seats.py frame(): his statement's inputs flattened once a frame when the two sides share it
  the adds kept        teacher/head2_torch.py State.adds: without grad the same tensors while nothing they are made from changes, equal
                       to the bit to the adds made afresh; made again after tick, reset and refresh, after a weight or buffer changed in
                       place (gate.fill_, plan_in's weight), and every call with grad on
  the weapon side      game/game_inputs.py observe(): with rows_read False the group "weapon choice", the weapon rows and the side tables
                       are not made (left out, None); server/seat.py sets it from the save: False for 3.0d (its statement, part and
                       seats read none of it), True for the rail exploiter (ex_3.0_2: the group, a version-2 part, the side tables);
                       over 300 frames of a recorded 3.0d game (tests/server/test_server_bugs.py RECORDED), forced and free, his
                       actions, logits, command, memory, item picker's state, lean and every other array of the game equal to the bit
                       with the weapon side made and not
  the training's books (W-243) game/game_setup_arena.py books_unread (the server's: server/seat.py ServerGame): training_books False, the
                       game makes none of what only training reads (the item rule's lesson and its silences, the openings', the
                       teachers' labels, the counterfactual key sets, the way's pay, the trainer's counters, the lists and the item
                       rows, game/events.py UNKEPT); teacher/train/draw30.py unread_outputs: where no log-probability is read, turn
                       and pitch (step 4's), the zoom where "off" is certain, the target where the held draw is on and the legs'
                       switch with NO_SWITCH (TorchSide.unread_outputs) are not drawn. Over 300 recorded frames of the server (3.0d
                       and the rail exploiter, forced and free), every number he plays (actions, logits, command, inputs, memory,
                       item picker's state, lean, and every array of the game but the books') equal to the bit to the frames played
                       with the books kept and every output drawn; the books do differ (the trim does something), the lists are
                       not kept, the outputs left out are; draw_outputs' drawn outputs equal to the bit with and without the others
                       drawn, and the zoom drawn where its "off" is not certain; (checks/torch_seats.py ticks_next) the item picker's
                       pads (a 3.0f side's f30_in pad) made only for the brain's tick, the one frame pre() reads them, and every
                       number equal to the bit to the frames with them made every frame
  the delay lines, the zero drift, the absent targets (W-243)   game/game_hand.py _evd: each row read from its frame of the line
                       without stacking the line, equal to the bit to the old stack-and-pick (kept here) over 2,500 calls of lines
                       of each dtype the game keeps (float32, float64, bool, int64, [n] and [n, k]), a line whose dtype or shape changed
                       between frames, and a call of fewer rows than seats (those two by the old path); _drift (the speed and range
                       errors' drift): at scale 0 the site not drawn (game_dice dice_skip: its counts raised as the draw would, the
                       next draw of the site equal) and the value equal to the bit to the old formula's, with +0,
                       -0 (drawn there: the old sum's sign follows the draw's) and other kept values; at a scale above 0 drawn and
                       equal; game/game_targets_route.py target_absent: equal to the old formula on the server's game, made again
                       when intent_gi or intent_more change, a new array every call
  the small items      game/game_senses_hunt.py _in_small_items (the places, the counter SM_PASS, the slots: every place and slot at once),
                       _sm_update's and _belief_items' looks at the items' places (every item at once, one call of the sight): on Blood
                       Run, Aerowalk and Campgrounds (a child process a map), six seats (the sight by the box ray on three of Blood Run's and all of Aerowalk's, by
                       the line to the place on the rest), 600 frames of random keys (the beliefs set at random every 100 frames), every frame's inputs,
                       beliefs, counters and the dice's counts equal to the bit to the loops they replaced (kept here as the reference)"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402
from tests.server.test_fast_paths import bits_equal, server_frames  # noqa: E402

SMALL_MAPS = ("bloodrun", "aerowalk", "campgrounds")
SIGHT_OF = dict(bloodrun=(1, 0, 0, 1, 1, 0), aerowalk=(0, 0, 0, 0, 0, 0))   # (each seat's SENSE_POINT; campgrounds: the file's)


# ---------------------------------------------------------------------------------------------------------------- the dice
def ref_hash_np(key, frame, site, side, idx):
    """game/dice.py hash_np before W-230 (ad8ef00), as the reference"""
    import numpy as np
    import dice as DI

    def mix(z):
        z = z ^ (z >> np.uint64(30))
        z = z * np.uint64(DI._C1)
        z = z ^ (z >> np.uint64(27))
        z = z * np.uint64(DI._C2)
        return z ^ (z >> np.uint64(31))

    def u64(v):
        a = np.asarray(v)
        if a.dtype == np.uint64:
            return a
        return a.astype(np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        k, f, s, d, i = (u64(v) for v in (key, frame, site, side, idx))
        h = mix(k ^ s)
        h = mix(h + f * np.uint64(DI._GOLD))
        h = mix(h ^ (d * np.uint64(DI._C2)))
        h = mix(h + i * np.uint64(DI._GOLD))
    return h


def ref_normal_np(key, frame, site, side, idx):
    """game/dice.py normal_np before W-230: each lane's uniforms from its own hash"""
    import math
    import numpy as np
    import dice as DI

    def uni(i):
        return ((ref_hash_np(key, frame, site, side, i) >> np.uint64(11)).astype(np.float64) + 0.5) / DI.TWO53
    i = np.asarray(idx, np.int64) * 2 + DI.NORMAL_LANES
    return np.sqrt(-2.0 * np.log(uni(i))) * np.cos(2.0 * math.pi * uni(i + 1))


def test_dice():
    import numpy as np
    import torch
    import dice as DI
    from teacher.train import draw30 as D
    rng = np.random.default_rng(17)
    ok = []
    # hash_np
    N = 257
    key = rng.integers(-2 ** 63, 2 ** 63 - 1, N, dtype=np.int64)
    key0 = key.copy()
    fr = rng.integers(0, 2 ** 20, N, dtype=np.int64)
    sd = rng.integers(0, 3, N, dtype=np.int64)
    sid = DI.site_id("seat draw: output 3")
    cases = [(key, fr, sid, sd, 0), (key[:, None], fr[:, None], sid, sd[:, None], np.arange(17, dtype=np.int64)[None, :]),
             (key.view(np.uint64), fr.astype(np.int32), np.uint64(sid), sd.astype(np.int8), rng.integers(-5, 5, N)),
             (int(key[0]), int(fr[0]), sid, 1, np.arange(-3, 40, dtype=np.int64)),
             (key[:, None], fr[:, None], np.array([DI.site_id(s) for s in D.DRAW_SITES], np.uint64)[None, :], sd[:, None], 2)]
    ok.append(("hash_np on int64, uint64 and other integers of broadcast shapes",
               all(bits_equal(DI.hash_np(*c), ref_hash_np(*c)) for c in cases)))
    ok.append(("hash_np does not write into its inputs (an int64 array is viewed, not copied)", bits_equal(key, key0)))
    # normal_np
    ncases = [(key, fr, sid, sd, 0), (key, fr, sid, sd, np.arange(N) % 7), (key[:, None], fr[:, None], sid, sd[:, None], np.arange(9)[None, :]),
              (int(key[3]), int(fr[3]), sid, 0, 5)]
    ok.append(("normal_np (one hash for both lanes) on scalar, [N] and [N, K] indices",
               all(np.shape(x) == np.shape(y) and bits_equal(np.atleast_1d(x), np.atleast_1d(y)) for x, y in (
                   (DI.normal_np(*c), ref_normal_np(*c)) for c in ncases))))
    # SeatDice: the numpy path on the CPU and the torch path, each against the old torch formulas
    sdice = DI.SeatDice(key, fr, sd)
    k_, f_, d_ = sdice.key, sdice.frame, sdice.side

    def old(kind, site, k=None):
        s_ = DI.site_id(site)
        fn = dict(u=DI.uniform_t, n=DI.normal_t, g=DI.gumbel_t)[kind]
        if k is None:
            return fn(k_, f_, s_, d_, 0)
        return fn(k_[:, None], f_[:, None], s_, d_[:, None], torch.arange(k, dtype=torch.int64)[None, :])

    def all_kinds(dc):
        out = []
        for site in ("seat draw: the aim leans", "a site of a test"):
            out += [dc.uniform(site), dc.uniform(site, 5), dc.normal(site), dc.normal(site, 6), dc.gumbel(site, 7)]
        out += dc.gumbels(D.DRAW_SITES, D.ACTION_DIMS)
        return out
    ref = []
    for site in ("seat draw: the aim leans", "a site of a test"):
        ref += [old("u", site), old("u", site, 5), old("n", site), old("n", site, 6), old("g", site, 7)]
    ref += [old("g", s, k) for s, k in zip(D.DRAW_SITES, D.ACTION_DIMS)]
    on_cpu = all_kinds(sdice)
    np_path0 = DI._numpy_hash
    DI._numpy_hash = lambda dev: False                       # (the path another device takes: torch's own hash)
    try:
        on_t = all_kinds(DI.SeatDice(key, fr, sd))
    finally:
        DI._numpy_hash = np_path0
    ok.append(("SeatDice on the CPU (numpy's hash): uniform, normal, gumbel and gumbels each equal to the old torch formulas ({} arrays)".format(
        len(ref)), len(on_cpu) == len(ref) and all(bits_equal(a, b) for a, b in zip(on_cpu, ref))))
    ok.append(("SeatDice on the torch path: the same", all(bits_equal(a, b) for a, b in zip(on_t, ref))))
    ok.append(("gumbels: each output's block contiguous [N, k]", all(g.is_contiguous() and g.shape == (N, k) for g, k in zip(
        on_cpu[-len(D.ACTION_DIMS):], D.ACTION_DIMS))))
    rows = sdice.rows(torch.tensor([5, 2, 200]))
    ok.append(("a seats' subset (rows) on the CPU: the old formulas on its rows", bits_equal(rows.gumbel("a site of a test", 7), ref[9][[5, 2, 200]])))
    u0 = sdice.uniform("a site of a test")
    sdice.frame = sdice.frame + 1                            # (another tensor: the numpy views made again)
    u1 = sdice.uniform("a site of a test")
    ok.append(("SeatDice's numpy views made again when a seats' tensor is another object", not bits_equal(u0, u1) and bits_equal(
        u1, DI.uniform_t(k_, f_ + 1, DI.site_id("a site of a test"), d_, 0))))
    bad = [nm for nm, v in ok if not v]
    C.check(not bad, "the dice: " + "; ".join(nm for nm, _ in ok) + ("" if not bad else " (failed: {})".format(bad)))


def ref_dice_occ(cnt_d, n_all, sid, owners):
    """game/game_dice.py _dice_occ before W-230, as the reference"""
    import numpy as np
    cnt = cnt_d.get(sid)
    if cnt is None:
        cnt = cnt_d[sid] = np.zeros(n_all, np.int64)
    owners = np.asarray(owners, np.int64)
    occ = cnt[owners].copy()
    if len(np.unique(owners)) != len(owners):
        seen = {}
        for j, o in enumerate(owners.tolist()):
            occ[j] += seen.get(o, 0)
            seen[o] = seen.get(o, 0) + 1
    np.add.at(cnt, owners, 1)
    return occ


def test_dice_occ():
    import types
    import numpy as np
    import game_dice as GD
    rng = np.random.default_rng(23)
    me = types.SimpleNamespace(n=12, M=6, _dice_cnt={})
    ref = {}
    same = dup = 0
    for c in range(2000):
        sid = int(rng.integers(0, 4))
        m = int(rng.integers(0, 10))
        owners = rng.choice(18, m, replace=bool(c % 3 == 0)).astype(np.int64)
        dup += int(len(set(owners.tolist())) != len(owners))
        got = GD.GameDicePart._dice_occ(me, sid, owners)
        want = ref_dice_occ(ref, 18, sid, owners)
        same += int(bits_equal(got, want) and all(bits_equal(me._dice_cnt[k], ref[k]) for k in ref) and set(ref) == set(me._dice_cnt))
        if c % 100 == 99:
            me._dice_cnt, ref = {}, {}                       # (a new frame)
    C.check(same == 2000 and dup > 100, "_dice_occ: {} of 2000 calls' counts and counters equal to the old rule's ({} with an owner twice)".format(
        same, dup))


# ---------------------------------------------------------------------------------------------------------------- the unread group
def test_unread_group(env):
    import numpy as np
    import torch
    import aim_dice as AD
    import dice as DI
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    from teacher.train import move_aim as MA
    import game_base3 as B
    part = MA.MoveAim()
    g = torch.Generator().manual_seed(31)
    with torch.no_grad():
        for hd in (part.keys, part.aim, part.fire):
            hd[2].weight.copy_(torch.randn(hd[2].weight.shape, generator=g) * 0.3)
            hd[2].bias.copy_(torch.randn(hd[2].bias.shape, generator=g) * 0.3)
    tt, pt = torch.as_tensor(B.TURN, dtype=torch.float32), torch.as_tensor(B.PITCH, dtype=torch.float32)
    who = np.asarray(env.script)[:2] == 0
    K = 400
    bad = []
    zero_null = drawn_null = True
    for k in range(K):
        lg = torch.randn(2, sum(TP.ACTION_DIMS), generator=g) * 2.0
        if k % 2 == 0:
            lg[1] = 0.0                                      # (the person's row as NullSide gives it: scores of zero)
        z = torch.randn(2, 512, generator=g) * 0.5
        lean0 = torch.randn(2, 2, generator=g, dtype=torch.float64)
        reset = torch.tensor([k % 50 == 0, False])
        dc = DI.SeatDice.made(2, 77, frame=k)
        res = []
        for read in (True, False):
            grp = [D.Group(lg[:1].clone(), z[:1], part, torch.tensor([0]), torch.ones(1, dtype=torch.bool), AD.keep_share(127.0)),
                   D.Group(lg[1:].clone(), z[1:], None, torch.tensor([1]), torch.ones(1, dtype=torch.bool), 0.0, draws_read=read)]
            with torch.no_grad():
                res.append(D.frame(grp, env, who, lean0.clone(), reset, dc, tt, pt, log_probs=False))
        o1, o0 = res
        same = (bits_equal(o1["act"][0], o0["act"][0]) and bits_equal(o1["lean"][0], o0["lean"][0]) and bits_equal(o1["keys"][0], o0["keys"][0])
                and bits_equal(o1["groups"][0].logits, o0["groups"][0].logits) and bits_equal(o1["groups"][0].own, o0["groups"][0].own))
        zero_null = zero_null and bool((o0["groups"][1].act == 0).all())
        g1 = o1["groups"][1]                                 # (W-243: its draws but for the outputs nothing reads, draw30.unread_outputs)
        drawn_null = drawn_null and bits_equal(g1.act[0], D.draw_outputs(g1.logits, dc.rows(torch.tensor([1])), skip=D.unread_outputs(g1, False))[0])
        if not same:
            bad.append(k)
    C.check(not bad, "the server's shape, {} frames: his actions, keys that will play, leans, final scores and own draws equal to the bit with "
                     "the person's row unread (differing frames: {})".format(K, bad[:5]))
    C.check(zero_null and drawn_null, "the unread row's step-1 outputs are 0; read, they are its draws")


# ---------------------------------------------------------------------------------------------------------------- the legs' logits
def test_legs_read(g):
    import numpy as np
    import torch
    import game_base3 as B
    from checks import torch_seats as TS
    env = g.env
    a = np.zeros((env.n, len(B.ACTION_DIMS) + 1), np.int64)
    legs0 = env.legs.copy()
    env.legs[:] = False
    r0 = TS.legs_read(env, a)
    a[1, B.LEGS_HEAD] = 1
    r1 = TS.legs_read(env, a)
    a[1, B.LEGS_HEAD] = 0
    env.legs[0] = True
    r2 = TS.legs_read(env, a)
    env.legs[:] = legs0
    C.check(not r0 and r1 and r2, "legs_read: off with column {} at 0 and no legs on ({}); on where it is asked ({}) or on ({})".format(
        B.LEGS_HEAD, r0, r1, r2))
    calls = dict(prep=0, logits=0, fight=0, flatten=0)
    prep0, logits0, fight0 = env.legs_prep, g.side.legs_logits, getattr(env, "fight_feat", None)
    st = g.side.statement
    flat0 = st.flatten

    def prep():
        calls["prep"] += 1
        return prep0()

    def logits(xl):
        calls["logits"] += 1
        return logits0(xl)

    def fight():
        calls["fight"] += 1
        return fight0()

    def flatten(groups):
        calls["flatten"] += 1
        return flat0(groups)
    env.legs_prep, g.side.legs_logits, env.fight_feat, st.flatten = prep, logits, fight, flatten
    try:
        frame = server_frames(g)
        legs_on = keeps = 0
        F = 240
        with torch.inference_mode():
            for _ in range(F):
                keeps += int(g.side.fight_due)
                frame()
                legs_on += int(np.asarray(env.legs, bool).any())
        C.check(g.side.no_switch and calls["prep"] == F and calls["logits"] == 0 and legs_on == 0,
                "3.0d's server, {} frames: one legs_prep() a frame ({}), the movement network's logits never worked out ({}), his legs never "
                "on ({})".format(F, calls["prep"], calls["logits"], legs_on))
        C.check(keeps > 0 and calls["fight"] == 0, "no fight options asked on {} frames with {} keep readings ({} asked)".format(F, keeps, calls["fight"]))
        C.check(calls["flatten"] == F, "his statement flattened once a frame for the two sides ({} on {} frames)".format(calls["flatten"], F))
        p0 = calls["prep"]
        env.legs[0] = True                                   # (his legs on: the step reads the logits, so they are worked out)
        with torch.inference_mode():
            frame()
        C.check(calls["prep"] - p0 == 2 and calls["logits"] == 1, "his legs on: the second legs_prep() and the logits worked out ({} preps, "
                                                                  "{} of his logits)".format(calls["prep"] - p0, calls["logits"]))
    finally:
        env.legs_prep, g.side.legs_logits = prep0, logits0
        del env.fight_feat, st.flatten


# ---------------------------------------------------------------------------------------------------------------- the adds kept
def test_adds_kept(g):
    import torch
    from teacher import head2 as head2_
    side = g.side
    mod = side.net.head2
    S = head2_.State(2, side.H2L, torch.device("cpu"))
    gen = torch.Generator().manual_seed(4)

    def u():
        return torch.randn(2, int(head2_.u_width(side.H2L)), generator=gen)

    def fresh():
        return S._adds_make(mod)

    def same(a, b):
        return all((x is None and y is None) or bits_equal(x, y) for x, y in zip(a, b))
    ok = []
    with torch.no_grad():
        S.tick(mod, u())
        a1 = S.adds(mod)
        a2 = S.adds(mod)
        ok.append(("kept between calls", a2 is a1 and same(a1, fresh())))
        S.tick(mod, u())
        a3 = S.adds(mod)
        ok.append(("made again after tick", a3 is not a1 and same(a3, fresh()) and not same(a3, a1)))
        S.reset(torch.tensor([1.0, 0.0]))
        a4 = S.adds(mod)
        ok.append(("made again after reset", a4 is not a3 and same(a4, fresh())))
        S.refresh(mod)
        a5 = S.adds(mod)
        ok.append(("made again after refresh", a5 is not a4 and same(a5, fresh())))
        g0 = mod.gate.clone()
        mod.gate.fill_(float(g0) * 0.5 + 0.25)
        a6 = S.adds(mod)
        ok.append(("made again after the gate's fill_", a6 is not a5 and same(a6, fresh())))
        w0 = mod.plan_in.weight.clone()
        mod.plan_in.weight.add_(0.01)
        a7 = S.adds(mod)
        ok.append(("made again after plan_in changed in place", a7 is not a6 and same(a7, fresh())))
        mod.gate.copy_(g0)
        mod.plan_in.weight.copy_(w0)
    with torch.enable_grad():
        b1, b2 = S.adds(mod), S.adds(mod)
        ok.append(("made afresh on every call with grad", b1 is not b2 and same(b1, b2)))
    with torch.inference_mode():
        S.tick(mod, u())
        c1, c2 = S.adds(mod), S.adds(mod)
        ok.append(("kept under inference mode", c1 is c2 and same(c1, fresh())))
    bad = [nm for nm, v in ok if not v]
    C.check(not bad, "the item picker's adds: " + ", ".join(nm for nm, _ in ok) + ("" if not bad else " (failed: {})".format(bad)))


# ---------------------------------------------------------------------------------------------------------------- the weapon side
ROWS_SKIPPED = ("wrows", "waim", "wr_seen", "wr_now", "wr_pitch0", "waim_floor", "wrows_add", "wrows_known", "erows", "erows_known", "sit",
                "sit_known")


def rows_child(save, root, made, forced, path, frames=300):
    """(a child process: one ServerGame a process) the recorded frames played with the weapon side made (rows_read True) or as the
    server sets it; every frame's numbers of seat 0 and every array of the game but the weapon side's, pickled to path"""
    import hashlib
    import pickle
    import numpy as np
    import torch
    from server import seat as SE
    from tests.server.test_server_bugs import recorded
    snaps, (seed, mp, run) = recorded(root, frames)
    g = SE.ServerGame(save, mp, seed=seed, run=run)
    set_to = bool(g.env.rows_read)
    if made:
        g.env.rows_read = True

    def h(v):
        v = np.ascontiguousarray(v)
        return hashlib.blake2b(v.tobytes() + str(v.dtype).encode() + str(v.shape).encode(), digest_size=12).hexdigest()

    def th(t):
        return None if t is None else h(t.detach().cpu().numpy())
    res, wrows_none = [], True
    for s, a in snaps:
        with torch.inference_mode():
            out = g.frame(s, forced=a if forced else None)
        wrows_none = wrows_none and all(getattr(g.env, k, None) is None for k in ROWS_SKIPPED)
        env_h = {k: h(v) for k, v in vars(g.env).items() if isinstance(v, np.ndarray) and v.dtype != object and k not in ROWS_SKIPPED}
        res.append(dict(a=out["a"][0].copy(), logits=None if out["logits"] is None else out["logits"].copy(), cmd=repr(out["cmd"]),
                        h=th(g.side.h), h2s=th(g.side.H2S.s), lean=th(g.drv.lean[0]), obs=h(g.drv.last[0]["obs"]), env=env_h))
    with open(path, "wb") as f:
        pickle.dump(dict(res=res, set_to=set_to, wrows_none=wrows_none, seed=seed, map=mp), f)


def rows_flag_child(save, path):
    """(a child process) what the server sets rows_read to for a save"""
    import json
    from server import seat as SE
    g = SE.ServerGame(save, "aerowalk", seed=3, run="rows_test")
    json.dump(dict(rows_read=bool(g.env.rows_read), group=bool("weapon choice" in g.side.statement.groups), f30=bool(g.side.f30),
                   reads_row=bool(g.side.part is not None and g.side.part.reads_row)), open(path, "w"))


def test_rows(save, save_rg, root, frames=300):
    import json
    import pickle
    import tempfile
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="qlbot2_rows_")

    def child(args, path):
        r = subprocess.run([sys.executable, "-m", "tests.server.test_frame_trims"] + args + ["--out", path], cwd=C.ROOT, capture_output=True,
                           text=True, creationflags=C.child_flags())
        if r.returncode != 0:
            print(r.stderr[-2000:])
        return path
    flags = {}
    for nm, sv in (("3.0d", save), ("ex_3.0_2", save_rg)):
        flags[nm] = json.load(open(child(["--save", sv, "--rows-flag"], os.path.join(tmp, nm + ".json"))))
    C.check(flags["3.0d"]["rows_read"] is False and flags["ex_3.0_2"]["rows_read"] is True,
            "the server's rows_read: 3.0d {} ({}), the rail exploiter {} ({})".format(flags["3.0d"]["rows_read"], flags["3.0d"],
                                                                                       flags["ex_3.0_2"]["rows_read"], flags["ex_3.0_2"]))
    for forced in (True, False):
        nm = "forced" if forced else "free"
        res = [pickle.load(open(child(["--save", save, "--rows", "{}{}".format(int(made), int(forced))], os.path.join(tmp, "{}{}.pkl".format(
            int(made), int(forced)))), "rb")) for made in (False, True)]
        off, on = res
        C.check(off["set_to"] is False and off["wrows_none"] and not on["wrows_none"],
                "{}: 3.0d's server leaves the weapon side unmade (its rows and side tables None every frame); made, they are not".format(nm))
        same = [all((u[k] is None and v[k] is None) or (isinstance(u[k], np.ndarray) and bits_equal(u[k], v[k]))
                    or (not isinstance(u[k], np.ndarray) and u[k] == v[k]) for k in u) for u, v in zip(off["res"], on["res"])]
        C.check(len(same) == frames and all(same),
                "{}: {} of {} frames of the recorded game ({}, seed {}) without the weapon side equal to the bit to the frames with it (seat "
                "0's actions, logits, command, inputs, memory, item picker's state, lean, and every other array of the game: {})".format(
                    nm, sum(same), len(same), off["map"], off["seed"], len(off["res"][0]["env"]) if off["res"] else 0))


# ---------------------------------------------------------------------------------------------------------------- the training's books
BOOKS = ("intent_teach", "intent_best", "intent_paid", "intent_fast", "pace_g", "_speed_run_pay_now", "key_set", "teach", "rule_tn",
         "rule_big", "op_lab", "op_sp", "op_st", "op_lt", "op_av", "op_big", "brain_tick", "sm_open", "sm_took")   # (the arrays only training reads)


def books_child(save, root, kept, forced, path, frames=300):
    """(a child process: one ServerGame a process) the recorded frames played as the server plays them (kept False: no training books,
    the unread outputs not drawn) or with the books kept and every output drawn (kept True: the code before W-243); every frame's numbers
    of seat 0 and every array of the game, pickled to path"""
    import hashlib
    import pickle
    import numpy as np
    import torch
    from server import seat as SE
    from tests.server.test_server_bugs import recorded
    snaps, (seed, mp, run) = recorded(root, frames)
    g = SE.ServerGame(save, mp, seed=seed, run=run)          # (first: the game loads the settings under the save's block)
    from item_rows import ItemRows
    from teacher.train import draw30 as D
    from checks import torch_seats as TS
    skipped = {}
    pads = dict(tick=0, on_tick=0, off_tick=0)               # (the brain's ticks; the frames the item picker's pads were made, at a tick
    pre0 = TS.TorchSide.pre                                  # and not)

    def pre(self_, *a_, **k_):
        given = getattr(self_, "f30_in", None) is not None and self_.f30_in.get("pad") is not None
        out_ = pre0(self_, *a_, **k_)
        tick = self_.gv % int(self_.BEL_L["every"]) == 0
        pads["tick"] += int(tick)
        pads["on_tick" if tick else "off_tick"] += int(given)
        return out_
    TS.TorchSide.pre = pre
    if kept:                                                 # (the books kept from the first played frame, as the code before W-243)
        g.env.books_unread = lambda: None                    # (a new session's reset_session() does not turn them off again)
        g.env.training_books = True
        g.env.item_rows = ItemRows(g.env)
        D.unread_outputs = lambda g_, log_probs: ()
        TS.TorchSide.ticks_next = lambda self_: True         # (the pads made every frame)
    else:
        f0 = D.unread_outputs

        def counted(g_, log_probs):
            out = f0(g_, log_probs)
            for i in out:
                skipped[i] = skipped.get(i, 0) + 1
            return out
        D.unread_outputs = counted

    def h(v):
        v = np.ascontiguousarray(v)
        return hashlib.blake2b(v.tobytes() + str(v.dtype).encode() + str(v.shape).encode(), digest_size=12).hexdigest()

    def th(t):
        return None if t is None else h(t.detach().cpu().numpy())
    res = []
    for s, a in snaps:
        with torch.inference_mode():
            out = g.frame(s, forced=a if forced else None)
        env_h = {k: h(v) for k, v in vars(g.env).items() if isinstance(v, np.ndarray) and v.dtype != object and k not in ("legs_x", "legs_xok")}
        res.append(dict(a=out["a"].copy(), logits=None if out["logits"] is None else out["logits"].copy(), cmd=repr(out["cmd"]),
                        h=th(g.side.h), h2s=th(g.side.H2S.s), bs=th(g.side.BS.s), lean=th(g.drv.lean[0]), obs=h(g.drv.last[0]["obs"]),
                        xl=h(g.drv.last[0]["xl"]), env=env_h))
    with open(path, "wb") as f:
        import events as EV
        pickle.dump(dict(res=res, seed=seed, map=mp, books=bool(g.env.training_books), lists=EV.keeper(g.env) is not EV.UNKEPT,
                         rows=type(g.env.item_rows).__name__, skipped=skipped, pads=pads, f30=bool(getattr(g.side, "f30", False))), f)


def test_draw_outputs_skip():
    """draw_outputs with outputs left out: the drawn ones equal to the bit to the full draw's, the left-out ones 0; unread_outputs leaves the
    zoom out only where its "off" is certain"""
    import torch
    from dice import SeatDice
    from teacher.train import draw30 as D
    torch.manual_seed(5)
    n = 64
    lg = torch.randn(n, sum(D.ACTION_DIMS)) * 3.0
    zo = D.OFFS[D.ZOOM_HEAD]
    lg[:, zo], lg[:, zo + 1] = 0.0, -1e4                     # (the network's zoom mask)
    dice = SeatDice.made(n, 11, frame=7)
    full = D.draw_outputs(lg, dice)
    skip = (3, 4, 8, 10, 11)
    part = D.draw_outputs(lg, dice, skip=skip)
    keep = [i for i in range(len(D.ACTION_DIMS)) if i not in skip]
    g = D.Group(lg, torch.zeros(n, 512), None, torch.arange(n), torch.ones(n, dtype=torch.bool), 0.5, unread=(10, 11))
    lg2 = lg.clone()
    lg2[0, zo + 1] = -99.0                                  # ("on" 99 below "off": not certain)
    g2 = D.Group(lg2, torch.zeros(n, 512), None, torch.arange(n), torch.ones(n, dtype=torch.bool), 0.5)
    C.check(bool((part[:, keep] == full[:, keep]).all()) and bool((part[:, list(skip)] == 0).all()) and bool((full[:, 8] == 0).all())
            and D.unread_outputs(g, False) == (3, 4, 8, 10, 11) and D.unread_outputs(g, True) == () and D.unread_outputs(g2, False) == (3, 4),
            "draw_outputs: the drawn outputs equal to the bit with outputs {} left out ({} rows), those 0; unread_outputs: {} with the zoom mask, "
            "{} with log-probabilities, {} where the zoom's 'on' is 99 below 'off'".format(skip, n, D.unread_outputs(g, False),
                                                                                       D.unread_outputs(g, True), D.unread_outputs(g2, False)))


def ref_evd(H_, rows, x):
    """game/game_hand.py _evd's pick before W-243 (the line H_ as kept, its newest entry x)"""
    import numpy as np
    x_ = np.asarray(x)
    return np.stack(H_, 0)[rows, np.arange(len(x_))].astype(x_.dtype)


def test_evd_drift_absent(env):
    import types
    import numpy as np
    import game_hand as GH
    rng = np.random.default_rng(43)
    me = types.SimpleNamespace(evd_hist={}, _delay_history_frames=7, _sight_delay_rows=np.array([6, 2], np.int64))
    me._evd = types.MethodType(GH.GameHandPart._evd, me)
    ref_hist, same, calls, slow = {}, 0, 0, 0

    def make(kind, n):
        if kind == "f32":
            v = rng.normal(size=(n, 3)).astype(np.float32)
            v[rng.random(v.shape) < 0.1] = -0.0
            return v
        if kind == "f64":
            return rng.normal(size=n)
        if kind == "bool":
            return rng.random((n, 2)) < 0.5
        return rng.integers(-5, 5, size=n)
    for t in range(500):
        me._sight_delay_rows = rng.integers(0, 7, size=2)
        for kind in ("f32", "f64", "bool", "i64"):
            x = make(kind, 2)
            ref_hist.setdefault(kind, []).append(np.array(x, copy=True))
            H_ = ref_hist[kind]
            while len(H_) > 7:
                H_.pop(0)
            while len(H_) < 7:
                H_.insert(0, H_[0])
            want = ref_evd(H_, me._sight_delay_rows, x)
            got = me._evd(kind, x)
            same += int(bits_equal(got, want) and got.flags.c_contiguous)
            calls += 1
        x = make("f32", 2) if t % 3 else make("f64", 2)[:, None].repeat(3, 1)   # (a line whose dtype changes)
        ref_hist.setdefault("mix", []).append(np.array(x, copy=True))
        H_ = ref_hist["mix"]
        while len(H_) > 7:
            H_.pop(0)
        while len(H_) < 7:
            H_.insert(0, H_[0])
        same += int(bits_equal(me._evd("mix", x), ref_evd(H_, me._sight_delay_rows, x)))
        calls += 1
        slow += int(any(h.dtype != x.dtype for h in H_))
    me2 = types.SimpleNamespace(evd_hist={}, _delay_history_frames=3, _sight_delay_rows=np.array([0, 2], np.int64))
    one_row = False
    try:
        GH.GameHandPart._evd(me2, "one", np.ones((1, 2), np.float32))   # (one row, two seats: the old pick broadcast it to two)
        one_row = GH.GameHandPart._evd(me2, "one", np.ones((1, 2), np.float32)).shape == (2, 2)
    except Exception:
        one_row = False
    C.check(same == calls and slow > 50 and one_row,
            "_evd: {} of {} calls equal to the bit to the old stack-and-pick (C-contiguous), {} by the old path (a line whose dtype changed); "
            "fewer rows than seats: the old path's broadcast ({})".format(same, calls, slow, one_row))
    drawn, skipped = [], []

    def draw():
        d = rng.normal(size=4)
        drawn.append(d)
        return d
    ok_ = True
    for kept in (np.zeros(4, np.float32), np.array([0.5, -0.25, 1e-40, 3.0], np.float32), np.array([0.0, -0.0, 1.0, -0.0], np.float32)):
        for sc in (0.0, 0.07):
            n0, s0 = len(drawn), len(skipped)
            got = GH._drift(kept, sc, draw, lambda: skipped.append(1))
            d = drawn[-1] if len(drawn) > n0 else rng.normal(size=4)
            want = (kept + sc * d).astype(np.float32)
            neg0 = bool((np.signbit(kept) & (kept == 0)).any())
            ok_ = ok_ and bits_equal(got, want) and (len(drawn) > n0) == (sc != 0.0 or neg0) and (len(skipped) > s0) == (len(drawn) == n0)
            if sc == 0.0 and neg0:                           # (-0 kept: every sign of the draw gives the old formula's)
                for sg in (1.0, -1.0):
                    ok_ = ok_ and bits_equal(GH._drift(kept, 0.0, lambda: np.full(4, sg), None), (kept + 0.0 * np.full(4, sg)).astype(np.float32))
    C.check(ok_, "_drift: at scale 0 not drawn (its counts raised instead) and equal to the bit to the old formula (kept 0, values, "
                 "denormals); -0 kept: drawn and equal for either sign; at scale 0.07 drawn and equal")
    import game_dice as GD
    me = types.SimpleNamespace(n=4, M=2, G=2, dice_key=np.array([5, 9], np.uint64), dice_f=np.array([3, 3], np.int64), _dice_cnt={})
    for nm_ in ("_dice_owner", "_dice_occ", "_dice_arr", "dice_n", "dice_skip"):
        setattr(me, nm_, types.MethodType(getattr(GD.GameDicePart, nm_), me))
    ref_ = types.SimpleNamespace(**{k: v for k, v in vars(me).items() if not callable(v)})
    ref_._dice_cnt = {}
    for nm_ in ("_dice_owner", "_dice_occ", "_dice_arr", "dice_n"):
        setattr(ref_, nm_, types.MethodType(getattr(GD.GameDicePart, nm_), ref_))
    me.dice_skip("speed error", np.arange(4))
    me.dice_skip("speed error", np.array([1, 3]))
    ref_.dice_n("speed error", np.arange(4))
    ref_.dice_n("speed error", np.array([1, 3]))
    after_ = bits_equal(me.dice_n("speed error", np.arange(4)), ref_.dice_n("speed error", np.arange(4)))
    C.check(set(me._dice_cnt) == set(ref_._dice_cnt) and all(bits_equal(me._dice_cnt[k], ref_._dice_cnt[k]) for k in ref_._dice_cnt) and after_,
            "dice_skip: the frame's counts raised as the draws would (twice, the second on two seats), and the next draw of the site "
            "equal to the bit to the one after the draws made ({})".format(after_))
    import game_targets_route as GT
    gi = np.asarray(env.intent_gi, np.int64)

    def old():
        on_map = np.array([k not in (0, GT.EN_INTENT) and gi[k] < 0 and k not in env.intent_more for k in range(len(GT.INTENTS))], bool)
        return np.repeat(on_map[None, :], env.n, 0)
    a1, a2 = env.target_absent(), env.target_absent()
    first = bits_equal(a1, old()) and a1 is not a2 and bits_equal(a1, a2)
    gi0, more0 = list(env.intent_gi), dict(env.intent_more)
    try:
        k_ = next(k for k in range(1, len(GT.INTENTS)) if k != GT.EN_INTENT and gi[k] >= 0)
        env.intent_gi = list(env.intent_gi)
        env.intent_gi[k_] = -1
        gi = np.asarray(env.intent_gi, np.int64)
        second = bits_equal(env.target_absent(), old()) and bool(env.target_absent()[0, k_])
        env.intent_more = dict(env.intent_more)
        env.intent_more[k_] = [0]
        third = bits_equal(env.target_absent(), old()) and not bool(env.target_absent()[0, k_])
    finally:
        env.intent_gi, env.intent_more = gi0, more0
    gi = np.asarray(env.intent_gi, np.int64)
    C.check(first and second and third and bits_equal(env.target_absent(), old()),
            "target_absent: equal to the old formula ({} absent), a new array a call; made again when intent_gi changed ({}) and when "
            "intent_more changed ({})".format(int(a1[0].sum()), second, third))


def test_books(save, save_rg, root, frames=300):
    import pickle
    import tempfile
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="qlbot2_books_")

    def child(args, path):
        r = subprocess.run([sys.executable, "-m", "tests.server.test_frame_trims"] + args + ["--out", path], cwd=C.ROOT, capture_output=True,
                           text=True, creationflags=C.child_flags())
        if r.returncode != 0:
            print(r.stderr[-2000:])
        return path
    for nm, sv in (("3.0d", save), ("ex_3.0_2", save_rg)):
        for forced in (True, False):
            fn = "forced" if forced else "free"
            res = [pickle.load(open(child(["--save", sv, "--books", "{}{}".format(int(kept), int(forced))], os.path.join(tmp, "{}_{}{}.pkl".format(
                nm, int(kept), int(forced)))), "rb")) for kept in (False, True)]
            srv, old = res
            C.check(not srv["books"] and not srv["lists"] and srv["rows"] == "Unkept" and old["books"] and old["rows"] == "ItemRows"
                    and srv["skipped"].get(3) == frames and srv["skipped"].get(8) == frames and srv["skipped"].get(11, 0) == frames,
                    "{} {}: the server keeps no books (training_books {}, the lists kept {}, the item rows {}); the outputs left out of the draw "
                    "on {} frames: {}".format(nm, fn, srv["books"], srv["lists"], srv["rows"], frames, srv["skipped"]))
            ps, po = srv["pads"], old["pads"]
            C.check((not srv["f30"] and ps["on_tick"] + ps["off_tick"] == 0) or
                    (ps["tick"] > 0 and ps["on_tick"] == ps["tick"] and ps["off_tick"] == 0 and po["on_tick"] + po["off_tick"] == frames),
                    "{} {}: the item picker's pads made at the brain's ticks alone ({} ticks: made on {}, on {} other frames; with them made "
                    "every frame: {})".format(nm, fn, ps["tick"], ps["on_tick"], ps["off_tick"], po["on_tick"] + po["off_tick"]))
            same, books_differ = [], set()
            for u, v in zip(srv["res"], old["res"]):
                ok = all(bits_equal(u[k], v[k]) if isinstance(u[k], np.ndarray) else u[k] == v[k] for k in u if k != "env")
                ok = ok and all(u["env"].get(k) == v["env"].get(k) for k in set(u["env"]) | set(v["env"]) if k not in BOOKS)
                same.append(ok)
                books_differ |= {k for k in BOOKS if u["env"].get(k) != v["env"].get(k)}
            C.check(len(same) == frames and all(same) and books_differ,
                    "{} {}: {} of {} frames of the recorded game ({}, seed {}) without the books and the unread draws equal to the bit to the "
                    "frames with them (his actions, logits, command, inputs, memory, brain, item picker's state, lean, the movement network's "
                    "inputs, and the game's {} other arrays); the books that differ: {}".format(
                        nm, fn, sum(same), len(same), srv["map"], srv["seed"], len([k for k in srv["res"][0]["env"] if k not in BOOKS]),
                        sorted(books_differ)))


# ---------------------------------------------------------------------------------------------------------------- the small items
def ref_in_small_items(self, F):
    """game/game_senses_hunt.py _in_small_items before W-230 (ad8ef00): place by place and slot by slot, as the reference"""
    import numpy as np
    import game_senses_hunt as G
    n_seats = self.n
    out = np.zeros((n_seats, G.N_ITEMS), np.float32)
    item_ids, places = self.sm_ids, self.sm_places
    if not item_ids or self.sm_bel is None or len(self.sm_bel) != n_seats:
        return out
    route = self.route
    seats = np.arange(n_seats)
    place_points, kinds, per_place = self._sm_facts()[:3]
    if route is not None and self.sm_g0 is None:
        self.sm_g0 = route.add_goals(place_points)
    if route is not None:
        node = route.locate(F.pos)
        node_off_s = np.linalg.norm(route.nodes[node] - F.pos, axis=1) / 320.0
        way_s = route.T[self.sm_g0:self.sm_g0 + len(places), node] + node_off_s[None, :]
    else:
        way_s = np.linalg.norm(place_points[:, None, :] - F.pos[None, :, :], axis=2) / 320.0
    order = np.argsort(way_s, axis=0)[:G.SM_SLOTS]
    is_up = np.zeros((len(places), n_seats), bool)
    gives = np.zeros((len(places), n_seats), np.float32)
    for place_idx, members in enumerate(places):
        (kind, amount, respawn_s, cap, _), member_respawn_s, _ = per_place[place_idx]
        member_up = np.stack([self.sm_bel[:, member] >= member_respawn_s[j] for j, member in enumerate(members)], 0)
        is_up[place_idx] = member_up.any(0)
        own = self.hp if kind == "hp" else self.armor
        gives[place_idx] = np.minimum(np.maximum(float(cap) - own, 0.0), float(amount) * member_up.sum(0)) / 50.0
    if G.SM_PASS:
        if self.sm_open is None or self.sm_open.shape != (len(places), n_seats):
            self.sm_open, self.sm_took = np.zeros((len(places), n_seats), bool), np.zeros((n_seats, len(places)), bool)
        group_size = self._others_arr().shape[1] + 1
        items_up_truth = self.item_up[seats // group_size]
        gives_truth = np.zeros((len(places), n_seats), np.float32)
        for place_idx in range(len(places)):
            (kind, amount, respawn_s, cap, _), _, member_items = per_place[place_idx]
            own = self.hp[:n_seats] if kind == "hp" else self.armor[:n_seats]
            gives_truth[place_idx] = np.minimum(np.maximum(float(cap) - own, 0.0), float(amount) * items_up_truth[:, member_items].sum(1))
        alive = (self.hp[:n_seats] > 0)[None, :]
        new_open = ~self.sm_open & (way_s < 1.0) & (gives_truth > 0) & alive
        took_open = (self.sm_open | new_open) & self.sm_took.T
        pass_counts = self.stats["sm_pass"]
        np.add.at(pass_counts, kinds, new_open.sum(1))
        np.add.at(pass_counts, 5 + kinds, took_open.sum(1))
        self.sm_open = (self.sm_open | new_open) & ~self.sm_took.T & (way_s < 2.0) & alive
        self.sm_took[:] = False
    for slot in range(order.shape[0]):
        col = slot * G.SM_F
        if slot == G.SM_SLOTS - 1:
            out[:, col] = 1.0
            col += 1
        place = order[slot]
        out[seats, col + kinds[place]] = 1.0
        place_point = place_points[place]
        out[:, col + 5:col + 8] = np.clip(F.rot(place_point - F.pos) / 1000.0, -3, 3)
        slot_way_s = way_s[place, seats]
        out[:, col + 8] = np.where(slot_way_s < 1e8, np.minimum(slot_way_s / 10.0, 3.0), 3.0)
        if route is not None:
            next_node = route.next[self.sm_g0 + place, node]
            step_dir = F.rot(np.where((next_node >= 0)[:, None], route.nodes[np.maximum(next_node, 0)], place_point) - F.pos)[:, :2]
            out[:, col + 9:col + 11] = step_dir / (np.linalg.norm(step_dir, axis=1, keepdims=True) + 1e-6)
        out[:, col + 11] = is_up[place, seats]
        out[:, col + 12] = gives[place, seats]
    return out


def ref_sm_update(self):
    """game/game_senses_hunt.py _sm_update before W-230 (ad8ef00): the look item by item, as the reference"""
    import numpy as np
    import game_senses_hunt as G
    item_ids = self.sm_ids
    if not item_ids:
        return
    n_seats = self.n
    if self.sm_bel is None or len(self.sm_bel) != n_seats:
        self.sm_bel = np.full((n_seats, len(item_ids)), 99.0, np.float32)
    self.sm_bel = np.minimum(self.sm_bel + G.DT, 99.0).astype(np.float32)
    group_size = self._others_arr().shape[1] + 1
    group = np.arange(n_seats) // group_size
    items_up = self.item_up[:, item_ids]
    pos = self.state[:, :3]
    if self.sm_prev is not None and self.sm_prev.shape == items_up.shape:
        for match_idx, slot in zip(*np.nonzero(self.sm_prev & ~items_up)):
            members = np.arange(match_idx * group_size, (match_idx + 1) * group_size)
            in_earshot = np.linalg.norm(pos[members] - self.item_pos[item_ids[slot]], axis=1) < self._evt_reach(members)
            in_earshot &= self._hear_ok(members, pos=self.item_pos[item_ids[slot]])
            self.sm_bel[members[in_earshot], slot] = 0.0
    self.sm_prev = items_up.copy()
    if self.bel_tick % 16:
        return
    eye = self._eye(self.state)
    yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
    view_dir = np.stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
    cone_cos = self.fov()[2][:n_seats]
    for slot, item in enumerate(item_ids):
        to_item = self.item_pos[item][None, :] - eye
        dist = np.linalg.norm(to_item, axis=1) + 1e-6
        item_dir = (to_item / dist[:, None]).astype(np.float32)
        facing = np.nonzero(((item_dir * view_dir).sum(1) > cone_cos) & (dist < G.BELIEF_SEE) & (self.hp > 0))[0]
        if not len(facing):
            continue
        target = np.broadcast_to(self.item_pos[item][None, :], (len(facing), 3))
        seers = facing[self._sense_sees(facing, eye[facing], target, item_dir[facing], dist[facing], G.BELIEF_SEE)]
        if not len(seers):
            continue
        is_up = items_up[group[seers], slot]
        respawn_s = float(self.item_def[item][2])
        since_s = self.sm_bel[seers, slot]
        self.sm_bel[seers, slot] = np.where(is_up, 99.0, np.where(since_s >= respawn_s, respawn_s / 2.0, since_s))


def ref_belief_items(self):
    """game/game_senses_hunt.py _belief_items before W-230 (ad8ef00): the look item by item, as the reference"""
    import numpy as np
    import game_senses_hunt as G
    n_seats = self.n
    eye = self._eye(self.state)
    yaw_rad, pitch_rad = np.radians(self.yaw), np.radians(self.pitch)
    view_dir = G._stack([np.cos(pitch_rad) * np.cos(yaw_rad), np.cos(pitch_rad) * np.sin(yaw_rad), -np.sin(pitch_rad)], 1)
    group_size = self._others_arr().shape[1] + 1
    group = np.arange(n_seats) // group_size
    route_items = np.array(self.route_item)
    items_up = self.item_up[:, route_items]
    self.bel_t = np.minimum(self.bel_t + G.DT, 99.0).astype(np.float32)
    pos = self.state[:, :3]
    if self.bel_prev is not None and self.bel_prev.shape == items_up.shape:
        for match_idx, goal in zip(*np.nonzero(self.bel_prev & ~items_up)):
            members = np.arange(match_idx * group_size, (match_idx + 1) * group_size)
            in_earshot = G._norm(pos[members] - self.item_pos[route_items[goal]], axis=1) < self._evt_reach(members)
            in_earshot &= self._hear_ok(members, pos=self.item_pos[route_items[goal]])
            self.bel_t[members[in_earshot], goal] = 0.0
            taken_at = self.item_pos[route_items[goal]]
            took_it = G._norm(pos[members] - taken_at, axis=1) < 120.0
            known_pos = np.asarray(self.known, np.float32)[members]
            saw_it = np.asarray(self.acquired, bool)[members] & (G._norm(known_pos - taken_at, axis=1) < 150.0)
            heard_only = members[in_earshot & ~took_it & ~saw_it]
            if len(heard_only):
                self.bel_t[heard_only, goal] = (G.SM_ITEM_SD * self.dice_n("item taken heard time", heard_only)).astype(np.float32)
    self.bel_prev = items_up.copy()
    self.bel_tick += 1
    if self.bel_tick % 4:
        return
    for goal, item in enumerate(route_items):
        to_item = self.item_pos[item][None, :] - eye
        dist = G._norm(to_item, axis=1) + 1e-6
        item_dir = (to_item / dist[:, None]).astype(np.float32)
        facing = np.nonzero(((item_dir * view_dir).sum(1) > self.fov()[2][:n_seats]) & (dist < G.BELIEF_SEE) & (self.hp > 0))[0]
        if not len(facing):
            continue
        target = np.broadcast_to(self.item_pos[item][None, :], (len(facing), 3))
        seers = facing[self._sense_sees(facing, eye[facing], target, item_dir[facing], dist[facing], G.BELIEF_SEE)]
        if not len(seers):
            continue
        is_up = items_up[group[seers], goal]
        respawn_s = float(self.item_def[item][2])
        since_s = self.bel_t[seers, goal]
        self.bel_t[seers, goal] = np.where(is_up, 99.0, np.where(since_s >= respawn_s, respawn_s / 2.0, since_s))


def small_child(map_name):
    """(a child process: one game a process) every frame's small items' inputs and the items' looks, against the loops they replaced"""
    import copy
    import numpy as np
    from tests.names import game as T
    env = T.build(map_name, matches=3, seed=13)
    rng = np.random.default_rng(6)
    import duel_env_ffa as E
    if map_name in SIGHT_OF:                                 # (the sight's two rules: the box ray and the line to its place, SENSE_POINT)
        sa = dict(getattr(env, "seat_aim", None) or {})
        sa["SENSE_POINT"] = np.array(SIGHT_OF[map_name][:env.n], np.float32)
        env.seat_aim = sa
    real_si, real_sm, real_bi = env._in_small_items, env._sm_update, env._belief_items
    st = dict(si=0, si_eq=0, sm=0, sm_eq=0, sm_looks=0, sm_seen=0, bi=0, bi_eq=0, bi_looks=0, bi_seen=0)
    SI_KEEP = ("sm_open", "sm_took", "sm_g0")
    SM_KEEP = ("sm_bel", "sm_prev", "_dice_cnt")
    BI_KEEP = ("bel_t", "bel_prev", "bel_tick", "_dice_cnt")

    def snap(names):
        return {k: copy.deepcopy(getattr(env, k)) for k in names}

    def put(d):
        for k, v in d.items():
            setattr(env, k, copy.deepcopy(v))

    def eq(x, y):
        if isinstance(x, dict):
            return set(x) == set(y) and all(eq(x[k], y[k]) for k in x)
        if x is None or y is None or isinstance(x, (int, float)):
            return x == y
        return bits_equal(x, y)

    def si(F):
        pre, pp = snap(SI_KEEP), env.stats["sm_pass"].copy()
        ref = ref_in_small_items(env, F)
        post_ref, pp_ref = snap(SI_KEEP), env.stats["sm_pass"].copy()
        put(pre)
        env.stats["sm_pass"][...] = pp
        out = real_si(F)
        st["si"] += 1
        st["si_eq"] += int(bits_equal(out, ref) and bits_equal(env.stats["sm_pass"], pp_ref) and all(eq(post_ref[k], getattr(env, k)) for k in SI_KEEP))
        return out

    def run(ref_fn, real_fn, keep, tag, look, bel):
        pre = snap(keep)
        ref_fn(env)
        post_ref = snap(keep)
        put(pre)
        real_fn()
        st[tag] += 1
        st[tag + "_looks"] += int(look())
        b0 = pre[bel]                                       # (a belief moved by more than the clock: a look or a sound)
        st[tag + "_seen"] += int(b0 is not None and post_ref[bel] is not None and b0.shape == post_ref[bel].shape and not bits_equal(
            post_ref[bel], np.minimum(b0 + E.DT, 99.0).astype(np.float32)))
        st[tag + "_eq"] += int(all(eq(post_ref[k], getattr(env, k)) for k in keep))

    def sm():
        run(ref_sm_update, real_sm, SM_KEEP, "sm", lambda: env.bel_tick % 16 == 0, "sm_bel")

    def bi():
        run(ref_belief_items, real_bi, BI_KEEP, "bi", lambda: env.bel_tick % 4 == 0, "bel_t")
    env._in_small_items, env._sm_update, env._belief_items = si, sm, bi
    for f in range(600):
        if f % 100 == 1:                                     # (beliefs set anywhere from 0 to 40 s: the looks have something to change)
            for k in ("sm_bel", "bel_t"):
                v = getattr(env, k)
                if v is not None:
                    setattr(env, k, rng.uniform(0.0, 40.0, v.shape).astype(np.float32))
        a = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1).astype(np.int64)
        env.step(a)
    pt = int(np.asarray(env.seat("SENSE_POINT"), bool).sum())
    C.check(st["si"] >= 600 and st["si_eq"] == st["si"] and len(env.sm_places) > 0,
            "{}: {} of {} frames' small items' inputs, SM_PASS's counter and its state equal to the bit to the loops' ({} seats, {} places)".format(
                map_name, st["si_eq"], st["si"], env.n, len(env.sm_places)))
    C.check(st["sm"] >= 600 and st["sm_eq"] == st["sm"] and st["sm_looks"] > 30 and st["sm_seen"] > 0,
            "{}: {} of {} frames' small items' beliefs and the dice's counts equal to the bit to the loop's ({} looks; frames where a belief "
            "moved beyond the clock: {}; {} seats of {} trace a point)".format(map_name, st["sm_eq"], st["sm"], st["sm_looks"], st["sm_seen"], pt,
                                                                              env.n))
    C.check(st["bi"] >= 600 and st["bi_eq"] == st["bi"] and st["bi_looks"] > 100 and st["bi_seen"] > 0,
            "{}: {} of {} frames' item beliefs and the dice's counts equal to the bit to the loop's ({} looks; frames where a belief moved "
            "beyond the clock: {})".format(map_name, st["bi_eq"], st["bi"], st["bi_looks"], st["bi_seen"]))


def main():
    root = C.setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=os.path.join(root, "data", "runs", "duel_gru_3_0d", "policy.pt"))
    ap.add_argument("--save-rg", default=os.path.join(root, "data", "exploiters", "ex_3.0_2", "policy_u260.pt"))
    ap.add_argument("--small-map", default=None, help="(the child process of one map's small items)")
    ap.add_argument("--rows", default=None, help="(a child process: the weapon side made and forced, as two digits)")
    ap.add_argument("--rows-flag", action="store_true", help="(a child process: the server's rows_read for --save)")
    ap.add_argument("--books", default=None, help="(a child process: the books kept and forced, as two digits)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.small_map:
        small_child(a.small_map)
        C.finish()
    if a.rows:
        rows_child(a.save, root, a.rows[0] == "1", a.rows[1] == "1", a.out)
        return
    if a.rows_flag:
        rows_flag_child(a.save, a.out)
        return
    if a.books:
        books_child(a.save, root, a.books[0] == "1", a.books[1] == "1", a.out)
        return
    from server import seat as SE
    g = SE.ServerGame(a.save, "bloodrun", seed=5, run="duel_gru_3_0d")   # (first: the game loads the settings under the save's block)
    test_dice()
    test_dice_occ()
    test_unread_group(g.env)
    test_adds_kept(g)
    test_legs_read(g)
    test_rows(a.save, a.save_rg, root)
    test_draw_outputs_skip()
    test_evd_drift_absent(g.env)
    test_books(a.save, a.save_rg, root)
    for m in SMALL_MAPS:
        r = subprocess.run([sys.executable, "-m", "tests.server.test_frame_trims", "--small-map", m], cwd=C.ROOT, capture_output=True, text=True,
                           creationflags=C.child_flags())
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith(("ok", "FAIL"))]
        for ln in lines:
            print("   " + ln)
        C.check(r.returncode == 0 and lines and not any(ln.startswith("FAIL") for ln in lines),
                "the small items on {} (child process: exit {})".format(m, r.returncode) + ("" if r.returncode == 0 else r.stderr[-1500:]))
    C.finish()


if __name__ == "__main__":
    main()
