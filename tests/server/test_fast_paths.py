"""(W-S03; CLAUDE.md rule 8) The server brain's four faster paths each do what their names say and change no number he computes. Feeds the
decision: may 3.0d's server play through them (the brain's frame faster on one core, his inputs, scores, memories and draws equal to the
bit to the code before them)?

    python -m tests.server.test_fast_paths [--save data/runs/duel_gru_3_0d/policy.pt] [--save30f <a 3.0f save>] [--frames30f 400]

  draw30's switch      teacher/train/draw30.py frame(log_probs=False): step 6 is not computed (no distribution made, no log-probability
                       asked: each group's .ds and .lps None) and nothing else changes against log_probs=True: the actions, the keys that
                       will play, the leans, every group's final scores and its own draws (3.0g G1a: the draws are the seats' dice, no
                       stream: the draw makes no distribution, log_probs=True makes them once a network); step 1's draws (each group's
                       .act) the same but for the outputs nothing reads, not drawn with it off (W-243, draw30.unread_outputs: turn and
                       pitch at least; 0 there). Two cases:
                       60,000 seats of one network without the part; the server's shape (two seats, one row a network, the
                       movement-and-aim part with non-zero weights on one, the fingers of the built game)
  the trace            checks/torch_seats.py TracedStep, the server's step (ServerGame, Blood Run, frames made here): made and checked
                       in the game's load (ServerGame.warm_up, 2026-12-19: the eager step plays its first 80 calls with the trace
                       compared beside it, on frames of a game of its own), so that every played frame's call is the trace's; every call's logits,
                       memory and the movement part's add equal to the bit to the eager step's on the same arguments; the trace reads
                       the network's own weights (a weight changed in place: the trace's answer is eager's); a difference while it is
                       checked drops it for good (the eager step answers); a condition it holds as fixed changed (the brain token's
                       gate) drops it for good and the eager step answers under the new value; (3.0f, S6) a 3.0f save (--save30f: the
                       start's, or any 3.0f save) on the server in a child process: the trace takes the side tables as arguments and
                       returns net.f30's tensors; on every call it answers, its logits, memory, the movement part's add and net.f30's
                       tensors equal to the bit to the eager step's; its ms a server frame beside 3.0d's on the same frames (printed)
  the fast draw        runtime/fast_dist.py FastCat.sample(gen) on one row on the CPU: 52,000 draws (4,000 frames of the 13 outputs'
                       sizes, scores of every spread, masked values) equal to torch.multinomial's from a generator seeded alike, the two
                       generators' states equal after; the process's own check (fast_draw_agrees) passes and turned the fast draw on;
                       several rows and no generator still draw through torch.multinomial (equal to it)
  the small items' facts   game/game_senses_hunt.py _sm_facts, on Blood Run, Aerowalk and Campgrounds (a child process a map: one game a
                       process): 300 frames of random keys; every frame's small items' inputs and the counters they move equal to the bit
                       to those computed with the facts worked out afresh; the facts made once a map (the same object every frame) and
                       made again when the places are another object"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

CACHE_MAPS = ("bloodrun", "aerowalk", "campgrounds")


def bits_equal(a, b):
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        a, b = a.detach().cpu().numpy(), b.detach().cpu().numpy()
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        return bool((a.view(np.uint8) == b.view(np.uint8)).all())
    return bool((a == b).all())


# ---------------------------------------------------------------------------------------------------------------- draw30's switch
def draw_both(make_groups, fingers, who, N, sample_seed, dice_seed):
    """draw30.frame twice on the same groups' inputs (log_probs True, then False), counting the distributions made and the
    log-probabilities asked in each -> (out_on, out_off, counts_on, counts_off, gens_on, gens_off)"""
    import torch
    from runtime.fast_dist import FastCat
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    import game_base3 as B
    tt = torch.as_tensor(B.TURN, dtype=torch.float32)
    pt = torch.as_tensor(B.PITCH, dtype=torch.float32)
    res = []
    classes = (FastCat, TP.KeyCat, TP.JumpCat)
    dists0, lp0 = D.TP.dists, [c.__dict__["log_prob"] for c in classes]
    unread0 = D.unread_outputs
    for on in (True, False):
        cnt = dict(dists=0, log_prob=0)
        skips = []

        def unread(g, log_probs, _s=skips):              # (W-243: the outputs each group's draw left undrawn, in order of the groups)
            out_ = unread0(g, log_probs)
            _s.append(out_)
            return out_

        def dists(lg, _c=cnt):
            _c["dists"] += 1
            return dists0(lg)

        def counted(f, _c=cnt):
            def log_prob(self, v):
                _c["log_prob"] += 1
                return f(self, v)
            return log_prob
        D.TP.dists = dists
        D.unread_outputs = unread
        for c, f in zip(classes, lp0):
            c.log_prob = counted(f)
        try:
            dg = __import__("dice").SeatDice.made(N, dice_seed + 1000 * sample_seed)
            groups = make_groups()
            with torch.no_grad():
                out = D.frame(groups, fingers, who, torch.zeros((N, 2), dtype=torch.float64), torch.ones(N, dtype=torch.bool), dg, tt, pt,
                              log_probs=on)
        finally:
            D.TP.dists = dists0
            D.unread_outputs = unread0
            for c, f in zip(classes, lp0):
                c.log_prob = f
        res.append((out, cnt, skips))
    assert TP.dists is dists0 and D.unread_outputs is unread0
    return res


def check_draw(label, res):
    import torch
    (o1, c1, s1), (o0, c0, s0) = res
    n_groups = len(o1["groups"])
    C.check(c1["dists"] == n_groups and c1["log_prob"] == 13 * n_groups and c0["dists"] == 0 and c0["log_prob"] == 0,
            "{}: log_probs on makes the distributions once a network and asks {} log-probabilities; off makes none (the draw is the "
            "seats' dice, 3.0g G1a) and asks none (on {} / {}, off {} / {})".format(label, 13 * n_groups, c1["dists"], c1["log_prob"], c0["dists"], c0["log_prob"]))
    C.check(all(g.ds is None and g.lps is None for g in o0["groups"]) and all(g.ds is not None and len(g.lps) == 13 for g in o1["groups"]),
            "{}: off leaves each group's .ds and .lps None; on fills them".format(label))
    def drawn_equal(a, b, skip):                         # (W-243: with the switch off the outputs nothing reads are not drawn: 0 in step
        keep = [i for i in range(a.shape[1]) if i not in skip]   # 1's draws, every other output's draw equal to the bit)
        return bits_equal(a[:, keep], b[:, keep]) and bool((b[:, list(skip)] == 0).all())
    same = bits_equal(o1["act"], o0["act"]) and bits_equal(o1["lean"], o0["lean"]) and \
        ((o1["keys"] is None and o0["keys"] is None) or bits_equal(o1["keys"], o0["keys"])) and \
        all(bits_equal(a.logits, b.logits) and bits_equal(a.own, b.own) and drawn_equal(a.act, b.act, sk)
            for a, b, sk in zip(o1["groups"], o0["groups"], s0))
    C.check(same and s1 == [()] * n_groups and len(s0) == n_groups and all({3, 4} <= set(sk) for sk in s0),
            "{}: the actions, keys that will play, leans, every network's final scores and its own draws equal to the bit with the switch "
            "off; step 1's draws equal but for the outputs not drawn with it off (0: {}; on: none undrawn)".format(label, s0))


def test_draw_switch_many():
    import numpy as np
    import torch
    import aim_dice as AD
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    N = 60_000
    g = torch.Generator().manual_seed(21)
    lg = torch.randn(N, sum(TP.ACTION_DIMS), generator=g) * 2.0
    z = torch.zeros(N, 512)

    def groups():
        return [D.Group(lg.clone(), z, None, torch.arange(N), torch.ones(N, dtype=torch.bool), AD.keep_share(127.0))]
    check_draw("60,000 seats, one network without the part", draw_both(groups, None, np.ones(N, bool), N, 31, 32))


def test_draw_switch_server_shape(env):
    import numpy as np
    import torch
    import aim_dice as AD
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    from teacher.train import move_aim as MA
    part = MA.MoveAim()
    g = torch.Generator().manual_seed(23)
    with torch.no_grad():
        for hd in (part.keys, part.aim, part.fire):
            hd[2].weight.copy_(torch.randn(hd[2].weight.shape, generator=g) * 0.3)
            hd[2].bias.copy_(torch.randn(hd[2].bias.shape, generator=g) * 0.3)
    N = env.n
    for k in range(50):
        lg = torch.randn(N, sum(TP.ACTION_DIMS), generator=g) * 2.0
        z = torch.randn(N, 512, generator=g) * 0.5

        def groups(lg=lg, z=z):
            return [D.Group(lg[:1].clone(), z[:1], part, torch.tensor([0]), torch.ones(1, dtype=torch.bool), AD.keep_share(127.0)),
                    D.Group(lg[1:].clone(), z[1:], None, torch.tensor([1]), torch.ones(1, dtype=torch.bool), 0.0)]
        res = draw_both(groups, env, np.asarray(env.script)[:N] == 0, N, 100 + k, 200 + k)
        if k in (0, 49):
            check_draw("the server's shape (two seats, a network each, the part on one), frame {}".format(k + 1), res)
        elif not bits_equal(res[0][0]["act"], res[1][0]["act"]):
            C.check(False, "the server's shape, frame {}: the actions differ with the switch off".format(k + 1))


# ---------------------------------------------------------------------------------------------------------------- the trace
def server_frames(g):
    """frame(forced=None) -> out, snapshots made here (as tests/server/test_seat.py): two seats standing on Blood Run, the person moving
    a little each frame, his own seat where the server's command would take it is not followed (the game is not here)"""
    import numpy as np
    env = g.env
    names = g.weapons
    p0, p1 = env.state[0, :3].copy(), env.state[1, :3].copy()
    t = [1000.0]

    def seat(i, pos, k):
        return dict(id=i, alive=True, pos=[float(v) for v in pos], vel=[0.0, 0.0, 0.0], view=[0.0, (90.0 * i + 3.0 * k) % 360.0 - 180.0],
                    health=125, armor=0, weapon=5, has={n: n in ("rl", "mg", "g") for n in names},
                    ammo={n: (10 if n == "rl" else 100 if n == "mg" else 0) for n in names}, ducked=False, buttons=0, up=0, score=0, kills=0,
                    deaths=0, dmg_dealt=0, dmg_taken=0, ground=True)
    items = [(100 + k, "item_armor_shard", *[float(v) for v in env.item_pos[k]], True, 0, False) for k in range(env.nI)]
    count = [0]

    def frame():
        t[0] += 0.025
        count[0] += 1
        k = count[0]
        q1 = p1 + np.array([40.0 * np.sin(k / 20.0), 40.0 * np.cos(k / 20.0), 0.0], np.float32)
        snap = dict(t=t[0], seats=[seat(0, p0, k), seat(1, q1, k)], missiles=[], items_now_ms=int(t[0] * 1000), items=list(items),
                    game=dict(t0=None, timelimit_s=600.0, overtime_s=0.0, level_s=None, scoreboard=False))
        return g.frame(snap)
    return frame


def test_trace(g):
    import torch
    from checks import torch_seats as TS
    side = g.side
    ts = side.traced
    net = side.net
    C.check(isinstance(ts, TS.TracedStep) and ts.state == "on" and ts.checked == TS.TRACE_CHECK_FRAMES and (g.warm or {}).get("trace") == "on",
            "the server's side steps through TracedStep, made and checked on {} calls in the game's load (state {}, checked {}; the "
            "warm-up {})".format(TS.TRACE_CHECK_FRAMES, ts.state, ts.checked, g.warm))
    said = []
    ts.say = said.append
    seen = dict(checked_at=[], cmp=[], args=None)
    call0 = ts.__call__

    class Watch:
        def __call__(self, x, h, xl, bt, g2, ab, side=None):
            st = ts.state
            lg, h2 = call0(x, h, xl, bt, g2, ab)
            seen["checked_at"].append(st)
            seen["args"] = (x, h, xl, bt, g2, ab)
            if st == "on":                                   # every call the trace answers: eager on the same arguments, compared
                t_la = net.legs_add
                e_lg, _, e_h2 = net.step(x, h, xl=xl, bt=bt, g2=g2, value=False, absent=ab)
                seen["cmp"].append(bits_equal(lg, e_lg) and bits_equal(h2, e_h2) and bits_equal(t_la, net.legs_add))
                net.zl, net.legs_add = h2, t_la
            return lg, h2
    side.traced = Watch()
    frame = server_frames(g)
    with torch.inference_mode():
        for _ in range(200):
            frame()
    side.traced = ts
    n_check = sum(1 for s in seen["checked_at"] if s in ("new", "checking"))
    C.check(n_check == 0 and ts.state == "on" and ts.checked == TS.TRACE_CHECK_FRAMES,
            "every played frame's call is the trace's: none made or checked in play (made or checked in play: {}; state {}, checked {})".format(
                n_check, ts.state, ts.checked))
    C.check(len(seen["cmp"]) == 200 and all(seen["cmp"]),
            "the trace's {} answers (logits, memory, the movement part's add) each equal to the bit to the eager step's on the same "
            "arguments".format(len(seen["cmp"])))
    x, h, xl, bt, g2, ab = seen["args"]
    with torch.no_grad():                                    # (the network's own weights: a weight changed in place, the trace answers as eager)
        t0 = ts.fn(x, h, xl, bt, *g2, ab)[0]
        b0 = net.pi.bias.clone()
        net.pi.bias.add_(0.01)
        t_lg = ts.fn(x, h, xl, bt, *g2, ab)[0]
        e_lg = net.step(x, h, xl=xl, bt=bt, g2=g2, value=False, absent=ab)[0]
        net.pi.bias.copy_(b0)
        t_back = ts.fn(x, h, xl, bt, *g2, ab)[0]
    C.check(bits_equal(t_lg, e_lg) and not bits_equal(t_lg, t0) and bits_equal(t_back, t0),
            "the trace reads the network's own weights: a weight changed in place, its logits are the eager step's under it, and its "
            "first ones when it is put back")
    with torch.inference_mode():
        bad = TS.TracedStep(net, check_frames=3, say=said.append)    # (a trace that answers differently while it is checked)
        bad(x, h, xl, bt, g2, ab)
        fn0 = bad.fn
        bad.fn = lambda *a: (fn0(*a)[0] + 1e-6,) + tuple(fn0(*a)[1:])
        lg_b, _ = bad(x, h, xl, bt, g2, ab)
        e_lg = net.step(x, h, xl=xl, bt=bt, g2=g2, value=False, absent=ab)[0]
        C.check(bad.state == "off" and bits_equal(lg_b, e_lg) and "differ" in (bad.why or ""),
                "a trace whose logits differ while it is checked is dropped for good and the eager step answers ({})".format(bad.why))
        bg0 = float(net.attn.bgate)                          # (a condition the trace holds as fixed changes: the brain token's gate)
        net.attn.bgate = bg0 * 0.5
        lg_t, _ = ts(x, h, xl, bt, g2, ab)
        e_lg = net.step(x, h, xl=xl, bt=bt, g2=g2, value=False, absent=ab)[0]
        st = ts.state
        net.attn.bgate = bg0
        lg_after, _ = ts(x, h, xl, bt, g2, ab)
        e_after = net.step(x, h, xl=xl, bt=bt, g2=g2, value=False, absent=ab)[0]
        C.check(st == "off" and bits_equal(lg_t, e_lg) and ts.state == "off" and bits_equal(lg_after, e_after) and "fixed" in (ts.why or ""),
                "the brain token's gate changed after the trace was made: dropped for good, the eager step answers under the new gate "
                "and after it is put back")


def trace30f_child(save, frames, out_path):
    """(3.0f S6) one save on the server (ServerGame, Blood Run, the frames of server_frames): the trace with the side tables, checked against
    the eager step on every call it answers (logits, memory, the movement part's add, and net.f30's tensors the draw reads); and the ms of
    each server frame (ServerGame.frame whole, and its network-and-draw part ms_network) once the trace plays -> json"""
    import json
    import time
    import numpy as np
    import torch
    from checks import torch_seats as TS
    from server import seat as SE
    g = SE.ServerGame(save, "bloodrun", seed=5, run="trace_test")
    side, ts = g.side, g.side.traced
    net = side.net
    call0 = ts.__call__
    cmp, states = [], []

    class Watch:
        def __call__(self, x, h, xl, bt, g2, ab, side=None):
            st = ts.state
            lg, h2 = call0(x, h, xl, bt, g2, ab, side=side)
            states.append(st)
            if st == "on":
                t_la, t_f = net.legs_add, dict(net.f30) if net.f30 is not None else None
                e_lg, _, e_h2 = net.step(x, h, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=side)
                ok = bits_equal(lg, e_lg) and bits_equal(h2, e_h2) and bits_equal(t_la, net.legs_add)
                if side is not None:
                    ok = ok and all(bits_equal(t_f[k], net.f30[k]) for k in TS.F30_OUT)
                cmp.append(bool(ok))
                net.zl, net.legs_add = h2, t_la
                if t_f is not None:
                    net.f30 = t_f
            return lg, h2
    side.traced = Watch()
    frame = server_frames(g)
    with torch.inference_mode():
        for _ in range(TS.TRACE_CHECK_FRAMES + 20):
            frame()
    side.traced = ts                                         # (the timing: the trace as the server plays it, nothing beside it)
    ms, ms_net = [], []
    with torch.inference_mode():
        for _ in range(frames):
            t0 = time.perf_counter()
            out = frame()
            ms.append(1000.0 * (time.perf_counter() - t0))
            ms_net.append(float(out["ms_network"]))
    json.dump(dict(f30=bool(side.f30), state=ts.state, why=ts.why, checked=ts.checked, cmp_n=len(cmp), cmp_ok=sum(cmp),
                   ms_frame_median=float(np.median(ms)), ms_frame_p90=float(np.percentile(ms, 90)),
                   ms_network_median=float(np.median(ms_net)), ms_network_p90=float(np.percentile(ms_net, 90)), frames=frames),
              open(out_path, "w"))


def test_trace_30f(save30f, save30d, frames):
    """(3.0f S6) a 3.0f save plays the server through the trace (its side tables among the trace's arguments) to the bit as the eager step;
    its ms a server frame beside 3.0d's on the same frames (one seat, one core: the process's torch threads, as the server's)"""
    import json
    import tempfile
    res = {}
    for nm, sv in (("3.0f", save30f), ("3.0d", save30d)):
        op = os.path.join(tempfile.mkdtemp(prefix="trace30f_"), "out.json")
        r = subprocess.run([sys.executable, "-m", "tests.server.test_fast_paths", "--trace30f", sv, str(frames), op], cwd=C.ROOT,
                           capture_output=True, text=True, creationflags=C.child_flags())
        if r.returncode != 0 or not os.path.exists(op):
            C.check(False, "{}: the server's child failed (exit {}): {}".format(nm, r.returncode, r.stderr[-1500:]))
            return
        res[nm] = json.load(open(op))
    f = res["3.0f"]
    C.check(f["f30"] and f["state"] == "on" and f["cmp_n"] > 0 and f["cmp_ok"] == f["cmp_n"],
            "a 3.0f save on the server: its side part plays, the trace is on (checked {} calls; {}), and its {} answers (logits, memory, the "
            "movement part's add, net.f30's {}) equal to the bit to the eager step's".format(f["checked"], f["why"], f["cmp_n"], ", ".join(
                __import__("checks.torch_seats", fromlist=["F30_OUT"]).F30_OUT)))
    print("   ms a server frame, one seat, {} frames after the trace is on: 3.0f median {:.2f} (90th {:.2f}), its network and draw {:.2f} "
          "({:.2f}); 3.0d median {:.2f} (90th {:.2f}), its network and draw {:.2f} ({:.2f})".format(
              f["frames"], f["ms_frame_median"], f["ms_frame_p90"], f["ms_network_median"], f["ms_network_p90"], res["3.0d"]["ms_frame_median"],
              res["3.0d"]["ms_frame_p90"], res["3.0d"]["ms_network_median"], res["3.0d"]["ms_network_p90"]), flush=True)


# ---------------------------------------------------------------------------------------------------------------- the fast draw
def test_fast_draw():
    import torch
    from runtime import fast_dist as FD
    from teacher import torch_policy as TP
    ok, n = FD.fast_draw_agrees()
    C.check(ok and FD.fast_draw_on() is True, "this torch ({}): the process's own check agrees ({} distributions) and the fast draw is on".format(
        torch.__version__, n))
    g = torch.Generator().manual_seed(41)
    ga, gb = torch.Generator().manual_seed(42), torch.Generator().manual_seed(42)
    n_draw = n_eq = 0
    for k in range(4000):
        spread = float(torch.rand(1, generator=g)) * 8.0
        lg = torch.randn(1, sum(TP.ACTION_DIMS), generator=g) * spread
        if k % 5 == 0:
            lg[0, int(torch.randint(0, lg.shape[1], (1,), generator=g))] = -1e4
        for d in TP.dists(lg):
            got = d.sample(ga)
            want = torch.multinomial(d.probs.reshape(-1, d.probs.shape[-1]), 1, True, generator=gb).T.reshape(d.batch_shape)
            n_draw += 1
            n_eq += int(torch.equal(got, want))
    C.check(n_eq == n_draw == 52_000 and torch.equal(ga.get_state(), gb.get_state()),
            "FastCat.sample on one row: {} of {} draws equal to torch.multinomial's from a generator seeded alike; the streams equal "
            "after (torch {})".format(n_eq, n_draw, torch.__version__))
    lg = torch.randn(64, 61, generator=g)                    # (several rows; no generator: torch.multinomial's own draw)
    from runtime.fast_dist import FastCat
    ga, gb = torch.Generator().manual_seed(43), torch.Generator().manual_seed(43)
    many = torch.equal(FastCat(lg).sample(ga), torch.multinomial(torch.softmax(lg, -1), 1, True, generator=gb).T.reshape(64))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        a = FastCat(lg[:1]).sample()
        torch.manual_seed(44)
        b = torch.multinomial(torch.softmax(lg[:1], -1), 1, True).T.reshape(1)
    C.check(many and torch.equal(a, b), "several rows, and one row without a generator (the trainer's global stream): torch.multinomial's draw")


# ---------------------------------------------------------------------------------------------------------------- the small items' facts
def cache_child(map_name):
    """(a child process: one game a process) the small items' inputs with the facts held against the facts worked out afresh"""
    import numpy as np
    from tests.names import game as T
    env = T.build(map_name, matches=2, seed=7)
    rng = np.random.default_rng(5)
    import duel_env_ffa as E
    real = env._in_small_items
    st = dict(frames=0, equal=0, same_facts=0, facts=None)

    def both(F):
        pre = (None if env.sm_open is None else env.sm_open.copy(), None if env.sm_took is None else env.sm_took.copy(),
               env.stats["sm_pass"].copy(), env.sm_g0)
        held = getattr(env, "_sm_facts_held", None)
        env._sm_facts_held = None                            # (afresh)
        ref = real(F)
        post_ref = (None if env.sm_open is None else env.sm_open.copy(), None if env.sm_took is None else env.sm_took.copy(),
                    env.stats["sm_pass"].copy(), env.sm_g0)
        env.sm_open, env.sm_took, env.sm_g0 = pre[0], pre[1], pre[3]
        env.stats["sm_pass"][...] = pre[2]
        env._sm_facts_held = held                            # (held, as in play)
        out = real(F)
        post = (env.sm_open, env.sm_took, env.stats["sm_pass"], env.sm_g0)
        st["frames"] += 1
        st["equal"] += int(bits_equal(out, ref) and all((a is None and b is None) or bits_equal(a, b) for a, b in zip(post[:3], post_ref[:3]))
                           and post[3] == post_ref[3])
        f = env._sm_facts()
        st["same_facts"] += int(st["facts"] is None or f is st["facts"])
        st["facts"] = st["facts"] or f
        return out
    env._in_small_items = both
    for _ in range(300):
        a = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1).astype(np.int64)
        env.step(a)
    places_n = len(env.sm_places)
    C.check(places_n > 0 and st["frames"] >= 300 and st["equal"] == st["frames"],
            "{}: {} of {} frames' small items' inputs (and the counters they move) equal to the bit with the facts held and afresh ({} places)".format(
                map_name, st["equal"], st["frames"], places_n))
    C.check(st["same_facts"] == st["frames"], "{}: the facts made once ({} frames, one object)".format(map_name, st["same_facts"]))
    f0 = env._sm_facts()
    env.sm_places = [list(p) for p in env.sm_places]
    f1 = env._sm_facts()
    C.check(f1 is not f0 and bits_equal(f1[0], f0[0]) and f1[2] == f0[2], "{}: places given as another object: the facts made again (the same "
                                                                           "numbers)".format(map_name))
    C.check(not f0[0].flags.writeable and not f0[1].flags.writeable, "{}: the held place points and kinds are read-only".format(map_name))


def main():
    root = C.setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=os.path.join(root, "data", "runs", "duel_gru_3_0d", "policy.pt"))
    ap.add_argument("--cache-map", default=None, help="(the child process of one map's small items' facts)")
    ap.add_argument("--save30f", default=os.path.join(root, "data", "runs", "start_30gnc_from_30d", "policy.pt"),
                    help="(3.0f; 3.0g-nc's start: 3.0f's and 3.0g's own no longer load) a 3.0f-shaped save for the server's trace with the side "
                         "tables and its ms a frame")
    ap.add_argument("--frames30f", type=int, default=400)
    ap.add_argument("--trace30f", nargs=3, default=None, help="(the child process of one save's trace and ms on the server)")
    a = ap.parse_args()
    if a.cache_map:
        cache_child(a.cache_map)
        C.finish()
    if a.trace30f:
        import torch
        torch.set_num_threads(1)
        trace30f_child(a.trace30f[0], int(a.trace30f[1]), a.trace30f[2])
        return
    from server import seat as SE
    g = SE.ServerGame(a.save, "bloodrun", seed=5, run="duel_gru_3_0d")   # (first: the game loads the settings under the save's block)
    test_fast_draw()
    test_draw_switch_many()
    test_draw_switch_server_shape(g.env)
    test_trace(g)
    test_trace_30f(a.save30f, a.save, a.frames30f)
    for m in CACHE_MAPS:
        r = subprocess.run([sys.executable, "-m", "tests.server.test_fast_paths", "--cache-map", m], cwd=C.ROOT, capture_output=True, text=True,
                           creationflags=C.child_flags())
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith(("ok", "FAIL"))]
        for ln in lines:
            print("   " + ln)
        C.check(r.returncode == 0 and lines and not any(ln.startswith("FAIL") for ln in lines),
                "the small items' facts on {} (child process: exit {})".format(m, r.returncode) + ("" if r.returncode == 0 else r.stderr[-1500:]))
    C.finish()


if __name__ == "__main__":
    main()
