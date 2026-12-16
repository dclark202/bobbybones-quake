"""(3.0g G1a; CLAUDE.md rule 8) The dice belong to the match: every name of game/dice.py, game/game_dice.py and draw30's dice does what it
says, and a match plays the same frames whatever the other matches of its game are. Feeds the decision: may a run, the checks and the
server rely on each match's own dice (a match's play depends on its key and frame count alone)?

    python -m tests.g30.test_dice [--frames 2000] [--maps bloodrun,campgrounds] [--quick]

  1. the hash: numpy's uint64 and torch's int64 the same bits; the uniforms in (0, 1) with mean 1/2 and variance 1/12; the bell curve's
     mean 0, spread 1, skew 0, kurtosis 3; Gumbel-max shares of a choice equal its odds; no correlation across sites, sides, keys,
     frames and indices (each within 4 standard errors of 0 on 200,000 numbers)
  2. the game's dice (game_dice.GameDicePart): dice_u, dice_n, dice_mu, dice_choice, dice_view's calls (random, uniform, integers,
     choice with odds, permutation, normal, exponential) each of its distribution; a seat's number the same whatever other seats are
     drawn with it; a second draw of a site for one owner in a frame a new number; dice_tick a new frame; seat_dice each seat's key,
     frame and side; the game holds no random generator (numpy's Generator, anywhere in its attributes: _generators); the matches' keys
     all different
  3. a match plays the same frames in a game of 3 matches and in a game of 7 (the same seed: match 0 has the same key in both and the
     same identity), 3.0d's end on every seat through the checks' one player (checks/torch_seats.py), each game in its own process: every
     frame, match 0's two seats' actions, pay, input groups and info rows equal to the bit, on each map of --maps (3.0g-nc: the compare of
     every piece of the match's state, game/match_copy.py match_view, deleted with the copies)
  4. the seats' draws (teacher/train/draw30.py): a seat's actions the same with and without other seats in the frame (and at another
     place in it); held() the same numbers whatever seats are drawn with it"""
import argparse
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402

SAVE = os.path.join(ROOT, "data", "runs", "start_30f_from_30d", "control_30d_end.pt")


def _generators(env):
    """the paths of every numpy random Generator (or RandomState) reachable from the game's attributes (dicts, lists, tuples and objects
    with attributes walked; modules, classes, functions and arrays not entered)"""
    import types
    out, seen = [], set()

    def walk(v, path, depth):
        if id(v) in seen or depth > 6:
            return
        seen.add(id(v))
        if isinstance(v, (np.random.Generator, np.random.RandomState)):
            out.append(path)
            return
        if isinstance(v, (np.ndarray, str, bytes, int, float, bool, type(None), types.ModuleType, type, types.FunctionType,
                          types.MethodType, types.BuiltinFunctionType)):
            return
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, "{}[{!r}]".format(path, k), depth + 1)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(x, "{}[{}]".format(path, i), depth + 1)
        elif hasattr(v, "__dict__"):
            for k, x in vars(v).items():
                walk(x, "{}.{}".format(path, k), depth + 1)
    walk(env, "env", 0)
    return out


def _z(x, mean, sd_one, n):
    return abs(float(x) - mean) / (sd_one / np.sqrt(n))


def test_hash():
    import torch
    import dice as D
    N = 200_000
    keys = D.match_keys(5, 64)
    k_np = keys[np.arange(N) % 64]
    idx = np.arange(N) // 64
    sid = D.site_id("test site")
    h_np = D.hash_np(k_np, 7, sid, np.arange(N) % 2, idx)
    h_t = D.hash_t(torch.from_numpy(k_np.view(np.int64)), 7, sid, torch.from_numpy(np.arange(N) % 2), torch.from_numpy(idx))
    C.check(np.array_equal(h_np.view(np.int64), h_t.numpy()), "the hash: numpy's and torch's the same bits on {} numbers".format(N))
    u = D.uniform_np(k_np, 7, sid, np.arange(N) % 2, idx)
    ut = D.uniform_t(torch.from_numpy(k_np.view(np.int64)), 7, sid, torch.from_numpy(np.arange(N) % 2), torch.from_numpy(idx)).numpy()
    C.check(np.array_equal(u, ut), "uniform: numpy's and torch's equal to the bit")
    C.check(u.min() > 0.0 and u.max() < 1.0, "uniform in (0, 1): min {:.2e} max 1 - {:.2e}".format(u.min(), 1 - u.max()))
    C.check(_z(u.mean(), 0.5, np.sqrt(1 / 12), N) < 4 and abs(u.var() - 1 / 12) < 0.002,
            "uniform: mean {:.4f} (1/2) variance {:.5f} (1/12 = 0.08333)".format(u.mean(), u.var()))
    z = D.normal_np(k_np, 7, sid, np.arange(N) % 2, idx)
    sk, ku = float(((z - z.mean()) ** 3).mean() / z.std() ** 3), float(((z - z.mean()) ** 4).mean() / z.std() ** 4)
    C.check(_z(z.mean(), 0, 1, N) < 4 and abs(z.std() - 1) < 0.01 and abs(sk) < 0.03 and abs(ku - 3) < 0.06,
            "normal: mean {:.4f} sd {:.4f} skew {:.4f} kurtosis {:.4f}".format(z.mean(), z.std(), sk, ku))
    zt = D.normal_t(torch.from_numpy(k_np.view(np.int64)), 7, sid, torch.from_numpy(np.arange(N) % 2), torch.from_numpy(idx)).numpy()
    C.check(np.allclose(z, zt, rtol=0, atol=1e-12), "normal: numpy's and torch's agree (largest difference {:.1e})".format(
        float(np.abs(z - zt).max())))
    # independence: the same owners and indices at another site, side, key, frame, index: correlation within 4 standard errors of 0
    base = D.uniform_np(k_np, 7, sid, 0, idx)
    others = dict(site=D.uniform_np(k_np, 7, D.site_id("another site"), 0, idx), side=D.uniform_np(k_np, 7, sid, 1, idx),
                  key=D.uniform_np(keys[(np.arange(N) + 1) % 64], 7, sid, 0, idx), frame=D.uniform_np(k_np, 8, sid, 0, idx),
                  index=D.uniform_np(k_np, 7, sid, 0, idx + 1), match_side=D.uniform_np(k_np, 7, sid, D.SIDE_MATCH, idx))
    for nm, o in others.items():
        r = float(np.corrcoef(base, o)[0, 1])
        C.check(abs(r) * np.sqrt(N) < 4, "independent across {}: correlation {:+.4f} ({:.1f} standard errors)".format(nm, r, abs(r) * np.sqrt(N)))
    # Gumbel-max: shares equal the odds
    sd = D.SeatDice.made(N, 3, 5)
    lg = torch.tensor([[0.3, -1.2, 2.0, 0.0, -np.inf]], dtype=torch.float64)
    g = sd.gumbel("gumbel test", 5)
    pick = (torch.log_softmax(lg, -1) + g).argmax(-1).numpy()
    p = torch.softmax(lg, -1)[0].numpy()
    got = np.bincount(pick, minlength=5) / N
    worst = float(np.max(np.abs(got - p)[:4] / np.sqrt(p[:4] * (1 - p[:4]) / N)))
    C.check(worst < 4 and got[4] == 0, "Gumbel-max: shares {} against odds {} (worst {:.2f} standard errors; an option with no odds "
                                      "never)".format(np.round(got, 4).tolist(), np.round(p, 4).tolist(), worst))
    made = D.SeatDice.made(6, 11, 4)
    C.check(made.key.tolist() == [int(x) for x in D.match_keys(11, 3)[[0, 0, 1, 1, 2, 2]].view(np.int64)] and
            made.side.tolist() == [0, 1] * 3 and made.frame.tolist() == [4] * 6,
            "SeatDice.made: seats in matches of two, the keys from the seed, the sides 0 1, the frame given")
    of = D.SeatDice.of(np.array([[5, 9, 1], [6, 9, 0]]))
    C.check(of.key.tolist() == [5, 6] and of.frame.tolist() == [9, 9] and of.side.tolist() == [1, 0] and of.rows(torch.tensor([1])).key.tolist() == [6],
            "SeatDice.of: key, frame, side from the game's rows; rows() picks seats")


def test_game_dice():
    import torch
    from tests.names import game as T
    env = T.build("bloodrun")
    gens = _generators(env)
    C.check(not gens, "the game holds no random generator (numpy's Generator): {}".format(gens))
    C.check(len(set(env.dice_key.tolist())) == env.M and env.dice_key.dtype == np.uint64, "every match's key its own ({} matches)".format(env.M))
    f0 = env.dice_f.copy()
    a = env.dice_u("t1", np.arange(env.n))
    b = env.dice_u("t1", np.arange(env.n))
    C.check(not np.array_equal(a, b), "a second draw of a site for an owner in a frame: new numbers")
    env.dice_tick()
    C.check(np.array_equal(env.dice_f, f0 + 1) and env._dice_cnt == {}, "dice_tick: every match's frame count one more, the counts cleared")
    a = env.dice_u("t2", np.arange(env.n))
    env.dice_tick()
    env.dice_f = env.dice_f - 1                              # (the same frame again: the same numbers, whatever seats are drawn with it)
    b = env.dice_u("t2", [env.n - 1, 0])
    C.check(b[0] == a[env.n - 1] and b[1] == a[0], "a seat's number the same whatever other seats are drawn with it, in any order")
    sd = env.seat_dice()
    m = np.arange(env.n) // 2
    C.check(np.array_equal(sd[:, 0], env.dice_key[m].view(np.int64)) and np.array_equal(sd[:, 1], env.dice_f[m]) and
            np.array_equal(sd[:, 2], np.arange(env.n) % 2), "seat_dice: each seat's match key, the match's frame, its side")
    # the distributions of the draws (many frames of one owner)
    K = 40_000
    vals = dict(u=[], n=[], mu=[], ch=[], vr=[], vu=[], vi=[], vc=[], vp=[], vn=[], ve=[])
    for f in range(K):
        env.dice_f = np.full(env.M, f, np.int64)
        env._dice_cnt = {}
        vals["u"].append(env.dice_u("u", [0])[0])
        vals["n"].append(env.dice_n("n", [1])[0])
        vals["mu"].append(env.dice_mu("mu", [0])[0])
        vals["ch"].append(env.dice_choice("ch", [0], [10, 20, 30], p=[0.2, 0.5, 0.3])[0])
        v = env.dice_view("view", seat=0)
        vals["vr"].append(v.random())
        vals["vu"].append(v.uniform(-2.0, 6.0))
        vals["vi"].append(v.integers(3, 8))
        vals["vc"].append(v.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
        vals["vp"].append(tuple(v.permutation(3)))
        vals["vn"].append(v.normal(2.0, 3.0))
        vals["ve"].append(v.exponential(0.5))
    V = {k: np.array(x) for k, x in vals.items()}
    C.check(_z(V["u"].mean(), 0.5, np.sqrt(1 / 12), K) < 4 and _z(V["mu"].mean(), 0.5, np.sqrt(1 / 12), K) < 4 and
            _z(V["vr"].mean(), 0.5, np.sqrt(1 / 12), K) < 4,
            "dice_u, dice_mu, view.random: means {:.4f} {:.4f} {:.4f}".format(V["u"].mean(), V["mu"].mean(), V["vr"].mean()))
    C.check(_z(V["n"].mean(), 0, 1, K) < 4 and abs(V["n"].std() - 1) < 0.02, "dice_n: mean {:.4f} sd {:.4f}".format(V["n"].mean(), V["n"].std()))
    sh = [float((V["ch"] == x).mean()) for x in (10, 20, 30)]
    C.check(max(_z(s, p, np.sqrt(p * (1 - p)), K) for s, p in zip(sh, (0.2, 0.5, 0.3))) < 4, "dice_choice with odds .2 .5 .3: {}".format(np.round(sh, 4).tolist()))
    C.check(V["vu"].min() >= -2 and V["vu"].max() < 6 and _z(V["vu"].mean(), 2.0, 8 / np.sqrt(12), K) < 4, "view.uniform(-2, 6): mean {:.3f}".format(V["vu"].mean()))
    shi = [float((V["vi"] == x).mean()) for x in range(3, 8)]
    C.check(set(np.unique(V["vi"]).tolist()) == {3, 4, 5, 6, 7} and max(_z(s, 0.2, 0.4, K) for s in shi) < 4,
            "view.integers(3, 8): each of 3..7 a fifth ({})".format(np.round(shi, 4).tolist()))
    shc = [float((V["vc"] == x).mean()) for x in (1, 2, 3)]
    C.check(max(_z(s, p, np.sqrt(p * (1 - p)), K) for s, p in zip(shc, (0.6, 0.3, 0.1))) < 4, "view.choice with odds .6 .3 .1: {}".format(np.round(shc, 4).tolist()))
    perms = {}
    for q in vals["vp"]:
        perms[q] = perms.get(q, 0) + 1
    C.check(len(perms) == 6 and max(_z(c / K, 1 / 6, np.sqrt(5 / 36), K) for c in perms.values()) < 4,
            "view.permutation(3): the six orders, a sixth each ({})".format(sorted(round(c / K, 4) for c in perms.values())))
    C.check(_z(V["vn"].mean(), 2.0, 3.0, K) < 4 and abs(V["vn"].std() - 3.0) < 0.06, "view.normal(2, 3): mean {:.3f} sd {:.3f}".format(V["vn"].mean(), V["vn"].std()))
    C.check(_z(V["ve"].mean(), 0.5, 0.5, K) < 4 and V["ve"].min() > 0, "view.exponential(0.5): mean {:.4f}".format(V["ve"].mean()))
    pk = [env.dice_view("perm-k", seat=0).choice(np.arange(10), 3, replace=False) for _ in range(5)]
    C.check(all(len(set(x.tolist())) == 3 for x in pk), "view.choice without replacement: distinct values")


def test_seat_draws():
    import torch
    from teacher.train import draw30 as D
    import dice as DC
    N = 40
    g = torch.Generator().manual_seed(1)
    lg = torch.randn(N, sum(D.ACTION_DIMS), generator=g, dtype=torch.float64).float()
    dice = DC.SeatDice.made(N, 77, 12)
    full = D.draw_outputs(lg, dice)
    rows = torch.tensor([7, 3, 30])
    part = D.draw_outputs(lg[rows], dice.rows(rows))
    C.check(torch.equal(full[rows], part), "draw_outputs: a seat's draws the same with other seats or alone, at any place")
    gn, un = D.held(dice, 17)
    gp, up = D.held(dice.rows(rows), 17)
    C.check(torch.equal(gn[rows], gp) and torch.equal(un[rows], up), "held: a seat's numbers the same whatever seats are drawn with it")
    nxt = D.draw_outputs(lg, DC.SeatDice.made(N, 77, 13))
    C.check(not torch.equal(full, nxt), "draw_outputs: another frame, other numbers")


def child(mp, m, frames, out):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import torch
    torch.set_num_threads(1)
    from tests.g30 import drive
    from tests.replay import common as Dg
    G = drive.CheckGame(mp, m, 9, SAVE, SAVE)
    env = G.env
    rows = []
    for f in range(frames):
        pay, info, act = G.step()
        d = dict(act=Dg.digest(np.asarray(act)[0:2]), pay=Dg.digest(np.asarray(pay)[0:2]))
        for k, v in sorted(G.groups.items()):
            d["input " + k] = Dg.digest(np.asarray(v)[0:2])
        for k, v in sorted(info.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == env.n:
                d["info " + k] = Dg.digest(v[0:2])
        rows.append(d)
    with open(out, "wb") as fh:
        pickle.dump(rows, fh)


def test_three_and_seven(maps, frames):
    tmp = tempfile.mkdtemp(prefix="g30_dice_")
    outs, procs = {}, []
    for mp in maps:                                          # (every map's two games at once, each in its own process)
        for m in (3, 7):
            outs[(mp, m)] = os.path.join(tmp, "{}_{}.pkl".format(mp, m))
            procs.append((mp, subprocess.Popen([sys.executable, "-m", "tests.g30.test_dice", "--child", mp, str(m), str(frames), outs[(mp, m)]],
                                               cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                                                  MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1"))))
    failed = {mp for mp, p in procs if p.wait() != 0}
    for mp in maps:
        if mp in failed:
            C.check(False, "{}: a game's process failed".format(mp))
            continue
        a, b = (pickle.load(open(outs[(mp, m)], "rb")) for m in (3, 7))
        first = None
        for f, (x, y) in enumerate(zip(a, b)):
            diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            if diff:
                first = (f, diff[:12])
                break
        C.check(first is None and len(a) == len(b) == frames,
                "{}: match 0 in a game of 3 and of 7 (3.0d's end on every seat): {} frames, every action, pay, input group and info row "
                "equal to the bit{}".format(mp, len(a), "" if first is None else "; first difference at frame {}: {}".format(*first)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--maps", default="bloodrun,campgrounds")
    ap.add_argument("--quick", action="store_true", help="the hash, the game's dice and the seats' draws only")
    ap.add_argument("--child", nargs=4, default=None)
    a = ap.parse_args()
    if a.child:
        child(a.child[0], int(a.child[1]), int(a.child[2]), a.child[3])
        return
    test_hash()
    test_game_dice()
    test_seat_draws()
    if not a.quick:
        test_three_and_seven(a.maps.split(","), a.frames)
    C.finish()


if __name__ == "__main__":
    main()
