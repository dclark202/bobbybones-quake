"""(3.0f, stage S1b; CLAUDE.md rules 8 and 20) His own facts, the side part's fourth table ("town", teacher/side30f.py TOWN and pack): each
column holds the input its name says, the readers start at zero, the feed is live, and a save made before S1b (no "town" in its tables)
still loads and plays. Feeds the decision: may stage S5 store and train the side part with his own facts, and stage S6 make 3.0f's start
with them?

    python -m tests.f30.test_town [--frames 2000] [--map campgrounds] [--old <a save made by the code before S1b>]

Real frames: 3.0d's end (data/runs/start_30e_from_30d/control_30d_end.pt) converted (side30f.convert_30f) plays a game of 4 matches against
itself through the checks' player (checks/torch_seats.py), the side tables on; every table pack() gives the network is read.
 1. The names: on every frame and seat each of the 76 columns of his own facts equals, to the bit, the input of that name taken from the
    game's own groups by its declared name (game/inputs_declared.py) and normalised as the network is given it (the save's mean and
    variance, clipped, rounded to half precision); its known flag is 1. The mouse's place on the pad equals the game's own (pad / 300).
 2. A name the network's input list does not hold is refused (config and pack).
 3. Zero at the start, and live: on a real frame his own facts' part of the side features is nonzero, every reader of it (the add to his
    memory, the four reading layers, the chooser's) has zero weights on it, so changing one of his own facts leaves every score to the bit;
    one weight of the keys' reading layer on his own facts set changes the keys' scores, and then a change of one of his own facts does too;
    the gradient of the keys' scores reaches the keys' reading layer's weights on his own facts at the start, and reaches his own facts'
    layer once one of those weights is set.
 4. A save without "town" (made before S1b: here the converted save with his own facts taken out, its layout as the code before S1b wrote it;
    --old: a save that code wrote, compared to it first): it loads, reads three tables (sf 192 wide), and plays the same game as the save
    with his own facts, frame by frame, to the bit (actions, every score, memory), the two games started alike."""
import argparse
import copy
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
    import numpy as np
    import torch
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    a = np.ascontiguousarray(t)
    return a.view({4: np.int32, 8: np.int64, 2: np.int16}[a.dtype.itemsize]) if a.dtype.kind == "f" else a


def _tables_on(env):
    import numpy as np
    vals = {"SIDE_TABLES": True}
    if "COUNTERFACTUALS" in env.SEAT_AIM:
        vals["COUNTERFACTUALS"] = False
    env.set_seat_values(np.arange(env.n), vals)


def strip_town(ck):
    """a 3.0f save with his own facts taken out: its layout as the code before S1b wrote it (no "town" in the side config's tables, no
    side.town weights, the side features 192 wide: the add to his memory and every reading layer read their first 192 columns)"""
    new = copy.deepcopy({k: v for k, v in ck.items() if k != "model"})
    sd = {k: v.clone() for k, v in ck["model"].items() if not k.startswith("side.town.")}
    tb = dict(new["side"]["tables"])
    tb.pop("town")
    new["side"] = dict(new["side"], tables=tb)
    w = 3 * int(new["side"]["widths"]["read"])
    new["move_aim"] = dict(new["move_aim"], v3=dict(new["move_aim"]["v3"], side=w))
    sd["side.mem.weight"] = sd["side.mem.weight"][:, :w].clone()
    for nm in ("read_keys", "read_aim", "read_hold", "read_click"):
        k = "move_aim.v3.{}.weight".format(nm)
        sd[k] = torch_cat(sd[k][:, :w], sd[k][:, w + int(new["side"]["widths"]["read"]):])
    sd["move_aim.v3.ch_read.weight"] = sd["move_aim.v3.ch_read.weight"][:, :w].clone()
    new["model"] = sd
    return new


def torch_cat(a, b):
    import torch
    return torch.cat([a, b], -1).clone()


def same_save(a, b):
    """two saves alike: the same configs and the same weights to the bit"""
    import torch
    ka, kb = set(a["model"]), set(b["model"])
    if ka != kb:
        return False, "weights' names differ: {} / {}".format(sorted(ka - kb)[:4], sorted(kb - ka)[:4])
    bad = [k for k in ka if a["model"][k].shape != b["model"][k].shape or not torch.equal(a["model"][k], b["model"][k])]
    if bad:
        return False, "weights differ: {}".format(bad[:4])
    for k in ("side", "move_aim", "player"):
        if a.get(k) != b.get(k):
            return False, "config {} differs".format(k)
    return True, "{} weights, configs side, move_aim, player alike".format(len(ka))


def names_frames(conv, mp, frames):
    """1: every table pack() gives the network on real frames, against the game's own groups by declared name"""
    import numpy as np
    import duel_env_ffa as E
    import inputs_declared as D
    import checks.torch_seats as TS
    from teacher import side30f as SF
    env = E.new_game(mp, 4, 601)
    n = env.n
    _tables_on(env)
    side = TS.TorchSide(conv, 1)
    drv = TS.TorchSeats([(np.arange(n), side, 21)], mp)
    town_names = [tuple(x) for x in side.net.side.cfg["tables"]["town"]]
    cols = [side.input_names.index(x) for x in town_names]
    decl = [side.statement.names[c] for c in cols]           # (the declared name of the save's column: the statement's own)
    pad_j = town_names.index(("own hands", "hand on the mouse pad"))
    cap = []
    real = SF.pack

    def spy(*a, **k):
        o = real(*a, **k)
        if len(o) > 3:
            cap.append(o[3])
        return o
    SF.pack = spy
    st = dict(frames=0, seat_frames=0, bad=[0] * len(cols), known_bad=0, pad_bad=0, nonconst=0, four=0)
    seen = [set() for _ in cols]
    drv.start(env)
    groups, _, done, info_ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    try:
        for t in range(frames):
            cap.clear()
            pad_game = np.asarray(env.pad, np.float32)[:n].copy()
            a = drv.frame(env, groups, done=done, died=died_of(info_))
            st["four"] += len(cap)
            tw = cap[-1]
            for j, ((g, nm), c) in enumerate(zip(decl, cols)):
                raw = np.asarray(groups[g], np.float32)[:, D.col(g, nm)]
                want = np.clip((raw - side.mean[c]) * side.inv_std[c], -10, 10).astype(np.float16).astype(np.float32)
                st["bad"][j] += int((bits(tw[:, j]) != bits(want)).sum())
                if len(seen[j]) < 3:
                    seen[j].update(np.unique(tw[:, j]).tolist()[:3])
            st["known_bad"] += int((tw[:, len(cols):] != 1.0).sum())
            raw_pad = np.asarray(groups["own hands"], np.float32)[:, D.col("own hands", "hand on the mouse pad")]
            st["pad_bad"] += int((np.abs(raw_pad - np.clip(pad_game / 300.0, -1, 1)) > 1e-6).sum())
            st["frames"] += 1
            st["seat_frames"] += n
            groups, _, done, info_ = env.step(a)
    finally:
        SF.pack = real
    st["nonconst"] = sum(len(s) > 1 for s in seen)
    st["const"] = [town_names[j][1] for j, s in enumerate(seen) if len(s) < 2]
    st["names"] = town_names
    st["decl"] = decl
    return st


def refusals(ck):
    import numpy as np
    from teacher import side30f as SF
    names = [list(x) for x in ck["input_names"]]
    short = [x for x in names if tuple(x) != ("slide", "time until he lands")]
    try:
        SF.config(int(ck["btoken"]["dim"]), input_names=short)
        r1 = False
    except ValueError:
        r1 = True
    try:
        SF.config(int(ck["btoken"]["dim"]))
        r2 = False
    except ValueError:
        r2 = True
    tables = SF.config(int(ck["btoken"]["dim"]), input_names=names)["tables"]
    try:
        SF.town_table(np.zeros((2, len(short)), np.float32), short, tables["town"])
        r3 = False
    except ValueError:
        r3 = True
    C.check(r1 and r2 and r3, "refused: a network input list without one of his own facts' names ({}); a config given no input list ({}); "
            "his own facts taken from a vector whose list lacks a name ({})".format(r1, r2, r3))


def live_checks(conv, mp):
    """3: zero at the start, the feed live, on a real frame"""
    import numpy as np
    import torch
    import duel_env_ffa as E
    import checks.torch_seats as TS
    from teacher import side30f as SF
    env = E.new_game(mp, 2, 602)
    n = env.n
    _tables_on(env)
    side = TS.TorchSide(conv, 1)
    drv = TS.TorchSeats([(np.arange(n), side, 23)], mp)
    drv.start(env)
    groups, _, done, info_ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    for _ in range(120):
        a = drv.frame(env, groups, done=done, died=died_of(info_))
        groups, _, done, info_ = env.step(a)
    net, part = side.net, side.net.move_aim
    xn = side.norm(side.statement.flatten(groups))
    x = torch.from_numpy(xn)
    pose, zmap = TS.btoken.pose_from_env(env, mp)
    bt = torch.from_numpy(side.TOK.features(np.asarray(pose, np.float32), np.asarray(zmap))).float()
    xl = torch.from_numpy(np.asarray(env.legs_prep(), np.float32))
    with torch.no_grad():
        g2 = tuple(None if t is None else t.detach() for t in side.H2S.adds(net.head2))
    ab = torch.from_numpy(np.asarray(env.tabsent, bool))
    h0 = side.h.clone()
    tabs = net.side.cfg["tables"]
    names = [tuple(x_) for x_ in tabs["town"]]
    W = 3 * int(net.side.cfg["widths"]["read"])
    Wt = int(net.side.cfg["widths"]["read"])

    def run(xv, grad=False):
        pk = tuple(torch.from_numpy(v) for v in SF.pack(env, tabs, x=xv, x_names=side.input_names))
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            lg, _, h = net.step(x, h0, xl=xl, bt=bt, g2=g2, value=False, absent=ab, side=pk)
            f30 = dict(net.f30)
            wpn = f30["held"].argmax(-1)
            rd = SF.reader_input(f30["sf"], pk[0][torch.arange(n), wpn])
            ks = part.with_keys(lg, h, rd)
        return lg, h, f30, rd, ks

    lg0, h0b, f0, rd0, ks0 = run(xn)
    sft = f0["sf"][:, W:W + Wt]
    readers = dict(mem=net.side.mem.weight[:, W:W + Wt], ch_read=part.v3.ch_read.weight[:, W:W + Wt],
                   **{nm: getattr(part.v3, nm).weight[:, W:W + Wt] for nm in ("read_keys", "read_aim", "read_hold", "read_click")})
    zero_r = {k: float(v.abs().sum()) for k, v in readers.items()}
    j = names.index(("self", "velocity: forward"))
    c = side.input_names.index(names[j])
    x2 = xn.copy()
    x2[:, c] = x2[:, c] + 1.0
    lg1, h1, f1, rd1, ks1 = run(x2)
    moved_town = float((f1["sf"][:, W:W + Wt] - sft).abs().max())
    C.check(float(sft.abs().sum()) > 0 and all(v == 0.0 for v in zero_r.values()) and moved_town > 0
            and bits(lg1).tobytes() == bits(lg0).tobytes() and bits(h1).tobytes() == bits(h0b).tobytes()
            and bits(ks1).tobytes() == bits(ks0).tobytes(),
            "zero at the start: his own facts' part of the side features nonzero (sum |.| {:.2f}); every reader's weights on it zero ({}); "
            "his velocity forward + 1 moves that part (largest change {:.3f}) and leaves every score, his memory and the keys' re-scored "
            "scores to the bit".format(float(sft.abs().sum()), zero_r, moved_town))
    with torch.no_grad():
        part.v3.read_keys.weight[0, W] = 0.5
    _, _, _, _, ks2 = run(xn)
    _, _, _, _, ks3 = run(x2)
    d_set = float((ks2[:, :9] - ks0[:, :9]).abs().max())
    d_fact = float((ks3[:, :9] - ks2[:, :9]).abs().max())
    seats_set = int((bits(ks2[:, :9]) != bits(ks0[:, :9])).any(-1).sum())
    C.check(d_set > 0 and d_fact > 0 and seats_set == n,
            "live: one weight of the keys' reading layer on his own facts set (0.5) changes the keys' scores on {} of {} seats (largest "
            "{:.2e}); his velocity forward + 1 then changes them again (largest {:.2e})".format(seats_set, n, d_set, d_fact))
    with torch.no_grad():
        part.v3.read_keys.weight[0, W] = 0.0
    net.zero_grad(set_to_none=True)
    _, _, _, _, ks = run(xn, grad=True)
    ks[:, :9].sum().backward()
    g_read = float(part.v3.read_keys.weight.grad[:, W:W + Wt].abs().sum())
    g_town0 = 0.0 if net.side.town.weight.grad is None else float(net.side.town.weight.grad.abs().sum())
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        part.v3.read_keys.weight[0, W] = 0.5
    _, _, _, _, ks = run(xn, grad=True)
    ks[:, :9].sum().backward()
    g_town1 = 0.0 if net.side.town.weight.grad is None else float(net.side.town.weight.grad.abs().sum())
    with torch.no_grad():
        part.v3.read_keys.weight[0, W] = 0.0
    net.zero_grad(set_to_none=True)
    C.check(g_read > 0 and g_town0 == 0.0 and g_town1 > 0,
            "the gradient of the keys' scores: on the keys' reading layer's weights on his own facts at the start ({:.3e}); on his own facts' "
            "layer none at the start ({}) and some once one reading weight is set ({:.3e})".format(g_read, g_town0, g_town1))


def old_vs_new(conv, old, mp, frames):
    """4: the save without his own facts and the save with them, each driving a game of its own started alike: every frame equal"""
    import numpy as np
    import duel_env_ffa as E
    import checks.torch_seats as TS
    out = []
    for path in (conv, old):
        env = E.new_game(mp, 4, 603)
        n = env.n
        _tables_on(env)
        side = TS.TorchSide(path, 1)
        drv = TS.TorchSeats([(np.arange(n), side, 31)], mp)
        drv.start(env)
        groups, _, done, info_ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
        rec = []
        for t in range(frames):
            a = drv.frame(env, groups, done=done, died=died_of(info_))
            rec.append((a.copy(), bits(drv.last[0]["logits"]).copy(), bits(side.h).copy()))
            groups, _, done, info_ = env.step(a)
        out.append((rec, side.net.side.n_feat, side.net.side.n_town))
    (rn, wn, tn), (ro, wo, to) = out
    bad = dict(act=0, logits=0, memory=0)
    for (a1, l1, m1), (a2, l2, m2) in zip(rn, ro):
        bad["act"] += int((a1 != a2).any(-1).sum())
        bad["logits"] += int((l1 != l2).any(-1).sum())
        bad["memory"] += int((m1 != m2).any(-1).sum())
    C.check(wo == 192 and to == 0 and wn == 256 and tn == 152 and all(v == 0 for v in bad.values()),
            "a save without his own facts loads (side features {} wide, his own facts {}) and plays the same game as the save with them "
            "(side features {}, his own facts {}) on {} frames x {} seats: seat-frames that differ {}".format(
                wo, to, wn, tn, len(rn), len(rn[0][0]), bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--old", default=None)
    o = ap.parse_args()
    main_root = C.setup()
    import torch
    from teacher import side30f as SF
    torch.set_num_threads(1)
    import settings
    settings.use(settings.DEFAULT)
    work = tempfile.mkdtemp(prefix="town_")
    ck = torch.load(os.path.join(main_root, SAVE_30D), weights_only=False, map_location="cpu")
    from teacher.train.make_start_30f import f30_shape  # (S6: a 3.0f network holds the brain's new readouts its seat runner fills from)
    ck3 = f30_shape(ck)
    conv = os.path.join(work, "start_30f_town.pt")
    torch.save(ck3, conv)
    ck_old = strip_town(ck3)
    if o.old:
        ok, what = same_save(ck_old, torch.load(o.old, weights_only=False, map_location="cpu"))
        C.check(ok, "the converted save with his own facts taken out is the save the code before S1b makes ({}): {}".format(o.old, what))
    old = os.path.join(work, "start_30f_no_town.pt")
    torch.save(ck_old, old)
    refusals(ck)
    st = names_frames(conv, o.map, o.frames)
    bad = {"{} / {}".format(*nm): b for nm, b in zip(st["names"], st["bad"]) if b}
    C.check(st["four"] == st["frames"] and not bad and st["known_bad"] == 0 and st["pad_bad"] == 0,
            "his own facts on {} real frames ({} seat-frames), {} columns: each equal to the input of its name from the game's own groups, "
            "normalised as the network is given it, on every seat-frame (columns that differ: {}); known flags not 1: {}; the mouse's place "
            "on the pad against the game's pad / 300, differ {}; columns that took more than one value: {} of {} (one value on {}: {})".format(
                st["frames"], st["seat_frames"], len(st["names"]), bad or "none", st["known_bad"], st["pad_bad"], st["nonconst"],
                len(st["names"]), o.map, st["const"]))
    live_checks(conv, o.map)
    old_vs_new(conv, old, o.map, min(o.frames, 600))
    C.finish()


if __name__ == "__main__":
    main()
