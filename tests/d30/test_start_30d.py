"""(3.0d stage 2b, edit 5; CARD "before the start" 1) 3.0d's start made from 3.0c's end (teacher/train/inputs_30d.py start_from_30c,
opt_from_30c, fight_opt_from_30c) gives what 3.0c's end gives, on recorded frames. Feeds the decision: may 3.0d start from this save?

    python -m tests.d30.test_start_30d [--recordings a,b] [--frames 1500] [--every 3] [--out <folder>]

The averages and spreads of the new inputs and of those measured anew are the declarations' (game/inputs_declared.py, written by
tests/d30/measure_new_inputs.py --write); --out writes the save and its optimiser there when every check passes.

1. The deleted inputs (the seven "ways", the gauntlet's ammo): their raw value and their value after the save's own scaling (the
   trainer's norm(): clipped, rounded to half precision) on every frame of the recordings: one number each (shown, then removed).
2. The game replayed from the carry's recordings with every seat at 3.0c's values (tests/d30/replay_30c.py's settings), each frame's
   named groups flattened by 3.0c's statement and by 3.0d's; each row normalised by its save's averages and spreads (norm()).
3. Every part of the network that reads the row, on both: the hands' encoder's first layer (enc.0), the brain's (belief.inp), every
   attention token before the attention (emb(x[idx]) + mark), the item picker's first layers on its columns (head2.inp's obs part,
   head2.winp), its tracker's (head2.trk.l1's obs part), the fight lever's (fight22 l1 after its own norm, the rest of its input 0):
   the largest difference of each, and of each relative to that layer's largest value. Nothing else in the network reads the row
   (teacher/torch_policy.py Policy.step: enc and attn; the trainer: the brain on the first N_BRAIN, head2, the tracker and the lever on
   their columns), so equal first layers are equal outputs.
4. The optimiser's moments moved with their weights (shapes as the new weights'); the new save written (--out) when every check passes.
Each recording in a process of its own (one game a process)."""
import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_30c_end")


def capture(rec, frames, every, out):
    """one recording: (3.0c's raw row, 3.0d's raw row) of every seat on every `every`-th frame"""
    C.setup()
    from tests.d30.replay_30c import use_30c
    use_30c(ROOT)
    import numpy as np
    from tests.d30.drive import drive
    from teacher.train import inputs_30d as I30D
    rows_c, rows_d = [], []
    obs_r = np.load(rec)["obs"]                              # (the recording's own rows: 3.0c's 907 as the game of 3.0c's code made them)

    def after(t, env, act, obs):
        if t % every == 0:                                   # (3.0c's row: the recording's, whose 899 kept columns drive() has compared to
            rows_c.append(np.asarray(obs_r[t], np.float32))  # the game's on every frame; its eight DELETED columns only the recording has)
            rows_d.append(I30D.flatten(obs))
    rep = drive(rec, after=after, frames=frames)
    np.savez(out, c=np.concatenate(rows_c), d=np.concatenate(rows_d), differ=np.array(rep["inputs_differ"], np.int64))


def step_net(path, xin, out):
    """one save's hands' network (teacher/torch_policy.py load: one save's layouts a process), one step from an empty memory on the
    rows xin (normalised), the legs' inputs 0, no brain token -> out: every output score, the value, the memory after"""
    C.setup()
    import numpy as np
    import torch
    from teacher import torch_policy as TP
    net, _, _ = TP.load(path)
    net.eval()
    X = np.load(xin)
    got = []
    with torch.no_grad():
        for i0 in range(0, len(X), 4096):
            xb = torch.as_tensor(X[i0:i0 + 4096])
            lg_, v_, h_ = net.step(xb, torch.zeros(len(xb), TP.H), xl=torch.zeros(len(xb), TP.LEGS_D))
            got.append((lg_.numpy(), v_.numpy(), h_.numpy()))
    np.savez(out, logits=np.concatenate([g[0] for g in got]), v=np.concatenate([g[1] for g in got]), h=np.concatenate([g[2] for g in got]))


def norm(o, mean, var):
    import numpy as np
    return np.clip((o - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)   # (the trainer's norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", default="n_bloodrun,r_cure,n_hektik,n_toxicity")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--one", nargs=2, default=None)
    ap.add_argument("--step", nargs=3, default=None)
    a = ap.parse_args()
    if a.step:
        step_net(*a.step)
        return
    if a.one:
        capture(a.one[0], a.frames, a.every, a.one[1])
        return
    main_root = C.setup()
    import numpy as np
    import torch
    from teacher import inputs_30c as I30C
    from teacher.train import inputs_30d as I30D
    from teacher import attn as A_
    from teacher import fightnet as FN
    tmp = tempfile.mkdtemp(prefix="start30d_")
    runs = []
    for r in a.recordings.split(","):
        o = os.path.join(tmp, r + ".npz")
        runs.append((r, o, subprocess.Popen([sys.executable, "-m", "tests.d30.test_start_30d", "--frames", str(a.frames), "--every",
                                             str(a.every), "--one", os.path.join(main_root, "data", "carry", "rec", r + ".npz"), o],
                                            cwd=ROOT, stderr=subprocess.PIPE, creationflags=C.child_flags())))
    xc, xd = [], []
    for r, o, p in runs:
        err = p.communicate()[1].decode(errors="replace")
        if not C.check(os.path.exists(o), "{}: replayed".format(r) + ("" if os.path.exists(o) else ": " + err[-1500:])):
            continue
        z = np.load(o)
        C.check(len(z["differ"]) == 0, "{}: the replay's inputs equal the recording's on every frame (frames differing: {})".format(
            r, z["differ"].tolist()))
        xc.append(z["c"])
        xd.append(z["d"])
    xc, xd = np.concatenate(xc), np.concatenate(xd)
    ck = torch.load(os.path.join(main_root, START, "policy.pt"), weights_only=False, map_location="cpu")
    osd = torch.load(os.path.join(main_root, START, "opt.pt"), weights_only=False, map_location="cpu")
    # 1. the deleted inputs: one number on every frame, raw and scaled
    oldn = list(I30D.OLD_NOW)
    dv = {}
    for x in I30D.DELETED:
        c = oldn.index(x)
        raw = np.unique(xc[:, c])
        sc = np.unique(norm(xc[:, c:c + 1], ck["obs_mean"][c:c + 1], ck["obs_var"][c:c + 1]))
        C.check(len(raw) == 1 and len(sc) == 1, "deleted {}: raw {} and scaled {} on all {} seat-frames".format(
            x, raw.tolist(), sc.tolist(), len(xc)))
        dv[x] = float(sc[0])
    # the averages and spreads: the nine new and the 54 measured anew
    meas = I30D.measured_from_declarations()
    # the inputs measured anew whose new averages and spreads would put values past the normaliser's clip (10) that 3.0c's did not:
    # their save averages stay 3.0c's (the network cannot be the same on those frames otherwise)
    x_old0 = norm(xc, ck["obs_mean"], ck["obs_var"])
    keep = []
    for x in I30D.REMEASURED:
        c = oldn.index(x)
        mu, spread = meas[x]
        xn = np.clip((xc[:, c] - mu) / spread, -10, 10)
        if ((np.abs(xn) >= 10.0) & (np.abs(x_old0[:, c]) < 10.0)).any():
            keep.append(x)
    print("measured anew but kept at 3.0c's averages in the save (their spread would clip at 10 where 3.0c's did not): {}".format(keep))
    new, rep = I30D.start_from_30c(ck, meas, dv, keep=keep)
    print("rescaled {} inputs, deleted {}, new {}; {}".format(len(rep["rescaled"]), len(rep["deleted"]), len(rep["new"]), "; ".join(rep["moved"])))
    x_old = norm(xc, ck["obs_mean"], ck["obs_var"])
    x_new = norm(xd, new["obs_mean"], new["obs_var"])
    clip_new = (np.abs(x_new) >= 10.0).sum(0)                 # (the normaliser's clip at +-10 under the new averages and spreads)
    clip_old = (np.abs(x_old) >= 10.0).sum(0)
    newly = [(I30D.STATEMENT[j], int(clip_new[j])) for j in np.nonzero(clip_new > 0)[0]
             if (lambda c_: c_ < 0 or clip_old[c_] < clip_new[j])(I30D.OLD_NOW.index(I30D.STATEMENT[j]) if I30D.STATEMENT[j] in I30D.OLD_NOW else -1)]
    print("seat-frames clipped at 10 under the new averages and spreads where 3.0c's were not: {}".format(newly or "none"))
    So, Sn = ck["model"], new["model"]
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)   # noqa: E731

    def cmp(what, yo, yn):
        yo, yn = np.asarray(yo, np.float64), np.asarray(yn, np.float64)
        dmax = float(np.abs(yo - yn).max())
        rel = dmax / max(float(np.abs(yo).max()), 1e-12)
        C.check(rel < 1e-4, "{}: largest difference {:.3g} ({:.3g} of its largest value {:.3g}) on {} seat-frames".format(
            what, dmax, rel, float(np.abs(yo).max()), len(yo)))
    with torch.no_grad():
        cmp("hands' encoder, first layer (enc.0)", T(x_old[:, :I30C.N_HANDS]) @ So["enc.0.weight"].T + So["enc.0.bias"],
            T(x_new[:, :I30D.N_HANDS]) @ Sn["enc.0.weight"].T + Sn["enc.0.bias"])
        cmp("brain, first layer (belief.inp)", T(x_old[:, :I30C.N_BRAIN]) @ So["belief.inp.weight"].T + So["belief.inp.bias"],
            T(x_new[:, :I30D.N_BRAIN]) @ Sn["belief.inp.weight"].T + Sn["belief.inp.bias"])
        for lab, L, S_, X in (("old", ck["attn"], So, x_old), ("new", new["attn"], Sn, x_new)):
            xp = np.concatenate([X, np.zeros((len(X), 1), np.float32)], 1)
            toks = []
            for i, k in enumerate(L["kinds"]):
                W = S_["attn.emb.{}.weight".format(i)]
                for r in k["idx"]:
                    toks.append(T(xp[:, np.asarray(r) % (L["obs_dim"] + 1)]) @ W.T)
            t = torch.stack(toks, 1) + S_["attn.mark"][:len(toks)]
            if lab == "old":
                t_old = t
            else:
                t_new = t
        cmp("attention tokens before the attention (emb + mark, {} tokens)".format(t_old.shape[1]), t_old, t_new)
        PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "fight", "wv", "obs", "hands", "ins", "goal", "slowback", "wobs")
        outs = []
        for L, S_, X in ((ck["head2"], So, x_old), (new["head2"], Sn, x_new)):
            off = sum(int(L["widths"].get(p, 0)) for p in PARTS[:PARTS.index("obs")])
            W = S_["head2.inp.weight"]
            u = torch.zeros(len(X), W.shape[1])
            u[:, off:off + len(L["obs_cols"])] = T(X[:, L["obs_cols"]])
            outs.append((u.half().float() @ W.T + S_["head2.inp.bias"],
                         T(X[:, L["wobs_cols"]]).half().float() @ S_["head2.winp.weight"].T + S_["head2.winp.bias"]))
        cmp("item picker, first layer on his inputs (head2.inp, its other parts 0)", outs[0][0], outs[1][0])
        cmp("item picker's weapon part (head2.winp)", outs[0][1], outs[1][1])
        outs = []
        for L, S_, X in ((ck["head2"]["trk22"], So, x_old), (new["head2"]["trk22"], Sn, x_new)):
            W = S_["head2.trk.l1.weight"]
            u = torch.zeros(len(X), W.shape[1])
            u[:, int(L["bel"]):int(L["bel"]) + len(L["obs_cols"])] = T(X[:, L["obs_cols"]])
            outs.append(u.half().float() @ W.T + S_["head2.trk.l1.bias"])
        cmp("item picker's tracker, first layer (head2.trk.l1, the brain's part 0)", outs[0], outs[1])
        outs = []
        for F_, X in ((ck["fight22"], x_old), (new["fight22"], x_new)):
            L = F_["layout"]
            off = 0
            for p, w in L["parts"]:
                if p == "obs":
                    break
                off += int(w)
            raw = torch.zeros(len(X), int(L["width"]))
            raw[:, off:off + len(L["obs_cols"])] = T(X[:, L["obs_cols"]])
            z = FN.norm_in(L, raw, torch)
            W, B = F_["model"]["l1.weight"], F_["model"]["l1.bias"]
            outs.append(z @ T(W).T + T(B))
        cmp("fight lever, first layer after its own norm (fight22 l1, its other inputs 0)", outs[0], outs[1])
    # the whole hands' network (teacher/torch_policy.py, each save loaded as the trainer and the checks load it): one step from an empty
    # memory, the legs' inputs 0, no brain token: every output score, the value and the memory after
    tmp_ck = os.path.join(tmp, "start_30d.pt")
    torch.save(new, tmp_ck)
    outs = []
    for k, (path_, X) in enumerate(((os.path.join(main_root, START, "policy.pt"), x_old), (tmp_ck, x_new))):
        xi, xo = os.path.join(tmp, "x{}.npy".format(k)), os.path.join(tmp, "y{}.npz".format(k))   # (one save's layouts a process)
        np.save(xi, X)
        p = subprocess.run([sys.executable, "-m", "tests.d30.test_start_30d", "--step", path_, xi, xo], cwd=ROOT, capture_output=True,
                           text=True, creationflags=C.child_flags())
        if not C.check(os.path.exists(xo), "the network stepped ({})".format(os.path.basename(path_)) + ("" if os.path.exists(xo) else
                                                                                                       ": " + p.stderr[-1500:])):
            C.finish()
        z = np.load(xo)
        outs.append([z["logits"], z["v"], z["h"]])
    fin = np.isfinite(outs[0][0]) & (np.abs(outs[0][0]) < 1e3)   # (the masked scores, -1e4: equal by construction)
    cmp("the hands' network, one step: every output score (Policy.step)", np.where(fin, outs[0][0], 0.0), np.where(fin, outs[1][0], 0.0))
    cmp("the hands' network, one step: the value", outs[0][1], outs[1][1])
    cmp("the hands' network, one step: the memory after", outs[0][2], outs[1][2])
    # the parts that read no column are the save's own, unchanged
    same = [k for k in So if k in Sn and tuple(So[k].shape) == tuple(Sn[k].shape) and torch.equal(So[k], Sn[k])]
    changed = sorted(k for k in So if k not in same)
    C.check(set(changed) <= {"enc.0.weight", "enc.0.bias", "belief.inp.weight", "belief.inp.bias", "attn.mark", "head2.inp.weight",
                             "head2.inp.bias", "head2.winp.weight", "head2.winp.bias", "head2.trk.l1.weight", "head2.trk.l1.bias"}
            | {"attn.emb.{}.weight".format(i) for i in range(len(ck["attn"]["kinds"]))},
            "every other weight of the save unchanged ({} of {}); changed: {}".format(len(same), len(So), changed))
    nopt, moved = I30D.opt_from_30c(osd, ck, new)
    new["trk22_opt"], moved_t = I30D.opt_from_30c(ck["trk22_opt"], ck, new, trk=True)
    new["fight22"]["opt"] = I30D.fight_opt_from_30c(ck, new)
    moved += moved_t
    C.check(len(moved) == 4, "the optimiser's moments moved with their weights: " + "; ".join(moved))
    if a.out and not C.BAD:
        os.makedirs(a.out, exist_ok=True)
        torch.save(new, os.path.join(a.out, "policy.pt"))
        torch.save(nopt, os.path.join(a.out, "opt.pt"))
        print("wrote", a.out)
    C.finish()


if __name__ == "__main__":
    main()
