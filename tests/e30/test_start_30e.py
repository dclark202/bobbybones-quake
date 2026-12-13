"""(3.0e; CLAUDE.md rule 20) 3.0e's start (made by 3.0e's maker, teacher/train/make_start_30e.py, moved to make_start_30f.py by 3.0f's S6; the conversion teacher/train/inputs_30e.py start_from_30d) gives
what 3.0d's end gives: every converted save, on the same frames, read through list 30e, plays as the original read through list 30d.
Feeds the decision: may 3.0e start from data/runs/start_30e_from_30d (do his start, the control and the league read the eleven new inputs
at weight 0 and every other input as before)?

    python -m tests.e30.test_start_30e [--frames 300] [--every 3]

The rows: a game of 16 matches on Blood Run with random actions, every 3rd frame, each seat's named groups flattened by list 30d's
statement and by list 30e's (the same frames: the 907 of 30d are 30e's columns but 903 to 912). For each save checked (his start
policy.pt with its mask off for the comparison and on beside it, the control, an anchor and a snapshot of the league), the original in
one process (list 30d, its own norm) and the converted in another (list 30e, its own norm), every first layer that reads the row (the
hands' encoder, the brain, the attention's tokens, the item picker's columns, its tracker's, the fight lever's) and the whole hands'
network one step from a zero memory (every output's scores, the value, the memory after): the largest difference relative to each
output's largest value under 1e-5. With his mask on, the weapon key's scores differ only where wkey_usable says the key is not usable.
His policy.pt is compared with its railgun target's one-time lift taken back (card 17, read from the start folder's start_record.json; the lift's code and its own test were deleted with it by 3.0f's S6, W-177)."""
import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SRC = os.path.join("data", "runs", "duel_gru_3_0d")
DST = os.path.join("data", "runs", "start_30e_from_30d")


def norm(o, mean, var):
    import numpy as np
    return np.clip((o - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)


def rows(frames, every, out):
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    from teacher.train import inputs_30d as I30D, inputs_30e as I30E
    env = E.new_game("bloodrun", 16, 41)
    g = env.observe()
    rng = np.random.default_rng(42)
    xd, xe = [], []
    for t in range(frames):
        g, *_ = env.step(np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1))
        if t % every == 0:
            xd.append(I30D.flatten(g))
            xe.append(I30E.flatten(g))
    np.savez(out, d=np.concatenate(xd), e=np.concatenate(xe))


def step(save, rows_path, which, mask, out):
    """one save one step on the rows of its list: first layers and the whole network"""
    import numpy as np
    import torch
    from teacher import torch_policy as TP
    from teacher import fightnet as FN
    ck = torch.load(save, weights_only=False, map_location="cpu")
    rec_p = os.path.join(os.path.dirname(save), "start_record.json")
    if os.path.basename(save) == "policy.pt" and os.path.exists(rec_p):   # (card 17: his railgun target's lift taken back here; its own test
        import json                                          # was tests/e30/test_rg_lift.py, deleted by 3.0f's S6)
        lift = json.load(open(rec_p, encoding="utf-8"))["rg_lift"]
        b = ck["model"]["pi.bias"].clone()
        b[int(lift["row"])] = torch.tensor(float(lift["before"]), dtype=b.dtype)
        ck["model"]["pi.bias"] = b
    z = np.load(rows_path)
    X = norm(z[which], ck["obs_mean"], ck["obs_var"])
    sd = ck["model"]
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)   # noqa: E731
    res = {}
    with torch.no_grad():
        nh = int(ck["inputs"]["n_hands"])
        res["enc.0"] = (T(X[:, :nh]) @ sd["enc.0.weight"].T + sd["enc.0.bias"]).numpy()
        nb = int(ck["inputs"]["n_brain"])
        res["belief.inp"] = (T(X[:, :nb]) @ sd["belief.inp.weight"].T + sd["belief.inp.bias"]).numpy()
        L = ck["attn"]
        xp = np.concatenate([X, np.zeros((len(X), 1), np.float32)], 1)
        tk = []
        for i, k in enumerate(L["kinds"]):
            W = sd["attn.emb.{}.weight".format(i)]
            for r in k["idx"]:
                tk.append(T(xp[:, np.asarray(r) % (L["obs_dim"] + 1)]) @ W.T)
        res["attention tokens"] = (torch.stack(tk, 1) + sd["attn.mark"][:len(tk)]).numpy()
        h2 = ck.get("head2") or {}
        if "head2.winp.weight" in sd:
            res["head2 his columns"] = X[:, h2["obs_cols"]]
            res["head2.winp"] = (T(X[:, h2["wobs_cols"]]) @ sd["head2.winp.weight"].T + sd["head2.winp.bias"]).numpy()
        if "head2.trk.l1.weight" in sd:
            res["tracker's columns"] = X[:, h2["trk22"]["obs_cols"]]
        if (ck.get("fight22") or {}).get("model") is not None:
            fl = ck["fight22"]["layout"]
            res["fight lever's columns"] = X[:, fl["obs_cols"]]
        res["rule fade's columns"] = X[:, ck["rule_fade"]["cols"]]
        try:
            net, _, _ = TP.load(ck)
        except ValueError as e:
            res["no step"] = str(e)[:200]
            np.savez(out, **{k: v for k, v in res.items() if not isinstance(v, str)}, why=np.array(res["no step"]))
            return
        net.eval()
        if not mask:
            net.wkey_rule = None
        lg, v, h = net.step(T(X), torch.zeros(len(X), TP.H), absent=torch.zeros(len(X), TP.N_TARGET, dtype=torch.bool))   # (change 19:
        #   recorded rows have no game beside them; nothing absent, so a save whose block masks scores them as one that does not)
        res["scores"], res["value"], res["memory"] = lg.numpy(), v.numpy(), h.numpy()
        if net.wkey_rule is not None:
            res["usable"] = TP.wkey_usable(T(X), net.wkey_rule).numpy()
    np.savez(out, **res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--rows", nargs=3, default=None)
    ap.add_argument("--step", nargs=5, default=None)
    o = ap.parse_args()
    if o.rows:
        return rows(int(o.rows[0]), int(o.rows[1]), o.rows[2])
    if o.step:
        return step(o.step[0], o.step[1], o.step[2], o.step[3] == "1", o.step[4])
    main_root = C.setup()
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="start30e_")
    rp = os.path.join(tmp, "rows.npz")
    subprocess.run([sys.executable, os.path.abspath(__file__), "--rows", str(o.frames), str(o.every), rp], cwd=ROOT, check=True,
                   creationflags=C.child_flags())
    snaps = sorted(f for f in os.listdir(os.path.join(main_root, DST, "snapshots")) if f.startswith("snap_"))
    pairs = [("policy.pt", os.path.join(SRC, "keep", "policy_end_30d.pt"), os.path.join(DST, "policy.pt")),
             ("control_30d_end.pt", os.path.join(SRC, "keep", "policy_end_30d.pt"), os.path.join(DST, "control_30d_end.pt")),
             ("anchor_22e.pt", os.path.join(SRC, "snapshots", "anchor_22e.pt"), os.path.join(DST, "snapshots", "anchor_22e.pt")),
             (snaps[-1], os.path.join(SRC, "snapshots", snaps[-1]), os.path.join(DST, "snapshots", snaps[-1]))]
    for name, a_, b_ in pairs:
        outs = []
        for k, (p, which, mask) in enumerate(((a_, "d", "0"), (b_, "e", "0"), (b_, "e", "1"))):
            if k == 2 and name != "policy.pt":
                continue
            op = os.path.join(tmp, "{}_{}.npz".format(name, k))
            subprocess.run([sys.executable, os.path.abspath(__file__), "--step", os.path.join(main_root, p), rp, which, mask, op], cwd=ROOT,
                           check=True, creationflags=C.child_flags())
            outs.append(np.load(op))
        A, B = outs[0], outs[1]
        worst = {}
        for k in A.files:
            if k in ("why", "usable") or k not in B.files:
                continue
            x, y = np.asarray(A[k], np.float64), np.asarray(B[k], np.float64)
            if x.shape != y.shape:
                worst[k] = "shapes {} / {}".format(x.shape, y.shape)
                continue
            fin = np.abs(x) < 1e3                            # (the masked scores, -1e4: equal by construction)
            d = float(np.abs(np.where(fin, x - y, 0.0)).max()) if x.size else 0.0
            worst[k] = d / max(float(np.abs(np.where(fin, x, 0.0)).max()), 1e-12)
        ok = all(isinstance(v, float) and v < 1e-5 for v in worst.values())
        why = str(A["why"]) if "why" in A.files else None
        C.check(ok and len(worst) >= 6, "{}: converted against the original, largest relative difference by part: {}{}".format(
            name, {k: (round(v, 9) if isinstance(v, float) else v) for k, v in worst.items()},
            "; the whole network not stepped (torch_policy.load refuses the file: a league file the trainer fills): " + why if why else ""))
        if len(outs) == 3:
            M = outs[2]
            o0, d = 107, 10
            s0, s1 = np.asarray(B["scores"]), np.asarray(M["scores"])
            us = np.asarray(M["usable"])
            same_out = np.array_equal(np.delete(s0, range(o0 + 1, o0 + d), 1), np.delete(s1, range(o0 + 1, o0 + d), 1))
            wk0, wk1 = s0[:, o0 + 1:o0 + d], s1[:, o0 + 1:o0 + d]
            C.check(same_out and np.array_equal(wk0[us], wk1[us]) and bool((wk1[~us] == -1e4).all()),
                    "policy.pt with its own mask on (its block's WEAPON_KEY_MASK {}): the weapon key's scores at -1e4 on {} of {} keys where "
                    "not usable, every other score as with the mask off".format(True, int((~us).sum()), us.size))
    C.finish()


if __name__ == "__main__":
    main()
