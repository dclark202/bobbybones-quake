"""(3.0d, d30i: one input list in the run) 3.0d's start folder made from 3.0c's end folder: every 3.0c-era save the run plays, converted
to list 30d by the one conversion (teacher/train/inputs_30d.py start_from_30c, d30b's, proven by tests/d30/test_start_30d.py), each with
its [player] block written into it whole (CLAUDE.md rule 10).

    python -m teacher.train.make_start_30d [--src data/runs/start_30c_end] [--dst data/runs/start_30d_from_30c]
                                           [--prove control_30c_end.pt,snap_27109.pt,...] [--recordings a,b] [--frames 1500] [--every 3]
                                           [--report <json>]

Paths are under the main checkout (the folder that holds data/). Nothing in --src is changed or moved; nothing in --dst is overwritten
except the learner's policy.pt (its block added: the file d30b wrote, if it has no block yet, is copied first to <dst>_backup/ beside
the start folder, and its weights must equal this tool's conversion to the bit, else the tool stops). The replayed rows are written to a
new folder under the system's temporary folder.

What it writes into --dst:
  policy.pt            the learner's start: 3.0c's end converted (d30b's file, every tensor checked equal to this conversion), its block
                       3.0d's: the settings file's [player] block whole (settings/game.toml)
  opt.pt               d30b's (checked equal to this tool's conversion of 3.0c's opt.pt), not rewritten
  metrics.jsonl        3.0c's record (145 lines), copied: the trainer's run clock and its record read it
  control_30c_end.pt   the control: 3.0c's end converted, its block 3.0c's (the values it played in 3.0c's game: its own record's
                       block, every name 3.0d added at its 3.0c value, game/settings_30c.py)
  snapshots/<name>     every league file (3.0c's snapshots and the anchors) converted as the trainer plays it: its weights inside his
                       network, read through his layouts and his normaliser (the trainer has one normaliser, his, for every seat, and
                       plays a league file's state dict in a copy of his network: load_net), so each is converted with 3.0c's end's
                       averages, spreads and layouts (league_hybrid); the file's own gates and dials kept (the brain token's gate, the
                       rule fade's, the fight lever's dials), its layouts written as his (how it is played), its optimisers' states
                       dropped (a league file never learns). Its block 3.0c's, the same as the control's: in 3.0c's run every league
                       seat played the learner's block (the known fault "league opponents on the learner's settings"); their own
                       records are not whole for six of the eleven anchors (their eras' names missing)

Each save's conversion reads, from the recorded frames: the deleted inputs' raw value (one number on every frame, checked) and its
normalised value under that save's own averages (the trainer's norm()), and the inputs measured anew whose new spread would clip at 10
where the save's did not (kept at the save's averages). The proof (--prove): for each named save, every first layer that reads the row
and the whole hands' network one step on the recorded frames (tests/d30/test_start_30d.py's comparisons): the largest difference of each
output and of each relative to that output's largest value. A save whose proof fails (relative difference 1e-4 or more) stops the tool
before anything of it is written."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

PROVE = "control_30c_end.pt,snap_27109.pt,snap_27589.pt,snap_28003.pt,anchor_13b.pt,anchor_22e.pt"
OUTPUTS = ("forward/back", "strafe", "jump/crouch", "turn", "pitch", "fire", "weapon key", "walk", "zoom", "lift the mouse", "target",
           "his legs", "his way")                            # (the 13 outputs in order, game/game_base2.py ACTION_DIMS: 3, 3, 3, 61, 35, 2,
#                                                              10, 2, 2, 2, 17, 2, 3 scores)


def norm(o, mean, var):
    import numpy as np
    return np.clip((o - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)   # (the trainer's norm())


def capture(main_root, recordings, frames, every, tmp):
    """(3.0c's raw rows, 3.0d's raw rows) of every seat on every `every`-th frame of the recordings (tests/d30/test_start_30d.py --one:
    the game replayed with every seat at 3.0c's values, each frame flattened by both statements)"""
    import numpy as np
    runs = []
    for r in recordings:
        o = os.path.join(tmp, r + ".npz")
        runs.append((r, o, subprocess.Popen([sys.executable, "-m", "tests.d30.test_start_30d", "--frames", str(frames), "--every", str(every),
                                             "--one", os.path.join(main_root, "data", "carry", "rec", r + ".npz"), o], cwd=ROOT,
                                            stderr=subprocess.PIPE, creationflags=C.child_flags())))
    xc, xd = [], []
    for r, o, p in runs:
        err = p.communicate()[1].decode(errors="replace")
        if not os.path.exists(o):
            raise SystemExit("{}: not replayed: {}".format(r, err[-1500:]))
        z = np.load(o)
        if len(z["differ"]):
            raise SystemExit("{}: the replay's inputs differ from the recording's on frames {}".format(r, z["differ"].tolist()))
        xc.append(z["c"])
        xd.append(z["d"])
    return np.concatenate(xc), np.concatenate(xd)


def convert(ck, xc):
    """one 3.0c-era checkpoint -> (list 30d's checkpoint, the conversion's report): the deleted inputs' values and the inputs kept at the
    save's averages read from the recorded rows xc under the save's own averages"""
    import numpy as np
    from teacher import inputs_30c as I30C
    from teacher.train import inputs_30d as I30D
    oldn = [tuple(x) for x in I30C.STATEMENT]
    dv = {}
    for x in I30D.DELETED:
        c = oldn.index(x)
        raw = np.unique(xc[:, c])
        sc = np.unique(norm(xc[:, c:c + 1], ck["obs_mean"][c:c + 1], ck["obs_var"][c:c + 1]))
        if not (len(raw) == 1 and len(sc) == 1):
            raise SystemExit("deleted {}: raw {} scaled {}: not one number on every frame".format(x, raw.tolist(), sc.tolist()))
        dv[x] = float(sc[0])
    meas = I30D.measured_from_declarations()
    x_old0 = norm(xc, ck["obs_mean"], ck["obs_var"])
    keep = []
    for x in I30D.REMEASURED:
        c = oldn.index(x)
        mu, spread = meas[x]
        xn = np.clip((xc[:, c] - mu) / spread, -10, 10)
        if ((np.abs(xn) >= 10.0) & (np.abs(x_old0[:, c]) < 10.0)).any():
            keep.append(x)
    new, rep = I30D.start_from_30c(ck, meas, dv, keep=keep)
    if ck.get("trk22_opt") is not None:                      # (the tracker's own optimiser, the lever's: their moments moved with their weights)
        new["trk22_opt"], _ = I30D.opt_from_30c(ck["trk22_opt"], ck, new, trk=True)
    if (ck.get("fight22") or {}).get("opt") is not None:
        new["fight22"]["opt"] = I30D.fight_opt_from_30c(ck, new)
    rep["deleted_values"] = {"{} / {}".format(*k): v for k, v in dv.items()}
    return new, rep


COLUMN_KEYS = ("obs_mean", "obs_var", "obs_dim", "inputs", "input_names", "statement")   # (what a league file reads its row by: his)
LAYOUT_KEYS = ("attn", "belief", "head2")                    # (his layouts, written where the league file has the part)


def league_hybrid(ck_league, ck_end):
    """a league file as the trainer plays it: 3.0c's end's layouts, averages and spreads (his: one normaliser, one network's layouts),
    the league file's weights (its state dict; its fight lever's weights where it has one, read through his lever's layout and norm)"""
    hy = {k: v for k, v in ck_end.items() if k not in ("model", "fight22", "trk22_opt")}
    hy["model"] = ck_league["model"]
    if (ck_league.get("fight22") or {}).get("model") is not None:
        hy["fight22"] = dict(layout=ck_end["fight22"]["layout"], model=ck_league["fight22"]["model"])
    return hy


def league_out(ck_league, new):
    """the converted league file: its own record, gates and dials; his converted layouts and columns; its converted weights; no optimiser"""
    import copy
    out = {k: v for k, v in ck_league.items() if k not in ("model", "trk22_opt")}
    out["model"] = new["model"]
    for k in COLUMN_KEYS:
        out[k] = copy.deepcopy(new[k])
    for k in LAYOUT_KEYS:
        if k in ck_league:
            out[k] = copy.deepcopy(new[k])
    if (ck_league.get("fight22") or {}).get("model") is not None:
        out["fight22"] = dict({k: v for k, v in ck_league["fight22"].items() if k not in ("opt", "layout", "model")},
                              layout=copy.deepcopy(new["fight22"]["layout"]), model=new["fight22"]["model"])
    if ck_league.get("rule_fade"):
        out["rule_fade"] = copy.deepcopy(ck_league["rule_fade"])
        out["rule_fade"]["cols"] = list(new["rule_fade"]["cols"])
        if (out["rule_fade"].get("more") or {}).get("cols"):
            out["rule_fade"]["more"]["cols"] = list(new["rule_fade"]["more"]["cols"])
    if (ck_league.get("btoken") or {}).get("seen_col") is not None:
        out["btoken"] = dict(ck_league["btoken"], seen_col=int(new["btoken"]["seen_col"]))
    return out


def same_save(x, y):
    """two checkpoints hold the same weights and the same player block"""
    import torch
    return (set(x["model"]) == set(y["model"]) and all(torch.equal(x["model"][k], y["model"][k]) for k in x["model"])
            and x.get("player") == y.get("player"))


def prove(name, ck, new, xc, xd, tmp):
    """tests/d30/test_start_30d.py's comparisons for one save: every first layer reading the row, and the whole hands' network one step
    (each save loaded in a process of its own, as the trainer and the checks load it) -> {what: [largest difference, relative]}"""
    import numpy as np
    import torch
    from teacher import inputs_30c as I30C
    from teacher.train import inputs_30d as I30D
    from teacher import fightnet as FN
    x_old = norm(xc, ck["obs_mean"], ck["obs_var"])
    x_new = norm(xd, new["obs_mean"], new["obs_var"])
    So, Sn = ck["model"], new["model"]
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)   # noqa: E731
    out = {}

    def cmp(what, yo, yn):
        yo, yn = np.asarray(yo, np.float64), np.asarray(yn, np.float64)
        d = float(np.abs(yo - yn).max())
        out[what] = [d, d / max(float(np.abs(yo).max()), 1e-12)]
    with torch.no_grad():
        cmp("enc.0", T(x_old[:, :I30C.N_HANDS]) @ So["enc.0.weight"].T + So["enc.0.bias"],
            T(x_new[:, :I30D.N_HANDS]) @ Sn["enc.0.weight"].T + Sn["enc.0.bias"])
        cmp("belief.inp", T(x_old[:, :I30C.N_BRAIN]) @ So["belief.inp.weight"].T + So["belief.inp.bias"],
            T(x_new[:, :I30D.N_BRAIN]) @ Sn["belief.inp.weight"].T + Sn["belief.inp.bias"])
        toks = {}
        for lab, L, S_, X in (("old", ck["attn"], So, x_old), ("new", new["attn"], Sn, x_new)):
            xp = np.concatenate([X, np.zeros((len(X), 1), np.float32)], 1)
            t_ = []
            for i, k in enumerate(L["kinds"]):
                W = S_["attn.emb.{}.weight".format(i)]
                for r in k["idx"]:
                    t_.append(T(xp[:, np.asarray(r) % (L["obs_dim"] + 1)]) @ W.T)
            toks[lab] = torch.stack(t_, 1) + S_["attn.mark"][:len(t_)]
        cmp("attention tokens", toks["old"], toks["new"])
        PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "fight", "wv", "obs", "hands", "ins", "goal", "slowback", "wobs")
        o2 = []
        for L, S_, X in (((ck["head2"], So, x_old), (new["head2"], Sn, x_new)) if "head2.winp.weight" in So else ()):
            off = sum(int(L["widths"].get(p, 0)) for p in PARTS[:PARTS.index("obs")])
            W = S_["head2.inp.weight"]
            u = torch.zeros(len(X), W.shape[1])
            u[:, off:off + len(L["obs_cols"])] = T(X[:, L["obs_cols"]])
            o2.append((u.half().float() @ W.T + S_["head2.inp.bias"],
                       T(X[:, L["wobs_cols"]]).half().float() @ S_["head2.winp.weight"].T + S_["head2.winp.bias"]))
        if o2:
            cmp("head2.inp (his inputs' part)", o2[0][0], o2[1][0])
            cmp("head2.winp", o2[0][1], o2[1][1])
        o3 = []
        for L, S_, X in (((ck["head2"]["trk22"], So, x_old), (new["head2"]["trk22"], Sn, x_new)) if "head2.trk.l1.weight" in So else ()):
            W = S_["head2.trk.l1.weight"]
            u = torch.zeros(len(X), W.shape[1])
            u[:, int(L["bel"]):int(L["bel"]) + len(L["obs_cols"])] = T(X[:, L["obs_cols"]])
            o3.append(u.half().float() @ W.T + S_["head2.trk.l1.bias"])
        if o3:
            cmp("head2.trk.l1 (his inputs' part)", o3[0], o3[1])
        o4 = []
        for F_, X in (((ck["fight22"], x_old), (new["fight22"], x_new)) if (ck.get("fight22") or {}).get("model") is not None else ()):
            L = F_["layout"]
            off = 0
            for p, w in L["parts"]:
                if p == "obs":
                    break
                off += int(w)
            raw = torch.zeros(len(X), int(L["width"]))
            raw[:, off:off + len(L["obs_cols"])] = T(X[:, L["obs_cols"]])
            z = FN.norm_in(L, raw, torch)
            o4.append(z @ T(F_["model"]["l1.weight"]).T + T(F_["model"]["l1.bias"]))
        if o4:
            cmp("fight22 l1 (after its own norm)", o4[0], o4[1])
    steps = []
    for k, (c_, X) in enumerate(((ck, x_old), (new, x_new))):
        cp, xi, xo = (os.path.join(tmp, "{}_{}{}".format(name, k, e)) for e in (".pt", ".npy", ".npz"))
        torch.save(c_, cp)
        np.save(xi, X)
        p = subprocess.run([sys.executable, "-m", "tests.d30.test_start_30d", "--step", cp, xi, xo], cwd=ROOT, capture_output=True, text=True,
                           creationflags=C.child_flags())
        if not os.path.exists(xo):
            out["whole network not stepped (torch_policy.load refuses the file: a league file the trainer fills with zeros)"] = [
                0.0, 0.0, p.stderr.strip().split("\n")[-1][-300:]]
            return out
        z = np.load(xo)
        steps.append((z["logits"], z["v"], z["h"]))
    import teacher.torch_policy as TP
    dims = list(TP.ACTION_DIMS)
    o = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    fin = np.isfinite(steps[0][0]) & (np.abs(steps[0][0]) < 1e3)   # (the masked scores, -1e4: equal by construction)
    lo, ln = np.where(fin, steps[0][0], 0.0), np.where(fin, steps[1][0], 0.0)
    for j, nm in enumerate(OUTPUTS):
        cmp("output {} ({} scores)".format(nm, dims[j]), lo[:, o[j]:o[j + 1]], ln[:, o[j]:o[j + 1]])
    cmp("value", steps[0][1], steps[1][1])
    cmp("memory after", steps[0][2], steps[1][2])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/start_30c_end")
    ap.add_argument("--dst", default="data/runs/start_30d_from_30c")
    ap.add_argument("--prove", default=PROVE)
    ap.add_argument("--recordings", default="n_bloodrun,r_cure,n_hektik,n_toxicity")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--report", default=None)
    o = ap.parse_args()                                     # (not `a`: teacher/train/settings30.py reads every a.<name> here as a trainer setting)
    main_root = C.setup()
    import torch
    import settings
    from teacher.train import save30
    src, dst = (os.path.join(main_root, *p.split("/")) for p in (o.src, o.dst))
    bk = dst.rstrip("/\\") + "_backup"                     # (beside the start folder: d30b's policy.pt before its block, if it had none)
    tmp = tempfile.mkdtemp(prefix="start30d_")
    xc, xd = capture(main_root, o.recordings.split(","), o.frames, o.every, tmp)
    print("recorded rows: {} seat-frames".format(len(xc)), flush=True)
    rep = dict(seat_frames=int(len(xc)), saves={}, proofs={})
    ck_end = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    b30c = save30.player_flat(save30.player_block(save30.record_of(ck_end), "30c")[0])
    S = settings.game()
    b30d = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    rep["block_3_0c"], rep["block_3_0d"] = b30c, b30d
    rep["block_3_0c_vs_file_old_names"] = {k: [b30c[k], b30d[k]] for k in b30c if b30c[k] != b30d[k]}
    print("3.0c's block against the file's (3.0d's) where they differ: {}".format(rep["block_3_0c_vs_file_old_names"]), flush=True)
    # the learner's start: d30b's file checked against this conversion, then written with 3.0d's block
    new_end, r_end = convert(ck_end, xc)
    old_d30b = torch.load(os.path.join(dst, "policy.pt"), weights_only=False, map_location="cpu")
    same = sorted(set(new_end["model"]) ^ set(old_d30b["model"])) == [] and all(
        torch.equal(new_end["model"][k], old_d30b["model"][k]) for k in new_end["model"])
    rest_same = all(json.dumps(new_end.get(k), sort_keys=True, default=str) == json.dumps(old_d30b.get(k), sort_keys=True, default=str)
                    for k in ("inputs", "input_names", "statement", "attn", "belief", "rule_fade", "btoken"))
    if not (same and rest_same):
        raise SystemExit("d30b's policy.pt in {} is not this tool's conversion of 3.0c's end (weights equal: {}, layouts equal: {}): stopped".format(
            dst, same, rest_same))
    if old_d30b.get("player") is None:
        os.makedirs(bk, exist_ok=True)
        shutil.copy2(os.path.join(dst, "policy.pt"), os.path.join(bk, "start_30d_policy_d30b_without_block.pt"))
    osd = torch.load(os.path.join(src, "opt.pt"), weights_only=False, map_location="cpu")
    nopt, _ = __import__("teacher.train.inputs_30d", fromlist=["opt_from_30c"]).opt_from_30c(osd, ck_end, new_end)
    od30b = torch.load(os.path.join(dst, "opt.pt"), weights_only=False, map_location="cpu")
    opt_same = all(torch.equal(nopt["state"][i][m], od30b["state"][i][m]) for i in nopt["state"] for m in nopt["state"][i]
                   if torch.is_tensor(nopt["state"][i][m]))
    if not opt_same:
        raise SystemExit("d30b's opt.pt is not this tool's conversion of 3.0c's opt.pt: stopped")
    new_end["player"] = dict(b30d)
    torch.save(new_end, os.path.join(dst, "policy.pt"))
    rep["saves"]["policy.pt"] = dict(block="3.0d's (settings/game.toml)", kept=[list(x) for x in r_end["kept"]],
                                     deleted_values=r_end["deleted_values"], equal_to_d30b=True, opt_equal_to_d30b=True)
    print("policy.pt: d30b's conversion equal to this one (every weight, the layouts, the optimiser); written with 3.0d's block", flush=True)
    if not os.path.exists(os.path.join(dst, "metrics.jsonl")):
        shutil.copy2(os.path.join(src, "metrics.jsonl"), os.path.join(dst, "metrics.jsonl"))
    print("metrics.jsonl: {} lines".format(sum(1 for x in open(os.path.join(dst, "metrics.jsonl"), encoding="utf-8") if x.strip())), flush=True)
    # the control and the league
    jobs = [("control_30c_end.pt", os.path.join(src, "policy.pt"), os.path.join(dst, "control_30c_end.pt"))]
    os.makedirs(os.path.join(dst, "snapshots"), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(src, "snapshots"))):
        jobs.append((f, os.path.join(src, "snapshots", f), os.path.join(dst, "snapshots", f)))
    want = set(o.prove.split(",")) if o.prove else set()
    for name, p_src, p_dst in jobs:
        league = name != "control_30c_end.pt"
        ck = torch.load(p_src, weights_only=False, map_location="cpu") if league else ck_end
        ck_c = league_hybrid(ck, ck_end) if league else ck          # (a league file: as the trainer plays it; the control: its own)
        new, r = convert(ck_c, xc)
        new["player"] = dict(b30c)
        out = league_out(ck, new) if league else new
        out["player"] = dict(b30c)
        if os.path.exists(p_dst):                            # (nothing overwritten: a file already there must be this conversion; the one
            had = torch.load(p_dst, weights_only=False, map_location="cpu")   # exception: this tool's own earlier file of the same weights
            if had.get("player") is None and same_save(out, dict(had, player=out["player"])):   # written without its block, given it)
                torch.save(out, p_dst)
                print("{}: there without its block (this tool's first run): the block added, the weights equal".format(name), flush=True)
            elif not same_save(out, had):
                raise SystemExit("{} exists and is not this conversion: stopped (nothing is overwritten)".format(p_dst))
            else:
                print("{}: already there, equal to this conversion".format(name), flush=True)
            rep["saves"][name] = dict(block="3.0c's", as_played="his layouts and normaliser" if league else "its own",
                                      kept=[list(x) for x in r["kept"]], deleted_values=r["deleted_values"], already=True)
            continue
        if name in want:
            pr = prove(name, ck_c, new, xc, xd, tmp)
            rep["proofs"][name] = pr
            worst = max(v[1] for v in pr.values() if isinstance(v[1], float))
            print("{}: proof: largest relative difference {:.3g}; {}".format(name, worst, "; ".join(
                "{} {}".format(k, "{:.3g}".format(v[0]) if len(v) == 2 else v[2]) for k, v in pr.items())), flush=True)
            if not worst < 1e-4:
                raise SystemExit("{}: the converted save is not the original on the recorded frames: stopped".format(name))
        torch.save(out, p_dst)
        rep["saves"][name] = dict(block="3.0c's", as_played="his layouts and normaliser" if league else "its own",
                                  kept=[list(x) for x in r["kept"]], deleted_values=r["deleted_values"])
        print("{}: written ({} inputs kept at the save's averages)".format(name, len(r["kept"])), flush=True)
    rep["missing_proofs"] = sorted(want - set(rep["proofs"]))
    if o.report:
        json.dump(rep, open(o.report, "w", encoding="utf-8"), indent=1, default=str)
    print("done: {} saves converted into {}; proofs on {}".format(len(jobs), dst, sorted(rep["proofs"])), flush=True)


if __name__ == "__main__":
    main()
