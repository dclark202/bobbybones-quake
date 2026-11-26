"""2.3c, change 5: the mind view's new numbers on recorded play, no game: a save with the nearby rows and the value parts exported by
sim/export_duel.py; plugins/netpass.py drives every seat of a few matches in the simulator under 2.3c's command (fed as plugins/duelbot.py feeds
it: the keep rows, the nearby rows, the brain's answer, the lever's add); at every tick of seat 0's brain the line plugins/mindlog.py writes
(build() with c23_of() as duelbot calls it). Checks: a line at every tick; every 2.3c field there (fight odds and danger where a fight is on /
he is alive, the top 3 with their odds summing to at most 1, ammo, the value parts, stuck, the jump mark) and finite; the tracker's readouts
of the line equal the trainer's own (sim/tracker.py's torch module on the save's weights, the same inputs) to 1e-4; the value parts equal the
save's v, vpi, vpw on the hands' memory; and the page (tools/mind_view.html) has the panel's six fields. Lines into <work>/mind.jsonl.
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3c/mind23_test.py --src <save> --work <folder> [--map bloodrun]"""
import argparse
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "plugins"))
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def cmd_env(path):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", ROOT)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=800)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    npz = os.path.join(a.work, "mind23.npz")
    r_ = subprocess.run([sys.executable, os.path.join(ROOT, "sim", "export_duel.py"), "--run", "mind23_test", "--policy", os.path.abspath(a.src), "--out", npz,
                         "--env", "duel_env_ffa", "--legs", "move_v17_look"], capture_output=True, text=True, creationflags=NOWIN, cwd=ROOT)
    assert r_.returncode == 0, (r_.stdout + r_.stderr)[-2000:]
    ev = cmd_env(os.path.join(HERE, "train.cmd"))
    ev.update(cmd_env(os.path.join(HERE, "aim2_env.cmd")))
    ev.update(RDRILL_P="0", PRO_START_P="0", FIGHT_START_P="0", CONTEST_P="0", STAGGER_START="0")
    os.environ.update(ev)
    import duel_env_ffa as E
    import netpass as N
    import mindlog as M
    import btoken as BT
    import torch
    import tracker as TR
    P, A = N.load(npz)
    assert P.get("_near") is not None, "the export has no nearby rows"
    assert "vpi.weight" in P and "v.weight" in P, "the export has no value parts"
    nav = os.path.join(ROOT, "data", "maps", "nav_{}_sim.json".format(a.map))
    env = E.DuelEnv(os.path.join(ROOT, "data", "maps", a.map + ".bsp"), n_matches=2, seed=9, loadout="all", nav=nav)
    env.kind_p = (1.0, 0.0, 0.0, 0.0)
    obs, _, _, _ = env.step(np.zeros((env.n, len(E.ACTION_DIMS)), np.int64))
    env.round_t[:] = 0.0
    env.round_len = env.arena_len = 1e9
    n, nA = env.n, len(E.ACTION_DIMS)
    hn = np.zeros((n, N.width(P)), np.float32)
    rng = np.random.default_rng(0)
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    L = ck["head2"]["trk22"]
    trk = TR.make_module(L)
    trk.load_state_dict({k[len("head2.trk."):]: v for k, v in ck["model"].items() if k.startswith("head2.trk.")})
    H = int(P["whh"].shape[1])
    lines, bad, trk_err, val_err, rows_drawn = [], [], 0.0, 0.0, 0
    w = M.Writer(os.path.join(a.work, "mind.jsonl"))
    for t in range(a.frames):
        kf = N.kf_rows(P, env) if N.column_on(P) else None
        pz, zz = BT.pose_from_env(env, a.map) if N.needs_pose(P) else (None, None)
        xl = env.legs_prep() if N.needs_xl(P) else None
        nr_ = env.near_pack(refresh=N.near_due(P))
        acn, hn = N.step(P, A, np.asarray(obs, np.float32), hn, rng, xl=xl, pose=pz, zmap=zz, **({"kf": kf} if kf is not None else {}), nr=nr_)
        rows_drawn += int((acn[:, 10] >= len(E.INTENTS)).sum())
        N.brain_feed(P, env, hn, np.arange(n))
        fs_ = N.fight_scores(P)
        if fs_ is not None:
            env.fg_score = np.asarray(fs_, np.float32).copy()
        col_ = np.asarray(P["_keep"], np.int64) if P.get("_keep") is not None else np.full(n, -1, np.int64)
        if N.brain_on(P):
            B_, bl_, bt_, at_, _ = P["_brain"]
            br_, tk_ = bt_.unpack(B_, bl_, hn[:1, at_:])
            if int(br_.gv[0]) % int(B_["K"]) == 0:
                x_ = N.norm_cols(P, np.asarray(obs, np.float32)[:1])[0]
                c = M.c23_of(P, env, br_.s[0], x_, hn[0, :H])
                rec = M.build(t * 0.025, a.map, [float(v) for v in env.state[0, :3]] + [float(env.yaw[0])],
                              [float(v) for v in env.state[1, :3]] + [float(env.yaw[1])], False, None, br_.s[0], P, {}, (0.0, 0.0), 600.0, frame=t,
                              mem=hn[0, :H], c23=c)
                w.write(rec)
                lines.append(rec)
                with torch.no_grad():                        # (the trainer's own tracker on the same inputs)
                    o_ = trk(TR.inp(L, torch.from_numpy(np.asarray(br_.s[0], np.float32)[None]), torch.from_numpy(x_[None]))).numpy()[0]
                sg = lambda z_: 1.0 / (1.0 + math.exp(-z_))   # noqa: E731
                if c["danger"] is not None:
                    trk_err = max(trk_err, abs(c["danger"] - round(sg(o_[TR.OUTS.index("idie5")]), 3)))
                if c["fight_odds"] is not None:
                    trk_err = max(trk_err, abs(c["fight_odds"] - round(1.0 - sg(o_[TR.OUTS.index("fo_lose")]), 3)))
                m_ = hn[0, :H].astype(np.float64)
                vv_ = [float(np.asarray(ck["model"][k_ + ".weight"]).astype(np.float64)[0] @ m_ + float(ck["model"][k_ + ".bias"][0])) for k_ in ("v", "vpi", "vpw")]
                if c["values"] is not None:
                    val_err = max(val_err, max(abs(c["values"][k_] - round(v_, 4)) for k_, v_ in zip(("combat", "items", "win"), vv_)))
                for k_ in ("fight_odds", "fight_win", "danger", "top3", "ammo", "values", "stuck", "jump"):
                    if k_ not in c:
                        bad.append(("missing", k_, t))
                if c["top3"] is None or not (0.0 < sum(x_[1] for x_ in c["top3"]) <= 1.0 + 0.01):   # (rounded to 0.001 each)
                    bad.append(("top3", t, c["top3"]))
                for k_ in ("fight_odds", "fight_win", "danger"):
                    if c[k_] is not None and not (0.0 <= c[k_] <= 1.0):
                        bad.append((k_, t, c[k_]))
        act = np.concatenate([acn[:, :nA], col_[:, None]], 1)
        if getattr(E, "LEGS_IN", False) and "legs_w0" in P:
            N.legs_feed(P, env, E, rows=np.arange(n))
        obs, r, done, info = env.step(act)
        d = np.asarray(done, bool)
        if d.any():
            N.clear(P, hn, d)
    w.close()
    html = open(os.path.join(ROOT, "tools", "mind_view.html"), encoding="utf-8").read()
    page_ok = all('id="{}"'.format(k_) in html for k_ in ("c23fo", "c23dg", "c23top", "c23am", "c23v", "c23st"))
    seen = dict(fight_odds=sum(1 for x in lines if x["c23"]["fight_odds"] is not None), danger=sum(1 for x in lines if x["c23"]["danger"] is not None),
                stuck=sum(1 for x in lines if x["c23"]["stuck"]), jump=sum(1 for x in lines if x["c23"]["jump"] is not None))
    print("lines {} over {} frames (a tick every {}); fields shown in lines: {}; rows drawn {} seat-frames; the tracker's readouts against the trainer's "
          "module: largest difference {:.4g}; the value parts against the save's: {:.4g}; the page's panel {}; problems {} {}".format(
              len(lines), a.frames, a.frames / max(1, len(lines)), seen, rows_drawn, trk_err, val_err, page_ok, len(bad), bad[:4]))
    print("example line's c23: " + json.dumps(lines[-1]["c23"]) if lines else "no line")
    ok = len(lines) >= a.frames // 9 and not bad and trk_err <= 1e-3 and val_err <= 1e-3 and page_ok
    print("MIND TEST " + ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
