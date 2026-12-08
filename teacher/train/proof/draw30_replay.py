"""(3.0d, W-059 stage 2c) The draw's proof, its replay: every frame draw30_probe.py recorded from the rollout, given to teacher/train/draw30.py
with the same inputs and the same random numbers, and every output compared with the rollout's own.

    python draw30_replay.py <probe folder> [--out <report.json>]

The same random numbers: before each frame torch's global stream is set to the state the rollout's stream had before that frame's first
draw, and a generator for the dice to the state the rollout's DGEN had then. The groups are the rollout's: his network on every seat
(playing the seats not in the league), the league file's on every seat (playing the league's), the league's scores as the rollout drew from
them less its part's add to the keys (the columns of the three keys as onet.step gave them, the rest after the pull and the lever).
Compared on every frame: the actions as played (before the held draw), his 13 log-probabilities, the leans after, the keys that will
play, his final scores and the league's."""
import argparse
import json
import os
import pickle
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=6, help="torch's threads: the trainer's (trainer30.py 706: 6 on the CPU); a matrix product's "
                    "last bits depend on them")
    ap.add_argument("--device", default=None, help="the device the frames are replayed on (none: the one the rollout played on)")
    a = ap.parse_args()
    for p in (REPO, os.path.join(REPO, "game")):
        sys.path.insert(0, p)
    import numpy as np
    import torch
    torch.set_num_threads(a.threads)
    import game_base3 as B
    from teacher.train import draw30 as D
    from teacher.train import move_aim as MA
    R = pickle.load(open(os.path.join(a.probe, "draw30_1.pkl"), "rb"))
    TT, PT = torch.from_numpy(np.asarray(B.TURN, np.float32)), torch.from_numpy(np.asarray(B.PITCH, np.float32))

    def part_of(st, cfg):
        if st is None:
            return None
        p = MA.MoveAim(memory=cfg["memory"], hidden=cfg["hidden"], dims=cfg["dims"])
        p.load_state_dict(st)
        return p.eval()
    his = part_of(R["parts"].get("his"), R["parts"].get("his_cfg"))
    opp = part_of(R["parts"].get("opp"), R["parts"].get("opp_cfg"))
    rep = dict(frames=0, seats=None, league_frames=0, act_differ=0, act_differ_by_output=[0] * 13, lps_max=[0.0] * 13, lean_max=0.0,
               keys_differ=0, his_final_max=0.0, league_final_max=0.0, part_same_every_frame=True,
               part_adds_nonzero=dict(keys=0, aim=0, fire=0), frames_with_reset=0, seat_frames=0, threads=a.threads)
    with torch.no_grad():
        for f in R["frames"]:
            dev = torch.device(a.device or f.get("device", "cpu"))
            f = {k: (v.to(dev) if (torch.is_tensor(v) and k not in ("rng", "dgen", "cuda_rng") and k not in ("lps",)) else v) for k, v in f.items()}
            if dev.type == "cuda" and f.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(f["cuda_rng"], dev)
            N = f["logits"].shape[0]
            rows = torch.arange(N, device=dev)
            snap = f["snap"]
            torch.set_rng_state(f["rng"])
            dg = torch.Generator()
            dg.set_state(f["dgen"])
            plays = torch.ones(N, dtype=torch.bool, device=dev) if snap is None else ~snap
            groups = [D.Group(f["logits"].clone(), f["zl"], his, rows, plays, f["r"][0])]
            if snap is not None:
                lo_pre = torch.cat([f["lo_step"][:, :9], f["lo_final"][:, 9:]], -1)
                groups.append(D.Group(lo_pre, f["ozl"], opp, rows, snap, f["r"][1]))
                rep["league_frames"] += 1
            fing = types.SimpleNamespace(**f["fingers"])
            if his is not None:
                his.to(dev)
            if opp is not None:
                opp.to(dev)
            out = D.frame(groups, fing, np.asarray(fing.script) == 0, f["lean"], f["reset"], dg, TT.to(dev), PT.to(dev))
            act = out["act"]
            d_ = (act != f["act"])
            rep["act_differ"] += int(d_.any(1).sum())
            for j in range(13):
                rep["act_differ_by_output"][j] += int(d_[:, j].sum())
            lp = torch.stack([x.float() for x in out["groups"][0].lps], -1)
            lp = lp.cpu()
            dl = (lp - f["lps"]).abs()
            dl = torch.where(torch.isfinite(dl), dl, torch.where(lp == f["lps"], torch.zeros_like(dl), torch.full_like(dl, float("inf"))))
            for j in range(13):
                rep["lps_max"][j] = max(rep["lps_max"][j], float(dl[:, j].max()))
            rep["lean_max"] = max(rep["lean_max"], float((out["lean"] - f["lean_after"]).abs().max()))
            if f["keys"] is not None:
                rep["keys_differ"] += int((torch.from_numpy(out["keys"]).to(f["keys"].device, f["keys"].dtype) != f["keys"]).any(1).sum())
            rep["his_final_max"] = max(rep["his_final_max"], float((out["groups"][0].logits - f["logits_final"]).abs().max()))
            if snap is not None:
                rep["league_final_max"] = max(rep["league_final_max"], float((out["groups"][1].logits - f["lo_after"]).abs().max()))
            rep["part_same_every_frame"] &= bool(f["part_same"])
            if his is not None:
                z = f["zl"]
                p11 = MA.eleven(torch.from_numpy(out["keys"])).to(dev)
                ka, aa = his.keys_add(z), his.aim_add(z, p11)
                fa = his.fire_add(z, p11, TT.to(dev)[act[:, 3]], PT.to(dev)[act[:, 4]])
                pl = plays
                rep["part_adds_nonzero"]["keys"] += int((ka[pl] != 0).any(1).sum())
                rep["part_adds_nonzero"]["aim"] += int((aa[pl] != 0).any(1).sum())
                rep["part_adds_nonzero"]["fire"] += int((fa[pl] != 0).any(1).sum())
            rep["frames_with_reset"] += int(bool(f["reset"].any()))
            rep["seat_frames"] += N
            rep["frames"] += 1
            rep["seats"] = N
            rep["device"] = str(dev)
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
