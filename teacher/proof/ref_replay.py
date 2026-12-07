"""Proof 5a, the reference's half: every act() teacher_record.py recorded, fed in the same order to the first repository's own player
(3.0c's code, 47f2017: sim/test_suite.py Policy, the same seeds), in a process of its own (the reference's module names clash with the
game's), and every output compared: the logits of every head as drawn, the actions under the player's own random streams, the keep column,
the new memory array (its hash every frame, the whole array every 100th), the player's held numbers and streams (hash), the fight scores,
the brain's answer, the legs' logits, and the values (the save's torch layers applied with torch to the reference's own state).

    python teacher/proof/ref_replay.py --ref <ref_src> <record.npz> [--out <report.json>]

Prints, per output, the largest absolute difference and the count of seat-frames compared."""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("record")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    C = _mod("replay_common", os.path.join(REPO, "tests", "replay", "common.py"))
    C.pin()
    TR = _mod("teacher_record_fns", os.path.join(HERE, "teacher_record.py"))      # (its dig() and pol_state(): the same hashes)
    sys.path.insert(0, os.path.join(os.path.abspath(a.ref), "sim"))
    import numpy as np
    import torch
    import test_suite as T
    import btoken
    z0 = np.load(a.record)
    z = {k: z0[k] for k in z0.files}                      # (each array read once: an npz entry is read whole at every access)
    meta = json.loads(str(z["meta"]))
    rep = dict(record=os.path.basename(a.record), meta=meta, device="cpu (numpy; the values' reference with torch on the CPU)", sides=[])
    F = int(meta["frames"])
    for i, path in enumerate((meta["save_a"], meta["save_b"])):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        M = ck["model"]
        pol = T.Policy(path, seed=meta["seeds"]["ctor"][i])
        pol.rng = np.random.default_rng(meta["seeds"]["rng"][i])
        p = "s{}_".format(i)
        h = np.asarray(z[p + "h0"][0])
        B = len(h)
        wv = None
        if ck.get("win_value") is not None:
            wl = ck["win_value"]["layout"]
            wv = torch.nn.Sequential(torch.nn.Linear(int(wl["width"]), int(wl["hid"])), torch.nn.ReLU(), torch.nn.Linear(int(wl["hid"]), 1))
            wv.load_state_dict({k: v.float() for k, v in ck["win_value"]["model"].items()})
        lin = lambda x, k: torch.nn.functional.linear(torch.from_numpy(np.ascontiguousarray(x, np.float32)), M[k + ".weight"].float(), M[k + ".bias"].float()).numpy()  # noqa: E731
        worst = {}
        cnt = dict(seat_frames=0, frames=0, h_full=0)
        lever_V = np.zeros((B, 2), np.float32)
        seen = None
        hf_t = list(z[p + "h_full_t"])
        hf = z[p + "h_full"]

        def upd(k, ref, new):
            ref, new = np.asarray(ref), np.asarray(new)
            if ref.shape != new.shape:
                worst[k] = float("inf")
                return
            if ref.dtype.kind == "b" or new.dtype.kind == "b":
                d = float((ref != new).sum())
            else:
                d = float(np.max(np.abs(ref.astype(np.float64) - new.astype(np.float64)))) if ref.size else 0.0
            worst[k] = max(worst.get(k, 0.0), d)
        for t in range(F):
            hb = h
            kw = dict(xl=z[p + "xl"][t], pose=z[p + "pose"][t], zmap=z[p + "zmap"][t], kf=z[p + "kf"][t])
            out, h = pol.act(z[p + "obs"][t], h, None, **kw)
            fs = pol.fight_scores()
            an = pol.brain_answer(h)
            lg = pol.legs_logits(z[p + "legs_x"][t])
            dl = np.array(pol.last_logits, np.float32, copy=True)
            o = np.concatenate([[0], np.cumsum(pol.dims)]).astype(int)
            dl[:, o[10]:o[11]] = pol.last_target_logits
            hfa = h[:, :pol.H]
            v = lin(hfa, "v")[:, 0]
            v2 = lin(hfa, "v2")
            S = int(pol.h2["size"])
            vh = lin(np.concatenate([hb[:, pol.h2_at:pol.h2_at + S], hfa], 1), "head2.v")[:, 0]
            br, _ = btoken.unpack(pol.brainP, pol.btok, h[:, pol.brain_at:])
            with torch.no_grad():
                vw = wv(torch.from_numpy(np.concatenate([np.asarray(br.s, np.float32), hfa], 1)).half().float())[:, 0].numpy()
            if pol.fg_last is not None and seen is not pol.fg_last:
                lever_V = lever_V.copy()
                lever_V[pol.fg_last[0]] = pol.fg_last[1]["V"]
                seen = pol.fg_last
            upd("actions (13 outputs)", z[p + "out"][t][:, :13], out[:, :13])
            upd("keep column", z[p + "out"][t][:, 13:], out[:, 13:])
            upd("logits as drawn (145)", z[p + "logits"][t], dl)
            upd("fight scores", z[p + "fs"][t], fs)
            upd("legs' logits", z[p + "legs_lg"][t], lg)
            for k in ("bel", "ok", "band", "ztop", "fut"):
                upd("brain's answer: " + k, z[p + k][t], an.get(k, np.zeros((B, 3, 3), np.float32)) if k == "fut" else an[k])
            upd("value v", z[p + "v"][t], v)
            upd("value v2", z[p + "v2"][t], v2)
            upd("value head2.v", z[p + "vh"][t], vh)
            upd("value win_value", z[p + "vw"][t], vw)
            upd("value lever V", z[p + "vl"][t], lever_V)
            # the same layers in numpy on the reference's own state (the save's weights as float32 arrays): what separates the torch
            # numbers above from the teacher's is then only the order of the sums inside the two matrix products
            npl = lambda x, k: np.ascontiguousarray(x, np.float32) @ M[k + ".weight"].float().numpy().T + M[k + ".bias"].float().numpy()  # noqa: E731
            upd("value v (numpy sums)", z[p + "v"][t], npl(hfa, "v")[:, 0])
            upd("value v2 (numpy sums)", z[p + "v2"][t], npl(hfa, "v2"))
            upd("value head2.v (numpy sums)", z[p + "vh"][t], npl(np.concatenate([hb[:, pol.h2_at:pol.h2_at + S], hfa], 1), "head2.v")[:, 0])
            wm = ck["win_value"]["model"]
            xw = np.concatenate([np.asarray(br.s, np.float32), hfa], 1).astype(np.float16).astype(np.float32)
            vwn = (np.maximum(xw @ wm["0.weight"].float().numpy().T + wm["0.bias"].float().numpy(), 0.0) @ wm["2.weight"].float().numpy().T
                   + wm["2.bias"].float().numpy())[:, 0]
            upd("value win_value (numpy sums)", z[p + "vw"][t], vwn)
            worst["memory array hash differs (frames)"] = worst.get("memory array hash differs (frames)", 0.0) + float(TR.dig(h) != str(z[p + "h_dig"][t]))
            worst["player's held numbers and streams hash differs (frames)"] = worst.get("player's held numbers and streams hash differs (frames)", 0.0) \
                + float(TR.pol_state(pol) != str(z[p + "st_dig"][t]))
            if t in hf_t:
                upd("memory array (every 100th frame, whole)", hf[hf_t.index(t)], h)
                cnt["h_full"] += 1
            cnt["seat_frames"] += B
            cnt["frames"] += 1
        rep["sides"].append(dict(save=os.path.basename(path), seats=B, counts=cnt, largest=worst))
        print("side {} ({}, {} seats): {} frames, {} seat-frames".format(i, os.path.basename(path), B, cnt["frames"], cnt["seat_frames"]), flush=True)
        for k, v in worst.items():
            print("    {:55s} {}".format(k, v), flush=True)
    tv = ("value v", "value v2", "value head2.v", "value win_value")
    rep["all_zero"] = all(v == 0.0 for s in rep["sides"] for k, v in s["largest"].items() if k not in tv)
    rep["torch_values_largest"] = max(s["largest"][k] for s in rep["sides"] for k in tv)
    print(("ALL ZERO" if rep["all_zero"] else "DIFFERENCES") + " (every output but the values against torch's sums; those: largest {})".format(
        rep["torch_values_largest"]), flush=True)
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
