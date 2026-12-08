"""Proof 6a, this repository's half: teacher/torch_policy.py's network loaded from the save (TP.load: the configuration checked, every
weight strict) driven through teacher/proof/torch_drive.py on the batch, and compared:
  (a) every output with the first repository's own torch code (torch_ref.py's file): the largest absolute difference per output;
  (b) every parameter's gradient of the same fixed loss: the largest absolute difference per parameter (and over all);
  (c) the numpy player (teacher/policy.py, proof 5a) against it on the same seat-frames: logits (every add in), values, the state after;
      and the actions drawn from each under the same uniforms (the player's own draw: the first index whose running sum passes u):
      the seat-frames with any differing output, by output;
  the constants: this module's against the ones main() computed in the reference (torch_ref.py --consts).
With --device cuda the same batch on the graphics card (one process) against this file's own CPU outputs.

    python teacher/proof/torch_mine.py --save <policy_end_30c.pt> --batch <batch.npz> --ref <ref_out.npz> --consts <consts.json>
        [--device cuda] --out <report.json>"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "game"))


def _drive():
    import importlib.util
    sp = importlib.util.spec_from_file_location("torch_drive", os.path.join(HERE, "torch_drive.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def namespace():
    from teacher import belief, fightnet, head2
    from teacher import torch_policy as TP

    class M:
        pass
    for k in ("dists", "legs_fwd", "legs_lp", "load_net", "KS_CODE", "gru_seq", "gru_layout", "HD_I0"):
        setattr(M, k, getattr(TP, k))
    M.head2_, M.belief_, M.fightnet_, M.H2L, M.BEL_L = head2, belief, fightnet, TP.H2L, TP.BEL_L
    return M


def draws(lg, u, dims):
    import numpy as np
    o = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    out = np.zeros((len(lg), len(dims)), np.int64)
    for j in range(len(dims)):
        l_ = lg[:, o[j]:o[j + 1]].astype(np.float64)
        p = np.exp(l_ - l_.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out[:, j] = (p.cumsum(1) > u[:, j:j + 1]).argmax(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--consts", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.device == "cpu":
        import importlib.util
        sp = importlib.util.spec_from_file_location("replay_common", os.path.join(REPO, "tests", "replay", "common.py"))
        Cm = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(Cm)
        Cm.pin()
    import numpy as np
    import torch
    torch.set_num_threads(1)                                  # (both processes alike: one thread, the same sums' order)
    from teacher import torch_policy as TP
    net, wv, ck = TP.load(a.save)
    D = _drive()
    B = dict(np.load(a.batch))
    M = namespace()
    res, grads = D.run(M, net, wv, B, grad=True)
    R = np.load(a.ref)
    rep = dict(rows=int(len(B["x"])), ticks=int(np.asarray(B["tick"]).sum()))

    def mx(x, y):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        both = np.isnan(x) & np.isnan(y)
        if (np.isnan(x) != np.isnan(y)).any():
            return float("inf")
        d = np.abs(np.where(both, 0.0, x) - np.where(both, 0.0, y))
        return float(np.nanmax(d)) if d.size else 0.0
    # (a)
    ka = sorted(k[2:] for k in R.keys() if k.startswith("o_"))
    assert set(ka) == set(res), (sorted(set(ka) ^ set(res)))
    rep["a"] = {k: mx(res[k], R["o_" + k]) for k in ka}
    # (b)
    kg = sorted(k[2:] for k in R.keys() if k.startswith("g_"))
    assert set(kg) == set(grads), sorted(set(kg) ^ set(grads))
    rep["b"] = {k: mx(grads[k], R["g_" + k]) for k in kg}
    rep["b_max"] = max(rep["b"].values())
    rep["b_params"] = len(kg)
    rep["b_zero_grad"] = [k for k in kg if not np.abs(grads[k]).sum() > 0]
    # (c) the numpy player
    dims = list(TP.ACTION_DIMS)
    o = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    lt, ln = res["logits"], np.asarray(B["np_logits"])
    rep["c_logits_by_output"] = {str(j): float(np.abs(lt[:, o[j]:o[j + 1]] - ln[:, o[j]:o[j + 1]]).max()) for j in range(len(dims))}
    tick = np.asarray(B["tick"], bool)
    S = int(TP.H2L["size"])
    h2_after_np = np.asarray(B["np_h2_s"])
    rep["c"] = dict(v=mx(res["v"], B["np_v"]), v2=mx(res["v2"], B["np_v2"]), vh=mx(res["vh"], B["np_vh"]), win=mx(res["win"], B["np_win"]),
                    h=mx(res["h"], B["np_h"]), b_s=mx(res["b_s"], B["np_b_s"]), b_sum=mx(res["b_sum"], B["np_b_sum"]),
                    b_mx=mx(res["b_mx"], B["np_b_mx"]), b_cnt=mx(res["b_cnt"], B["np_b_cnt"]),
                    h2_s_ticks=mx(res["h2_s"][tick], h2_after_np[tick]), h2_s_other=mx(res["h2_s"][~tick], h2_after_np[~tick]),
                    h2_valid=mx(res["h2_valid"], B["np_h2_valid"]), legs_logits=mx(res["legs_logits"], B["np_legs_logits"]))
    u = np.asarray(B["u"])
    dt, dn = draws(lt, u, dims), draws(ln, u, dims)
    diff = dt != dn
    rep["c_draws"] = dict(seat_frames=int(len(u)), differ_any=int(diff.any(1).sum()), by_output={str(j): int(diff[:, j].sum()) for j in range(len(dims))},
                          differ_any_but_zoom=int(np.delete(diff, 8, 1).any(1).sum()))
    # the constants against main()'s
    C = json.load(open(a.consts))
    names, attrs = C["names"], C["attrs"]
    mine = dict(ACTION_DIMS=list(TP.ACTION_DIMS), OBS_DIM=TP.OBS_DIM, V_HEAD=TP.V_HEAD, JE=TP.JE, KS_ON=TP.KS_ON, KS_HEADS=list(TP.KS_HEADS),
                I_HEAD=TP.I_HEAD, LEGS_D=TP.LEGS_D, LEGS_DIMS=list(TP.LEGS_DIMS), LEGS_KEYS=list(TP.LEGS_KEYS), HAND_O=TP.HAND_O, HAND_D=TP.HAND_D,
                H=TP.H, LONG=TP.LONG, AUX=TP.AUX, AUX_NEW=list(TP.AUX_NEW), AUX_NN=TP.AUX_NN, TRK_IN=TP.TRK_IN, NO_SW=TP.NO_SW, HD_I0=TP.HD_I0,
                HD_W0=TP.HD_W0, ZM_O=TP.ZM_O, ATT=TP.ATT, TRK_L=TP.TRK_L, BEL_L=TP.BEL_L, TRZ_L=TP.TRZ_L, AH_L=TP.AH_L, CTL_L=TP.CTL_L,
                H2L=TP.H2L, RF_L=TP.RF_L, UNI=TP.UNI, INPUTS_CK=TP.INPUTS_CK)
    decided = dict(HAS_CELLS=False, ATT_MEM=False, SLOW=None, BEL=True, TRK=True, TRZ=True, RF=True, SF=True, CF=False, AH=True, PASS=False,
                   CTL=True, FOD=False, SPR=False, HEADL=None, H2=True, POL_LEGS_IN=True, MID30=True, MID_IDX_T=None, ZOOM_MASK=True, RDR_ON=True,
                   NR_ON=False, VP_ON=False, H2_CP_ON=False, VWM_ON=False, VIA_ON=False, W24_ON=False, W24_MOTOR=False, RCB_ON=False,
                   MOVE25_ON=False, ORDER=None, CLEAN_COLS=[])
    cmp = {}
    for k, v in mine.items():
        v = json.loads(json.dumps(v, default=str))
        if k == "UNI":                                       # (as_layout adds these at 0; main()'s remade layout has none of them)
            v = {kk: vv for kk, vv in v.items() if not (kk in ("unmap_fade", "pos_yaw", "soft_floor") and kk not in names[k] and vv == 0.0)}
        cmp[k] = json.dumps(v, sort_keys=True) == json.dumps(names[k], sort_keys=True)
    for k, v in decided.items():
        cmp[k] = json.dumps(v, sort_keys=True) == json.dumps(names[k], sort_keys=True)
    cmp["SF_COLS (the save's more cols)"] = names["SF_COLS"] == [int(c) for c in (TP.RF_L.get("more") or {}).get("cols", ())]
    at_mine = dict(legs_g=1.0, door_g=1.0, legs_yaw_g=1.0, legs_yaw_gate=0.0, legs_look_fade=0.0, _use_mid_g=True, turn_mid_g=TP.TURN_MID_G,
                   legs_smooth_m=TP.LEGS_SMOOTH_M, mid_bias_level=0.0, unmap_fade=0.0, legs_pos_yaw=0.0, legs_soft_floor=0.0, rfg=TP.RULE_FADE_G)
    at_mine["attn.bgate"] = float(net.attn.bgate)
    for k, v in at_mine.items():
        cmp["attr " + k] = attrs[k] == v
    rep["consts_differ"] = [k for k, ok in cmp.items() if not ok]
    rep["consts_compared"] = len(cmp)
    refused = {}                                             # the loader refuses a save outside the configuration (three made from the save)
    for nm, f in (("turn_mid30 g 0.5", lambda c: c.__setitem__("turn_mid30", dict(g=0.5, fixed=False))),
                  ("btoken gate 0.5", lambda c: c.__setitem__("btoken", dict(c["btoken"], gate=0.5))),
                  ("a v0.4 head", lambda c: c.__setitem__("head", {}))):
        c = dict(ck)
        f(c)
        try:
            TP.load(c)
            refused[nm] = False
        except ValueError:
            refused[nm] = True
    rep["loader_refuses"] = refused
    print("the loader refuses: {}".format(refused))
    rep["n_params"] = sum(p.numel() for p in net.parameters())
    rep["n_params_ref"] = C["n_params"]
    # the graphics card
    if a.device != "cpu":
        dev = torch.device(a.device)
        net2, wv2, _ = TP.load(a.save, device=a.device)
        res_g, grads_g = run_on(D, M, net2, wv2, B, dev)
        rep["gpu_a"] = {k: mx(res_g[k], res[k]) for k in res}
        rep["gpu_b"] = {k: mx(grads_g[k], grads[k]) for k in grads}
        rep["gpu_a_max"] = max(rep["gpu_a"].values())
        rep["gpu_b_max"] = max(rep["gpu_b"].values())
        rep["gpu_draws_differ"] = int((draws(res_g["logits"], u, dims) != dt).any(1).sum())
    json.dump(rep, open(a.out, "w"), indent=1)
    big = {k: v for k, v in rep["a"].items() if v != 0.0}
    print("(a) outputs compared {}, nonzero differences: {}".format(len(rep["a"]), big))
    print("(b) gradients of {} parameters: largest difference {}; parameters with no gradient: {}".format(rep["b_params"], rep["b_max"],
                                                                                                      rep["b_zero_grad"]))
    print("(c) numpy player: logits by output {}".format(rep["c_logits_by_output"]))
    print("    values and state {}".format(rep["c"]))
    print("    draws {}".format(rep["c_draws"]))
    print("constants compared {}, differing {}; parameters {} (reference {})".format(rep["consts_compared"], rep["consts_differ"], rep["n_params"],
                                                                                     rep["n_params_ref"]))
    if a.device != "cpu":
        print("graphics card against CPU: outputs {}, gradients {}, draws differing {}".format(rep["gpu_a_max"], rep["gpu_b_max"], rep["gpu_draws_differ"]))


def run_on(D, M, net, wv, B, dev):
    """the driver on the network's device (the driver moves its tensors there)"""
    import torch
    res, grads = D.run(M, net, wv, B, grad=True)
    return res, grads


if __name__ == "__main__":
    main()
