"""2.3b tests a and c: read the rec-mode records (meas_hook.py) of one or more game folders.

    python docs/runs/2.3/2.3b/measure/analyze_rec.py <folder> [<folder> ...] [--json out.json]

Test a: the hands' value v(zo) of the PLAYING network against his realised pay on game frames (the simulator's pay r of each frame,
his seats), as the trainer makes its target: the lambda-return (gamma 0.999, lambda 0.98, the trainer's 2.3a values) from v itself,
and the plain discounted return (gamma 0.999); explained variance 1 - Var(target - v) / Var(target) over his frames alive, split by
the enemy in view (env.visible) or not. The end of a game: v of the last frame stands for the rest.
Test c: on the same frames, the playing network's and the shadow's probability of the rocket launcher key and of fire.
"""
import argparse
import glob
import json
import os

import numpy as np

G, LAM = 0.999, 0.98


def returns(r, v):
    T = len(r)
    lam_ret = np.zeros_like(v, dtype=np.float64)
    mc = np.zeros_like(v, dtype=np.float64)
    last_adv = np.zeros(v.shape[1])
    nxt_v = v[-1].astype(np.float64)
    nxt_mc = v[-1].astype(np.float64)
    for t in range(T - 1, -1, -1):
        d = r[t] + G * nxt_v - v[t]
        last_adv = d + G * LAM * last_adv
        lam_ret[t] = last_adv + v[t]
        nxt_mc = r[t] + G * nxt_mc
        mc[t] = nxt_mc
        nxt_v = v[t]
    return lam_ret, mc


def ev(y, p):
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    vy = y.var()
    return float(1.0 - (y - p).var() / vy) if vy > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = {}
    for fo in a.folders:
        V, L, M, VIS, AL, PRL, PF, SRL, SF, OWN, W, SV, R = ([] for _ in range(13))
        for f in sorted(glob.glob(os.path.join(fo, "*.npz"))):
            d = np.load(f)
            v = d["v"].astype(np.float64)
            r = d["r"].astype(np.float64)
            T = min(len(v), len(r))
            v, r = v[:T], r[:T]
            lr, mc = returns(r, v)
            V.append(v.ravel()); L.append(lr.ravel()); M.append(mc.ravel()); R.append(r.ravel())
            VIS.append(d["vis"][:T].ravel()); AL.append(d["alive"][:T].ravel())
            PRL.append(d["p_rl"][:T].ravel()); PF.append(d["p_fire"][:T].ravel())
            OWN.append(d["own_rl"][:T].ravel()); W.append(d["w"][:T].ravel())
            if "sp_rl" in d.files:
                SRL.append(d["sp_rl"][:T].ravel()); SF.append(d["sp_fire"][:T].ravel()); SV.append(d["sv"][:T].ravel())
        if not V:
            continue
        cat = lambda x: np.concatenate(x) if x else None  # noqa: E731
        v, lr, mc, vis, al, r = cat(V), cat(L), cat(M), cat(VIS).astype(bool), cat(AL).astype(bool), cat(R)
        prl, pf, own, w = cat(PRL), cat(PF), cat(OWN).astype(bool), cat(W)
        res = dict(frames_alive=int(al.sum()), share_in_view=round(float(vis[al].mean()), 4),
                   pay_per_min=round(float(r[al].sum() / (al.sum() * 0.025 / 60)), 4))
        for nm, m in (("all", al), ("enemy_in_view", al & vis), ("no_enemy_in_view", al & ~vis)):
            res["value_" + nm] = dict(frames=int(m.sum()), ev_lambda_return=round(ev(lr[m], v[m]), 4), ev_discounted_return=round(ev(mc[m], v[m]), 4),
                                      v_mean=round(float(v[m].mean()), 4), lambda_return_mean=round(float(lr[m].mean()), 4),
                                      v_minus_return_mean=round(float((v[m] - lr[m]).mean()), 4),
                                      rmse_lambda=round(float(np.sqrt(((v[m] - lr[m]) ** 2).mean())), 4))
        sh = bool(SRL)
        srl, sf, sv = (cat(SRL), cat(SF), cat(SV)) if sh else (None, None, None)
        nh = al & own & (w != 0)                                       # alive, owning rockets with ammunition, another weapon in hand
        for nm, m in (("enemy_in_view", al & vis), ("no_enemy_in_view", al & ~vis)):
            c = dict(frames=int(m.sum()), p_fire_play=round(float(pf[m].mean()), 4), p_rl_key_play_when_owned_not_held=round(float(prl[m & nh].mean()), 4) if (m & nh).any() else None,
                     frames_owned_not_held=int((m & nh).sum()), rl_in_hand_share=round(float((w[m] == 0).mean()), 4))
            if sh:
                c.update(p_fire_shadow=round(float(sf[m].mean()), 4),
                         p_rl_key_shadow_when_owned_not_held=round(float(srl[m & nh].mean()), 4) if (m & nh).any() else None)
            res["outputs_" + nm] = c
        if sh:
            res["shadow_value_ev_lambda_all"] = round(ev(lr[al], sv[al]), 4)
        out[fo] = res
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
