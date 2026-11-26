"""2.3c change 5, the readouts' calibration: the labels made by hindsight exactly as the trainer makes them, from what ro_hook.py recorded,
then reliability by tenths, Brier, Brier skill against the base rate, AUC.

Frame q (a row: the brain ticked after the act of frame q). A_pre[q] = info["aux"] after step q - 1 (the trainer's b_aux[q]); post[g] =
info["aux"] after step g (the trainer's b_aux[g + 1]: the events of step g).
  tracker near labels (sim/tracker.py near_labels, sim/train_duel_rnn.py o22_tracker_rows): windows start at step q; his death bit = died
    in step g, the enemy's = the foe's died in step g, contact = en_in_view after step g, a round's end = done in step g and not died (here:
    the game's last step only: duel_eval plays one game with no restarts). idie5 = his death within 200 steps and not after a round's end;
    idie10 400; hedie5 / hedie10 the enemy's; con2 / con5 contact within 80 / 200 steps, cut by a round's end or his death. Mask: he is
    alive at the row (the row's "me alive" column: the foe's en_alive of A_pre[q]).
  fo_win / fo_lose: the label the trainer reads for row q is hist.fo[q + FIGHT_D] = b_aux[q + 200] = post[q + 199] (the simulator's
    FIGHT_TRUTH label of the query made at the end of step q - 1). Mask: the label >= 0 and he is alive at the row.
  aux "fight" (sim/train_duel_rnn.py aux_labels, window Wf = 288 frames as saved in the network: 2.2e's min(400, 384 - 96)): class 1 he
    frags first, 2 he is fragged first, 0 neither, within min(q + Wf - 1, the first step at or after q that ends his hindsight: his death
    or a round's end); mask: the enemy in view at A_pre[q] and the whole window inside the game (q + Wf <= T).
Also a cross-check of the fo label from deaths and damage (sim/duel_env.py _fight_step's rule): the share of rows where it agrees.
    python docs/runs/2.3/2.3c/readouts/ro_analyze.py data/sim_runs/scratch_23c_ro_1/raw --out docs/runs/2.3/2.3c/readouts/out"""
import glob
import json
import math
import os
import sys

import numpy as np

WF_AUX = 288
FIGHT_D, FIGHT_PF = 200, 40
WIN = dict(idie5=200, idie10=400, hedie5=200, hedie10=400, con2=80, con5=200)
OUTS = ("ctl_two", "ctl_one", "ctl_mh", "ctl_ra", "fo_win", "fo_lose", "idie5", "idie10", "hedie5", "hedie10", "con2", "con5")


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def auc(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    npos, nneg = (y > 0.5).sum(), (y < 0.5).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.empty(len(p), np.float64)
    i = 0
    r = np.arange(1, len(p) + 1, dtype=np.float64)
    # average ranks for ties
    uniq, start, counts = np.unique(ps, return_index=True, return_counts=True)
    avg = start + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y > 0.5].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def score(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    n = len(y)
    if n < 2:
        return dict(n=int(n))
    rate = float(y.mean())
    br = float(((p - y) ** 2).mean())
    bc = float(((rate - y) ** 2).mean())
    ll = float(-(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))).mean())
    rel = []
    b = np.minimum((p * 10).astype(np.int64), 9)
    for k in range(10):
        m = b == k
        rel.append(dict(bin="{:.1f}-{:.1f}".format(k / 10, (k + 1) / 10), n=int(m.sum()),
                        mean_p=round(float(p[m].mean()), 4) if m.any() else None, observed=round(float(y[m].mean()), 4) if m.any() else None))
    ece = sum(r_["n"] * abs(r_["mean_p"] - r_["observed"]) for r_ in rel if r_["n"]) / n
    return dict(n=int(n), rate=round(rate, 4), mean_p=round(float(p.mean()), 4), brier=round(br, 5), brier_base=round(bc, 5),
                skill=round(1.0 - br / bc, 4) if bc > 0 else None, auc=round(auc(p, y), 4), logloss=round(ll, 4), ece=round(float(ece), 4),
                reliability=rel)


def first_within(flag, q, W):
    """flag [T, n] bool; for rows q [R] -> [R, n] the first k in 0..W-1 with flag[q + k] (W + 10 if none; beyond the game: none)"""
    T, n = flag.shape
    big = W + 10
    out = np.full((len(q), n), big, np.int64)
    ar = np.arange(W)
    for i, q_ in enumerate(q):
        seg = flag[q_:q_ + W]
        if not len(seg):
            continue
        any_ = seg.any(0)
        idx = np.argmax(seg, 0)
        out[i] = np.where(any_, idx, big)
    return out


def job_rows(fn):
    d = np.load(fn)
    post = d["post"]
    ac = [str(x) for x in d["acols"]]
    C = {k: ac.index(k) for k in ac}
    T, n, _ = post.shape
    foe = np.arange(n) ^ 1
    rf = d["rows_f"]
    keep = rf >= 1
    rf, trk, axo = rf[keep], d["trk"][keep], d["aux"][keep]
    died = post[:, :, C["died"]] > 0.5
    done = np.zeros((T, n), bool)
    done[T - 1] = True                                     # the game's end: a round's end for every seat
    ev_end = done & ~died
    con = post[:, :, C["en_in_view"]] > 0.5
    A_pre = np.concatenate([np.full((1, n, post.shape[2]), np.nan, np.float32), post[:-1]], 0)   # A_pre[q] = post[q - 1]
    me_alive = A_pre[rf][:, foe, C["en_alive"]] > 0.5     # the row's "me alive": the foe's en_alive
    en_alive = A_pre[rf][:, :, C["en_alive"]] > 0.5
    in_view = A_pre[rf][:, :, C["en_in_view"]] > 0.5
    W = 400
    d_me = first_within(died, rf, W)
    d_en = first_within(died[:, foe], rf, W)
    d_con = first_within(con, rf, W)
    d_end = first_within(ev_end, rf, W)
    Y = {}
    for nm, w in WIN.items():
        if nm.startswith("idie"):
            Y[nm] = (d_me < w) & (d_me <= d_end)
        elif nm.startswith("hedie"):
            Y[nm] = (d_en < w) & (d_en <= d_end)
        else:
            Y[nm] = (d_con < w) & (d_con <= np.minimum(d_end, d_me))
    # the fight odds' labels as the trainer reads them
    fi = rf + FIGHT_D - 1
    okf = fi < T
    fw = np.full((len(rf), n), -1.0, np.float32)
    fl = np.full((len(rf), n), -1.0, np.float32)
    fw[okf] = post[fi[okf]][:, :, C["fo_win"]]
    fl[okf] = post[fi[okf]][:, :, C["fo_lose"]]
    # cross-check from deaths and damage: query at the end of step q - 1: both alive, damage either way in steps q - 1 .. q - 1 + PF,
    # no round's end in steps q .. q + D - 1, the first death in steps q .. q + D - 1
    dmg = (post[:, :, C["dmg_dealt"]] > 0) | (post[:, :, C["dmg_taken"]] > 0)
    ctc = np.zeros((len(rf), n), bool)
    for i, q_ in enumerate(rf):
        ctc[i] = dmg[q_ - 1:q_ + FIGHT_PF].any(0)
    dm_ = first_within(died, rf, FIGHT_D)
    de_ = first_within(died[:, foe], rf, FIGHT_D)
    dend_ = first_within(done, rf, FIGHT_D)
    lab_x = me_alive & en_alive & ctc & (dend_ > FIGHT_D) & okf[:, None]
    win_x = (de_ < FIGHT_D) & (de_ <= dm_)
    lose_x = (dm_ < FIGHT_D) & (dm_ <= de_)
    # aux fight labels (aux_labels), every row's own frame
    frag = post[:, :, C["frag"]] > 0.5
    fragged = post[:, :, C["fragged"]] > 0.5
    nc = first_within(died | done, rf, WF_AUX)
    nf = first_within(frag, rf, WF_AUX)
    nd = first_within(fragged, rf, WF_AUX)
    lim = np.minimum(WF_AUX - 1, nc)
    cls = np.where((nf <= lim) & (nf <= nd), 1, np.where(nd <= lim, 2, 0))
    m_aux = in_view & ((rf + WF_AUX) <= T)[:, None]
    return dict(trk=trk.reshape(-1, trk.shape[-1]), aux=axo.reshape(-1, 4), me_alive=me_alive.ravel(), en_alive=en_alive.ravel(),
                in_view=in_view.ravel(), fw=fw.ravel(), fl=fl.ravel(), lab_x=lab_x.ravel(), win_x=win_x.ravel(), lose_x=lose_x.ravel(),
                cls=cls.ravel(), m_aux=m_aux.ravel(), mp=np.full(trk.shape[0] * n, str(d["mp"])),
                **{k: v.ravel() for k, v in Y.items()}), dict(map=str(d["mp"]), seed=int(d["seed"]), swap=int(d["swap"]), frames=int(T),
                                                              seats=int(n), deaths=int(died.sum()), rows=int(len(rf)))


def main():
    raw = sys.argv[1]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(out, exist_ok=True)
    R, J = [], []
    for fn in sorted(glob.glob(os.path.join(raw, "*.npz"))):
        r_, j_ = job_rows(fn)
        R.append(r_)
        J.append(j_)
    D = {k: np.concatenate([r_[k] for r_ in R]) for k in R[0]}
    P = sig(D["trk"][:, :12])
    res = dict(jobs=J, games=int(sum(j_["seats"] // 2 for j_ in J)), maps=sorted(set(j_["map"] for j_ in J)),
               rows_all=int(len(D["me_alive"])))
    al = D["me_alive"]
    lab = al & (D["fl"] >= 0)
    # the fo label: the simulator's against the cross-check
    res["fo_crosscheck"] = dict(rows_alive=int(al.sum()), sim_labelled=int(lab.sum()), check_labelled=int((al & D["lab_x"]).sum()),
                                both_labelled=int((lab & D["lab_x"]).sum()),
                                lose_agree=round(float((D["fl"][lab & D["lab_x"]] > 0.5).astype(int).__eq__(D["lose_x"][lab & D["lab_x"]].astype(int)).mean()), 5),
                                win_agree=round(float((D["fw"][lab & D["lab_x"]] > 0.5).astype(int).__eq__(D["win_x"][lab & D["lab_x"]].astype(int)).mean()), 5))
    S = {}
    # fight odds = 1 - fo_lose: on the rows the trainer teaches (a fight on: damage either way within 1 s of the row)
    S["fight_odds (1 - fo_lose) | labelled rows (fight on)"] = score(1 - P[lab, 5], 1 - (D["fl"][lab] > 0.5))
    S["fo_lose | labelled rows"] = score(P[lab, 5], D["fl"][lab] > 0.5)
    S["fo_win | labelled rows"] = score(P[lab, 4], D["fw"][lab] > 0.5)
    lv = lab & D["in_view"]
    S["fight_odds (1 - fo_lose) | labelled rows, enemy in view"] = score(1 - P[lv, 5], 1 - (D["fl"][lv] > 0.5))
    lo = lab & ~D["in_view"]
    S["fight_odds (1 - fo_lose) | labelled rows, enemy not in view"] = score(1 - P[lo, 5], 1 - (D["fl"][lo] > 0.5))
    # danger = idie5 on every row he is alive (the trainer's mask)
    S["danger (idie5) | alive"] = score(P[al, 6], D["idie5"][al])
    for nm_, m_ in (("enemy in view", al & D["in_view"]), ("enemy not in view", al & ~D["in_view"]),
                    ("fight on (fo labelled)", lab), ("no fight on (alive, enemy alive, fo unlabelled)", al & D["en_alive"] & ~(D["fl"] >= 0)),
                    ("enemy dead", al & ~D["en_alive"])):
        S["danger (idie5) | " + nm_] = score(P[m_, 6], D["idie5"][m_])
    for j_, nm_ in ((7, "idie10"), (8, "hedie5"), (9, "hedie10"), (10, "con2"), (11, "con5")):
        S["{} | alive".format(nm_)] = score(P[al, j_], D[nm_][al])
    # the aux head "fight": its fragged class (softmax over its first three)
    z = D["aux"][:, :3]
    pa = np.exp(z - z.max(1, keepdims=True))
    pa = pa / pa.sum(1, keepdims=True)
    ma = D["m_aux"] & al
    S["aux fight: fragged | enemy in view, alive"] = score(pa[ma, 2], D["cls"][ma] == 2)
    S["aux fight: frag | enemy in view, alive"] = score(pa[ma, 1], D["cls"][ma] == 1)
    res["aux_fight_outputs"] = dict(abs_max=float(np.abs(D["aux"]).max()), weights_note="aux.fight.weight and bias are all zero in the network")
    # what the readouts say where they have no label
    def dist(p_):
        return dict(n=int(len(p_)), mean=round(float(p_.mean()), 4), p10=round(float(np.quantile(p_, 0.1)), 4),
                    p50=round(float(np.quantile(p_, 0.5)), 4), p90=round(float(np.quantile(p_, 0.9)), 4)) if len(p_) else dict(n=0)
    res["fight_odds_where_unlabelled"] = {
        "labelled (fight on)": dist(1 - P[lab, 5]),
        "alive, enemy alive, unlabelled, enemy in view": dist(1 - P[al & D["en_alive"] & ~(D["fl"] >= 0) & D["in_view"], 5]),
        "alive, enemy alive, unlabelled, enemy not in view": dist(1 - P[al & D["en_alive"] & ~(D["fl"] >= 0) & ~D["in_view"], 5]),
        "alive, enemy dead": dist(1 - P[al & ~D["en_alive"], 5]),
        "dead (no label of any kind)": dist(1 - P[~al, 5])}
    res["danger_when_dead"] = dist(P[~al, 6])
    # the labelled fights' outcomes, and a "who wins a decided fight" reading: p_win / (p_win + p_lose) on the fights where exactly one
    # died first within 5 s
    w_, l_ = D["fw"][lab] > 0.5, D["fl"][lab] > 0.5
    res["fo_outcomes"] = dict(n=int(lab.sum()), he_dies_first_only=round(float((l_ & ~w_).mean()), 4), enemy_dies_first_only=round(float((w_ & ~l_).mean()), 4),
                              same_step_trade=round(float((w_ & l_).mean()), 4), neither_died=round(float((~w_ & ~l_).mean()), 4))
    dec = (w_ ^ l_)
    pw_, pl_ = P[lab, 4], P[lab, 5]
    S["decided fights: p_win / (p_win + p_lose) vs he won"] = score((pw_ / np.maximum(pw_ + pl_, 1e-6))[dec], w_[dec])
    S["decided fights: 1 - fo_lose vs he won"] = score(1 - pl_[dec], w_[dec])
    res["label_shares"] = dict(alive=round(float(al.mean()), 4), fo_labelled_of_alive=round(float(lab.sum() / max(1, al.sum())), 4),
                               in_view_of_alive=round(float((al & D["in_view"]).sum() / max(1, al.sum())), 4))
    # per map: AUC and skill of the two readouts
    pm = {}
    for mp in res["maps"]:
        m_ = D["mp"] == mp
        a_, l_ = m_ & al, m_ & lab
        pm[mp] = dict(fight_odds=dict((k, score(1 - P[l_, 5], 1 - (D["fl"][l_] > 0.5))[k]) for k in ("n", "rate", "mean_p", "skill", "auc")),
                      danger=dict((k, score(P[a_, 6], D["idie5"][a_])[k]) for k in ("n", "rate", "mean_p", "skill", "auc")))
    res["per_map"] = pm
    res["scores"] = S
    json.dump(res, open(os.path.join(out, "calibration.json"), "w"), indent=1)
    L = ["# 2.3c readouts: calibration on 2.2e's end against itself", "",
         "games {}, maps {}, rows (seat x brain tick) {}".format(res["games"], ", ".join(res["maps"]), res["rows_all"]), "",
         "fo label cross-check: " + json.dumps(res["fo_crosscheck"]), "", "label shares: " + json.dumps(res["label_shares"]), ""]
    for k_, s_ in S.items():
        if s_.get("n", 0) < 2:
            L.append("## {}: n {}".format(k_, s_.get("n")))
            continue
        L.append("## {}".format(k_))
        L.append("n {n}, base rate {rate}, mean predicted {mean_p}, Brier {brier} (base {brier_base}), skill {skill}, AUC {auc}, log loss {logloss}, "
                 "ECE {ece}".format(**s_))
        L.append("")
        L.append("| bin | n | mean predicted | observed |")
        L.append("|---|---|---|---|")
        for r_ in s_["reliability"]:
            L.append("| {} | {} | {} | {} |".format(r_["bin"], r_["n"], r_["mean_p"], r_["observed"]))
        L.append("")
    L.append("## the fight odds where they have no label")
    for k_, v_ in res["fight_odds_where_unlabelled"].items():
        L.append("- {}: {}".format(k_, json.dumps(v_)))
    L.append("- danger while dead: " + json.dumps(res["danger_when_dead"]))
    L.append("- the labelled fights' outcomes within 5 s: " + json.dumps(res["fo_outcomes"]))
    L.append("")
    L.append("## per map")
    for mp, v_ in pm.items():
        L.append("- {}: fight odds {} | danger {}".format(mp, json.dumps(v_["fight_odds"]), json.dumps(v_["danger"])))
    open(os.path.join(out, "calibration.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
