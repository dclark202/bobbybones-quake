"""(ex_3.0_2, docs/exploiters/ex_3.0_2.md section 6 and "Hand-set or assumed") The update's readouts of ex_3.0_2's own parts, rec["ex302"].
Readouts only: nothing here is paid or taught. Beside them the run reads the kept ones (d30rr: the fight readouts, with ex_3.0_2's rockets
out of sight and the sightings' half second; d30g.click: the click label, with the share of ready-hit rail frames he fired on; preaim: the
crosshair's error at fresh sightings; d30f.aim_err_before_ready: the rail's settled error the frame before it can fire).

  ex302.new_cols.{side_rows,efp_w,read_keys,read_aim,read_hold,read_click,ch_w,all}   the size (root of the summed squares) of the
                           weights every reader of the weapon row puts on ex_3.0_2's 17 new columns and their known flags (0 at the start;
                           "they grow, else he does not use them")
  ex302.aim_rows.{usual,flick,pre,pre_rg,pre_rl,per_minibatch_pre}   the aim label's rows of the update by kind (game/cf_aim.py: today's rule
                           on the machine guns, shotgun, gauntlet; the rail's flick; the pre-aim), the pre-aim's by weapon, and the
                           pre-aim's rows a minibatch (his learner seats' rows over the update's minibatches)
  ex302.cols.{known,clipped_share,fine_clipped_max,a7_none_share}   the new columns on his seats' rows (game/weapon_rows.py
                           stats["ex302_cols"]): by column, the known seat-rows, the share of them at the clip (|value| >= 1: the fine
                           columns' scale), the largest of the fine columns' shares, and A7's share at "none" (no crossing within 1 s)
  ex302.triggers.{frames,click_add_rms,hold_add_rms,click_over_hold}   his click weapons' frames that can fire (the size cost's): the
                           click trigger's fire add and the hold trigger's, root mean square, and the first over the second (the card: the
                           click trigger's pull 0.001 is wrong if its add grows past the hold trigger's)"""
import numpy as np
import torch

READERS = (("side_rows", "side.rows.weight"), ("efp_w", "side.efp_w.weight"), ("read_keys", "move_aim.v3.read_keys.weight"),
           ("read_aim", "move_aim.v3.read_aim.weight"), ("read_hold", "move_aim.v3.read_hold.weight"),
           ("read_click", "move_aim.v3.read_click.weight"), ("ch_w", "move_aim.v3.ch_w.weight"))


def new_columns(side_cfg):
    """the trow's columns (values, then known flags) of ex_3.0_2's 17 columns in a network's row names -> list of int (empty: a network
    made before them)"""
    import weapon_rows as WR
    names = list(side_cfg["tables"]["row"])
    n = len(names)
    ix = [names.index(nm) for nm in WR.EX302_COLS if nm in names]
    return ix + [n + j for j in ix]


def new_col_sizes(pol):
    """ex302.new_cols (see the module's note), or None where the network has none of the new columns"""
    from teacher import side30f as SF
    side = getattr(pol, "side", None)
    if side is None:
        return None
    cols = new_columns(side.cfg)
    if not cols:
        return None
    sd = dict(pol.named_parameters())
    out, tot = {}, 0.0
    with torch.no_grad():
        for nm, key in READERS:
            w = sd.get(key)
            if w is None:
                continue
            off = SF.n_parts(side.cfg) * int(side.cfg["widths"]["read"]) if ".read_" in key else 0
            v = float((w[:, [off + c for c in cols]].float() ** 2).sum())
            out[nm] = round(v ** 0.5, 8)
            tot += v
    out["all"] = round(tot ** 0.5, 8)
    return out


def record(ctx, u, rec):
    """rec["ex302"] for an update of a network that reads the new columns (nothing for another)"""
    sizes = new_col_sizes(ctx.pol)
    if sizes is None:
        return
    import cf_aim as CA
    import weapon_rows as WR
    out = dict(new_cols=sizes)
    F3 = getattr(u, "F30R", None)
    L = (F3 or {}).get("lab") or {}
    R = L.get("cfa_rows")
    if R is not None and "kind" in R:
        k_, w_ = R["kind"].long(), R["weapon"].long()
        mine = u.b_w.cpu()[R["t"].long(), R["seat"].long()] > 0
        pre = (k_ == CA.KIND_PRE) & mine
        pu_ = getattr(u, "F30_PUSH", None)                   # (the update's minibatches: the aim signal's count of them)
        nmb = max(1, int(pu_.d["aim"]["n"]) if pu_ is not None else 1)
        out["aim_rows"] = dict(usual=int(((k_ == CA.KIND_USUAL) & mine).sum()), flick=int(((k_ == CA.KIND_FLICK) & mine).sum()),
                               pre=int(pre.sum()), pre_rg=int((pre & (w_ == CA.RG)).sum()), pre_rl=int((pre & (w_ == CA.RL)).sum()),
                               per_minibatch_pre=round(float(pre.sum()) / nmb, 1))
    st = u.agg.get("ex302_cols")
    if st is not None:
        S = np.asarray(st, np.float64).reshape(3, len(WR.EX302_COLS))
        a7 = WR.EX302_COLS.index("rail ready: seconds until the enemy crosses the crosshair")
        clip = {nm: (round(float(S[1, j] / S[0, j]), 4) if S[0, j] > 0 else None) for j, nm in enumerate(WR.EX302_COLS)}
        fine = [v for nm, v in clip.items() if nm.endswith(", fine") and v is not None]
        out["cols"] = dict(known={nm: int(S[0, j]) for j, nm in enumerate(WR.EX302_COLS)}, clipped_share=clip,
                           fine_clipped_max=(max(fine) if fine else None),
                           a7_none_share=round(float(S[2, a7] / S[0, a7]), 4) if S[0, a7] > 0 else None)
    tr = getattr(u, "EX302_TRIG", None)
    if tr is not None and tr[0] > 0:
        ck_, hd_ = (tr[1] / tr[0]) ** 0.5, (tr[2] / tr[0]) ** 0.5
        out["triggers"] = dict(frames=int(tr[0]), click_add_rms=round(ck_, 6), hold_add_rms=round(hd_, 6),
                               click_over_hold=(round(ck_ / hd_, 4) if hd_ > 0 else None))
    rec["ex302"] = out
