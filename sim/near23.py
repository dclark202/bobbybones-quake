"""2.3c (docs/runs/2.3/2.3c/CARD.md change 1): THE ITEM PICKER'S NEARBY-PICKUP ROWS: one shared scorer, the held draw's numbers for them,
the 25-way target list. The simulator's side is sim/duel_env.py NEAR23 (env.near_pack(): each seat's 8 rows of NR_F numbers, refreshed at
each keep reading, the frame before it); the trainer's (sim/train_duel_rnn.py --near23), the checks' player (sim/test_suite.py Policy) and
the plugin's (plugins/netpass.py) play it the same way.

The scorer (AlphaStar's pointer, as the combat order's): score(s, x) = v(tanh(ss(s) + xs(x))) for each row x [NR_F] and the item picker's
state s (the head's state the target scores read: held from tick to tick). v starts at exactly zero (every row scores 0). The rows' logits
as played: score + OFF x (1 - share) on a valid row of a seat that plays them, -inf elsewhere; at share 0 every row is -inf (masked out
exactly: the list is the 17 targets', to the bit). The target list as drawn: [the 17 target logits as played (the hands' rows, the head's
adds, the pull, the lever), the 8 rows' logits]; the action column's value k >= 17 is row k - 17.

The held draw: the 17 targets keep their Gumbel numbers (drawn once a trip); a row's number is held by its PLACE (a table of numbers by
candidate, drawn at the same moments), so a row whose place moves to another slot keeps its number: the dice are held for the trip.

Numpy at the top level (the game server imports this file); torch inside the torch functions."""
import numpy as np

VERSION = 1
SLOTS = 8
OFF = -12.0                                                  # (the opening: the rows' logits get OFF x (1 - share); share 0: masked)
CMAX = 256                                                   # (the held draw's table of numbers by candidate: more than any map's candidates)


def layout(nf, s_size, hid=64, base=0.0, slot_gumbel=False):
    out = dict(version=VERSION, nf=int(nf), s=int(s_size), hid=int(hid), slots=SLOTS, off=OFF)
    if float(base) != 0.0:
        out["base"] = float(base)
    if slot_gumbel:
        out["slot_gumbel"] = 1
    return out


def make_module(L, seed=2303):
    """the scorer: ss (s -> hid, no bias), xs (x -> hid), v (hid -> 1) at exactly zero"""
    import torch
    import torch.nn as nn

    class Near(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.ss = nn.Linear(int(L["s"]), int(L["hid"]), bias=False)
                self.xs = nn.Linear(int(L["nf"]), int(L["hid"]))
                self.v = nn.Linear(int(L["hid"]), 1)
            nn.init.zeros_(self.v.weight)
            nn.init.zeros_(self.v.bias)

    return Near()


def scores(mod, s, X):
    """[..., S] x [..., SLOTS, NF] -> [..., SLOTS] (torch)"""
    import torch
    h_ = torch.tanh(mod.ss(s.float())[..., None, :] + mod.xs(X.float()))
    return mod.v(h_).squeeze(-1)


def row_logits(sc, valid, play, share, base=0.0):
    """the rows' logits as played (torch): sc [..., SLOTS], valid [..., SLOTS] bool, play [...] bool (a seat that plays the rows), share
    (live NEAR_ROWS, 0 .. 1), base (2.4a: constant offset matching the pull's mean)"""
    import torch
    ninf = torch.full_like(sc, float("-inf"))
    if share <= 0.0:
        return ninf
    ok_ = valid & play[..., None]
    return torch.where(ok_, sc + float(base) + OFF * (1.0 - float(share)), ninf)


def np_scores(W, s, X):
    """scores() in numpy: W the scorer's weights by name ("ss.weight", "xs.weight", "xs.bias", "v.weight", "v.bias")"""
    s = np.asarray(s, np.float32)
    X = np.asarray(X, np.float32)
    h_ = np.tanh((s @ W["ss.weight"].T)[..., None, :] + X @ W["xs.weight"].T + W["xs.bias"])
    return (h_ @ W["v.weight"].T)[..., 0] + W["v.bias"][0]


def np_row_logits(sc, valid, play, share, base=0.0):
    sc = np.asarray(sc, np.float32)
    out = np.full(sc.shape, -np.inf, np.float32)
    if share <= 0.0:
        return out
    ok_ = np.asarray(valid, bool) & np.asarray(play, bool)[..., None]
    return np.where(ok_, sc + np.float32(float(base) + OFF * (1.0 - float(share))), out).astype(np.float32)


def held_noise(G, cand):
    """the rows' Gumbel numbers [..., SLOTS] from a seat's table of numbers by candidate G [..., CMAX] (or [..., SLOTS] when slot_gumbel)
    and the rows' candidates (-1: none: 0) (torch)"""
    import torch
    c_ = cand.long()
    if G.shape[-1] == SLOTS:
        return torch.where(c_ >= 0, G, torch.zeros_like(G))
    return torch.where(c_ >= 0, G.gather(-1, c_.clamp(0, G.shape[-1] - 1)), torch.zeros_like(c_, dtype=G.dtype))


def size(sc, valid):
    """(rule 13) the rows' scores' size at a reading: the norm of the valid rows' scores less their mean, per seat (torch) -> [...]"""
    import torch
    v_ = valid.float()
    n_ = v_.sum(-1).clamp(min=1.0)
    m_ = (sc * v_).sum(-1) / n_
    return (((sc - m_[..., None]) * v_) ** 2).sum(-1).sqrt()


def record(agg, agg_map, players_min, ez_kinds, ez_vars, nr_stats, nrs=None, nr_acc=None, vp_ev=None, pick23=True, slot_n=SLOTS):
    """(2.3c) the update's record of the card's "Reported every update" (numpy): agg the summed counters of the simulators (his counted seats),
    agg_map the same by map, players_min his counted seats' minutes of play (the counters' own seat-frames x DT / 60 where kept)"""
    out = {}
    q = lambda a_, b_, k=3: round(float(a_) / float(b_), k) if float(b_) > 0 else None   # noqa: E731
    ez_ = agg.get("ez_pass")
    dz_ = agg.get("ez_dmg")
    pm_ = players_min
    if dz_ is not None and float(np.asarray(dz_)[3]) > 0:
        pm_ = float(np.asarray(dz_)[3]) * 0.025 / 60.0
    if ez_ is not None:
        E_ = np.asarray(ez_, np.float64)
        ez = {}
        for v_, (dm_, view_) in enumerate(ez_vars):
            if not view_:
                continue
            row_ = {}
            for k_, kn_ in enumerate(ez_kinds):
                for b_ in (0, 1):
                    r_ = E_[v_, k_, b_]
                    if r_[0] > 0:
                        row_[kn_ + ("" if k_ >= 5 else (" <100" if b_ == 0 else " >=100"))] = [q(r_[0], pm_), q(r_[1], r_[0])]
            tot_ = E_[v_].sum((0, 1))
            row_["all"] = [q(tot_[0], pm_), q(tot_[1], tot_[0])]
            hw_ = E_[v_, :5].sum((0, 1))
            wl_ = E_[v_, 5:12].sum((0, 1))
            am_ = E_[v_, 12:].sum((0, 1))
            row_["health_armor"], row_["weapons_lacked"], row_["ammo"] = [q(hw_[0], pm_), q(hw_[1], hw_[0])], [q(wl_[0], pm_), q(wl_[1], wl_[0])], \
                [q(am_[0], pm_), q(am_[1], am_[0])]
            ez["detour_{}s_in_view".format(dm_)] = row_
        out["easy"] = ez
    sm_ = agg.get("sm_pass")
    if sm_ is not None and float(np.sum(sm_)) > 0:
        S_ = np.asarray(sm_, np.float64)
        out["sm_pass"] = [q(S_[:5].sum(), pm_), q(S_[5:].sum(), S_[:5].sum())]
    nr_ = agg.get("nr")
    if nr_ is not None:
        N_ = np.asarray(nr_, np.float64)
        out["rows"] = {k_: round(float(v_), 1) for k_, v_ in zip(nr_stats, N_)}
        out["rows"]["trips taken / choices"] = q(N_[2], N_[1])
        out["rows"]["trips gone / choices"] = q(N_[3], N_[1])
        nk_ = agg.get("nr_kind")
        if nk_ is not None:
            K_ = np.asarray(nk_, np.float64)
            out["rows_by_kind"] = {kn_: [int(K_[j_, 0]), q(K_[j_, 1], K_[j_, 0])] for j_, kn_ in enumerate(ez_kinds) if K_[j_, 0] > 0}
    if nrs is not None:
        R_ = np.asarray(nrs, np.float64)
        out["rows_play"] = dict(readings_with_a_row=int(R_[0]), rows_per_reading=q(R_[1], R_[0], 2), size_mean=q(R_[2], R_[0], 3),
                                size_max=round(float(R_[3]), 3), share_of_draws_a_row=q(R_[4], R_[4] + R_[5]), bound_seat_frames=int(R_[6]),
                                way_pay_per_min=q(R_[8], R_[9] * 0.025 / 60.0, 4))
    if nr_acc is not None:
        A_ = np.asarray(nr_acc, np.float64)
        out["rows_term"] = dict(frames=int(A_[0]), frames_a_row=int(A_[1]), clip_share=q(A_[2], A_[0]), size_mean=q(A_[3], A_[4], 3),
                                size_max=round(float(A_[5]), 3), grad=q(A_[6], A_[7], 6))
    p23_ = agg.get("pick23")
    if pick23 and p23_ is not None:
        P_ = np.asarray(p23_, np.float64)
        out["pickup_pay_per_min"] = {k_: [q(P_[j_, 0], pm_), q(P_[j_, 2], pm_, 4)] for j_, k_ in enumerate(("small", "weapon_lacked", "ammo"))}
    st_ = agg.get("st_stuck")
    if st_ is not None:
        S_ = np.asarray(st_, np.float64)
        sm_ = float(S_[0]) * 0.025 / 60.0
        out["stuck"] = dict(on_the_way_s_per_min=q(S_[2] * 0.025, sm_), at_target_s_per_min=q(S_[3] * 0.025, sm_), spells_per_min=q(S_[4], sm_),
                            no_way_s_per_min=q(S_[7] * 0.025, sm_), teleports_per_min=q(S_[8], sm_))
        bym_ = {}
        for mp_, am_ in (agg_map or {}).items():
            if "st_stuck" in am_:
                M_ = np.asarray(am_["st_stuck"], np.float64)
                mm_ = float(M_[0]) * 0.025 / 60.0
                bym_[mp_] = [q(M_[2] * 0.025, mm_, 2), q(M_[3] * 0.025, mm_, 2), q(M_[7] * 0.025, mm_, 2)]
        if bym_:
            out["stuck_by_map"] = bym_                       # (on the way, at the target, no way: seconds a player-minute)
    sj_ = agg.get("st_jump")
    if sj_ is not None:
        J_ = np.asarray(sj_, np.float64)
        sm_ = float(np.asarray(agg.get("st_stuck"))[0]) * 0.025 / 60.0 if agg.get("st_stuck") is not None else None
        out["takeoffs"] = dict(per_min=q(J_[0], sm_) if sm_ else None, gained_speed=q(J_[2], J_[1]), gained_height=q(J_[3], J_[1]),
                               gained_either=q(J_[4], J_[1]))
    if vp_ev is not None:
        out["value_parts_ev"] = vp_ev
    return out


def flags(rec, cap=40.0):
    """(rule 13) the lines to print: the rows' scorer's size over cap"""
    out = []
    for k_ in ("rows_play", "rows_term"):
        r_ = rec.get(k_) or {}
        for s_ in ("size_mean", "size_max"):
            v_ = r_.get(s_)
            if v_ is not None and v_ > cap:
                out.append("FLAG (rule 13): the nearby rows' scorer's size {} {} = {:.2f} is over {}".format(k_, s_, v_, cap))
    return out
