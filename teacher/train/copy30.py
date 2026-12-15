"""(3.0g G1b) The seat side of a match's copy, in the trainer's rollout (teacher/train/rollout30.py, rollout_step30.py): every row of the
rollout's play state of the source match's two seats copied into the copy slot's two seats, between frames (after a frame's replies were
gathered, before the next frame's networks): what the networks read and keep from frame to frame (his memory and the league network's, the
brain's state and its part-block, the item picker's states his and the league's, the brain's token, the held draw of his target, the
slow plan's odds, the fight part's lever and its features, the one seat runner (teacher/seat30f.py), the aim's leans and their fresh
flags, the fingers' and hands' copy, the seats' dice) and what the game's last reply gave them (the inputs, the weapon rows and aim
points, the targets that lead nowhere, the movement inputs, the truth rows, the side tables, the lost fights, the scripts, the jump
labels). The game side is game/match_copy.py (the worker's "copy" message).

Which rows of the rollout's namespace are play and which are not is laid down here: PLAY (copied, every array or tensor in them whose
first axis is the seats, objects and dicts walked) and NOT_PLAY (the learning buffers and readouts, the per-seat settings and the seats'
identity, the frame's scratch). check_namespace refuses a rollout attribute in neither (a new piece of state is classified first)."""
import numpy as np
import torch

PLAY = ("obs", "wrows", "waim", "tabsent", "legs_x", "aux", "truth", "rjl", "scr", "h", "h_opp", "O22_NOW", "F30_LOST", "F30_GS", "f30_arr",
        "DZ_", "DRES_", "DICE_", "FING_", "HD_", "PL_", "FG_", "BS_", "TOK_", "FS")
NOT_PLAY_PREFIX = ("b_", "f_")                               # (the rollout's learning buffers: the frames of an update, by frame)
NOT_PLAY = (
    # learning-only rows and the update's readouts
    "KS_N", "KS_BAD", "D30_", "WKEEP_", "TS_", "RP_", "agg", "agg_map", "trips", "lk", "FX_", "FV_", "FPAY_", "FDN_", "FEV_", "FPS_",
    "FC_", "FSZ_", "LVC_", "LVF_", "LVMAX_", "PCH_", "PBK_", "CK_S", "CK_NB", "PCF_", "PCF_N", "PCF_ON", "PROLL_", "PREF_", "HD_CNT",
    "TMU_", "FX30_", "F30_SECS", "h0", "bs0", "h2s0", "PRF_", "PK_",
    # (3.0g G2) the copies' bookkeeping of the rollout (teacher/train/copies30g.py): the frame's given choices, the memories at the
    # copies' starts, the rollout's number and counts
    "G30_GIVEN", "G30_STARTS", "G30_CNT", "G30_ROLL",
    # (3.0g H2) the frame's kept weapons (draw30.Keep) and the weapon each seat's shot of the step left from (read after the step)
    "G30_KEEP", "SHOT_",
    # the seats' identity and the per-seat settings (a copy lands only on seats of the same networks and blocks)
    "MINE_F", "MI_F", "SI_F", "NM_F", "MINE_P", "PGS_", "PFLS_", "PHS_", "FOE_", "ALLN_", "ALLT_", "KEPT_H", "PU_",
    # the frame's scratch (made and read within one frame)
    "_jcode", "_lgl", "TL0_", "F30_PK", "LG_PLAY", "G30_LANDED",
    # numbers of the rollout, the same for every seat
    "NI_H", "HG_PLAY", "HG_OPP", "PIH_PLAY", "NHP_", "PEV_", "PJ0_", "PO_ON", "PG_PLAY", "PG_OPP", "PH_", "PHO_", "PFL_", "PFLO_",
    "J_F", "LV_G", "FGO_", "DMEM_", "DR_", "OPP_PART_R", "h2cpg_", "MA_V2", "AFTER_W", "AUXI_", "AUXC_", "F30", "F30_NV", "F30_KB",
    "F30_OWN", "F30_AMMO", "F30_TOWN", "O22_IX", "btg_", "rfg_",
)


def _is_rows(v, N):
    return (torch.is_tensor(v) or isinstance(v, np.ndarray)) and v.ndim >= 1 and v.shape[0] == N


def _copy_rows(v, src, dst):
    if torch.is_tensor(v):
        s, d = torch.as_tensor(src, device=v.device), torch.as_tensor(dst, device=v.device)
        v[d] = v[s]
    else:
        v[dst] = v[src]


def _walk_copy(x, src, dst, N, depth, seen):
    """every array or tensor with N rows inside x (an object's attributes, a dict's values, a tuple's members): src rows into dst"""
    if x is None or id(x) in seen or depth > 3:
        return 0
    seen.add(id(x))
    if _is_rows(x, N):
        _copy_rows(x, src, dst)
        return 1
    if isinstance(x, dict):
        items = list(x.values())
    elif isinstance(x, (list, tuple)):
        items = list(x)
    elif hasattr(x, "__dict__") and not isinstance(x, (torch.nn.Module, type)) and not callable(x):
        items = list(vars(x).values())
    else:
        return 0
    return sum(_walk_copy(v, src, dst, N, depth + 1, seen) for v in items)


def rows_of(x, rows, N, depth=0, seen=None):
    """(3.0g G2) a copy of the rows `rows` of every array or tensor with N rows inside x (an object's attributes, a dict's values), as a
    dict by name (nested as x is): a state's rows kept (the memory at a copy's start)"""
    seen = set() if seen is None else seen
    if x is None or id(x) in seen or depth > 3:
        return None
    seen.add(id(x))
    if _is_rows(x, N):
        r = torch.as_tensor(np.asarray(rows, np.int64), device=x.device) if torch.is_tensor(x) else np.asarray(rows, np.int64)
        return x[r].detach().cpu().clone() if torch.is_tensor(x) else np.array(x[r], copy=True)
    if isinstance(x, dict):
        items = list(x.items())
    elif hasattr(x, "__dict__") and not isinstance(x, (torch.nn.Module, type)) and not callable(x):
        items = list(vars(x).items())
    else:
        return None
    out = {}
    for k, v in items:
        r = rows_of(v, rows, N, depth + 1, seen)
        if r is not None and not (isinstance(r, dict) and not r):
            out[str(k)] = r
    return out


def check_namespace(rs):
    """the rollout attributes that are neither play (PLAY) nor named as not play: [] when every one is known"""
    return sorted(k for k in vars(rs) if k not in PLAY and k not in NOT_PLAY and not k.startswith(NOT_PLAY_PREFIX))


GAME_MADE = ("obs", "wrows", "waim", "tabsent", "legs_x", "aux", "truth", "scr", "O22_NOW", "F30_LOST", "f30_arr", "DICE_", "FING_")
# (3.0g G3) the rows the game itself makes of a copy that lands inside its step before the frame's inputs (game/match_copy.py land): its
# inputs, rows, tables, truth, fingers and dice are the copy's own (a gift in them); copy_rows(skip=GAME_MADE) leaves them as the game sent


def copy_rows(ctx, rs, src, dst, skip=()):
    """the rollout's play state of seats src (global seat numbers, the source match's two in order; 3.0g G2: several matches' at once,
    pair after pair) copied into seats dst (the copy slots'), and the item picker's states (ctx.H2S, his; ctx.H2O, the league's) -> the arrays and tensors copied. Refuses seats played
    by different networks (the league's seats, ctx.snap_players) and a rollout with an unclassified attribute"""
    src, dst = np.asarray(src, np.int64), np.asarray(dst, np.int64)
    bad = check_namespace(rs)
    if bad:
        raise ValueError("copy_rows: rollout attributes of no class (teacher/train/copy30.py PLAY / NOT_PLAY): {}".format(bad))
    sp = getattr(ctx, "snap_players", None)
    if sp is not None and len(sp) and not torch.equal(sp[torch.as_tensor(src, device=sp.device)], sp[torch.as_tensor(dst, device=sp.device)]):
        raise ValueError("copy_rows: seats {} and {} are not played by the same networks".format(src.tolist(), dst.tolist()))
    N = ctx.N
    seen = set()
    n = 0
    for k in PLAY:
        if k in skip:
            continue
        n += _walk_copy(getattr(rs, k, None), src, dst, N, 0, seen)
    for st in (getattr(ctx, "H2S", None), getattr(ctx, "H2O", None)):
        n += _walk_copy(st, src, dst, N, 0, seen)
    return n
