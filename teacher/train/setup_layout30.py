"""Worker process launch, ShmPool setup, checkpoint layout inspection, and mask/index setup."""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

from runtime.shm_pool import ShmArraySpec, ShmPool
from teacher import ahead as ahead_
from teacher import attn as attn_
from teacher import belief as belief_
from teacher import btoken as btoken_
from teacher import control as control_
from teacher import head2 as head2_
from teacher import legs_unify as LU_
from teacher import rule_fade as rfade_
from teacher import torch_policy as TP
from teacher import track as track_
from teacher import track_z as trz_
from teacher import zonemap as tzonemap_
from teacher.train import aux_labels30 as AL_
from teacher.train import settings30
from teacher.train.save30 import check_config as TP_check_config
from teacher.train.worker30 import worker


def TP_input_list(ck_, path_, E_):
    """(3.0d) Verify save input list matches the game's input list by name."""
    from teacher.train import save30 as save30_
    _, lst_ = save30_.statement_of(ck_, path_)
    if lst_ != E_.INPUT_LIST["name"]:
        raise SystemExit("{} reads input list {}; the run's game gives list {}".format(path_, lst_, E_.INPUT_LIST["name"]))


def fkey_add(lg, f, fire_o):
    return torch.cat([lg[..., :fire_o], lg[..., fire_o:fire_o + 2] + f, lg[..., fire_o + 2:]], -1)


def head_masks(ctx, dc, lv, ll, lo, act=None, so=None, ent=False, lt=None, wl=None, wd=None, rd=None):
    """Per-output masks of frames where each choice counted (or entropy mask when ent=True)."""
    rc = rr = None
    if isinstance(rd, tuple) and len(rd) == 3:
        rd, rc, rr = rd
    elif isinstance(rd, tuple):
        rd, rc = rd
    out = []
    for j in range(len(ctx.ACTION_DIMS)):
        m = dc if j in ctx.KEY_HEADS else ((lv if lt is None else lt) if j == ctx.I_HEAD else (ll if j == ctx.L_HEAD else None))
        if j == ctx.HAND_HEAD and wd is not None:
            m = head2_.bound_mask(m, wd)
        if j == ctx.V_HEAD and not ent:
            m = None
        if j == ctx.L_HEAD:
            m = ll * 0.0
        if j == ctx.W_HEAD:
            m = lv * 0.0
        if j in ctx.L_TAKES:
            g_ = 1.0 - lo
            m = g_ if m is None else m * g_
        if j == ctx.TA_HEAD:
            m = lo
        if rd is not None and j in (ctx.I_HEAD, ctx.W_HEAD, ctx.HAND_HEAD) and j >= 0:
            m = (1.0 - rd) if m is None else m * (1.0 - rd)
        if rc is not None and j in (ctx.I_HEAD, ctx.W_HEAD) and j >= 0:
            m = (1.0 - rc) if m is None else m * (1.0 - rc)
        if rr is not None and (j == ctx.HAND_HEAD or j == 5):
            g_ = (1.0 - rc) if j == ctx.HAND_HEAD else (1.0 - rc + rr)
            m = g_ if m is None else m * g_
        elif ctx.MOVE25_ON and rc is not None and (j == ctx.HAND_HEAD or j == 5):
            m = (1.0 - rc) if m is None else m * (1.0 - rc)
        if ent and j in ctx.KS_HEADS:
            assert act is not None, "--key-sets: head_masks needs his stored choices for the width bonus's masks"
            fr_ = (act[..., j] != TP.KS_CODE + (1 << ctx.ACTION_DIMS[j]) - 1).to(dc.dtype)
            m = fr_ if m is None else m * fr_
        out.append(m)
    return out


def legs_cat(parts, legs_d):
    return np.concatenate([
        p_ if p_ is not None and p_.ndim == 2 and p_.shape[1] == legs_d else np.zeros((len(o_), legs_d), np.float32)
        for p_, o_ in parts
    ]).astype(np.float32)


def bel_check(ctx, o):
    bo_ = o[:, ctx.BEL_IX]
    nb_ = bo_[:, 0] == 0
    assert np.isin(bo_[:, 0], (0.0, 1.0)).all() and np.abs(bo_[nb_][:, 1:4]).max(initial=0.0) == 0.0 and (bo_[nb_][:, 4] == 1.0).all(), \
        "the belief's columns {} are not where the simulator puts them".format(ctx.BEL_IX.tolist())
    ctx.BEL_SEEN[0] += len(o)


def _setup_workers(ctx, a, S, RUN, RUN_UPDATES):
    import checks.trainer_entry as checks_entry
    ctx.checks_entry = checks_entry
    groups = [int(x) for x in str(a.group).split(",")]
    ctx.groups = groups
    ctx.G = groups[0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx.dev = dev
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(a.gpu_mem_fraction))
    else:
        torch.set_num_threads(6)
    out = os.path.normpath(os.path.join(ctx.ROOT, a.runs_dir, RUN["run"]["name"]))
    ctx.out = out
    cj_ = os.path.join(out, "checks.json")
    if not os.path.isfile(cj_) or not os.path.isfile(json.load(open(cj_, encoding="utf-8")).get("control", "")):
        raise SystemExit("{}: no checks.json naming a control that exists (the run file's [checks]; start30.py writes it)".format(out))
    ctx.RU0 = settings30.run_updates_done(out)
    print("the run's own clock: run-update {} at this process's first rollout ({} updates of the run completed before it; the run's length "
          "{}); in force there: {}".format(ctx.RU0, ctx.RU0, RUN_UPDATES, ", ".join("{} = {!r}".format(k_, v_) for k_, v_ in
                                                                           settings30.schedules_at(RUN, ctx.RU0).items()) or "no schedule"), flush=True)
    os.makedirs(os.path.join(out, "snapshots"), exist_ok=True)
    maps = a.map.split(",")
    w_group = [groups[w % len(groups)] for w in range(a.workers)]
    w_match = [max(2, (2 * a.matches // g_) // 2 * 2) for g_ in w_group]
    w_map = [maps[w % len(maps)] for w in range(a.workers)]
    move_maps = [m_ for m_ in a.move_maps.split(",") if m_]
    w_group += [2] * len(move_maps)
    w_match += [max(2, (a.move_matches or a.matches // 2) // 2 * 2)] * len(move_maps)
    w_map += move_maps
    ctx.move_maps = move_maps
    ctx.w_group, ctx.w_match, ctx.w_map = w_group, w_match, w_map
    ctx.w_move = [w >= a.workers for w in range(len(w_map))]
    pipes, procs = [], []
    for w in range(len(w_map)):
        p_main, p_work = mp.Pipe()
        proc = mp.Process(target=worker, args=(p_work, w_map[w], w_match[w], 3000 + w), daemon=True)
        proc.start()
        pipes.append(p_main)
        procs.append(proc)
    ctx.pipes, ctx.procs = pipes, procs
    first = [p.recv() for p in pipes]
    ctx.first = first
    worker_specs = []
    for w, f in enumerate(first):
        n_w = len(f[0])
        lx_dim = int(f[4].shape[1]) if (f[4] is not None and f[4].ndim == 2) else ctx.LEGS_D
        worker_specs.append([
            ShmArraySpec("obs", f[0].shape, f[0].dtype),
            ShmArraySpec("legs_x", (n_w, lx_dim), np.float32),
            ShmArraySpec("rew", (n_w,), np.float32),
            ShmArraySpec("done", (n_w,), np.float32),
            ShmArraySpec("teach", f[1].shape, f[1].dtype),
            ShmArraySpec("aux", f[2].shape, f[2].dtype),
        ])
    ctx.shm_pool = ShmPool(worker_specs)
    for p, desc in zip(pipes, ctx.shm_pool.descriptors):
        p.send(("shm", desc))
    for p in pipes:
        assert p.recv() is True


def _inspect_ck0(ctx):
    p_path = os.path.join(ctx.out, "policy.pt")
    if not os.path.exists(p_path):
        raise SystemExit("{}: no policy.pt: this trainer trains 3.0c's network from a save of it (teacher.torch_policy)".format(ctx.out))
    ck0_ = torch.load(p_path, weights_only=False, map_location="cpu")
    bad_ = [w_ for w_, ok_ in list(TP_check_config(ck0_)) + list(TP.check_torch(ck0_)) if not ok_]
    if bad_:
        raise SystemExit("the save is outside 3.0c's configuration (teacher.torch_policy): {}".format("; ".join(bad_)))
    TP_input_list(ck0_, p_path, ctx.E_)
    TP.set_layouts(ck0_)
    ctx.W24_CK, ctx.R24_CK = ck0_.get("w24"), ck0_.get("readouts24")
    ctx.MA_CK = (ck0_.get("move_aim"), TP.has_move_aim(ck0_["model"]))
    ctx.ATT = ck0_.get("attn")
    ctx.SLOW_CK = ck0_.get("slow")
    ctx.HEAD_CK = ck0_.get("head")
    ctx.UNI_CK = ck0_.get("legs_unify")
    ctx.AUX_SAVE = dict(aux_heads=ck0_.get("aux_heads")) if any(k_.startswith("aux.") for k_ in ck0_["model"]) else {}
    ctx.AUX_CK = tuple(h_ for h_ in ("target", "strength", "first", "near") if "aux.{}.weight".format(h_) in ck0_["model"])
    ctx.TRK_CK = ck0_.get("track") if any(k_.startswith("track.") for k_ in ck0_["model"]) else None
    ctx.BEL_CK = ck0_.get("belief") if any(k_.startswith("belief.") for k_ in ck0_["model"]) else None
    ctx.TRZ_CK = ck0_.get("track_z") if any(k_.startswith("trackz.") for k_ in ck0_["model"]) else None
    ctx.BTOK_CK = ck0_.get("btoken") if any(k_.startswith("attn.btok_") for k_ in ck0_["model"]) else None
    ctx.AH_CK = ck0_.get("ahead") if any(k_.startswith("ahead.") for k_ in ck0_["model"]) else None
    ctx.CTL_CK = ck0_.get("control") if any(k_.startswith("control.") for k_ in ck0_["model"]) else None
    ctx.FOD_CK = ck0_.get("fightodds") if any(k_.startswith("fight.") for k_ in ck0_["model"]) else None
    ctx.SPR_CK = ck0_.get("spaceread") if any(k_.startswith("space.") for k_ in ck0_["model"]) else None
    ctx.ORD_REF_CK = ck0_.get("order_ref")
    ctx.H2_INP_MAP = ck0_.get("head2_inp_map")
    ctx.RF_CK = ck0_.get("rule_fade")
    ctx.INPUTS_CK = ck0_.get("inputs")
    ctx.INPUT_NAMES_CK = ck0_.get("input_names")
    ctx.H2_CK = ck0_.get("head2") if any(k_.startswith("head2.") for k_ in ck0_["model"]) else None
    ctx.WV_CK = ck0_.get("win_value")
    ctx.MS_CK, ctx.APR_CK = ck0_.get("map_sense"), ck0_.get("appraise")
    ctx.STAY_CK, ctx.PLAN_CK = ck0_.get("stay"), ck0_.get("plan")
    ctx.PLAN_OPT_CK, ctx.SLOW_OPT_CK = ck0_.get("plan_opt"), ck0_.get("slow_opt")
    ctx.OUT_OPT_CK, ctx.OUT_STATS_CK = ck0_.get("out_opt"), ck0_.get("out_stats")
    ctx.O22_CK = ck0_.get("out22")
    ctx.FG_CK, ctx.TRK22_OPT_CK = ck0_.get("fight22"), ck0_.get("trk22_opt")
    ctx.INS_CK, ctx.KN_CK, ctx.SPW_CK = ck0_.get("ins"), ck0_.get("known"), ck0_.get("spawn")


def _setup_aux(ctx, a, E_):
    ctx.ATT_MEM = bool(ctx.ATT is not None and ctx.ATT.get("mem"))
    if ctx.ATT is not None:
        assert ctx.ATT["obs_dim"] == ctx.OBS_DIM
        print("attention: " + attn_.describe(ctx.ATT), flush=True)
    ctx.SLOW = ctx.SLOW_CK
    ctx.SLOW_SAVE = {"slow": ctx.SLOW} if ctx.SLOW else {}
    ctx.AUX_W = float(a.aux)
    ctx.AUX_HEADS = tuple(x_ for x_ in a.aux_heads.split(",") if x_)
    assert all(x_ in ("place", "appear", "fight", "items", "target", "strength", "first", "near") for x_ in ctx.AUX_HEADS), a.aux_heads
    ctx.AUX_Q = tuple(h_ for h_ in ("target", "strength", "first", "near") if ctx.AUX_W > 0 and h_ in ctx.AUX_HEADS)
    ctx.AUX_NEW = tuple(h_ for h_ in ("target", "strength", "first", "near") if h_ in ctx.AUX_Q or h_ in ctx.AUX_CK)
    ctx.AUX_NN = dict(target=len(getattr(E_, "INTENTS", ())), strength=4 + len(E_.WEAPONS), first=6, near=2 * len(getattr(E_, "INTENTS", ())))
    ctx.AUX_KO = (("target", 0, ctx.AUX_NN["target"]), ("strength", 0, 4), ("strength", 4, ctx.AUX_NN["strength"]), ("first", 0, 3), ("first", 3, 6))
    ctx.AUX_KN = tuple(hi_ - lo_ for _, lo_, hi_ in ctx.AUX_KO) + (ctx.AUX_NN["target"],)
    ctx.AUX_COLS = getattr(E_, "AUX_COLS", None)
    assert ctx.AUX_COLS is not None and all(len(f) > 2 and f[2] is not None for f in ctx.first), "--aux: the game gives no info['aux']"
    ctx.AUX_IX = {k_: i_ for i_, k_ in enumerate(ctx.AUX_COLS)}
    ctx.aux = np.concatenate([f[2] for f in ctx.first])
    fr_ = [int(x_) for x_ in a.aux_frames.split(",")]
    ctx.AUX_FR = (min(fr_[0], a.steps), min(fr_[1], a.steps - a.steps // 4), min(fr_[2], a.steps - a.steps // 4))
    ctx.AUX_SAVE = dict(aux_heads=dict(place=3, appear=2, fight=4, items=2, place_units=1500.0, angle_degrees=90.0, damage_points=100.0,
                                       item_seconds=40.0, fight_classes=("neither", "frag", "fragged"), frames=ctx.AUX_FR, cols=tuple(ctx.AUX_COLS)))
    ctx.AUX_MI = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5], device=ctx.dev)
    if ctx.AUX_NEW:
        ctx.AUX_SAVE["aux_heads"].update({h_: ctx.AUX_NN[h_] for h_ in ctx.AUX_NEW})
    if ctx.AUX_Q:
        ctx.AUX_FW = a.steps - a.steps // 4
        ctx.AUX_SAVE["aux_heads"].update(target_classes=tuple(E_.INTENTS), band_edges=tuple(getattr(E_, "AUX_BANDS", ())),
                                         weapon_classes=tuple(E_.WEAPONS), first_classes=("nobody", "he", "another"), first_frames=ctx.AUX_FW)
    if "near" in ctx.AUX_Q:
        ctx.AUX_NW = max(1, min(int(a.aux_near_frames), a.steps - a.steps // 4))
        ctx.AUX_SAVE["aux_heads"].update(near_classes=tuple(E_.INTENTS), near_frames=ctx.AUX_NW)
    ctx.AUX_FRESH = float(a.aux_fresh)
    ctx.AUX_TW, ctx.AUX_TWN, ctx.AUX_TAILD, ctx.AUX_LIFE, ctx.AX2_ST = 0, 0, None, None, {}
    assert 0.0 <= ctx.AUX_FRESH <= AL_.AUX_BEL_AGE
    ctx.AUX_TW = max(([ctx.AUX_FR[0]] if "appear" in ctx.AUX_HEADS else []) + ([ctx.AUX_FR[1], ctx.AUX_FR[2]] if "fight" in ctx.AUX_HEADS else [])
                     + ([ctx.AUX_FW] if "first" in ctx.AUX_Q else []) + ([ctx.AUX_NW] if "near" in ctx.AUX_Q else []) + [0])
    ctx.BEL_IX = np.array([E_.col("v02 believed", n_) for n_ in (
        "a place is believed", "believed place: forward", "believed place: left", "believed place: up", "how far he can have got since")], np.int64)
    ctx.BEL_SEEN = [0]
    bel_check(ctx, ctx.obs)


def _setup_brain_and_legs(ctx, a, S, E_):
    dev = ctx.dev
    ctx.TRK_PARTS = track_.parse_weights(a.track_parts)
    ctx.BEL_L = ctx.BEL_CK if ctx.BEL_CK is not None else (belief_.layout(ctx.OBS_DIM, hid=a.belief, every=a.belief_every) if a.belief > 0 else None)
    ctx.BEL = ctx.BEL_L is not None
    assert ctx.BEL
    ctx.BK = int(ctx.BEL_L["every"])
    assert a.belief <= 0 or (int(a.belief) == int(ctx.BEL_L["hid"]) and int(a.belief_every) == ctx.BK)
    assert a.steps % ctx.BK == 0
    ctx.BEL_SAVE = {"belief": ctx.BEL_L}
    ctx.BEL_LR = float(a.belief_lr_scale)
    ctx.TRK_L = dict(ctx.TRK_CK if ctx.TRK_CK is not None else track_.layout(weights=ctx.TRK_PARTS),
                     weights=ctx.TRK_PARTS, src="belief", inp=int(ctx.BEL_L["hid"]))
    ctx.TRK, ctx.TRK_ON = True, (a.track > 0)
    ctx.TRK_IN, ctx.TRK_EVERY = int(ctx.BEL_L["hid"]), ctx.BK
    ctx.TRK_SAVE = {"track": ctx.TRK_L}
    import paths as gpaths_
    tzonemap_.set_folder(os.path.join(gpaths_.SIM, "zones"))
    ctx.TRZ_PARTS = trz_.parse_weights(a.track_z)
    ctx.TRZ_L = ctx.TRZ_CK if ctx.TRZ_CK is not None else (trz_.layout(weights=ctx.TRZ_PARTS, inp=int(ctx.BEL_L["hid"])) if a.track_z else None)
    ctx.TRZ = ctx.TRZ_L is not None
    if ctx.TRZ and ctx.TRZ_PARTS is None:
        ctx.TRZ_PARTS = dict(ctx.TRZ_L["weights"])
    ctx.TRZ_ON = ctx.TRZ and ctx.TRK_ON and bool(a.track_z)
    if ctx.TRZ:
        ctx.TRZ_L = dict(ctx.TRZ_L, weights=ctx.TRZ_PARTS)
        ctx.TRK_SAVE["track_z"] = ctx.TRZ_L
    ctx.TRZ_LR = float(a.track_lr_scale)
    ctx.BTOK_L = ctx.BTOK_CK if ctx.BTOK_CK is not None else (btoken_.layout(ctx.TRK_L, ctx.TRZ_L, ctx.BK, btoken_.seen_col(ctx._gset.repo("docs/INPUTS.csv"))) if a.btoken else None)
    ctx.BTOK = ctx.BTOK_L is not None
    ctx.BTOK_ON = ctx.BTOK and bool(a.btoken)
    ctx.ATT = dict(ctx.ATT, btok=int(ctx.BTOK_L["dim"]))
    ctx.BTOK_G = [float(ctx.BTOK_L.get("gate", 0.0)) if ctx.BTOK_ON else 0.0]
    ctx.RF_L = ctx.RF_CK if ctx.RF_CK is not None else (rfade_.layout(ctx._gset.repo("docs/INPUTS.csv"), readers=True, blind=bool(getattr(E_, "BLIND_BRAIN", False))) if a.rule_fade else None)
    ctx.RF, ctx.RF_ON = ctx.RF_L is not None, bool(ctx.RF_L is not None and a.rule_fade)
    ctx.RF_L = dict(ctx.RF_L, readers=True, blind=bool(getattr(E_, "BLIND_BRAIN", False)))
    ctx.RF_G = [float(ctx.RF_L.get("g", 0.0)) if ctx.RF_ON else 0.0]
    assert ctx.RF_ON and ctx.BTOK_ON
    ctx.SF_COLS = [int(c_) for c_ in ((ctx.RF_L or {}).get("more") or {}).get("cols", ())]
    ctx.SF = bool(ctx.SF_COLS)
    ctx.CLEAN_COLS = [int(c_) for c_ in ((ctx.RF_L or {}).get("clean") or {}).get("cols", ())]
    ctx.CF = bool(ctx.CLEAN_COLS)
    ctx.BF = bool((ctx.BEL_L.get("fade") or {}).get("cols"))
    ctx.BF_G = [float(ctx.BEL_L["fade"]["g"]) if ctx.BF else 0.0]
    ctx.AH_PARTS = ahead_.parse_weights(a.ahead)
    ctx.AH_L = ctx.AH_CK if ctx.AH_CK is not None else (ahead_.layout(ctx.ACTION_DIMS[ctx.I_HEAD], inp=int(ctx.BEL_L["hid"]), weights=ctx.AH_PARTS,
                                                                      race="race_me_mh" in tuple(getattr(E_, "AUX_COLS", ()))) if a.ahead else None)
    ctx.AH = ctx.AH_L is not None
    if ctx.AH and ctx.AH_PARTS is None:
        ctx.AH_PARTS = dict(ctx.AH_L["weights"])
    ctx.AH_ON = ctx.AH and ctx.TRK_ON and bool(a.ahead)
    ctx.AH_LR = float(a.track_lr_scale)
    ctx.AH_L = dict(ctx.AH_L, weights=ctx.AH_PARTS)
    ctx.TRK_SAVE["ahead"] = ctx.AH_L
    if ctx.CTL_CK is not None and int(ctx.CTL_CK.get("version", 1)) != 2:
        ctx.CTL_CK = None
    ctx.CTL_L = ctx.CTL_CK if ctx.CTL_CK is not None else (control_.layout(srcs=a.control_src, bel=int(ctx.BEL_L["hid"]), mem=ctx.H, hid=a.control_hid,
                                                                           every=a.control_every, horizon_frames=int(E_.CONTROL_D), tick=int(ctx.BEL_L["every"])) if a.control > 0 else None)
    ctx.CTL, ctx.CTL_ON = ctx.CTL_L is not None, (ctx.CTL_L is not None and a.control > 0)
    ctx.FOD_L = ctx.FOD_CK
    ctx.FOD = ctx.FOD_L is not None
    ctx.FOD_ON = ctx.FOD and a.fight_odds > 0
    ctx.SPR_L = ctx.SPR_CK
    ctx.SPR = ctx.SPR_L is not None
    ctx.SPR_ON = ctx.SPR and a.space_read > 0
    if ctx.ORD_REF_CK is not None:
        ctx.TRK_SAVE["order_ref"] = ctx.ORD_REF_CK
    if ctx.CTL:
        ctx.TRK_SAVE["control"] = ctx.CTL_L
    ctx.BA_SEND = True
    cols_ = tuple(getattr(E_, "AUX_COLS", ()))
    ctx.TRK_IX = {k_: i_ for i_, k_ in enumerate(cols_)} if ctx.TRK_ON else None
    ctx.TRK_TC = [ctx.TRK_IX[c_] for c_ in track_.COLS] if ctx.TRK_ON else None
    ctx.TRZ_TC = [ctx.TRK_IX[c_] for c_ in trz_.COLS] if ctx.TRZ_ON else None
    ctx.TRK_K = [0.0, 0.0]
    ctx.TRZ_PRIOR = np.zeros((len(tzonemap_.MAPS), trz_.MAX_Z))
    ctx.HEADL = ctx.HEAD_CK
    ctx.HEAD_SAVE = {"head": ctx.HEADL} if ctx.HEADL else {}
    ctx.H2L, ctx.H2 = ctx.H2_CK, True
    assert ctx.H2L is not None
    if a.head2_ctrl_src:
        ctx.H2L = dict(ctx.H2L, ctrl_src=a.head2_ctrl_src)
    ctx.H2_SAVE = {"head2": ctx.H2L}
    ctx.H2_PG_ = [a.head2_pg]
    import movement_env as M_
    UNI = LU_.as_layout(ctx.UNI_CK)
    UNI = LU_.layout(ctx.ACTION_DIMS, E_.TURN, M_.TURN_BINS, (UNI or {}).get("feat", 0) or a.legs_feat,
                     (UNI or {}).get("guide", 0) or a.legs_guide, gate=(UNI or {}).get("gate", 0) or a.legs_gate,
                     residual=(UNI or {}).get("residual", 0) or a.legs_residual, mem=ctx.H)
    UNI["M"][3] = LU_.mid30_turn_map(np.asarray(LU_.layout(list(ctx.ACTION_DIMS[:3]) + [23, 15] + list(ctx.ACTION_DIMS[5:]),
                                                           E_.TURN_23, M_.TURN_BINS, 0, 1)["M"][3], np.float32)).tolist()
    ctx.UNI = UNI
    ctx.UNI_FEAT, ctx.UNI_GUIDE = bool(UNI and UNI["feat"]), bool(UNI and UNI["guide"])
    ctx.UNI_GATE, ctx.UNI_RES = bool(UNI and UNI.get("gate")), bool(UNI and UNI.get("residual"))
    ctx.UNI_ON = (ctx.UNI_FEAT or ctx.UNI_GUIDE or ctx.UNI_GATE or ctx.UNI_RES)
    assert a.legs_learn > 0 and (ctx.UNI_FEAT or ctx.UNI_GATE)
    ctx.UNI_SAVE = {"legs_unify": UNI} if ctx.UNI_ON else {}
    ctx.UNI_PFX = ("legs_door.", "legs_guide", "legs_gate.", "legs_motor.", "legs_res_a.", "legs_res.")
    ctx.UGM = None
    ctx.FADE = [0.0]
    ctx.SW_ON = int(np.sum(ctx.ACTION_DIMS[:ctx.L_HEAD])) + 1
    ctx.HD_I0 = sum(ctx.ACTION_DIMS[:ctx.I_HEAD])
    ctx.HD_W0 = sum(ctx.ACTION_DIMS[:ctx.W_HEAD])
    ctx.OFFS = np.concatenate([[0], np.cumsum(ctx.ACTION_DIMS)]).astype(int)
    ctx.MID_IDX_T = None
    ctx.ZM_O = int(ctx.OFFS[8])
    ctx.W24_ON = bool(a.w24 or (ctx.W24_CK is not None))
    ctx.W24_MOTOR = bool(ctx.W24_ON and (a.w24_motor or (ctx.W24_CK or {}).get("motor")))
    ctx.W24_N = int((ctx.W24_CK or {}).get("n", getattr(E_, "N_W24", 20)))
    ctx.W24_GV = [float((ctx.W24_CK or {}).get("g", 0.0)) if (a.w24 or ctx.W24_CK is not None) else 0.0]
    ctx.MOVE25_ON = bool(int(getattr(a, "move25", 0)))


def setup_layout(ctx, run_path, settings_path=None):
    """Initialize settings, game module, workers, shared memory, and checkpoint layouts."""
    import settings as _gset
    ctx._gset = _gset
    ctx.S = _gset.game()
    a = settings30.load(settings_path or settings30.DEFAULT)
    RUN = settings30.run_file(run_path, a)
    ctx.a, ctx.RUN, ctx.RUN_UPDATES = a, RUN, int(RUN["run"]["updates"])
    print("settings: {}; the run's file: {} (run {}, {} schedules)".format(a.path, run_path, RUN["run"]["name"], len(RUN["schedules"])), flush=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if ctx.HERE not in sys.path:
        sys.path.insert(0, ctx.HERE)
    import game30 as E_
    import aim_dice as AD_
    ctx.E_, ctx.AD_ = E_, AD_
    ctx.ACTION_DIMS, ctx.OBS_DIM, ctx.PERSONAS, ctx.WEAPONS = E_.ACTION_DIMS, E_.OBS_DIM, E_.PERSONAS, E_.WEAPONS
    ctx.BRAIN_PFX = AL_.BRAIN_PFX
    ctx.MA_ON, ctx.HOLD_T = bool(a.move_aim), bool(ctx.S.HOLD_TARGETS)
    assert int(E_.HOLD_INTENT) == TP.HOLD_I0 and int(E_.HOLD_SLOTS) == TP.HOLD_N
    print("3.0d: movement-and-aim part {}; holding places {}; aim dice memory {} ms at the start (scheduled: {}); item picker's fight pay "
          "h2_cpay {} at the start".format("ON (cost weight {})".format(a.move_aim_cost) if ctx.MA_ON else "off",
                                           "kept" if ctx.HOLD_T else "OUT", a.aim_dice_memory_ms,
                                           any(s_["name"] == "aim_dice_memory_ms" for s_ in RUN["schedules"]), a.h2_cpay), flush=True)
    ctx.KEY_HEADS, ctx.V_HEAD = (0, 1, 2, 6), 2
    ctx.KS_HEADS = tuple(getattr(E_, "KEY_SET_OUTS", ()))
    ctx.I_HEAD = getattr(E_, "INTENT_HEAD", len(ctx.ACTION_DIMS) - 1)
    ctx.L_HEAD, ctx.L_TAKES = E_.LEGS_HEAD, tuple(E_.LEGS_TAKES)
    ctx.TA_HEAD, ctx.W_HEAD = -1, E_.WAY_HEAD
    z_ = np.load(_gset.repo(ctx.S.TEACHER))
    ctx.LEGS_SD = {"legs.0.weight": z_["w0"], "legs.0.bias": z_["b0"], "legs.2.weight": z_["w1"], "legs.2.bias": z_["b1"],
                   "legs.4.weight": z_["wp"], "legs.4.bias": z_["bp"]}
    ctx.LEGS_D, ctx.LEGS_SAID = int(z_["w0"].shape[1]), []
    ctx.LEGS_DIMS, ctx.LEGS_KEYS = (3, 3, 2, 9), (True, True, True, False)
    ctx.FIRE_HEAD, ctx.RJC_H, ctx.HAND_HEAD = 5, int(getattr(E_, "RJC_HEADS", 9)), 6
    ctx.HAND_O, ctx.HAND_D = sum(ctx.ACTION_DIMS[:6]), ctx.ACTION_DIMS[6]
    ctx.FIRE_O = sum(ctx.ACTION_DIMS[:5])
    ctx.CMB_ROWS, ctx.CMB_F, ctx.CMB_NCTX = head2_.CMB_ROWS, head2_.CMB_F, head2_.CMB_NCTX
    _setup_workers(ctx, a, ctx.S, RUN, ctx.RUN_UPDATES)
    first = ctx.first
    ctx.obs = np.concatenate([f[0] for f in first])
    ctx.teach = np.concatenate([f[1] for f in first])
    ctx.hand, ctx.rjl, ctx.rjc = None, np.zeros(len(ctx.obs), np.int8), None
    ctx.legs_x = legs_cat([(f[4], f[0]) for f in first], ctx.LEGS_D)
    ctx.w24_np = None
    ctx.N, ctx.H = len(ctx.obs), a.hidden
    ctx.IF_MAPS = sorted(set(ctx.w_map))
    ctx.IF_PM = np.concatenate([np.full(len(f[0]), ctx.IF_MAPS.index(ctx.w_map[w]), np.int64) for w, f in enumerate(first)])
    ctx.IF_OK = np.zeros((len(ctx.IF_MAPS), len(getattr(E_, "INTENTS", ()))), bool)
    for w, f in enumerate(first):
        for k_ in (f[5] if len(f) > 5 else ()):
            ctx.IF_OK[ctx.IF_MAPS.index(ctx.w_map[w]), int(k_)] = True
    ctx.TGT_OK = np.concatenate([np.repeat((np.asarray(f[6], bool) if (len(f) > 6 and f[6] is not None)
                                            else np.ones(len(getattr(E_, "INTENTS", ())), bool))[None], len(f[0]), 0) for f in first])
    _inspect_ck0(ctx)
    _setup_aux(ctx, a, E_)
    _setup_brain_and_legs(ctx, a, ctx.S, E_)
