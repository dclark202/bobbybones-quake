"""The trainer's start, first part (setup_layout): the settings and the run file, the game module, the workers and
their shared memory, the start save's layouts and what it must hold, the aux and brain layouts, the masks of which outputs count
(head_masks). Writes ctx."""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

from runtime.shm_pool import ShmArraySpec, ShmPool
from teacher import ahead as ahead_
from teacher import attn as attn_
from teacher import legs_unify as LU_
from teacher import torch_policy as TP
from teacher import track as track_
from teacher import track_z as trz_
from game import zonemap as zonemap_                         # (the game's own: one module, game/zonemap.py)
from teacher.train import aux_labels30 as AL_
from teacher.train import settings30
from teacher.train.ctx30 import require
from teacher.train.save30 import check_config as TP_check_config
from teacher.train.worker30 import worker


def TP_input_list(ck_, path_, E_):
    """(3.0d) Verify save input list matches the game's input list by name."""
    from teacher.train import save30 as save30_
    _, lst_ = save30_.statement_of(ck_, path_)
    if lst_ != E_.INPUT_LIST["name"]:
        raise SystemExit("{} reads input list {}; the run's game gives list {}".format(path_, lst_, E_.INPUT_LIST["name"]))


def head_masks(ctx, dc, lv, lo, act=None, ent=False):
    """Per output, the mask of the frames where his choice counts (in the log-probability; ent=True: in the entropy bonus), None for
    every frame. The key outputs count on the frames his hand read them (dc; the vertical key's log-probability is its own JumpCat's,
    every frame, its entropy on dc); his target on the frames a choice was live (lv); the legs switch and the way outputs never (3.0d
    plays neither: they stay in the network's shape and are never scored); the outputs his movement network takes over (L_TAKES) not on
    the frames it moved him (lo); in the entropy, an output
    of a key set not where the whole set was open (its width bonus)."""
    out = []
    for j in range(len(ctx.ACTION_DIMS)):
        if j in (ctx.L_HEAD, ctx.W_HEAD):
            out.append(torch.zeros_like(lv))
            continue
        m = dc if j in ctx.KEY_HEADS else (lv if j == ctx.I_HEAD else None)
        if j == ctx.V_HEAD and not ent:
            m = None
        if j in ctx.L_TAKES:
            m = (1.0 - lo) if m is None else m * (1.0 - lo)
        if ent and j in ctx.KS_HEADS:
            fr_ = (act[..., j] != TP.KS_CODE + (1 << ctx.ACTION_DIMS[j]) - 1).to(dc.dtype)
            m = fr_ if m is None else m * fr_
        out.append(m)
    return out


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
    else:                                                    # (3.0g G1b: one thread on the CPU: torch's elementwise kernels split a batch
        torch.set_num_threads(1)                             # among threads, and a row's sigmoid in a chunk's tail is worked out apart, its
        #                                                      last bit by its place in the batch (measured 2026-12-13, W-190: the GRU's
        #                                                      gates on 6 threads); a copy of a match would not play as its source)
    out = os.path.normpath(os.path.join(ctx.ROOT, a.runs_dir, RUN["run"]["name"]))
    ctx.out = out
    cj_ = os.path.join(out, "checks.json")
    if not os.path.isfile(cj_) or not os.path.isfile(json.load(open(cj_, encoding="utf-8")).get("control", "")):
        raise SystemExit("{}: no checks.json naming a control that exists (the run file's [checks]; start30.py writes it)".format(out))
    sv_ = os.path.join(out, "policy.pt")                    # (the clock is the saved network's: settings30.run_clock)
    sv_ru_ = torch.load(sv_, weights_only=False, map_location="cpu").get("run_updates") if os.path.isfile(sv_) else None
    try:
        ctx.RU0, note_ = settings30.run_clock(settings30.run_updates_done(out), sv_ru_)
    except ValueError as e_:
        raise SystemExit("NOT STARTED: {}: {}".format(out, e_))
    if note_:
        print(note_, flush=True)
    print("the run's own clock: run-update {} at this process's first rollout ({} updates of the run completed before it; the run's length "
          "{}); in force there: {}".format(ctx.RU0, ctx.RU0, RUN_UPDATES, ", ".join("{} = {!r}".format(k_, v_) for k_, v_ in
                                                                           settings30.schedules_at(RUN, ctx.RU0).items()) or "no schedule"), flush=True)
    os.makedirs(os.path.join(out, "snapshots"), exist_ok=True)
    maps = a.map.split(",")
    w_group = [groups[w % len(groups)] for w in range(a.workers)]
    w_match = [max(2, (2 * a.matches // g_) // 2 * 2) for g_ in w_group]
    w_map = [maps[w % len(maps)] for w in range(a.workers)]
    ctx.w_group, ctx.w_match, ctx.w_map = w_group, w_match, w_map
    pipes, procs = [], []
    mpc = mp.get_context("spawn")                            # (a fresh process on every system: Linux's fork is unsafe once CUDA is in use)
    for w in range(len(w_map)):
        p_main, p_work = mpc.Pipe()
        proc = mpc.Process(target=worker, args=(p_work, w_map[w], w_match[w], 3000 + w), daemon=True)
        proc.start()
        pipes.append(p_main)
        procs.append(proc)
    ctx.pipes, ctx.procs = pipes, procs
    first = [p.recv() for p in pipes]
    ctx.first = first
    worker_specs = []
    for w, f in enumerate(first):
        n_w = len(f["obs"])
        if f["aux"] is None or f["legs_x"] is None or f["legs_x"].shape != (n_w, ctx.LEGS_D):
            raise SystemExit("NOT STARTED: worker {} ({}) gives no aux table or a movement input of shape {} (the movement "
                             "network reads {} a seat)".format(w, ctx.w_map[w], getattr(f["legs_x"], "shape", None), ctx.LEGS_D))
        worker_specs.append([
            ShmArraySpec("obs", f["obs"].shape, f["obs"].dtype),
            ShmArraySpec("wrows", f["wrows"].shape, f["wrows"].dtype),   # (3.0e, card 18: every seat's nine weapon rows,
            ShmArraySpec("waim", f["waim"].shape, f["waim"].dtype),     # and the aim points' raw numbers, W-128)
            ShmArraySpec("tabsent", f["tabsent"].shape, f["tabsent"].dtype),   # (3.0e, change 19: the targets that lead nowhere)
            ShmArraySpec("legs_x", (n_w, ctx.LEGS_D), np.float32),
            ShmArraySpec("rew", (n_w,), np.float32),
            ShmArraySpec("done", (n_w,), np.float32),
            ShmArraySpec("aux", f["aux"].shape, f["aux"].dtype),
            ShmArraySpec("truth", f["truth"].shape, f["truth"].dtype),   # (3.0g G3: the critic's truth, game/critic_truth.py)
        ] + [ShmArraySpec(k_, v_.shape, v_.dtype) for k_, v_ in (f.get("f30") or {}).items()])   # (3.0f, stage S5: worker30.F30_SHM)
    f30_ = [f.get("f30") is not None for f in first]
    if any(f30_) and not all(f30_):
        raise SystemExit("NOT STARTED: some workers' games make the side tables and some do not (SIDE_TABLES)")
    from teacher.train.worker30 import F30_SHM
    ctx.SHM_F30 = tuple(F30_SHM) if all(f30_) else ()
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
    ctx.NET_LAYOUTS = TP.layouts_of(ck0_)                    # (3.0f, F-04) the network's layouts: its own, from the save (Policy(layouts))
    ctx.MA_CK = (ck0_.get("move_aim"), TP.has_move_aim(ck0_["model"]))
    ctx.ATT = ck0_.get("attn")
    require(ck0_.get("head") is None and ck0_.get("slow") is None, "the save has a v0.4 head or slow halves: 3.0c's network has neither")
    ctx.UNI_CK = ck0_.get("legs_unify")
    ctx.AUX_SAVE = dict(aux_heads=ck0_.get("aux_heads")) if any(k_.startswith("aux.") for k_ in ck0_["model"]) else {}
    require(not any("aux.{}.weight".format(h_) in ck0_["model"] for h_ in ("target", "strength", "first")),
            "NOT STARTED: the save has the aux questions target, strength or first: 3.0c's network has none")
    ctx.AUX_CK = ("near",) if "aux.near.weight" in ck0_["model"] else ()
    ctx.TRK_CK = ck0_.get("track") if any(k_.startswith("track.") for k_ in ck0_["model"]) else None
    ctx.BEL_CK = ck0_.get("belief") if any(k_.startswith("belief.") for k_ in ck0_["model"]) else None
    ctx.TRZ_CK = ck0_.get("track_z") if any(k_.startswith("trackz.") for k_ in ck0_["model"]) else None
    ctx.BTOK_CK = ck0_.get("btoken") if any(k_.startswith("attn.btok_") for k_ in ck0_["model"]) else None
    ctx.AH_CK = ck0_.get("ahead") if any(k_.startswith("ahead.") for k_ in ck0_["model"]) else None
    ctx.CTL_CK = ck0_.get("control") if any(k_.startswith("control.") for k_ in ck0_["model"]) else None
    ctx.ORD_REF_CK = ck0_.get("order_ref")
    ctx.RF_CK = ck0_.get("rule_fade")
    ctx.INPUTS_CK = ck0_.get("inputs")
    ctx.INPUT_NAMES_CK = ck0_.get("input_names")
    ctx.H2_CK = ck0_.get("head2") if any(k_.startswith("head2.") for k_ in ck0_["model"]) else None
    ctx.WV_CK = ck0_.get("win_value")
    ctx.PLAN_OPT_CK = ck0_.get("plan_opt")
    ctx.FG_CK, ctx.TRK22_OPT_CK = ck0_.get("fight22"), ck0_.get("trk22_opt")
    gone_ = [k_ for k_ in ("map_sense", "appraise", "stay", "slow_opt", "out_opt", "out_stats", "out22", "ins", "known", "spawn",
                           "readouts24") if ck0_.get(k_) is not None]
    if gone_:                                                # (parts this trainer has not: not played, not learnt, not written back)
        print("the start save holds {} of parts this trainer does not have: left out of its saves".format(", ".join(gone_)), flush=True)


def _setup_aux(ctx, a, E_):
    if ctx.ATT is not None:
        assert ctx.ATT["obs_dim"] == ctx.OBS_DIM
        print("attention: " + attn_.describe(ctx.ATT), flush=True)
    ctx.AUX_W = float(a.aux)
    ctx.AUX_HEADS = tuple(x_ for x_ in a.aux_heads.split(",") if x_)
    assert all(x_ in ("place", "appear", "fight", "items", "near") for x_ in ctx.AUX_HEADS), a.aux_heads
    ctx.AUX_NEAR = ctx.AUX_W > 0 and "near" in ctx.AUX_HEADS  # (the nearby-target question: learnt when named)
    ctx.AUX_NEW = ("near",) if (ctx.AUX_NEAR or ctx.AUX_CK) else ()
    ctx.AUX_NN = dict(target=len(getattr(E_, "INTENTS", ())), near=2 * len(getattr(E_, "INTENTS", ())))
    ctx.AUX_COLS = getattr(E_, "AUX_COLS", None)
    assert ctx.AUX_COLS is not None, "the game names no aux columns (AUX_COLS)"
    ctx.AUX_IX = {k_: i_ for i_, k_ in enumerate(ctx.AUX_COLS)}
    ctx.aux = np.concatenate([f["aux"] for f in ctx.first])
    fr_ = [int(x_) for x_ in a.aux_frames.split(",")]
    ctx.AUX_FR = (min(fr_[0], a.steps), min(fr_[1], a.steps - a.steps // 4), min(fr_[2], a.steps - a.steps // 4))
    ctx.AUX_SAVE = dict(aux_heads=dict(place=3, appear=2, fight=4, items=2, place_units=1500.0, angle_degrees=90.0, damage_points=100.0,
                                       item_seconds=40.0, fight_classes=("neither", "frag", "fragged"), frames=ctx.AUX_FR, cols=tuple(ctx.AUX_COLS)))
    ctx.AUX_MI = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5], device=ctx.dev)
    if ctx.AUX_NEW:
        ctx.AUX_SAVE["aux_heads"].update({h_: ctx.AUX_NN[h_] for h_ in ctx.AUX_NEW})
    if ctx.AUX_NEAR:
        ctx.AUX_NW = max(1, min(int(a.aux_near_frames), a.steps - a.steps // 4))
        ctx.AUX_SAVE["aux_heads"].update(near_classes=tuple(E_.INTENTS), near_frames=ctx.AUX_NW)
    ctx.AUX_FRESH = float(a.aux_fresh)
    ctx.AUX_TW, ctx.AUX_TAILD, ctx.AUX_LIFE, ctx.AX2_ST = 0, None, None, {}
    assert 0.0 <= ctx.AUX_FRESH <= AL_.AUX_BEL_AGE
    ctx.AUX_TW = max(([ctx.AUX_FR[0]] if "appear" in ctx.AUX_HEADS else []) + ([ctx.AUX_FR[1], ctx.AUX_FR[2]] if "fight" in ctx.AUX_HEADS else [])
                     + ([ctx.AUX_NW] if ctx.AUX_NEAR else []) + [0])
    ctx.BEL_IX = np.array([E_.col("v02 believed", n_) for n_ in (
        "a place is believed", "believed place: forward", "believed place: left", "believed place: up", "how far he can have got since")], np.int64)
    ctx.BEL_SEEN = [0]
    bel_check(ctx, ctx.obs)


def _setup_brain_and_legs(ctx, a, S, E_):
    ctx.TRK_PARTS = track_.parse_weights(a.track_parts)
    absent_ = [n_ for n_, c_ in (("belief", ctx.BEL_CK), ("track", ctx.TRK_CK), ("track_z", ctx.TRZ_CK), ("btoken", ctx.BTOK_CK),
                                 ("rule_fade", ctx.RF_CK), ("ahead", ctx.AH_CK), ("control", ctx.CTL_CK), ("win_value", ctx.WV_CK)) if c_ is None]
    require(not absent_, "NOT STARTED: the save lacks {} (this trainer trains 3.0c's network, every part of it in the save; it makes "
            "none)".format(", ".join(absent_)))
    require(int(ctx.CTL_CK.get("version", 1)) == 2, "NOT STARTED: the save lacks the control readouts' layout version 2")
    ctx.BEL_L, ctx.BEL = ctx.BEL_CK, True                    # (the parts below are the save's; their flags say so)
    ctx.BK = int(ctx.BEL_L["every"])
    assert a.belief <= 0 or (int(a.belief) == int(ctx.BEL_L["hid"]) and int(a.belief_every) == ctx.BK)
    assert a.steps % ctx.BK == 0
    ctx.BEL_SAVE = {"belief": ctx.BEL_L}
    ctx.BEL_LR = float(a.belief_lr_scale)
    ctx.TRK_L = dict(ctx.TRK_CK, weights=ctx.TRK_PARTS, src="belief", inp=int(ctx.BEL_L["hid"]))
    ctx.TRK, ctx.TRK_ON = True, (a.track > 0)
    ctx.TRK_EVERY = ctx.BK
    ctx.TRK_SAVE = {"track": ctx.TRK_L}
    ctx.TRZ_PARTS = trz_.parse_weights(a.track_z)
    ctx.TRZ_L, ctx.TRZ = ctx.TRZ_CK, True
    if ctx.TRZ_PARTS is None:
        ctx.TRZ_PARTS = dict(ctx.TRZ_L["weights"])
    ctx.TRZ_ON = ctx.TRK_ON and bool(a.track_z)
    ctx.TRZ_L = dict(ctx.TRZ_L, weights=ctx.TRZ_PARTS)
    ctx.TRK_SAVE["track_z"] = ctx.TRZ_L
    ctx.TRZ_LR = float(a.track_lr_scale)
    ctx.BTOK_L, ctx.BTOK = ctx.BTOK_CK, True
    ctx.BTOK_ON = bool(a.btoken)
    ctx.ATT = dict(ctx.ATT, btok=int(ctx.BTOK_L["dim"]))
    ctx.BTOK_G = [float(ctx.BTOK_L.get("gate", 0.0)) if ctx.BTOK_ON else 0.0]
    ctx.RF_L = ctx.RF_CK
    ctx.RF, ctx.RF_ON = True, bool(a.rule_fade)
    ctx.RF_L = dict(ctx.RF_L, readers=True, blind=bool(getattr(E_, "BLIND_BRAIN", False)))
    ctx.RF_G = [float(ctx.RF_L.get("g", 0.0)) if ctx.RF_ON else 0.0]
    assert ctx.RF_ON and ctx.BTOK_ON
    ctx.AH_PARTS = ahead_.parse_weights(a.ahead)
    ctx.AH_L, ctx.AH = ctx.AH_CK, True
    if ctx.AH_PARTS is None:
        ctx.AH_PARTS = dict(ctx.AH_L["weights"])
    ctx.AH_ON = ctx.TRK_ON and bool(a.ahead)
    ctx.AH_LR = float(a.track_lr_scale)
    ctx.AH_L = dict(ctx.AH_L, weights=ctx.AH_PARTS)
    ctx.TRK_SAVE["ahead"] = ctx.AH_L
    ctx.CTL_L = ctx.CTL_CK
    ctx.CTL, ctx.CTL_ON = True, a.control > 0
    if ctx.ORD_REF_CK is not None:
        ctx.TRK_SAVE["order_ref"] = ctx.ORD_REF_CK
    ctx.TRK_SAVE["control"] = ctx.CTL_L
    ctx.BA_SEND = True
    cols_ = tuple(getattr(E_, "AUX_COLS", ()))
    ctx.TRK_IX = {k_: i_ for i_, k_ in enumerate(cols_)} if ctx.TRK_ON else None
    ctx.TRK_TC = [ctx.TRK_IX[c_] for c_ in track_.COLS] if ctx.TRK_ON else None
    ctx.TRZ_TC = [ctx.TRK_IX[c_] for c_ in trz_.COLS] if ctx.TRZ_ON else None
    ctx.TRZ_PRIOR = np.zeros((len(zonemap_.MAPS), trz_.MAX_Z))
    ctx.H2L, ctx.H2 = ctx.H2_CK, True
    assert ctx.H2L is not None
    if a.head2_ctrl_src:
        ctx.H2L = dict(ctx.H2L, ctrl_src=a.head2_ctrl_src)
    ctx.H2_SAVE = {"head2": ctx.H2L}
    ctx.H2_PG_ = [a.head2_pg]
    import movement_env as M_
    uc_ = LU_.as_layout(ctx.UNI_CK) or {}                   # (the save's: the door and the gate on, no guide, no residual; check_config)
    require(bool(uc_.get("feat")) and bool(uc_.get("gate")) and not uc_.get("guide") and not uc_.get("residual"),
            "NOT STARTED: the save lacks the legs' door and gate (legs_unify feat 1, gate 1, no guide, no residual)")
    UNI = LU_.layout(ctx.ACTION_DIMS, E_.TURN, M_.TURN_BINS, 1, 0, gate=1, residual=0, mem=ctx.H)
    UNI["M"][3] = LU_.mid30_turn_map(np.asarray(LU_.layout(list(ctx.ACTION_DIMS[:3]) + [23, 15] + list(ctx.ACTION_DIMS[5:]),
                                                           E_.TURN_23, M_.TURN_BINS, 0, 1)["M"][3], np.float32)).tolist()
    ctx.UNI = UNI                                            # (read by setup_net30's layout match)
    assert a.legs_learn > 0
    ctx.UNI_SAVE = {"legs_unify": UNI}
    ctx.UNI_PFX = ("legs_door.", "legs_gate.", "legs_motor.")
    ctx.UGM = None
    ctx.FADE = [0.0]
    ctx.HD_I0 = sum(ctx.ACTION_DIMS[:ctx.I_HEAD])
    ctx.OFFS = np.concatenate([[0], np.cumsum(ctx.ACTION_DIMS)]).astype(int)
    ctx.MID_IDX_T = None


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
    ctx.WKEY_MASK = bool(ctx.S.WEAPON_KEY_MASK)              # (3.0e, card 4) his weapon keys' mask: the settings file's value, his saves carry it
    ctx.ABSENT_ON = bool(ctx.S.ABSENT_TARGET_MASK)           # (3.0e, change 19) his mask of the targets that lead nowhere: the file's, his saves carry it
    assert int(E_.HOLD_INTENT) == TP.HOLD_I0 and int(E_.HOLD_SLOTS) == TP.HOLD_N
    print("3.0d: movement-and-aim part {}; holding places {}; aim dice memory {} ms at the start (scheduled: {}); item picker's fight pay "
          "h2_cpay {} at the start".format("ON (cost weight {})".format(a.move_aim_cost) if ctx.MA_ON else "off",
                                           "kept" if ctx.HOLD_T else "OUT", a.aim_dice_memory_ms,
                                           any(s_["name"] == "aim_dice_memory_ms" for s_ in RUN["schedules"]), a.h2_cpay), flush=True)
    print("3.0e: the targets that lead nowhere for him this round (ABSENT_TARGET_MASK): {}".format("OUT" if ctx.ABSENT_ON else "kept"),
          flush=True)
    ctx.KEY_HEADS, ctx.V_HEAD = (0, 1, 2, 6), 2
    ctx.KS_HEADS = tuple(getattr(E_, "KEY_SET_OUTS", ()))
    ctx.I_HEAD = getattr(E_, "INTENT_HEAD", len(ctx.ACTION_DIMS) - 1)
    ctx.L_HEAD, ctx.L_TAKES = E_.LEGS_HEAD, tuple(E_.LEGS_TAKES)
    ctx.W_HEAD = E_.WAY_HEAD
    z_ = np.load(_gset.repo(ctx.S.TEACHER))
    ctx.LEGS_SD = {"legs.0.weight": z_["w0"], "legs.0.bias": z_["b0"], "legs.2.weight": z_["w1"], "legs.2.bias": z_["b1"],
                   "legs.4.weight": z_["wp"], "legs.4.bias": z_["bp"]}
    ctx.LEGS_D, ctx.LEGS_SAID = int(z_["w0"].shape[1]), []
    ctx.FIRE_HEAD, ctx.HAND_HEAD = 5, 6
    ctx.HAND_O, ctx.HAND_D = sum(ctx.ACTION_DIMS[:6]), ctx.ACTION_DIMS[6]
    _setup_workers(ctx, a, ctx.S, RUN, ctx.RUN_UPDATES)
    first = ctx.first
    ctx.obs = np.concatenate([f["obs"] for f in first])
    ctx.wrows = np.concatenate([f["wrows"] for f in first])  # (3.0e, card 18: the weapon rows of the first frame,
    ctx.waim = np.concatenate([f["waim"] for f in first])    # and the aim points' raw numbers)
    ctx.tabsent = np.concatenate([f["tabsent"] for f in first])   # (3.0e, change 19: the targets that lead nowhere for each seat this round)
    ctx.f30 = ({k_: np.concatenate([f["f30"][k_] for f in first]) for k_ in ctx.SHM_F30} if ctx.SHM_F30 else None)   # (3.0f, stage S5)
    ctx.f30_map_has = np.concatenate([np.tile(f["f30_map_has"][None], (len(f["obs"]), 1)) for f in first])
    ctx.rjl = np.zeros(len(ctx.obs), np.int8)
    ctx.legs_x = np.concatenate([f["legs_x"] for f in first]).astype(np.float32)
    ctx.truth = np.concatenate([f["truth"] for f in first]).astype(np.float32)   # (3.0g G3: the critic's truth of the first frame)
    ctx.N, ctx.H = len(ctx.obs), a.hidden
    ctx.IF_MAPS = sorted(set(ctx.w_map))
    ctx.IF_PM = np.concatenate([np.full(len(f["obs"]), ctx.IF_MAPS.index(ctx.w_map[w]), np.int64) for w, f in enumerate(first)])
    ctx.IF_OK = np.zeros((len(ctx.IF_MAPS), len(getattr(E_, "INTENTS", ()))), bool)
    for w, f in enumerate(first):
        for k_ in f["route_items"]:
            ctx.IF_OK[ctx.IF_MAPS.index(ctx.w_map[w]), int(k_)] = True
    _inspect_ck0(ctx)
    _setup_aux(ctx, a, E_)
    _setup_brain_and_legs(ctx, a, ctx.S, E_)
