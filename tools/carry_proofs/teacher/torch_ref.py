"""Proof 6a, the reference's half: the first repository's own torch network as its trainer builds it (3.0c's code, 47f2017), in a process
of its own (its module names clash with this repository's), with the lines of every module of its sim/ executed recorded.

The trainer's network lives inside its main() (sim/train_duel_rnn.py): class Policy and its helpers are closures over names main()
computes. They cannot be imported, and main() cannot be run up to them without starting its simulator workers (line 2562, before
them). So the reference is built from main()'s own source:
  1. 3.0c's command: the environment its train.cmd sets (its `set` lines in order, aim2_env.cmd where it is called, the `if ""==""`
     defaults; a path given as %ROOT% points into the reference tree) and its arguments (the python line; %LEARN% as the cmd's default,
     %RF_START% etc. as the cmd's defaults). main()'s own argument parser (lines 1434-2322, exec'd) parses them: `a`.
  2. The simulator module the command names (--env duel_env_ffa30c) imported with that environment: E_.
  3. The names the closures read, each computed here by main()'s own lines (quoted beside each, with its line) from a, E_ and the save
     (main() reads the run's policy.pt on --resume: here the save given).
  4. The closures' source, main()'s lines exec'd as they are (dedented) in a namespace holding those names: wkey_add (2446-2448),
     fkey_add (2471-2473), mid30_off (3163-3170), head_logits and class Policy (3237-3562), ord_lg, draw, JumpCat (3577-3602), KS_CODE,
     ks_lp, ks_has, KeyCat (3604-3628), cat_of, dists, jump_only, legs_fwd, legs_lp, load_net (3641-3707); UGM made as line 3855 makes it.
  5. The network made as line 3910 (Policy()), its weights by load_net (line 4135) and then by load_state_dict(strict=True), its
     attributes set as lines 4121-4131, 4138 and the rollout's 7544-7561 set them at the save (the save's own values: the rule fade's g,
     TURN_MID_G as its live file held it).
Then the batch (teacher/proof/torch_batch.py) is driven through teacher/proof/torch_drive.py, outputs and gradients written.

    python teacher/proof/torch_ref.py --ref <ref_src> --cmd <first repository's docs/runs/3.0/3.0c> --save <policy_end_30c.pt>
        --batch <batch.npz> --out <ref_out.npz> --consts <consts.json> --cov <coverage.json> [--device cpu|cuda]"""
import argparse
import importlib.util
import json
import os
import re
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

SEGMENTS = [(2446, 2448), (2471, 2473), (3163, 3170), (3237, 3562), (3577, 3602), (3604, 3628), (3641, 3707)]
CMD_DEFAULTS = {"LEARN": "--overlap 1 --learn-nosync 1", "RF_START": "18411.038983547685", "CTL_START": "19593.9",
                "WV_START": "19593.9", "H2_START": "-1"}


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def cmd_env(cmd_dir, ref):
    """3.0c's train.cmd: its environment (in order, with aim2_env.cmd where called) and its python line's arguments"""
    env, args = {}, None

    def sub(v):
        v = v.replace("%ROOT%", ref).replace("%~dp0", cmd_dir + os.sep)
        for k, d in CMD_DEFAULTS.items():
            v = v.replace("%" + k + "%", env.get(k, d))
        return v

    def lines(path):
        for ln in open(path, encoding="utf-8", errors="replace"):
            yield ln.rstrip("\r\n")
    def walk(path):
        nonlocal args
        for ln in lines(path):
            s = ln.strip()
            m = re.match(r'^if "%(\w+)%"=="" set (\w+)=(.*)$', s)
            if m:
                if m.group(1) not in env:
                    env[m.group(2)] = sub(m.group(3))
                continue
            m = re.match(r"^set (\w+)=(.*)$", s)
            if m:
                env[m.group(1)] = sub(m.group(2))
                continue
            if s.lower().startswith("call ") and "aim2_env.cmd" in s:
                walk(os.path.join(cmd_dir, "aim2_env.cmd"))
                continue
            if "train_duel_rnn.py" in s and s.startswith("start "):
                tail = s.split("train_duel_rnn.py", 1)[1].split(">>")[0]
                args = sub(tail).split()
    walk(os.path.join(cmd_dir, "train.cmd"))
    return env, args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--consts", default=None)
    ap.add_argument("--cov", default=None)
    ap.add_argument("--device", default="cpu")
    A = ap.parse_args()
    C = _mod("replay_common", os.path.join(REPO, "tests", "replay", "common.py"))
    if A.device == "cpu":
        C.pin()
    ref = os.path.abspath(A.ref)
    env, argv = cmd_env(os.path.abspath(A.cmd), ref)
    for k, v in env.items():
        if v == "":
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    os.environ["QLBOT_ROOT"] = ref
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import glob
    cov = None
    if A.cov:
        cov = C.Coverage(glob.glob(os.path.join(ref, "sim", "*.py")))
        cov.start()
    sys.path.insert(0, os.path.join(ref, "sim"))
    import argparse as argparse_
    import importlib
    import numpy as np
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)                                  # (both processes alike: one thread, the same sums' order)
    src = open(os.path.join(ref, "sim", "train_duel_rnn.py"), encoding="utf-8").read().splitlines()
    # 1. main()'s argument parser on 3.0c's arguments
    ns = dict(argparse=argparse_, os=os, sys=sys, json=json, np=np)
    sys_argv0 = sys.argv
    sys.argv = ["train_duel_rnn.py"] + argv
    exec(compile(textwrap.dedent("\n".join(src[1433:2322])), "train_duel_rnn.py:main:args", "exec"), ns)
    sys.argv = sys_argv0
    a = ns["a"]
    import train_duel_rnn as TDR                              # (module level: BRAIN_PFX, gru_seq; nothing of main() runs)
    E_ = importlib.import_module(a.env)                       # 2376
    ck0_ = torch.load(A.save, weights_only=False, map_location="cpu")
    dev = torch.device(A.device)
    G = dict(np=np, torch=torch, nn=nn, os=os, sys=sys, E_=E_, a=a, dev=dev, BRAIN_PFX=TDR.BRAIN_PFX)
    # 3. the names, as main() computes them
    ACTION_DIMS, OBS_DIM = E_.ACTION_DIMS, E_.OBS_DIM                                       # 2377
    V_HEAD = 2                                                                               # 2379
    JE = bool(getattr(E_, "JE_ON", False))                                                   # 2380
    KS_ON = bool(a.key_sets)                                                                 # 2381
    KS_HEADS = tuple(getattr(E_, "KEY_SET_OUTS", ()))                                        # 2382
    I_HEAD = getattr(E_, "INTENT_HEAD", len(ACTION_DIMS) - 1)                                # 2386
    L_HEAD, L_TAKES = (E_.LEGS_HEAD, tuple(E_.LEGS_TAKES)) if len(ACTION_DIMS) > getattr(E_, "LEGS_HEAD", 99) else (-1, ())   # 2387
    W_HEAD = E_.WAY_HEAD if len(ACTION_DIMS) > getattr(E_, "WAY_HEAD", 99) else -1          # 2392
    LEGS_IN = bool(getattr(E_, "LEGS_IN", False))                                            # 2404
    z_ = np.load(TDR_teacher(a, ref))                                                        # 2414-2418
    LEGS_D = int(z_["w0"].shape[1])
    LEGS_DIMS, LEGS_KEYS = (3, 3, 2, 9), (True, True, True, False)                           # 2428-2429
    HAND_HEAD = 6                                                                            # 2443
    HAND_O, HAND_D = sum(ACTION_DIMS[:HAND_HEAD]), ACTION_DIMS[HAND_HEAD]                    # 2444
    FIRE_O = sum(ACTION_DIMS[:5])                                                            # 2450
    import head2 as head2_
    H = a.hidden                                                                             # 2603
    CELL_DIM = 16                                                                            # 2605
    HAS_CELLS = getattr(E_, "CELL_COLS", None) is not None                                   # 2606
    ATT = ck0_.get("attn")                                                                   # 2652
    SLOW_CK, HEAD_CK, UNI_CK = ck0_.get("slow"), ck0_.get("head"), ck0_.get("legs_unify")    # 2653-2655
    AUX_SAVE = dict(aux_heads=ck0_.get("aux_heads")) if any(k_.startswith("aux.") for k_ in ck0_["model"]) else {}   # 2656-2657
    AUX_CK = tuple(h_ for h_ in ("target", "strength", "first", "near") if "aux.{}.weight".format(h_) in ck0_["model"])   # 2658
    TRK_CK = ck0_.get("track") if any(k_.startswith("track.") for k_ in ck0_["model"]) else None      # 2659
    BEL_CK = ck0_.get("belief") if any(k_.startswith("belief.") for k_ in ck0_["model"]) else None    # 2660
    TRZ_CK = ck0_.get("track_z") if any(k_.startswith("trackz.") for k_ in ck0_["model"]) else None   # 2661
    BTOK_CK = ck0_.get("btoken") if any(k_.startswith("attn.btok_") for k_ in ck0_["model"]) else None   # 2662
    AH_CK = ck0_.get("ahead") if any(k_.startswith("ahead.") for k_ in ck0_["model"]) else None       # 2663
    PASS_CK = ck0_.get("passodds") if any(k_.startswith("passr.") for k_ in ck0_["model"]) else None  # 2664
    CTL_CK = ck0_.get("control") if any(k_.startswith("control.") for k_ in ck0_["model"]) else None  # 2665
    FOD_CK = ck0_.get("fightodds") if any(k_.startswith("fight.") for k_ in ck0_["model"]) else None  # 2666
    SPR_CK = ck0_.get("spaceread") if any(k_.startswith("space.") for k_ in ck0_["model"]) else None  # 2667
    RF_CK = ck0_.get("rule_fade")                                                            # 2670
    INPUTS_CK = ck0_.get("inputs")                                                           # 2671
    INPUT_NAMES_CK = ck0_.get("input_names")                                                 # 2672
    H2_CK = ck0_.get("head2") if any(k_.startswith("head2.") for k_ in ck0_["model"]) else None      # 2673
    W24_CK = ck0_.get("w24")                                                                 # 2647
    if ATT is not None and a.attn_mem_query and not ATT.get("mem"):                          # 2686-2687
        ATT = dict(ATT, mem=H)
    ATT_MEM = bool(ATT is not None and ATT.get("mem"))                                       # 2688
    import attn as attn_                                                                     # 2694
    SLOW = SLOW_CK                                                                           # 2697 (no --slow-mem: None)
    LONG = a.long_gamma > 0                                                                  # 2709
    AUX_W = float(a.aux)                                                                     # 2710
    AUX = AUX_W > 0 or bool(AUX_SAVE)                                                        # 2711
    AUX_HEADS = tuple(x_ for x_ in a.aux_heads.split(",") if x_)                             # 2712
    AUX_Q = tuple(h_ for h_ in ("target", "strength", "first", "near") if AUX_W > 0 and h_ in AUX_HEADS)   # 2714
    AUX_NEW = tuple(h_ for h_ in ("target", "strength", "first", "near") if h_ in AUX_Q or h_ in AUX_CK)   # 2715
    AUX_NN = dict(target=len(getattr(E_, "INTENTS", ())), strength=4 + len(E_.WEAPONS), first=6,
                  near=2 * len(getattr(E_, "INTENTS", ())))                                  # 2716-2717
    import track as track_                                                                   # 2789
    TRK_PARTS = track_.parse_weights(a.track_parts)                                          # 2790
    import belief as belief_                                                                 # 2793
    BEL_L = BEL_CK                                                                           # 2794
    BEL = BEL_L is not None                                                                  # 2797
    TRK_L = TRK_CK if TRK_CK is not None else track_.layout(weights=TRK_PARTS)               # 2815
    TRK = TRK_L is not None                                                                  # 2816
    if TRK:
        TRK_L = dict(TRK_L, weights=TRK_PARTS)                                               # 2819
    if BEL:
        TRK_L = dict(TRK_L, src="belief", inp=int(BEL_L["hid"]))                             # 2821
    TRK_IN = int(BEL_L["hid"]) if BEL else H                                                 # 2824
    import track_z as trz_                                                                   # 2827
    TRZ_PARTS = trz_.parse_weights(a.track_z) if a.track_z else None                         # 2829
    TRZ_L = TRZ_CK                                                                           # 2830
    TRZ = TRZ_L is not None                                                                  # 2832
    if TRZ and TRZ_PARTS is None:
        TRZ_PARTS = dict(TRZ_L["weights"])
    if TRZ:
        TRZ_L = dict(TRZ_L, weights=TRZ_PARTS)                                               # 2837
    import btoken as btoken_                                                                 # 2840
    import ahead as ahead_
    import passodds as passodds_
    import control as control_
    import fightodds as fightodds_
    import spaceread as spaceread_
    BTOK_L = BTOK_CK                                                                         # 2846
    if BTOK_L is not None:
        ATT = dict(ATT, btok=int(BTOK_L["dim"]))                                             # 2853
    import rule_fade as rfade_                                                               # 2862
    RF_L = RF_CK                                                                             # 2863
    RF_READ = bool(getattr(E_, "BRAIN_READ", False))                                         # 2864
    RF = RF_L is not None                                                                    # 2868
    if RF:
        RF_L = dict(RF_L, readers=RF_READ, blind=bool(getattr(E_, "BLIND_BRAIN", False)))   # 2872
        RF_G = [float(a.rule_fade_g) if a.rule_fade_g >= 0 else float(RF_L.get("g", 0.0))]   # 2873
    SF_COLS = [int(c_) for c_ in ((RF_L or {}).get("more") or {}).get("cols", ())] if RF else []   # 2883
    SF = bool(SF_COLS)                                                                       # 2884
    SF_G = [float(((RF_L or {}).get("more") or {}).get("g", 0.0)) if SF else 0.0]            # 2885
    CLEAN_COLS = [int(c_) for c_ in ((RF_L or {}).get("clean") or {}).get("cols", ())] if RF else []   # 2888
    if not CLEAN_COLS and a.clean_fade >= 0 and RF and INPUT_NAMES_CK:                       # 2889-2892
        CLEAN_COLS = [i_ for i_, (g_, n_) in enumerate(INPUT_NAMES_CK)
                      if g_ in ("b2 holds", "b22b fight")
                      or (g_ == "v02 position" and (str(n_).startswith("pros in this cell:") or str(n_) == "this cell has numbers"))]
    CF = bool(CLEAN_COLS)                                                                    # 2893
    CF_G = [float(a.clean_fade) if a.clean_fade >= 0 else (float(((RF_L or {}).get("clean") or {}).get("g", 0.0)) if CF else 0.0)]   # 2894
    BF_ON = bool(a.brain_fade)                                                               # 2897
    if BF_ON and BEL and not (BEL_L.get("fade") or {}).get("cols"):
        BEL_L = dict(BEL_L, fade=belief_.fade_layout(RF_L["cols"], 0.0))                     # 2901
    AH_PARTS = ahead_.parse_weights(a.ahead) if a.ahead else None                            # 2911
    AH_L = AH_CK                                                                             # 2912
    AH = AH_L is not None                                                                    # 2917
    if AH and AH_PARTS is None:
        AH_PARTS = dict(AH_L["weights"])
    if AH:
        AH_L = dict(AH_L, weights=AH_PARTS)                                                  # 2923
    PASS_L = PASS_CK                                                                         # 2928
    PASS = PASS_L is not None                                                                # 2932
    if CTL_CK is not None and int(CTL_CK.get("version", 1)) != 2:                            # 2941
        CTL_CK = None
    CTL_L = CTL_CK                                                                           # 2943
    CTL = CTL_L is not None                                                                  # 2949
    FOD_L = FOD_CK                                                                           # 2958
    FOD = FOD_L is not None                                                                  # 2964
    SPR_L = SPR_CK                                                                           # 2978
    SPR = SPR_L is not None                                                                  # 2982
    HEADL = HEAD_CK                                                                          # 3052
    head_ = None
    H2L = H2_CK                                                                              # 3072
    H2 = H2L is not None                                                                     # 3080
    if H2 and a.head2_ctrl_src:
        H2L = dict(H2L, ctrl_src=a.head2_ctrl_src)                                           # 3096
    import legs_unify as LU_                                                                 # 3109
    NO_LEGS_BRANCH = bool(a.no_legs_branch)                                                  # 3110
    POL_LEGS_IN = LEGS_IN and not NO_LEGS_BRANCH                                             # 3111
    UNI = None if NO_LEGS_BRANCH else LU_.as_layout(UNI_CK)                                  # 3114
    if not NO_LEGS_BRANCH and (UNI is not None or a.legs_feat or a.legs_guide or a.legs_gate or a.legs_residual):   # 3115-3131
        import movement_env as M_
        UNI = LU_.layout(ACTION_DIMS, E_.TURN, M_.TURN_BINS, (UNI or {}).get("feat", 0) or a.legs_feat,
                         (UNI or {}).get("guide", 0) or a.legs_guide, gate=(UNI or {}).get("gate", 0) or a.legs_gate,
                         residual=(UNI or {}).get("residual", 0) or a.legs_residual, mem=H)
        if getattr(E_, "MOUSE_DENSE", False) and a.turn_mid30:
            UNI["M"][3] = LU_.mid30_turn_map(np.asarray(LU_.layout(list(ACTION_DIMS[:3]) + [23, 15] + list(ACTION_DIMS[5:]), E_.TURN_23,
                                                                    M_.TURN_BINS, 0, 1)["M"][3], np.float32)).tolist()
        elif getattr(E_, "MOUSE_DENSE", False):
            UNI["M"][3] = LU_.exact_22e_turn_map(E_.TURN, E_.TURN_23, M_.TURN_BINS).tolist()
        assert tuple(UNI["outs"]) == tuple(L_TAKES), (UNI["outs"], L_TAKES)
    UNI_FEAT, UNI_GUIDE = bool(UNI and UNI["feat"]), bool(UNI and UNI["guide"])              # 3132
    UNI_GATE, UNI_RES = bool(UNI and UNI.get("gate")), bool(UNI and UNI.get("residual"))     # 3133
    NO_SW = bool(a.no_switch)                                                                # 3134
    UGM = None                                                                               # 3144
    HD_I0 = sum(ACTION_DIMS[:I_HEAD])                                                        # 3147
    HD_W0 = sum(ACTION_DIMS[:W_HEAD]) if W_HEAD >= 0 else -1                                 # 3148
    _OFFS0 = np.concatenate([[0], np.cumsum(ACTION_DIMS)]).astype(int)                       # 3149
    MID_IDX = []                                                                             # 3150-3155
    if getattr(E_, "MOUSE_DENSE", False) and hasattr(E_, "TURN_23") and hasattr(E_, "PITCH_15"):
        _t23s = set(float(x_) for x_ in E_.TURN_23)
        _p15s = set(float(x_) for x_ in E_.PITCH_15)
        MID_IDX = ([int(_OFFS0[3]) + j_ for j_, v_ in enumerate(E_.TURN) if float(v_) not in _t23s] +
                   [int(_OFFS0[4]) + j_ for j_, v_ in enumerate(E_.PITCH) if float(v_) not in _p15s])
    MID30 = bool(a.turn_mid30)                                                               # 3156
    if MID30:
        MID_IDX = []                                                                         # 3159
    MID_IDX_T = torch.tensor(MID_IDX, dtype=torch.long, device=dev) if MID_IDX else None    # 3160
    ZOOM_MASK = bool(a.zoom_mask)                                                            # 3171
    ZM_O = int(_OFFS0[8])                                                                    # 3175
    RDR_ON = bool(getattr(E_, "RDRILL", False))                                              # 3182
    NR_ON = bool(a.near23)                                                                   # 3183
    VP_ON = bool(a.value_parts)                                                              # 3186
    H2_CP_ON = VP_ON and H2 and a.h2_cpay >= 0.0                                             # 3187
    VWM_ON = bool(VP_ON and a.wpn_med_w > 0 and a.vwm)                                       # 3188
    NR_L = None                                                                              # 3192
    VIA_ON = bool(a.via24)                                                                   # 3199
    VIA_L = None                                                                             # 3200
    W24_ON = bool(a.w24 or (W24_CK is not None))                                             # 3208
    W24_MOTOR = bool(W24_ON and (a.w24_motor or (W24_CK or {}).get("motor")))                # 3209
    W24_N = int((W24_CK or {}).get("n", getattr(E_, "N_W24", 20)))                           # 3211
    RCE_ON = RDR_ON and bool(getattr(E_, "RACE", False))                                     # 3221
    RCB_ON = RCE_ON and bool(getattr(E_, "RACE_B", False))                                   # 3229
    MOVE25_ON = bool(int(getattr(a, "move25", 0)))                                           # 3230
    ORDER = ck0_.get("ordered")                                                              # 3566 (the file's; none and no --ordered-heads)
    ORDER = [tuple(int(v_) for v_ in p_) for p_ in ORDER] if ORDER else None                 # 3570
    OFFS = np.concatenate([[0], np.cumsum(ACTION_DIMS)]).astype(int)                         # 3571
    names = dict(ACTION_DIMS=ACTION_DIMS, OBS_DIM=OBS_DIM, V_HEAD=V_HEAD, JE=JE, KS_ON=KS_ON, KS_HEADS=KS_HEADS, I_HEAD=I_HEAD,
                 LEGS_D=LEGS_D, LEGS_DIMS=LEGS_DIMS, LEGS_KEYS=LEGS_KEYS, HAND_O=HAND_O, HAND_D=HAND_D, FIRE_O=FIRE_O, H=H, CELL_DIM=CELL_DIM,
                 HAS_CELLS=HAS_CELLS, ATT=ATT, ATT_MEM=ATT_MEM, SLOW=SLOW, LONG=LONG, AUX=AUX, AUX_NEW=AUX_NEW, AUX_NN=AUX_NN,
                 BEL=BEL, BEL_L=BEL_L, TRK=TRK, TRK_L=TRK_L, TRK_IN=TRK_IN, TRZ=TRZ, TRZ_L=TRZ_L, RF=RF, RF_L=RF_L, SF=SF, SF_COLS=SF_COLS,
                 CF=CF, CLEAN_COLS=CLEAN_COLS, AH=AH, AH_L=AH_L, PASS=PASS, PASS_L=PASS_L, CTL=CTL, CTL_L=CTL_L, FOD=FOD, FOD_L=FOD_L,
                 SPR=SPR, SPR_L=SPR_L, HEADL=HEADL, H2=H2, H2L=H2L, POL_LEGS_IN=POL_LEGS_IN, UNI=UNI, NO_SW=NO_SW, HD_I0=HD_I0, HD_W0=HD_W0,
                 MID30=MID30, MID30_CACHE={}, MID_IDX_T=MID_IDX_T, ZOOM_MASK=ZOOM_MASK, ZM_O=ZM_O, RDR_ON=RDR_ON, NR_ON=NR_ON, VP_ON=VP_ON,
                 H2_CP_ON=H2_CP_ON, VWM_ON=VWM_ON, NR_L=NR_L, VIA_ON=VIA_ON, VIA_L=VIA_L, W24_ON=W24_ON, W24_MOTOR=W24_MOTOR, W24_N=W24_N,
                 RCB_ON=RCB_ON, MOVE25_ON=MOVE25_ON, ORDER=ORDER, OFFS=OFFS, INPUTS_CK=INPUTS_CK, NRH_=None,
                 attn_=attn_, LU_=LU_, head2_=head2_, belief_=belief_, track_=track_, trz_=trz_, ahead_=ahead_, control_=control_,
                 passodds_=passodds_, fightodds_=fightodds_, spaceread_=spaceread_, head_=head_, slowmem_=None, near23_=None, via24_=None)
    G.update(names)
    if UNI_GUIDE or UNI_GATE:                                                                # 3854-3855
        G["UGM"] = LU_.GuideMaps(UNI, dev)
    else:
        G["UGM"] = None
    # 4. the closures, main()'s lines as they are
    code = "\n".join(textwrap.dedent("\n".join(src[a0 - 1:b0])) + "\n" for a0, b0 in SEGMENTS)
    exec(compile(code, "train_duel_rnn.py:main:closures", "exec"), G)
    # 5. the network
    pol = G["Policy"]().to(dev)                                                              # 3910
    G["load_net"](pol, {k: v.to(dev) for k, v in ck0_["model"].items()})                    # 4135
    pol.load_state_dict(ck0_["model"], strict=True)
    pol.legs_g, pol.door_g = 1.0, 1.0                                                        # 4121 (no --meld-body: [1.0])
    pol.legs_yaw_g = min(1.0, max(0.0, float(a.legs_yaw)))                                   # 4122
    pol.legs_yaw_gate = min(1.0, max(0.0, float(a.legs_yaw_gate)))                           # 4123
    pol.legs_look_fade = min(1.0, max(0.0, float(a.legs_look_fade)))                         # 4124
    pol._use_mid_g = True                                                                    # 4125
    pol.legs_smooth_m = min(1.0, max(0.0, float(a.legs_smooth_m)))                           # 4127
    pol.mid_bias_level = min(1.0, max(0.0, float(a.mid_bias_level)))                         # 4128
    pol.unmap_fade = min(1.0, max(0.0, float(a.unmap_fade)))                                 # 4129
    pol.legs_pos_yaw = min(1.0, max(0.0, float(a.legs_pos_yaw)))                             # 4130
    pol.legs_soft_floor = min(1.0, max(0.0, float(a.legs_soft_floor)))                       # 4131
    live_ = (ck0_.get("live") or {}).get("trainer") or {}
    pol.turn_mid_g = min(1.0, max(0.0, float(live_.get("TURN_MID_G", dict(ck0_["turn_mid30"]).get("g", 0.0)))))   # 7266 / 4138: the live file's
    pol.rfg = float(RF_L.get("g", 0.0))                                                      # 7544: RF_G at the save (the save's rule_fade g)
    if SF:
        pol.rfg2 = SF_G[0]                                                                   # 7548
    if CF:
        pol.rfg3 = CF_G[0]                                                                   # 7551
    pol.attn.bgate = float(BTOK_L.get("gate", 0.0))                                          # 7499: BTOK_G at the save (the save's btoken gate)
    G["BTOK_G_AT_SAVE"] = pol.attn.bgate
    pol.eval()
    import win_value as win_value_
    wvL = ck0_["win_value"]["layout"]
    wv = win_value_.make_module(wvL).to(dev)
    wv.load_state_dict(ck0_["win_value"]["model"], strict=True)
    # the batch
    D = _mod("torch_drive", os.path.join(HERE, "torch_drive.py"))
    B = dict(np.load(A.batch))

    class M:
        pass
    for k in ("dists", "legs_fwd", "legs_lp", "load_net", "KS_CODE"):
        setattr(M, k, G[k])
    import fightnet as fightnet_
    M.head2_, M.belief_, M.H2L, M.BEL_L, M.HD_I0, M.fightnet_ = head2_, belief_, H2L, BEL_L, HD_I0, fightnet_
    M.gru_seq, M.gru_layout = TDR.gru_seq, TDR.gru_layout
    res, grads = D.run(M, pol, wv, B, grad=True)
    if cov is not None:
        cov.stop()
        json.dump(cov.result(), open(A.cov, "w"))
    np.savez(A.out, **{"o_" + k: v for k, v in res.items()}, **{"g_" + k: v for k, v in grads.items()})
    if A.consts:
        def js(v):
            if isinstance(v, torch.Tensor):
                return v.tolist()
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v)
            if isinstance(v, tuple):
                return [js(x) for x in v]
            if isinstance(v, list):
                return [js(x) for x in v]
            if isinstance(v, dict):
                return {str(k): js(x) for k, x in v.items()}
            if hasattr(v, "__name__") and not isinstance(v, (str, bool, int, float)):
                return "<module {}>".format(v.__name__)
            return v
        attrs = {k: js(getattr(pol, k)) for k in ("legs_g", "door_g", "legs_yaw_g", "legs_yaw_gate", "legs_look_fade", "_use_mid_g", "turn_mid_g",
                                                  "legs_smooth_m", "mid_bias_level", "unmap_fade", "legs_pos_yaw", "legs_soft_floor", "rfg")}
        attrs["attn.bgate"] = float(pol.attn.bgate)
        json.dump(dict(names={k: js(v) for k, v in names.items()}, attrs=attrs, argv=argv,
                       ugm=None if G["UGM"] is None else "GuideMaps", n_params=sum(p.numel() for p in pol.parameters())),
                  open(A.consts, "w"), indent=1, default=str)
    print("reference: {} rows, {} parameters with a gradient".format(len(B["x"]), len(grads)), flush=True)


def TDR_teacher(a, ref):
    """main()'s _teacher_npz(a.teacher) (2406-2411): the movement network's npz (3.0c: an absolute path under the root)"""
    t_ = a.teacher
    if t_.endswith(".npz"):
        return t_ if (os.path.isabs(t_) or os.path.exists(t_)) else os.path.join(os.environ.get("QLBOT_ROOT") or ref, "data", "sim_runs", t_)
    return os.path.join(os.environ.get("QLBOT_ROOT") or ref, "data", "sim_runs", t_, "policy.npz")


if __name__ == "__main__":
    main()
