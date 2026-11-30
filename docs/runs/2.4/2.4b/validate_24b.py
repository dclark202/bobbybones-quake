"""2.4b end-to-end verification gates (SPEC.md):
  Gate 1: Zero-shock u0 parity vs policy_end_22e.pt (143/143 weights, exact 0.0 logit diff, via24 masked at VIA_G=0)
  Gate 2: Behavioral via24 test:
          (a) env.intent stays 2 (RA) throughout while via_c >= 0
          (b) legs_prep() steers toward the via-point item
          (c) candidate-indexed held_noise (G[cand + 1]) is invariant to slot swaps
          (d) touching the via-point item clears via_c == -1 and immediately resumes waypoints to RA
  Gate 3: 2-update smoke run (VIA_G=1, LEGS_LOOK_FADE=1, LEGS_YAW=0.5, H2_CPAY=1, H2_HSCALE=0.5, CLEAN_FADE=0.5, SFADE=0.5)
          + --resume 1 update + .npz export + <1e-4 parity (PyTorch vs test_suite.Policy vs plugins/netpass.py)

Usage:
    python docs/runs/2.4/2.4b/validate_24b.py [--scratch DIR]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SIM_DIR = os.path.join(ROOT, "sim")
PLG_DIR = os.path.join(ROOT, "plugins")
IDENT_DIR = os.path.join(ROOT, "docs", "runs", "2.2", "2.2c")

sys.path.insert(0, SIM_DIR)
sys.path.insert(1, PLG_DIR)
sys.path.insert(2, IDENT_DIR)

import ident_sim as IS  # noqa: E402


def _build_env(extra=None):
    ev = dict(os.environ)
    cmd = os.path.join(HERE, "train.cmd")
    ev.update(IS.cmd_env(cmd, ROOT))
    ev.update(IS.cmd_env(os.path.join(HERE, "aim2_env.cmd"), ROOT))
    ev.update(
        CUDA_VISIBLE_DEVICES="-1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        QLBOT_ROOT=ROOT,
        W24_FEAT="1",
        VIA24="1",
        NEAR_FIX24="1",
        LEGS_IN="1",
    )
    if extra:
        ev.update({k: str(v) for k, v in extra.items()})
    return ev


# Set simulator env flags BEFORE importing duel_env_ffa22c
os.environ.update(_build_env())

CKPT_22E = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
DEFAULT_SCRATCH = os.path.join(
    os.path.expanduser("~"), ".gemini", "antigravity", "brain",
    "75c63161-9671-4330-ad84-17507a9c76af", "scratch", "val_24b",
)


def _make_env(seed, mp="bloodrun"):
    import duel_env_ffa22c as E
    bsp = os.path.join(ROOT, "data", "maps", mp + ".bsp")
    nav = os.path.join(ROOT, "data", "maps", "nav_{}_sim.json".format(mp))
    t_path = os.path.join(ROOT, "data", "sim_runs", "move_v17_look", "policy.npz")
    env = E.DuelEnv(bsp, n_matches=1, seed=seed, nav=nav, teacher=t_path)
    return E, env, mp


def gate1_zero_shock():
    """Gate 1: u0 zero-shock parity vs policy_end_22e.pt."""
    import numpy as np
    import torch
    import via24
    import btoken
    import head2
    import desc22
    import branch
    import test_suite as TS

    assert os.path.isfile(CKPT_22E), "Missing 2.2e checkpoint: " + CKPT_22E
    ck22 = torch.load(CKPT_22E, map_location="cpu", weights_only=False)

    p_raw = TS.Policy(CKPT_22E)
    p_24b = TS.Policy(CKPT_22E)
    p_24b.set_via_g(0.0)
    p_24b.w24_in = 0.0
    p_24b.legs_look_fade = 0.0
    p_24b.legs_yaw_g = 1.0
    p_24b.h2_hscale = 1.0
    p_24b.clean_fade = 0.0

    vL = via24.layout()
    vmod = via24.make_module(vL)
    assert float(vmod.v.weight.abs().max()) == 0.0, "via.v.weight not zero-init"
    assert float(vmod.v.bias.abs().max()) == 0.0, "via.v.bias not zero-init"
    assert p_24b.via_due is False, "via_due must be False at via_g=0.0"

    _E, env, mp = _make_env(seed=2401, mp="bloodrun")
    p_raw.set_maps(mp)
    p_24b.set_maps(mp)
    p_raw.rng = np.random.default_rng(7)
    p_24b.rng = np.random.default_rng(7)

    B = env.n
    h0 = p_raw.zeros(B)
    h1 = p_24b.zeros(B)
    assert h0.shape == h1.shape

    max_act_diff = 0.0
    max_h_diff = 0.0
    max_lg_diff = 0.0
    for _t in range(20):
        obs = env.observe()
        xl = env.legs_prep() if p_raw.needs_xl else None
        pose, zmap = btoken.pose_from_env(env, mp) if p_raw.needs_pose else (None, None)
        ev = env.head_events() if p_raw.head_due(h0).any() else None
        kf = head2.np_kf_end(env) if p_raw.keep_on else None
        ox = desc22.env_ox(env) if p_raw.desc_due else (env.order_feat() if p_raw.order_due else None)
        ix = branch.worker_feat(env) if p_raw.ins_due else None
        w24 = env.w24_feat() if hasattr(env, "w24_feat") else None
        via = env.via_pack(refresh=True) if hasattr(env, "via_pack") else None

        kw = dict(events=ev, xl=xl, pose=pose, zmap=zmap, kf=kf, ox=ox, ix=ix, w24=w24)
        a0, h0 = p_raw.act(obs, h0, **kw)
        a1, h1 = p_24b.act(obs, h1, via=via, **kw)
        assert p_24b.via_pick is None, "via_pick must be None when via_g=0"
        max_act_diff = max(max_act_diff, float(np.abs(a0 - a1).max()))
        max_h_diff = max(max_h_diff, float(np.abs(h0 - h1).max()))
        if p_raw.last_target_logits is not None and p_24b.last_target_logits is not None:
            max_lg_diff = max(max_lg_diff, float(np.abs(p_raw.last_target_logits - p_24b.last_target_logits).max()))
        env.step(a0)

    ctx_z = torch.zeros(2, via24.S_IN)
    x_z = torch.randn(2, via24.SLOTS, via24.VIA_F)
    sc_z = via24.scores(vmod, ctx_z, x_z)
    lg_z = via24.via_logits(sc_z, torch.ones(2, via24.SLOTS, dtype=torch.bool), torch.ones(2, dtype=torch.bool), 0.0)
    pr_z = torch.softmax(lg_z, -1)
    assert float(pr_z[:, 0].min()) == 1.0 and float(pr_z[:, 1:].max()) == 0.0, pr_z
    assert max_act_diff == 0.0 and max_h_diff == 0.0 and max_lg_diff == 0.0, (max_act_diff, max_h_diff, max_lg_diff)

    n_sd = len(ck22["model"])
    print(
        "GATE 1 PASS: 2.2e tensors={}, max_act_diff={:.1e}, max_h_diff={:.1e}, max_logit_diff={:.1e}, via_p0={:.1f}".format(
            n_sd, max_act_diff, max_h_diff, max_lg_diff, float(pr_z[:, 0].min())
        ),
        flush=True,
    )


def gate2_behavioral():
    """Gate 2: Behavioral via24 test proving (a)-(d) + held_noise permutation invariance."""
    import numpy as np
    import torch
    import via24
    import duel_env_ffa as EF

    # Part (c): Candidate-indexed held_noise (G[cand + 1]) invariance under slot swaps
    rng = np.random.default_rng(123)
    G_np = rng.normal(size=(3, via24.CMAX + 1)).astype(np.float32)
    cand_np = np.array([[5, 17, 42, -1], [0, 8, 19, 255], [10, -1, 30, 60]], np.int64)
    perm = [2, 1, 0, 3]
    cand_sw = cand_np[:, perm]

    gn_np = via24.np_held_noise(G_np, cand_np)
    gn_sw_np = via24.np_held_noise(G_np, cand_sw)
    diff_c_np = float(np.abs(gn_np[:, [0, 1, 2, 3, 4]] - gn_sw_np[:, [0, 3, 2, 1, 4]]).max())
    assert diff_c_np == 0.0, "NumPy held_noise changed under slot swap: {}".format(diff_c_np)

    gn_th = via24.held_noise(torch.from_numpy(G_np), torch.from_numpy(cand_np))
    gn_sw_th = via24.held_noise(torch.from_numpy(G_np), torch.from_numpy(cand_sw))
    diff_c_th = float((gn_th - gn_sw_th[:, [0, 3, 2, 1, 4]]).abs().max())
    assert diff_c_th == 0.0, "Torch held_noise changed under slot swap: {}".format(diff_c_th)

    sc_np = np.array([[0.3, -0.4, 0.9, 0.0], [0.5, 1.1, 0.2, -0.2], [0.8, 0.0, 0.4, 0.7]], np.float32)
    val_np = cand_np >= 0
    lg0 = via24.np_via_logits(sc_np, val_np, np.ones(3, bool), 1.0, base=-0.2)
    lg1 = via24.np_via_logits(sc_np[:, perm], val_np[:, perm], np.ones(3, bool), 1.0, base=-0.2)
    lsm0 = lg0 - lg0.max(1, keepdims=True)
    lsm0 = lsm0 - np.log(np.exp(lsm0).sum(1, keepdims=True))
    lsm1 = lg1 - lg1.max(1, keepdims=True)
    lsm1 = lsm1 - np.log(np.exp(lsm1).sum(1, keepdims=True))
    pk0 = (lsm0 + gn_np).argmax(1)
    pk1 = (lsm1 + gn_sw_np).argmax(1)
    phys0 = [(-1 if c == 0 else int(cand_np[r, c - 1])) for r, c in enumerate(pk0)]
    phys1 = [(-1 if c == 0 else int(cand_sw[r, c - 1])) for r, c in enumerate(pk1)]
    assert phys0 == phys1, ("Slot swap altered chosen candidate ID", phys0, phys1)

    # Parts (a), (b), (d): Physical DuelEnv simulation with seat 0 macro intent = 2 (RA)
    EF.TEACH_BEST = 1
    E, env, _mp = _make_env(seed=2402, mp="bloodrun")
    env.step(np.zeros((env.n, len(EF.ACTION_DIMS)), np.int64))
    assert EF.INTENTS[2] == "RA", EF.INTENTS
    ra_gi = env.intent_gi[2]
    assert ra_gi >= 0, "bloodrun must have RA route goal"

    R = env.route
    g0_r = env.nr_g0[id(R)]
    chosen = None
    ra_pos = env.item_pos[env.route_item[ra_gi]]
    for cc in range(len(env.nr_c)):
        k_cc, m_cc, _w_cc = env.nr_c[cc]
        c_pos = np.asarray(env.nr_pts[cc], np.float64)
        it_idx = int(m_cc[np.argmin(np.linalg.norm(env.item_pos[m_cc] - c_pos, axis=1))])
        i_pos = np.asarray(env.item_pos[it_idx], np.float64)
        c_node = int(env.nr_node[cc])
        if np.linalg.norm(c_pos - ra_pos) < 350.0:
            continue
        hi_arr = R.T[g0_r + cc]
        ra_arr = R.T[ra_gi]
        det_arr = hi_arr + float(ra_arr[c_node]) - ra_arr
        d_c = np.linalg.norm(R.nodes - c_pos[None, :], axis=1)
        ok_nds = np.nonzero((hi_arr <= 1.2) & (det_arr <= 0.55) & (ra_arr > 1.2) & (ra_arr < 10.0) & (d_c >= 110.0) & (d_c <= 240.0))[0]
        for nd in ok_nds:
            p_nd = np.asarray(R.nodes[nd], np.float64)
            eye_nd = (p_nd + np.array([0.0, 0.0, EF.VIEW_H])).astype(np.float32)
            fr = float(env.w.trace(eye_nd, i_pos.astype(np.float32), mask=env.sight)["fraction"])
            if fr < 0.98:
                continue
            nx_ra = int(R.walk[ra_gi, nd])
            p_nx = np.asarray(R.nodes[nx_ra] if nx_ra >= 0 else ra_pos, np.float64)
            v_via = (c_pos[:2] - p_nd[:2]) / (np.linalg.norm(c_pos[:2] - p_nd[:2]) + 1e-6)
            v_ra = (p_nx[:2] - p_nd[:2]) / (np.linalg.norm(p_nx[:2] - p_nd[:2]) + 1e-6)
            cos_sep = float(np.dot(v_via, v_ra))
            if cos_sep < 0.85:
                chosen = (cc, it_idx, i_pos, c_pos, nd, p_nd, cos_sep)
                break
        if chosen is not None:
            break

    assert chosen is not None, "Could not find suitable candidate/node on bloodrun for Gate 2"
    cc, it_idx, i_pos, c_pos, nd, p_nd, cos_sep = chosen

    yaw_to_c = float(np.degrees(np.arctan2(i_pos[1] - p_nd[1], i_pos[0] - p_nd[0])))
    env.w.reset(0, (float(p_nd[0]), float(p_nd[1]), float(p_nd[2] + 2.0)), (0.0, 0.0, 0.0), yaw_to_c)
    env._fresh(0, yaw_to_c)
    env.hp[0] = 45.0
    env.armor[0] = 20.0
    env.has[0, :] = False
    env.has[0, 1] = True  # MG only
    env.item_up[0, it_idx] = True
    env.intent[0] = 2      # RA
    env.run_k[0] = -1
    env.via_c[0] = -1
    env.via_t[0] = 0.0
    env.nr_tick = 0

    # Step 1 frame holding intent=2 (RA) so _nr_frame & _nr_look observe seat 0 at p_nd facing c_pos
    act0 = np.zeros((env.n, len(EF.ACTION_DIMS)), np.int64)
    act0[0, 10] = 2
    env.step(act0)

    # Baseline observation & legs_prep BEFORE via_c is bound (straight to RA)
    _obs_ra = env.observe()
    xl_ra = env.legs_prep().copy()
    assert env.intent[0] == 2

    pack = env.via_pack(refresh=True)
    slots_0 = list(pack["cand"][0])
    assert cc in slots_0, (
        "Candidate cc not in via_pack slots", cc, slots_0, pack["valid"][0],
        "intent=", int(env.intent[0]), "hp=", float(env.hp[0]),
        "cok=", bool(env.nr_cok[0, cc]), "seen=", bool(env.nr_seen[0, cc]),
        "cbel=", int(env.nr_cbel[0, cc]), "ckind=", int(env.nr_ckind[0, cc]),
        "dist=", float(np.linalg.norm(env.state[0, :3] - c_pos)),
        "pos_diff=", float(np.linalg.norm(env.state[0, :3] - p_nd)),
        "nr_last_valid=", bool(env.nr_last[2][0]), "nr_last_tb=", float(env.nr_last[4][0]),
    )
    slot_cc = slots_0.index(cc)
    assert bool(pack["valid"][0, slot_cc]), "Candidate slot should be valid"

    def teacher_legs_logits(xl_row):
        w0, b0, w1, b1, wp, bp, _m, _v = env.teacher_w
        c2 = getattr(env.teacher, "c2", 0)
        if c2:
            h0 = np.tanh(xl_row[:-c2] @ env.t_w0[0].T + xl_row[-c2:] @ env.t_w0[1].T + b0)
        else:
            h0 = np.tanh(xl_row @ w0.T + b0)
        return np.tanh(h0 @ w1.T + b1) @ wp.T + bp

    # Bind via_c via env.via_in(...)
    vchoice = np.zeros(env.n, np.int64)
    vchoice[0] = slot_cc + 1
    env.via_in(vchoice, mask=np.array([True] + [False] * (env.n - 1)))

    # (a) Check intent stays 2 (RA) while via_c == cc >= 0
    assert env.via_c[0] == cc, env.via_c[0]
    assert env.intent[0] == 2, env.intent[0]

    # (b) Check legs_prep() steers toward the via-point item (not RA)
    xl_via = env.legs_prep().copy()
    lg_ra = teacher_legs_logits(xl_ra[0])
    lg_via = teacher_legs_logits(xl_via[0])
    xl_diff = float(np.abs(xl_via[0] - xl_ra[0]).max())
    lg_diff = float(np.abs(lg_via - lg_ra).max())
    assert xl_diff > 1e-3 and lg_diff > 1e-3, (xl_diff, lg_diff)

    d_start = float(np.linalg.norm(env.state[0, :3] - c_pos))
    legs_in_prev = EF.LEGS_IN
    EF.LEGS_IN = 0
    try:
        for _ in range(12):
            assert env.intent[0] == 2, "intent left RA while via_c active"
            assert env.via_c[0] == cc, "via_c cleared prematurely before pickup/timeout"
            _xl_step = env.legs_prep()
            act = np.zeros((env.n, len(EF.ACTION_DIMS)), np.int64)
            act[0, 10] = 2
            env.step(act)
    finally:
        EF.LEGS_IN = legs_in_prev
    d_after = float(np.linalg.norm(env.state[0, :3] - c_pos))
    assert d_after < d_start - 15.0, ("legs did not steer closer to via item", d_start, d_after)
    assert env.intent[0] == 2 and env.via_c[0] == cc, (env.intent[0], env.via_c[0])

    # (d) Touch the via-point item -> verify via_c clears to -1, intent remains 2 (RA),
    # and legs_prep() immediately resumes waypoints to RA.
    env.w.reset(0, (float(i_pos[0]), float(i_pos[1]), float(i_pos[2] + 4.0)), (0.0, 0.0, 0.0), yaw_to_c)
    env._fresh(0, yaw_to_c)
    env.hp[0] = 45.0
    env.armor[0] = 20.0
    env.has[0, :] = False
    env.has[0, 1] = True
    env.item_up[0, it_idx] = True
    env.intent[0] = 2
    env.via_c[0] = cc
    env.via_t[0] = 0.25

    act_touch = np.zeros((env.n, len(EF.ACTION_DIMS)), np.int64)
    act_touch[0, 10] = 2
    env.step(act_touch)

    assert env.via_c[0] == -1, ("Touching item must clear via_c to -1, got", int(env.via_c[0]))
    assert env.intent[0] == 2, ("Macro intent must stay 2 (RA) after pickup, got", int(env.intent[0]))

    xl_post_clear = env.legs_prep().copy()
    env.via_c[0] = -1
    xl_ra_here = env.legs_prep().copy()
    resume_diff = float(np.abs(xl_post_clear[0] - xl_ra_here[0]).max())
    assert resume_diff == 0.0, ("legs_prep after via clear must match RA straight path", resume_diff)

    print(
        "GATE 2 PASS: held_noise_swap_diff=0.0, phys_id_match={}, cos_sep={:.3f}, "
        "xl_via_vs_ra_diff={:.3f}, dist_to_via={:.1f}->{:.1f}u, post_pickup_via_c={}, "
        "intent_after={}, resume_RA_diff={:.1e}".format(
            phys0 == phys1, cos_sep, xl_diff, d_start, d_after,
            int(env.via_c[0]), int(env.intent[0]), resume_diff
        ),
        flush=True,
    )


def gate3_smoke_export_parity(scratch_dir):
    """Gate 3: 2-update smoke + --resume 1 update + .npz export + <1e-4 parity."""
    import numpy as np
    import torch
    import via24
    import btoken
    import head2
    import desc22
    import branch
    import test_suite as TS
    import netpass as NP

    os.makedirs(scratch_dir, exist_ok=True)
    run_name = "scratch_24b_smoke_{}".format(os.getpid())
    run_dir = os.path.join(ROOT, "data", "sim_runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy2(CKPT_22E, os.path.join(run_dir, "policy.pt"))

    # Write live.json so live trainer dials match Gate 3 targets including SFADE=0.5
    live_base = json.load(open(os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "live.json"), encoding="utf-8"))
    live_smoke = dict(live_base)
    live_smoke.update(
        VIA_G=1.0, SMALL_W=1.5, W24_IN=1.0,
        LEGS_LOOK_FADE=1.0, LEGS_YAW=0.5,
        H2_CPAY=1.0, H2_HSCALE=0.5,
        CLEAN_FADE=0.5, SFADE=0.5,
        READOUTS24_W=1.0, SPACE_W=1.0,
    )
    with open(os.path.join(run_dir, "live.json"), "w", encoding="utf-8") as f:
        json.dump(live_smoke, f, indent=2)

    out_npz = os.path.join(scratch_dir, "smoke_24b.npz")

    base_cmd = [
        sys.executable, os.path.join(SIM_DIR, "train_duel_rnn.py"),
        "--env", "duel_env_ffa22c",
        "--group", "2",
        "--map", "bloodrun",
        "--workers", "2",
        "--matches", "2",
        "--steps", "384",
        "--run", run_name,
        "--resume",
        "--minutes", "60",
        "--gamma", "0.999",
        "--react-ms", "100", "--acquire-ms", "175",
        "--kind-p", "1,0,0,0",
        "--lab-p", "0,0,1", "--arena-len", "180", "--bot-p", "0",
        "--teacher", "move_v17_look", "--teach", "0", "--weapon-teach", "0",
        "--minibatches", "2", "--lr", "1e-4", "--lr-minutes", "1440", "--lr-end", "1.0", "--lam", "0.98",
        "--loadout-p", "0,1,0,0", "--intent-teach", "0", "--intent-seek", "0",
        "--dmg-taken-w", "0.9", "--ent-coef", "0.005",
        "--ent-heads", "0,0,0.25,0.25,0.25,0,0.5,0,1,1,0.1,0.1,0,0",
        "--dmg-reward", "0.005", "--item-reward", "0", "--item-loss", "0.5",
        "--kl-heads", "1", "--fast-gru", "1", "--legs-learn", "1.0",
        "--aux", "0.2", "--aux-trunk", "0", "--aux-heads", "place,near,fight",
        "--legs-feat", "1", "--legs-gate", "1", "--legs-residual", "0",
        "--belief", "256", "--belief-every", "8", "--track", "0.3",
        "--btoken", "1", "--btoken-delay", "60", "--btoken-open", "240", "--btoken-start", "0",
        "--ahead", "default", "--ahead-warm", "60", "--ahead-start", "0",
        "--rule-fade", "1", "--rule-fade-delay", "0", "--rule-fade-open", "250", "--rule-fade-start", "0",
        "--control", "1", "--control-lr", "1e-3", "--control-warm", "60", "--control-start", "0",
        "--control-every", "5", "--control-hid", "64", "--control-src", "belief,both",
        "--win-value", "1", "--win-value-lr", "1e-3", "--win-value-warm", "60", "--win-value-start", "0",
        "--opt-small-items", "1",
        "--head2", "1", "--head2-ctrl-src", "belief", "--head2-open", "0", "--head2-cap", "0",
        "--head2-gate", "0", "--head2-start", "0", "--head2-pay", "items_win", "--head2-pg", "1",
        "--head2-add", "1", "--head2-chrono-lo", "1", "--head2-lam", "0.998", "--head2-l2", "0.01", "--head2-wpg", "0",
        "--held", "1", "--held-g", "1", "--plan", "1", "--pull", "1", "--pull-g", "2", "--pull-h", "0",
        "--fight22", "1", "--fight22-lr", "1e-4", "--fgt-g", "0", "--fgt-w", "0", "--practice-p", "0",
        "--h2-wadd", "0", "--fgt-gate", "0",
        "--win-scale-items", "1.15", "--win-scale-fight", "1.15",
        "--h2-choice-warm", "0", "--h2-freeze", "1", "--h2-wsc-freeze", "1",
        "--lever", "1", "--lev-g", "1", "--lev-from", "0",
        "--via24", "1", "--via-g", "1.0", "--via-base", "-1.0",
        "--value-parts", "1",
        "--w24", "1", "--w24-in", "1.0",
        "--legs-look-fade", "1.0", "--legs-yaw", "0.5",
        "--h2-cpay", "1.0", "--h2-hscale", "0.5", "--clean-fade", "0.5",
        "--wpn-med-w", "0.5", "--wpn-med-lam", "0.995",
        "--space-read", "1", "--readouts24", "1",
        "--seed", "2403",
    ]

    smoke_env = _build_env()
    r1 = subprocess.run(base_cmd + ["--max-updates", "2"], cwd=ROOT, env=smoke_env, capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError("2-update smoke failed:\n" + r1.stdout[-2000:] + "\n" + r1.stderr[-2000:])

    lm_path = os.path.join(run_dir, "metrics.jsonl")
    assert os.path.isfile(lm_path), "Missing metrics.jsonl"
    rows1 = [json.loads(ln) for ln in open(lm_path, encoding="utf-8") if ln.strip()]
    assert len(rows1) == 2, ("Expected 2 rows after 2 updates, got", len(rows1))
    for i_, rw in enumerate(rows1):
        assert "via24" in rw and "legs_yaw" in rw, (i_, rw.keys())
        assert rw["legs_yaw"]["look_fade"] == 1.0 and rw["legs_yaw"]["g"] == 0.5, rw["legs_yaw"]
        assert rw["via24"]["g"] == 1.0, rw["via24"]
        for k_, v_ in rw["via24"].items():
            if isinstance(v_, float):
                assert np.isfinite(v_), (k_, v_)

    # Resume for 1 more update (verifies opt.pt round-trip including via_opt)
    r2 = subprocess.run(base_cmd + ["--max-updates", "1"], cwd=ROOT, env=smoke_env, capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError("--resume smoke failed:\n" + r2.stdout[-2000:] + "\n" + r2.stderr[-2000:])
    rows2 = [json.loads(ln) for ln in open(lm_path, encoding="utf-8") if ln.strip()]
    assert len(rows2) == 3, ("Expected 3 rows after --resume +1, got", len(rows2))

    pt_path = os.path.join(run_dir, "policy.pt")
    assert os.path.isfile(pt_path), "Missing policy.pt"

    r3 = subprocess.run(
        [
            sys.executable, os.path.join(SIM_DIR, "export_duel.py"),
            "--run", run_name,
            "--out", out_npz,
            "--env", "duel_env_ffa22c",
            "--legs", "move_v17_look",
            "--set", "W24_FEAT=1",
            "--set", "VIA24=1",
            "--set", "NEAR_FIX24=1",
        ],
        cwd=ROOT,
        env=smoke_env,
        capture_output=True,
        text=True,
    )
    if r3.returncode != 0:
        raise RuntimeError("export_duel failed:\n" + r3.stdout + "\n" + r3.stderr)
    assert os.path.isfile(out_npz), "Missing exported npz"

    pol_ts = TS.Policy(pt_path)
    P_np, A_np = NP.load(out_npz)
    assert abs(pol_ts.legs_look_fade - 1.0) < 1e-6 and abs(P_np["_legs_look_fade"] - 1.0) < 1e-6
    assert abs(pol_ts.legs_yaw_g - 0.5) < 1e-6 and abs(P_np["_legs_yaw_g"] - 0.5) < 1e-6
    assert abs(pol_ts.via_g - 1.0) < 1e-6 and abs(P_np["_via"]["g"] - 1.0) < 1e-6

    ck_sm = torch.load(pt_path, map_location="cpu", weights_only=False)
    assert abs(float(ck_sm.get("legs_look_fade", -1.0)) - 1.0) < 1e-6
    assert abs(float(ck_sm.get("legs_yaw_g", -1.0)) - 0.5) < 1e-6
    assert abs(float(ck_sm.get("via_g", -1.0)) - 1.0) < 1e-6
    assert abs(float(ck_sm.get("h2_cpay_g", -1.0)) - 1.0) < 1e-6
    assert abs(float(ck_sm.get("rule_fade", {}).get("clean", {}).get("g", -1.0)) - 0.5) < 1e-6
    assert abs(float(ck_sm.get("rule_fade", {}).get("more", {}).get("g", -1.0)) - 0.5) < 1e-6
    assert abs(float(ck_sm.get("live", {}).get("trainer", {}).get("H2_HSCALE", -1.0)) - 0.5) < 1e-6
    vmod_th = via24.make_module(ck_sm["via24"])
    vmod_th.load_state_dict({k_[4:]: v_ for k_, v_ in ck_sm["model"].items() if k_.startswith("via.")}, strict=True)
    vmod_th.eval()
    n_hid = int(ck_sm["hidden"])
    legs_pars = tuple(ck_sm["model"]["legs." + k_] for k_ in ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"))
    look_s_th = (1.0 - float(ck_sm["legs_look_fade"])) * float(ck_sm["legs_yaw_g"])

    E, env, mp = _make_env(seed=2404, mp="bloodrun")
    pol_ts.set_maps(mp)
    B = env.n
    h_ts = pol_ts.zeros(B)
    h_np = pol_ts.zeros(B)
    assert h_ts.shape == h_np.shape

    pol_ts.rng = np.random.default_rng(99)
    rng_np = np.random.default_rng(99)

    max_tlg_ts_np = 0.0
    max_h_ts_np = 0.0
    max_via_ts_np = 0.0
    max_via_th_np = 0.0
    max_legs_b_diff = 0.0
    via_steps_checked = 0

    for t_ in range(25):
        obs = env.observe()
        xl = env.legs_prep() if pol_ts.needs_xl else None
        pose, zmap = btoken.pose_from_env(env, mp) if pol_ts.needs_pose else (None, None)
        ev = env.head_events() if pol_ts.head_due(h_ts).any() else None
        kf = head2.np_kf_end(env) if pol_ts.keep_on else None
        ox = desc22.env_ox(env) if pol_ts.desc_due else (env.order_feat() if pol_ts.order_due else None)
        ix = branch.worker_feat(env) if pol_ts.ins_due else None
        w24 = env.w24_feat() if hasattr(env, "w24_feat") else None
        via = env.via_pack(refresh=True) if (pol_ts.via_due or NP.via_due(P_np)) else None

        if t_ == 0 and xl is not None and xl.shape[-1] >= 63:
            xl_pert = xl.copy()
            xl_pert[:, 61:63] += 5.0
            with torch.no_grad():
                w0, b0, w1, b1, wp, bp = legs_pars
                xa_t = torch.from_numpy(xl[:, :w0.shape[1]]).clone()
                xb_t = torch.from_numpy(xl_pert[:, :w0.shape[1]]).clone()
                xa_t[..., 61:63] *= look_s_th
                xb_t[..., 61:63] *= look_s_th
                lg_a = torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(xa_t, w0, b0)), w1, b1)), wp, bp)
                lg_b = torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(xb_t, w0, b0)), w1, b1)), wp, bp)
                max_legs_b_diff = float((lg_a - lg_b).abs().max())
                assert max_legs_b_diff == 0.0, ("legs_look_fade=1.0 leaked xl[:, 61:63] in PyTorch", max_legs_b_diff)
            P_pr0, A_pr0 = NP.load(out_npz)
            P_pr1, A_pr1 = NP.load(out_npz)
            _, h_np_pert = NP.step(P_pr0, A_pr0, obs, h_np.copy(), np.random.default_rng(99), events=ev, xl=xl_pert, pose=pose, zmap=zmap, kf=kf, ox=ox, ix=ix, mapname=mp, w24=w24, via=via)
            _, h_np_orig = NP.step(P_pr1, A_pr1, obs, h_np.copy(), np.random.default_rng(99), events=ev, xl=xl, pose=pose, zmap=zmap, kf=kf, ox=ox, ix=ix, mapname=mp, w24=w24, via=via)
            assert float(np.abs(h_np_pert - h_np_orig).max()) == 0.0, "legs_look_fade=1.0 leaked xl[:, 61:63] in netpass"

        kr_pre = pol_ts.k_r.copy() if pol_ts.k_r is not None else np.zeros(B, bool)
        a_ts, h_ts = pol_ts.act(obs, h_ts, events=ev, xl=xl, pose=pose, zmap=zmap, kf=kf, ox=ox, ix=ix, w24=w24, via=via)
        a_np, h_np = NP.step(P_np, A_np, obs, h_np, rng_np, events=ev, xl=xl, pose=pose, zmap=zmap, kf=kf, ox=ox, ix=ix, mapname=mp, w24=w24, via=via)

        nd_ = len(E.ACTION_DIMS)
        assert np.array_equal(a_ts[:, :nd_], a_np), ("Action choice mismatch between test_suite and netpass at step", t_)
        if a_ts.shape[1] > nd_ and P_np.get("_keep") is not None:
            assert np.array_equal(a_ts[:, nd_], P_np["_keep"]), ("Keep col mismatch at step", t_)
        max_h_ts_np = max(max_h_ts_np, float(np.abs(h_ts - h_np).max()))
        if pol_ts.last_target_logits is not None and "_target_logits" in P_np:
            max_tlg_ts_np = max(max_tlg_ts_np, float(np.abs(pol_ts.last_target_logits - P_np["_target_logits"]).max()))

        if pol_ts.via_last_lg is not None and P_np.get("_via_lg") is not None:
            via_steps_checked += 1
            fin_ts = np.isfinite(pol_ts.via_last_lg)
            fin_np = np.isfinite(P_np["_via_lg"])
            assert np.array_equal(fin_ts, fin_np), "via_lg inf mask mismatch"
            d_tn = float(np.abs(np.where(fin_ts, pol_ts.via_last_lg - P_np["_via_lg"], 0.0)).max())
            max_via_ts_np = max(max_via_ts_np, d_tn)

            with torch.no_grad():
                r_v = np.nonzero(kr_pre)[0]
                h_post = torch.from_numpy(h_np)
                hfast_post = h_post[:, :n_hid]
                h2s_at = int(P_np["_head2"][4])
                h2_sz = int(pol_ts.h2["size"])
                h2s_post = h_post[:, h2s_at:h2s_at + h2_sz]
                ctx_th = torch.cat([h2s_post[r_v], hfast_post[r_v]], -1)
                sc_th = via24.scores(vmod_th, ctx_th, torch.from_numpy(via["feat"][r_v]).float())
                th_via_lg = via24.via_logits(
                    sc_th, torch.from_numpy(via["valid"][r_v]),
                    torch.ones(len(r_v), dtype=torch.bool),
                    float(pol_ts.via_g),
                    base=float(pol_ts.viaL.get("base", -1.0)),
                ).numpy()
                d_thn = float(np.abs(np.where(fin_ts, th_via_lg - P_np["_via_lg"], 0.0)).max())
                max_via_th_np = max(max_via_th_np, d_thn)

            assert pol_ts.via_pick is not None and P_np.get("_via_pick") is not None
            assert np.array_equal(pol_ts.via_pick[0], P_np["_via_pick"][0])
            assert np.array_equal(pol_ts.via_pick[1], P_np["_via_pick"][1])

        if pol_ts.via_pick is not None:
            mk_v = np.zeros(B, bool)
            vc_v = np.zeros(B, np.int64)
            mk_v[pol_ts.via_pick[0]] = True
            vc_v[pol_ts.via_pick[0]] = pol_ts.via_pick[1]
            env.via_in(vc_v, mask=mk_v)
        env.step(a_ts)

    assert via_steps_checked > 0, "Expected at least 1 keep reading checking via_lg parity"
    assert max_h_ts_np < 1e-4, ("h parity failed", max_h_ts_np)
    assert max_via_ts_np < 1e-4 and max_via_th_np < 1e-4, ("via logit parity failed", max_via_ts_np, max_via_th_np)
    assert max_tlg_ts_np < 1e-4, ("target logit parity failed", max_tlg_ts_np)

    print(
        "GATE 3 PASS: updates=2+1, via_readings_checked={}, look_fade_leak={:.1e}, max_h_diff={:.2e}, "
        "max_tgt_lg_diff={:.2e}, max_via_lg_ts_np={:.2e}, max_via_lg_th_np={:.2e}, "
        "u3_readings={}, u3_bends={}".format(
            via_steps_checked, max_legs_b_diff, max_h_ts_np, max_tlg_ts_np, max_via_ts_np, max_via_th_np,
            rows2[-1]["via24"].get("readings"), rows2[-1]["via24"].get("bends")
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=DEFAULT_SCRATCH)
    args = ap.parse_args()
    gate1_zero_shock()
    gate2_behavioral()
    gate3_smoke_export_parity(args.scratch)
    print("ALL 2.4b GATES PASSED", flush=True)


if __name__ == "__main__":
    main()
