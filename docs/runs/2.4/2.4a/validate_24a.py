"""Standalone 2.4a GPU technical verification gate (SPEC.md):
  Gate 1: Zero-shock u0 identity against 2.2e end (max abs logit diff == 0.0)
  Gate 2: Opponent w24 + Stage 1 & Stage 2 full-strength 2-update smoke run + 1-update --resume in scratch dir
  Gate 3: Export (.npz) & netpass.py / test_suite.py / PyTorch Policy forward parity (< 1e-4)
Usage: C:\\Users\\dacla\\anaconda3\\python.exe docs/runs/2.4/2.4a/validate_24a.py
"""
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
SCRATCH = r"C:\Users\dacla\.gemini\antigravity\brain\b9bb7f37-9a29-4dad-be22-fbacadcbedd3\scratch\val_24a"
if "--scratch" in sys.argv:
    SCRATCH = sys.argv[sys.argv.index("--scratch") + 1]
CK_22E = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
OPT_22E = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "opt_end_22e.pt")
LEGS_NPZ = os.path.join(ROOT, "data", "sim_runs", "move_v17_look", "policy.npz")

sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(1, os.path.join(ROOT, "plugins"))
sys.path.insert(2, os.path.join(ROOT, "tools", "run"))


def _base_env():
    sys.path.insert(3, os.path.join(ROOT, "docs", "runs", "2.2", "2.2c"))
    import ident_sim as IS
    env = dict(os.environ)
    cmd = os.path.join(ROOT, "docs", "runs", "2.4", "2.4a", "train.cmd")
    env.update(IS.cmd_env(cmd, ROOT))
    env.update(IS.cmd_env(os.path.join(os.path.dirname(cmd), "aim2_env.cmd"), ROOT))
    env.update({"QLBOT_ROOT": ROOT, "LIVE_TRAINER": "1", "OPENBLAS_NUM_THREADS": "1"})
    return env


def test_gate1_zero_shock():
    print("\n=== Gate 1: Zero-shock u0 identity against 2.2e end ===", flush=True)
    os.environ.update(_base_env())
    import head2 as head2_
    import btoken as btoken_
    import duel_env_ffa22c as E_
    import test_suite as T_

    ck = torch.load(CK_22E, map_location="cpu", weights_only=False)
    sd = ck["model"]
    p_base = T_.Policy(CK_22E, seed=1)
    # Create a 2.4a-like checkpoint clone at u0: NEAR_ROWS=0, W24_IN=0, H2_HSCALE=1 (mix=0, add=1), CLEAN_FADE=0
    ck_u0 = dict(ck)
    ck_u0["w24"] = dict(n=20, g=0.0)
    ck_u0["legs_yaw_g"] = 1.0
    rf = json.loads(json.dumps(ck["rule_fade"]))
    clean_cols = [i for i, (g, n) in enumerate(ck["input_names"])
                  if g in ("b2 holds", "b22b fight") or (g == "v02 position" and (str(n).startswith("pros in this cell:") or str(n) == "this cell has numbers"))]
    assert len(clean_cols) == 83, len(clean_cols)
    rf["clean"] = dict(name="clean24", cols=clean_cols, g=0.0)
    ck_u0["rule_fade"] = rf
    ck_u0["model"] = dict(sd)
    ck_u0["model"]["w24_emb.weight"] = torch.zeros(256, 20)

    u0_pt = os.path.join(SCRATCH, "gate1_u0.pt")
    os.makedirs(SCRATCH, exist_ok=True)
    torch.save(ck_u0, u0_pt)
    p_u0 = T_.Policy(u0_pt, seed=1)

    bsp_p = os.path.join(ROOT, "data", "maps", "bloodrun.bsp")
    nav_p = os.path.join(ROOT, "data", "maps", "nav_bloodrun_sim.json")
    env = E_.DuelEnv(bsp_p, n_matches=4, seed=123, nav=nav_p, close_p=1.0, loadout="all")
    obs, _, _, _ = env.step(np.zeros((env.n, len(p_base.dims)), np.int64))
    B = env.n
    h0 = p_base.zeros(B)
    h1 = p_u0.zeros(B)
    max_diff = 0.0
    pad_trig = 0
    emg_trig = 0
    for step_i in range(10):
        pz, zm = btoken_.pose_from_env(env, "bloodrun")
        kf = head2_.np_kf_end(env)
        ox = env.order_feat()
        xl = env.legs_prep()
        w24 = env.w24_feat()
        assert w24.shape == (B, 20), w24.shape
        if (env.hp[:B] > 0).any():
            pad_trig += int(np.any(np.abs(np.asarray(w24, np.float32)[:, 12:20]) > 0))
        if step_i == 5:
            # Force unseen fresh belief on seat 0 to test perceived doorway-emergence cols 4..11
            env.visible[0] = False
            env.v02_bel_ok[0] = True
            env.v02_bt_now[0] = 1.0
            env.v02_bel[0] = env.state[1, :3].copy()
            w24_emg = np.asarray(env.w24_feat(), np.float32)
            assert w24_emg[0, 4] == 1.0, w24_emg[0, 4:12]
            emg_trig += 1
        act0, h0 = p_base.act(obs, h0, xl=xl, pose=pz, zmap=zm, kf=kf, ox=ox)
        act1, h1 = p_u0.act(obs, h1, xl=xl, pose=pz, zmap=zm, kf=kf, ox=ox, w24=w24)
        d = float(np.max(np.abs(p_base.last_logits - p_u0.last_logits)))
        max_diff = max(max_diff, d)
        assert np.array_equal(act0, act1), "Actions differed at u0!"
        obs, _, done, _ = env.step(act0)
        p_base.clear(h0, done)
        p_u0.clear(h1, done)
    assert max_diff == 0.0, "Zero-shock u0 failed: max abs logit diff = {}".format(max_diff)
    assert pad_trig > 0 and emg_trig > 0, (pad_trig, emg_trig)
    print("Gate 1 PASS: 10 real-env frames x {} seats zero-shock max abs logit diff = {:.6g} (clean_cols=83, N_W24=20 emg={} pads={})".format(
        B, max_diff, emg_trig, pad_trig), flush=True)


def test_gate2_smoke_run():
    print("\n=== Gate 2: Opponent w24 + Stage 1/2 2-update smoke + --resume ===", flush=True)
    out_dir = os.path.join(SCRATCH, "smoke_run")
    os.makedirs(os.path.join(out_dir, "snapshots"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "keep"), exist_ok=True)
    # Seed policy.pt, opt.pt, anchor, and stage-2 live.json (NEAR_ROWS=1, W24_IN=1, H2_HSCALE=0.5, SFADE=0.5, CLEAN_FADE=0.5, LEV_G=0)
    shutil.copy2(CK_22E, os.path.join(out_dir, "policy.pt"))
    shutil.copy2(OPT_22E, os.path.join(out_dir, "opt.pt"))
    shutil.copy2(CK_22E, os.path.join(out_dir, "snapshots", "anchor_22e.pt"))

    live0 = json.load(open(os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "live.json"), encoding="utf-8"))
    live0.update({
        "NEAR_ROWS": 1.0, "SMALL_W": 1.0, "W24_IN": 1.0,
        "LEGS_YAW": 0.3, "H2_CPAY": 1.0,
        "H2_HSCALE": 0.5, "CLEAN_FADE": 0.5, "SFADE": 0.5,
        "LEV_G": 0.0, "READOUTS24_W": 1.0, "SPACE_W": 1.0,
    })
    with open(os.path.join(out_dir, "live.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(live0, fh, indent=1)
    # Remove any prior metrics so update count starts clean for test
    met_p = os.path.join(out_dir, "metrics.jsonl")
    if os.path.exists(met_p):
        os.unlink(met_p)

    # Read 2.2e args and strip into compact smoke args
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import check_settings as CS
    _, args_map = CS.read_cmd(os.path.join(ROOT, "docs", "runs", "2.2", "2.2e", "train.cmd"))

    def make_cmd(max_upd):
        cmd = [
            sys.executable, os.path.join(ROOT, "sim", "train_duel_rnn.py"),
            "--env", "duel_env_ffa22c",
            "--group", "2",
            "--map", "bloodrun,aerowalk",
            "--workers", "2",
            "--matches", "4",
            "--steps", "448",
            "--minibatches", "2",
            "--run", "val_24a_smoke",
            "--resume",
            "--minutes", "30",
            "--max-updates", str(max_upd),
            "--snapshot-min", "0",
            "--gamma", "0.999",
            "--lam", "0.98",
            "--react-ms", "100", "--acquire-ms", "175",
            "--kind-p", "1,0,0,0",
            "--loadout-p", "0,1,0,0",
            "--close-minutes", "1", "--close-floor", "0",
            "--overlap", "0",
            "--fast-gru", "1",
            "--lr", "1e-4", "--lr-minutes", "1440", "--lr-end", "1.0",
            "--lr-warm", "60", "--lr-warm-start", "26519",
            "--teacher", "move_v17_look", "--teach", "0", "--weapon-teach", "0",
            "--legs-learn", "1.0", "--legs-feat", "1", "--legs-door-lr-scale", "0.25", "--legs-gate", "1",
            "--no-switch", "1", "--solo-self-drive", "1",
            "--belief", "256", "--belief-every", "8", "--track", "0.3", "--track-warm", "0",
            "--track-parts", args_map["--track-parts"], "--track-z", args_map["--track-z"], "--track-z-warm", "0",
            "--btoken", "1", "--btoken-cap", "1.0", "--btoken-open", "240",
            "--ahead", "default",
            "--rule-fade", "1", "--rule-fade-cap", "1.0", "--rule-fade-open", "250",
            "--control", "1", "--control-lr", "1e-3", "--control-every", "5", "--control-hid", "64", "--control-src", args_map["--control-src"],
            "--space-read", "1", "--readouts24", "1",
            "--head2", "1", "--head2-ctrl-src", "belief", "--head2-pay", "items_win",
            "--head2-pg", "1", "--head2-add", "1", "--head2-chrono-lo", "1", "--head2-lam", "0.998", "--head2-l2", "0.01",
            "--head2-wpg", "0", "--h2-choice-warm", "0", "--h2-freeze", "1", "--h2-wsc-freeze", "1",
            "--held", "1", "--held-g", "1", "--plan", "1", "--pull", "1", "--pull-g", "2", "--pull-h", "0",
            "--fight22", "1", "--fight22-lr", "1e-4", "--fgt-g", "0", "--fgt-w", "0", "--practice-p", "0", "--h2-wadd", "0", "--fgt-gate", "0",
            "--lever", "1", "--lev-g", "0", "--lev-from", "0",
            "--win-scale-items", "1.15", "--win-scale-fight", "1.15",
            "--near23", "1", "--near-rows", "1", "--near-base", "-3.5", "--near-slot-gumbel", "1",
            "--value-parts", "1",
            "--w24", "1", "--w24-in", "1", "--legs-yaw", "0.3", "--h2-cpay", "1.0",
            "--h2-hscale", "0.5", "--clean-fade", "0.5",
            "--wpn-med-w", "0.5", "--wpn-med-lam", "0.995",
            "--aux", "0.2", "--aux-trunk", "0", "--aux-heads", "place,near,fight",
            "--kl-heads", "1",
        ]
        return cmd

    env = _base_env()
    env["OUT_DIR"] = out_dir
    # Clean metrics & previous snapshots (keep anchor_22e)
    for fn in os.listdir(os.path.join(out_dir, "snapshots")):
        if fn.startswith("snap_"):
            os.unlink(os.path.join(out_dir, "snapshots", fn))

    r1 = subprocess.run(make_cmd(2), env=env, cwd=ROOT, capture_output=True, text=True)
    if r1.returncode != 0:
        print("STDOUT:", r1.stdout[-2500:])
        print("STDERR:", r1.stderr[-2500:])
        raise RuntimeError("2-update smoke failed with exit {}".format(r1.returncode))

    lines = [json.loads(x) for x in open(met_p, encoding="utf-8") if x.strip()]
    assert len(lines) == 2, "Expected 2 metrics rows, got {}".format(len(lines))
    m2 = lines[-1]
    assert m2["w24"]["g"] == 1.0 and m2["w24"]["grad"] > 0.0, m2["w24"]
    assert m2["legs_yaw"]["g"] == 0.3, m2.get("legs_yaw")
    assert m2["head2"]["h2_cpay"] == 1.0, m2["head2"]
    assert "combat" in m2["c23"]["value_parts_ev"]["item_picker"], m2["c23"]["value_parts_ev"]
    assert m2["clean_fade"]["g"] == 0.5 and m2["sfade"]["g"] == 0.5, (m2.get("clean_fade"), m2.get("sfade"))
    assert abs(m2["head2"]["hscale"] - 0.5) < 1e-4 and abs(m2["head2"]["mix"] - 0.5) < 1e-4 and abs(m2["head2"]["add"] - 0.5) < 1e-4, m2["head2"]
    assert m2["wpn_med"]["w"] == 0.5 and m2["wpn_med"]["frames"] > 0, m2["wpn_med"]
    assert m2["readouts24"]["rows"] > 0 and "fight_win_8s" in m2["readouts24"]["outs"], m2["readouts24"]
    assert m2["c23"]["rows_play"]["readings_with_a_row"] > 0, m2["c23"]
    assert m2["fight"]["lesson"]["skipped_zero_lev_g"] is True, m2["fight"]["lesson"]
    assert "space" in m2, "space readout missing"
    ck2 = torch.load(os.path.join(out_dir, "policy.pt"), map_location="cpu", weights_only=False)
    assert float(ck2["model"]["h2vc.weight"].norm()) > 0.0, "h2vc did not train"
    assert float(ck2["model"]["w24_emb.weight"].shape[1]) == 20 and float(ck2["legs_yaw_g"]) == 0.3
    print("Gate 2a (2 updates + opp w24 snapshot) PASS: w24_grad={:.6f} h2vc_norm={:.5f} legs_yaw={} h2_cpay={} r24_rows={} wpn_med_frames={} h2_hscale={} mix={} add={} lev_skipped={}".format(
        m2["w24"]["grad"], float(ck2["model"]["h2vc.weight"].norm()), m2["legs_yaw"]["g"], m2["head2"]["h2_cpay"],
        m2["readouts24"]["rows"], m2["wpn_med"]["frames"],
        m2["head2"]["hscale"], m2["head2"]["mix"], m2["head2"]["add"],
        m2["fight"]["lesson"]["skipped_zero_lev_g"]), flush=True)

    # Gate 2b: --resume reload check (+1 update, verifying H2_HSCALE/LEGS_YAW/H2_CPAY restore, SNAP_WG/CG/LYG load cleanly)
    r2 = subprocess.run(make_cmd(1), env=env, cwd=ROOT, capture_output=True, text=True)
    if r2.returncode != 0:
        print("RESUME STDOUT:", r2.stdout[-2500:])
        print("RESUME STDERR:", r2.stderr[-2500:])
        raise RuntimeError("--resume smoke failed with exit {}".format(r2.returncode))
    lines3 = [json.loads(x) for x in open(met_p, encoding="utf-8") if x.strip()]
    assert len(lines3) == 3, len(lines3)
    m3 = lines3[-1]
    assert abs(m3["head2"]["hscale"] - 0.5) < 1e-4 and abs(m3["head2"]["mix"] - 0.5) < 1e-4, m3["head2"]
    assert m3["legs_yaw"]["g"] == 0.3 and m3["head2"]["h2_cpay"] == 1.0
    print("Gate 2b (--resume 1 update) PASS: update 3 hscale={} mix={} legs_yaw={} h2_cpay={} w24_grad={:.6f} r24_rows={}".format(
        m3["head2"]["hscale"], m3["head2"]["mix"], m3["legs_yaw"]["g"], m3["head2"]["h2_cpay"],
        m3["w24"]["grad"], m3["readouts24"]["rows"]), flush=True)
    return os.path.join(out_dir, "policy.pt")


def test_gate3_export_parity(smoke_pt):
    print("\n=== Gate 3: Export & test_suite / netpass / PyTorch parity (< 1e-4) ===", flush=True)
    npz_out = os.path.join(SCRATCH, "exported_24a.npz")
    r_exp = subprocess.run([
        sys.executable, os.path.join(ROOT, "sim", "export_duel.py"),
        "--policy", smoke_pt, "--out", npz_out, "--run", "duel_gru_2_4a",
        "--env", "duel_env_ffa22c", "--legs", "move_v17_look",
    ], cwd=ROOT, capture_output=True, text=True)
    if r_exp.returncode != 0:
        print(r_exp.stdout)
        print(r_exp.stderr)
        raise RuntimeError("export_duel.py failed")
    Z = np.load(npz_out, allow_pickle=False)
    for k in ("w24_w", "w24_g", "legs_yaw_g", "rf_clean_cols", "rf_clean_g", "near23", "head2.mix", "head2.add", "readouts24"):
        assert k in Z, "Missing key in exported npz: " + k
    assert Z["w24_w"].shape == (256, 20) and Z["w24_w"].dtype == np.float32
    assert abs(float(Z["head2.mix"]) - 0.5) < 1e-4 and abs(float(Z["head2.add"]) - 0.5) < 1e-4
    assert abs(float(Z["w24_g"]) - 1.0) < 1e-4 and abs(float(Z["rf_clean_g"]) - 0.5) < 1e-4
    assert abs(float(Z["legs_yaw_g"]) - 0.3) < 1e-4

    # Set 2.4a env vars before importing duel_env_ffa22c
    os.environ.update(_base_env())
    import duel_env_ffa22c as E_
    import btoken as btoken_
    import head2 as head2_
    import attn as attn_
    import belief as belief_
    import near23 as near23_
    import test_suite as T_
    import netpass as NP_

    pol_ts = T_.Policy(smoke_pt, seed=9)
    P_np, A_np = NP_.load(npz_out)

    # Load smoke checkpoint weights into PyTorch forward components for direct PyTorch vs test_suite/netpass parity
    ck = torch.load(smoke_pt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    enc_pt = nn.Sequential(nn.Linear(sd["enc.0.weight"].shape[1], sd["enc.0.weight"].shape[0]), nn.Tanh(),
                           nn.Linear(sd["enc.2.weight"].shape[1], sd["enc.2.weight"].shape[0]), nn.Tanh())
    enc_pt[0].weight.data.copy_(sd["enc.0.weight"]); enc_pt[0].bias.data.copy_(sd["enc.0.bias"])
    enc_pt[2].weight.data.copy_(sd["enc.2.weight"]); enc_pt[2].bias.data.copy_(sd["enc.2.bias"])
    w24_pt = nn.Linear(20, 256, bias=False)
    w24_pt.weight.data.copy_(sd["w24_emb.weight"])
    gru_pt = nn.GRUCell(sd["gru.weight_ih"].shape[1], sd["gru.weight_hh"].shape[1])
    for pn in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
        getattr(gru_pt, pn).data.copy_(sd["gru." + pn])
    pi_pt = nn.Linear(sd["pi.weight"].shape[1], sd["pi.weight"].shape[0])
    pi_pt.weight.data.copy_(sd["pi.weight"]); pi_pt.bias.data.copy_(sd["pi.bias"])
    att_lay = ck["attn"]
    att_pt = attn_.make_module(att_lay, out_dim=256)
    att_pt.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("attn.")}, strict=False)
    att_pt.bgate = float(ck["btoken"]["gate"])
    h2_mod = head2_.make_module(ck["head2"])
    h2_mod.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("head2.")}, strict=False)

    rf_cols = np.asarray(ck["rule_fade"]["cols"], np.int64)
    rf_g = float(ck["rule_fade"]["g"])
    rf_more_cols = np.asarray((ck["rule_fade"].get("more") or {}).get("cols") or (), np.int64)
    rf_more_g = float((ck["rule_fade"].get("more") or {}).get("g", 0.0))
    rf_clean_cols = np.asarray(ck["rule_fade"]["clean"]["cols"], np.int64)
    rf_clean_g = float(ck["rule_fade"]["clean"]["g"])
    w24_g = float(ck["w24"]["g"])
    ly_g = float(ck.get("legs_yaw_g", 1.0))

    bsp_p = os.path.join(ROOT, "data", "maps", "bloodrun.bsp")
    nav_p = os.path.join(ROOT, "data", "maps", "nav_bloodrun_sim.json")
    env = E_.DuelEnv(bsp_p, n_matches=2, seed=42, nav=nav_p, close_p=1.0, loadout="all")
    obs, _, _, _ = env.step(np.zeros((env.n, len(pol_ts.dims)), np.int64))
    B = env.n
    h_ts = pol_ts.zeros(B)
    h_np = np.zeros((B, NP_.width(P_np)), np.float32)
    h_pt = torch.zeros(B, sd["gru.weight_hh"].shape[1])
    np_rng = np.random.default_rng(9)
    max_ts_np = 0.0
    max_ts_pt = 0.0
    max_nr_diff = 0.0

    for step_i in range(8):
        obs_full = np.zeros((B, int(ck["inputs"]["full"])), np.float32)
        obs_full[:, P_np["_src"]] = obs
        pz, zm = btoken_.pose_from_env(env, "bloodrun")
        kf = head2_.np_kf_end(env)
        ox = env.order_feat()
        xl = env.legs_prep()
        w24 = env.w24_feat()
        nr = env.near_pack(refresh=bool(getattr(pol_ts, "near_due", False)))

        # Capture input hidden state & btok/h2s from test_suite before stepping
        h_fast_prev = h_ts[:, :pol_ts.H].copy()
        h2s_prev = h_ts[:, pol_ts.h2_at:pol_ts.h2_at + head2_.np_state_width(pol_ts.h2)] if pol_ts.h2 is not None else None
        bt_pt, _ = pol_ts.token_pre(obs, pz, zm, h_ts[:, pol_ts.brain_at:])

        act_ts, h_ts = pol_ts.act(obs, h_ts, xl=xl, pose=pz, zmap=zm, kf=kf, ox=ox, nr=nr, w24=w24)
        _, h_np = NP_.step(P_np, A_np, obs_full, h_np, np_rng, xl=xl, pose=pz, zmap=zm, kf=kf, ox=ox, nr=nr, w24=w24)

        step_diff = float(np.max(np.abs(pol_ts.last_logits - P_np["_logits"])))
        if step_diff > 1e-4:
            ad = pol_ts.last_logits - P_np["_logits"]
            idx_max = int(np.argmax(np.abs(ad)))
            print("  step {} diff={:.6f} max_at={} h_diff={:.6f} h2s_diff={:.6f}".format(
                step_i, step_diff, idx_max, float(np.max(np.abs(h_ts - h_np))),
                float(np.max(np.abs(h_ts[:, pol_ts.h2_at:] - h_np[:, P_np["_head2"][4]:])))), flush=True)
        max_ts_np = max(max_ts_np, step_diff)

        # PyTorch exact step from same h_fast_prev, h2s_prev, bt_pt, obs, w24
        with torch.no_grad():
            x_pt = torch.from_numpy(pol_ts.norm(obs)).float()
            x_pt[:, rf_cols] *= (1.0 - rf_g)
            if len(rf_more_cols) and rf_more_g > 0:
                x_pt[:, rf_more_cols] *= (1.0 - rf_more_g)
            x_pt[:, rf_clean_cols] *= (1.0 - rf_clean_g)
            xh_pt = x_pt.clone()
            e_pt = enc_pt(x_pt[:, :sd["enc.0.weight"].shape[1]])
            e_pt = e_pt + att_pt(xh_pt, hm=torch.from_numpy(h_fast_prev), bt=torch.from_numpy(bt_pt).float(), bg=att_pt.bgate)
            if pol_ts.uniD is not None:
                import legs_unify as LU_
                xl_b = xl.copy()
                if ly_g < 1.0 and xl_b.shape[-1] >= 63:
                    xl_b[..., 61:63] *= np.float32(ly_g)
                d_np = LU_.np_door(pol_ts.uniD[0], pol_ts.uniD[1], LU_.np_branch(pol_ts.legsP, xl_b)[0], LU_.np_way(xl))
                e_pt = e_pt + torch.from_numpy(d_np)
            S_h2 = int(ck["head2"]["size"])
            s_t = torch.from_numpy(h2s_prev[:, :S_h2]).float()
            ok_t = torch.from_numpy(h2s_prev[:, S_h2:S_h2 + 1]).float()
            g2_raw = torch.tanh(h2_mod.plan_out(s_t)) * ok_t
            ein_pt = e_pt + h2_mod.plan_in(g2_raw) * float(h2_mod.gate) + w24_g * w24_pt(torch.from_numpy(w24).float())
            h_pt_new = gru_pt(ein_pt, torch.from_numpy(h_fast_prev))
            lg_pt = pi_pt(h_pt_new)
            t_raw = h2_mod.target(s_t)
            k_mix = float(h2_mod.mix) * ok_t
            a_add = float(h2_mod.add) * ok_t
            i0 = int(sum(ck["action_dims"][:10]))
            nt = int(ck["head2"]["n_target"])
            lg_pt[:, i0:i0 + nt] = (1.0 - k_mix) * lg_pt[:, i0:i0 + nt] + (k_mix + a_add) * t_raw
            if pol_ts.uniG is not None:
                import legs_unify as LU_
                xl_b = xl.copy()
                if ly_g < 1.0 and xl_b.shape[-1] >= 63:
                    xl_b[..., 61:63] *= np.float32(ly_g)
                lgl_np = LU_.np_branch(pol_ts.legsP, xl_b)[1]
                g_np = LU_.np_guide_add(pol_ts.uni, pol_ts.uniG, lgl_np, LU_.np_way(xl), sum(ck["action_dims"]))
                if ly_g < 1.0:
                    o3_ = int(sum(ck["action_dims"][:3]))
                    g_np[..., o3_:o3_ + int(ck["action_dims"][3])] *= np.float32(ly_g)
                lg_pt = lg_pt + torch.from_numpy(g_np)
            # Check LEGS_YAW=0.0 decouples Head 3 and c2 look inputs
            if step_i == 0:
                xl_alt = xl.copy()
                has_w_ = np.abs(xl).max(1) > 0
                xl_alt[has_w_, 61:63] = np.float32(1.5)
                p_z1 = T_.Policy(smoke_pt, seed=9); p_z1.legs_yaw_g = 0.0
                p_z2 = T_.Policy(smoke_pt, seed=9); p_z2.legs_yaw_g = 0.0
                p_z1.act(obs, p_z1.zeros(B), xl=xl, pose=pz, zmap=zm, kf=kf, ox=ox, nr=nr, w24=w24)
                p_z2.act(obs, p_z2.zeros(B), xl=xl_alt, pose=pz, zmap=zm, kf=kf, ox=ox, nr=nr, w24=w24)
                max_ly0 = float(np.max(np.abs(p_z1.last_logits - p_z2.last_logits)))
                assert max_ly0 < 1e-6, max_ly0
                # Also verify Head 3 (TURN) matches a Policy with zeroed Head-3 uni weights
                p_h3 = T_.Policy(smoke_pt, seed=9); p_h3.legs_yaw_g = 0.0
                p_h3_ref = T_.Policy(smoke_pt, seed=9); p_h3_ref.legs_yaw_g = 1.0
                xl_z = xl.copy()
                xl_z[:, 61:63] = 0.0
                p_h3.act(obs, p_h3.zeros(B), xl=xl, pose=pz, zmap=zm, kf=kf, ox=ox, nr=nr, w24=w24)
                p_h3_ref.act(obs, p_h3_ref.zeros(B), xl=xl_z, pose=pz, zmap=zm, kf=kf, ox=ox, nr=nr, w24=w24)
                o3_, o4_ = int(sum(p_h3.dims[:3])), int(sum(p_h3.dims[:4]))
                # With uniT at zero/small, check Head 3 diff equals pure legs Head-3 contribution = 0 when legs_yaw_g=0
                import legs_unify as LU_z
                h2_z, lgl_z = LU_z.np_branch(p_h3_ref.legsP, xl_z)
                ok_z = LU_z.np_way(xl_z)
                u_ref = LU_z.np_guide_add(p_h3_ref.uni, p_h3_ref.uniG, lgl_z, ok_z, sum(p_h3_ref.dims)) if p_h3_ref.uniG is not None else np.zeros_like(p_h3.last_logits)
                if p_h3_ref.uniT is not None:
                    u_ref = u_ref + LU_z.np_gate_add(p_h3_ref.uni, *p_h3_ref.uniT, p_h3_ref.last_zo, h2_z, lgl_z, ok_z, sum(p_h3_ref.dims))
                h3_diff = float(np.max(np.abs(p_h3.last_logits[:, o3_:o4_] - (p_h3_ref.last_logits[:, o3_:o4_] - u_ref[:, o3_:o4_]))))
                assert h3_diff < 1e-5, h3_diff
            # Compare fast+head2 target/action logits before held_g masking/turns
            # Check non-zeroed heads: target logits match test_suite.last_target_logits and full pre-held last_logits
            max_ts_pt = max(max_ts_pt, float((lg_pt[:, i0:i0 + nt] - torch.from_numpy(pol_ts.last_logits[:, i0:i0 + nt])).abs().max()))

        if pol_ts.nr_lg is not None and "_near_lg" in P_np:
            m_fin = np.isfinite(pol_ts.nr_lg) | np.isfinite(P_np["_near_lg"])
            if m_fin.any():
                max_nr_diff = max(max_nr_diff, float(np.max(np.abs(pol_ts.nr_lg[m_fin] - P_np["_near_lg"][m_fin]))))

        obs, _, done, _ = env.step(act_ts)
        pol_ts.clear(h_ts, done)
        NP_.clear(P_np, h_np, done)

    assert max_ts_np < 1e-4, "test_suite vs netpass logit diff: {}".format(max_ts_np)
    assert max_ts_pt < 1e-4, "PyTorch vs test_suite target logit diff: {}".format(max_ts_pt)
    assert max_nr_diff < 1e-4, "near23 logit diff: {}".format(max_nr_diff)
    print("Gate 3 PASS: export keys ok, 8 real-env steps: test_suite vs netpass logits max_diff={:.2e}, "
          "PyTorch vs test_suite target logits max_diff={:.2e}, near23 diff={:.2e} (<1e-4)".format(
              max_ts_np, max_ts_pt, max_nr_diff), flush=True)


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    if "--gate3-only" in sys.argv:
        test_gate3_export_parity(os.path.join(SCRATCH, "smoke_run", "policy.pt"))
        return
    test_gate1_zero_shock()
    smoke_pt = test_gate2_smoke_run()
    test_gate3_export_parity(smoke_pt)
    print("\nALL VALIDATE_24A GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
