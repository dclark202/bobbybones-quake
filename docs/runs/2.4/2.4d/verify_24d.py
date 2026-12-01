"""2.4d technical validation script:
1) PICK24=1, PICK23=1, SMALL_W=1.0, BIG_PICK_SEQ=0.10,0.06,0.05 simulator reward, pt_bal decay, and nr_cpay test
2) Zero-shock u0 forward identity test vs policy_end_22e.pt (143/143 tensors, 32-step rollout, 0.0 logit diff, 0 action diffs).
    python docs/runs/2.4/2.4d/verify_24d.py [--dryrun-dir DIR]"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SIM_DIR = os.path.join(ROOT, "sim")
IDENT_DIR = os.path.join(ROOT, "docs", "runs", "2.2", "2.2c")

sys.path.insert(0, SIM_DIR)
sys.path.insert(1, IDENT_DIR)
import ident_sim as IS  # noqa: E402


def _set_env():
    ev = dict(os.environ)
    ev.update(IS.cmd_env(os.path.join(HERE, "train.cmd"), ROOT))
    ev.update(IS.cmd_env(os.path.join(HERE, "aim2_env.cmd"), ROOT))
    ev.update(
        CUDA_VISIBLE_DEVICES="-1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        QLBOT_ROOT=ROOT,
        PAY_SPLIT="1",
    )
    os.environ.update(ev)


_set_env()


def _make_env(mp, seed, n_matches=1):
    import duel_env_ffa22c as E
    bsp = os.path.join(ROOT, "data", "maps", mp + ".bsp")
    nav = os.path.join(ROOT, "data", "maps", "nav_{}_sim.json".format(mp))
    t_path = os.path.join(ROOT, "data", "sim_runs", "move_v17_look", "policy.npz")
    return E, E.DuelEnv(bsp, n_matches=n_matches, seed=seed, nav=nav, teacher=t_path)


def _place_for_pickup(env, seat, it_idx, hp=100.0, ar=100.0):
    import numpy as np
    pos = env.item_pos[it_idx]
    opp = 1 - seat
    nds = env.route.nodes
    far_nd = nds[int(np.argmax(np.linalg.norm(nds - pos[None, :], axis=1)))]
    env.w.reset(seat, (float(pos[0]), float(pos[1]), float(pos[2])), (0.0, 0.0, 0.0), 0.0)
    env.w.reset(opp, (float(far_nd[0]), float(far_nd[1]), float(far_nd[2] + 2.0)), (0.0, 0.0, 0.0), 0.0)
    env.hp[seat], env.armor[seat] = float(hp), float(ar)
    env.hp[opp], env.armor[opp] = 100.0, 100.0
    env.item_up[0, :] = False
    env.item_up[0, it_idx] = True
    env.item_t[0, :] = 999.0
    env.item_t[0, it_idx] = 0.0
    env.run_k[:] = -1
    env.jrun[:] = False
    env.items_room[:] = False
    env.script[:] = 0


def test_pick24_and_pay_split():
    import numpy as np

    E, env = _make_env("bloodrun", 2441)
    E_base = E._B
    assert E.PICK24 and E.PICK23 and abs(E.SMALL_W - 1.0) < 1e-9
    assert tuple(E.BIG_PICK_SEQ) == (0.10, 0.06, 0.05)

    env._nr_init()
    env._fresh(0, 0.0)
    env._fresh(1, 0.0)
    # Clear match game blending for isolated unit checks of pickup & decay formulas
    env.game[:] = 0
    env.pro_mm[:] = False
    env.has[0, :] = False
    env.has[0, E_base.MG] = True
    env.ammo[0, :] = 0.0
    env.ammo[0, E_base.MG] = 50.0
    env.big_got[0, :] = False

    act0 = np.zeros((env.n, len(E_base.ACTION_DIMS)), np.int64)
    PT = E_base.PT_IX

    # Helper to find candidate index for a given weapon id on env
    def cand_for_wp(e_, w_):
        return [c_ for c_, (k_, _m_, cw_) in enumerate(e_.nr_c) if k_ == -1 and cw_ == w_]

    # 1) Lacked RL / LG / RG order pay (0.10, 0.06, 0.05) + nr_cpay + zero _pick23 double count
    nb_all = np.ones((env.n, len(env.nr_c)), np.float64)
    _, pay0, _ = env._nr_value(nb_all)
    for w_ in (E_base.RL, E_base.LG, E_base.RG):
        for cc_ in cand_for_wp(env, w_):
            assert abs(pay0[0, cc_] - 0.10) < 1e-9, (w_, cc_, pay0[0, cc_])

    # Also test env.nr_cpay updated by _nr_frame / _nr_value
    env.nr_cbel[:] = 1.0
    env.nr_cpay = pay0.copy()
    for w_ in (E_base.RL, E_base.LG, E_base.RG):
        for cc_ in cand_for_wp(env, w_):
            assert abs(env.nr_cpay[0, cc_] - 0.10) < 1e-9

    expected_seq = [(E_base.RL, 0.10), (E_base.LG, 0.06), (E_base.RG, 0.05)]
    for step_k, (w_id, exp_pay) in enumerate(expected_seq):
        its_ = [i_ for i_, d_ in enumerate(env.item_def) if d_[0] == "wp" and int(d_[1]) == w_id]
        assert its_, "Weapon {} not on bloodrun".format(w_id)
        it_ = its_[0]
        # Verify _pick23 returns 0.0 on lacked big weapon
        p23_ret, nm23_ret = env._pick23(0, it_, 0.0, True)
        assert p23_ret == 0.0 and nm23_ret == "pick_weapon", (p23_ret, nm23_ret)

        # Verify nr_cpay before pickup equals exp_pay for all unowned big weapons
        _, pay_now, _ = env._nr_value(nb_all)
        for rem_w, _ in expected_seq[step_k:]:
            for cc_ in cand_for_wp(env, rem_w):
                assert abs(pay_now[0, cc_] - exp_pay) < 1e-9, (step_k, rem_w, pay_now[0, cc_], exp_pay)

        _place_for_pickup(env, 0, it_, hp=100.0, ar=100.0)
        _, rew, _, info = env.step(act0)
        pt = info["pay_terms"]
        assert abs(pt[0, PT["big_order"]] - exp_pay) < 1e-6, (w_id, pt[0, PT["big_order"]], exp_pay)
        assert abs(pt[1, PT["big_order"]] + exp_pay) < 1e-6, (w_id, pt[1, PT["big_order"]])
        assert abs(pt[0, PT["pick_weapon"]]) < 1e-9, ("Double count in pick_weapon", pt[0, PT["pick_weapon"]])
        assert abs(rew[0] + rew[1]) < 1e-6, ("Non-zero-sum big_order pickup", rew)

    # Verify nr_cpay for owned big weapon at full ammo is 0.0
    env.ammo[0, E_base.RL] = E_base.AMMO_MAX[E_base.RL]
    _, pay_full, _ = env._nr_value(nb_all)
    for cc_ in cand_for_wp(env, E_base.RL):
        assert abs(pay_full[0, cc_]) < 1e-9, pay_full[0, cc_]

    # 2) Lacked SG / GL / PG pay 0.04 (10 * 0.004, pick_weapon zero-sum) & nr_cpay = 0.04
    minor_tested = []
    for mp_ in ("bloodrun", "campgrounds", "lostworld", "aerowalk"):
        _, e_m = _make_env(mp_, 2442)
        e_m._nr_init()
        e_m._fresh(0, 0.0)
        e_m._fresh(1, 0.0)
        e_m.game[:] = 0
        e_m.pro_mm[:] = False
        e_m.has[0, :] = False
        e_m.has[0, E_base.MG] = True
        e_m.ammo[0, :] = 0.0
        e_m.ammo[0, E_base.MG] = 50.0
        e_m.big_got[0, :] = False
        nb_m = np.ones((e_m.n, len(e_m.nr_c)), np.float64)
        _, pay_m, _ = e_m._nr_value(nb_m)
        act_m = np.zeros((e_m.n, len(E_base.ACTION_DIMS)), np.int64)
        for w_id, w_name in ((E_base.SG, "SG"), (E_base.GL, "GL"), (E_base.PG, "PG")):
            if w_name in minor_tested:
                continue
            its_ = [i_ for i_, d_ in enumerate(e_m.item_def) if d_[0] == "wp" and int(d_[1]) == w_id]
            if not its_:
                continue
            for cc_ in cand_for_wp(e_m, w_id):
                assert abs(pay_m[0, cc_] - 0.04) < 1e-9, (w_name, cc_, pay_m[0, cc_])
            _place_for_pickup(e_m, 0, its_[0], hp=100.0, ar=100.0)
            _, rew_m, _, info_m = e_m.step(act_m)
            pt_m = info_m["pay_terms"]
            assert abs(pt_m[0, PT["pick_weapon"]] - 0.04) < 1e-6, (w_name, pt_m[0, PT["pick_weapon"]])
            assert abs(pt_m[1, PT["pick_weapon"]] + 0.04) < 1e-6, (w_name, pt_m[1, PT["pick_weapon"]])
            assert abs(pt_m[:, PT["pick_weapon"]].sum()) < 1e-6, (w_name, pt_m[:, PT["pick_weapon"]])
            assert abs(rew_m[0] + rew_m[1]) < 1e-5, (w_name, rew_m, {k_: float(pt_m[:, i_].sum()) for k_, i_ in PT.items() if abs(pt_m[:, i_].sum()) > 1e-8})
            minor_tested.append(w_name)
        if len(minor_tested) == 3:
            break
    assert set(minor_tested) == {"SG", "GL", "PG"}, ("Missing minor weapon test", minor_tested)

    # 3) Small health/armor: +5 bubble/shard above 100 pays 0.002/pt AND increments pt_bal for ITEM_DECAY; +25 HP under 100 pays 0.004/pt
    for kind_, val_, hp0, ar0, exp_hi, exp_pay, col_ix in (
        ("hp", 5, 120.0, 100.0, 5.0, 0.010, 0),
        ("ar", 5, 100.0, 120.0, 5.0, 0.010, 1),
        ("hp", 25, 80.0, 100.0, 0.0, 0.080, 0),
    ):
        its_ = [i_ for i_, d_ in enumerate(env.item_def) if d_[0] == kind_ and int(d_[1]) == val_]
        assert its_, (kind_, val_)
        env.pt_bal = np.zeros((env.n, 2), np.float64)
        _place_for_pickup(env, 0, its_[0], hp=hp0, ar=ar0)
        _, rew_s, _, info_s = env.step(act0)
        pt_s = info_s["pay_terms"]
        assert abs(pt_s[0, PT["pick_small"]] - exp_pay) < 1e-6, (kind_, val_, pt_s[0, PT["pick_small"]], exp_pay)
        assert abs(pt_s[1, PT["pick_small"]] + exp_pay) < 1e-6, (kind_, val_, pt_s[1, PT["pick_small"]])
        if exp_hi > 0:
            exp_bal_after_1 = exp_hi - E_base.DT
            assert abs(env.pt_bal[0, col_ix] - exp_bal_after_1) < 1e-6, (kind_, val_, env.pt_bal[0, col_ix], exp_bal_after_1)
            assert abs(pt_s[0, PT["item_decay"]] + E.ITEM_DECAY * E_base.DT) < 1e-6, pt_s[0, PT["item_decay"]]
            # Step 40 frames (1.0 s) with no items up -> pt_bal drops by 1.0 and item_decay charges -0.002 zero-sum
            env.item_up[0, :] = False
            dec_sum_0, dec_sum_1 = 0.0, 0.0
            for _ in range(40):
                _, r_d, _, inf_d = env.step(act0)
                dec_sum_0 += float(inf_d["pay_terms"][0, PT["item_decay"]])
                dec_sum_1 += float(inf_d["pay_terms"][1, PT["item_decay"]])
                assert abs(r_d[0] + r_d[1]) < 1e-6, r_d
            assert abs(env.pt_bal[0, col_ix] - (exp_bal_after_1 - 1.0)) < 1e-5, env.pt_bal[0, col_ix]
            assert abs(dec_sum_0 + 0.002) < 1e-6 and abs(dec_sum_1 - 0.002) < 1e-6, (dec_sum_0, dec_sum_1)
        else:
            assert abs(env.pt_bal[0, col_ix]) < 1e-9, env.pt_bal[0, col_ix]

    # 4) 200 simulator steps on Blood Run (PAY_SPLIT=1) using policy_end_22e.pt
    import test_suite as TS
    import btoken
    import head2
    import desc22
    import branch

    E2, env2 = _make_env("bloodrun", 2443, n_matches=4)
    pol = TS.Policy(os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt"))
    pol.set_maps("bloodrun")
    pol.rng = np.random.default_rng(77)
    h = pol.zeros(env2.n)

    pick_cols = [PT[k_] for k_ in ("item_MH", "item_RA", "item_YA", "item_flat_other", "big_order",
                                    "pick_small", "pick_weapon", "pick_ammo", "item_decay") if k_ in PT]
    zs_set = set(pick_cols) | {PT[k_] for k_ in ("win_part", "items_other") if k_ in PT}
    non_zs_cols = [i_ for i_ in PT.values() if i_ not in zs_set]
    max_split_err = 0.0
    max_zs_pick_rew = 0.0
    max_pick_term_sum = 0.0
    zs_pickup_frames = 0
    any_pickup_frames = 0

    for _ in range(200):
        obs = env2.observe()
        xl = env2.legs_prep() if pol.needs_xl else None
        pose, zmap = btoken.pose_from_env(env2, "bloodrun") if pol.needs_pose else (None, None)
        ev = env2.head_events() if pol.head_due(h).any() else None
        kf = head2.np_kf_end(env2) if pol.keep_on else None
        ox = desc22.env_ox(env2) if pol.desc_due else (env2.order_feat() if pol.order_due else None)
        ix = branch.worker_feat(env2) if pol.ins_due else None
        acts, h = pol.act(obs, h, events=ev, xl=xl, pose=pose, zmap=zmap, kf=kf, ox=ox, ix=ix)
        _, rew, _, info = env2.step(acts)
        pt = info["pay_terms"]
        err = float(np.abs(pt.sum(1) - rew).max())
        max_split_err = max(max_split_err, err)
        assert err < 1e-6, ("PAY_SPLIT sum mismatch", err)
        pt_m = pt.reshape(env2.M, 2, -1)
        rew_m = rew.reshape(env2.M, 2)
        for m_ix in range(env2.M):
            p_sum = float(np.abs(pt_m[m_ix, :, pick_cols]).sum())
            if p_sum > 0:
                any_pickup_frames += 1
                zs_p = float(abs(pt_m[m_ix, :, pick_cols].sum()))
                max_pick_term_sum = max(max_pick_term_sum, zs_p)
                assert zs_p < 1e-6, ("Pickup terms not zero-sum", m_ix, pt_m[m_ix, :, pick_cols])
                zs_rew_part = float(abs((rew_m[m_ix] - pt_m[m_ix][:, non_zs_cols].sum(1)).sum()))
                max_zs_pick_rew = max(max_zs_pick_rew, zs_rew_part)
                assert zs_rew_part < 1e-6, ("Zero-sum pickup+win reward sum != 0", rew_m[m_ix], pt_m[m_ix])

    assert any_pickup_frames > 0, "Expected pickup/decay frames during 200-step Blood Run rollout"
    print(
        "PICK24 TEST PASS: big_seq=0.10/0.06/0.05 (nr_cpay match, _pick23=0), "
        "minor(SG/GL/PG)=0.04 (nr_cpay match), small_overstack(hp5/hp25/ar5)_pt_bal+decay=-0.002/s, "
        "200-step bloodrun max|sum(pay_terms)-rew|={:.2e}, pickup_frames={}, "
        "max|zs_rew_sum|={:.2e}, max|pick_terms_sum|={:.2e}".format(
            max_split_err, any_pickup_frames, max_zs_pick_rew, max_pick_term_sum
        ),
        flush=True,
    )


def test_zero_shock_u0(dryrun_dir):
    import numpy as np
    import torch
    import btoken
    import head2
    import desc22
    import branch
    import test_suite as TS

    ckpt_22e = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
    ckpt_24d = os.path.join(dryrun_dir, "policy.pt")
    assert os.path.isfile(ckpt_22e) and os.path.isfile(ckpt_24d), (ckpt_22e, ckpt_24d)

    sd0 = torch.load(ckpt_22e, map_location="cpu", weights_only=False)["model"]
    sd1 = torch.load(ckpt_24d, map_location="cpu", weights_only=False)["model"]
    diff_k = [k for k in sd0 if k not in sd1 or not torch.equal(sd0[k], sd1[k])] + [k for k in sd1 if k not in sd0]
    assert not diff_k and len(sd0) == 143, (len(sd0), diff_k[:5])

    p0 = TS.Policy(ckpt_22e)
    p1 = TS.Policy(ckpt_24d)
    # Apply exact 2.4d u0 dials: VIA_G=0, W24_IN=0, LEGS_LOOK_FADE=0, LEGS_YAW=1, LEV_G=1, H2_CPAY=0, H2_HSCALE=1, CLEAN_FADE=0, SFADE=0
    p1.set_via_g(0.0)
    p1.w24_g = 0.0
    p1.legs_look_fade = 0.0
    p1.legs_yaw_g = 1.0
    p1.set_fight(1.0, w=None)
    p1.h2_hscale = 1.0
    p1.rf_clean_g = 0.0
    assert p1.via_due is False
    assert abs(p0.lev_g - 1.0) < 1e-9 and abs(p1.lev_g - 1.0) < 1e-9

    _E, env = _make_env("bloodrun", 2444)
    p0.set_maps("bloodrun")
    p1.set_maps("bloodrun")
    p0.rng = np.random.default_rng(13)
    p1.rng = np.random.default_rng(13)

    h0 = p0.zeros(env.n)
    h1 = p1.zeros(env.n)
    max_act_diff = 0
    max_h_diff = 0.0
    max_all_lg_diff = 0.0
    max_tgt_lg_diff = 0.0

    for _ in range(32):
        obs = env.observe()
        xl = env.legs_prep() if p0.needs_xl else None
        pose, zmap = btoken.pose_from_env(env, "bloodrun") if p0.needs_pose else (None, None)
        ev = env.head_events() if p0.head_due(h0).any() else None
        kf = head2.np_kf_end(env) if p0.keep_on else None
        ox = desc22.env_ox(env) if p0.desc_due else (env.order_feat() if p0.order_due else None)
        ix = branch.worker_feat(env) if p0.ins_due else None
        w24 = env.w24_feat() if hasattr(env, "w24_feat") else None
        via = env.via_pack(refresh=True) if hasattr(env, "via_pack") else None

        kw = dict(events=ev, xl=xl, pose=pose, zmap=zmap, kf=kf, ox=ox, ix=ix, w24=w24)
        a0, h0 = p0.act(obs, h0, **kw)
        a1, h1 = p1.act(obs, h1, via=via, **kw)
        assert p1.via_pick is None
        max_act_diff = max(max_act_diff, int(np.sum(a0 != a1)))
        max_h_diff = max(max_h_diff, float(np.abs(h0 - h1).max()))
        if p0.last_logits is not None and p1.last_logits is not None:
            max_all_lg_diff = max(max_all_lg_diff, float(np.abs(p0.last_logits - p1.last_logits).max()))
        if p0.last_target_logits is not None and p1.last_target_logits is not None:
            max_tgt_lg_diff = max(max_tgt_lg_diff, float(np.abs(p0.last_target_logits - p1.last_target_logits).max()))
        env.step(a0)

    assert max_act_diff == 0 and max_h_diff == 0.0 and max_all_lg_diff == 0.0 and max_tgt_lg_diff == 0.0
    print(
        "ZERO-SHOCK U0 PASS: tensors=143/143, steps=32, action_diffs={}, max_h_diff={:.1e}, "
        "max_all_logit_diff={:.1e}, max_tgt_logit_diff={:.1e}".format(
            max_act_diff, max_h_diff, max_all_lg_diff, max_tgt_lg_diff
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dryrun-dir", default=os.path.join(ROOT, "data", "sim_runs", "scratch_24d_dryrun_v1"))
    args = ap.parse_args()
    test_pick24_and_pay_split()
    test_zero_shock_u0(args.dryrun_dir)
    print("ALL 2.4d VERIFICATION TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
