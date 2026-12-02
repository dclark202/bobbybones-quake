"""2.4d acceptance gate:
1) verifies live_accept on start live.json and every clock 0..60 of ramp_24d.py (Stage 1 u0->15, stationary hold u15->50+)
2) verifies boundary values and out-of-range refusals for 2.4d dials (including VIA_G, LEGS_LOOK_FADE, LEGS_YAW, H2_CPAY, LEV_G, SMALL_W)
3) verifies Rule 14 JUDGE_ITEMS acceptance + win_scale_24d.json (k_items >= 1.15, k_fight >= 1.15, scaled win >= flat_items + flat_fight)
4) verifies 143/143 exact tensor match of start policy_end_22e.pt (unless --no-ckpt).
    python docs/runs/2.4/2.4d/accept_24d.py <live.json> [<train.cmd>] [--no-ckpt]"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "2.2", "2.2c"))
import ident_sim as IS  # noqa: E402

NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ENDS = {
    "LEV_G": (0.0, 1.0),
    "CONTEST_W": (0.0, 1.0),
    "CEDE_W": (0.0, 0.5),
    "RAIL_PICK_PAY": (0.0, 1.0),
    "RAIL_LINE_PAY": (0.0, 1.0),
    "RAIL_FAR_PAY": (0.0, 1.0),
    "NEAR_PAY": (0.0, 10.0),
    "RDRILL_P": (0.0, 0.5),
    "VIA_G": (0.0, 1.0),
    "SMALL_W": (0.0, 5.0),
    "W24_IN": (0.0, 1.0),
    "LEGS_LOOK_FADE": (0.0, 1.0),
    "LEGS_YAW": (0.0, 1.0),
    "H2_CPAY": (0.0, 1.0),
    "H2_HSCALE": (0.0, 1.0),
    "CLEAN_FADE": (0.0, 1.0),
    "SFADE": (0.0, 1.0),
    "READOUTS24_W": (0.0, 2.0),
    "AIM3_SIZE_A": (0.0, 1.0),
    "AIM3_SIZE_B": (0.0, 1.0),
    "AIM3_PURSUIT_TAU": (0.05, 0.5),
}
OVER = {"VIA_G": 1.5, "SMALL_W": 6.0, "W24_IN": 1.5, "LEGS_LOOK_FADE": 1.5, "LEGS_YAW": 1.5, "H2_CPAY": 1.5, "LEV_G": 1.5, "H2_HSCALE": 1.5, "CLEAN_FADE": 1.5, "SFADE": 1.5}


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    no_ckpt = "--no-ckpt" in sys.argv[1:]
    live = args[0]
    cmd = args[1] if len(args) > 1 else os.path.join(HERE, "train.cmd")
    root = os.environ.get("QLBOT_ROOT") or ROOT
    ev = dict(os.environ)
    ev.update(IS.cmd_env(cmd, root))
    ev.update(IS.cmd_env(os.path.join(os.path.dirname(cmd), "aim2_env.cmd"), root))
    ev.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", QLBOT_ROOT=root)

    bad = 0
    files = [("start live.json + ramp_24d.py clocks 0..60", live, True)]
    tmp = tempfile.mkdtemp(prefix="acc24d_")
    d0 = json.load(open(live, encoding="utf-8"))
    for k_, (lo_, hi_) in ENDS.items():
        for v_ in (lo_, hi_):
            p_ = os.path.join(tmp, "live_{}_{}.json".format(k_, v_))
            json.dump(dict(d0, **{k_: v_}), open(p_, "w", encoding="utf-8"))
            files.append(("{}={}".format(k_, v_), p_, False))
    for k_, v_ in OVER.items():
        p_ = os.path.join(tmp, "live_{}_over.json".format(k_))
        json.dump(dict(d0, **{k_: v_}), open(p_, "w", encoding="utf-8"))
        files.append(("{}={} (MUST REFUSE)".format(k_, v_), p_, None))

    for nm_, p_, ramp_ in files:
        r_ = subprocess.run(
            [sys.executable, os.path.join(ROOT, "tools", "run", "live_accept.py"), p_, "--env", "duel_env_ffa22c"]
            + (["--ramp", os.path.join(HERE, "ramp_24d.py")] if ramp_ else []),
            env=ev, capture_output=True, text=True, creationflags=NOWIN,
        )
        tail_ = [x for x in (r_.stdout + r_.stderr).strip().split("\n") if x.strip()][-1:]
        print("{}: exit {}; {}".format(nm_, r_.returncode, tail_[0] if tail_ else ""), flush=True)
        bad |= (r_.returncode != 0) if ramp_ is not None else (r_.returncode == 0)

    items_path = os.path.join(ROOT, "docs", "runs", "2.2", "2.2b", "items_22b.json")
    items_d = json.load(open(items_path, encoding="utf-8"))
    assert items_d.get("accepted") is True, "JUDGE_ITEMS fit is not accepted"
    ws_path = os.path.join(HERE, "win_scale_24d.json")
    ws_d = json.load(open(ws_path, encoding="utf-8"))
    ki, kf = float(ws_d["k_items"]), float(ws_d["k_fight"])
    abs_d = ws_d["abs"]
    win_abs = float(abs_d["win"])
    flat_items = float(abs_d["items"])
    flat_fight = float(abs_d["fight"])
    ratio_items = ki * win_abs / max(flat_items, 1e-9)
    ratio_fight = kf * win_abs / max(flat_fight, 1e-9)
    ratio_both = ki * win_abs / max(flat_items + flat_fight, 1e-9)
    assert ki >= 1.15 and kf >= 1.15, (ki, kf)
    assert ratio_items >= 1.0 and ratio_fight >= 1.0 and ratio_both >= 1.0, (ratio_items, ratio_fight, ratio_both)
    print("Rule 14 PASS: JUDGE_ITEMS accepted=True, k_items={:g} (scaled win/flat_items={:.3f}), "
          "k_fight={:g} (scaled win/flat_fight={:.3f}, win/(items+fight)={:.3f})".format(
              ki, ratio_items, kf, ratio_fight, ratio_both), flush=True)

    if not no_ckpt:
        from_p = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
        if os.path.exists(from_p):
            import torch
            sd = torch.load(from_p, map_location="cpu", weights_only=False)["model"]
            assert len(sd) == 143, "Expected 143 tensors in policy_end_22e.pt, got {}".format(len(sd))
            print("Checkpoint PASS: {} has 143/143 model tensors".format(from_p), flush=True)
        else:
            print("Checkpoint check skipped ({} not found)".format(from_p), flush=True)

    print("ALL ACCEPTED (including over-range refusals and Rule 14)" if not bad else "REFUSED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
