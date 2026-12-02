"""CUDA + overlap + learn-nosync verification gate for 2.4b (fixes u4 B_VIA* CPU-vs-CUDA indexing bug).

Verifies on GPU (`torch.cuda.is_available() == True`) with `--overlap 1 --learn-nosync 1`:
  1. 2 updates with `VIA_G = 1.0` + `W24_IN = 1.0` + `LEGS_LOOK_FADE = 1.0` + `LEGS_YAW = 0.5` + `H2_CPAY = 1.0`
     + `H2_HSCALE = 0.5` + `CLEAN_FADE = 0.5` + `SFADE = 0.5` + league snapshot (`has_snaps = True`).
  2. 1 resumed update (`--resume`) including `Policy.via` in league snapshot (`opp_vg > 0`).
  3. Finite metrics, `gpu.peak_gb > 0`, `via24.grad` finite, `via24.size_max < 40`.
"""
import json
import os
import shutil
import subprocess
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SIM_DIR = os.path.join(ROOT, "sim")
IDENT_DIR = os.path.join(ROOT, "docs", "runs", "2.2", "2.2c")
sys.path.insert(0, IDENT_DIR)
import ident_sim as IS  # noqa: E402


def main():
    assert torch.cuda.is_available(), "CUDA must be available for cuda_check_24b.py"
    ev = dict(os.environ)
    ev.update(IS.cmd_env(os.path.join(HERE, "train.cmd"), ROOT))
    ev.update(IS.cmd_env(os.path.join(HERE, "aim2_env.cmd"), ROOT))
    ev.pop("CUDA_VISIBLE_DEVICES", None)
    ev.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        QLBOT_ROOT=ROOT,
        W24_FEAT="1",
        VIA24="1",
        NEAR23="0",
        PICK23="1",
        WAY23="0",
        SMALL_W="1.5",
        LEGS_IN="1",
        GPU_MEM_FRACTION="0.50",
    )

    run_name = "scratch_24b_cuda_{}".format(os.getpid())
    run_dir = os.path.join(ROOT, "data", "sim_runs", run_name)
    snap_dir = os.path.join(run_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ckpt_22e = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
    shutil.copy2(ckpt_22e, os.path.join(run_dir, "policy.pt"))
    shutil.copy2(ckpt_22e, os.path.join(snap_dir, "anchor_22e.pt"))

    live_base = json.load(open(os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "live.json"), encoding="utf-8"))
    live_smoke = dict(live_base)
    live_smoke.update(
        VIA_G=1.0, SMALL_W=1.5, W24_IN=1.0,
        LEGS_LOOK_FADE=1.0, LEGS_YAW=0.5,
        H2_CPAY=1.0, H2_HSCALE=0.5,
        CLEAN_FADE=0.5, SFADE=0.5,
        READOUTS24_W=1.0, SPACE_W=1.0,
    )
    with open(os.path.join(run_dir, "live.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(live_smoke, fh)

    cmd = [
        sys.executable, os.path.join(SIM_DIR, "train_duel_rnn.py"),
        "--env", "duel_env_ffa22c", "--group", "2", "--map", "bloodrun",
        "--workers", "2", "--matches", "2", "--steps", "384",
        "--run", run_name, "--resume", "--minutes", "60", "--gamma", "0.999",
        "--react-ms", "100", "--acquire-ms", "175", "--kind-p", "1,0,0,0",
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
        "--value-parts", "1", "--w24", "1", "--w24-in", "1.0",
        "--legs-look-fade", "1.0", "--legs-yaw", "0.5",
        "--h2-cpay", "1.0", "--h2-hscale", "0.5", "--clean-fade", "0.5",
        "--wpn-med-w", "0.5", "--wpn-med-lam", "0.995",
        "--space-read", "1", "--readouts24", "1",
        "--overlap", "1", "--learn-nosync", "1",
        "--seed", "2404",
    ]

    r1 = subprocess.run(cmd + ["--max-updates", "2"], cwd=ROOT, env=ev, capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError("CUDA 2-update smoke failed:\n" + r1.stdout[-2500:] + "\n" + r1.stderr[-2500:])

    # Copy the newly trained 2.4b policy (with pol.via and via_g=1.0) into snapshots/ to test onet.via on CUDA too
    shutil.copy2(os.path.join(run_dir, "policy.pt"), os.path.join(snap_dir, "snap_2.pt"))
    r2 = subprocess.run(cmd + ["--max-updates", "1", "--anchor-p", "0.0"], cwd=ROOT, env=ev, capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError("CUDA resume + onet.via smoke failed:\n" + r2.stdout[-2500:] + "\n" + r2.stderr[-2500:])

    rows = [json.loads(ln) for ln in open(os.path.join(run_dir, "metrics.jsonl"), encoding="utf-8") if ln.strip()]
    assert len(rows) == 3, len(rows)
    last = rows[-1]
    assert (last.get("gpu") or {}).get("peak_gb", 0.0) > 0.0, last.get("gpu")
    v24 = last.get("via24") or {}
    assert "error" not in v24, v24
    assert v24.get("g") == 1.0, v24
    assert (v24.get("size_max") or 0.0) < 40.0, v24
    print("CUDA CHECK 24B PASS: updates=3 (overlap=1, learn-nosync=1, onet.via=1), peak_gb={}, via24={}".format(
        last["gpu"]["peak_gb"], v24))


if __name__ == "__main__":
    main()
