"""3.0c (brief item 4; 3.0b's mix_30b.py with 3.0c's module and MIX_FIRST): the round mix the command gives, read from the simulator itself under the command's environment, and the
trainer's own check of it (sim/train_duel_rnn.py ls_check_shares, fix 6359214: the module's MOMENT_P = the simulator's formula = the trainer's
live-settings path). Plain rounds = 1 - GAME_P - LATE_P - MOMENT_P of the games' time; a scripted item runner (RUNNER_P) is seated only in a
plain round. 3.0c also asks: whole games 0.75, pro starts 0.25, no fight starts, MIX_FIRST on (a match's first round by the share of time).
Exit 0 when plain rounds are 0 and the shares are those, 3 otherwise (start.ps1 refuses).
    python docs/runs/3.0/3.0c/mix_30c.py [<train.cmd>]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
sys.path.insert(0, os.path.join(ROOT, "sim"))


def main():
    import check_settings as CS
    cmd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "train.cmd")
    env, _ = CS.read_cmd(cmd)
    root = os.environ.get("QLBOT_ROOT") or ROOT
    for k, v in env.items():
        if k in ("GPU_MEM_FRACTION", "LEARN"):
            continue
        os.environ[k] = os.path.join(root, v) if v.startswith(("data\\", "docs\\")) else v
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import duel_env_ffa30c as E
    import train_duel_rnn as T
    B = E._B
    T.ls_check_shares(E, "mix_30c.py", os.environ.get)
    p = max(0.0, 1.0 - B.GAME_P - B.LATE_P - B.MOMENT_P)
    print("round mix under the command: whole games {} late {} moment starts {} (pro {} + fight {}) -> plain rounds {:.4f}; RUNNER_P {} seats a "
          "scripted item runner only in a plain round; MIX_FIRST {} (STAGGER_START {}); the trainer's check (ls_check_shares) passed".format(
              B.GAME_P, B.LATE_P, B.MOMENT_P, B.PRO_START_P, B.FIGHT_START_P, p, os.environ.get("RUNNER_P"), B.MIX_FIRST, B.STAGGER_START), flush=True)
    ok_ = p < 1e-9 and abs(B.GAME_P - 0.75) < 1e-9 and abs(B.PRO_START_P - 0.25) < 1e-9 and B.FIGHT_START_P == 0 and B.MIX_FIRST and B.STAGGER_START
    sys.exit(0 if ok_ else 3)


if __name__ == "__main__":
    main()
