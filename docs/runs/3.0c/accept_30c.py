"""3.0c (3.0b's accept_30b.py for 3.0c's command and ramp): will the trainer accept the start's live.json and every file ramp_30c.py may write?
tools/run/live_accept.py with the simulator imported under 3.0c's command's own environment (train.cmd and aim2_env.cmd: FINGER_IN, KEY_SETS,
OWN_PROJ_VIEW, DODGE_SEEN, MIX_FIRST, FIRE_HOLD 4 among them) and the ramp's dials at every clock. Then the start file with each of 3.0c's live
names at both ends of its range (the owner may set any by hand: the ramp's 22 dials and LEGS_RLD_G), and a value out of each new name's range,
which must be REFUSED. Exit 1 on any failure.
    python docs/runs/3.0/3.0c/accept_30c.py <live.json> [<train.cmd>]"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "..", "..", "2.2", "2.2c"))
import ident_sim as IS  # noqa: E402  (2.2c's: its cmd_env reads any command's `set` lines)

NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ENDS = {"TURN_MID_G": (0.0, 1.0), "SIGHT24_G": (0.0, 1.0), "RAIM_BELIEF": (0.0, 1.0), "LEGS_RLD_G": (0.0, 1.0),
        "TRAIL_RELOAD": (0.0, 1.0), "DEAD_TOK_FADE": (0.0, 1.0), "AIM2_C_SLIP": (0.0, 1.0), "AIM2_CAP_SLIP": (0.0, 10.0), "AIM2_C_ECC": (0.0, 1.0),
        "AIM2_CAP_ECC": (0.0, 10.0), "AIM2_FOCUS_SIG": (0.0, 1.0), "VEL_WEBER": (0.0, 1.0), "VEL_MIN": (0.0, 400.0), "RANGE_WEBER": (0.0, 1.0),
        "PAD_DEG": (60.0, 2000.0), "KNOW_PAY": (0.0, 2.0), "PREAIM_PAY": (0.0, 1.0), "WATCH_PAY": (0.0, 1.0),
        "HB_CODIR": (0.0, 1.0), "AIM3_SIZE_B": (0.0, 5.0), "FLINCH_PER_DMG": (0.0, 20.0), "FLINCH_MAX": (0.0, 20.0), "FLINCH_TAU": (0.01, 20.0)}   # (3.0c's five)
OVER = {"TURN_MID_G": 1.5, "PAD_DEG": 30.0, "VEL_MIN": -1.0, "SIGHT24_G": 2.0, "DEAD_TOK_FADE": 1.5,
        "HB_CODIR": 1.5, "AIM3_SIZE_B": 5.5, "FLINCH_PER_DMG": -0.1, "FLINCH_MAX": 21.0, "FLINCH_TAU": 0.0}
OVER_INT = {}


def main():
    live = sys.argv[1]
    cmd = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "train.cmd")
    root = os.environ.get("QLBOT_ROOT") or ROOT
    ev = dict(os.environ)
    ev.update(IS.cmd_env(cmd, root))
    ev.update(IS.cmd_env(os.path.join(os.path.dirname(cmd), "aim2_env.cmd"), root))
    ev.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", QLBOT_ROOT=root)
    bad = 0
    files = [("the start's live.json and the ramp's every clock", live, True)]
    tmp = tempfile.mkdtemp(prefix="acc30c_")
    d0 = json.load(open(live, encoding="utf-8"))
    for k_, (lo_, hi_) in ENDS.items():
        for v_ in (lo_, hi_):
            p_ = os.path.join(tmp, "live_{}_{}.json".format(k_, v_))
            json.dump(dict(d0, **{k_: v_}), open(p_, "w", encoding="utf-8"))
            files.append(("{} at {}".format(k_, v_), p_, False))
    over_ = []
    for k_, v_ in OVER.items():                                    # (refusals it must give: a value out of the name's range)
        p_ = os.path.join(tmp, "live_{}_over.json".format(k_))
        json.dump(dict(d0, **{k_: v_}), open(p_, "w", encoding="utf-8"))
        over_.append(("{} at {} (must be REFUSED)".format(k_, v_), p_, None))
    for k_, v_ in OVER_INT.items():                                # (not a whole number)
        p_ = os.path.join(tmp, "live_{}_half.json".format(k_))
        json.dump(dict(d0, **{k_: v_}), open(p_, "w", encoding="utf-8"))
        over_.append(("{} at {} (not whole: must be REFUSED)".format(k_, v_), p_, None))
    for nm_, p_, ramp_ in files + over_:
        r_ = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "run", "live_accept.py"), p_, "--env", "duel_env_ffa30c"]
                            + (["--ramp", os.path.join(HERE, "ramp_30c.py")] if ramp_ else []), env=ev, capture_output=True, text=True, creationflags=NOWIN)
        tail_ = [x for x in (r_.stdout + r_.stderr).strip().splitlines() if x.strip()][-1:]
        print("{}: exit {}; {}".format(nm_, r_.returncode, tail_[0] if tail_ else ""), flush=True)
        bad |= (r_.returncode != 0) if ramp_ is not None else (r_.returncode == 0)
    print("ALL ACCEPTED (and every out-of-range value refused)" if not bad else "REFUSED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
