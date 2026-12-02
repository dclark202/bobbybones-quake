"""2.3c: one 200-game check timed beside the trainer (the brief: "Time one 200-game check beside the trainer: it must finish within 20 updates").
tools/run/watch.py's own games() (the run's check, as the watcher plays it), with start.ps1's settings: both seats aim4, AUTO_HOP=0, his nearby rows
and the counters (PANEL_SETS as start.ps1 makes it), the delays 100 / 175 ms, 20 games a map on ten maps (200), four maps at once with two
processes each, on the checks' cores (0x3C3C, as start.ps1 pins the watcher). His save: <save> (a save with the rows); the control 2.2e's end.
Into data/sim_runs/scratch_23c_checktime<TAG>/watch.
    QLBOT_ROOT=<checkout> python docs/runs/2.3/2.3c/check_time.py <save> [TAG]"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.environ.get("QLBOT_ROOT") or ROOT


def panel():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import aim2_levels as A
    r, q, e = A.TABLE4["default"]
    d = dict(A.COMMON, **e)
    keep = ("AIM_LEVEL,PERCEPT_SPEED,AIM2,AIM2_SPLIT,AIM2_FOCUS,AIM2_FLINCH,PERCEPT_SIGMA,PERCEPT_TAU,SURPRISE_MS,MOTOR_NOISE,MOTOR_BASE,AIM2_W,"
            "AIM2_SPLIT_W,AIM2_FOCUS_GAIN,AIM2_FOCUS_SIG,AIM2_C_SLIP,AIM2_S0,AIM2_CAP_SLIP,AIM2_C_ECC,AIM2_E0,AIM2_CAP_ECC,FLINCH_PER_DMG,FLINCH_MAX,"
            "FLINCH_TAU,VEL_DELAY_MS,VEL_WEBER,RANGE_WEBER,AIM3,AIM3_W,AIM3_SIZE_A,AIM3_SIZE_B,AIM3_PURSUIT_TAU,AIM3_PURSUIT_GAIN,AIM3_FIX_TAU,"
            "AIM3_LEAD,AIM3_RELOAD").split(",")
    return ",".join("{}={}".format(k, d[k]) for k in keep) + ",KNOCK_QL=1,KNOCK_NOW=1,KEEP_ZONE=1,KEEP_SIG=1,FIGHT=1,OUT_LIVE=1.5,AHEAD_IN=1,AUTO_HOP=0," \
                                                             "NEAR23=1,EASY_LOG=1,STUCK_LOG=1"


def main():
    save = os.path.abspath(sys.argv[1])
    run = "scratch_23c_checktime" + (sys.argv[2] if len(sys.argv) > 2 else "")
    R0 = os.path.join(DATA, "data", "sim_runs", "duel_gru_2_2e")
    end = os.path.join(R0, "keep", "policy_end_22e.pt")
    D = os.path.join(DATA, "data", "sim_runs", run)
    os.makedirs(os.path.join(D, "watch"), exist_ok=True)
    shutil.copy2(os.path.join(R0, "live.json"), os.path.join(D, "live.json"))
    pn = panel()
    os.environ.update(PANEL_SETS=pn, CHECK_DELAYS="100,175", CHECK_ALARMS="1", CTRL_PREV=end, CTRL_PREV_LABEL="the control (2.2e's end)", PANEL_RUN=run,
                      PANEL_CTRL=end, CHECK_RULE="0", CHECK_GAMES="20", CHECK_BATCH="4", PANEL_PAR="2", PANEL_PAR_BUSY="1", QLBOT_ROOT=DATA)
    os.environ.pop("CHECK_RACE_BASE", None)
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(), 0x3C3C)
    sys.argv = ["watch.py", run]
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import watch as W
    t0 = time.time()
    W.games(save, 0, end, "the control (2.2e's end)", W.live_ps())
    sec = time.time() - t0
    out = dict(seconds=round(sec, 1), minutes=round(sec / 60.0, 2), save=save, panel_sets=pn, run=run, started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)))
    rows = [json.loads(x) for x in open(os.path.join(D, "watch", "checks_prev.jsonl")) if x.strip()]
    out.update(record="{}-{}".format(rows[-1]["won"], rows[-1]["lost"]), alarms=rows[-1].get("alarms"))
    json.dump(out, open(os.path.join(D, "check_time.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
