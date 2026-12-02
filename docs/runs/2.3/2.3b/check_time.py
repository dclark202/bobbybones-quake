"""2.3b: one 200-game check timed beside the trainer (the card's "Technical": "one 200-game check timed beside the trainer (it must finish inside half
of 20 updates)"). tools/run/watch.py's own games() (the run's check, as the watcher plays it), with start.ps1's settings: both seats aim4, AUTO_HOP=0 and
the run's KEY_RATE (PANEL_SETS), the delays 100 / 175 ms, 20 games a map on ten maps (200), four maps at once with two processes each, on the checks'
cores (0x3C3C, as start.ps1 pins the watcher); the save and the control both 2.2e's end. Into data/sim_runs/scratch_23b_checktime<TAG>/watch.
    QLBOT_ROOT=<checkout> python docs/runs/2.3/2.3b/check_time.py <KEY_RATE> [TAG]"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
DATA = os.environ.get("QLBOT_ROOT") or ROOT


def main():
    kr = sys.argv[1]
    run = "scratch_23b_checktime" + (sys.argv[2] if len(sys.argv) > 2 else "")
    R0 = os.path.join(DATA, "data", "sim_runs", "duel_gru_2_2e")
    end = os.path.join(R0, "keep", "policy_end_22e.pt")
    D = os.path.join(DATA, "data", "sim_runs", run)
    os.makedirs(os.path.join(D, "watch"), exist_ok=True)
    shutil.copy2(os.path.join(R0, "live.json"), os.path.join(D, "live.json"))
    sys.path.insert(0, HERE)
    import panel_sets as PS
    panel = PS.panel(kr)                                     # (the one definition: panel_sets.py)
    os.environ.update(PANEL_SETS=panel, CHECK_DELAYS="100,175", CHECK_ALARMS="1", CTRL_PREV=end, CTRL_PREV_LABEL="the control (2.2e's end)", PANEL_RUN=run,
                      PANEL_CTRL=end, CHECK_RULE="0", CHECK_GAMES="20", CHECK_BATCH="4", PANEL_PAR="2", PANEL_PAR_BUSY="1",
                      CHECK_RACE_BASE=os.path.join(HERE, "race_base.json"), QLBOT_ROOT=DATA)
    if os.name == "nt":                                      # (the checks' cores, as the watcher: its children inherit the mask)
        import ctypes
        ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(), 0x3C3C)
    sys.argv = ["watch.py", run]
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import watch as W
    t0 = time.time()
    W.games(end, 0, end, "the control (2.2e's end)", W.live_ps())
    sec = time.time() - t0
    out = dict(seconds=round(sec, 1), minutes=round(sec / 60.0, 2), key_rate=kr, panel_sets=panel, run=run, started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)))
    rows = [json.loads(x) for x in open(os.path.join(D, "watch", "checks_prev.jsonl")) if x.strip()]
    out.update(record="{}-{}".format(rows[-1]["won"], rows[-1]["lost"]), alarms=rows[-1].get("alarms"))
    json.dump(out, open(os.path.join(D, "check_time.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
