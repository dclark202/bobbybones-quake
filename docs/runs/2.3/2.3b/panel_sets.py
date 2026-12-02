"""2.3b: the checks' play settings (PANEL_SETS: tools/run/panel.py lays them over tools/run/check_sets.json for every check, panel and self-play log),
one definition for start.ps1, check_time.py and game_settings.py. aim4 (tools/aim2_levels.py TABLE4 default), the switches 2.2e's checks carried, and
2.3b's game side: AUTO_HOP=0 and the run's KEY_RATE (both seats).
CHANGED FROM 2.2e's AND 2.3a's CHECKS: KEEP_ZONE=1 and KEEP_SIG=1 are OUT. They are PLAY_VARS (they change what a network is given: the keep choice
split by zone, the target's change signals) and neither 2.2e's nor 2.3b's training sets them (train.cmd has no such line; the live file has none; 2.2e's
end's env_vars have none), so the checks of 2.2e and 2.3a played both networks under two switches neither was trained with (game_settings.py found it).
    python docs/runs/2.3/2.3b/panel_sets.py <KEY_RATE>   (prints the string)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
KEEP = ("AIM_LEVEL,PERCEPT_SPEED,AIM2,AIM2_SPLIT,AIM2_FOCUS,AIM2_FLINCH,PERCEPT_SIGMA,PERCEPT_TAU,SURPRISE_MS,MOTOR_NOISE,MOTOR_BASE,AIM2_W,AIM2_SPLIT_W,"
        "AIM2_FOCUS_GAIN,AIM2_FOCUS_SIG,AIM2_C_SLIP,AIM2_S0,AIM2_CAP_SLIP,AIM2_C_ECC,AIM2_E0,AIM2_CAP_ECC,FLINCH_PER_DMG,FLINCH_MAX,FLINCH_TAU,VEL_DELAY_MS,"
        "VEL_WEBER,RANGE_WEBER,AIM3,AIM3_W,AIM3_SIZE_A,AIM3_SIZE_B,AIM3_PURSUIT_TAU,AIM3_PURSUIT_GAIN,AIM3_FIX_TAU,AIM3_LEAD,AIM3_RELOAD").split(",")


def panel(key_rate):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import aim2_levels as A
    r_, q_, e_ = A.TABLE4["default"]
    d_ = dict(A.COMMON, **e_)
    return (",".join("{}={}".format(k, d_[k]) for k in KEEP) + ",KNOCK_QL=1,KNOCK_NOW=1,FIGHT=1,OUT_LIVE=1.5,AHEAD_IN=1,AUTO_HOP=0,KEY_RATE={:g}".format(
        float(key_rate)))


if __name__ == "__main__":
    print(panel(sys.argv[1]))
