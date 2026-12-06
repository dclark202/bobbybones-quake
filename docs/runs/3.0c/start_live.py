"""3.0c's live.json at the start (3.0b's start_live.py with 3.0c's ramp): 2.2e's last live.json (the values 2.2e played last: its end) with
3.0c's dials at their start (ramp_30c.py at clock 0: TURN_MID_G 0, DEAD_TOK_FADE 0, HB_CODIR 0, PAD_DEG 240, the new senses 0, the three
retired pays at 2.2e's values, every live aim value at aim4's: AIM3_SIZE_B 0.49 is 2.2e's own, the flinch 0 and 0.3; LEGS_RLD_G is not a dial:
the command's 0). Refuses (exit 1) when 2.2e's file is not at the values 2.2e ended with, or already has a 3.0c dial other than AIM3_SIZE_B
at its start.
    python docs/runs/3.0/3.0c/start_live.py <2.2e's live.json> <out live.json> [--clock C]
--clock C: the ramp's values at clock C instead of 0 (start.ps1 makes the ramp's end, clock 25, for the checks' settings: CHECKS)"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ramp_30c as R  # noqa: E402

ENDED_22E = (("DMG_TAKEN_W", 0.9), ("DMG_REWARD", 0.005), ("RAIL_FAR_PAY", 0.2), ("WIN_ADD", 0.33), ("INTENT_HOLD", 8.0), ("H2_WADD", 0.0),
             ("FGT_GATE", 0.0), ("RDRILL_P", 0.0), ("LEV_G", 1.0), ("AIM3_SIZE_A", 0.0), ("AIM3_SIZE_B", 0.49), ("AIM3_LEAD", 1.0), ("DODGE_G", 1.0),
             ("HELD_G", 1.0), ("PULL_G", 2.0), ("COST_FIRE_W", 0.0), ("HABIT_P", 0.0), ("INTENT_TEACH_W", 0.0))


def main():
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    for k_, v_ in ENDED_22E:
        if k_ not in d or abs(float(d[k_]) - v_) > 1e-9:
            raise SystemExit("2.2e's live.json has {} = {}, not {}: not made".format(k_, d.get(k_), v_))
    if d.get("ITEM_FLAT") != "MH:0.35,RA:0.30,YA:0.15":
        raise SystemExit("2.2e's live.json has ITEM_FLAT {}: not made".format(d.get("ITEM_FLAT")))
    clock_ = float(sys.argv[sys.argv.index("--clock") + 1]) if "--clock" in sys.argv else 0.0
    new_ = R.sched(clock_)
    old_ = [k_ for k_ in new_ if k_ in d and k_ not in R.IN_22E]
    if old_:
        raise SystemExit("2.2e's live.json already has {}: not made".format(old_))
    st_ = R.sched(0.0)
    for k_ in R.IN_22E:                                      # (the names 2.2e's file has that the ramp starts from: 2.2e's own values, at the
        if k_ in d and abs(float(d[k_]) - st_[k_]) > 1e-9:   # ramp's clock 0 whatever the clock asked)
            raise SystemExit("2.2e's live.json has {} = {}; the ramp starts it at {}: not made".format(k_, d[k_], st_[k_]))
    d.update(new_)
    json.dump(d, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
    print("3.0c's dials at clock {:g}: {}; every other value as 2.2e's last file ({} names) -> {}".format(clock_, json.dumps(new_), len(d), sys.argv[2]))


if __name__ == "__main__":
    main()
