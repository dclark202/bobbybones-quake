"""2.3c's live.json at the start: 2.2e's last live.json (the values 2.2e played at its end: its ramp's H2_WADD 0, FGT_GATE 0, RDRILL_P 0, aim4's live
names, the lever's LEV_G 1, RAIL_PICK_PAY 0, RAIL_FAR_PAY 0.2, ...), with 2.3c's two live names: NEAR_ROWS 0 (change 1: the nearby rows shut at the
start; ramp_23c.py opens them over updates 0 to 10) and SMALL_W 1 (change 2). RDRILL_P must be 0 (the rail drill off).
Refuses (exit 1) when 2.2e's file is not at the values 2.2e ended with, or already has a 2.3c name.
    python docs/runs/2.3/2.3c/start_live.py <2.2e's live.json> <out live.json>"""
import json
import sys

ENDED_22E = (("H2_WADD", 0.0), ("FGT_GATE", 0.0), ("RDRILL_P", 0.0), ("LEV_G", 1.0), ("RAIL_PICK_PAY", 0.0), ("RAIL_FAR_PAY", 0.2), ("AIM3_SIZE_A", 0.0),
             ("AIM3_SIZE_B", 0.49), ("AIM3_PURSUIT_TAU", 0.1), ("DMG_TAKEN_W", 0.9), ("DMG_REWARD", 0.005), ("WIN_ADD", 0.33), ("INTENT_HOLD", 8.0),
             ("COST_FIRE_W", 0.0), ("HABIT_P", 0.0), ("INTENT_TEACH_W", 0.0), ("H2_WPG", 0.0), ("HELD_G", 1.0), ("PULL_G", 2.0), ("CONTEST_W", 0.0),
             ("CEDE_W", 0.0), ("RAIL_LINE_PAY", 0.0), ("NEAR_PAY", 0.0))


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    d = json.load(open(args[0], encoding="utf-8"))
    for k_, v_ in ENDED_22E:
        if k_ not in d or abs(float(d[k_]) - v_) > 1e-6:
            raise SystemExit("2.2e's live.json has {} = {}, not {} (2.2e's end): not made".format(k_, d.get(k_), v_))
    old_ = [k_ for k_ in ("NEAR_ROWS", "SMALL_W", "RACE_P", "RACE_OWN") if k_ in d]
    if old_:
        raise SystemExit("2.2e's live.json already has {}: not made".format(old_))
    d["NEAR_ROWS"] = 0.0
    d["SMALL_W"] = 1.0
    print("2.3c's live names at the start: NEAR_ROWS 0, SMALL_W 1; every other value as 2.2e's last file ({} names; RDRILL_P 0, H2_WADD 0, FGT_GATE 0, "
          "LEV_G 1 as 2.2e ended)".format(len(d)))
    json.dump(d, open(args[1], "w", encoding="utf-8"), indent=1)
    print("written: " + args[1])


if __name__ == "__main__":
    main()
