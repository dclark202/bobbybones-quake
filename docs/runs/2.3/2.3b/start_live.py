"""2.3b's live.json at the start: 2.2e's last live.json (the values 2.2e played at its end: its ramp's H2_WADD 0, FGT_GATE 0, RDRILL_P 0, aim4's live
names, the lever's LEV_G 1, RAIL_PICK_PAY 0, RAIL_FAR_PAY 0.2, ...), with 2.3b's two live names: RACE_P (the races' share of the playing time, held for the
run) and RACE_OWN 0 (change 13: the item picker's travel times stay the walker's). RDRILL_P must be 0 (the rail drill off).
Refuses (exit 1) when 2.2e's file is not at the values 2.2e ended with, or already has a race name.
    python docs/runs/2.3/2.3b/start_live.py <2.2e's live.json> <out live.json> --race-p P"""
import json
import sys

ENDED_22E = (("H2_WADD", 0.0), ("FGT_GATE", 0.0), ("RDRILL_P", 0.0), ("LEV_G", 1.0), ("RAIL_PICK_PAY", 0.0), ("RAIL_FAR_PAY", 0.2), ("AIM3_SIZE_A", 0.0),
             ("AIM3_SIZE_B", 0.49), ("AIM3_PURSUIT_TAU", 0.1), ("DMG_TAKEN_W", 0.9), ("DMG_REWARD", 0.005), ("WIN_ADD", 0.33), ("INTENT_HOLD", 8.0),
             ("COST_FIRE_W", 0.0), ("HABIT_P", 0.0), ("INTENT_TEACH_W", 0.0), ("H2_WPG", 0.0), ("HELD_G", 1.0), ("PULL_G", 2.0), ("CONTEST_W", 0.0),
             ("CEDE_W", 0.0), ("RAIL_LINE_PAY", 0.0), ("NEAR_PAY", 0.0))


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    rp_ = float(sys.argv[sys.argv.index("--race-p") + 1])
    assert 0.0 < rp_ <= 0.6, rp_
    d = json.load(open(args[0], encoding="utf-8"))
    for k_, v_ in ENDED_22E:
        if k_ not in d or abs(float(d[k_]) - v_) > 1e-6:
            raise SystemExit("2.2e's live.json has {} = {}, not {} (2.2e's end): not made".format(k_, d.get(k_), v_))
    old_ = [k_ for k_ in ("RACE_P", "RACE_OWN") if k_ in d]
    if old_:
        raise SystemExit("2.2e's live.json already has {}: not made".format(old_))
    d["RACE_P"] = rp_
    d["RACE_OWN"] = 0.0
    print("2.3b's live names at the start: RACE_P {}, RACE_OWN 0; every other value as 2.2e's last file ({} names; RDRILL_P 0, H2_WADD 0, FGT_GATE 0, "
          "LEV_G 1 as 2.2e ended)".format(rp_, len(d)))
    json.dump(d, open(args[1], "w", encoding="utf-8"), indent=1)
    print("written: " + args[1])


if __name__ == "__main__":
    main()
