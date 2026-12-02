"""2.4d's live.json at the start: 2.2e's end live.json with 2.4d's new dials added at exact u0 zero-shock values (keeping LEV_G=1.0).
    python docs/runs/2.4/2.4d/start_live.py <2.2e's live.json> <out live.json>"""
import json
import sys

ENDED_22E = (
    ("H2_WADD", 0.0), ("FGT_GATE", 0.0), ("RDRILL_P", 0.0), ("LEV_G", 1.0),
    ("RAIL_PICK_PAY", 0.0), ("RAIL_FAR_PAY", 0.2), ("AIM3_SIZE_A", 0.0),
    ("AIM3_SIZE_B", 0.49), ("AIM3_PURSUIT_TAU", 0.1), ("DMG_TAKEN_W", 0.9),
    ("DMG_REWARD", 0.005), ("WIN_ADD", 0.33), ("INTENT_HOLD", 8.0),
    ("COST_FIRE_W", 0.0), ("HABIT_P", 0.0), ("INTENT_TEACH_W", 0.0),
    ("H2_WPG", 0.0), ("HELD_G", 1.0), ("PULL_G", 2.0), ("CONTEST_W", 0.0),
    ("CEDE_W", 0.0), ("RAIL_LINE_PAY", 0.0), ("NEAR_PAY", 0.0),
)

ADDED_24D = {
    "VIA_G": 0.0,
    "SMALL_W": 1.0,
    "W24_IN": 0.0,
    "LEGS_LOOK_FADE": 0.0,
    "LEGS_YAW": 1.0,
    "H2_CPAY": 0.0,
    "H2_HSCALE": 1.0,
    "CLEAN_FADE": 0.0,
    "SFADE": 0.0,
    "READOUTS24_W": 1.0,
    "SPACE_W": 1.0,
}


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    d = json.load(open(args[0], encoding="utf-8"))
    for k_, v_ in ENDED_22E:
        if k_ not in d or abs(float(d[k_]) - v_) > 1e-6:
            raise SystemExit("2.2e live.json has {} = {}, expected {}: refused".format(k_, d.get(k_), v_))
    dup_ = [k_ for k_ in ADDED_24D if k_ in d]
    if dup_:
        raise SystemExit("2.2e live.json already contains {}: refused".format(dup_))
    d.update(ADDED_24D)
    print("2.4d start live: added {} to 2.2e end (LEV_G={} kept, {} names total)".format(ADDED_24D, d["LEV_G"], len(d)))
    with open(args[1], "w", encoding="utf-8", newline="\n") as fh:
        json.dump(d, fh, indent=1)
    print("written: " + args[1])


if __name__ == "__main__":
    main()
