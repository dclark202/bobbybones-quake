"""2.3b: every map's simulator made under 2.3b's command (RACE=1 RACE_B=1): every course of sim/race_legs.json finds its destination's row (an item
course: the route row of that item at that place), its walking time, its limit; the counts by kind and the named courses. One map a process.
    QLBOT_ROOT=<checkout> python docs/runs/2.3/2.3b/maps_test.py"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAPS = ["bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure"]


def one(mp):
    sys.path.insert(0, HERE)
    import race_test as RT
    E = RT.setup({})
    env = RT.env_of(E, mp, matches=1)
    L_ = env.rc_legs
    k_ = [sum(1 for x_ in L_ if x_["kind"] == j_) for j_ in range(5)]
    print(json.dumps(dict(map=mp, courses=len(L_), by_kind=k_, item_rows_ok=all(env.route_goal[x_["row"]] == x_["item"] for x_ in L_ if x_["item"]),
                          named=[(x_["name"], round(x_["Wb"], 2), x_["lim"]) for x_ in L_ if x_["kind"] == 4],
                          Wb_median=round(sorted(x_["Wb"] for x_ in L_)[len(L_) // 2], 2))))


def main():
    if len(sys.argv) > 1:
        one(sys.argv[1])
        return
    bad = 0
    for mp in MAPS:
        r_ = subprocess.run([sys.executable, os.path.abspath(__file__), mp], capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print(r_.stdout.strip().splitlines()[-1] if r_.returncode == 0 else "{}: FAILED {}".format(mp, r_.stderr.strip()[-400:]), flush=True)
        bad += r_.returncode != 0
    print("ALL MAPS MADE" if not bad else "FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
