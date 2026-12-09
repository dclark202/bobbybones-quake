"""Check (a) of 3.0d's play-test server (WORKLOG W-081; docs/runs/3.0d/server/SERVER.md "The checks"): what the running brain plays under,
against the save's own per-player block (CLAUDE.md rule 10). Decides whether the server may be handed to the owner as "3.0d as trained".

    python server/check_settings_30d.py --data data/duellive_v30d [--save data/runs/duel_gru_3_0d/policy.pt] [--map bloodrun] [--aim default]

Reads served_<map>_<aim>.json, which the brain writes from its running objects at its start (server/seat.py served()), and the save itself
(teacher/train/save30.py player_block: the block the trainer wrote). Compares, and prints each difference:
  1. every name of the block as the brain's settings loaded it (settings.game()), against the save's block (for "max": the save's block with
     server/seat.py AIM_MAX laid over it);
  2. each seat-0 value the game keeps a seat (game/game_seats.py SEAT_OWN through seat()) and each eyes' per-seat value (seat_aim);
  3. the delays in frames (reaction, notice, the enemy's speed), the network's own settings (its dice memory and keep share, the holding
     places), the target rules the trainer played (the item hold, the free contact, weapon-own: the settings file's, no seat override);
  4. the interpreter (settings/interpreter.toml) and the code: every file of game/, settings/, teacher/, checks/, runtime/, server/ in the
     image against this repository's commit the image is named after (git show <commit>:<file>)."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "game"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--save", default=os.path.join(ROOT, "data", "runs", "duel_gru_3_0d", "policy.pt"))
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--aim", default="default")
    ap.add_argument("--commit", default=None, help="the commit the image is named after (default: from the image's tag in the brain's description, else HEAD)")
    a = ap.parse_args()
    from server.seat import save_block, aim_block, AIM_MAX
    with open(os.path.join(a.data, "served_{}_{}.json".format(a.map, a.aim)), encoding="utf-8") as f:
        sv = json.load(f)
    block, ck = save_block(a.save)
    want = aim_block(block, a.aim)
    flat = {k: v for part in want.values() for k, v in part.items()}
    diffs = []

    def same(x, y):
        if isinstance(x, bool) or isinstance(y, bool):
            return bool(x) == bool(y)
        try:
            return abs(float(x) - float(y)) <= 0.0
        except (TypeError, ValueError):
            return x == y
    # 1. the settings as loaded
    for k, v in flat.items():
        if k not in sv["settings"] or not same(sv["settings"][k], v):
            diffs.append(("settings", k, sv["settings"].get(k), v))
    n1 = len(flat)
    # 2. seat 0's own values
    for k, vals in sv["seat_own"].items():
        if k in flat and not same(vals[0], flat[k]):
            diffs.append(("seat()", k, vals[0], flat[k]))
    for k, vals in sv["seat_aim"].items():
        if k in flat and not same(vals[0], flat[k]):
            diffs.append(("seat_aim", k, vals[0], flat[k]))
    n2 = len([k for k in sv["seat_own"] if k in flat]) + len([k for k in sv["seat_aim"] if k in flat])
    # 3. delays, the network's own, the target rules
    eyes = want["eyes"]
    checks3 = [("react_frames", sv["react_frames"], int(round(eyes["REACT_MS"] / 25.0))),
               ("acquire_frames", sv["acquire_frames"], int(round(eyes["ACQUIRE_MS"] / 25.0))),
               ("vel_frames", sv["vel_frames"], max(0, int(round(eyes["VEL_DELAY_MS"] / 1000.0 / 0.025)))),
               ("react_seat", sv["react_seat"], None), ("acquire_seat", sv["acquire_seat"], None),
               ("level (LEVEL_PULL)", sv["level"], want["hand"]["LEVEL_PULL"]), ("no_walk", sv["no_walk"], want["keys"]["NO_WALK"]),
               ("the network's aim_dice_memory_ms", sv["network"]["aim_dice_memory_ms"], block["hand"]["AIM_DICE_MEMORY_MS"]),
               ("the dice's keep share", sv["dice_keep_share"], math.exp(-25.0 / block["hand"]["AIM_DICE_MEMORY_MS"])),
               ("the network's hold_targets", sv["network"]["hold_targets"], block["targets"]["HOLD_TARGETS"]),
               ("hold_seat (the item hold: the settings file's)", sv["hold_seat"], None),
               ("contact_seat (the free contact: the settings file's)", sv["contact_seat"], None),
               ("wown_seat (weapon-own: the game's)", sv["wown_seat"], None),
               ("no_switch (the save's env_vars)", sv["no_switch"], str((ck.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0"))]
    for name, got, exp in checks3:
        ok = (got is None and exp is None) or (got is not None and exp is not None and (abs(float(got) - float(exp)) < 1e-12 if not isinstance(exp, bool) else bool(got) == exp))
        if not ok:
            diffs.append(("delays/network/rules", name, got, exp))
    # 4. the interpreter and the code
    with open(os.path.join(ROOT, "settings", "interpreter.toml"), "rb") as f:
        pin = tomllib.load(f)
    for k in ("python", "numpy", "scipy"):
        if sv["interpreter"][k] != pin[k]:
            diffs.append(("interpreter", k, sv["interpreter"][k], pin[k]))
    commit = a.commit
    if commit is None:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    code_diff, code_n = [], 0
    for rel, h in sorted(sv["code"].items()):
        r = subprocess.run(["git", "show", "{}:{}".format(commit, rel)], capture_output=True, cwd=ROOT)
        code_n += 1
        if r.returncode != 0:
            code_diff.append((rel, "not in the commit"))
            continue
        blob = r.stdout.replace(b"\r\n", b"\n")
        if hashlib.sha256(blob).hexdigest() != h:
            code_diff.append((rel, "differs"))
    tracked = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, "game", "settings", "teacher", "checks", "runtime", "server"],
                             capture_output=True, text=True, cwd=ROOT).stdout.split()
    missing = [t for t in tracked if t.endswith((".py", ".toml", ".json", ".c", ".h", ".tsv")) and t not in sv["code"]]
    print("served {} ({}), aim {}, map {}: brain started {}".format(os.path.basename(a.data), sv["save"], sv["aim"], a.map, sv.get("t")))
    print("1. the per-player names as loaded: {} names, {} differences".format(n1, len([d for d in diffs if d[0] == "settings"])))
    print("2. seat 0's own and per-seat eye values: {} names, {} differences".format(n2, len([d for d in diffs if d[0] in ("seat()", "seat_aim")])))
    print("3. delays, the network's own, the target rules: {} checks, {} differences; dice memory {} ms, keep share {:.6f}; react {} / notice {} "
          "/ the enemy's speed {} frames".format(len(checks3), len([d for d in diffs if d[0] == "delays/network/rules"]),
                                                  sv["network"]["aim_dice_memory_ms"], sv["dice_keep_share"], sv["react_frames"],
                                                  sv["acquire_frames"], sv["vel_frames"]))
    print("4. interpreter {}; code: {} files of the image against commit {}: {} differ, {} of the commit's not in the image".format(
        sv["interpreter"], code_n, commit, len(code_diff), len(missing)))
    for d in diffs:
        print("   DIFFERENCE {}: {} served {!r} want {!r}".format(*d))
    for d in code_diff[:20]:
        print("   CODE {}: {}".format(*d))
    for m in missing[:20]:
        print("   CODE {}: in the commit, not in the image".format(m))
    if a.aim == "max":
        print("   (max: the save's block with {} laid over it)".format(AIM_MAX))
    bad = len(diffs) + len(code_diff) + len(missing)
    print("RESULT: {}".format("0 differences" if not bad else "{} differences".format(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
