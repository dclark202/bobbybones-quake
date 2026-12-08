"""W-045's inventory: every trainer argument and every environment setting of 3.0c's train.cmd, each with its mark.

    python inventory.py --cmd <3.0c's train.cmd> --applied <live_applied.json> --help-json <arg_help.json> --out <inventory.json>

Marks: "kept" (a trainer setting: settings/train30.toml holds it), "game" (settings/game.toml holds it; its value checked against what
3.0c played: the command's value, or its final live file's where that set it, PLAYED.md's rule), "cut" (nothing kept reads it: its code
was folded away at 3.0c's value or cut with a part at zero), "not a setting" (the machine's: paths, threads, the interpreter)."""
import argparse
import json
import os
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import cmd30c  # noqa: E402

NOT_SETTINGS = {"ROOT", "PYTHONFAULTHANDLER", "OPENBLAS_NUM_THREADS", "LEARN", "USERPROFILE", "WV_START", "CTL_START", "H2_START", "RF_START"}
GAME_ARGS = {"map", "group", "env", "loadout", "item_reward", "drill_p", "drill_weapons", "react_ms", "acquire_ms", "kind_p", "bot_p", "teacher",
             "teacher_skip", "lab_courses", "lab_p", "loadout_p", "lab_items", "lab_gun", "dmg_taken_w", "no_walk", "arena_len", "arena_full",
             "intent_seek", "item_loss", "stack_p", "near_item_p", "dmg_reward", "close_floor", "close_minutes"}


def flat(d, o):
    for k, v in d.items():
        if isinstance(v, dict) and not k.isupper():
            flat(v, o)
        else:
            o[k] = v
    return o


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        pass
    if isinstance(b, bool):
        return str(a).strip().lower() in (("1", "true") if b else ("0", "false", ""))
    if isinstance(b, list):
        return [str(x) for x in b] == [x.strip() for x in str(a).replace(";", ",").split(",")] or str(a) == ",".join(str(x) for x in b)
    return str(a) == str(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--applied", required=True)
    ap.add_argument("--help-json", required=True)
    ap.add_argument("--out", required=True)
    o = ap.parse_args()
    env, argv = cmd30c.read(o.cmd, "<ROOT>")
    base = set(os.environ)
    env = {k: v for k, v in env.items() if k not in base or os.environ.get(k) != v}
    live = json.load(open(o.applied))["in_force"]
    G = flat(tomllib.load(open(os.path.join(REPO, "settings", "game.toml"), "rb")), {})
    T = flat(tomllib.load(open(os.path.join(REPO, "settings", "train30.toml"), "rb")), {})
    H = json.load(open(o.help_json))
    cmd_args = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--"):
            k = argv[i][2:].replace("-", "_")
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                cmd_args[k] = argv[i + 1]
                i += 2
                continue
            cmd_args[k] = ""
        i += 1
    rows = []
    for dest, h in sorted(H.items()):
        in_cmd = dest in cmd_args
        if dest in T:
            mark = "kept"
        elif dest in GAME_ARGS or dest.upper() in G:
            mark = "game"
        else:
            mark = "cut"
        rows.append(dict(kind="argument", name=dest, in_cmd=in_cmd, cmd=cmd_args.get(dest), mark=mark,
                         kept_value=T.get(dest), game_value=G.get(dest.upper())))
    for k, v in sorted(env.items()):
        played = live.get(k, v)
        if k in NOT_SETTINGS:
            mark = "not a setting"
        elif k in G:
            mark = "game"
        elif k.lower() in T:
            mark = "kept"
        else:
            mark = "cut"
        r = dict(kind="environment", name=k, cmd=v, played=played, mark=mark, game_value=G.get(k))
        if mark == "game":
            r["differs"] = not same(played, G[k])
        rows.append(r)
    json.dump(rows, open(o.out, "w"), indent=0, default=str)
    from collections import Counter
    print("arguments:", dict(Counter(r["mark"] for r in rows if r["kind"] == "argument")),
          "of them in 3.0c's command:", dict(Counter(r["mark"] for r in rows if r["kind"] == "argument" and r["in_cmd"])))
    print("environment:", dict(Counter(r["mark"] for r in rows if r["kind"] == "environment")))
    for r in rows:
        if r.get("differs"):
            print("GAME VALUE DIFFERS FROM WHAT 3.0c PLAYED: {} played {!r}, settings/game.toml {!r}".format(r["name"], r["played"], r["game_value"]))


if __name__ == "__main__":
    main()
