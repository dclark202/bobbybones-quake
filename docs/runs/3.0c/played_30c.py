"""3.0c: what played, against what its command says (brief item 9: the record exists without anyone remembering to write it). Written at the
trainer's end by ramp_30c.py (and by stop_30c.ps1), or by hand at any time. Reads the command (train.cmd and the files it calls, through
tools/run/check_settings.py's reader: `set` lines and trainer arguments), the run's final live.json (every name of it) and metrics.jsonl
(`live.in_force` on each row: the update from which each name stood at its final value) -> docs/runs/3.0/3.0c/PLAYED.md (for the run
duel_gru_3_0c; for any other folder, a trial's, <folder>/PLAYED.md).
    python docs/runs/3.0/3.0c/played_30c.py [<run folder>] [--out <file.md>]"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
import check_settings as CS  # noqa: E402

# the trainer's live names that are its arguments (start_values.py's map): the command's value is the argument's
TRAINER_ARG = {"TURN_MID_G": "--turn-mid-g", "DEAD_TOK_FADE": "--dead-tok-fade", "DMG_TAKEN_W": "--dmg-taken-w", "DMG_REWARD": "--dmg-reward",
               "HELD_G": "--held-g", "PULL_G": "--pull-g", "H2_WADD": "--h2-wadd", "FGT_GATE": "--fgt-gate", "LEV_G": "--lev-g",
               "HABIT_P": "--habit-p", "FGT_G": "--fgt-g", "FGT_W": "--fgt-w", "PRACTICE_P": "--practice-p"}


CMD_ONLY = ("FIRE_HOLD", "FINGER_IN", "KEY_SETS", "OWN_PROJ_VIEW", "DODGE_SEEN", "MIX_FIRST", "GAME_P", "PRO_START_P", "MOTOR_NOISE", "MOTOR_BASE",
            "PERCEPT_SIGMA", "WKEY_FREE", "BEL24_BRAIN", "LEGS_RLD_G", "HAND_BAND", "HB_FC", "HB_BETA", "VEL_DELAY_MS", "PROJ_NOTICE_MS")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def same(a, b):
    x, y = num(a), num(b)
    if x is not None and y is not None:
        return abs(x - y) < 1e-9
    return str(a).strip().lower() == str(b).strip().lower()


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    D = args[0] if args else os.path.join(ROOT, "data", "sim_runs", "duel_gru_3_0c")
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else (     # (the run's own record beside its card; a trial's or a
        os.path.join(HERE, "PLAYED.md") if os.path.basename(os.path.normpath(D)) == "duel_gru_3_0c" else os.path.join(D, "PLAYED.md"))   # dry run's in its folder)
    env, targs = CS.read_cmd(os.path.join(HERE, "train.cmd"))
    live = json.load(open(os.path.join(D, "live.json"), encoding="utf-8"))
    rows = []
    try:
        rows = [json.loads(x) for x in open(os.path.join(D, "metrics.jsonl"), encoding="utf-8") if x.strip()]
    except OSError:
        pass
    n_upd = len(rows)
    diff, same_, notin = [], [], []
    for k in sorted(live):
        v = live[k]
        if k in TRAINER_ARG:
            c, where = targs.get(TRAINER_ARG[k], "<unset>"), "the trainer's argument " + TRAINER_ARG[k]
        else:
            c, where = env.get(k, "<unset>"), "`set`" if k in env else "not in the command"
        since = None                                         # the first update from which the value in force was the final one, to the end
        for r in reversed(rows):
            f = ((r.get("live") or {}).get("in_force") or {})
            if k not in f:
                continue
            if same(f[k], v) if not isinstance(f[k], (dict, list)) else True:
                since = r.get("update")
            else:
                break
        (notin if where == "not in the command" else same_ if same(c, v) else diff).append((k, c, v, where, since))
    L = ["# 3.0c: what played, against what its command says (written {} by played_30c.py)".format(time.strftime("%Y-%m-%d %H:%M")), "",
         "`train.cmd` is the record of how 3.0c was started and carries the ramp's START values (`ramp_30c.py`, linear over updates 0 to 25).",
         "The trainer read `live.json` before every rollout; the values in force are on every `metrics.jsonl` row (`live.in_force`). This page",
         "is made from the command and the run's final `live.json` ({} names), {} metrics rows. A later run that starts from 3.0c's end, or a check"
         .format(len(live), n_upd),
         "or a server that plays it, takes the values in the \"Played\" column, not the command's.", "",
         "## The settings whose final value differs from the command", "",
         "| Name | In the command | Played at the end (final live.json) | From update (in force to the end) | Where the command sets it |", "|---|---|---|---|---|"]
    for k, c, v, where, since in diff:
        L.append("| `{}` | {} | {} | {} | {} |".format(k, c, json.dumps(v) if isinstance(v, (dict, list)) else v, since if since is not None else "-", where))
    L += ["", "## The live file's names the command sets to the value that played at the end", "",
          ", ".join("`{}` {}".format(k, json.dumps(v) if isinstance(v, (dict, list)) else v) for k, c, v, where, since in same_), "",
          "## The live file's names the command does not set (their value is the live file's, from the start)", "",
          ", ".join("`{}` {}".format(k, json.dumps(v) if isinstance(v, (dict, list)) else v) for k, c, v, where, since in notin), "",
          "Set in the command only (not live, from update 0 to the end): " + ", ".join("`{}` {}".format(k, env.get(k, "<unset>")) for k in CMD_ONLY) + "."]
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("wrote {}: {} names differ from the command, {} the same, {} not in it; {} metrics rows".format(out, len(diff), len(same_), len(notin), n_upd))


if __name__ == "__main__":
    main()
