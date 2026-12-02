"""2.3b: THE CHECKS PLAY WHAT HE TRAINS ON (the planning session's order of 2026-11-24: "list every setting that changes any input, limit or physics
his network meets in a game ... and show the checks' and the watch helpers' game settings equal the training's game side, value by value").

The simulator module (sim/duel_env_ffa.py, which the trainer's --env duel_env_ffa22c wraps) is imported twice, each in a process of its own, from the
same base environment (this process's, with no simulator name in it), and every module-level setting is written down (each UPPERCASE name whose value
is a number, a word, or a short list of them; the live names after the live file is applied):
  training  train.cmd's and aim2_env.cmd's `set` lines, then the start's live.json laid over (as the trainer's workers: E.live_set)
  checks    what tools/run/watch.py hands tools/duel_eval.py for a check (panel.settings(PERCEPT_SPEED, the save): tools/run/check_sets.json, PANEL_SETS
            as start.ps1 makes it, the live file's caps and the save's own env_vars), with duel_eval's own additions (BRAIN_READ, AHEAD_IN for a save
            that has them); the same list is what the panel and the self-play logger (tools/run/selfplay_loop.py through the panel) play under
Every name whose value differs is listed with both values and its kind (decided by reading the simulator's notes for that name): "game" (it changes
what his network sees, what its outputs do, a limit of his hands, the physics or the rules of a game), or "training only" (pay, races, drills, the
teachers, the round mix, logging: nothing a game frame of a check meets). PASS: no difference of kind "game".
    QLBOT_ROOT=<checkout> python docs/runs/2.3/2.3b/game_settings.py <save.pt> <live.json> <KEY_RATE> [--out f.json]"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# the names that differ between the two sides and touch no game frame of a check (the simulator's own notes for each; the build read them)
TRAINING_ONLY = {
    "RACE": "the races (a round kind of their own; none in a check)", "RACE_B": "2.3b's races", "RACE_P": "the races' share", "RACE_A": "the race pay's size",
    "RACE_REF": "the races' reference times", "RACE_OWN": "change 8's dial (0 in 2.3b: the item picker's travel times are the walker's, as in a check)",
    "RACE_LOG": "the races' log", "RACE_LOG_DIR": "the races' log", "RDRILL": "the rail drill's channel", "RDRILL_P": "the rail drill's share (0)",
    "PAY_SPLIT": "the pay's books by term", "JUDGE_PAY": "the win-chance pay", "JUDGE_ITEMS": "the win-chance pay's judge", "WIN_ADD": "the win-chance pay",
    "DMG_REWARD": "pay", "DMG_TAKEN_W": "pay", "RAIL_PICK_PAY": "pay", "RAIL_FAR_PAY": "pay", "RAIL_FAR_LO": "pay", "RAIL_FAR_HI": "pay",
    "RAIL_LINE_PAY": "pay", "NEAR_PAY": "pay", "NEAR_MISS": "pay (the near misses' pay; their counters)", "CONTEST": "pay (the contest's books)",
    "CONTEST_W": "pay", "CEDE_W": "pay", "CONTEST_LOG": "a log", "RAIL_WOULD": "a log line", "FREE_SEE": "a log line", "FIGHT_SPLIT": "pay (the split)",
    "FIGHT_START_P": "the round mix (fight starts)", "PRO_START_P": "the round mix (pro starts)", "GEN_START_P": "the round mix", "PEOPLE_START_P": "the round mix",
    "LEVEL_PULL": "pay", "COST_FIRE_W": "pay", "COST_JERK_W": "pay", "SHOT_COST": "pay", "BLIND_FIRE_W": "pay", "BLIND_RL_DMG": "pay",
    # (judged by the build from each name's note in sim/duel_env.py, 2026-11-24; none is a PLAY_VAR: a check never needs it)
    "AUX_COLS": "the trainer's truth columns (never an input)", "AWARE_LOG": "counters", "BIG_ONCE": "pay", "BIG_PICK": "pay", "BIG_PICK_SEQ": "pay",
    "BLIND_BRAIN": "the blind-fire pay's exemption", "BLIND_PLACES": "the blind-fire pay's free places", "BLIND_RULE": "the blind-fire pay",
    "CONTEST_P": "the round mix (contest rounds)", "CONTROL_TRUTH": "a readout's truth", "DMG_ENEMY_ONLY": "pay", "FIGHT_TRUTH": "a readout's truth",
    "GAME_ON": "the round mix (whole games among the rounds; a check plays its own 10-minute games)", "GAME_P": "the round mix",
    "INTENT_SWITCH": "pay (a change of target's cost)", "ITEM_DECAY": "pay", "ITEM_FLAT": "pay", "ITEM_PT_HI": "pay", "ITEM_PT_LO": "pay",
    "ITEM_RATE_AR": "pay", "ITEM_RATE_HP": "pay", "JRUN_SPEED_BACK": "the jump runs' pay", "JUMPS": "the jump runs (a round kind; JUMP_RUN_P 0)",
    "JUMP_ALL": "the jump runs", "JUMP_FAR_P": "the jump runs", "JUMP_FOCUS_W": "the jump runs", "JUMP_KEEP_CLOSED": "the jump runs",
    "JUMP_OVER_ANY": "the jump runs' pay", "JUMP_OVER_PAY": "the jump runs' pay", "JUMP_PAST_PICK": "the jump runs", "JUMP_RUNUP": "the jump runs",
    "JUMP_SKIP": "the jump runs", "JUMP_SOLID_FIX": "the jump runs", "JUMP_VARY": "the jump runs", "JUMP_WEIGHT": "the jump runs", "JUMP_W_CAP": "the jump runs",
    "JUMP_W_DROP": "the jump runs", "JUMP_W_FLOOR": "the jump runs", "KNOW_PAY": "pay", "LEGS_KEEP": "a training switch (its note: a check never sets it)",
    "LEGS_LAB": "the legs' labels (a teacher)", "MOMENTS": "the round mix (games begun at saved moments)", "MOMENT_P": "the round mix",
    "OPENINGS": "the item rule's labels (a teacher)", "OPEN_SILENT": "the item rule's labels", "PAY_TERMS": "the pay's books (the races' terms added)",
    "PT_IX": "the pay's books", "PREAIM_PAY": "pay", "PRO_ITEMS": "the item rule (a teacher)", "PRO_JSTART_MAXLEAD": "the round mix (pro jump starts)",
    "PRO_JSTART_P": "the round mix", "PRO_JUMP": "the walking teacher's labels", "PRO_WEAPON": "the weapon teacher", "RAIL_CHAIN": "pay (the rail's pickup and line pay)",
    "RAIL_FRAMES": "the round mix (rail starts)", "RAIL_KIND": "the round mix (rail starts)", "RAIL_MEAN": "the round mix (rail starts)",
    "RAIL_START_LEN": "the round mix (rail starts)", "RAIL_START_YAW": "the round mix (rail starts)", "RAIL_STREAK_CAP": "the round mix (rail starts)",
    "RJ_FROM_JUMP": "the rocket-jump runs", "RJ_LOOK_CLEAR": "the rocket-jump runs", "RJ_LOOK_P": "the rocket-jump runs", "RJ_ONLY": "the rocket-jump runs",
    "RJ_ONLY_MAP": "the rocket-jump runs", "RJ_TEACH": "the rocket-jump teacher", "RJ_TEACH_PITCH": "the rocket-jump teacher", "RULE_CONTEST": "the item rule",
    "RULE_HUNT": "the item rule", "RULE_WALK": "the item rule and the item runs' draw", "SMALL_ZERO": "pay", "SM_PASS": "counters", "SPAWN_TEACH": "a teacher",
    "SPEED_LOS": "pay", "SPEED_PAY_RUN": "pay", "STACK_BARE": "pay", "STACK_BARE_MAX": "pay", "STACK_KEYS": "a teacher's labels", "STACK_TEACH": "a teacher",
    "STAGGER_START": "the round mix (a simulator's first games)", "START_GUN_W": "the round mix (fight starts' guns)", "STUCK_STARTS": "the jump runs' starts",
    "STYLE_BAND": "pay (playing styles, STYLE_P 0)", "TEACH_KEYS_ONLY": "a teacher", "TRACK_RACE": "a readout's truth", "TRACK_TRUTH": "a readout's truth",
    "TRACK_Z": "a readout's truth", "WATCH_PAY": "pay", "WIN_END": "the win-chance pay", "WIN_JUDGE": "the win-chance pay's judge", "WIN_SHADOW": "a record",
}


def cmd_env(path, root):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", root).replace("%~dp0..\\..\\..\\..", root)
    return out


def dump(side, sets, live, out):
    os.environ.update({k: v for k, v in sets.items()})
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import duel_env_ffa as E
    if live:
        d_ = json.load(open(live, encoding="utf-8"))
        E.live_set({k: str(v) for k, v in d_.items() if k in getattr(E, "LIVE_VARS", ())})
    res = {}
    for k in dir(E):
        if not k.isupper() or k.startswith("_"):
            continue
        v = getattr(E, k)
        if isinstance(v, (bool, int, float, str)) or (isinstance(v, (tuple, list)) and len(v) <= 64 and all(isinstance(x, (bool, int, float, str)) for x in v)):
            res[k] = repr(v)
        elif isinstance(v, dict) and len(v) <= 64:
            try:
                res[k] = json.dumps(v, sort_keys=True, default=str)
            except (TypeError, ValueError):
                pass
    json.dump(dict(side=side, settings=res), open(out, "w", encoding="utf-8"))


def main():
    if sys.argv[1] == "_dump":
        dump(sys.argv[2], json.load(open(sys.argv[3], encoding="utf-8")), sys.argv[4] or None, sys.argv[5])
        return
    save, live, kr = sys.argv[1], sys.argv[2], sys.argv[3]
    outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "game_settings_23b.json")
    root = os.environ.get("QLBOT_ROOT") or ROOT
    tr = cmd_env(os.path.join(HERE, "train.cmd"), root)
    tr.update(cmd_env(os.path.join(HERE, "aim2_env.cmd"), root))
    sys.path.insert(0, HERE)
    import panel_sets as PS
    panel = PS.panel(kr)                                     # (the one definition: panel_sets.py)
    os.environ["PANEL_SETS"] = panel                          # (as start.ps1 sets it for the watcher)
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import panel as P
    P.RUN_ = os.path.basename(os.path.dirname(os.path.abspath(live)))
    ps_ = float(json.load(open(live, encoding="utf-8")).get("PERCEPT_SPEED") or 0.0)
    ck = dict(x_.split("=", 1) for x_ in P.settings(ps_, save))
    import torch
    ev_ = torch.load(save, map_location="cpu", weights_only=False).get("env_vars") or {}
    ck.setdefault("BRAIN_READ", "1")                          # (duel_eval: a save trained with the readers on the brain; 2.2e's is)
    if str(ev_.get("AHEAD_IN", "0")) not in ("0", "", "0.0"):
        ck.setdefault("AHEAD_IN", "1")
    base = {k: v for k, v in os.environ.items() if not re.match(r"^[A-Z0-9_]+$", k) or k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "QLBOT_ROOT",
                                                                                               "PATHEXT", "COMSPEC", "WINDIR", "NUMBER_OF_PROCESSORS")}
    res = {}
    for side, sets, lv in (("training", tr, live), ("checks", ck, "")):
        sp_ = os.path.join(os.path.dirname(outp), "_gs_{}_in.json".format(side))
        op_ = os.path.join(os.path.dirname(outp), "_gs_{}_out.json".format(side))
        json.dump(sets, open(sp_, "w", encoding="utf-8"))
        r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "_dump", side, sp_, lv, op_], env=dict(base, CUDA_VISIBLE_DEVICES="-1",
                            OPENBLAS_NUM_THREADS="1"), capture_output=True, text=True, creationflags=NOWIN)
        if r_.returncode != 0:
            raise SystemExit("{}: {}".format(side, (r_.stdout + r_.stderr)[-2000:]))
        res[side] = json.load(open(op_, encoding="utf-8"))["settings"]
    a, b = res["training"], res["checks"]
    PV_ = set(eval(a.get("PLAY_VARS", "()")))
    diff = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            diff.append(dict(name=k, training=a.get(k), checks=b.get(k), kind=("training only: " + TRAINING_ONLY[k]) if (k in TRAINING_ONLY and k not in PV_) else "GAME (or not yet judged)"))
    game = [d for d in diff if d["kind"].startswith("GAME")]
    out = dict(compared=len(set(a) | set(b)), equal=len(set(a) | set(b)) - len(diff), differ=len(diff), game_differences=game,
               training_only=[d for d in diff if not d["kind"].startswith("GAME")], checks_sets=ck, passed=not game)
    json.dump(out, open(outp, "w", encoding="utf-8"), indent=1)
    for d in diff:
        print("{name}: training {training} | checks {checks} | {kind}".format(**d))
    print("{} settings compared, {} equal, {} differ: {} of kind game ({})".format(out["compared"], out["equal"], out["differ"], len(game),
                                                                               "PASS" if not game else "NOT EQUAL"))
    sys.exit(0 if not game else 1)


if __name__ == "__main__":
    main()
