"""Writes SPEC.md (the repository's root) from the code and settings/game.toml: what actually plays (CLAUDE.md, "Read": SPEC.md).

    python tools/spec_writer.py            writes SPEC.md
    python tools/spec_writer.py --check    exits 1 and names the first differences when SPEC.md is not what the code and the
                                           settings give (a run's start refuses then: CARRY_PLAN.md, "SPEC.md")

Every input (game/inputs_declared.py: group, name, what it holds, unit, range, sense, the pros' data), every output (the action's
columns, game_base2.ACTION_DIMS, with each choice from the code's own tables: TURN, PITCH, WEAPONS, INTENTS), every goal (INTENTS:
where each leads, game_targets._trip_goal), every pay term (game_base2.PAY_TERMS) and every [pay] value, the hand's and the senses'
limits (the per-player block [player.*] whole, and the code's own constants for them), the names that do not do what they say
(tests/names/findings.py, tests/known_faults.py), and what 3.0d's network does with them (d30(): the 907 inputs it reads, list 30d,
teacher/train/inputs_30d.py; the holding places taken out of his targets; the movement-and-aim part's adds and cost,
teacher/train/move_aim.py; the aim's dice and their memory, game/aim_dice.py; the item picker's pay split and h2_cpay, teacher/fight22.py
and teacher/train/rollout30.py; the values from settings/train30.toml and docs/runs/3.0d/run.toml). Deterministic: the code's order,
or sorted; no time stamp; no absolute path.
It imports the game's modules for their constants: the settings loader and the pinned interpreter are needed (settings/), the data
folder is not."""
import argparse
import difflib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "SPEC.md")


def load():
    sys.dont_write_bytecode = True
    for p_ in (os.path.join(ROOT, "game"), ROOT):
        if p_ not in sys.path:
            sys.path.insert(0, p_)
    import duel_env_ffa as G
    import inputs_declared as D
    from tests import known_faults as K
    from tests.names import findings as F
    return G, D, F, K


def toml_notes():
    """{name: (part, value text, description)} from settings/game.toml's own lines"""
    out, part, pending = {}, None, []
    for line in open(os.path.join(ROOT, "settings", "game.toml"), encoding="utf-8"):
        s = line.rstrip("\n")
        m = re.match(r"^\[(.+)\]\s*$", s)
        if m:
            part, pending = m.group(1), []
            continue
        if s.startswith("#"):
            pending.append(s.lstrip("# ").strip())
            continue
        m = re.match(r"^([A-Z0-9_]+)\s*=\s*(.*?)\s*(?:#\s*(.*))?$", s)
        if m and part:
            desc = m.group(3) or " ".join(pending)
            out[m.group(1)] = (part, m.group(2).strip(), desc.strip())
            pending = []
    return out


def cell(x):
    return str(x).replace("|", "/").replace("\n", " ")


OUTPUTS = (   # column name, what each choice does (the code's tables fill the long ones)
    ("forward / back", lambda G: ["0: back", "1: neither", "2: forward"]),
    ("strafe", lambda G: ["0: left", "1: neither", "2: right"]),
    ("jump / crouch", lambda G: ["0: neither", "1: jump", "2: crouch"]),
    ("turn", lambda G: ["{}: {:+g} deg a frame (+ left)".format(k, float(t)) for k, t in enumerate(G.TURN)]),
    ("pitch", lambda G: ["{}: {:+g} deg a frame (+ down)".format(k, float(t)) for k, t in enumerate(G.PITCH)]),
    ("fire", lambda G: ["0: fire up", "1: fire held"]),
    ("weapon key", lambda G: ["0: none (keep the weapon in hand)"] + ["{}: switch to {}".format(k + 1, w) for k, w in enumerate(G.WEAPONS)]),
    ("walk", lambda G: ["0: run", "1: walk (keys at strength {} of 127)".format(G.WALK)]),
    ("zoom", lambda G: ["0: off", "1: on (set to 0 for a network's seat: tests/names/findings.py)"]),
    ("lift the mouse", lambda G: ["0: no", "1: lift it off the pad (set down in the middle)"]),
    ("intention (goal)", lambda G: ["{}: {}".format(k, g) for k, g in enumerate(G.INTENTS)]),
    ("his legs", lambda G: ["0: his own keys", "1: the movement network drives (read every {} frames)".format(G.LEGS_EVERY)]),
    ("his way", lambda G: ["{}: way {}".format(k, k + 1) for k in range(G.N_WAYS)] + ["(read by nothing: tests/names/findings.py)"]),
)

GOALS = {"none": "no goal: no way", "MH": "the mega health (the nearest by way where there are several)", "RA": "the red armor",
         "RL": "the rocket launcher (the nearest by way)", "RG": "the railgun", "LG": "the lightning gun",
         "YA": "the yellow armor", "YA2": "the second yellow armor",
         "EN": "the enemy: for a seat whose ENEMY_WAY is on (3.0d), the way leads to the standing point nearest the place he "
               "believes the enemy at (game/enemy_way.py), and seeing him marks the arrival only; for a seat whose ENEMY_WAY is off "
               "(3.0c), to the item's or holding place's goal nearest in seconds to that place (tests/known_faults.py)"}

LIMITS = ("TURN_CAP", "MOUSE_SMOOTH", "MOUSE_SMOOTH_FINE", "ZOOM", "FINGER_HOLD", "ZOOM_HOLD",
          "LEGS_EVERY", "HEAR", "HEAR_EVT", "EAR_RANGE", "HUM_RANGE", "FOCUS_SECS", "FOCUS_REFILL", "FOCUS_LOSS", "UNSEEN", "DT")


def write(G, D, F, K):
    notes = toml_notes()
    S = G.S
    L = ["# SPEC: what actually plays", "",
         "Written by `tools/spec_writer.py` from the code and `settings/game.toml`; do not edit by hand (`--check` compares).",
         "Inputs, outputs, goals, pay, the hand's and the senses' limits, and the names known not to do what they say.", ""]
    n_in = sum(len(g.inputs) for g in D.GROUPS)
    L += ["## Inputs", "", "{} groups, {} inputs (game/inputs_declared.py). Senses: {}.".format(len(D.GROUPS), n_in, ", ".join(D.SENSES)), ""]
    for g in D.GROUPS:
        L += ["### {}{}".format(g.name, " (the teacher's only)" if g.teacher_only else ""), "", cell(g.about) + " Made by `{}`.".format(g.function), "",
              "| # | Name | Holds | Unit | Range | Sense | Pros' data |", "|---|---|---|---|---|---|---|"]
        for k, x in enumerate(g.inputs):
            L.append("| {} | {} | {} | {} | {} | {} | {} |".format(k, cell(x.name), cell(x.holds), cell(x.unit), cell(x.range), x.sense,
                                                                  "yes" if x.pros else ""))
        L.append("")
    L += ["## Outputs", "", "The action's {} columns (game_base2.ACTION_DIMS = {}).".format(len(G.ACTION_DIMS), tuple(int(d) for d in G.ACTION_DIMS)), ""]
    assert len(OUTPUTS) == len(G.ACTION_DIMS)
    for c, ((nm, ch), dim) in enumerate(zip(OUTPUTS, G.ACTION_DIMS)):
        L += ["### {}. {} ({} choices)".format(c, nm, int(dim)), ""] + ["- " + x for x in ch(G)] + [""]
    L += ["## Goals", "", "The intention's choices (INTENTS), read at his network's keep readings (five a second) and at once after a "
          "spawn or when his target ends; no hold (game/game_targets_intent.py intend).", "",
          "| # | Goal | Where its way leads |", "|---|---|---|"]
    for k, g in enumerate(G.INTENTS):
        where = GOALS.get(g, "holding place {} of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data); out of his "
                             "targets when his HOLD_TARGETS is false (see 3.0d below)".format(g[1:]))
        L.append("| {} | {} | {} |".format(k, g, where))
    L += ["", "## Pay", "", "The pay is booked by named term (info['pay_terms']); the terms sum to the pay on every frame (tests/names).", "",
          "Terms: " + ", ".join("`{}`".format(t) for t in G.PAY_TERMS) + ".", "", "### The [pay] values", "",
          "| Name | Value | Description |", "|---|---|---|"]
    for nm in sorted(S.parts["pay"]):
        L.append("| {} | {} | {} |".format(nm, cell(notes[nm][1]), cell(notes[nm][2])))
    L += ["", "## The per-player block (eyes, hand, keys, senses, targets)", "", "Carried whole by a saved network (CLAUDE.md rule 10).", ""]
    for part in sorted(p for p in S.parts if p.startswith("player")):
        L += ["### [{}]".format(part), "", "| Name | Value | Description |", "|---|---|---|"]
        for nm in sorted(S.parts[part]):
            L.append("| {} | {} | {} |".format(nm, cell(notes[nm][1]), cell(notes[nm][2])))
        L.append("")
    L += ["## Limits in the code (not settings)", "", "| Name | Value |", "|---|---|"]
    for nm in LIMITS:
        v = getattr(G, nm)
        v = v.tolist() if hasattr(v, "tolist") else v
        L.append("| {} | {} |".format(nm, cell(v)))
    L += ["| view cone | 55 deg each side (22 zoomed): game_hand.fov |", "| field of view | FOV_H {:g} x FOV_V {:g} deg |".format(
        float(G.math.degrees(G.FOV_H)), float(G.math.degrees(G.FOV_V))), ""]
    L += d30(G, S)
    L += d30f(G, S)
    L += ["## Names that do not do what they say", "", "Findings of the names' suite (tests/names/findings.py):", ""]
    for key in sorted(F.FINDINGS):
        L.append("- " + cell(F.text(key)))
    L += ["", "Known faults (tests/known_faults.py):", ""]
    for key in sorted(K.FAULTS):
        L.append("- " + cell(K.text(key)))
    L.append("")
    return "\n".join(L)


RUN_3_0D = os.path.join("docs", "runs", "3.0d", "run.toml")


def d30(G, S):
    """3.0d: what the network reads, how its actions are drawn and what pays its item picker (from the code and the two trainer files)"""
    import aim_dice as AD
    import keys_will_play as KWP
    from teacher import fight22 as F22
    from teacher import policy_shape as PS
    from teacher.train import inputs_30d as I
    from teacher.train import move_aim as MA
    from teacher.train import settings30
    T = settings30.load()
    R = settings30.run_file(os.path.join(ROOT, RUN_3_0D), T)
    sched = {x["name"]: x for x in R["schedules"]}

    def val(name):
        if name in sched:
            x = sched[name]
            return "{} at run-update {} to {} at run-update {}, a straight line, then held (the run's schedule)".format(
                x["from_value"], x["from_update"], x["to_value"], x["to_update"])
        return "{} ({})".format(getattr(T, name), "the run's [settings]" if name in R["settings"] else "settings/train30.toml")

    L = ["## 3.0d: what the network reads, how it draws, what pays its item picker", "",
         "From the code (teacher/train/inputs_30d.py, teacher/train/move_aim.py, teacher/train/draw30.py, game/aim_dice.py, "
         "teacher/fight22.py, teacher/train/rollout30.py, teacher/torch_policy.py) and the run's values (settings/train30.toml, "
         "`{}`).".format(RUN_3_0D.replace(os.sep, "/")), "",
         "### The inputs the network reads (list 30d)", "",
         "{} inputs a seat, by name, in this order: the brain reads the first {}, the hands' encoder the first {}, the last {} no first "
         "layer reads (what he knows of the enemy's place: the trainer's guessing lesson). The game declares exactly these {} (above, "
         "by group). Against 3.0c's list: {} deleted ({}), {} new ({}), {} renamed ({}); new and made-live inputs start at weight 0 "
         "in 3.0d's start ({}).".format(
             I.OBS_DIM, I.N_BRAIN, I.N_HANDS, I.OBS_DIM - I.N_HANDS, I.OBS_DIM, len(I.DELETED), "; ".join("{} / {}".format(*x) for x in I.DELETED),
             len(I.NEW), "; ".join("{} / {}".format(*x) for x in I.NEW), len(I.RENAMED),
             "; ".join("'{}' now '{}'".format(a[1], b[1]) for a, b in I.RENAMED.items()),
             "; ".join("{} / {}".format(*x) for x in I.CARD_C)), "",
         "| Column | Group | Input |", "|---|---|---|"]
    for k, (g, n) in enumerate(I.STATEMENT):
        L.append("| {} | {} | {} |".format(k, cell(g), cell(n)))
    hold0 = int(G.HOLD_INTENT)
    L += ["", "### His targets: the holding places", "",
          "Where his network's HOLD_TARGETS is false (the per-player block above: {}), the scores of targets {} to {} ({}) are set to {} "
          "after every add of the hands' scores but the slow plan's pull and the fight lever, which are finite (teacher/torch_policy.py "
          "Policy.out_; policy_check.hold_bound): those targets are never drawn and the other targets keep their ratios.".format(
              S.HOLD_TARGETS, hold0, hold0 + int(G.HOLD_SLOTS) - 1, ", ".join(G.INTENTS[hold0:hold0 + int(G.HOLD_SLOTS)]), PS.HOLD_OUT), "",
          "### The movement-and-aim part (beside the hands)", "",
          "On: {}. Three heads, each one hidden layer (tanh) of {} / {} / {}, the last layer of each at zero at the start; each adds to "
          "the hands' final scores, in the frame's order (teacher/train/draw30.py frame):".format(val("move_aim"), *MA.MoveAim().hidden), "",
          "1. keys: reads his memory ({} numbers); adds to forward/back, strafe, jump/crouch ({} scores). The keys and walk are drawn.".format(
              MA.MEMORY, sum(MA.DIMS[:3])),
          "2. the keys that will play (game/keys_will_play.py: the game's own finger rule, nothing changed): {} numbers ({}).".format(
              MA.N_PLAYED, ", ".join(KWP.ELEVEN)),
          "3. aim: reads his memory and those {}; adds to turn ({}) and pitch ({}). Turn and pitch are drawn through the dice below.".format(
              MA.N_PLAYED, MA.DIMS[3], MA.DIMS[4]),
          "4. fire: reads his memory, those {} and the turn and pitch steps just drawn ({} numbers: each degrees / 10 and tanh(degrees / 5)); "
          "adds to the score of 'fire held'. Fire is drawn from its final odds, coupled to the draw made before the add (fire_couple: "
          "an exact draw that changes the earlier one as little as can be).".format(MA.N_PLAYED, MA.N_STEP),
          "", "Its cost, in the learner: weight x (the mean square of each head's add, summed over the three heads), his memory detached "
          "(it moves the part alone); weight {}.".format(val("move_aim_cost")), "",
          "### The aim's dice", "",
          "Turn and pitch are each drawn through a lean z per seat: z = r z_before + sqrt(1 - r^2) fresh, r = exp(-{:g} ms / memory) "
          "(0 for a memory of 0: a fresh roll); a new life or round starts a fresh z; the step played is the one whose place in the odds "
          "laid side by side holds the share of a bell curve below z (game/aim_dice.py draw). Each frame's step is an exact draw from that "
          "frame's odds. The memory: the network's AIM_DICE_MEMORY_MS, saved in its block (the settings file's value {} for his seats "
          "outside a run); in 3.0d's run the trainer's aim_dice_memory_ms: {}, written into each save it makes.".format(
              AD.FRAME_MS, S.AIM_DICE_MEMORY_MS, val("aim_dice_memory_ms")), "",
          "### What pays the item picker", "",
          "Each frame's pay is booked by term (above) and summed into parts (teacher/fight22.py groups): the hands are paid the whole. The "
          "item picker (the target's own learner, head2) is paid items + h2_cpay x fight + win_scale_items x win (teacher/train/rollout30.py "
          "_item_picker_pay); the other terms (other) are the hands' alone.", "",
          "| Part | Terms |", "|---|---|"]
    terms = list(G.PAY_TERMS)
    grp = F22.groups(terms)
    for k in ("items", "fight", "win", "other"):
        L.append("| {} | {} |".format(k, ", ".join("`{}`".format(terms[i]) for i in grp[k])))
    L += ["", "h2_cpay: {}. win_scale_items: {}.".format(val("h2_cpay"), val("win_scale_items")), ""]
    return L


RUN_3_0F = os.path.join("docs", "runs", "3.0f", "run.toml")


def _run_file_kept(settings30, path, T):
    """(3.0g G3) a closed run's file read with its schedules of settings since deleted left out (3.0f's wfade, deleted by 3.0g's stage G3):
    the file itself is the run's record and is not changed"""
    import re
    import tempfile
    text = open(path, encoding="utf-8").read()
    parts = text.split("[[schedule]]")
    keep = [parts[0]] + [p_ for p_ in parts[1:] if (lambda m: m is None or m.group(1) in T)(re.search(r'name\s*=\s*"([^"]+)"', p_))]
    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False, encoding="utf-8") as fh:
        fh.write("[[schedule]]".join(keep))
    try:
        return settings30.run_file(fh.name, T)
    finally:
        os.unlink(fh.name)


def d30f(G, S):
    """3.0f (and 3.0e's that it keeps): what changes from 3.0d (docs/runs/3.0f/CARD.md, docs/runs/3.0e/CARD.md), from the code and the two
    trainer files (settings/train30.toml, docs/runs/3.0f/run.toml)"""
    from teacher import policy_shape as PS
    from teacher import torch_policy as TP
    from teacher.train import inputs_30e as I
    from teacher.train import settings30
    import weapon_readouts as LP
    T = settings30.load()
    R = _run_file_kept(settings30, os.path.join(ROOT, RUN_3_0F), T)
    sched = {x["name"]: x for x in R["schedules"]}

    def val(name):
        if name in sched:
            x = sched[name]
            return "{} up to run-update {}, then a straight line to {} at run-update {}, then held (the run's schedule)".format(
                x["from_value"], x["from_update"], x["to_value"], x["to_update"])
        return "{!r} ({})".format(getattr(T, name), "the run's [settings]" if name in R["settings"] else "settings/train30.toml")

    L = ["## 3.0f (with what it keeps of 3.0e): what changes from 3.0d", "",
         "From the code (teacher/train/inputs_30e.py, game/inputs_weapon_choice.py, game/weapon_readouts.py, game/game_pay.py, "
         "teacher/torch_policy.py, teacher/side30f.py, teacher/seat30f.py) and the run's values (settings/train30.toml, `{}`).".format(
             RUN_3_0F.replace(os.sep, "/")), "",
         "### The inputs the network reads (list 30e)", "",
         "{} inputs a seat: list 30d's (above) with the {} inputs of the group 'weapon choice' at columns {} to {}, inside the hands' "
         "part: the brain reads the first {}, the hands' encoder the first {}, the last {} no first layer reads. A save of list 30d "
         "converted to 30e reads them at weight 0.".format(I.OBS_DIM, len(I.NEW), I.N_HANDS - len(I.NEW), I.N_HANDS - 1, I.N_BRAIN,
                                                           I.N_HANDS, I.OBS_DIM - I.N_HANDS), "",
         "| Column | Group | Input |", "|---|---|---|"]
    for k in range(I.N_HANDS - len(I.NEW), I.OBS_DIM):
        g, n = I.STATEMENT[k]
        L.append("| {} | {} | {} |".format(k, cell(g), cell(n)))
    L += ["", "### The weapon keys he cannot use", "",
          "Where his network's WEAPON_KEY_MASK is true (the per-player block above: {}), the weapon key's score for a weapon he does not "
          "own, or owns with less than a round, is set to {} (\"never\") after every add, read from his own inputs ('owns <weapon>', "
          "'ammo: <weapon>'), in the rollout's draw, the learner's recomputation, the checks and the server alike (teacher/torch_policy.py "
          "wkey_mask): the weapons in key order {}.".format(S.WEAPON_KEY_MASK, PS.WKEY_OUT, ", ".join(TP.WKEY_WEAPONS)), "",
          "### The targets that lead nowhere", "",
          "Where his network's ABSENT_TARGET_MASK is true (the per-player block above: {}), the score of every target that leads nowhere "
          "for him for the whole round is set to {} (\"never\") after every add of the hands' scores but the slow plan's pull and the "
          "fight lever (finite; the lever adds to \"the enemy\" only), in the rollout's draw, the learner's recomputation, the item "
          "picker's own term, the checks and the server alike (teacher/torch_policy.py target_mask): a kind of item the map has not "
          "(as the railgun on Lost World, or the second yellow armor on a map with one), a holding place the map has not. "
          "The game's own answer (game/game_targets_route.py target_absent: the condition _trip_goal reads) is made with his inputs "
          "each frame and shipped beside them. Never \"none\" or \"the enemy\", and never a target whose item is taken and comes "
          "back.".format(S.ABSENT_TARGET_MASK, PS.ABSENT_OUT), "",
          "### The damage pay", "",
          "A point he deals pays a point's damage pay (game/game_pay.py _step_damage_pay). A point of his own splash costs DMG_TAKEN_W "
          "({}) x a point's pay, as a point of the enemy's damage; falls and hazards cost 1.".format(S.DMG_TAKEN_W), "",
          "### His targets: the pull's floor, the decay", "",
          "The slow plan's pull adds pull_g x log(max(plan odds, floor)) to his target scores; the floor is each save's own "
          "(head2.slowplan.floor, read by its player in every seat: the checks, the server, the league's seats); in 3.0f's run the "
          "trainer's pull_floor: {}, on every target. No decoupled decay shrinks his "
          "target rows, the item picker's target scores or the weapon key's rows; h2_l2 ({}) decays the fight lever's net and the slow "
          "plan.".format(val("pull_floor"), val("h2_l2")), "",
          "The weapon readouts (game/weapon_readouts.py WS_*, WF_*) are counted, never paid.", ""]
    assert LP.WS_N > 0 and LP.WF_N > 0
    L += card18(G)
    L += f30_parts(G, S, T, val)
    return L


def f30_parts(G, S, T, val):
    """3.0f's own (docs/runs/3.0f/CARD.md): the side tables, the network's new parts, the counterfactual signals and their bounding rule,
    the brain's new readouts, the old weapon scores' fade, from the code and the trainer's [f30] values"""
    import enemy_rows as ER
    import situation as SI
    import weapon_rows as WR
    import cf_common  # noqa: F401  (it brings in its parts)
    import cf_rocket as CR
    from teacher import ahead as AH
    from teacher import fightnet as FN
    from teacher import head2_np as H2N
    from teacher import side30f as SF
    from teacher import tracker as TR
    notes = toml_notes_train()
    L = ["### 3.0f: the side tables (game/weapon_rows.py, game/enemy_rows.py, game/situation.py; the card's section 1)", "",
         "Made by observe() for every seat whose per-player SIDE_TABLES is on (the block above: {}), stored once beside the frame, not in the "
         "flat inputs: his nine weapon rows ({} columns and {} added, each with a known flag, worked out for a weapon he does not own "
         "too), the enemy's nine rows ({} columns, from his own senses: game/fair_records.py), the situation block ({} columns, {} of "
         "them the brain's beliefs filled by the one seat runner), and his own facts taken by name from his inputs ({} columns, "
         "teacher/side30f.py TOWN). Every cell a value and a known flag. The enemy's rows: {}. The block: {}.".format(
             S.SIDE_TABLES, len(WR.COLUMNS), len(WR.ADD_COLUMNS), len(ER.COLUMNS), len(SI.COLUMNS), len(SI.PLACEHOLDERS),
             len(SF.TOWN), ", ".join(ER.COLUMNS), ", ".join(SI.COLUMNS)), "",
         "### 3.0f: the network's new parts (teacher/side30f.py; the card's sections 3a to 3d)", "",
         "The side part (one layer of {} over each kind of row, pooled; its add to his memory's input {} wide, at zero), the every-frame "
         "part ({} wide, on his memory before the frame and the tables, its gradient cut from the brain: 'a shot now would hit' with "
         "each weapon; 3.0g-nc deleted its worth answer), the weapon chooser ({} wide, one network over the nine weapons: his memory, the "
         "weapon's row, the enemy's row of it, the every-frame answers, the side features; its score for the weapon in hand on 'press "
         "nothing' too), the movement-and-aim part version 3 (four reading layers at zero: the keys, the aim, the hold trigger, the "
         "click trigger), the click trigger for the weapons {} (a copy of 3.0d's fire scores, forced off on a frame the weapon cannot "
         "fire by the game's own test, that frame left out of the learner), the body keys redrawn by the coupling once the weapon is "
         "known. The weapon key's scores are the old ones (pi rows {}:{}, learnt by the usual pay: 3.0g-nc took back 3.0g's H1 freeze) plus the "
         "chooser's. (ex_3.0_3) A network made since: the chooser's scores centred over the weapons he can pick that frame (owned, with "
         "ammo), then bounded, {} x tanh(score / {}), so two weapons' adds are at most {} apart, the centred scores costing {} x their mean "
         "square; a save made before it plays its own scores unbounded.".format(
             SF.WIDTHS["read"], SF.WIDTHS["mem"], SF.WIDTHS["efp"], SF.WIDTHS["chooser"],
             ", ".join(G.WEAPONS[w] for w in SF.CLICK), SF.HAND_O, SF.HAND_O + SF.HAND_D, SF.CHOOSER_BOUND, SF.CHOOSER_BOUND,
             2 * SF.CHOOSER_BOUND, val("chooser_cost")), "",
         "The item picker's item facts ({}; head2.xinp at zero) and the fight lever's fight facts ({} numbers: the {} of his own inputs {}, then "
         "{} of the seat runner's: {}; xin at zero) are given by "
         "the one seat runner (teacher/seat30f.py: the stack he was short by; the brain's answers; the big three's pads from his own item "
         "belief, the game's pad_belief, never the truth; 3.0g-nc deleted the price of a missing weapon).".format(
             ", ".join("{}: {}".format(*x) for x in H2N.X30F_OBS) + "; " + ", ".join(H2N.X30F_SEAT), len(H2N.X30F_OBS) + len(FN.X30F_SEAT),
             len(H2N.X30F_OBS), ", ".join("{}: {}".format(*x) for x in H2N.X30F_OBS), len(FN.X30F_SEAT), ", ".join(FN.X30F_SEAT)), "",
         "### 3.0f: the brain's new readouts and its shot count (the card's section 4)", "",
         "The tracker's new outputs ({}), the readout ahead's ({}: his place in half a second; where he next appears and its chance "
         "within 2 s), trained on the simulator's truth, cut from the game's losses; the brain reads the count of the enemy's shots he "
         "perceived by weapon over each tick (game/fair_records.py fr_shot; belief.shots at zero).".format(", ".join(TR.OUTS30F),
                                                                                                        ", ".join(AH.X30F_PARTS)), "",
         "### 3.0f: the aim signal and its bounding rule (3.0f's card, sections 2c and 2i; settings/train30.toml [f30] and [g30])", "",
         "Worked out by the game for every seat whose AIM_LABEL is on (the block above: {}), after the fact, drawing no random "
         "number (game/cf_aim.py: the aim label of the instant weapons; game/ledger.py: the fight's close from his own delayed senses, "
         "which the stack he was short by reads); the aim label a learning signal for turn and pitch, never pay "
         "(teacher/train/cf_loss30f.py). 3.0g deleted 3.0f's weapon, fire, freelook, price and dodge labels. (ex_3.0_3) Which weapons the "
         "aim lesson, the fire-now-or-wait lesson and the out-of-sight aim lesson judge are the run's settings (lesson_aim_weapons, "
         "lesson_click_weapons, lesson_preaim_weapons); the rocket launcher, where named, by the rocket he did not fire flown on the recorded "
         "game (game/cf_rocket.py: {:.1f} s at most, the enemy within {:.0f} units; fire now against his next real rocket within {} "
         "frames).".format(S.AIM_LABEL, CR.FLIGHT_FRAMES * 0.025, CR.NEAR_UNITS, CR.WAIT_FRAMES),
         "", "| Name | Value | Description |", "|---|---|---|"]
    for nm, (v, d) in sorted(notes.items()):
        L.append("| {} | {} | {} |".format(nm, cell(v), cell(d)))
    L += [""]
    return L


def toml_notes_train():
    """{name: (value as written, description)} of settings/train30.toml's [f30] and [g30] tables, from the file's own lines"""
    out, on = {}, False
    for ln in open(os.path.join(ROOT, "settings", "train30.toml"), encoding="utf-8"):
        s_ = ln.strip()
        if s_.startswith("["):
            on = s_ in ("[f30]", "[g30]")
            continue
        m = re.match(r"^([A-Za-z_0-9]+)\s*=\s*([^#]+?)\s*(?:#\s*(.*))?$", s_) if on else None
        if m:
            out[m.group(1)] = (m.group(2), m.group(3) or "")
    return out


def card18(G):
    """3.0e's card 18 (and W-128): the weapon rows, the weapon that will be in his hand, the movement-and-aim part's version 2"""
    import weapon_rows as WR
    from teacher.train import move_aim as MA
    L = ["### The aim and the trigger know the weapon (card 18)", "",
         "The movement-and-aim part is version 3 in 3.0f's saves (version 2's shape and its block, above; {} hidden; teacher/train/move_aim.py): the aim's and the fire's hidden "
         "layers read, beside what they read in version 1, the row of the weapon that will be in his hand this frame; each has nine more "
         "final layers, one a weapon, reading [its hidden layer, the row], the one of that weapon added to the shared final layer's add; "
         "the fire's hidden layer and its per-weapon layers also read the trigger's facts after the turn (below). Every new weight starts "
         "at zero. The size cost is charged on the keys', the shared aim's and the shared fire's adds only. A version-1 part (3.0d's end, "
         "the control, every league file) reads no row.".format(list(MA.MoveAim().hidden)), "",
         "The weapon that will be in his hand (game/keys_will_play.py, weapon=True): the weapon key drawn after the weapon keys' own "
         "100 ms hold (game_keys._fingers), then game_hand.weapon_after_key (a weapon he does not own, or a seat waiting to respawn, keeps "
         "his weapon): the step's own rule.", "",
         "The rows (game/weapon_rows.py, made by observe() for every seat and weapon, {} columns): the fixed ones from the tables the "
         "simulator fires with (values in the weapons' order {}), then the live ones:".format(WR.WIDTH, ", ".join(G.WEAPONS)), "",
         "| Column | Name | Holds | Values (fixed) |", "|---|---|---|---|"]
    for j, (nm, desc, src, vals) in enumerate(WR.FIXED):
        L.append("| {} | {} | {} (from {}) | {} |".format(j, cell(nm), cell(desc), cell(src), ", ".join("{:.4g}".format(v) for v in vals)))
    for j, (nm, desc) in enumerate(WR.LIVE):
        L.append("| {} | {} | {} | |".format(WR.N_FIXED + j, cell(nm), cell(desc)))
    L += ["", "The columns added to each row for a seat whose SIDE_TABLES is on (game/weapon_rows.py ADD, wrows_add: 3.0f's, ex_3.0_2's rail and "
          "out-of-sight ones, ex_3.0_3's rocket ones), each with its known flag:", "", "| Column | Name | Holds |", "|---|---|---|"]
    for j, (nm, desc) in enumerate(WR.ADD):
        L.append("| {} | {} | {} |".format(WR.WIDTH + j, cell(nm), cell(desc)))
    L += ["", "The trigger's facts after the turn (W-128; game/weapon_rows.py after_turn on game/game_hand.py shot_view_change: the game's "
          "own hand code without its noise, on a copy of his hand's state, gives how far his view will have moved when a shot fired this "
          "frame leaves: the frame's yaw turn x its first substep's share, the end pitch):", "",
          "| Column | Name | Holds |", "|---|---|---|"]
    for j, (nm, desc) in enumerate(WR.AFTER):
        L.append("| {} | {} | {} |".format(j, cell(nm), cell(desc)))
    L += [""]
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = write(*load())
    if a.check:
        old = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if old == text:
            print("SPEC.md is what the code and the settings give")
            return 0
        d = list(difflib.unified_diff(old.splitlines(), text.splitlines(), "SPEC.md", "from the code", lineterm="", n=0))
        print("SPEC.md differs from what the code and the settings give ({} lines differ):".format(
            sum(1 for x in d if x[:1] in "+-" and x[:3] not in ("+++", "---"))))
        print("\n".join(d[:40]))
        return 1
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote SPEC.md: {} lines".format(text.count("\n")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
