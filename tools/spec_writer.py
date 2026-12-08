"""Writes SPEC.md (the repository's root) from the code and settings/game.toml: what actually plays (CLAUDE.md, "Read": SPEC.md).

    python tools/spec_writer.py            writes SPEC.md
    python tools/spec_writer.py --check    exits 1 and names the first differences when SPEC.md is not what the code and the
                                           settings give (a run's start refuses then: CARRY_PLAN.md, "SPEC.md")

Every input (game/inputs_declared.py: group, name, what it holds, unit, range, sense, the pros' data), every output (the action's
columns, game_base2.ACTION_DIMS, with each choice from the code's own tables: TURN, PITCH, WEAPONS, INTENTS), every goal (INTENTS:
where each leads, game_targets._trip_goal), every pay term (game_base2.PAY_TERMS) and every [pay] value, the hand's and the senses'
limits (the per-player block [player.*] whole, and the code's own constants for them), the names that do not do what they say
(tests/names/findings.py, tests/known_faults.py). Deterministic: the code's order, or sorted; no time stamp; no absolute path.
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

LIMITS = ("TURN_CAP", "MOUSE_SMOOTH", "MOUSE_SMOOTH_FINE", "ZOOM", "FINGER_HOLD", "ZOOM_HOLD", "INTENT_EVERY",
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
    L += ["## Goals", "", "The intention's choices (INTENTS), read once every {} frames per seat (staggered) and at once after a spawn; "
          "the target held {} s (INTENT_HOLD).".format(G.INTENT_EVERY, S.INTENT_HOLD), "",
          "| # | Goal | Where its way leads |", "|---|---|---|"]
    for k, g in enumerate(G.INTENTS):
        where = GOALS.get(g, "holding place {} of the map's list (sim/pro_holds/<map>.json, the file's order; the pros' data)".format(g[1:]))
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
    L += ["## Names that do not do what they say", "", "Findings of the names' suite (tests/names/findings.py):", ""]
    for key in sorted(F.FINDINGS):
        L.append("- " + cell(F.text(key)))
    L += ["", "Known faults (tests/known_faults.py):", ""]
    for key in sorted(K.FAULTS):
        L.append("- " + cell(K.text(key)))
    L.append("")
    return "\n".join(L)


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
