"""The names' suite's findings: a name or a description that does not say what the code holds, found by a test of the suite
(stage 7). Each is shown by a test marked xfail(strict=True) whose reason is the finding's text (F.text(key)), so the suite lists
it and a fix shows up as a failure to update here. Faults already listed in docs/design/CARRY_REPORT.md are in tests/known_faults.py.

Each entry: key -> (group, input or part, what the declaration or name says, what the code holds)."""

FINDINGS = {
    "mouse speed is the command, not the view's turn": (
        "self", "mouse speed: turn; mouse speed: pitch",
        "his view's turn on this frame as his hand moved it (self.mv)",
        "the hand's smoothed command (mv, MOUSE_SMOOTH 0.75 a frame) / 30: the view itself turns by the hand's bandwidth stage "
        "(hb, HB_FC 4 Hz) plus noise, so on the first frame of a 15 deg command the input says 3.75 deg and the view turns 1.7"),
    "damage dealt does not include his own splash": (
        "enemy; hits; what he knows of the enemy",
        "damage he dealt since the enemy's spawn, own splash included; damage dealt this frame, own splash included; damage he "
        "dealt since the enemy's spawn, own splash included (second copy)",
        "his own splash on himself included (game_step: dmg_life += dealt)",
        "the damage he dealt to the enemy only: every caller of _book leaves out v == i (game_weapons), so the damage book never "
        "holds (i, i) and a rocket at his own feet adds 0 to all three (and 0 to the damage-dealt pay) while it costs him health. "
        "Corrected wording: 'damage he dealt the enemy since the enemy's spawn' and 'damage he dealt the enemy this frame' (his "
        "own splash is not counted)"),
}


def text(key):
    g, what, says, holds = FINDINGS[key]
    return "FINDING [{}] {}: the declaration says {!r}; the code holds {}".format(g, what, says, holds)
