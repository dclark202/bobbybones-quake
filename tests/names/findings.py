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
    "ITEM_FLAT never pays": (
        "pay", "ITEM_FLAT = 'MH:0.35,RA:0.30,YA:0.15' (settings [pay]); the terms item_MH, item_RA, item_YA",
        "a flat pay for taking the mega, the red armor, the yellow armor",
        "nothing: in game_step._step_items the flat pay is the `elif` of the by-points pay, which is on whenever ITEM_RATE_HP, "
        "ITEM_RATE_AR or ITEM_PT_LO is above 0 (all three are), and every ITEM_FLAT item is a health or an armor; the terms "
        "item_MH / item_RA / item_YA hold the by-points pay (ITEM_PT_LO 0.004 a point up to 100, ITEM_PT_HI 0.002 above): the "
        "mega from 100 health pays 0.2, not 0.35. ITEM_FLAT is a non-zero setting that pays nothing (rule 7)"),
    "zoom output does nothing": (
        "outputs", "zoom (action column 8)",
        "zoom: his view narrows to ZOOM (0.4)",
        "nothing for a network's seat: game_keys.limit_keys sets the column to 0 for every seat the network plays (ZOOM_OFF, "
        "folded on) before the fingers read it; only a scripted seat's zoom passes. An output switched off and kept (rule 7)"),
    "way output does nothing": (
        "outputs", "his way (action column 12, N_WAYS 3)",
        "his way to his target: the shortest, the second, the third",
        "nothing: game_targets._step_target hands intend() wy_ = None, so the column is never read and env.way stays 0 (the "
        "seven 'ways' inputs that would show it are constant 0 too). An output switched off and kept (rule 7)"),
    "the brain's places are not turned to his facing": (
        "where the brain expects the enemy", "the brain's enemy in 1 / 2 / 4 s: forward, left (6 inputs)",
        "forward (left) in his yaw, from his eyes now",
        "the place turned by his yaw converted to radians twice: game_inputs._in_where_the_brain_expects_the_enemy takes F.yaw "
        "(already radians) through np.radians again, so the turn is yaw x pi / 180 radians (23 deg of yaw turns the place by "
        "0.4 deg): forward and left are near the map's own x and y, not his facing. Up and distance are right. The code is wrong, "
        "not the words (a change in game/, not made here)"),
}


def text(key):
    g, what, says, holds = FINDINGS[key]
    return "FINDING [{}] {}: the declaration says {!r}; the code holds {}".format(g, what, says, holds)
