"""The known faults: old code that does not do what its name or its description says, as docs/design/CARRY_REPORT.md and STATE.md
list them (found while carrying, declaring and splitting the game), each with where it is, what the code does, and the test that
shows it (or why there is none). Kept visible here, not hidden: a test that shows a fault the name claims otherwise is an expected
failure whose reason is the fault's text (text(key)); one that shows what the code does passes. Nothing here changes the game.

A finding made by the names' suite itself (stage 7) is in tests/names/findings.py."""

FAULTS = {
    "the enemy goal leads to an item": dict(
        where="game/game_targets.py, _trip_goal, for a seat whose ENEMY_WAY is off (3.0c's value; fixed per seat in 3.0d)",
        does="the goal 'EN' (the enemy) leads to the route goal nearest in seconds to where he believes the enemy is: an item's "
             "place or a holding place, not the enemy (the route field has no row for an arbitrary point)",
        test="tests/names/test_outputs.py::test_intention_enemy_leads_to_him (expected failure)"),
    "ways constant 0": dict(
        where="game/game_inputs.py, _in_ways",
        does="returns its zeros before computing: the seven 'ways' inputs are 0 on every frame (the dead code after the return "
             "would give his way as a one-hot, the second and third ways' extra seconds / 5 and whether each differs)",
        test="tests/names/test_claims.py::test_claim_b_ways_constant_zero"),
    "coming or going constant 0": dict(
        where="game/game_senses.py, hear, for a seat whose HEAR_TREND is off (3.0c's value; live per seat in 3.0d)",
        does="a closing speed of 0 for every sound: 'hearing: coming or going' is 0 on every frame",
        test="tests/names/test_claims.py::test_claim_c_coming_or_going"),
    "gauntlet ammo constant 0": dict(
        where="game/inputs_groups.py, _in_weapons (AMMO_MAX for the gauntlet 1); no spawn, pickup, pack or drop gives it ammo",
        does="'ammo: gauntlet' is 0 on every frame",
        test="tests/names/test_claims.py::test_claim_c_gauntlet_ammo"),
    "the line is rail and lightning only": dict(
        where="game/game_senses.py, note_shots (the trail)",
        does="the enemy's shot line is recorded for the railgun and the lightning gun only, not for bullets (renamed at step 2 "
             "from 'bullet, rail or lightning line' to 'rail or lightning line')",
        test="tests/names/test_inputs_fight.py::test_shot_line_rail_not_bullets"),
    "mega and red armor flags by hearing only": dict(
        where="game/game_senses.py, note_pickup, for a seat whose ENEMY_ITEM_SEEN is off (3.0c's value; fixed per seat in 3.0d)",
        does="'enemy has the mega health / red armor' is set for a listener within earshot of the pickup, seen or not; a pickup "
             "seen from beyond earshot does not set it (the count 'times he took ...' counts seen or heard)",
        test="tests/names/test_claim_enemy_has_item.py"),
    "noise near a believed enemy is not delayed": dict(
        where="game/game_senses.py, note_noise, for a seat whose NOISE_DELAYED is off (3.0c's value; fixed per seat in 3.0d)",
        does="tests the last known places (known2) as they stand when it runs: the enemy's true place one frame (25 ms) old, "
             "not as old as his reaction time; the belief's clock (v02_bt < 3 s) is the delayed one",
        test="tests/names/test_claims.py::test_claim_d_noise_near_believed_enemy"),
    "every enemy death is known": dict(
        where="game/game_senses.py, note_death",
        does="every death of the enemy is known to him wherever it happens (as the game's frag message tells it): 'enemy's last "
             "death known' and its clock",
        test="tests/names/test_inputs_memory.py::test_enemy_death_known_anywhere"),
    "one game a process": dict(
        where="game/duel_env_ffa.py and the engine library (data's qsim.dll)",
        does="a second game built in the same process plays differently from the first (the library keeps its parameters "
             "between worlds)",
        test="tests/names/game.py, build: refuses a second game in a process (the suite runs one file a process)"),
    "a cache key of id()": dict(
        where="game/game_senses.py, _pvs_key",
        does="hearing's cache key holds id() of the state array, a value no two processes share",
        test="none: not a behaviour of the game (the replay proof leaves it out of the state's hash)"),
    "close spawns at the build": dict(
        where="game/duel_env_ffa.py, new_game (CLOSE_P_FIRST = 1.0)",
        does="the game is built with close_p 1.0 and set to CLOSE_P 0 a moment later, so the spawns drawn during the build use 1.0",
        test="none: kept as 3.0c played it (whether those spawns survive the first frame's new rounds was not read)"),
    "the numbers depend on numpy and scipy": dict(
        where="the nav fields' nearest-point tree (scipy.spatial.cKDTree)",
        does="another numpy / scipy answers other distances and nodes: the game is not the same game",
        test="settings/__init__.py refuses another interpreter (settings/interpreter.toml)"),
    "dead stores and a check that checks nothing": dict(
        where="game_senses._step_sight_and_hearing (heard twice), the set-up (vel_frames and pvs set twice), game_base1 "
              "(assert not False or ...); (step's prev_nc, wy_, took_f, _nn_spd, the second sm and _setup_hand_and_hops' assert went "
              "with the rename, W-038)",
        does="the first value is overwritten unread; the assert always passes",
        test="none: no behaviour"),
}


def text(key):
    f = FAULTS[key]
    return "KNOWN FAULT [{}] in {}: {}".format(key, f["where"], f["does"])
