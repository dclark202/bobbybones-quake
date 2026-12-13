"""(3.0e; CLAUDE.md rules 8 and 10; the worker's first finding of 12-11) Every per-player name 3.0e added that 3.0f keeps
(WEAPON_KEY_MASK; change 19's ABSENT_TARGET_MASK) and W-105's SENSE_POINT is carried by a save and read back the same by every reader of a save's [player] block: the
trainer's and the checks' (teacher/train/save30.py player_block, which refused SENSE_POINT before this build: "not a per-player name"),
the settings loader (settings.read with a save's block), the game's seats (set_seat_block), the network's own settings
(teacher/policy_check.py player_settings: the weapon keys' mask) and the server's (server/seat.py reads player_block). A save made before a
name (3.0d's end: its block lacks them) plays the value the name had in 3.0d's game (game/settings_30c.py BEFORE_31, BEFORE_30E). (3.0f
S0) The two names 3.0e added that 3.0f deleted (LG_PG_IN_GAME, ROCKET_INPUTS_OWNED: game/settings_30c.py RETIRED) are dropped by name
from a 3.0e save's block by save30 and the game's seats, and are in no reader's names. Feeds the decision: may saves made since 3.0e be
played in the trainer, the checks and on the server?

    python -m tests.e30.test_names_30e

A block is saved (torch.save, as the trainer's save_checkpoint writes it) and loaded; a few seconds, one game of 2 matches."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

NEW = dict(WEAPON_KEY_MASK=True, SENSE_POINT=True, ABSENT_TARGET_MASK=True)
BEFORE = dict(WEAPON_KEY_MASK=False, SENSE_POINT=False, ABSENT_TARGET_MASK=False)
GONE = dict(LG_PG_IN_GAME=False, ROCKET_INPUTS_OWNED=True)      # (3.0f S0: deleted; a 3.0e save holds them)
SAVE_30D = os.path.join("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")


def main():
    main_root = C.setup()
    import numpy as np
    import torch
    import settings
    from teacher import policy_check as PC
    from teacher.train import save30
    S = settings.read(settings.DEFAULT)
    file_block = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    C.check(all(k in file_block for k in NEW), "the settings file's [player] block names the three: {}".format(
        {k: file_block.get(k) for k in NEW}))
    names = {k for ns in save30.PLAYER_NAMES.values() for k in ns}
    C.check(set(file_block) == names, "save30's per-player names are the settings file's [player] block's, whole ({} names; differ: {})".format(
        len(names), sorted(set(file_block) ^ names)))
    # 1. a save holding the four (and the rest of the file's block) is read back with their values
    blk = dict(file_block, **NEW)
    path = os.path.join(tempfile.mkdtemp(prefix="names30e_"), "save.pt")
    torch.save(dict(player=blk, env_vars={}, live={}, react_ms=100.0, acquire_ms=175.0, no_walk=False), path)
    ck = torch.load(path, weights_only=False)
    try:
        got, src = save30.player_block(save30.record_of(ck), "30e")
        flat = save30.player_flat(got)
        C.check(all(flat[k] == v for k, v in NEW.items()), "save30.player_block reads the three back as saved: {}".format(
            {k: flat[k] for k in NEW}))
    except ValueError as e:
        C.check(False, "save30.player_block refuses the saved block: {}".format(e))
        flat = None
    ps = PC.player_settings(ck)
    C.check(ps["wkey_mask"] is True, "policy_check.player_settings: the weapon keys' mask as saved (on): {}".format(ps["wkey_mask"]))
    C.check(ps["absent_target_mask"] is True, "policy_check.player_settings: the mask of the targets that lead nowhere as saved (on): {}".format(
        ps["absent_target_mask"]))
    if flat is not None:
        Sb = settings.read(settings.DEFAULT, player=got)
        C.check(all(getattr(Sb, k) == v for k, v in NEW.items()), "settings.read with the save's block: the three as saved: {}".format(
            {k: getattr(Sb, k) for k in NEW}))
    # 2. 3.0d's end: its block lacks the four; every reader plays 3.0d's value
    ck_d = torch.load(os.path.join(main_root, SAVE_30D), weights_only=False, map_location="cpu")
    C.check(not any(k in ck_d["player"] for k in NEW), "3.0d's end's saved block names none of the three")
    got_d, src_d = save30.player_block(save30.record_of(ck_d), "30d")
    flat_d = save30.player_flat(got_d)
    C.check(all(flat_d[k] == v for k, v in BEFORE.items()), "save30.player_block of 3.0d's end: 3.0d's values {} (sources: {})".format(
        {k: flat_d[k] for k in BEFORE}, sorted({src_d[k] for k in BEFORE})))
    C.check(PC.player_settings(ck_d)["wkey_mask"] is False and PC.player_settings(ck_d)["absent_target_mask"] is False,
            "policy_check.player_settings of 3.0d's end: the weapon keys unmasked, the targets that lead nowhere unmasked")
    Sd = settings.read(settings.DEFAULT, player={p: {k: v for k, v in ns.items() if k not in NEW} for p, ns in got_d.items()})
    C.check(all(getattr(Sd, k) == v for k, v in BEFORE.items()), "settings.read with 3.0d's end's block lacking them: {}".format(
        {k: getattr(Sd, k) for k in BEFORE}))
    # 3. the game's seats: a block naming them plays them; a block lacking them plays 3.0d's values
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    env = E.new_game("toxicity", 2, 3)
    env.set_seat_block(np.array([0, 1]), blk)
    env.set_seat_block(np.array([2, 3]), ck_d["player"])
    for k, v in NEW.items():
        C.check(bool(env.seat(k)[0]) == v and bool(env.seat(k)[2]) == BEFORE[k],
                "set_seat_block: {} {} for the seats of the saved block naming it, {} for 3.0d's end's".format(k, bool(env.seat(k)[0]),
                                                                                                         bool(env.seat(k)[2])))
    # 4. (3.0f S0) a 3.0e save's block holding the two deleted names: read with them dropped, by name (save30, the game); no reader
    #    knows them
    C.check(not any(k in file_block or k in names or k in E.DuelEnv.SEAT_AIM for k in GONE),
            "the deleted names {} are in neither the settings file's block, save30's names nor the game's per-seat names".format(list(GONE)))
    torch.save(dict(player=dict(blk, **GONE), env_vars={}, live={}, react_ms=100.0, acquire_ms=175.0, no_walk=False), path)
    try:
        got_e, _ = save30.player_block(save30.record_of(torch.load(path, weights_only=False)), "30e")
        flat_e = save30.player_flat(got_e)
        C.check(not any(k in flat_e for k in GONE) and all(flat_e[k] == v for k, v in NEW.items()),
                "save30.player_block of a 3.0e save holding {}: read, the two dropped, the rest as saved".format(GONE))
    except ValueError as e:
        C.check(False, "save30.player_block refuses a 3.0e save holding the deleted names: {}".format(e))
    rest = env.set_seat_block(np.array([0, 1]), dict(blk, **GONE))
    C.check(not any(k in rest for k in GONE) and not any(k in env.seat_settings for k in GONE),
            "set_seat_block of a 3.0e save holding the two: taken, the two dropped (not handed back, no per-seat value)")
    # 5. an unknown name is still refused, never ignored (save30, the game)
    bad = dict(blk, NOT_A_NAME=1.0)
    torch.save(dict(player=bad, env_vars={}, live={}, react_ms=100.0, acquire_ms=175.0, no_walk=False), path)
    try:
        save30.player_block(save30.record_of(torch.load(path, weights_only=False)), "30e")
        C.check(False, "save30.player_block refuses a name nothing plays")
    except ValueError:
        C.check(True, "save30.player_block refuses a name nothing plays")
    C.finish()


if __name__ == "__main__":
    main()
