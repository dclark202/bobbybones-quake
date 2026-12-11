"""W-077: the two copies of 3.0d's end that its two end comparisons play (docs/runs/3.0d/CARD.md "Checks"; CLAUDE.md rule 21).
No code of the game, the teacher or the checks is changed: each copy differs from 3.0d's end only in what the check reads of a save's
settings, and the network's weights are the end's own.

    python docs/runs/3.0d/end_compare/make_saves.py

What the check reads of a save's settings (read in code for W-077):
  - its [player] block, ck["player"] (teacher/train/save30.py record_of, player_block): laid over its seats by the game
    (checks/arena.py set_seat_block; game/game_seats.py), over the file for every seat alike (checks/run.py --player he), and read by
    the network itself for HOLD_TARGETS and AIM_DICE_MEMORY_MS (teacher/policy_check.py player_settings; checks/torch_seats.py);
  - three target rules a seat, from ck["env_vars"] (checks/run.py seat_settings): INTENT_HOLD, CONTACT_FREE, WEAPON_OWN. A save of the
    carried trainer holds only NO_SWITCH there, so the check gives its seats CONTACT_FREE 0 and WEAPON_OWN off, while the trainer
    played them at the file's CONTACT_FREE 1.0 and the game's WEAPON_OWN on (no per-seat value in training: env.contact_seat and
    env.wown_seat are None). The copies carry the three values the control's save holds, which are the ones 3.0d trained with.

Copies (data/ is outside git):
  data/runs/duel_gru_3_0d/checks/end_compare_30c_game/he_30c_game.pt   3.0c's game: ck["player"] = the control's whole block, and
                                                                       the control's three target rules
  data/runs/duel_gru_3_0d/checks/end_compare_own_hands/he_own.pt       3.0d's game, its own block: only the three target rules added
"""
import hashlib
import json
import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
END = os.path.join(ROOT, "data", "runs", "duel_gru_3_0d", "policy.pt")
CONTROL = os.path.join(ROOT, "data", "runs", "start_30d_from_30c", "control_30c_end.pt")
OUT = os.path.join(ROOT, "data", "runs", "duel_gru_3_0d", "checks")
RULES = ("INTENT_HOLD", "CONTACT_FREE", "WEAPON_OWN")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ctl = torch.load(CONTROL, weights_only=False, map_location="cpu")
    rules = {k: ctl["env_vars"][k] for k in RULES}
    told = dict(end=END, end_sha256=sha(END), control=CONTROL, control_sha256=sha(CONTROL), rules_from_control=rules, copies={})
    for name, sub, block in (("30c_game", "end_compare_30c_game", True), ("own", "end_compare_own_hands", False)):
        ck = torch.load(END, weights_only=False, map_location="cpu")
        was = dict(ck["player"])
        ck["env_vars"] = dict(ck.get("env_vars") or {}, **rules)
        if block:
            ck["player"] = dict(ctl["player"])
        changed = {k: [was.get(k), ck["player"].get(k)] for k in sorted(set(was) | set(ck["player"])) if was.get(k) != ck["player"].get(k)}
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
        dst = os.path.join(OUT, sub, "he_{}.pt".format(name))
        torch.save(ck, dst)
        told["copies"][name] = dict(path=dst, sha256=sha(dst), player_block_changed=changed, env_vars=ck["env_vars"])
    print(json.dumps(told, indent=1, default=str))


if __name__ == "__main__":
    main()
