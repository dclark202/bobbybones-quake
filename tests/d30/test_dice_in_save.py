"""(3.0d, CARD D2; CLAUDE.md rules 8 and 10) AIM_DICE_MEMORY_MS is written into his save at the value in force: the run's schedule moves
the trainer's aim_dice_memory_ms, the rollout plays it, and the save's [player] block carries it (teacher/train/setup_league30.py
learner_block, which save_checkpoint writes as the save's player block). Feeds the decision: does a 3.0d save play, in every seat,
the dice memory it trained with?

    python -m tests.d30.test_dice_in_save [<run folder> ...]

- docs/runs/3.0d/run.toml's schedule: 0 ms at run-update 0, 127 / 25 ms more each update, 127 ms from run-update 25 on;
- learner_block on the settings file with the value in force set to each of 0, 40.64 and 127 ms: the block's AIM_DICE_MEMORY_MS is
  that value, its HOLD_TARGETS the network's, every other per-player name the settings file's;
- for each run folder given (a short trainer run from 3.0d's start, e.g. data/runs/duel_gru_3_0d_fulltest8): its last save
  (policy.pt) holds in its player block the dice memory its last update played (metrics.jsonl's last d30.aim_dice_memory_ms), and that
  is the schedule's value at that update's run-update."""
import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def main():
    root = C.setup()
    sys.path.insert(0, os.path.join(C.ROOT, "game"))
    import settings
    from teacher.train import settings30
    from teacher.train.setup_league30 import learner_block
    T = settings30.load()
    run = settings30.run_file(os.path.join(C.ROOT, "docs", "runs", "3.0d", "run.toml"), T)
    vals = [settings30.schedules_at(run, u)["aim_dice_memory_ms"] for u in range(30)]
    C.check(all(abs(v - 127.0 * min(1.0, u / 25.0)) < 1e-9 for u, v in enumerate(vals)),
            "run.toml's aim_dice_memory_ms at run-updates 0, 1, 2, 24, 25, 29: {}".format([round(vals[u], 3) for u in (0, 1, 2, 24, 25, 29)]))
    S = settings.game()
    file_block = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    for v in (0.0, 40.64, 127.0):
        blk = learner_block(SimpleNamespace(S=S, DICE_IN_FORCE=[v], HOLD_T=False,     # (3.0d-rr, ex_3.0_2: the run's no_lg, dmg_w and
                                            a=SimpleNamespace(no_lg=S.NO_LG, dmg_w=S.DMG_W,   # unowned_in_pay, here the file's own)
                                                              unowned_in_pay=S.UNOWNED_IN_PAY,
                                                              rail_far_pay=S.RAIL_FAR_PAY, predicts_enemy_right=S.PREDICTS_ENEMY_RIGHT,
                                                              sees_enemy_right=S.SEES_ENEMY_RIGHT)))      # (ex_3.0_3)
        others = {k: x for k, x in blk.items() if k not in ("AIM_DICE_MEMORY_MS", "HOLD_TARGETS")}
        C.check(blk["AIM_DICE_MEMORY_MS"] == v and blk["HOLD_TARGETS"] is False and set(blk) == set(file_block)
                and all(others[k] == file_block[k] for k in others),
                "learner_block with {} ms in force: AIM_DICE_MEMORY_MS {}, HOLD_TARGETS {}, the {} other names the settings file's".format(
                    v, blk["AIM_DICE_MEMORY_MS"], blk["HOLD_TARGETS"], len(others)))
    import torch
    for folder in sys.argv[1:]:
        folder = folder if os.path.isabs(folder) else os.path.join(root, folder)
        recs = [json.loads(x) for x in open(os.path.join(folder, "metrics.jsonl"), encoding="utf-8") if x.strip()]
        last = [r for r in recs if (r.get("d30") or {}).get("aim_dice_memory_ms") is not None][-1]
        ck = torch.load(os.path.join(folder, "policy.pt"), weights_only=False, map_location="cpu")
        saved = float(ck["player"]["AIM_DICE_MEMORY_MS"])
        ru = int(last["run_update"])
        C.check(abs(saved - float(last["d30"]["aim_dice_memory_ms"])) < 1e-9 and abs(saved - vals[min(ru, 29)]) < 1e-9,
                "{}: the save's AIM_DICE_MEMORY_MS {} ms; its last update (run-update {}) played {} ms; the schedule's {} ms".format(
                    os.path.basename(folder), saved, ru, last["d30"]["aim_dice_memory_ms"], round(vals[min(ru, 29)], 4)))
    C.finish()


if __name__ == "__main__":
    main()
