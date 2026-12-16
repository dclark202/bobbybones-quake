"""(3.0d-rr, docs/runs/3.0d-rr/CARD.md "The run") 3.0d-rr's start folder made from 3.0g-nc's (teacher/train/make_start_30gnc.py:
data/runs/start_30gnc_from_30d, 3.0d's end made 3.0g-nc-shaped), read only. Nothing of the network changes: his save is 3.0g-nc's start with
NO_LG true in its [player] block (CLAUDE.md rule 10: the ban is his, in every seat any later save of his plays); the league holds one file,
3.0d's end (the control) as an anchor, drawn every time by the run's anchor_p 1.

    python -m teacher.train.make_start_30drr [--src data/runs/start_30gnc_from_30d] [--dst data/runs/start_30drr_from_30d]

Paths are under the main checkout (the folder that holds data/). --dst must be a NEW folder (refused if it exists: nothing is ever
replaced; nothing is ever deleted). What it writes into --dst:
  policy.pt                  3.0g-nc's start, its [player] block with NO_LG true (every other value as 3.0g-nc's start holds it; the block
                             must otherwise be the settings file's as the trainer would write it, or it is refused)
  opt.pt, metrics.jsonl      3.0g-nc's start's, the same bytes
  control_30d_end.pt         3.0d's end (list 30e, its own block: no NO_LG, so false), the same bytes
  snapshots/anchor_30d_end.pt   the control's bytes: the league's one opponent (an anchor: setup_league30 loads snapshots/anchor_*.pt)
  start_record.json          what the start was made from
The test: tests/rr/test_start_30drr.py."""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

COPIED = ("opt.pt", "metrics.jsonl", "control_30d_end.pt")
ANCHOR = os.path.join("snapshots", "anchor_30d_end.pt")


def his_block_rr(pol, S):
    """3.0g-nc's start's [player] block with NO_LG true; refused unless every other name is the settings file's value (or the trainer's own:
    AIM_DICE_MEMORY_MS, HOLD_TARGETS, as teacher/train/setup_league30.py learner_block writes them)"""
    blk = dict(pol["player"])
    file_ = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    diff = {k: (blk.get(k), v) for k, v in file_.items() if k not in ("AIM_DICE_MEMORY_MS", "HOLD_TARGETS", "NO_LG") and blk.get(k) != v}
    if diff:
        raise SystemExit("3.0g-nc's start's block differs from the settings file's: {}".format(diff))
    blk["NO_LG"] = True
    return blk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/start_30gnc_from_30d")
    ap.add_argument("--dst", default="data/runs/start_30drr_from_30d")
    o = ap.parse_args()                                     # (not `a`: teacher/train/settings30.py reads every a.<name> here as a trainer setting)
    main_root = C.setup()
    import torch
    import settings
    from teacher.train import save30
    src, dst = (p if os.path.isabs(p) else os.path.join(main_root, *p.split("/")) for p in (o.src, o.dst))
    if os.path.exists(dst):
        raise SystemExit("{} exists: the start folder is made new (nothing is ever replaced)".format(dst))
    S = settings.game()
    pol = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    pol = dict(pol, player=his_block_rr(pol, S))
    _, lst = save30.statement_of(pol, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(pol), lst)[0])
    if blk["NO_LG"] is not True:
        raise SystemExit("the checks' reader reads NO_LG {} from the new save".format(blk["NO_LG"]))
    ctl = torch.load(os.path.join(src, "control_30d_end.pt"), weights_only=False, map_location="cpu")
    _, lc = save30.statement_of(ctl, "control_30d_end.pt")
    if save30.player_flat(save30.player_block(save30.record_of(ctl), lc)[0])["NO_LG"] is not False or "turn_mid30" not in ctl:
        raise SystemExit("the control reads NO_LG true, or is not a league file (turn_mid30)")
    os.makedirs(os.path.join(dst, "snapshots"))
    torch.save(pol, os.path.join(dst, "policy.pt"))
    for f in COPIED:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    shutil.copy2(os.path.join(src, "control_30d_end.pt"), os.path.join(dst, ANCHOR))
    json.dump(dict(src=o.src, made_by="teacher/train/make_start_30drr.py", policy="3.0g-nc's start, its player block's NO_LG true",
                   copied=list(COPIED), league=[ANCHOR.replace(os.sep, "/") + " (control_30d_end.pt's bytes)"]),
              open(os.path.join(dst, "start_record.json"), "w", encoding="utf-8"), indent=1)
    print("done: {} (policy.pt NO_LG true; {} copied; the league: {})".format(dst, ", ".join(COPIED), ANCHOR), flush=True)


if __name__ == "__main__":
    main()
