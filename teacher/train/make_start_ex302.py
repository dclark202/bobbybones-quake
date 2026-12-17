"""(ex_3.0_2, docs/exploiters/ex_3.0_2.md "The start") ex_3.0_2's start folder made from 3.0g-nc's (teacher/train/make_start_30gnc.py:
data/runs/start_30gnc_from_30d, 3.0d's end made 3.0g-nc-shaped), read only: as 3.0d-rr's start (teacher/train/make_start_30drr.py) but
without the lightning gun's ban, and with the weapon rows widened by ex_3.0_2's 17 columns (game/weapon_rows.py ADD: "rail ready: ..." and
"where he appears: ..."). Every weight that reads a weapon row (the side part's row layer side.rows and its every-frame part's row layer
side.efp_w, the version-3 block's four reading layers and the chooser's row layer ch_w) gets a column at zero for each new column and for
its known flag; the side config's row names and the version-3 block's row width follow. Every other entry is 3.0g-nc's start's to the bit.
Because every new column's weights are zero, and every layer these reach his play through is zero at this start, he plays as 3.0g-nc's
start (and so as 3.0d's end) to the bit (the test's replay).

His [player] block: 3.0g-nc's start's, with the run's per-player pay (CLAUDE.md rule 10: his in every seat any later save of his plays):
DMG_W "rl 1.25, rg 1.75, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1" (the card's change 4: lightning damage unpaid, rockets and rail paid
more), UNOWNED_IN_PAY "lg" (the lightning gun neither pays nor counts in the pickup order, and the win judge counts it never his), NO_LG
false (he may pick the gun up; its damage pays nothing).

    python -m teacher.train.make_start_ex302 [--src data/runs/start_30gnc_from_30d] [--dst data/runs/start_ex302_from_30d]

Paths are under the main checkout (the folder that holds data/). --dst must be a NEW folder (refused if it exists: nothing is ever
replaced; nothing is ever deleted). What it writes into --dst:
  policy.pt                  3.0g-nc's start, its weapon-row readers widened (widen_rows), its block as above
  opt.pt, metrics.jsonl      3.0g-nc's start's, the same bytes (opt.pt holds no moments of the widened layers: the side part and the
                             version-3 block learn in groups the trainer adds with zero moments, setup_net30 F30_GROUPS)
  control_30d_end.pt         3.0d's end (list 30e, its own block), the same bytes
  snapshots/anchor_30d_end.pt   the control's bytes: the league's one opponent
  start_record.json          what the start was made from
The test: tests/ex302/test_start_ex302.py."""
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
DMG_W = "rl 1.25, rg 1.75, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1"
UNOWNED = "lg"
ROW_READERS = ("side.rows.weight", "side.efp_w.weight", "move_aim.v3.read_keys.weight", "move_aim.v3.read_aim.weight",
               "move_aim.v3.read_hold.weight", "move_aim.v3.read_click.weight", "move_aim.v3.ch_w.weight")


def row_offset(name, side_cfg):
    """where a reader's input holds the weapon row ([its values, their known flags]): side.rows at 0, side.efp_w at 0 (then the enemy's
    row), the reading layers after the side features (side30f.n_parts x read), the chooser's row layer at 0"""
    from teacher import side30f as SF
    if name.startswith("move_aim.v3.read_"):
        return SF.n_parts(side_cfg) * int(side_cfg["widths"]["read"])
    return 0


def widen_rows(ck, new_names):
    """3.0g-nc's start (a save dict) with its weapon-row readers widened to the row names new_names (every old name among them, in any
    place): each reader's weight gets zero columns where a new column or its known flag sits, its old columns moved to their names' places.
    Returns the new dict (the input unchanged)"""
    import copy
    import torch
    side = copy.deepcopy(ck["side"])
    old = list(side["tables"]["row"])
    new = list(new_names)
    missing = [nm for nm in old if nm not in new]
    if missing:
        raise SystemExit("the new row names lack the start's {}".format(missing))
    no, nn_ = len(old), len(new)
    to_new = [new.index(nm) for nm in old] + [nn_ + new.index(nm) for nm in old]   # (the old row's 2 x no columns, in the new row's places)
    model = dict(ck["model"])
    for k in ROW_READERS:
        w = model[k]
        off = row_offset(k, side)
        if w.shape[1] < off + 2 * no:
            raise SystemExit("{} is {} wide: it cannot hold the row at {}".format(k, tuple(w.shape), off))
        out = torch.zeros(w.shape[0], w.shape[1] + 2 * (nn_ - no), dtype=w.dtype)
        out[:, :off] = w[:, :off]
        out[:, [off + j for j in to_new]] = w[:, off:off + 2 * no]
        out[:, off + 2 * nn_:] = w[:, off + 2 * no:]
        model[k] = out
    side["tables"]["row"] = new
    ma = copy.deepcopy(ck["move_aim"])
    if int(ma["v3"]["row"]) != 2 * no:
        raise SystemExit("the version-3 block's row width is {}, not 2 x {}".format(ma["v3"]["row"], no))
    ma["v3"]["row"] = 2 * nn_
    return dict(ck, model=model, side=side, move_aim=ma)


def his_block_ex302(pol, S):
    """3.0g-nc's start's [player] block with DMG_W, UNOWNED_IN_PAY and NO_LG the run's; refused unless every other name is the settings
    file's value (or the trainer's own: AIM_DICE_MEMORY_MS, HOLD_TARGETS, as teacher/train/setup_league30.py learner_block writes them)"""
    blk = dict(pol["player"])
    own = ("AIM_DICE_MEMORY_MS", "HOLD_TARGETS", "NO_LG", "DMG_W", "UNOWNED_IN_PAY")
    file_ = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    diff = {k: (blk.get(k), v) for k, v in file_.items() if k not in own and blk.get(k) != v}
    if diff:
        raise SystemExit("3.0g-nc's start's block differs from the settings file's: {}".format(diff))
    blk.update(NO_LG=False, DMG_W=DMG_W, UNOWNED_IN_PAY=UNOWNED)
    return blk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/start_30gnc_from_30d")
    ap.add_argument("--dst", default="data/runs/start_ex302_from_30d")
    o = ap.parse_args()                                     # (not `a`: teacher/train/settings30.py reads every a.<name> here as a trainer setting)
    main_root = C.setup()
    import torch
    import settings
    import weapon_rows as WR
    import weapon_tables as WT
    from teacher import policy_check as PC
    from teacher.train import save30
    src, dst = (p if os.path.isabs(p) else os.path.join(main_root, *p.split("/")) for p in (o.src, o.dst))
    if os.path.exists(dst):
        raise SystemExit("{} exists: the start folder is made new (nothing is ever replaced)".format(dst))
    S = settings.game()
    pol = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    pol = widen_rows(pol, WR.TABLE_COLUMNS)
    pol = dict(pol, player=his_block_ex302(pol, S))
    _, lst = save30.statement_of(pol, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(pol), lst)[0])
    if blk["NO_LG"] is not False or not WT.same_value("DMG_W", blk["DMG_W"], DMG_W) or not WT.same_value("UNOWNED_IN_PAY", blk["UNOWNED_IN_PAY"], UNOWNED):
        raise SystemExit("the checks' reader reads NO_LG {}, DMG_W {!r}, UNOWNED_IN_PAY {!r} from the new save".format(
            blk["NO_LG"], blk["DMG_W"], blk["UNOWNED_IN_PAY"]))
    net, _, _ = PC.load(pol)                                 # (it loads strictly into its own network, the 3.0f parts playing)
    if not net.plays_f30():
        raise SystemExit("the widened save's side part does not play")
    ctl = torch.load(os.path.join(src, "control_30d_end.pt"), weights_only=False, map_location="cpu")
    if "turn_mid30" not in ctl:
        raise SystemExit("the control is not a league file (turn_mid30)")
    os.makedirs(os.path.join(dst, "snapshots"))
    torch.save(pol, os.path.join(dst, "policy.pt"))
    for f in COPIED:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    shutil.copy2(os.path.join(src, "control_30d_end.pt"), os.path.join(dst, ANCHOR))
    json.dump(dict(src=o.src, made_by="teacher/train/make_start_ex302.py",
                   policy="3.0g-nc's start, its weapon-row readers widened to {} columns (ex_3.0_2's 17 at zero), its player block's "
                          "DMG_W {!r}, UNOWNED_IN_PAY {!r}, NO_LG false".format(len(WR.TABLE_COLUMNS), DMG_W, UNOWNED),
                   copied=list(COPIED), league=[ANCHOR.replace(os.sep, "/") + " (control_30d_end.pt's bytes)"]),
              open(os.path.join(dst, "start_record.json"), "w", encoding="utf-8"), indent=1)
    print("done: {} (policy.pt widened to {} row columns, DMG_W {!r}, UNOWNED_IN_PAY {!r}; {} copied; the league: {})".format(
        dst, len(WR.TABLE_COLUMNS), DMG_W, UNOWNED, ", ".join(COPIED), ANCHOR), flush=True)


if __name__ == "__main__":
    main()
