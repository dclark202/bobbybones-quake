"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md "What it is", the start) ex_3.0_3's start folder made from ex_3.0_2's
(teacher/train/make_start_ex302.py: data/runs/start_ex302_from_30d, 3.0d's end made ex_3.0_2-shaped), read only. What changes:

  the weapon rows   widened by ex_3.0_3's 13 columns and their known flags (game/weapon_rows.py ADD: "rocket: ..."): every weight that reads a
                    weapon row gets a column at zero for each (make_start_ex302.widen_rows, by name)
  the facts after   the trigger's facts after the turn grow by the rocket's own three (weapon_rows.AFTER_ROCKET, at their end): the two fire
  the turn          triggers' weights on them (move_aim.wrow.fire_in, fire_w; the click trigger's and its kept start's) get them at zero
  the chooser's     its v3 config's "chooser_bound" and the weight beside it (move_aim.v3.ch_bound), teacher/side30f.py CHOOSER_BOUND; its
  bound             scores are zero at this start, bounded or not
  his [player]      DMG_W "rl 1.5, rg 1, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1" (the card's section 1), RAIL_FAR_PAY 0 (no far-rail bonus
  block             and no loss by it), PREDICTS_ENEMY_RIGHT true (every input that tells where the enemy will be reads the enemy's path,
                    game/enemy_ahead.py, DEVIATIONS.md 34, 35), SEES_ENEMY_RIGHT true (what he senses and remembers of the enemy put right,
                    DEVIATIONS.md 36); UNOWNED_IN_PAY "lg" and every other value as ex_3.0_2's start
  opt.pt            the optimiser's state of the two widened triggers' weights (no step taken on them: zeros) to their new shapes

Every other entry is ex_3.0_2's start's to the bit. Every new weight is zero, so with PREDICTS_ENEMY_RIGHT and SEES_ENEMY_RIGHT off he plays as 3.0d's end to the bit (the
tests' replays); under his own block his inputs that tell where the enemy will be differ from 3.0d's, and so does his play where they matter (the
owner, 12-19: "whether they start exactly as 3.0d is irrelevant").

    python -m teacher.train.make_start_ex303 [--src data/runs/start_ex302_from_30d] [--dst data/runs/start_ex303_from_30d]

Paths are under the main checkout (the folder that holds data/). --dst must be a NEW folder (refused if it exists: nothing is ever
replaced; nothing is ever deleted). It writes policy.pt, opt.pt, metrics.jsonl, control_30d_end.pt (3.0d's end), snapshots/
anchor_30d_end.pt (its bytes: the league's one opponent) and start_record.json. The test: tests/ex303/test_start_ex303.py."""
import argparse
import copy
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from teacher.train.make_start_ex302 import widen_rows  # noqa: E402

COPIED = ("metrics.jsonl", "control_30d_end.pt")
ANCHOR = os.path.join("snapshots", "anchor_30d_end.pt")
DMG_W = "rl 1.5, rg 1, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1"
UNOWNED = "lg"
FAR_PAY = 0.0
PREDICTS_ENEMY_RIGHT = SEES_ENEMY_RIGHT = True
AFTER_READERS = ("move_aim.wrow.fire_in", "move_aim.wrow.fire_w", "move_aim.v3.click.fire_in", "move_aim.v3.click.fire_w",
                 "move_aim.v3.click.start_fire_in", "move_aim.v3.click.start_fire_w")   # (each reads [..., the row, the facts after the turn])


def pad_end(w, n):
    """w with n columns of zeros after its last"""
    import torch
    return torch.cat([w, torch.zeros(w.shape[:-1] + (n,), dtype=w.dtype)], -1)


def widen_after(ck, names):
    """a save's triggers given the facts after the turn `names`: the save's own first, in their order, the new after them at zero
    (AFTER_READERS) -> the new dict (the input unchanged)"""
    old, new = list(ck["move_aim"]["after"]), list(names)
    if new[:len(old)] != old:
        raise SystemExit("the facts after the turn {} do not begin with the start's {}".format(new, old))
    model = dict(ck["model"])
    for k in AFTER_READERS:
        model[k] = pad_end(model[k], len(new) - len(old))
    return dict(ck, model=model, move_aim=dict(copy.deepcopy(ck["move_aim"]), after=new))


def bound_chooser(ck):
    """a save's weapon chooser given the bound of a network made now (side30f.CHOOSER_BOUND)"""
    import torch
    from teacher import side30f as SF
    ma = copy.deepcopy(ck["move_aim"])
    ma["v3"]["chooser_bound"] = SF.CHOOSER_BOUND
    return dict(ck, move_aim=ma, model=dict(ck["model"], **{"move_aim.v3.ch_bound": torch.tensor(SF.CHOOSER_BOUND, dtype=torch.float32)}))


def widen_moments(opt, n_after):
    """opt.pt with the state of the movement-and-aim group's two weights that read the facts after the turn padded to their new shapes
    (refused unless no step has moved them) -> the new dict, the number padded"""
    import torch
    new = dict(opt, state=dict(opt["state"]))
    g = opt["param_groups"][3 + opt["names"].index("move_aim")]   # (the main parameters, the door, the legs, then the named groups)
    names = [nm for nm, _ in _part_params()]
    if len(names) != len(g["params"]):
        raise SystemExit("opt.pt's movement-and-aim group holds {} weights, the part {}".format(len(g["params"]), len(names)))
    done = 0
    for nm, i in zip(names, g["params"]):
        if nm in ("wrow.fire_in", "wrow.fire_w") and i in new["state"]:
            st = dict(new["state"][i])
            if float(st["step"]) != 0.0 or any(float(st[k].abs().sum()) != 0.0 for k in ("exp_avg", "exp_avg_sq")):
                raise SystemExit("opt.pt: {} has learnt: its state is not widened".format(nm))
            for k in ("exp_avg", "exp_avg_sq"):
                st[k] = pad_end(torch.as_tensor(st[k]), n_after)
            new["state"][i] = st
            done += 1
    return new, done


def _part_params():
    """the movement-and-aim part's weights of the trainer's group "move_aim" (the version-3 block's have their own), in its order"""
    import weapon_rows as WR
    from teacher.train import move_aim as MA
    part = MA.make(dict(version=2, row=list(WR.COLUMNS), after=list(WR.AFTER_COLUMNS)))
    return list(part.named_parameters())


def his_block(pol, S):
    """ex_3.0_2's start's [player] block with DMG_W, UNOWNED_IN_PAY, RAIL_FAR_PAY, PREDICTS_ENEMY_RIGHT and SEES_ENEMY_RIGHT the run's; refused unless every other name is the
    settings file's value (or the trainer's own: AIM_DICE_MEMORY_MS, HOLD_TARGETS)"""
    blk = dict(pol["player"])
    own = ("AIM_DICE_MEMORY_MS", "HOLD_TARGETS", "NO_LG", "DMG_W", "UNOWNED_IN_PAY", "RAIL_FAR_PAY", "PREDICTS_ENEMY_RIGHT", "SEES_ENEMY_RIGHT")
    file_ = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    diff = {k: (blk.get(k), v) for k, v in file_.items() if k not in own and blk.get(k) != v}
    if diff:
        raise SystemExit("ex_3.0_2's start's block differs from the settings file's: {}".format(diff))
    blk.update(NO_LG=False, DMG_W=DMG_W, UNOWNED_IN_PAY=UNOWNED, RAIL_FAR_PAY=FAR_PAY, PREDICTS_ENEMY_RIGHT=PREDICTS_ENEMY_RIGHT,
               SEES_ENEMY_RIGHT=SEES_ENEMY_RIGHT)
    return blk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/start_ex302_from_30d")
    ap.add_argument("--dst", default="data/runs/start_ex303_from_30d")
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
    n_after = len(WR.AFTER_COLUMNS) - len(pol["move_aim"]["after"])
    pol = bound_chooser(widen_after(widen_rows(pol, WR.TABLE_COLUMNS), WR.AFTER_COLUMNS))
    pol = dict(pol, player=his_block(pol, S))
    _, lst = save30.statement_of(pol, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(pol), lst)[0])
    want = dict(NO_LG=False, DMG_W=DMG_W, UNOWNED_IN_PAY=UNOWNED, RAIL_FAR_PAY=FAR_PAY, PREDICTS_ENEMY_RIGHT=PREDICTS_ENEMY_RIGHT,
               SEES_ENEMY_RIGHT=SEES_ENEMY_RIGHT)
    bad = {k: (blk[k], v) for k, v in want.items() if not WT.same_value(k, blk[k], v)}
    if bad:
        raise SystemExit("the checks' reader reads from the new save (read, wanted): {}".format(bad))
    net, _, _ = PC.load(pol)                                 # (it loads strictly into its own network, the 3.0f parts playing)
    if not net.plays_f30() or net.move_aim.v3.bound is None:
        raise SystemExit("the widened save's side part does not play, or its chooser has no bound")
    opt, n_pad = widen_moments(torch.load(os.path.join(src, "opt.pt"), weights_only=False, map_location="cpu"), n_after)
    os.makedirs(os.path.join(dst, "snapshots"))
    torch.save(pol, os.path.join(dst, "policy.pt"))
    torch.save(opt, os.path.join(dst, "opt.pt"))
    for f in COPIED:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    shutil.copy2(os.path.join(src, "control_30d_end.pt"), os.path.join(dst, ANCHOR))
    json.dump(dict(src=o.src, made_by="teacher/train/make_start_ex303.py",
                   policy="ex_3.0_2's start, its weapon-row readers widened to {} columns (ex_3.0_3's 13 at zero), its triggers' facts after "
                          "the turn to {} (the rocket's three at zero), its chooser's bound {}, its player block's DMG_W {!r}, "
                          "UNOWNED_IN_PAY {!r}, RAIL_FAR_PAY {}, PREDICTS_ENEMY_RIGHT {}, SEES_ENEMY_RIGHT {}".format(len(WR.TABLE_COLUMNS), len(WR.AFTER_COLUMNS), net.move_aim.v3.bound,
                                                                        DMG_W, UNOWNED, FAR_PAY, PREDICTS_ENEMY_RIGHT, SEES_ENEMY_RIGHT),
                   opt="ex_3.0_2's start's, {} weights' state padded with zeros".format(n_pad),
                   copied=list(COPIED), league=[ANCHOR.replace(os.sep, "/") + " (control_30d_end.pt's bytes)"]),
              open(os.path.join(dst, "start_record.json"), "w", encoding="utf-8"), indent=1)
    print("done: {} (policy.pt: {} row columns, {} facts after the turn, the chooser's bound {}, DMG_W {!r}, RAIL_FAR_PAY {}, PREDICTS_ENEMY_RIGHT {}, SEES_ENEMY_RIGHT {}; opt.pt: {} "
          "states padded; {} copied; the league: {})".format(dst, len(WR.TABLE_COLUMNS), len(WR.AFTER_COLUMNS), net.move_aim.v3.bound, DMG_W,
                                                             FAR_PAY, PREDICTS_ENEMY_RIGHT, SEES_ENEMY_RIGHT, n_pad, ", ".join(COPIED), ANCHOR), flush=True)


if __name__ == "__main__":
    main()
