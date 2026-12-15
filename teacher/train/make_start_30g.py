"""(3.0g, stage G4; moved from 3.0f's teacher/train/make_start_30f.py, which made data/runs/start_30f_from_30d) 3.0g's start folder made from
3.0d's end (the same file 3.0e and 3.0f started from: data/runs/duel_gru_3_0d/keep/policy_end_30d.pt, the run folder's policy.pt to the bit).
3.0g's start is 3.0f's made again by today's code: the conversion to list 30e (teacher/train/inputs_30e.py start_from_30d, opt_from_30d,
part_v2_from_v1, opt_part_v2) and the 3.0f shape (side30f.convert_30f) as they were; what 3.0g deleted from that shape (stage G3: the old
weapon scores' fade side.wfade, its schedule and its "faded to 0" save path) is not made, because the code that made it is gone: the save
has no side.wfade and the network that loads it none. 3.0f's own start folder (data/runs/start_30f_from_30d) is left as it is: it no longer
loads (its side.wfade). (3.0e's maker, teacher/train/make_start_30e.py, was moved to make_start_30f.py by 3.0f's S6, and that to here.)

    python -m teacher.train.make_start_30g [--src data/runs/duel_gru_3_0d] [--dst data/runs/start_30g_b_from_30d] [--report <json>]

Paths are under the main checkout (the folder that holds data/). Nothing in --src is changed: it is read only. --dst must be a NEW folder
(it is refused if it exists: no file is ever replaced). Every file is made and checked before anything is written.

What it writes into --dst:
  policy.pt            the learner's start: 3.0d's end converted to list 30e (start_from_30d: the eleven "weapon choice" inputs at weight
                       0), every layout 3.0f widens (widen: the brain's shot count, the readout ahead's new outputs, the tracker's new
                       readouts, the item picker's item facts, the lever's fight facts) and made 3.0f-shaped (side30f.convert_30f: the side
                       part, the version-3 movement-and-aim part with the chooser, the reading layers and the click trigger an exact copy
                       of 3.0d's fire); every new weight written into the file (the checks and the trainer load strictly): zero where
                       its part starts at zero, the side part's hidden layers from their own seeded streams as convert_30f makes them.
                       Its [player] block: the settings file's whole (SIDE_TABLES and COUNTERFACTUALS on there), with AIM_DICE_MEMORY_MS
                       at 3.0d's end's (127 ms) and HOLD_TARGETS the file's, as the trainer writes his block. Its run-update count left
                       out (a finished run's end is a new run's start), its minutes kept (the trainer's clock and the warm-up go on)
  opt.pt               3.0d's opt.pt converted (opt_from_30d: the encoder's moments with the eleven new columns at 0) and the part's
                       version-2 weights at zero moments (opt_part_v2), in the trainer's groups (its "names"); every tensor 3.0f adds
                       learns in a group of its own that the trainer adds after these with zero moments (setup_net30 F30_GROUPS; the
                       tracker's and the lever's new layers: setup_heads30._opt_new_last), and the old weapon rows' first moments are
                       zeroed by the trainer at its start (setup_net30._f30_start, ANSWERS 5)
  metrics.jsonl        3.0d's record, copied: the trainer's run clock counts from it
  control_30d_end.pt   the control: 3.0d's end converted to list 30e, its own saved block (3.0d's)
  snapshots/<name>     every league file of 3.0d's run (its anchors and snapshots), converted to list 30e, each with its own saved block.
                       3.0e's fixed opponents without lightning were made during 3.0e's run and are not here (the card drops them).
                       They play as themselves: a file without the side part loads into the 3.0f shape with it off (policy_check FILL,
                       side30f: f30_on False)
  start_record.json    what the start was made from and with
The test: tests/g30/test_start_30g.py."""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

END = ("keep", "policy_end_30d.pt")                         # 3.0d's end in its run folder (the meld's teacher)


def his_block(ck_end, S):
    """3.0f's [player] block: the settings file's whole, with the two names the trainer writes from its own state: the dice's memory 3.0d
    ended at (its save's AIM_DICE_MEMORY_MS: the run's aim_dice_memory_ms carries it on) and the holding places (the file's HOLD_TARGETS)"""
    blk = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    blk["AIM_DICE_MEMORY_MS"] = float(ck_end["player"]["AIM_DICE_MEMORY_MS"])
    blk["HOLD_TARGETS"] = bool(S.HOLD_TARGETS)
    if not (blk.get("SIDE_TABLES") and blk.get("COUNTERFACTUALS")):
        raise SystemExit("the settings file's [player] block has SIDE_TABLES {} and COUNTERFACTUALS {}: 3.0f's start plays both on".format(
            blk.get("SIDE_TABLES"), blk.get("COUNTERFACTUALS")))
    return blk


def widen(ck):
    """the save with every layout 3.0f widens (its weights unchanged; the new ones are made when it is loaded: policy_check FILL): the
    brain's (belief: the shot count), the readout ahead's, the item picker's (its item facts) and its tracker's, the lever's (its fight
    facts, found by name in the save's input list)"""
    import copy
    from teacher import ahead as ahead_
    from teacher import belief as belief_
    from teacher import fightnet as fightnet_
    from teacher import head2_np as h2np
    from teacher import tracker as tracker_
    w = dict(ck)
    w["ahead"] = ahead_.layout30f(ck["ahead"])
    w["belief"] = belief_.layout30f(ck["belief"])
    h2 = h2np.layout30f(ck["head2"], ck["input_names"])
    h2["trk22"] = tracker_.layout30f(ck["head2"]["trk22"])
    w["head2"] = h2
    f = copy.copy(ck["fight22"])
    f["layout"] = fightnet_.layout30f(ck["fight22"]["layout"], ck["input_names"])
    w["fight22"] = f
    return w


def written(ck):
    """the 3.0f-shaped save with every weight its network holds written into it: the network made from the save's layouts, its file's
    weights loaded (the widened layouts' new weights made as a file without them loads them: policy_check.load_net, FILL), and its whole
    state written back; the lever's the same (fightnet.load_lever: the fight facts' layer at zero). -> (the new dict, the names added)"""
    import copy
    import numpy as np
    import torch
    from teacher import fightnet as fightnet_
    from teacher import policy_check as PC
    new = copy.copy(ck)
    net = PC.net_of(ck)
    PC.load_net(net, ck["model"])
    sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    added = sorted(set(sd) - set(ck["model"]))
    gone = sorted(set(ck["model"]) - set(sd))
    if gone:
        raise SystemExit("the network does not hold weights its file does: {}".format(gone[:10]))
    for k, v in ck["model"].items():
        if not torch.equal(sd[k], v.to(sd[k].dtype)):
            raise SystemExit("a weight of the file changed when loaded: {}".format(k))
    new["model"] = sd
    FL = ck["fight22"]["layout"]
    fn = fightnet_.make_module(FL)
    fsd = {k: torch.as_tensor(np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)) for k, v in ck["fight22"]["model"].items()}
    fightnet_.load_lever(fn, fsd)
    f = copy.copy(ck["fight22"])
    f["model"] = {k: v.detach().clone() for k, v in fn.state_dict().items()}
    added += ["fight22." + k for k in sorted(set(f["model"]) - set(fsd))]
    new["fight22"] = f
    return new, added


def f30_shape(ck):
    """a 3.0d-line save (list 30e) made 3.0f-shaped as his start is (widen, side30f.convert_30f, every weight written), its own block kept
    (the tests' conversion of 3.0d's end, tests/f30/)"""
    from teacher import side30f as SF
    return written(SF.convert_30f(widen(ck)))[0]


def make_his(ck_end, meas, S):
    """3.0d's end -> 3.0f's start save (see the module's note) and what was added"""
    from teacher import side30f as SF
    from teacher.train import inputs_30e as I30E
    pol = I30E.start_from_30d(ck_end, meas)
    pol["player"] = his_block(ck_end, S)
    pol.pop("run_updates", None)
    f30 = SF.convert_30f(widen(pol))
    f30["player"] = dict(pol["player"])                     # (convert_30f's SIDE_TABLES is the file's value already: the block whole)
    return written(f30)


def make_opt(osd, ck_end, meas):
    """3.0d's opt.pt in the trainer's groups for 3.0f's start (see the module's note): the encoder's moments widened to list 30e, the
    part's version-2 weights at zero moments (the version-3 part's weights outside its version-3 block are version 2's, in its order)"""
    import sys as sys_
    from teacher.train import inputs_30e as I30E
    from teacher.train import move_aim as MA
    sys_.path.insert(0, os.path.join(ROOT, "game"))
    import weapon_rows as WR
    nopt, moved = I30E.opt_from_30d(osd, ck_end)
    v2 = I30E.start_from_30d(ck_end, meas)
    I30E.part_v2_from_v1(v2, WR.COLUMNS, WR.AFTER_COLUMNS)
    nopt, added = I30E.opt_part_v2(nopt, v2)
    return nopt, moved, added, [k for k in MA.make(v2["move_aim"]).state_dict()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/duel_gru_3_0d")
    ap.add_argument("--dst", default="data/runs/start_30g_b_from_30d")
    ap.add_argument("--report", default=None)
    o = ap.parse_args()                                     # (not `a`: teacher/train/settings30.py reads every a.<name> here as a trainer setting)
    main_root = C.setup()
    import torch
    import settings
    from teacher.train import inputs_30e as I30E
    from teacher.train import move_aim as MA
    from teacher.train import save30
    src, dst = (p if os.path.isabs(p) else os.path.join(main_root, *p.split("/")) for p in (o.src, o.dst))
    if os.path.exists(dst):
        raise SystemExit("{} exists: the start folder is made new (nothing is ever replaced)".format(dst))
    S = settings.game()
    meas = I30E.measured_from_declarations()
    ck_end = torch.load(os.path.join(src, *END), weights_only=False, map_location="cpu")
    if not open(os.path.join(src, *END), "rb").read() == open(os.path.join(src, "policy.pt"), "rb").read():
        raise SystemExit("{}: its policy.pt is not its keep/policy_end_30d.pt: the optimiser would not be the end's".format(src))
    rep = dict(src=src, dst=dst, saves={})
    outs = []
    pol, added = make_his(ck_end, meas, S)
    rep["saves"]["policy.pt"] = dict(block="the settings file's (AIM_DICE_MEMORY_MS {}, SIDE_TABLES {}, COUNTERFACTUALS {})".format(
        pol["player"]["AIM_DICE_MEMORY_MS"], pol["player"]["SIDE_TABLES"], pol["player"]["COUNTERFACTUALS"]),
        minutes=float(pol["minutes"]), weights_added=len(added), added=added)
    outs.append(("policy.pt", pol))
    osd = torch.load(os.path.join(src, "opt.pt"), weights_only=False, map_location="cpu")
    nopt, moved, added_o, v2_names = make_opt(osd, ck_end, meas)
    v3_names = [k for k in MA.make(pol["move_aim"]).state_dict() if not k.startswith(MA.V3_PFX)]
    if v3_names != v2_names:                                  # (the trainer's group move_aim: the part's weights outside its version-3 block)
        raise SystemExit("the version-3 part's weights outside its block are not version 2's in its order: the optimizer's group would not fit")
    rep["saves"]["opt.pt"] = dict(moved=moved, added=added_o, names=list(nopt["names"]))
    outs.append(("opt.pt", nopt))
    ctl = I30E.start_from_30d(ck_end, meas)                  # (its own block, as saved: 3.0d's)
    ctl.pop("run_updates", None)
    outs.append(("control_30d_end.pt", ctl))
    rep["saves"]["control_30d_end.pt"] = dict(block="its own (3.0d's)")
    for f in sorted(os.listdir(os.path.join(src, "snapshots"))):
        ck = torch.load(os.path.join(src, "snapshots", f), weights_only=False, map_location="cpu")
        new = I30E.start_from_30d(ck, meas)                  # (its own block, as saved)
        outs.append((os.path.join("snapshots", f), new))
        rep["saves"]["snapshots/" + f] = dict(block="its own")
    for name, ck in outs:                                    # (each save as the checks and the trainer read it: its list, its whole block)
        if name == "opt.pt":
            continue
        _, lst = save30.statement_of(ck, name)
        save30.player_block(save30.record_of(ck), lst)
    from teacher import policy_check as PC                   # (his save loads strictly into its own network, its 3.0f parts playing)
    net_, _, _ = PC.load(pol)
    if not net_.plays_f30():
        raise SystemExit("the start save's 3.0f parts do not play")
    if any("wfade" in k for k in pol["model"]):              # (3.0g G3 deleted the old weapon scores' fade: nothing of it is made)
        raise SystemExit("the start save holds the deleted fade: {}".format([k for k in pol["model"] if "wfade" in k]))
    os.makedirs(os.path.join(dst, "snapshots"))
    for n, obj in outs:
        torch.save(obj, os.path.join(dst, n))
    shutil.copy2(os.path.join(src, "metrics.jsonl"), os.path.join(dst, "metrics.jsonl"))
    n_rec = sum(1 for x in open(os.path.join(dst, "metrics.jsonl"), encoding="utf-8") if x.strip())
    rep["metrics_lines"] = n_rec
    json.dump(dict(src=os.path.join(o.src, *END).replace(os.sep, "/"), made_by="teacher/train/make_start_30g.py",
                   weights_added=added, control="control_30d_end.pt (3.0d's end, list 30e, its own block)",
                   league=sorted(f for f in os.listdir(os.path.join(dst, "snapshots")))),
              open(os.path.join(dst, "start_record.json"), "w", encoding="utf-8"), indent=1)
    print("done: {} files written into {} (policy.pt 3.0f's shape and the settings file's block, {} weights added; the control and {} league "
          "files their own); metrics.jsonl {} lines".format(len(outs), dst, len(added), len(outs) - 3, n_rec), flush=True)
    if o.report:
        json.dump(rep, open(o.report, "w", encoding="utf-8"), indent=1, default=str)


if __name__ == "__main__":
    main()
