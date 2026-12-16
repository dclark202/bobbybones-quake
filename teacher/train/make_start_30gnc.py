"""(3.0g-nc, docs/runs/3.0g-nc/CARD.md; moved from 3.0g's teacher/train/make_start_30g.py, which made data/runs/start_30g_b_from_30d,
and before it 3.0f's make_start_30f.py) 3.0g-nc's start folder made from 3.0d's end (the same file 3.0e, 3.0f and 3.0g started from:
data/runs/duel_gru_3_0d/keep/policy_end_30d.pt, the run folder's policy.pt to the bit). 3.0g-nc's start is 3.0g's made again by today's
code: the conversion to list 30e (teacher/train/inputs_30e.py start_from_30d, opt_from_30d, part_v2_from_v1, opt_part_v2) and the 3.0f
shape (side30f.convert_30f) as they are now. What 3.0g-nc deleted is not made, because the code that made it is gone: the every-frame
part's worth answer (side.efp_out one output, the hit, not two), the situation block's nine "the brain: the worth of ..." columns (the
side part's situation layer and the chooser's input one narrower), the item picker's and the lever's three price inputs (head2.xinp,
fight22.xin three narrower), and the item picker's weapon scores and their add (head2.wsc, head2.wadd: dropped from every save written
here, policy_shape.RETIRED_KEYS; their moments dropped from opt.pt's group "wpn"). Because the side part's drawn layers (its hidden
layers and the chooser's hidden layer, from their own seeded streams) are drawn at the new shapes, their numbers are not 3.0g's start's;
every layer through which they reach his play is zero, so he plays as 3.0g's start did. 3.0g's own start folder
(data/runs/start_30g_b_from_30d) is left as it is: its policy.pt no longer loads (its side part's shapes and the price's seat names).

    python -m teacher.train.make_start_30gnc [--src data/runs/duel_gru_3_0d] [--dst data/runs/start_30gnc_from_30d] [--report <json>]

Paths are under the main checkout (the folder that holds data/). Nothing in --src is changed: it is read only. --dst must be a NEW folder
(it is refused if it exists: no file is ever replaced). Every file is made and checked before anything is written.

What it writes into --dst:
  policy.pt            the learner's start: 3.0d's end converted to list 30e (start_from_30d: the eleven "weapon choice" inputs at weight
                       0), every layout 3.0f widens (widen: the brain's shot count, the readout ahead's new outputs, the tracker's new
                       readouts, the item picker's item facts, the lever's fight facts) and made 3.0f-shaped (side30f.convert_30f: the side
                       part, the version-3 movement-and-aim part with the chooser, the reading layers and the click trigger an exact copy
                       of 3.0d's fire); every new weight written into the file (the checks and the trainer load strictly): zero where
                       its part starts at zero, the side part's hidden layers from their own seeded streams as convert_30f makes them.
                       Its [player] block: the settings file's whole (SIDE_TABLES and AIM_LABEL on there), with AIM_DICE_MEMORY_MS
                       at 3.0d's end's (127 ms) and HOLD_TARGETS the file's, as the trainer writes his block. Its run-update count left
                       out (a finished run's end is a new run's start), its minutes kept (the trainer's clock and the warm-up go on)
  opt.pt               3.0d's opt.pt converted (opt_from_30d: the encoder's moments with the eleven new columns at 0) and the part's
                       version-2 weights at zero moments (opt_part_v2), in the trainer's groups (its "names"), the group "wpn" without
                       the deleted weapon scores' two tensors (head2.wsc); every tensor 3.0f adds learns in a group of its own that the
                       trainer adds after these with zero moments (setup_net30 F30_GROUPS; the tracker's and the lever's new layers:
                       setup_heads30._opt_new_last)
  metrics.jsonl        3.0d's record, copied: the trainer's run clock counts from it
  control_30d_end.pt   the control: 3.0d's end converted to list 30e, its own saved block (3.0d's)
  snapshots/<name>     every league file of 3.0d's run (its anchors and snapshots), converted to list 30e, each with its own saved block.
                       They play as themselves (a file without the side part loads into the 3.0f shape with it off: policy_check FILL,
                       side30f: f30_on False), but for the six anchors from before 3.0c whose item picker's weapon scores were added at
                       1 (head2.wadd: anchor_15a, 16a, 20e, 21c, 21d, 22a90): with those scores deleted their weapon key plays without
                       the item picker's add
  start_record.json    what the start was made from and with
The test: tests/g30/test_start_30gnc.py."""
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
    if not (blk.get("SIDE_TABLES") and blk.get("AIM_LABEL")):
        raise SystemExit("the settings file's [player] block has SIDE_TABLES {} and AIM_LABEL {}: 3.0g-nc's start plays both on".format(
            blk.get("SIDE_TABLES"), blk.get("AIM_LABEL")))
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
    (the tests' conversion of 3.0d's end, tests/f30/), the deleted weapon scores dropped (retired_out)"""
    from teacher import side30f as SF
    return written(SF.convert_30f(widen(retired_out(ck)[0])))[0]


def retired_out(ck):
    """the save with the deleted parts' weights dropped (policy_shape.RETIRED_KEYS: the item picker's weapon scores and their add) -> (the
    new dict, the names dropped)"""
    from teacher.policy_shape import drop_retired
    new = dict(ck)
    new["model"] = drop_retired(ck["model"])
    return new, sorted(set(ck["model"]) - set(new["model"]))


def make_his(ck_end, meas, S):
    """3.0d's end -> 3.0g-nc's start save (see the module's note) and what was added"""
    from teacher import side30f as SF
    from teacher.train import inputs_30e as I30E
    pol, _ = retired_out(I30E.start_from_30d(ck_end, meas))
    pol["player"] = his_block(ck_end, S)
    pol.pop("run_updates", None)
    f30 = SF.convert_30f(widen(pol))
    f30["player"] = dict(pol["player"])                     # (convert_30f's SIDE_TABLES is the file's value already: the block whole)
    return written(f30)


def wsc_out(nopt, ck_end):
    """the group "wpn" (the item picker's weapon part: winp, then wsc, as 3.0d's trainer listed them) without the deleted weapon scores'
    two tensors (head2.wsc.weight, .bias) and their moments, checked by their shapes against 3.0d's end's -> (the new state, the ids
    dropped)"""
    names = list(nopt["names"])
    gi = len(nopt["param_groups"]) - len(names) + names.index("wpn")
    g = nopt["param_groups"][gi]
    m = ck_end["model"]
    want = [tuple(m["head2.winp.weight"].shape), tuple(m["head2.winp.bias"].shape), tuple(m["head2.wsc.weight"].shape),
            tuple(m["head2.wsc.bias"].shape)]
    got = [tuple(nopt["state"][i]["exp_avg"].shape) if i in nopt["state"] else None for i in g["params"]]
    if got != want:
        raise SystemExit("opt.pt's group wpn holds {}, not winp's and wsc's {}".format(got, want))
    drop = list(g["params"][2:])
    new = dict(nopt)
    new["param_groups"] = [dict(x) for x in nopt["param_groups"]]
    new["param_groups"][gi]["params"] = list(g["params"][:2])
    new["state"] = {k: v for k, v in nopt["state"].items() if k not in drop}
    return new, drop


def make_opt(osd, ck_end, meas):
    """3.0d's opt.pt in the trainer's groups for 3.0g-nc's start (see the module's note): the encoder's moments widened to list 30e, the
    part's version-2 weights at zero moments (the version-3 part's weights outside its version-3 block are version 2's, in its order), the
    deleted weapon scores' moments dropped"""
    import sys as sys_
    from teacher.train import inputs_30e as I30E
    from teacher.train import move_aim as MA
    sys_.path.insert(0, os.path.join(ROOT, "game"))
    import weapon_rows as WR
    nopt, moved = I30E.opt_from_30d(osd, ck_end)
    v2 = I30E.start_from_30d(ck_end, meas)
    I30E.part_v2_from_v1(v2, WR.COLUMNS, WR.AFTER_COLUMNS)
    nopt, added = I30E.opt_part_v2(nopt, v2)
    nopt, dropped = wsc_out(nopt, ck_end)
    return nopt, moved, added, [k for k in MA.make(v2["move_aim"]).state_dict()], dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/duel_gru_3_0d")
    ap.add_argument("--dst", default="data/runs/start_30gnc_from_30d")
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
    rep["saves"]["policy.pt"] = dict(block="the settings file's (AIM_DICE_MEMORY_MS {}, SIDE_TABLES {}, AIM_LABEL {})".format(
        pol["player"]["AIM_DICE_MEMORY_MS"], pol["player"]["SIDE_TABLES"], pol["player"]["AIM_LABEL"]),
        minutes=float(pol["minutes"]), weights_added=len(added), added=added)
    outs.append(("policy.pt", pol))
    osd = torch.load(os.path.join(src, "opt.pt"), weights_only=False, map_location="cpu")
    nopt, moved, added_o, v2_names, dropped_o = make_opt(osd, ck_end, meas)
    v3_names = [k for k in MA.make(pol["move_aim"]).state_dict() if not k.startswith(MA.V3_PFX)]
    if v3_names != v2_names:                                  # (the trainer's group move_aim: the part's weights outside its version-3 block)
        raise SystemExit("the version-3 part's weights outside its block are not version 2's in its order: the optimizer's group would not fit")
    rep["saves"]["opt.pt"] = dict(moved=moved, added=added_o, names=list(nopt["names"]), dropped_wpn_ids=dropped_o)
    outs.append(("opt.pt", nopt))
    ctl, gone = retired_out(I30E.start_from_30d(ck_end, meas))   # (its own block, as saved: 3.0d's)
    ctl.pop("run_updates", None)
    outs.append(("control_30d_end.pt", ctl))
    rep["saves"]["control_30d_end.pt"] = dict(block="its own (3.0d's)", dropped=gone)
    for f in sorted(os.listdir(os.path.join(src, "snapshots"))):
        ck = torch.load(os.path.join(src, "snapshots", f), weights_only=False, map_location="cpu")
        wadd = float(ck["model"]["head2.wadd"]) if "head2.wadd" in ck["model"] else None
        new, gone = retired_out(I30E.start_from_30d(ck, meas))   # (its own block, as saved)
        outs.append((os.path.join("snapshots", f), new))
        rep["saves"]["snapshots/" + f] = dict(block="its own", dropped=gone, wadd_was=wadd)
    for name, ck in outs:                                    # (each save as the checks and the trainer read it: its list, its whole block)
        if name == "opt.pt":
            continue
        _, lst = save30.statement_of(ck, name)
        save30.player_block(save30.record_of(ck), lst)
    from teacher import policy_check as PC                   # (his save loads strictly into its own network, its 3.0f parts playing)
    net_, _, _ = PC.load(pol)
    if not net_.plays_f30():
        raise SystemExit("the start save's 3.0f parts do not play")
    from teacher.policy_shape import RETIRED_KEYS
    for name, ck in outs:                                    # (nothing deleted is written: the fade (3.0g G3), the weapon scores (3.0g-nc))
        if name != "opt.pt" and any("wfade" in k or k.startswith(RETIRED_KEYS) for k in ck["model"]):
            raise SystemExit("{} holds a deleted part: {}".format(name, [k for k in ck["model"] if "wfade" in k or k.startswith(RETIRED_KEYS)]))
    os.makedirs(os.path.join(dst, "snapshots"))
    for n, obj in outs:
        torch.save(obj, os.path.join(dst, n))
    shutil.copy2(os.path.join(src, "metrics.jsonl"), os.path.join(dst, "metrics.jsonl"))
    n_rec = sum(1 for x in open(os.path.join(dst, "metrics.jsonl"), encoding="utf-8") if x.strip())
    rep["metrics_lines"] = n_rec
    json.dump(dict(src=os.path.join(o.src, *END).replace(os.sep, "/"), made_by="teacher/train/make_start_30gnc.py",
                   weights_added=added, control="control_30d_end.pt (3.0d's end, list 30e, its own block)",
                   league=sorted(f for f in os.listdir(os.path.join(dst, "snapshots")))),
              open(os.path.join(dst, "start_record.json"), "w", encoding="utf-8"), indent=1)
    print("done: {} files written into {} (policy.pt 3.0g-nc's shape and the settings file's block, {} weights added; the control and {} "
          "league files their own; the weapon scores dropped from every save, wadd 1 in {}); metrics.jsonl {} lines".format(
              len(outs), dst, len(added), len(outs) - 3,
              sorted(k for k, v in rep["saves"].items() if v.get("wadd_was") == 1.0), n_rec), flush=True)
    if o.report:
        json.dump(rep, open(o.report, "w", encoding="utf-8"), indent=1, default=str)


if __name__ == "__main__":
    main()
