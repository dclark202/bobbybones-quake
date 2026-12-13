"""(3.0e) 3.0e's start folder made from 3.0d's end: every save the run plays converted to list 30e by the one conversion
(teacher/train/inputs_30e.py start_from_30d: the eleven "weapon choice" inputs added at weight 0, every other column read by name), each
with its [player] block (CLAUDE.md rule 10). The pattern of teacher/train/make_start_30d.py.

    python -m teacher.train.make_start_30e --rg-lift <targets.json> [--src data/runs/duel_gru_3_0d] [--dst data/runs/start_30e_from_30d]
                                           [--report <json>]

Paths are under the main checkout (the folder that holds data/). Nothing in --src is changed or moved: it is read only. Every file is
converted before anything is written; a file of --dst it would replace is first copied to <dst>_backup/<time>/ (its size checked).

What it writes into --dst:
  policy.pt            the learner's start: 3.0d's end (--src keep/policy_end_30d.pt, the run folder's policy.pt to the bit) converted,
                       its block 3.0e's: the settings file's [player] block whole, with AIM_DICE_MEMORY_MS at the value 3.0d ended at
                       (its save's, 127 ms: the trainer's aim_dice_memory_ms, run.toml) and HOLD_TARGETS the file's, as the trainer
                       writes his block (setup_league30.learner_block); its run-update count left out (a finished run's end is a new
                       run's start, W-112), its minutes kept (the trainer's clock and the learning rate's warm-up go on from them);
                       (card 17, owner 12-11) the railgun target's bias (pi.bias, his output layer's row of the target "RG") lifted once
                       by the measured gap between the rocket launcher target's mean score before the pull and the railgun's, on 3.0d's
                       end's own target readings in ordinary games (tests/e30/measure_targets_30e.py: --rg-lift its output); nothing
                       else of his save differs from the conversion; (card 18) his movement-and-aim part made version 2 (inputs_30e
                       part_v2_from_v1: it reads the weapon row, game/weapon_rows.py; every new weight zero, so it plays as 3.0d's)
  opt.pt               3.0d's opt.pt (its end's) converted: the encoder's moments with the eleven new columns at 0; (card 18) the part's
                       six new weights with zero moments and a step count of 0 (inputs_30e opt_part_v2)
  metrics.jsonl        3.0d's record (its start's 145 lines and its 100), copied: the trainer's run clock counts from it
  control_30d_end.pt   the control: 3.0d's end converted, its own saved block (3.0d's: its names, every later name at 3.0d's value)
  start_record.json    what the start was made with: the lift, its measurement (the three targets' parts and shares, by map and in all)
  snapshots/<name>     every league file of 3.0d's run (its anchors and its snapshots), converted, each with its own saved block; read
                       by the trainer through his normaliser (the conversion adds the eleven new inputs' averages to each file's own)
A converted save gives, on any row of list 30e, what the original gives on the row's 907 columns of list 30d (the new columns at weight
0): tests/e30/test_start_30e.py proves it on recorded frames."""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

END = ("keep", "policy_end_30d.pt")                         # 3.0d's end in its run folder (the meld's teacher)


def his_block(ck_end, S):
    """3.0e's [player] block: the settings file's whole, with the two names the trainer writes from its own state: the dice's memory 3.0d
    ended at (its save's AIM_DICE_MEMORY_MS: the run's aim_dice_memory_ms carries it on) and the holding places (the file's HOLD_TARGETS)"""
    blk = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    blk["AIM_DICE_MEMORY_MS"] = float(ck_end["player"]["AIM_DICE_MEMORY_MS"])
    blk["HOLD_TARGETS"] = bool(S.HOLD_TARGETS)
    return blk


def rg_lift(ck, meas):
    """(card 17) the railgun target's bias in his save (pi.bias's row of "RG", in place) raised by the measured gap: the rocket launcher
    target's mean score before the pull less the railgun's, on the same readings (meas["all"]["lift_rg"]) -> what was moved"""
    import torch
    from teacher import torch_policy as TP
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    row = TP.HD_I0 + E.INTENTS.index("RG")
    d = float(meas["all"]["lift_rg"]["value"])
    b = ck["model"]["pi.bias"]
    before = float(b[row])
    nb = b.clone()
    nb[row] = torch.tensor(before + d, dtype=b.dtype)
    ck["model"]["pi.bias"] = nb
    return dict(row=row, target="RG", before=before, after=float(nb[row]), lift=d, standard_error=float(meas["all"]["lift_rg"]["standard_error"]),
                readings=int(meas["all"]["readings"]), rl_score_before_pull=meas["all"]["RL"]["score_before_pull"],
                rg_score_before_pull=meas["all"]["RG"]["score_before_pull"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/duel_gru_3_0d")
    ap.add_argument("--dst", default="data/runs/start_30e_from_30d")
    ap.add_argument("--report", default=None)
    ap.add_argument("--rg-lift", required=True, help="tests/e30/measure_targets_30e.py's output on 3.0d's end")
    o = ap.parse_args()                                     # (not `a`: teacher/train/settings30.py reads every a.<name> here as a trainer setting)
    main_root = C.setup()
    import torch
    import settings
    from teacher.train import inputs_30e as I30E
    from teacher.train import save30
    src, dst = (os.path.join(main_root, *p.split("/")) for p in (o.src, o.dst))
    S = settings.game()
    meas = I30E.measured_from_declarations()
    ck_end = torch.load(os.path.join(src, *END), weights_only=False, map_location="cpu")
    if not open(os.path.join(src, *END), "rb").read() == open(os.path.join(src, "policy.pt"), "rb").read():
        raise SystemExit("{}: its policy.pt is not its keep/policy_end_30d.pt: the optimiser would not be the end's".format(src))
    rep = dict(src=src, dst=dst, measured={"{} / {}".format(*k): v for k, v in meas.items()}, saves={})
    outs = []
    pol = I30E.start_from_30d(ck_end, meas)
    pol["player"] = his_block(ck_end, S)
    pol.pop("run_updates", None)
    meas_t = json.load(open(o.rg_lift, encoding="utf-8"))
    lift = rg_lift(pol, meas_t)
    rep["rg_lift"] = lift
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import weapon_rows as WR
    rep["part_v2"] = I30E.part_v2_from_v1(pol, WR.COLUMNS, WR.AFTER_COLUMNS)  # (card 18: his part only; the control and the league stay version 1)
    rep["saves"]["policy.pt"] = dict(block="3.0e's (the settings file's, AIM_DICE_MEMORY_MS {})".format(pol["player"]["AIM_DICE_MEMORY_MS"]),
                                     minutes=float(pol["minutes"]))
    outs.append(("policy.pt", pol))
    osd = torch.load(os.path.join(src, "opt.pt"), weights_only=False, map_location="cpu")
    nopt, moved = I30E.opt_from_30d(osd, ck_end)
    nopt, added = I30E.opt_part_v2(nopt, pol)
    rep["saves"]["opt.pt"] = dict(moved=moved, added=added)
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
    for name, ck in outs:                                    # (each save as the checks and the trainer read it: list 30e, its whole block)
        if name == "opt.pt":
            continue
        save30.statement_of(ck, name)
        save30.player_block(save30.record_of(ck), "30e")
    bk = dst.rstrip("/\\") + "_backup"
    replaced = [n for n, _ in outs if os.path.exists(os.path.join(dst, n))]
    if replaced:
        bdir = os.path.join(bk, time.strftime("%Y%m%d_%H%M%S"))
        for n in replaced:
            os.makedirs(os.path.dirname(os.path.join(bdir, n)), exist_ok=True)
            shutil.copy2(os.path.join(dst, n), os.path.join(bdir, n))
            if os.path.getsize(os.path.join(bdir, n)) != os.path.getsize(os.path.join(dst, n)):
                raise SystemExit("the backup of {} is not whole: stopped (nothing written)".format(n))
        rep["backup"] = dict(folder=bdir, files=replaced)
        print("backup: {} files the start folder held copied to {} (sizes checked)".format(len(replaced), bdir), flush=True)
    os.makedirs(os.path.join(dst, "snapshots"), exist_ok=True)
    for n, obj in outs:
        torch.save(obj, os.path.join(dst, n))
    shutil.copy2(os.path.join(src, "metrics.jsonl"), os.path.join(dst, "metrics.jsonl"))
    json.dump(dict(rg_lift=lift, measurement=meas_t), open(os.path.join(dst, "start_record.json"), "w", encoding="utf-8"), indent=1)
    n_rec = sum(1 for x in open(os.path.join(dst, "metrics.jsonl"), encoding="utf-8") if x.strip())
    rep["metrics_lines"] = n_rec
    print("done: {} files written into {} (policy.pt 3.0e's block; the control and {} league files their own); metrics.jsonl {} lines".format(
        len(outs), dst, len(outs) - 3, n_rec), flush=True)
    if o.report:
        json.dump(rep, open(o.report, "w", encoding="utf-8"), indent=1, default=str)


if __name__ == "__main__":
    main()
