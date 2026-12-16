"""(3.0g-nc; moved from 3.0g's tests/g30/test_start_30g.py, stage G4, and 3.0f's tests/f30/test_start_30f.py, stage S6; CLAUDE.md rules 8,
10 and 20) 3.0g-nc's start folder (teacher/train/make_start_30gnc.py) holds what its maker's note says. Feeds the decision: may 3.0g-nc
start from data/runs/start_30gnc_from_30d (does his start load strictly as a 3.0f-shaped network without the deleted parts, whose every
new part starts at zero, under the settings file's block, with an optimizer state the trainer's groups take, and play as 3.0d's end but
for the click trigger's forced-off frames)?

    python -m tests.g30.test_start_30gnc [--dst data/runs/start_30gnc_from_30d] [--frames 2000] [--maps bloodrun,campgrounds] [--no-play]

1. Loads: no save of the folder holds anything deleted (the fade side.wfade, 3.0g G3; the item picker's weapon scores and their add,
   head2.wsc and head2.wadd, 3.0g-nc); the every-frame part's last layer one output (the hit; 3.0g-nc deleted the worth answer); policy.pt
   loads strictly into its own network (policy_check.load) and through the checks' player (checks/torch_seats.py TorchSide), its
   3.0f parts playing; the control through the checks' player as itself (no side part); the control and the first and last league files
   into the learner's 3.0f shape (the trainer's league loader, setup_net30._make_load_net) with the side part off (plays_f30 False).
2. Weights: every weight his save shares with the control (3.0d's end converted to list 30e) equal to the bit; every new weight zero but
   the ones whose part starts at zero behind them (the side part's hidden layers and the chooser's hidden layer, from their own seeded
   streams; the readout ahead's prior spreads), the click trigger an exact copy of 3.0d's fire rows (pi 105:107) and fire head, its start
   anchors equal to it; and every layer through which a new part reaches what he plays at zero (the side part's add to his
   memory and its every-frame part's last layer, the four reading layers, the chooser's reading and last layers, the item picker's item
   facts, the brain's shot count, the tracker's new readouts, the lever's fight facts).
3. The block: his the settings file's [player] block whole, with AIM_DICE_MEMORY_MS at 3.0d's end's and HOLD_TARGETS the file's (SIDE_TABLES
   and AIM_LABEL on); the control's its own (3.0d's end's, unchanged).
4. opt.pt: the trainer's groups by name in its order; the group move_aim holds the part's weights outside its version-3 block, every
   moment the shape of its weight, the six version-2 row weights at zero moments; the group wpn holds the item picker's weapon part's
   input layer alone (winp: its two tensors, their moments its shapes); no group of 3.0f's own (the trainer adds them with zero moments).
5. Play (tests/f30/test_part_v3_replay.py --save): his network (policy.pt's weights) under 3.0d's end's own block with the side tables
   and the labels on, through the checks' player on two maps: every frame equal to 3.0d's end against itself with the forcing off, and in
   lockstep with it on equal but for the fire on the forced-off seat-frames. (His own block, the settings file's, differs from 3.0d's by the
   senses' thin line, the weapon-key mask and the absent-target mask: those three and the forced-off frames are what the 200-game start
   check against 3.0d's end measures, on the owner's word.)"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SRC_END = os.path.join("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")
SEEDED = ("side.rows.", "side.erows.", "side.sit.", "side.town.", "side.efp_z.", "side.efp_w.", "move_aim.v3.ch_z.", "move_aim.v3.ch_w.")
AT_ZERO = ("side.mem.", "side.efp_out.", "move_aim.v3.read_keys.", "move_aim.v3.read_aim.", "move_aim.v3.read_hold.",
           "move_aim.v3.read_click.", "move_aim.v3.ch_read.", "move_aim.v3.ch_out.", "head2.xinp.", "belief.shots.", "head2.trk.x30f.",
           "ahead.x30f.weight", "move_aim.v3.click.fire_in", "move_aim.v3.click.fire_w", "move_aim.v3.click.fire_b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="data/runs/start_30gnc_from_30d")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--maps", default="bloodrun,campgrounds")
    ap.add_argument("--no-play", action="store_true")
    o = ap.parse_args()
    main_root = C.setup()
    import numpy as np
    import torch
    import settings
    from checks import torch_seats as TS
    from teacher import policy_check as PC
    from teacher import side30f as SF
    from teacher.train import move_aim as MA
    from teacher.train import save30
    dst = o.dst if os.path.isabs(o.dst) else os.path.join(main_root, *o.dst.split("/"))
    P = lambda n: os.path.join(dst, n)                       # noqa: E731
    pol = torch.load(P("policy.pt"), weights_only=False, map_location="cpu")
    ctl = torch.load(P("control_30d_end.pt"), weights_only=False, map_location="cpu")
    end = torch.load(os.path.join(main_root, SRC_END), weights_only=False, map_location="cpu")
    snaps = sorted(os.listdir(P("snapshots")))

    # ---- 1. loads
    from teacher.policy_shape import RETIRED_KEYS
    held = {}
    for nm in ["policy.pt", "control_30d_end.pt"] + [os.path.join("snapshots", s) for s in snaps]:
        ck_ = pol if nm == "policy.pt" else torch.load(P(nm), weights_only=False, map_location="cpu")
        bad_ = [k for k in list(ck_["model"]) + list(ck_.get("f30_anchor", {})) if "wfade" in k or k.startswith(RETIRED_KEYS)]
        if bad_:
            held[nm] = bad_
    C.check(not held, "1. no save of the folder ({} saves) holds the deleted fade (side.wfade, 3.0g G3) or the item picker's weapon scores "
            "and their add (head2.wsc, head2.wadd, 3.0g-nc): {}".format(2 + len(snaps), held))
    C.check(tuple(pol["model"]["side.efp_out.weight"].shape) == (1, 128) and tuple(pol["model"]["side.efp_out.bias"].shape) == (1,),
            "1. the every-frame part's last layer: one output, the hit ({}; 3.0g-nc deleted the worth answer)".format(
                tuple(pol["model"]["side.efp_out.weight"].shape)))
    net, _, _ = PC.load(pol)
    C.check(net.plays_f30(), "1. policy.pt loads strictly into its own network (policy_check.load) and its 3.0f parts play")
    side = TS.TorchSide(P("policy.pt"))
    C.check(side.f30, "1. policy.pt plays through the checks' player (TorchSide, strict load) with its side part on")
    from teacher.train.setup_net30 import _make_load_net    # (the trainer's own loader of league files: older anchors' parts filled)
    league_load = _make_load_net(None)
    for nm in ["control_30d_end.pt"] + [os.path.join("snapshots", s) for s in (snaps[0], snaps[-1])]:
        ck = torch.load(P(nm), weights_only=False, map_location="cpu")
        own = TS.TorchSide(P(nm)) if nm == "control_30d_end.pt" else None   # (a league file of an older line: the trainer plays it in
        as_l = PC.net_of(pol)                                                   # a copy of the learner, its own weights filled; the checks
        league_load(as_l, ck["model"])                                          # refuse some, as tests/e30/test_start_30e.py notes)
        C.check((own is None or not own.f30) and not as_l.plays_f30(), "1. {}: {}loads into the learner's 3.0f shape with its side part off "
                "(plays_f30 {})".format(nm, "plays through the checks' player as itself (no side part) and " if own is not None else "",
                                        as_l.plays_f30()))

    # ---- 2. weights
    m, mc = pol["model"], ctl["model"]
    shared_bad = [k for k in set(m) & set(mc) if not torch.equal(m[k], mc[k])]
    C.check(not shared_bad, "2. every weight his save shares with the control (3.0d's end, list 30e): {} of {} equal to the bit".format(
        len(set(m) & set(mc)) - len(shared_bad), len(set(m) & set(mc))))
    new = sorted(set(m) - set(mc))
    nz = [k for k in new if m[k].numel() and float(m[k].abs().max()) > 0]
    from teacher import ahead as ahead_
    probe = torch.nn.Module()                                # (the readout ahead's new layer as made: zero, its prior spreads)
    probe.x30f = torch.nn.Linear(1, len(m["ahead.x30f.bias"]))
    ahead_.zero_x30f(probe)
    pri = probe.x30f.bias.detach()
    click = [k for k in nz if k.startswith("move_aim.v3.click.")]
    other = [k for k in nz if not k.startswith(SEEDED) and k not in click and k not in ("ahead.x30f.bias",)]
    C.check(not other, "2. {} new weights; nonzero only the seeded hidden layers ({}), the click trigger and the ahead's prior "
            "spreads: others nonzero {}".format(len(new), sorted({k.rsplit(".", 1)[0] for k in nz if k.startswith(SEEDED)}), other))
    C.check(torch.equal(m["ahead.x30f.bias"], pri),
            "2. the readout ahead's new layer's bias is its made prior (spreads {})".format(
                [round(float(x), 4) for x in pri[pri != 0]]))
    zero_bad = [k for k in new if k.startswith(AT_ZERO) and m[k].numel() and float(m[k].abs().max()) != 0.0]
    lever = pol["fight22"]["model"]
    zero_bad += [k for k in ("xin.weight", "xin.bias") if float(torch.as_tensor(np.asarray(lever[k])).abs().max()) != 0.0]
    C.check(not zero_bad and all(any(k.startswith(z) for k in new) for z in AT_ZERO),
            "2. every layer through which a new part reaches his play at zero ({} names; the lever's fight facts too): nonzero {}".format(
                len(AT_ZERO), zero_bad))
    pw, pb = m["pi.weight"], m["pi.bias"]
    cp_ok = torch.equal(m["move_aim.v3.click.base_w"], pw[SF.FIRE_O:SF.FIRE_O + 2]) and torch.equal(m["move_aim.v3.click.base_b"], pb[SF.FIRE_O:SF.FIRE_O + 2])
    fire_old = {k[len("move_aim.fire."):]: v for k, v in m.items() if k.startswith("move_aim.fire.")}
    fire_new = {k[len("move_aim.v3.click.fire."):]: v for k, v in m.items() if k.startswith("move_aim.v3.click.fire.")}
    cp_ok &= bool(fire_old) and set(fire_old) == set(fire_new) and all(torch.equal(fire_old[k], fire_new[k]) for k in fire_old)
    anc = all(torch.equal(m["move_aim.v3.click.start_" + k.replace(".", "_")], m["move_aim.v3.click." + k])
              for k in ("base_w", "base_b", "fire.0.weight", "fire.0.bias", "fire.2.weight", "fire.2.bias", "fire_in", "fire_w", "fire_b"))
    C.check(cp_ok and anc, "2. the click trigger an exact copy of 3.0d's fire rows (pi {}:{}) and fire head ({} tensors), its start anchors "
            "equal to it".format(SF.FIRE_O, SF.FIRE_O + 2, len(fire_old)))

    # ---- 3. the blocks
    S = settings.game()
    want = {k: getattr(S, k) for p in S.parts if p.startswith("player.") for k in S.parts[p]}
    want["AIM_DICE_MEMORY_MS"] = float(end["player"]["AIM_DICE_MEMORY_MS"])
    want["HOLD_TARGETS"] = bool(S.HOLD_TARGETS)
    got = dict(pol["player"])
    diff = {k: (got.get(k), want.get(k)) for k in set(got) | set(want) if got.get(k) != want.get(k)}
    blk, _ = save30.player_block(save30.record_of(pol), save30.statement_of(pol, "policy.pt")[1])
    C.check(not diff and got["SIDE_TABLES"] and got["AIM_LABEL"] and want["AIM_DICE_MEMORY_MS"] == 127.0,
            "3. his block: the settings file's whole ({} names), AIM_DICE_MEMORY_MS {} (3.0d's end's), SIDE_TABLES {}, AIM_LABEL {}; "
            "read back by the checks' reader ({} parts); differences {}".format(len(want), got.get("AIM_DICE_MEMORY_MS"), got.get("SIDE_TABLES"),
                                                                               got.get("AIM_LABEL"), len(blk), diff))
    C.check(ctl["player"] == end["player"], "3. the control's block: 3.0d's end's own, unchanged")

    # ---- 4. opt.pt
    osd = torch.load(P("opt.pt"), weights_only=False, map_location="cpu")
    names = list(osd["names"])
    C.check(names == ["trk", "bel", "trz", "btok", "ahead", "h2", "wpn", "move_aim"] and not any(n.startswith("f30") for n in names),
            "4. opt.pt's groups by name, the trainer's order: {} (3.0f's own groups are added by the trainer with zero moments)".format(names))
    part = MA.make(pol["move_aim"])
    outside = [(k, v) for k, v in part.state_dict().items() if not k.startswith(MA.V3_PFX)]
    grp = osd["param_groups"][3 + names.index("move_aim")]
    shapes_ok = len(grp["params"]) == len(outside) and all(
        tuple(osd["state"][i]["exp_avg"].shape) == tuple(v.shape) for i, (_, v) in zip(grp["params"], outside))
    rows_zero = all(float(osd["state"][i]["exp_avg"].abs().max()) == 0.0 and float(osd["state"][i]["exp_avg_sq"].abs().max()) == 0.0
                    for i, (k, _) in zip(grp["params"], outside) if k.startswith(MA.ROW_PFX))
    C.check(shapes_ok and rows_zero, "4. the group move_aim: {} weights, the part's outside its version-3 block in its order, every moment "
            "its weight's shape; the version-2 row weights at zero moments".format(len(grp["params"])))
    gw = osd["param_groups"][3 + names.index("wpn")]
    wshapes = [tuple(osd["state"][i]["exp_avg"].shape) for i in gw["params"]]
    C.check(wshapes == [tuple(m["head2.winp.weight"].shape), tuple(m["head2.winp.bias"].shape)],
            "4. the group wpn: the item picker's weapon part's input layer alone (winp {}; the deleted weapon scores' moments dropped)".format(
                wshapes))

    # ---- 5. play
    if not o.no_play:                                        # (his network under 3.0d's own block with the side tables and labels on: the
        import tempfile                                      # block's other differences, the senses' thin line and the two masks, are the
        cp = os.path.join(tempfile.mkdtemp(prefix="start30gnc_"), "policy_3_0d_block.pt")   # start check's, card "Before the start")
        torch.save(dict(pol, player=dict(ctl["player"], SIDE_TABLES=True, AIM_LABEL=True)), cp)
        r = subprocess.run([sys.executable, "-m", "tests.f30.test_part_v3_replay", "--save", cp, "--frames", str(o.frames),
                            "--maps", o.maps], cwd=ROOT, creationflags=C.child_flags(), capture_output=True, text=True)
        print(r.stdout[-6000:], flush=True)
        C.check(r.returncode == 0, "5. tests/f30/test_part_v3_replay.py --save (policy.pt's network, 3.0d's block, side tables and labels on; {} frames, {}): exit {}".format(
            o.frames, o.maps, r.returncode))
    C.finish()


if __name__ == "__main__":
    main()
