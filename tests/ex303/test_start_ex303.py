"""(ex_3.0_3; CLAUDE.md rules 8, 10 and 20) ex_3.0_3's start folder (teacher/train/make_start_ex303.py) holds what its maker's note says.
Feeds the decision: may ex_3.0_3 start from data/runs/start_ex303_from_30d (is his network ex_3.0_2's start with only the weapon-row readers
and the triggers' facts after the turn widened by zeros and the chooser bounded, his block carrying the run's pay, and does he play as 3.0d's
end to the bit)?

    python -m tests.ex303.test_start_ex303 [--dst <folder>] [--frames 2000] [--maps bloodrun,campgrounds] [--no-play]

1. policy.pt: every entry but the model, the side config, the movement-and-aim config and the player block ex_3.0_2's start's to the bit;
   every weight but the seven row readers and the six trigger weights on the facts after the turn equal to the bit, and one new one, the
   chooser's bound 1.5; each widened weight its old columns in their names' places to the bit, every new column zero; the names the game's
   66 and 8; it loads strictly and through the checks' player with its side part on.
2. The block: ex_3.0_2's start's with DMG_W "rl 1.5, rg 1, lg 0, ..." and RAIL_FAR_PAY 0, nothing else changed; the checks' reader reads so.
3. opt.pt: ex_3.0_2's start's but for two states of zeros padded to the widened weights' shapes; the copied files its bytes; snapshots/
   holds anchor_30d_end.pt alone, the control's bytes.
4. Play (tests/f30/test_part_v3_replay.py --save): under 3.0d's end's own block with the side tables and the labels on, through the checks'
   player, on two maps: equal to 3.0d's end to the bit (the click trigger's forced-off frames aside, with the forcing off none)."""
import argparse
import filecmp
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from tests.rr.test_start_30drr import same  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/start_ex302_from_30d")
    ap.add_argument("--dst", default="data/runs/start_ex303_from_30d")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--maps", default="bloodrun,campgrounds")
    ap.add_argument("--no-play", action="store_true")
    o = ap.parse_args()
    main_root = C.setup()
    import torch
    import weapon_rows as WR
    import weapon_tables as WT
    from checks import torch_seats as TS
    from teacher import policy_check as PC
    from teacher.train import make_start_ex302 as MK2
    from teacher.train import make_start_ex303 as MK
    from teacher.train import save30
    src, dst = (p if os.path.isabs(p) else os.path.join(main_root, p) for p in (o.src, o.dst))
    a = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    b = torch.load(os.path.join(dst, "policy.pt"), weights_only=False, map_location="cpu")

    # ---- 1. policy.pt
    own = ("model", "side", "move_aim", "player")
    C.check(a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k not in own),
            "1. policy.pt: every entry but {} equal to ex_3.0_2's start's ({} entries)".format(own, len(a)))
    ma_a, ma_b = dict(a["move_aim"]), dict(b["move_aim"])
    v3a, v3b = dict(ma_a.pop("v3")), dict(ma_b.pop("v3"))
    af_a, af_b = list(ma_a.pop("after")), list(ma_b.pop("after"))
    C.check(same(ma_a, ma_b) and v3a.pop("row") == 106 and v3b.pop("row") == 132 and v3b.pop("chooser_bound") == 1.5 and same(v3a, v3b)
            and af_b == list(WR.AFTER_COLUMNS) and af_b[:5] == af_a and len(af_b) == 8,
            "1. the movement-and-aim config: the row width 106 -> 132, the facts after the turn 5 -> 8, the chooser's bound 1.5, nothing else")
    sa, sb = dict(a["side"]), dict(b["side"])
    ta, tb = dict(sa.pop("tables")), dict(sb.pop("tables"))
    old, new = ta.pop("row"), tb.pop("row")
    C.check(same(sa, sb) and same(ta, tb) and list(new) == list(WR.TABLE_COLUMNS) and len(new) == 66 and set(old) <= set(new),
            "1. the side config: the row names the game's {} (the start's {} among them), nothing else changed".format(len(new), len(old)))
    ma, mb = a["model"], b["model"]
    wide = MK2.ROW_READERS + MK.AFTER_READERS
    other_bad = [k for k in ma if k not in wide and not same(ma[k], mb.get(k))]
    C.check(set(mb) - set(ma) == {"move_aim.v3.ch_bound"} and set(ma) <= set(mb) and not other_bad and float(mb["move_aim.v3.ch_bound"]) == 1.5,
            "1. every model weight but the {} widened equal to the bit ({} weights; differing {}); one new, the chooser's bound".format(
                len(wide), len(ma), other_bad))
    no, nn_ = len(old), len(new)
    to_new = [list(new).index(nm) for nm in old] + [nn_ + list(new).index(nm) for nm in old]
    for k in MK2.ROW_READERS:
        off = MK2.row_offset(k, a["side"])
        wa, wb = ma[k], mb[k]
        keep = list(range(off)) + [off + j for j in to_new] + list(range(off + 2 * nn_, wb.shape[1]))
        fresh = sorted(set(range(wb.shape[1])) - set(keep))
        C.check(len(fresh) == 2 * (nn_ - no) and torch.equal(wb[:, keep], wa) and float(wb[:, fresh].abs().max()) == 0.0,
                "1. {}: {} -> {}; its old columns in their names' places to the bit, the {} new ones zero".format(
                    k, tuple(wa.shape), tuple(wb.shape), len(fresh)))
    for k in MK.AFTER_READERS:
        wa, wb = ma[k], mb[k]
        C.check(wb.shape[-1] == wa.shape[-1] + 3 and torch.equal(wb[..., :-3], wa) and float(wb[..., -3:].abs().max()) == 0.0,
                "1. {}: {} -> {}; the rocket's three facts after the turn at zero".format(k, tuple(wa.shape), tuple(wb.shape)))
    net, _, _ = PC.load(b)
    C.check(net.plays_f30() and net.move_aim.v3.bound == 1.5,
            "1. policy.pt loads strictly into its own network (policy_check.load); its 3.0f parts play, its chooser bounded at 1.5")
    side = TS.TorchSide(os.path.join(dst, "policy.pt"))
    C.check(side.f30, "1. policy.pt plays through the checks' player (TorchSide, strict load) with its side part on")

    # ---- 2. the block
    diff = {k: (a["player"].get(k), b["player"].get(k)) for k in set(a["player"]) | set(b["player"]) if a["player"].get(k) != b["player"].get(k)}
    C.check(diff == {"DMG_W": (a["player"]["DMG_W"], MK.DMG_W), "RAIL_FAR_PAY": (None, 0.0)},
            "2. the block's differences from ex_3.0_2's start's: {}".format(diff))
    _, lst = save30.statement_of(b, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(b), lst)[0])
    W = WT.weapon_weights(blk["DMG_W"])
    C.check(list(W) == [1.5, 1, 0, 1, 1, 1, 1, 1, 1] and float(blk["RAIL_FAR_PAY"]) == 0.0 and blk["NO_LG"] is False
            and list(WT.weapon_set(blk["UNOWNED_IN_PAY"])) == [False, False, True] + [False] * 6,
            "2. the checks' reader: DMG_W {} (the game's weapon order), RAIL_FAR_PAY {}, UNOWNED_IN_PAY {!r}, NO_LG {}".format(
                list(W), blk["RAIL_FAR_PAY"], blk["UNOWNED_IN_PAY"], blk["NO_LG"]))
    _, lst = save30.statement_of(a, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(a), lst)[0])
    C.check(float(blk["RAIL_FAR_PAY"]) == 0.2, "2. a save made before it (ex_3.0_2's start) is read with RAIL_FAR_PAY 0.2, the pay it had")

    # ---- 3. the files
    oa, ob = (torch.load(os.path.join(d, "opt.pt"), weights_only=False, map_location="cpu") for d in (src, dst))
    moved = [i for i in oa["state"] if not same(oa["state"][i], ob["state"].get(i))]
    ok = all(tuple(ob["state"][i][k].shape) == tuple(oa["state"][i][k].shape)[:-1] + (oa["state"][i][k].shape[-1] + 3,)
             and float(ob["state"][i][k].abs().sum()) == 0.0 for i in moved for k in ("exp_avg", "exp_avg_sq"))
    C.check(len(moved) == 2 and ok and oa["state"].keys() == ob["state"].keys() and same(oa["param_groups"], ob["param_groups"])
            and oa["names"] == ob["names"], "3. opt.pt: ex_3.0_2's start's but for {} states of zeros, 3 wider".format(len(moved)))
    for f in MK.COPIED:
        C.check(filecmp.cmp(os.path.join(src, f), os.path.join(dst, f), shallow=False), "3. {}: ex_3.0_2's start's bytes".format(f))
    snaps = sorted(os.listdir(os.path.join(dst, "snapshots")))
    C.check(snaps == ["anchor_30d_end.pt"] and filecmp.cmp(os.path.join(dst, "snapshots", snaps[0]),
                                                          os.path.join(dst, "control_30d_end.pt"), shallow=False),
            "3. snapshots/: {} (the control's bytes)".format(snaps))

    # ---- 4. play
    if not o.no_play:
        import tempfile
        ctl = torch.load(os.path.join(dst, "control_30d_end.pt"), weights_only=False, map_location="cpu")
        cp = os.path.join(tempfile.mkdtemp(prefix="startex303_"), "policy_3_0d_block.pt")
        torch.save(dict(b, player=dict(ctl["player"], SIDE_TABLES=True, AIM_LABEL=True)), cp)
        r = subprocess.run([sys.executable, "-m", "tests.f30.test_part_v3_replay", "--save", cp, "--frames", str(o.frames),
                            "--maps", o.maps], cwd=ROOT, creationflags=C.child_flags(), capture_output=True, text=True)
        print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
        C.check(r.returncode == 0, "4. tests/f30/test_part_v3_replay.py --save (the widened policy.pt, 3.0d's block, side tables and labels "
                "on; {} frames, {}): exit {}".format(o.frames, o.maps, r.returncode))
    C.finish()


if __name__ == "__main__":
    main()
