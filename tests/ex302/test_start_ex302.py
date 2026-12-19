"""(ex_3.0_2; CLAUDE.md rules 8, 10 and 20) ex_3.0_2's start folder (teacher/train/make_start_ex302.py) holds what its maker's note says.
Feeds the decision: may ex_3.0_2 start from data/runs/start_ex302_from_30d (is his network 3.0g-nc's start with only the weapon-row readers
widened by zero columns, his block carrying the run's pay by weapon, and does he play as 3.0d's end to the bit)?

    python -m tests.ex302.test_start_ex302 [--frames 2000] [--maps bloodrun,campgrounds] [--no-play]

1. policy.pt: every entry but the model, the side config, the version-3 block's config and the player block equal to 3.0g-nc's start's to
   the bit; every model weight but the seven row readers equal to the bit; each row reader's old columns in their names' new places equal
   to the bit, every new column zero; the side config's row names the game's first 53 (weapon_rows.TABLE_COLUMNS; the rest are ex_3.0_3's), the old 36 among them; the
   version-3 row width 106; it loads strictly (policy_check.load) and through the checks' player (TorchSide) with its side part on.
2. The block: 3.0g-nc's start's with DMG_W "rl 1.25, rg 1.75, lg 0, ...", UNOWNED_IN_PAY "lg" and NO_LG false, nothing else changed;
   the checks' reader reads them so.
3. opt.pt, metrics.jsonl, control_30d_end.pt: 3.0g-nc's start's bytes; snapshots/ holds anchor_30d_end.pt alone, the control's bytes.
4. Play (tests/f30/test_part_v3_replay.py --save, as tests/g30/test_start_30gnc.py's part 5): his network under 3.0d's end's own block with
   the side tables and the labels on, through the checks' player, on two maps: every frame equal to 3.0d's end against itself with the
   forcing off (actions, every input group, the pay, the done flags, the scores and memory to the bit), and in lockstep with it on equal
   but for the fire on the forced-off seat-frames. The widened rows' new columns are made and handed in (the brain's next-appearance answer
   included: brain_next_in) on every frame of it."""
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

SRC = os.path.join("data", "runs", "start_30gnc_from_30d")
DST = os.path.join("data", "runs", "start_ex302_from_30d")


def main():
    ap = argparse.ArgumentParser()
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
    from teacher.train import make_start_ex302 as MK
    from teacher.train import save30
    src, dst = os.path.join(main_root, SRC), os.path.join(main_root, DST)
    a = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    b = torch.load(os.path.join(dst, "policy.pt"), weights_only=False, map_location="cpu")

    # ---- 1. policy.pt
    own = ("model", "side", "move_aim", "player")
    C.check(a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k not in own),
            "1. policy.pt: every entry but {} equal to 3.0g-nc's start's ({} entries)".format(own, len(a)))
    ma_a, ma_b = dict(a["move_aim"]), dict(b["move_aim"])
    v3a, v3b = dict(ma_a.pop("v3")), dict(ma_b.pop("v3"))
    C.check(same(ma_a, ma_b) and v3a.pop("row") == 72 and v3b.pop("row") == 106 and same(v3a, v3b),
            "1. the version-3 block's config: its row width 72 -> 106, nothing else changed")
    sa, sb = dict(a["side"]), dict(b["side"])
    ta, tb = dict(sa.pop("tables")), dict(sb.pop("tables"))
    old, new = ta.pop("row"), tb.pop("row")
    C.check(same(sa, sb) and same(ta, tb) and list(new) == list(WR.TABLE_COLUMNS[:53]) and len(new) == 53 and list(new[:36]) == list(old),
            "1. the side config: the row names the game's first {} (the rest are ex_3.0_3's; the start's {} first, in order), nothing else changed".format(len(new), len(old)))
    ma, mb = a["model"], b["model"]
    other_bad = [k for k in ma if k not in MK.ROW_READERS and not same(ma[k], mb.get(k))]
    C.check(ma.keys() == mb.keys() and not other_bad, "1. every model weight but the seven row readers equal to the bit ({} weights; differing {})".format(
        len(ma), other_bad))
    no, nn_ = len(old), len(new)
    to_new = [new.index(nm) for nm in old] + [nn_ + new.index(nm) for nm in old]
    for k in MK.ROW_READERS:
        off = MK.row_offset(k, a["side"])
        wa, wb = ma[k], mb[k]
        keep = list(range(off)) + [off + j for j in to_new] + list(range(off + 2 * nn_, wb.shape[1]))
        fresh = sorted(set(range(wb.shape[1])) - set(keep))
        C.check(wb.shape[1] == wa.shape[1] + 2 * (nn_ - no) and torch.equal(wb[:, keep], wa) and float(wb[:, fresh].abs().max()) == 0.0
                and len(fresh) == 2 * (nn_ - no),
                "1. {}: {} -> {}; its old columns in their names' places to the bit, the {} new ones zero".format(
                    k, tuple(wa.shape), tuple(wb.shape), len(fresh)))
    net, _, _ = PC.load(b)
    C.check(net.plays_f30(), "1. policy.pt loads strictly into its own network (policy_check.load) and its 3.0f parts play")
    side = TS.TorchSide(os.path.join(dst, "policy.pt"))
    C.check(side.f30, "1. policy.pt plays through the checks' player (TorchSide, strict load) with its side part on")

    # ---- 2. the block
    diff = {k: (a["player"].get(k), b["player"].get(k)) for k in set(a["player"]) | set(b["player"]) if a["player"].get(k) != b["player"].get(k)}
    C.check(diff == {"DMG_W": (None, MK.DMG_W), "UNOWNED_IN_PAY": (None, "lg"), "NO_LG": (None, False)},
            "2. the block's differences from 3.0g-nc's start's: {}".format(diff))
    _, lst = save30.statement_of(b, "policy.pt")
    blk = save30.player_flat(save30.player_block(save30.record_of(b), lst)[0])
    W = WT.weapon_weights(blk["DMG_W"])
    C.check(blk["NO_LG"] is False and list(W) == [1.25, 1.75, 0, 1, 1, 1, 1, 1, 1] and list(WT.weapon_set(blk["UNOWNED_IN_PAY"])) == [
        False, False, True] + [False] * 6, "2. the checks' reader: NO_LG {}, DMG_W {} (the game's weapon order), UNOWNED_IN_PAY {!r}".format(
        blk["NO_LG"], list(W), blk["UNOWNED_IN_PAY"]))

    # ---- 3. the copied files
    for f in ("opt.pt", "metrics.jsonl", "control_30d_end.pt"):
        C.check(filecmp.cmp(os.path.join(src, f), os.path.join(dst, f), shallow=False), "3. {}: 3.0g-nc's start's bytes".format(f))
    snaps = sorted(os.listdir(os.path.join(dst, "snapshots")))
    C.check(snaps == ["anchor_30d_end.pt"] and filecmp.cmp(os.path.join(dst, "snapshots", snaps[0]),
                                                          os.path.join(dst, "control_30d_end.pt"), shallow=False),
            "3. snapshots/: {} (the control's bytes)".format(snaps))

    # ---- 4. play
    if not o.no_play:
        import tempfile
        ctl = torch.load(os.path.join(dst, "control_30d_end.pt"), weights_only=False, map_location="cpu")
        cp = os.path.join(tempfile.mkdtemp(prefix="startex302_"), "policy_3_0d_block.pt")
        torch.save(dict(b, player=dict(ctl["player"], SIDE_TABLES=True, AIM_LABEL=True)), cp)
        r = subprocess.run([sys.executable, "-m", "tests.f30.test_part_v3_replay", "--save", cp, "--frames", str(o.frames),
                            "--maps", o.maps], cwd=ROOT, creationflags=C.child_flags(), capture_output=True, text=True)
        print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
        C.check(r.returncode == 0, "4. tests/f30/test_part_v3_replay.py --save (the widened policy.pt, 3.0d's block, side tables and labels "
                "on; {} frames, {}): exit {}".format(o.frames, o.maps, r.returncode))
    C.finish()


if __name__ == "__main__":
    main()
