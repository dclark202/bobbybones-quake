"""(3.0d-rr; CLAUDE.md rules 8, 10 and 20) 3.0d-rr's start folder (teacher/train/make_start_30drr.py) holds what its maker's note says.
Feeds the decision: may 3.0d-rr start from data/runs/start_30drr_from_30d (is his network 3.0g-nc's start to the bit with only NO_LG
true added to his block, and does the league hold 3.0d's end alone)?

    python -m tests.rr.test_start_30drr

1. policy.pt: every entry but the player block equal to 3.0g-nc's start's to the bit (every weight, the statement, the norm, the record);
   the block 3.0g-nc's start's with NO_LG true and nothing else changed; the checks' reader (save30.player_block) reads NO_LG true.
2. opt.pt, metrics.jsonl, control_30d_end.pt: 3.0g-nc's start's bytes; snapshots/ holds anchor_30d_end.pt alone, the control's bytes,
   whose block (no NO_LG of its own) reads NO_LG false."""
import filecmp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SRC = os.path.join("data", "runs", "start_30gnc_from_30d")
DST = os.path.join("data", "runs", "start_30drr_from_30d")


def same(a, b):
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    main_root = C.setup()
    import torch
    from teacher.train import save30
    src, dst = os.path.join(main_root, SRC), os.path.join(main_root, DST)
    a = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    b = torch.load(os.path.join(dst, "policy.pt"), weights_only=False, map_location="cpu")
    C.check(a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k != "player"),
            "1. policy.pt: every entry but the player block equal to 3.0g-nc's start's ({} entries)".format(len(a)))
    diff = {k: (a["player"].get(k), b["player"].get(k)) for k in set(a["player"]) | set(b["player"]) if a["player"].get(k) != b["player"].get(k)}
    C.check(diff == {"NO_LG": (None, True)}, "1. the block's differences from 3.0g-nc's start's: {}".format(diff))
    _, lst = save30.statement_of(b, "policy.pt")
    C.check(save30.player_flat(save30.player_block(save30.record_of(b), lst)[0])["NO_LG"] is True, "1. the checks' reader: NO_LG true")
    for f in ("opt.pt", "metrics.jsonl", "control_30d_end.pt"):
        C.check(filecmp.cmp(os.path.join(src, f), os.path.join(dst, f), shallow=False), "2. {}: 3.0g-nc's start's bytes".format(f))
    snaps = sorted(os.listdir(os.path.join(dst, "snapshots")))
    C.check(snaps == ["anchor_30d_end.pt"] and filecmp.cmp(os.path.join(dst, "snapshots", snaps[0]),
                                                          os.path.join(dst, "control_30d_end.pt"), shallow=False),
            "2. snapshots/: {} (the control's bytes)".format(snaps))
    c = torch.load(os.path.join(dst, "control_30d_end.pt"), weights_only=False, map_location="cpu")
    _, lc = save30.statement_of(c, "control")
    C.check(save30.player_flat(save30.player_block(save30.record_of(c), lc)[0])["NO_LG"] is False,
            "2. the control's block reads NO_LG false (3.0d's end owns the gun)")
    C.finish()


if __name__ == "__main__":
    main()
