"""(3.0g G3) The start of G3's small runs until stage G4 makes 3.0g's own start save (teacher/train/make_start_30g.py): 3.0f's start
(data/runs/start_30f_from_30d, read only) copied into a new folder with the one thing G3 deleted taken out of its save: side.wfade (the old
weapon scores' share, 1 in that save: x 1 changes no score, so the copy plays as the original to the bit). Every other file is copied as it
is. Refuses an existing destination.

    python -m tests.g30.g3_tiny_start [--dst data/runs/duel_gru_3_0g_tiny_g3_start]"""
import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/runs/start_30f_from_30d")
    ap.add_argument("--dst", default="data/runs/duel_gru_3_0g_tiny_g3_start")
    o = ap.parse_args()
    import torch
    src, dst = (p if os.path.isabs(p) else os.path.join(ROOT, p) for p in (o.src, o.dst))
    if os.path.exists(dst):
        raise SystemExit("{} exists: nothing is replaced".format(dst))
    os.makedirs(dst)
    for f in os.listdir(src):
        if f == "policy.pt":
            continue
        (shutil.copytree if os.path.isdir(os.path.join(src, f)) else shutil.copy2)(os.path.join(src, f), os.path.join(dst, f))
    ck = torch.load(os.path.join(src, "policy.pt"), weights_only=False, map_location="cpu")
    w = ck["model"].pop("side.wfade")
    if float(w) != 1.0:
        raise SystemExit("the source's side.wfade is {}, not 1: dropping it would change his scores".format(float(w)))
    torch.save(ck, os.path.join(dst, "policy.pt"))
    print("wrote {}: {} with side.wfade (1.0) taken out of policy.pt".format(dst, src))


if __name__ == "__main__":
    main()
