"""(3.0f, stage S6; BUILD.md ANSWERS 5, CLAUDE.md rule 7) At 3.0f's end: his end save with the old weapon rows dropped (teacher/side30f.py
drop_old_weapon_rows: the weapon key's scores the chooser's alone, the old rows of pi zero and read by nothing). Called once by the run's
closing steps (docs/runs/3.0f/START.md, "Closing"), after the end check.

    python -m teacher.train.close_30f [--run data/runs/duel_gru_3_0f]

Reads <run>/policy.pt (the run's last save, wfade 0 from update 25) and writes <run>/keep/policy_end_30f.pt, a NEW file (refused if it
exists: nothing is replaced). The run's policy.pt and every other file are left as they are."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="data/runs/duel_gru_3_0f")
    ap.add_argument("--out", default=None, help="(default <run>/keep/policy_end_30f.pt)")
    o = ap.parse_args()
    main_root = C.setup()
    import torch
    from teacher import policy_check as PC
    from teacher import side30f as SF
    run = o.run if os.path.isabs(o.run) else os.path.join(main_root, *o.run.split("/"))
    out = o.out or os.path.join(run, "keep", "policy_end_30f.pt")
    if os.path.exists(out):
        raise SystemExit("{} exists: nothing is replaced".format(out))
    ck = torch.load(os.path.join(run, "policy.pt"), weights_only=False, map_location="cpu")
    new = SF.drop_old_weapon_rows(ck)
    net, _, _ = PC.load(new)
    if not net.plays_f30():
        raise SystemExit("the end save's 3.0f parts do not play")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(new, out)
    print("wrote {}: the old weapon rows dropped (pi {}:{} zero, read by nothing)".format(out, SF.HAND_O, SF.HAND_O + SF.HAND_D), flush=True)


if __name__ == "__main__":
    main()
