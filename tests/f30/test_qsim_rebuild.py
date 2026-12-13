"""(3.0f, the dodge's label; the owner's condition of 12-12) The rebuilt engine library (data/game/qsim5.dll, with qsim_save_one and
qsim_load_one) against the one kept from before it: no movement rule touched. Feeds the decision: may every process load the rebuilt
library in place of the old one?

    python -m tests.f30.test_qsim_rebuild <reference tree at the commit before> [--maps bloodrun,lostworld] [--frames 2000]
        [--old data/game/qsim_kept_2026-12-12_before_save_load.dll] [--new data/game/qsim5.dll]

The reference tree's own code (the commit before, which knows neither call), its own test (tests/f30/test_cf_identical.py's child: 3.0d's
end playing itself through the checks' set-up, seeded, the name COUNTERFACTUALS off), each map's game twice in processes of their own
(below normal, no window): once with the old library, once with the new (QLBOT2_QSIM). Every frame: every input group, the actions, the
pay, the done flags, the info; every attribute of the game (its random streams with it) every tenth frame and on the last: all equal."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from tests.f30.test_cf_identical import compare, LEAVE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--maps", default="bloodrun,lostworld")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--old", default=None)
    ap.add_argument("--new", default=None)
    a = ap.parse_args()
    main_ = C.setup()
    data = os.environ["QLBOT2_DATA"]
    old = a.old or os.path.join(data, "qsim_kept_2026-12-12_before_save_load.dll")
    new = a.new or os.path.join(data, "qsim5.dll")
    print("reference tree:", a.ref, "\nold library:", old, "\nnew library:", new)
    work = tempfile.mkdtemp(prefix="qsim_rebuild_")
    for mp in a.maps.split(","):
        out = {}
        for name, lib in (("old", old), ("new", new)):
            out[name] = os.path.join(work, "{}_{}.json".format(mp, name))
            env = dict(os.environ, QLBOT2_QSIM=lib)
            p = subprocess.run([sys.executable, "-m", "tests.f30.test_cf_identical", a.ref, "--frames", str(a.frames), "--seed",
                                str(a.seed), "--child", a.ref, mp, "off", out[name]], cwd=a.ref, env=env, creationflags=C.child_flags(),
                               capture_output=True, text=True)
            if p.returncode != 0:
                print(p.stdout[-2000:], p.stderr[-4000:])
                C.check(False, "{} {}: the game ran".format(mp, name))
        if not all(os.path.isfile(x) for x in out.values()):
            continue
        R = {m: json.load(open(out[m])) for m in out}
        bad, only = compare(R["old"], R["new"], skip=LEAVE)
        n_attr = len(R["old"][-1]["state"])
        C.check(not bad and len(R["old"]) == len(R["new"]) == a.frames,
                "the new library against the old, {}, {} frames: every input group, action, pay, done flag, info and the game's {} "
                "attributes equal{}".format(mp, len(R["new"]), n_attr, "" if not bad else ": " + str(bad[:8])))
        print("      attributes only one game has:", only)
    C.finish()


if __name__ == "__main__":
    main()
