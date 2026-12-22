"""The machine's cores in a run (the owner, 11-02 and 12-21): the trainer the 8 fast ones, the checks 8 of the others, the last 4 always free
for the owner. A check started by a trainer held to cores 0 to 7 holds itself, and every game process it starts, to cores 8 to 15, and never
plays more games at once than it has cores, whatever procs its run asks for.

    python -m tests.run_tools.test_check_cores"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    import psutil
    from checks import trainer_entry as TE
    fails = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            fails.append(what)
    if psutil.cpu_count(logical=True) != 20:
        print("not run: this machine has not the 20 cores of the owner's")
        return 0
    me = psutil.Process()
    before = me.cpu_affinity()
    one = TE._one
    try:
        for asked, plays in ((12, 8), (4, 4), (None, 8)):
            d = tempfile.mkdtemp(prefix="check_cores_")
            os.makedirs(os.path.join(d, "checks", "queue"))
            with open(os.path.join(d, "checks.json"), "w") as fh:
                json.dump(dict(control="c.pt", **({} if asked is None else {"procs": asked})), fh)
            got = {}

            def stub(R, cfg, *a):
                got.update(procs=cfg["procs"], cores=sorted(me.cpu_affinity()))
            TE._one = stub
            me.cpu_affinity(list(range(8)))                  # (the trainer's: trainer_cpu_mask FF)
            TE._run(d, os.path.join(d, "checks", "u1", "he.pt"), 1)
            check(got == dict(procs=plays, cores=list(range(8, 16))), "procs {}: {}".format(asked, got))
    finally:
        TE._one = one
        me.cpu_affinity(before)
    print("{} failed".format(len(fails)) if fails else "all passed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
