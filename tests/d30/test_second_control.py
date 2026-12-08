"""(3.0d card "Checks", W-059 stage 2c) The second control every fourth check (checks/trainer_entry.py). Feeds the decision: does the run's
check play 2.2e's end on checks 4, 8, ... and on no other, counting checks the way a run makes them (the queue, which outlives a restart)?

    python -m tests.d30.test_second_control

A dry sequence: checks 1 to 8 queued at updates 20, 40, ..., 160 in a queue folder of the scratch space, each one's number read as the entry
reads it and whether it plays the second control; checks.json without control2 or every2 plays it never. Nothing is played."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def main():
    C.setup()
    from checks import trainer_entry as TE
    cfg = dict(control="c1.pt", label="control_30c_end", control2="c2.pt", label2="control_22e", every2=4)
    q = tempfile.mkdtemp(prefix="w059_queue_")
    rows = []
    for k in range(1, 9):
        u = 20 * k
        open(os.path.join(q, "u{:08d}.wait".format(u)), "w").close()
        n = TE.check_index(q, u)
        rows.append((k, u, n, TE.second_due(cfg, n)))
        print("check {} (update {}): number {} -> {}".format(k, u, n, "control_30c_end and control_22e" if rows[-1][3] else "control_30c_end"))
    C.check([r[2] for r in rows] == list(range(1, 9)), "the queue numbers the checks 1 to 8")
    C.check([r[0] for r in rows if r[3]] == [4, 8], "the second control plays on checks 4 and 8 only")
    C.check(not any(TE.second_due(dict(cfg, control2=None), k) for k in range(1, 9)), "no control2: never")
    C.check(not any(TE.second_due(dict(cfg, every2=0), k) for k in range(1, 9)), "every2 0 or absent: never")
    C.check(TE.check_index(q, 60) == 3, "a check's number counts only the checks queued at its update or before (update 60: 3)")
    C.finish()


if __name__ == "__main__":
    main()
