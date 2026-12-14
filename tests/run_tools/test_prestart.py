"""(rule 8) tools/run/prestart.py's pure parts do what their names say. Feeds the decision: may prestart.py touch a run's own file (the
dry run's stop time) and make the two-update test's file without changing anything else, and does it refuse beside a running run?
Seconds, no game, nothing started.

    python -m pytest tests/run_tools/test_prestart.py      (or: python -m tests.run_tools.test_prestart)"""
import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
import prestart as P  # noqa: E402
import runfiles as RF  # noqa: E402

RUN_3_0E = os.path.join(ROOT, "docs", "runs", "3.0e", "run.toml")
SAMPLE = (b"# a comment naming until = \"x\"\r\n[run]\r\nname = \"duel_x\"                  # the folder\r\nstart = \"data/runs/s\"\r\n"
          b"updates = 120                     # the length ...\r\nuntil = \"2026-12-12 10:28\"        # ... or this time\r\n\r\n"
          b"[checks]\r\ncontrol = \"c.pt\"\r\nlabel = \"ctl\"\r\n\r\n[[schedule]]\r\nname = \"no_lgpg_p\"\r\nfrom_update = 60\r\n")


def test_set_value_keeps_every_other_byte():
    out = P.set_value(SAMPLE, "run", "until", '"2026-12-11 23:03"')
    assert out == SAMPLE.replace(b'"2026-12-12 10:28"', b'"2026-12-11 23:03"')
    assert b"\r\n" in out and b"\n" not in out.replace(b"\r\n", b"")      # line ends kept
    assert not out.startswith(b"\xef\xbb\xbf")                             # no byte-order mark
    back = P.set_value(out, "run", "until", '"2026-12-12 10:28"')
    assert back == SAMPLE                                                  # put back: the same bytes


def test_set_value_only_in_its_table():
    out = P.set_value(SAMPLE, "run", "name", '"duel_y"')
    assert out.count(b'"duel_y"') == 1 and b'name = "no_lgpg_p"' in out    # the schedule's name untouched
    try:
        P.set_value(SAMPLE, "run", "label", '"z"')                         # label is [checks]', not [run]'s
        assert False, "a key outside the table was changed"
    except ValueError:
        pass


def test_on_the_real_run_file():
    data = open(RUN_3_0E, "rb").read()
    out = P.set_value(data, "run", "until", '"2030-01-01 00:00"')
    assert len(out) == len(data) and sum(a != b for a, b in zip(out, data)) <= 16
    assert P.set_value(out, "run", "until", '"{}"'.format(RF.load_run("3.0e")["run"]["until"])) == data


def test_accept_file_and_its_name():
    now = datetime.datetime(2026, 12, 11, 15, 7)
    stamp, until = P.stamp_of(now), P.until_of(now)
    assert stamp == "20261211_1507" and until == "2026-12-11 18:07"
    assert P.test_name("duel_gru_3_0e", stamp) == "duel_gru_3_0e_accept_20261211_1507"
    out = P.accept_file(SAMPLE, "3.0x", "duel_x", stamp, until)
    head, rest = out.split(b"\r\n", 1)
    assert head.startswith(b"# (tools/run/prestart.py, 20261211_1507)")
    expect = SAMPLE.replace(b'"duel_x"', b'"duel_x_accept_20261211_1507"').replace(b"updates = 120", b"updates = 2") \
        .replace(b'"2026-12-12 10:28"', b'"2026-12-11 18:07"')
    assert rest == expect
    import tomllib
    d = tomllib.loads(out.decode())
    assert d["run"] == {"name": "duel_x_accept_20261211_1507", "start": "data/runs/s", "updates": 2, "until": "2026-12-11 18:07"}


def test_busy_refuses_beside_a_run():
    procs = [(1, r"C:\py\python.exe C:\q\teacher\train\trainer30.py C:\q\docs\runs\3.0e\run.toml"),
             (2, r"C:\py\pythonw.exe -m checks.trainer_entry C:\q\data\runs\duel_x C:\q\data\runs\duel_x\checks\u20\he.pt 20"),
             (3, r"notepad.exe C:\q\docs\runs\3.0e\pre_start\20261211_1507\accept_run.toml"),
             (4, r"C:\py\python.exe tools\run\readout.py --run 3.0e"),
             (5, r"C:\py\pythonw.exe tools\run\reaper.py C:\q\data\runs\duel_x --trainer-pid 1"),
             (6, ""), (7, r"C:\py\python.exe tools\run\prestart.py --run 3.0e")]
    assert [p for p, _ in P.busy(procs)] == [1, 2, 3]
    assert [p for p, _ in P.busy(procs, me=1)] == [2, 3]
    own = ("duel_x", r"C:\q\docs\runs\3.0e\pre_start\20261211_1507\accept_run.toml")
    assert [p for p, _ in P.busy(procs, own=own)] == [1]                  # its own test's processes are not a refusal


def test_trainer_state():
    assert P.trainer_state("update 1 done: run-update 0\nupdate=1 kl=0.01\n") == (None, "")
    assert P.trainer_state("update 1 done: run-update 0\nupdate 2 done: run-update 1, x\n")[0] == "done"
    assert P.trainer_state("update 12 done: run-update 11\n")[0] is None                 # 12 is not 2
    assert P.trainer_state("Traceback (most recent call last):\n")[0] == "fault"
    assert P.trainer_state("x\nMemoryError: out\n") == ("fault", "MemoryError: out")
    assert P.trainer_state("REFUSED: the start\n")[0] == "fault"


def test_names_folder_and_trees():
    pat = P.names_folder("duel_gru_3_0e_accept_20261211_1507")
    assert pat.search(r"c:\q\data\runs\duel_gru_3_0e_accept_20261211_1507\checks".lower())
    assert not P.names_folder("duel_gru_3_0e").search(r"c:\q\data\runs\duel_gru_3_0e_accept_20261211_1507\checks")
    assert P.tree_commits(["{tree:4f91e25d}", "x", "a{tree:ecf83351}"]) == ["4f91e25d", "ecf83351"]
    assert P.fill_trees(["{tree:4f91e25d}", "d"], {"4f91e25d": r"C:\t"}) == [r"C:\t", "d"]


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok   ", k)
    print("{} passed".format(n))


def test_runs_file_on_both_systems():
    """(3.0g G4) the test's trainer is found by its run file's path in its command line on Linux as on Windows"""
    lin = "/home/u/q/docs/runs/3.0g/pre_start/20261213_2131/accept_run.toml"
    assert P.runs_file("/home/u/q/.venv/bin/python /home/u/q/teacher/train/trainer30.py " + lin, lin)
    win = r"C:\Users\u\q\docs\runs\3.0g\pre_start\20261213_2131\accept_run.toml"
    assert P.runs_file(r"C:\py\python.exe C:\Users\u\q\teacher\train\trainer30.py " + win, win)
    assert not P.runs_file("/home/u/q/.venv/bin/python -m checks.trainer_entry " + lin, lin)
    assert not P.runs_file("/home/u/q/.venv/bin/python /home/u/q/teacher/train/trainer30.py /other/run.toml", lin)
