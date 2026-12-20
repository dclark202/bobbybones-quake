"""(rule 8) tools/widget/status.py says each state its name promises (training, stalled, stopped, failed, finished), the time left from the
pace, and the alarm line; a run made here with a clock and a trainer the test sets. Feeds the decision: may the owner trust the desktop
widget's state? Seconds, no games.

    python -m pytest tests/run_tools/test_widget.py      (or: python -m tests.run_tools.test_widget)"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "widget"))
sys.path.insert(0, HERE)
import status as S  # noqa: E402
import watch as W  # noqa: E402
from fake_run import Fake, T0  # noqa: E402

M = 60.0


def _fake(n=10):
    """a run with n updates of 8 minutes done, the last at the clock"""
    f = Fake()
    for u in range(3, n + 1):
        f.rec(u)
    return f


def _status(f, now=None):
    run, tr = S.pick("9.9t", f.root, f.finder)
    return S.status(run, tr, now or f.now)


def test_training_and_the_time_left():
    d = _status(_fake())
    assert (d["state"], d["update"], d["updates"]) == ("training", 10, 40)
    assert d["left"] == "About 4 h left" and d["when"] == "Done about Sat Dec 12, 2 AM", d        # 30 updates of 8 minutes from 22:00
    assert d["elapsed"] == "64 min" and d["alarm"] is None and d["checks"] == []


def test_stalled_only_after_thirty_minutes():
    f = _fake()
    assert _status(f, f.now + 29 * M)["state"] == "training"
    d = _status(f, f.now + 34 * M)
    assert (d["state"], d["when"]) == ("stalled", "No update for 34 min")


def test_gone_is_failed_unless_the_stop_script_was_used():
    f = _fake()
    f.trainer = None
    assert _status(f, f.now + M)["state"] == "failed"
    d = os.path.join(f.root, "data", "runs", "_watch")
    os.makedirs(d, exist_ok=True)
    mark = os.path.join(d, "9.9t.stopped")
    open(mark, "w").close()
    os.utime(mark, (T0 + 30, T0 + 30))
    assert _status(f, f.now + M)["state"] == "stopped"
    f.now += 60 * M                                   # resumed, trained on, then died: the old mark does not count
    f.rec(11)
    assert _status(f, f.now + M)["state"] == "failed"


def test_the_stop_script_leaves_the_mark_status_reads():
    with open(os.path.join(ROOT, "tools", "train30_stop.sh")) as fh:
        assert "data/runs/_watch/$RUN.stopped" in fh.read()


def test_finished_at_its_updates():
    f = _fake(40)
    f.trainer = None
    d = _status(f, f.now + M)
    assert (d["state"], d["left"]) == ("finished", "Complete")


def test_alarms():
    f = _fake(20)
    f.check(22, 30, 70)                               # the run's update 20 (two records before it): under the 40% its alarm names
    d = _status(f)
    assert d["alarm"] == "Win rate under 40% at update 20" and d["checks"][-1]["update"] == 20
    os.utime(os.path.join(f.folder, "checks", "u22", "check.json"), (f.now - 150 * M,) * 2)
    assert _status(f)["checks"][-1]["when"].endswith(", 2 h ago")   # the check's time, so that an old one is told from a new one
    f = _fake()
    f.rec(11, d30e={"x": {"a": 0.5, "b": 2.0}})       # an update's alarm
    assert "x.a is 0.5, over 0, at update 11" in _status(f)["alarm"]
    for u in range(12, 22):
        f.rec(u)
    assert _status(f)["alarm"] is None                # ten updates later it has gone
    f.write("trainer.log", "Traceback (most recent call last):\n", "a")
    assert _status(f)["alarm"] == "The trainer's log holds an error"


def test_a_new_run_is_shown_before_its_first_update():
    f = _fake()
    for k in range(4):                                # its records are the start save's, older than every other run's
        d, g = os.path.join(f.root, "docs", "runs", "n%d" % k), os.path.join(f.root, "data", "runs", "new_%d" % k)
        shutil.copytree(os.path.join(f.root, "docs", "runs", "9.9t"), d)
        shutil.copytree(f.folder, g)
        with open(os.path.join(d, "run.toml")) as fh:
            text = fh.read().replace("duel_test", "new_%d" % k)
        with open(os.path.join(d, "run.toml"), "w") as fh:
            fh.write(text)
        os.utime(os.path.join(g, "metrics.jsonl"), (T0 - 9e5, T0 - 9e5) if k == 0 else (T0 - k, T0 - k))
        os.utime(os.path.join(g, "start.json"), (T0 + 60, T0 + 60) if k == 0 else (T0 - 9e5, T0 - 9e5))
    run, tr = S.pick(None, f.root, lambda r: (1, T0 + 60) if r.run == "n0" else None)
    assert run.run == "n0" and tr


def test_nothing_is_written():
    f = _fake()
    before = sorted((p, os.path.getmtime(os.path.join(p, x)), x) for p, _, xs in os.walk(f.root) for x in xs)
    _status(f)
    assert before == sorted((p, os.path.getmtime(os.path.join(p, x)), x) for p, _, xs in os.walk(f.root) for x in xs)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
