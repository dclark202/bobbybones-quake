"""(rule 8) tools/run/watch.py says each event its name promises, once, in its order: a run made here with a clock and a trainer the
test sets; a watch killed while it waits and started again says nothing twice and misses nothing; a line still being written is not
read. Feeds the decision: may the monitoring skill wait on watch.py alone and post what report.py prints? Seconds, no games.

    python -m pytest tests/run_tools/test_watch.py      (or: python -m tests.run_tools.test_watch)"""
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
sys.path.insert(0, HERE)
import watch as W  # noqa: E402
from fake_run import Fake, T0  # noqa: E402

M = 60.0


def _run(f):
    return W.Run("9.9t", f.root)


def _looks(f, st, n=12):
    """the events of successive looks at the same clock, until none is due"""
    run, out = _run(f), []
    for _ in range(n):
        ev, st = W.look(run, st, f.now, f.finder)
        if ev is None:
            break
        out.append(ev["kind"])
    return out, st


def _main(f, *args, sleep=None):
    buf = io.StringIO()
    argv = ["--run", "9.9t", "--root", f.root, "--state", f.state] + list(args)
    with contextlib.redirect_stdout(buf):
        rc = W.main(argv, clock=f.clock, finder=f.finder, sleep=sleep or (lambda s: None))
    return rc, buf.getvalue()


def test_start_once_then_quiet():
    f = Fake()
    st = W.new_state(_run(f), f.now, f.finder)
    kinds, st = _looks(f, st)
    assert kinds == ["START"]
    assert _looks(f, st)[0] == []


def test_every_event_once_in_its_order():
    f = Fake()
    st = W.new_state(_run(f), f.now, f.finder)
    st["start_done"] = True
    f.now = T0 + 5 * M
    f.rec(1, kl=float("nan"))                                    # NAN
    f.rec(2, d30e={"x": {"a": 0.5, "b": 2.0}})                   # ALARM (any update: a above 0)
    f.write("trainer.log", "Traceback (most recent call last):\nRuntimeError: boom\n", "a")      # TRACEBACK
    f.write("trainer.log", "MAJOR PROBLEM: the lever is not finite on 3 seats\n", "a")           # FLAG (trainer.log)
    os.makedirs(f.p("checks"), exist_ok=True)
    f.write("checks/watch.log", "12-11 23:00:00 FLAG check update 22 against control_x under 40%: record 70-130 (35.0%)\n")
    f.check(22, 70, 130)                                         # CHECK
    f.trainer = None                                             # TRAINER_GONE (2 of 40 updates)
    kinds, st = _looks(f, st)
    assert kinds == ["TRAINER_GONE", "TRACEBACK", "NAN", "ALARM", "FLAG", "CHECK"], kinds
    evs = {e["kind"]: e for e in st["events"]}
    assert any("RuntimeError: boom" in ln for ln in evs["TRACEBACK"]["lines"])
    assert "update 1: kl nan" in evs["NAN"]["lines"][0]
    assert len(evs["FLAG"]["lines"]) == 2 and evs["CHECK"]["check"] == "u22"
    assert "alarm 2" in evs["ALARM"]["lines"][0]
    f.rec(3, d30e={"x": {"a": 0.7, "b": 2.0}})                   # the same "any" alarm again: said once
    assert _looks(f, st)[0] == []



def test_a_raised_mark_fires_again_once():
    """(W-223) an alarm the session judged known and raised in tools.toml fires again when its new mark is crossed, once"""
    f = Fake()
    st = W.new_state(_run(f), f.now, f.finder)
    st["start_done"] = True
    f.rec(1, d30e={"x": {"a": 0.5, "b": 2.0}})                   # alarm 2 (a above 0) fires
    kinds, st = _looks(f, st)
    assert kinds == ["ALARM"]
    tp = os.path.join(f.root, "docs", "runs", "9.9t", "tools.toml")
    with open(tp, encoding="utf-8") as fh:
        t = fh.read()
    with open(tp, "w", encoding="utf-8") as fh:                  # the session raises its mark 0 -> 0.6
        fh.write(t.replace('path = "d30e.x.a"\nop = ">"\nvalue = 0\n', 'path = "d30e.x.a"\nop = ">"\nvalue = 0.6\n'))
    f.rec(2, d30e={"x": {"a": 0.55, "b": 2.0}})                  # under the new mark: quiet
    kinds, st = _looks(f, st)
    assert kinds == []
    f.rec(3, d30e={"x": {"a": 0.7, "b": 2.0}})                   # over it: fires again
    kinds, st = _looks(f, st)
    assert kinds == ["ALARM"] and "update 3: alarm 2" in st["events"][-1]["lines"][0]
    f.rec(4, d30e={"x": {"a": 0.8, "b": 2.0}})                   # and once
    assert _looks(f, st)[0] == []

def test_learner_error_over_1e3_is_nan_event():
    f = Fake()
    st = W.new_state(_run(f), f.now, f.finder)
    st["start_done"] = True
    f.rec(1, d30={"played_vs_learner_logp": {"mean_err": 0.002}})
    kinds, st = _looks(f, st)
    assert kinds == ["NAN"] and "mean_err 0.002" in st["events"][-1]["lines"][0]


def test_half_written_line_is_not_read():
    f = Fake()
    st = W.new_state(_run(f), f.now, f.finder)
    st["start_done"] = True
    f.write("metrics.jsonl", '{"update": 1, "run_update": 0, "kl": NaN', "a")
    assert _looks(f, st)[0] == []
    f.write("metrics.jsonl", ', "minutes": 108.0}\n', "a")
    kinds, st = _looks(f, st)
    assert kinds == ["NAN"]
    f.write("trainer.log", "Traceb", "a")
    assert _looks(f, st)[0] == []
    f.write("trainer.log", "ack (most recent call last):\n", "a")
    assert _looks(f, st)[0] == ["TRACEBACK"]


def test_killed_and_called_again_says_nothing_twice():
    f = Fake()
    rc, out = _main(f, "--once")
    assert rc == 0 and out.startswith("EVENT START")
    rc, out = _main(f, "--once")
    assert out.startswith("NOTHING DUE")

    def killed(s):
        raise KeyboardInterrupt                                   # the harness cuts the watch off while it waits
    try:
        _main(f, sleep=killed)
    except KeyboardInterrupt:
        pass
    f.write("checks/watch.log", "12-11 23:00:00 FLAG something\n")
    rc, out = _main(f)
    assert rc == 0 and out.startswith("EVENT FLAG") and "report: python tools/run/report.py --run 9.9t --event FLAG" in out
    rc, out = _main(f, "--once")
    assert out.startswith("NOTHING DUE")
    f.check(22, 120, 80)
    rc, out = _main(f)
    assert out.startswith("EVENT CHECK u22") and "--check u22" in out
    rc, out = _main(f, "--once")
    assert out.startswith("NOTHING DUE")
    rc, out = _main(f, "--once", "--reset")                       # --reset starts over: START again, the old check counted as seen
    assert out.startswith("EVENT START")


def test_hour_and_morning_by_the_clock():
    f = Fake()
    alive = lambda run, hint=None: (4242, f.now)                  # noqa: E731  (a trainer that just did an update: no stall)
    run = _run(f)
    st = W.new_state(run, T0, alive)
    st["start_done"] = True
    seen = []
    for minutes in (59, 60, 61, 119, 120):
        f.now = T0 + minutes * M
        ev, st = W.look(run, st, f.now, alive)
        seen.append((minutes, ev and ev["kind"]))
    assert seen == [(59, None), (60, "HOUR"), (61, None), (119, None), (120, "HOUR")], seen
    f.now = T0 + 9 * 60 * M + 30                                  # 07:00:30 the next morning
    ev, st = W.look(run, st, f.now, alive)
    assert ev["kind"] == "MORNING"
    ev, st = W.look(run, st, f.now, alive)
    assert ev["kind"] == "HOUR"
    f.now += 30 * M
    ev, st = W.look(run, st, f.now, alive)
    assert ev is None                                             # one morning a day
    f.now += 24 * 60 * M
    ev, st = W.look(run, st, f.now, alive)
    assert ev["kind"] == "MORNING"


def test_no_morning_for_a_run_started_after_it():
    f = Fake()
    os.utime(f.p("start.json"), (T0 + 9 * 60 * M + 60, T0 + 9 * 60 * M + 60))    # started 07:01
    alive = lambda run, hint=None: (4242, f.now)                  # noqa: E731
    run = _run(f)
    st = W.new_state(run, T0, alive)
    st["start_done"], st["hour_last"] = True, T0 + 10 * 60 * M
    ev, st = W.look(run, st, T0 + 9 * 60 * M + 120, alive)
    assert ev is None


def test_stall_repeats_every_20_minutes():
    f = Fake()
    f.trainer = (4242, T0 - 30 * M)
    run = _run(f)
    f.rec(1, at=T0)
    st = W.new_state(run, T0, f.finder)
    st["start_done"], st["hour_last"] = True, T0 + 1000 * M
    got = []
    for minutes in (19, 20, 21, 39, 40, 41):
        ev, st = W.look(run, st, T0 + minutes * M, f.finder)
        got.append((minutes, ev and ev["kind"]))
    assert got == [(19, None), (20, "STALL"), (21, None), (39, None), (40, "STALL"), (41, None)], got
    f.rec(2, at=T0 + 45 * M)                                       # an update came: the count starts over
    got = []
    for minutes in (50, 64, 65):
        ev, st = W.look(run, st, T0 + minutes * M, f.finder)
        got.append((minutes, ev and ev["kind"]))
    assert got == [(50, None), (64, None), (65, "STALL")], got


def test_run_end_waits_for_the_end_check():
    f = Fake()
    run = _run(f)
    st = W.new_state(run, T0, f.finder)
    st["start_done"], st["hour_last"] = True, T0 + 1000 * M
    for u in range(1, 41):
        f.rec(u, at=T0)
    f.trainer = None                                               # exited after its 40 updates: not "gone"
    f.write("watch/reaper.log", "12-11 21:50:13 watching trainer 4242 ; helpers [] ; finishing [] ; end grace 150.0 min\n"
            "12-11 22:00:00 the trainer exited\n")
    ev, st = W.look(run, st, T0 + 10 * M, f.finder)
    assert ev is None                                              # the end check has no result yet
    f.check(42, 150, 50)
    kinds, st = [], st
    for _ in range(3):
        ev, st = W.look(run, st, T0 + 60 * M, f.finder)
        kinds.append(ev and ev["kind"])
    assert kinds == ["CHECK", "RUN_END", None], kinds
    assert "the end check (checks/u42) has its result" in st["events"][-1]["text"]


def test_run_end_after_the_grace_without_a_result():
    f = Fake()
    run = _run(f)
    st = W.new_state(run, T0, f.finder)
    st["start_done"], st["hour_last"] = True, T0 + 1000 * M
    for u in range(1, 41):
        f.rec(u, at=T0)
    f.trainer = None
    ev, st = W.look(run, st, T0 + 149 * M, f.finder)               # no reaper log: from the first look that saw it gone
    assert ev is None
    ev, st = W.look(run, st, T0 + 300 * M, f.finder)
    assert ev["kind"] == "RUN_END" and "no result 150 minutes after" in ev["text"]


def test_a_run_that_ends_short():
    f = Fake()
    run = _run(f)
    st = W.new_state(run, T0, f.finder)
    st["start_done"], st["hour_last"] = True, T0 + 1000 * M
    f.rec(1, at=T0)
    f.trainer = None
    ev, st = W.look(run, st, T0 + M, f.finder)
    assert ev["kind"] == "TRAINER_GONE"
    ev, st = W.look(run, st, T0 + 2 * M, f.finder)
    assert ev is None                                              # the reaper has not finished
    f.write("watch/reaper.log", "12-11 21:50:13 watching trainer 4242 ; end grace 150.0 min\n12-11 22:01:00 the trainer exited\n"
            "12-11 22:01:02 done: nothing of the run is left\n")
    ev, st = W.look(run, st, T0 + 3 * M, f.finder)
    assert ev["kind"] == "RUN_END" and "ended short, at 1 of 40" in ev["text"]


def test_after_run_end_the_watch_says_so():
    f = Fake()
    st = W.new_state(_run(f), f.now, f.finder)
    st["run_end_done"] = True
    W.save_state(f.state, st)
    rc, out = _main(f)
    assert rc == 3 and out.startswith("RUN ENDED")


def test_never_started_exits_2():
    f = Fake()
    os.rename(f.folder, f.folder + "_moved")
    rc, out = _main(f, "--once")
    assert rc == 2 and "never started" in out


def test_state_file_does_not_name_the_run_folder():
    """the run's reaper stops every process whose command line names the run folder: the state file is named by the docs run"""
    f = Fake()
    p = _run(f).default_state()
    assert p.endswith(os.path.join("data", "runs", "_watch", "9.9t.json")) and "duel_test" not in p


if __name__ == "__main__":
    n = 0
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok   ", k)
    print("{} passed".format(n))
