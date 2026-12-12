"""(rule 8) tools/run/report.py prints for each event the text its name promises (a run made here, and the real 35-165 check of 3.0e's
pre-start); the structured alarms trip and do not trip as their words say; 3.0e's tools.toml parses and its paths name values the run
writes. Feeds the decision: may the monitoring session post report.py's text unchanged? Seconds, no games; reads only.

    python -m pytest tests/run_tools/test_report.py      (or: python -m tests.run_tools.test_report)"""
import contextlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
sys.path.insert(0, HERE)
import report as P  # noqa: E402
import runfiles as RF  # noqa: E402
import watch as W  # noqa: E402
from fake_run import Fake, T0  # noqa: E402

M = 60.0
ACCEPT2 = os.path.join(ROOT, "data", "runs", "duel_gru_3_0e_accept2")


def _report(f, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = P.main(["--run", "9.9t", "--root", f.root, "--state", f.state] + list(args), clock=f.clock, finder=f.finder)
    return rc, buf.getvalue()


def _fake_with_checks():
    f = Fake()
    for u in range(1, 21):
        f.rec(u, d30e={"x": {"a": 0.0, "b": 2.0 + u}})
    f.check(22, 70, 130, speed=(310.0, 300.0))
    return f


def test_start_opens_the_state_and_says_the_run():
    f = Fake()
    f.rec(1)
    rc, out = _report(f, "--event", "START")
    assert rc == 0 and out.startswith("**Watching 9.9t (duel_test): update 1 of 40")
    for must in ("Trainer: alive (python pid 4242", "What plays: p 0.5 to update 20, 0 by 30. At this update: p 0.5",
                 "Ends at 40 updates or at 2030-01-01 00:00", "the next at update 20 (checks/u22)", "Expected: early lows expected",
                 "Checks so far: none"):
        assert must in out, must
    st = W.load_state(f.state)
    assert st["start_done"] and [e["kind"] for e in st["events"]] == ["START"]
    ev, st = W.look(W.Run("9.9t", f.root), st, f.now, f.finder)
    assert ev is None                                              # the watch's first look does not say START again
    f.trainer = None
    rc, out = _report(f, "--event", "START")
    assert "**not running**" in out


def test_check_under_40_says_major_and_the_expect_line():
    f = _fake_with_checks()
    rc, out = _report(f, "--event", "CHECK")
    lines = out.splitlines()
    assert lines[0] == "**Check at update 20: 70-130 (35.0%) against control_x**"
    assert lines[1] == "**MAJOR: under 40%.**" and lines[2] == "Expected: early lows expected."
    assert "| bloodrun | 7-13 | 45% |" in out
    assert "| speed | 310 | 300 |" in out and "| hit_rates.lg | 0.36 | 0.43 |" in out
    assert "Since update 1: kl 0.01 to 0.01; d30e.x.a 0 to 0; d30e.x.b 3 to 22." in out
    assert "- (1) update 20: a check under 40%: summary.win_rate 0.35 < 0.4. **tripped**" in out
    assert "- (2) any update: a above 0: updates 1 to 20, the last 0. not tripped" in out
    assert "- (3) he as fast as the opponent or faster" in out and "**tripped**" in out.split("(3)")[1]
    assert "- (4) update 20: a plain line with no number: -. not machine-checked: plain words: no machine test" in out
    f.check(42, 120, 80)
    rc, out = _report(f, "--event", "CHECK", "--check", "u42")
    assert out.startswith("**Check at update 40: 120-80 (60.0%) against control_x**\n\n") and "MAJOR" not in out


def test_hour_is_one_line():
    f = _fake_with_checks()
    f.now = T0 + 3 * 60 * M
    rc, out = _report(f, "--event", "HOUR")
    assert out.count("\n") == 1
    assert out.startswith("`2026-12-12 01:00` update 20 of 40; 160 training minutes in this run; plays: p 0.5; last check: update 20: "
                          "70-130 (35.0%) vs control_x; kl 0.01; d30e.x.a 0; d30e.x.b 22.")


def test_alerts_quote_the_watchs_event():
    f = _fake_with_checks()
    run = W.Run("9.9t", f.root)
    st = W.new_state(run, T0, f.finder)
    st["start_done"] = True
    f.write("checks/watch.log", "12-11 23:00:00 FLAG check update 22 against control_x under 40%\n")
    f.trainer = None
    for _ in range(3):
        ev, st = W.look(run, st, f.now, f.finder)
    W.save_state(f.state, st)
    rc, out = _report(f, "--event", "TRAINER_GONE")
    assert out.startswith("**TRAINER_GONE** 2026-12-11 22:00, update 20 of 40: no python runs trainer30.py")
    assert out.rstrip().endswith(P.STANDING)
    rc, out = _report(f, "--event", "FLAG")
    assert out.startswith("**FLAG** ") and P.STANDING in out
    assert "\n```\nchecks/watch.log: 12-11 23:00:00 FLAG check update 22 against control_x under 40%\n```\n" in out
    rc, out = _report(f, "--event", "STALL")
    assert "no STALL event" in out


def test_morning_and_run_end_pages():
    f = _fake_with_checks()
    for u in range(21, 41):
        f.rec(u, d30e={"x": {"a": 0.0, "b": 2.0 + u}})
    f.check(42, 120, 80, speed=(290.0, 300.0))
    run = W.Run("9.9t", f.root)
    st = W.new_state(run, T0, f.finder)
    st["start_done"] = True
    st["events"].append(dict(kind="STALL", time=T0, update=12, text="no new update for 20 minutes", lines=[], check=None))
    W.save_state(f.state, st)
    f.now = T0 + 9 * 60 * M
    rc, out = _report(f, "--event", "MORNING")
    assert out.startswith("**Morning report 2026-12-12 07:00: 9.9t at update 40 of 40.**")
    assert "| 20 | 70-130 | 35.0% | 45.0% |" in out and "| 40 | 120-80 | 60.0% | 45.0% |" in out
    assert "| he.speed | 310 | 290 |" in out                       # his numbers across the checks
    assert "| d30e.x.b | 3 | 22 | 42 |" in out                       # the key numbers: first update, each check's, last
    assert "| STALL | 12 | no new update for 20 minutes | updates went on to 40; the next check update 20: 70-130 (35.0%) |" in out or \
           "| STALL | 12 | no new update for 20 minutes | updates went on to 40" in out
    assert "| 1 | update 20: a check under 40% | update 20 | summary.win_rate 0.35 < 0.4 | **tripped** |" in out
    assert "What to look at first:\n- (1) update 20: a check under 40%" in out
    f.trainer = None
    rc, out = _report(f, "--event", "RUN_END")
    assert out.startswith("**Run end: 9.9t at update 40 of 40") and "Now:" not in out


def test_structured_alarms_trip_and_do_not():
    a = dict(id=1, at=[20], path="summary.win_rate", of="check", op="<", value=0.4, text="t", why="")
    assert RF.judge(a, {"summary": {"win_rate": 0.35}})["verdict"] == "tripped"
    assert RF.judge(a, {"summary": {"win_rate": 0.45}})["verdict"] == "not tripped"
    assert RF.judge(a, {"summary": {}})["verdict"].startswith("cannot be read")
    b = dict(a, path="s.he.x", op="<=", value="s.opp.x")
    assert RF.judge(b, {"s": {"he": {"x": 0.4}, "opp": {"x": 0.5}}})["verdict"] == "tripped"
    assert RF.judge(b, {"s": {"he": {"x": 0.6}, "opp": {"x": 0.5}}})["verdict"] == "not tripped"
    assert RF.judge(b, {"s": {"he": {"x": 0.6}}})["verdict"].startswith("cannot be read")
    c = dict(a, op=None, why="no number in its words")
    j = RF.judge(c, {"summary": {"win_rate": 0.45}})
    assert j["verdict"] == "not machine-checked: no number in its words" and j["value"] == 0.45
    assert RF.at_of_text("update 20 or 40: x") == [20, 40] and RF.at_of_text("any update: x") == "any"
    assert RF.at_of_text("with rail in hand ...") == "any"
    try:
        RF.alarms({"monitor": {"alarm": [dict(at=[1], path="x", op="~", value=1, text="t")]}})
        raise AssertionError("an unknown op must be refused")
    except ValueError:
        pass


def test_the_real_35_165_check():
    """3.0e's pre-start check (W-129), read with 3.0e's own files"""
    if not os.path.exists(os.path.join(ACCEPT2, "checks", "u247", "check.json")):
        print("skipped: {} is not on this machine".format(ACCEPT2))
        return
    import tempfile
    st = os.path.join(tempfile.mkdtemp(prefix="report_test_"), "state.json")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.main(["--run", "3.0e", "--event", "CHECK", "--check", "u247", "--folder", ACCEPT2, "--state", st], finder=lambda r, h=None: None)
    out = buf.getvalue().splitlines()
    assert out[0] == "**Check at update 2: 35-165 (17.5%) against control_30d_end**"
    assert out[1] == "**MAJOR: under 40%.**"
    assert out[2].startswith("Expected: the pre-start check lost 35-165 to 3.0d's end (WORKLOG.csv W-129)")
    assert "| battleforged | 0-20 | 26% |" in out
    assert "| hit_rates.lg | 0.361 | 0.436 |" in out
    assert any(ln.startswith("- (11) any update: in the games without lightning his target 'lightning gun'") and ln.endswith("**tripped**")
               for ln in out)                                      # before change 19 his target was the absent lightning gun


def test_3_0e_tools_parse_and_name_what_the_run_writes():
    """3.0e's alarms parse; every update path ([readout] key, the alarms') names a value in the live run's newest own record; every
    check path in a check of 3.0e's build (the pre-start's u247: the live run has no check before update 20)"""
    tools = RF.load_tools("3.0e")
    al = RF.alarms(tools)
    assert len(al) == 11 and sum(1 for a in al if a["op"]) == 9
    run = W.Run("3.0e")
    v = P.View(run, {}, 0, finder=lambda r, h=None: None)
    upaths = R_cols(tools["readout"]["key"]) + [a["path"] for a in al if a["of"] == "update"]
    if v.own:
        for p in upaths:
            assert RF.get_path(v.own[-1], p) is not RF.MISSING, p
    else:
        print("skipped the update paths: the live run has no record of its own yet")
    cpaths = [a["path"] for a in al if a["of"] == "check"] + [a["value"] for a in al if a["of"] == "check" and isinstance(a["value"], str)]
    if v.done_checks:
        doc = v.done_checks[-1][1]
        where = "the live run's check"
    elif os.path.exists(os.path.join(ACCEPT2, "checks", "u247", "check.json")):
        doc = json.load(open(os.path.join(ACCEPT2, "checks", "u247", "check.json"), encoding="utf-8"))
        where = "the pre-start's check u247 (the live run's first check comes at update 20)"
    else:
        print("skipped the check paths: no check of 3.0e's build on this machine")
        return
    for p in cpaths:
        assert RF.get_path(doc, p) is not RF.MISSING, (p, where)


def R_cols(paths):
    return [q for p in paths for q in RF.expand(p)]


def test_append_note_adds_the_sessions_own_text_to_monitor_md():
    """(W-141) --append-note appends the session's reading from a file (or stdin) under a dated heading naming the event it reads, after
    what is there; an empty note is refused; it needs no run folder and reads nothing of the run"""
    f = Fake()
    mon = os.path.join(f.root, "docs", "runs", "9.9t", "MONITOR.md")
    note = os.path.join(f.root, "note.md")
    with open(note, "w", encoding="utf-8") as fh:
        fh.write("Reading against the card\n\n| item | now |\n|---|---|\n| rail | 1.2 |\n")
    rc, out = _report(f, "--append-note", note, "--event", "CHECK")
    assert rc == 0 and out.startswith("appended 5 lines to ")
    rc, out = _report(f, "--event", "HOUR", "--log")                       # the tool's own post goes on after it
    old_stdin = sys.stdin
    sys.stdin = io.StringIO("a second note\n")
    try:
        rc, out = _report(f, "--append-note", "-")
    finally:
        sys.stdin = old_stdin
    text = open(mon, encoding="utf-8").read()
    assert text.startswith("# 9.9t monitor log\n\n## 2026-12-11 22:00 CHECK (the monitoring session's reading against the card)\n\n"
                           "Reading against the card\n\n| item | now |\n|---|---|\n| rail | 1.2 |\n")
    assert text.index("CHECK (the monitoring") < text.index("HOUR (tools/run/report.py)") < text.index("NOTE (the monitoring")
    assert text.endswith("## 2026-12-11 22:00 NOTE (the monitoring session's reading against the card)\n\na second note\n")
    with open(note, "w", encoding="utf-8") as fh:
        fh.write("\n  \n")
    rc, out = _report(f, "--append-note", note)
    assert rc == 1 and out.startswith("NOT APPENDED") and open(mon, encoding="utf-8").read() == text


if __name__ == "__main__":
    n = 0
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok   ", k)
    print("{} passed".format(n))
