"""(rule 8) tools/run/monitor_prompt.py fills every placeholder of docs/runs/MONITOR_PROMPT.md from the run's files and refuses when one
is left; the prompt asks for the chat reports the owner named (12-11, WORKLOG.csv W-137: every check at once with the win rate, flags,
the hourly line, the morning report). Feeds the decision: may the owner paste the printed prompt as it is? Seconds; reads only.

    python -m pytest tests/run_tools/test_monitor_prompt.py      (or: python -m tests.run_tools.test_monitor_prompt)"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
import monitor_prompt as M  # noqa: E402


def test_template_names_the_reports():
    t = M.template_text()
    for must in ("IN THIS CHAT", "MAJOR: check under 40%", "<<HOURLY>>", "<<MORNING>>", "<<WRONG_IF>>", "<<READOUT>> --key",
                 "<<READOUT>> --checks", "never stop", "never a tight poll"):
        assert must in t, must


def test_fill_and_refusal():
    text, left = M.fill("a <<RUN>> b <<START>> c <<RUN>>", {"RUN": "3.0x", "START": None})
    assert text == "a 3.0x b <<START>> c 3.0x" and left == ["START"]


def test_start_row_and_time():
    rows = [{"id": "W-1", "kind": "run", "title": "3.0e: started", "date": "2026-12-11"},
            {"id": "W-2", "kind": "run", "title": "3.0e_accept: started", "date": "2026-12-11"},
            {"id": "W-3", "kind": "build", "title": "3.0e: started", "date": "2026-12-11"}]
    assert M.start_row(rows, "3.0e") == ("W-1", "2026-12-11")
    assert M.start_row(rows, "3.0f") is None
    log = "12-11 19:28:41 3.0c's trainer, run 3.0e: START\n12-11 19:28:45 trainer started: cmd 1 (hidden)\n"
    assert M.start_time(log) == "12-11 19:28:45"
    assert "no_lgpg_p 0.5 held to run-update 60, then to 0.0 by run-update 80" in M.clock_from(
        [dict(name="no_lgpg_p", from_value=0.5, to_value=0.0, from_update=60, to_update=80)])


def test_3_0e_prompt_is_whole():
    v = M.values_for("3.0e")
    text, left = M.fill(M.template_text(), v)
    assert not left, left
    assert v["START_ROW"] == "W-134" and v["START"] == "2026-12-11 19:28:45" and v["MORNING"] == "07:00" and v["HOURLY"] == 60
    assert "200 games every 20 updates" in text and "python tools/run/readout.py --run 3.0e --key" in text
    assert not re.search(r"<<[A-Z_]+>>", text)


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok   ", k)
    print("{} passed".format(n))
