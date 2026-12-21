"""tools/sync/worklog.py takes the next id, keeps the file's line ends and refuses a row that breaks the rules (a temporary file; no game code).

    python -m pytest tests/sync/test_worklog.py"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "sync"))
import worklog as WL  # noqa: E402

RULES = dict(rules_from=1, most_characters=300, kinds=["decision", "sync"], status=["open", "done"], open_days=10)
HEAD = "id,date,kind,title,question,what was done,result,produced,decided / next,status\r\n"


def book(tmp_path):
    p = tmp_path / "WORKLOG.csv"
    p.write_bytes((HEAD + "W-7,2026-12-20,sync,a,,,,,,done\r\n").encode())
    return str(p)


def test_the_next_id_is_taken_and_the_line_ends_kept(tmp_path):
    p = book(tmp_path)
    assert WL.add(p, RULES, dict(kind="decision", title="b", status="open")) == "W-8"
    assert WL.add(p, RULES, dict(kind="sync", title="c", status="done")) == "W-9"
    raw = open(p, "rb").read()
    assert raw.count(b"\r\n") == 4 and b"\n" not in raw.replace(b"\r\n", b"")
    assert not os.path.exists(p + ".lock")


def test_a_row_that_breaks_the_rules_is_refused_and_nothing_written(tmp_path):
    p = book(tmp_path)
    before = open(p, "rb").read()
    with pytest.raises(WL.Refused, match="kind"):
        WL.add(p, RULES, dict(kind="tool", title="b", status="open"))
    with pytest.raises(WL.Refused, match="characters"):
        WL.add(p, RULES, dict(kind="sync", title="x" * 400, status="open"))
    with pytest.raises(WL.Refused, match="status"):
        WL.change(p, RULES, "W-7", dict(status="finished"))
    assert open(p, "rb").read() == before and not os.path.exists(p + ".lock")


def test_set_changes_only_the_named_fields(tmp_path):
    p = book(tmp_path)
    WL.change(p, RULES, "W-7", dict(status="open", result="r"))
    rows, _ = WL.read(p)
    assert rows[1] == ["W-7", "2026-12-20", "sync", "a", "", "", "r", "", "", "open"]


def test_a_held_lock_makes_the_writer_wait_and_then_refuse(tmp_path):
    p = book(tmp_path)
    open(p + ".lock", "w").close()
    lk = WL.Lock(p, wait=0.3, stale=60)
    with pytest.raises(WL.Refused, match="another session"):
        lk.__enter__()
    os.utime(p + ".lock", (0, 0))                            # (a dead writer's lock: taken over)
    assert WL.add(p, RULES, dict(kind="sync", title="b", status="done")) == "W-8"
