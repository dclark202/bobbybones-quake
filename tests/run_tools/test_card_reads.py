"""(rule 8) 3.0e's card has the section "What the monitoring session reads", and it reads what it says: every item names at least one
readout path or says "no number", and every path it names (each span in backticks in that section; braces expanded) holds a value in
the run's files: an update's path in the live run's newest update record (or, for a path a quiet update leaves out, another update
record of the run's own), a check's path ("summary. ...") in the real check data/runs/duel_gru_3_0e_accept2/checks/u247. Feeds the
decision: may the monitoring session read the card's items with readout.py --path alone, and say "cannot be read" only where the card
does? Seconds; reads only (the live run's files are opened for reading, shared).

    python -m pytest tests/run_tools/test_card_reads.py      (or: python -m tests.run_tools.test_card_reads)"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
import readout as R  # noqa: E402
import runfiles as RF  # noqa: E402

TITLE = "## What the monitoring session reads"
CHECK = os.path.join(ROOT, "data", "runs", "duel_gru_3_0e_accept2", "checks", "u247", "check.json")


def section(run="3.0e"):
    with open(os.path.join(RF.run_dir_docs(run), "CARD.md"), encoding="utf-8") as fh:
        text = fh.read()
    i = text.find(TITLE)
    assert i >= 0, "the card has no section " + TITLE
    j = text.find("\n## ", i + len(TITLE))
    return text[i:j if j >= 0 else len(text)]


def items(sec):
    """the section's list items, each with its continuation lines"""
    out = []
    for ln in sec.splitlines():
        if ln.startswith("- "):
            out.append(ln)
        elif out and ln.startswith("  ") and ln.strip():
            out[-1] += " " + ln.strip()
        elif not ln.strip() or ln.startswith("**"):
            continue
    return out


def paths_of(text):
    return re.findall(r"`([^`]+)`", text)


def test_every_item_names_a_path_or_says_no_number():
    its = items(section())
    assert len(its) >= 30
    bad = [it for it in its if not paths_of(it) and "no number" not in it.lower()]
    assert not bad, bad
    sec = section()
    for must in ("frag_share", "in_hand", "shots_a_minute", "hit_rate", "summary.win_rate", "d30e.no_lgpg_p", "d30e.vs_fixed_without",
                 "pull.floor", "target_rail_of_readings", "target_lightning_of_readings", "move_aim_rms", "trigger_off_the_point",
                 "shots_on_crossing", "rail.hit_rate"):
        assert must in sec, must


def test_every_path_named_holds_a_value():
    paths = []
    for p in paths_of(section()):
        for q in RF.expand(p):
            assert " " not in q.split(".")[0] and "=" not in q, "a backtick span in the section that is not a path: " + p
            paths.append(q)
    upd = [q for q in paths if not q.startswith("summary.")]
    chk = [q for q in paths if q.startswith("summary.")]
    assert upd and chk
    run_doc = RF.load_run("3.0e")
    folder = RF.run_folder(run_doc)
    mj, sj = os.path.join(folder, "metrics.jsonl"), os.path.join(folder, "start.json")
    if os.path.exists(mj) and os.path.exists(sj):
        with open(sj, encoding="utf-8") as fh:
            recs = R.read_records(mj, int(json.load(fh)["records"]))
        if recs:
            missing = [q for q in upd if RF.get_path(recs[-1], q) is RF.MISSING]
            still = [q for q in missing if all(RF.get_path(r, q) is RF.MISSING for r in recs)]
            assert not still, still
    if os.path.exists(CHECK):
        with open(CHECK, encoding="utf-8") as fh:
            doc = json.load(fh)
        still = [q for q in chk if RF.get_path(doc, q) is RF.MISSING]
        assert not still, still


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok   ", k)
    print("{} passed".format(n))
