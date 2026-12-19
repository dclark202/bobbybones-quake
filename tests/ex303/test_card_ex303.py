"""(ex_3.0_3; docs/runs/README.md "The card's section for the monitoring session"; CLAUDE.md rule 8) Every number the card's section "What the
monitoring session reads" and the run's tools file (docs/runs/ex_3.0_3/tools.toml: its readouts and its alarms) name is there to read.
Feeds the decision: may a monitoring session read ex_3.0_3 with these files alone?

    python -m tests.ex303.test_card_ex303 [--folder data/runs/<a run of ex_3.0_3's trainer with a finished check>]

1. Every item of the section names at least one readout path or says "no number"; every span in backticks in it is a path.
2. Every path of the section, of [readout] and of the alarms (braces expanded) holds a value in an update record the folder's own updates
   wrote, or, starting "summary.", in its newest finished check. A path only a seldom event fills (no such frame in the folder's updates) is
   named as such: its parent must be there.
Default folder: the newest pre-start test's (data/runs/duel_gru_ex_3_0_3_accept_*)."""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
from tests.d30 import common as C  # noqa: E402

TITLE = "## What the monitoring session reads"


def main():
    import readout as R
    import runfiles as RF
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=None)
    o = ap.parse_args()
    runs = os.path.join(C.main_checkout(), "data", "runs")
    folder = o.folder or sorted(glob.glob(os.path.join(runs, "duel_gru_ex_3_0_3_accept_*")))[-1]
    with open(os.path.join(ROOT, "docs", "exploiters", "ex_3.0_3.md"), encoding="utf-8") as fh:
        text = fh.read()
    i = text.index(TITLE)
    sec = text[i:text.index("\n## ", i + len(TITLE))]
    items = []
    for ln in sec.splitlines():
        if ln.startswith("- "):
            items.append(ln)
        elif items and ln.startswith("  "):
            items[-1] += " " + ln.strip()
    none = [it for it in items if not re.findall(r"`[^`]+`", it) and "no number" not in it.lower()]
    card = [q for p in re.findall(r"`([^`]+)`", sec) for q in RF.expand(p)]
    C.check(len(items) >= 30 and not none and all(re.fullmatch(r"[A-Za-z0-9_.]+", q) for q in card),
            "1. the card's section: {} items, {} paths; items naming none and not saying so: {}".format(len(items), len(card), none))
    tools = RF.load_tools("ex_3.0_3")
    named = card + [q for k in ("update", "key", "check", "check_trend") for p in tools["readout"][k] for q in RF.expand(p)]
    al = tools["monitor"]["alarm"]
    named += [q for e in al for q in (e["path"], e.get("value")) if isinstance(q, str)]
    with open(os.path.join(folder, "start.json"), encoding="utf-8") as fh:
        recs = R.read_records(os.path.join(folder, "metrics.jsonl"), int(json.load(fh)["records"]))
    checks = sorted(glob.glob(os.path.join(folder, "checks", "*", "check.json")) + glob.glob(os.path.join(folder, "check*", "check.json")),
                    key=os.path.getmtime)
    extra = sorted(glob.glob(os.path.join(ROOT, "docs", "runs", "ex_3.0_3", "pre_start", "*", "accept_check_*.json")), key=os.path.getmtime)
    with open((checks or extra)[-1], encoding="utf-8") as fh:
        doc = json.load(fh)
    miss, seldom = [], []
    for q in dict.fromkeys(named):
        where = [doc] if q.startswith("summary.") else recs
        vals = [RF.get_path(r, q) for r in where]
        if all(v is RF.MISSING for v in vals):
            par = [RF.get_path(r, q.rsplit(".", 1)[0]) for r in where]
            (seldom if any(isinstance(p, dict) for p in par) else miss).append(q)
    C.check(recs and not miss, "2. {} paths read in {} ({} update records) and {}: not there {}".format(
        len(dict.fromkeys(named)), os.path.basename(folder), len(recs), os.path.relpath((checks or extra)[-1], ROOT), miss))
    print("      no such weapon or frame in these updates (the parent is there): {}".format(seldom))
    C.finish()


if __name__ == "__main__":
    main()
