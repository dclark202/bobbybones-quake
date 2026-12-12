"""(rule 8) tools/run/readout.py shows what its name says: the run's own updates (not the start's records), the declared numbers, every
Nth, each check's record and both seats side by side, the FLAG lines; and 3.0e's declared paths name values its records hold. Feeds the
decision: may the monitoring session take its numbers from the readout alone? Seconds, on a folder made here (and 3.0e's own files).

    python -m pytest tests/run_tools/test_readout.py      (or: python -m tests.run_tools.test_readout)"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
import readout as R  # noqa: E402
import runfiles as RF  # noqa: E402


def test_expand_and_get():
    assert RF.expand("a.{x, y}.b.{1,2}") == ["a.x.b.1", "a.x.b.2", "a.y.b.1", "a.y.b.2"]
    assert RF.expand("d30e.real game.kl") == ["d30e.real game.kl"]
    d = {"d30e": {"real game": {"frag_share": {"rg": 0.25}}}, "kl": 0.01}
    assert RF.get_path(d, "d30e.real game.frag_share.rg") == 0.25
    assert RF.get_path(d, "d30e.real game.frag_share.lg") is RF.MISSING
    assert R.fmt(RF.MISSING) == "-" and R.fmt(float("nan")) == "nan" and R.fmt(5.05e-06) == "5.05e-06" and R.fmt(0.84133) == "0.8413"


def _folder():
    f = tempfile.mkdtemp(prefix="readout_test_")
    with open(os.path.join(f, "start.json"), "w") as fh:
        json.dump({"start": "x", "records": 2}, fh)
    with open(os.path.join(f, "metrics.jsonl"), "w") as fh:
        for u in range(1, 3):
            fh.write(json.dumps({"update": 900 + u, "kl": 9.0}) + "\n")      # the start's records
        for u in range(1, 6):
            fh.write(json.dumps({"update": u, "run_update": u - 1, "kl": u / 100.0, "d30": {"x": {"y": u}}}) + "\n")
        fh.write('{"update": 6, "kl"')                                       # a line being written
    os.makedirs(os.path.join(f, "checks", "u20"))
    os.makedirs(os.path.join(f, "checks", "u40"))
    s = {"won": 70, "drawn": 0, "lost": 130, "win_rate": 0.35, "frag_share": 0.45, "by_map": {"bloodrun": "7-13 45%"},
         "seats": {"he": {"speed": 310.1, "hit_rates": {"lg": 0.36, "rl": 0.46}}, "opponent": {"speed": 310.8, "hit_rates": {"lg": 0.43, "rl": 0.43}}}}
    with open(os.path.join(f, "checks", "u20", "check.json"), "w") as fh:
        json.dump({"summary": s}, fh)
    with open(os.path.join(f, "checks", "watch.log"), "w") as fh:
        fh.write("12-11 18:55:22 check update 20 ...\n12-11 18:55:22 FLAG check update 20 against c under 40%: record 70-130 (35.0%)\n")
    with open(os.path.join(f, "trainer.log"), "w") as fh:
        fh.write("update 4 done: run-update 3\nupdate 5 done: run-update 4\n")
    return f


def test_updates_are_the_runs_own_every_nth():
    f = _folder()
    recs = R.read_records(os.path.join(f, "metrics.jsonl"), 2)
    assert [r["update"] for r in recs] == [1, 2, 3, 4, 5]                    # the start's two skipped, the half line left out
    assert [r["update"] for r in R.pick(recs, 2, 0)] == [2, 4, 5]            # every 2nd, the last always
    assert [r["update"] for r in R.pick(recs, 1, 2)] == [4, 5]
    lines = R.update_lines(R.pick(recs, 1, 0), R.columns(["kl", "d30.x.{y,z}"]))
    assert lines[0].split() == ["update", "run-upd", "c1", "c2", "c3"]
    assert lines[3].split() == ["3", "2", "0.03", "3", "-"]
    assert "update 5 done" in R.last_update_line(f)


def test_checks_record_side_by_side_and_flags():
    f = _folder()
    t = R.check_trend(f, R.columns(["summary.seats.he.speed"]))
    assert t[1].split() == ["u20", "70-130", "35.0%", "45.0%", "310.1"] and t[2].split()[:3] == ["u40", "no", "result"]
    b = R.check_block(R.load_check(os.path.join(f, "checks", "u20")), ["summary.seats.{he,opponent}.hit_rates.{lg,rl}"])
    assert b[0] == "  record: 70-130 (drawn 0), win rate 35.0%, frag share 45.0%" and "bloodrun 7-13 45%" in b[1]
    assert b[2].endswith(": 0.36 0.46 | 0.43 0.43")                         # his lg rl | the opponent's lg rl
    assert len(R.flag_lines(f)) == 1
    assert "check u20: 70-130" in R.key_line(R.read_records(os.path.join(f, "metrics.jsonl"), 2), ["kl"], f)


def test_3_0e_declares_paths_its_records_hold():
    """every path 3.0e's tools.toml declares names a value in a record of the kind it reads: an update record (the start folder's last
    record has the same d30 and d30e layout as the run's: its d30e block is 3.0e's own once the run writes; if the run folder exists,
    its own records are used) and a check of 3.0e's build (W-129's check, when it is on this machine)"""
    ro = RF.load_tools("3.0e")["readout"]
    run_doc = RF.load_run("3.0e")
    mj = os.path.join(RF.run_folder(run_doc), "metrics.jsonl")
    sj = os.path.join(RF.run_folder(run_doc), "start.json")
    if os.path.exists(mj) and os.path.exists(sj):
        recs = R.read_records(mj, json.load(open(sj))["records"])
        if recs:
            for c in R.columns(ro["update"] + ro["key"]):
                assert RF.get_path(recs[-1], c) is not RF.MISSING, c
    chk = os.path.join(ROOT, "data", "runs", "duel_gru_3_0e_accept2", "checks", "u247", "check.json")
    if os.path.exists(chk):
        doc = json.load(open(chk, encoding="utf-8"))
        for c in R.columns(ro["check"] + ro["check_trend"]):
            assert RF.get_path(doc, c) is not RF.MISSING, c


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok   ", k)
    print("{} passed".format(n))
