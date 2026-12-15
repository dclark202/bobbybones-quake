"""(rule 8) tools/run/readout.py shows what its name says: the run's own updates (not the start's records), the declared numbers, every
Nth, each check's record and both seats side by side, the FLAG lines; and 3.0e's declared paths name values its records hold. Feeds the
decision: may the monitoring session take its numbers from the readout alone? Seconds, on a folder made here (and 3.0e's own files).

    python -m pytest tests/run_tools/test_readout.py      (or: python -m tests.run_tools.test_readout)"""
import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402
import runfiles as RF  # noqa: E402

ACCEPT2 = os.path.join(ROOT, "data", "runs", "duel_gru_3_0e_accept2")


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


# ---- --paths and --path (W-141): the session fetches any number by its path, without writing code ----

def _readout(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = R.main(list(args))
    return rc, buf.getvalue()


def _fake_series():
    from fake_run import Fake
    f = Fake()
    for u in range(1, 41):
        f.rec(u, d30e={"x": {"a": 0.0, "b": 2.0 + u}}, legs={"speed": [0, 300 + u]})
    f.check(22, 70, 130, speed=(310.0, 300.0))
    f.check(42, 120, 80, speed=(290.0, 305.0))
    os.makedirs(f.p("checks", "u62"))                                       # a check being played: no result yet
    return f


def test_leaf_paths_and_list_index():
    d = {"a": {"b": 1, "c": [2.5, {"d": True}], "e": "text", "f": None}, "g": 0.25}
    assert list(RF.leaf_paths(d)) == [("a.b", 1), ("a.c.0", 2.5), ("a.c.1.d", True), ("g", 0.25)]   # strings and empty left out
    assert RF.get_path(d, "a.c.1.d") is True and RF.get_path(d, "a.c.0") == 2.5
    assert RF.get_path(d, "a.c.2") is RF.MISSING and RF.get_path(d, "a.b.0") is RF.MISSING


def test_get_path_reads_a_key_that_holds_a_dot():
    """(3.0g H4) the trainer's d30g.copies.kept holds keys "lg" and "lg.owned" side by side: both are read by their dotted paths"""
    d = {"kept": {"lg": {"n": 13, "median": 20.0}, "lg.owned": {"n": 3, "median": 17.0}, "lg.gift": {"n": 10, "median": 27.5}}}
    assert RF.get_path(d, "kept.lg.median") == 20.0
    assert RF.get_path(d, "kept.lg.owned.median") == 17.0 and RF.get_path(d, "kept.lg.gift.n") == 10
    assert RF.get_path(d, "kept.lg.other.median") is RF.MISSING and RF.get_path(d, "kept.rg.owned.median") is RF.MISSING


def test_paths_lists_every_number_of_the_newest_update_and_of_a_check():
    f = _fake_series()
    rc, out = _readout("--run", "9.9t", "--root", f.root, "--paths")
    lines = out.splitlines()
    assert rc == 0 and lines[0].startswith("9 paths in the newest update record: update 40 (run-update 39)")
    assert "d30e.x.b = 42" in lines and "legs.speed.1 = 340" in lines and "kl = 0.01" in lines
    rc, out = _readout("--run", "9.9t", "--root", f.root, "--paths", "--check", "u42")
    lines = out.splitlines()
    assert lines[0].startswith("8 paths in ") and "(update 40)" in lines[0]
    assert "summary.win_rate = 0.6" in lines and "summary.won = 120" in lines
    assert "summary.seats.{he,opponent}.speed = 290 | 305" in lines              # both seats on one line
    assert "summary.seats.{he,opponent}.hit_rates.rl = 0.46 | 0.43" in lines
    assert not [ln for ln in lines if ln.startswith("summary.seats.he.")]       # never a seat alone
    rc, out = _readout("--run", "9.9t", "--root", f.root, "--paths", "--check", "u62")
    assert rc == 1 and "no result" in out


def test_path_series_over_updates_and_checks():
    f = _fake_series()
    rc, out = _readout("--run", "9.9t", "--root", f.root, "--path", "d30e.x.{a,b}", "summary.seats.he.speed", "summary.win_rate",
                       "--every", "10")
    lines = out.splitlines()
    assert "  c1   d30e.x.a" in lines and "  c2   d30e.x.b" in lines
    rows = [ln.split() for ln in lines if ln.strip() and ln.split()[0] in ("start", "10", "20", "30", "40", "1")]
    assert rows[0] == ["start", "-", "-", "-"]                                  # the start's last record: no d30e in it
    assert [r[0] for r in rows] == ["start", "10", "20", "30", "40"]
    assert rows[2] == ["20", "19", "0", "22"]
    assert "  k1   summary.seats.{he,opponent}.speed" in lines and "  k2   summary.win_rate" in lines
    assert [ln.split() for ln in lines if ln.split() and ln.split()[0] in ("u22", "u42", "u62")] == [
        ["u22", "20", "310", "|", "300", "0.35"], ["u42", "40", "290", "|", "305", "0.6"], ["u62", "60", "no", "result", "yet"]]
    rc, out = _readout("--run", "9.9t", "--root", f.root, "--path", "d30e.x.b", "--check-series")
    ups = [ln.split()[0] for ln in out.splitlines()[2:]]
    assert ups == ["update", "start", "20", "40"]                               # the checks' updates (60 not reached) and the last


def test_paths_and_path_on_3_0e_live():
    """on 3.0e's live folder (when on this machine): --paths lists numbers its newest record holds, each path read back by --path's
    reader to the value shown"""
    run_doc = RF.load_run("3.0e")
    if not os.path.exists(os.path.join(RF.run_folder(run_doc), "metrics.jsonl")):
        return
    rc, out = _readout("--run", "3.0e", "--paths")
    lines = out.splitlines()
    assert rc == 0 and int(lines[0].split()[0]) == len(lines) - 1 > 1000
    mj = os.path.join(RF.run_folder(run_doc), "metrics.jsonl")
    for p in ("d30e.real game.frag_share.lg", "d30e.without lightning and plasma.rail_shots_a_minute_owning_rail",
              "plan.changes.back_2s", "rail.hit_rate.far", "pull.floor"):
        assert [ln for ln in lines if ln.startswith(p + " = ")], p
    rc, out = _readout("--run", "3.0e", "--path", "d30e.real game.frag_share.{rl,rg,lg}")
    assert rc == 0 and "  c3   d30e.real game.frag_share.lg" in out and "\n start " in out
    if os.path.exists(os.path.join(ACCEPT2, "checks", "u247", "check.json")):
        rc, out = _readout("--run", "3.0e", "--folder", ACCEPT2, "--path", "summary.win_rate",
                           "summary.seats.{he,opponent}.weapons_by_round.real game.frag_share.lg")
        assert [ln.split() for ln in out.splitlines() if ln.strip().startswith("u247")] == [["u247", "2", "0.175", "0.8075", "|", "0.9127"]]


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok   ", k)
    print("{} passed".format(n))
