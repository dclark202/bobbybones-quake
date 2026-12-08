"""The trainer's settings loader and a run's own file (teacher/train/settings30.py; W-045): the run's own clock across a restart, the
per-thread schedules, the refusals (a name both set and scheduled, a second or missing control, every folded.json value), 3.0d's
run.toml. Feeds the decision: does a run start and resume on the values its files name, and refuse the ones that cannot play?

    python tests/d30/test_settings30.py [<a new scratch folder>]

Each test names the decision it feeds. Prints one line a test and exits 1 on the first failure. Writes only under the scratch folder
(a new folder under the system's temporary folder when none is named)."""
import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TRAIN = os.path.join(ROOT, "teacher", "train")
sys.path.insert(0, ROOT)
from teacher.train import settings30  # noqa: E402

RUN_3_0D = os.path.join(ROOT, "docs", "runs", "3.0d", "run.toml")


def refused(fn, *a, has=()):
    try:
        fn(*a)
    except ValueError as e:
        for h in has:
            assert h in str(e), (h, str(e))
        return str(e)
    raise AssertionError("not refused")


def run_text(control, extra_checks="", settings="", schedules=""):
    return ('[run]\nname = "t"\nstart = "s"\nupdates = 5\nuntil = "2099-01-01 00:00"\n\n[checks]\ncontrol = {}\nlabel = "c1"\n{}'
            '\n{}\n{}'.format(json.dumps(control), extra_checks, settings, schedules))


def main():
    import tempfile
    if len(sys.argv) > 1:
        tmp = os.path.abspath(sys.argv[1])
        if os.path.exists(tmp):
            raise SystemExit("{} exists".format(tmp))
        os.makedirs(tmp)
    else:
        tmp = tempfile.mkdtemp(prefix="test_settings30_")
    ctl = os.path.join(tmp, "control.pt")
    open(ctl, "wb").write(b"x")

    def rf(name, text):
        p = os.path.join(tmp, name)
        open(p, "w", encoding="utf-8").write(text)
        return p

    # (the schedule's clock, rule 18) a schedule 0 -> 1 over run-updates 0..10: the first rollout (run-update 0) plays 0.0, the eleventh 1.0
    T = settings30.load()
    R = settings30.run_file(rf("clock.toml", run_text(ctl, schedules='[[schedule]]\nname = "h2_cpay"\nfrom_value = 0.0\nto_value = 1.0\n'
                                                                   'from_update = 0\nto_update = 10\n')), T)
    vals = [settings30.schedules_at(R, n)["h2_cpay"] for n in range(12)]
    assert vals[0] == 0.0 and vals[10] == 1.0 and vals[11] == 1.0 and abs(vals[2] - 0.2) < 1e-12, vals
    print("ok clock: run-update 0..11 -> {}".format(vals))

    # (the run's own clock) the run folder's records minus those its start brought; across a restart
    rd = os.path.join(tmp, "run")
    os.makedirs(rd)
    open(os.path.join(rd, "metrics.jsonl"), "w").write("{}\n" * 145)
    refused(settings30.run_updates_done, rd, has=("start.json",))
    settings30.write_start(rd, "s", 145)
    assert settings30.run_updates_done(rd) == 0
    open(os.path.join(rd, "metrics.jsonl"), "a").write("{}\n" * 2)
    assert settings30.run_updates_done(rd) == 2
    print("ok run clock: 145 records brought -> run-update 0; two more records -> 2 (a restart plays run-update 2's values: {})".format(
        settings30.schedules_at(R, 2)))

    # (a restart continues where the saved network is) the clock is the save's: records equal to it, or one more when the stop came
    # between an update's record and its save (that update is played again); a save no update wrote only at 0 records; else refused
    assert settings30.run_clock(0, None) == (0, None)
    assert settings30.run_clock(5, 5) == (5, None)
    ru, note = settings30.run_clock(6, 5)
    assert ru == 5 and "run-update 5" in note, (ru, note)
    refused(settings30.run_clock, 4, 5, has=("after 5 run-updates", "4 update records"))
    refused(settings30.run_clock, 7, 5, has=("after 5 run-updates", "7 update records"))
    refused(settings30.run_clock, 2, None, has=("no run-update count",))
    assert settings30.start_records(rd) == 145
    print("ok restart clock: (records, save) (0, none) -> 0; (5, 5) -> 5; (6, 5) -> 5 with its note; (4, 5), (7, 5), (2, none) refused")

    # (the learning reads the values its rollout played) the scheduled values are per thread
    settings30.apply_schedules(T, R, 3)
    seen = {}

    def other():
        settings30.apply_schedules(T, R, 4)
        seen["thread"] = T.h2_cpay
    th = threading.Thread(target=other)
    th.start()
    th.join()
    assert seen["thread"] == 0.4 and abs(T.h2_cpay - 0.3) < 1e-12, (seen, T.h2_cpay)
    print("ok per thread: the rollout's thread 0.4, the learning's 0.3")

    # (iii) a name both in [settings] and scheduled is refused
    e = refused(settings30.run_file, rf("both.toml", run_text(ctl, settings="[settings]\nh2_cpay = 0.5\n",
                                                          schedules='[[schedule]]\nname = "h2_cpay"\nfrom_value = 0.0\nto_value = 1.0\n'
                                                                    'from_update = 0\nto_update = 10\n')), settings30.load(),
                has=("both in [settings] and scheduled",))
    print("ok refused, scheduled and set: " + e)

    # (one control, owner 12-07 W-063: checks against 3.0c only) a second control is refused; a missing control is refused
    e = refused(settings30.run_file, rf("two.toml", run_text(ctl, extra_checks='control2 = {}\nlabel2 = "c2"\nevery2 = 4\n'.format(
        json.dumps(ctl)))), settings30.load(), has=("must name",))
    print("ok refused, a second control: " + e)
    cj = settings30.checks_json(settings30.run_file(rf("one.toml", run_text(ctl)), settings30.load()), ROOT)
    assert cj["control"] == os.path.normpath(ctl) and set(cj) == {"control", "label"}, cj
    miss = rf("miss.toml", run_text(ctl + ".none"))
    e = refused(settings30.checks_json, settings30.run_file(miss, settings30.load()), ROOT, has=("control",))
    print("ok one control in checks.json; refused, the control missing: " + e)

    # (folded.json) a value that would take a branch the fold or the cuts deleted is refused; 3.0d's run file passes
    fj = json.load(open(settings30.FOLDED, encoding="utf-8"))
    assert fj["by_setting"], "folded.json holds no setting"
    n_ok = 0
    for name, tests in sorted(fj["by_setting"].items()):
        assert not [t for t in tests if settings30._ev(t[0], dict(T.items()), t[2]) != t[1]], (name, "the settings file's own value fails")
        if name not in fj["refuse_example"]:
            continue
        bad = fj["refuse_example"][name]
        e = refused(settings30.run_file, rf("fold_{}.toml".format(name), run_text(ctl, settings="[settings]\n{} = {}\n".format(
            name, json.dumps(bad)))), settings30.load(), has=(name,))
        assert "fixed at {!r}".format(fj["fixed"][name]) in e, e
        n_ok += 1
    print("ok folded: {} settings refuse a value off their kept branch, naming the value they are fixed at (e.g. {})".format(n_ok, e[:300]))
    T3 = settings30.load()
    R3 = settings30.run_file(RUN_3_0D, T3)
    print("ok 3.0d's run file passes: settings {}, schedules {}".format(R3["settings"], [s["name"] for s in R3["schedules"]]))
    print("ALL PASSED")


if __name__ == "__main__":
    main()
