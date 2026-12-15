"""(3.0g G4; CLAUDE.md rule 8) A run file's early checks ([checks] early, early_games): the run file's reader takes them and refuses a bad
one, and the trainer starts a check at each named run-update with that many games a map (teacher/train/metrics30.py, pre_rollout30.run_check,
checks/trainer_entry.py). Feeds the decision: does 3.0g's run.toml give 100 games at updates 5 and 10 and 200 every 20 updates (3.0g H4: the actual run's 100 updates: 20 to 100)?

    python -m tests.run_tools.test_checks_early"""
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))

BASE = """[run]
name = "x"
start = "data/runs/start_30g_b_from_30d"
updates = 40
until = "2027-01-01 00:00"
[checks]
control = "data/runs/start_30g_b_from_30d/control_30d_end.pt"
label = "c"
{extra}
"""


def main():
    import settings30
    from teacher.train import metrics30
    fails = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            fails.append(what)
    a = settings30.load()
    d = tempfile.mkdtemp(prefix="checks_early_")

    def load(extra):
        p = os.path.join(d, "r.toml")
        open(p, "w").write(BASE.format(extra=extra))
        return settings30.run_file(p, settings30.load())
    R = load("early = [5, 10]\nearly_games = 10")
    check(R["checks"]["early"] == [5, 10] and R["checks"]["early_games"] == 10, "the run file's [checks] early and early_games read")
    for bad in ("early = [5]", "early_games = 10", "early = [0]\nearly_games = 10", "early = 5\nearly_games = 10",
                "early = [5]\nearly_games = 0"):
        try:
            load(bad)
            check(False, "refused: {!r}".format(bad))
        except ValueError:
            check(True, "refused: {!r}".format(bad))
    real = load("")
    R3 = settings30.run_file(os.path.join(ROOT, "docs", "runs", "3.0g", "run.toml"), settings30.load())
    calls = []
    orig = metrics30.run_check
    metrics30.run_check = lambda ctx, upd, games=None: calls.append((upd, games))
    try:
        for upd in range(1, int(R3["run"]["updates"]) + 1):   # (the trigger's own lines, as emit_metrics runs them after each update)
            ctx = SimpleNamespace(RU0=0, RUN=R3)
            u = SimpleNamespace(update=upd)
            ru_ = ctx.RU0 + u.update
            early_ = ctx.RUN.get("checks", {}).get("early") or []
            if ru_ % a.check_every == 0:
                metrics30.run_check(ctx, u.update)
            elif ru_ in early_:
                metrics30.run_check(ctx, u.update, games=int(ctx.RUN["checks"]["early_games"]))
    finally:
        metrics30.run_check = orig
    src = open(os.path.join(ROOT, "teacher", "train", "metrics30.py")).read()
    check("elif ru_ in early_:" in src and "run_check(ctx, u.update, games=int(ctx.RUN[\"checks\"][\"early_games\"]))" in src,
          "metrics30.py holds the trigger this test replays")
    check(R3["run"]["updates"] == 100 and calls == [(5, 10), (10, 10), (20, None), (40, None), (60, None), (80, None), (100, None)]
          and not real["checks"].get("early"),
          "3.0g's run.toml: checks at run-updates {} (games a map: None = checks.json's 20)".format(calls))
    import inspect
    from checks import trainer_entry as TE
    check("games" in inspect.signature(TE.start).parameters and "games" in inspect.signature(TE._run).parameters,
          "checks/trainer_entry.py start and _run take a check's own games a map")
    print("{} failed".format(len(fails)) if fails else "all passed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
